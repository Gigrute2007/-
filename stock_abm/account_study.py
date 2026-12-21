"""冻结股票模型，检验可卖额度和保证金两种账户表征的跨市场影响。"""

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import export_experiment_metadata, export_tables, tables_from_result
from prepare import DirectionRidge, REGIMES, _score
from replay import audit
from representation import behavior_samples, behavior_xy
from sensitivity import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, mean_interval
from simulation import SimulationResult, run_simulation
from strategy import ManagedStrategy, heterogeneous_strategy
from study import SOURCE, study_config


MARKETS = ("seen", "unseen", "short_stock", "contract")
VARIANTS = ("original", "sell_split", "margin_split", "joint", "plain")
PAIRS = (("joint", "original"), ("sell_split", "original"), ("margin_split", "original"),
         ("joint", "sell_split"), ("joint", "plain"))
TRAIN_SEEDS = tuple(range(300, 312))
DEV_SEEDS = (390, 391)
CHECK_SEEDS = tuple(range(400, 420))


def observe(result: SimulationResult) -> pd.DataFrame:
    """只取 t 决策前的持仓保证金。现金、头寸和预留仍由整数账本给出。"""
    if not result.rules.book:
        raise ValueError("账户拆分需要持续订单簿")
    data = behavior_samples(result)
    opening = result.states[0]
    margins = []
    for t, i in zip(data.time, data.agent_id):
        state = result.states[t]
        margin = state.get(f"a{i}_margin_cents", 0)
        capital = opening[f"a{i}_cash_cents"]
        if result.rules.margin_bps is None:
            capital += opening[f"a{i}_shares"] * opening["price_cents"]
        if (state[f"a{i}_free_cash_cents"] + state[f"a{i}_reserved_cents"] + margin
                != state[f"a{i}_cash_cents"]):
            raise ValueError("保证金、挂单冻结和可用现金不相符")
        if (state[f"a{i}_free_sell"] + state[f"a{i}_reserved_sell"]
                != state[f"a{i}_shares"] - result.rules.min_shares):
            raise ValueError("卖出预留与额度不相符")
        margins.append(margin / max(1, capital))
    data["x_margin_used"] = margins
    return data


def account_inputs(data: pd.DataFrame, variant: str) -> pd.DataFrame:
    """转换行为模型所见的账户字段，绝不更改交易所可用额度和实际结算。"""
    if variant not in VARIANTS:
        raise ValueError("未知账户表征")
    x = behavior_xy(data, include_rules=variant != "plain")[0]
    if variant == "plain":
        return x
    if variant in ("sell_split", "joint"):
        # 可卖量 = 净头寸 - 卖单预留 + 制度空头上限。最后一项本来就有独立列。
        x["x_free_sell"] = x.x_free_sell - x.x_short_cap
        x.rename(columns={"x_free_sell": "x_position_after_sells"}, inplace=True)
    if variant in ("margin_split", "joint"):
        # 保证金与挂单预留分列。扣除挂单后的账面余额不能用于实际验资。
        x["x_reserved"] = x.x_reserved - data.x_margin_used
        x["x_free_cash"] = x.x_free_cash + data.x_margin_used
        x.rename(columns={"x_reserved": "x_order_reserve", "x_free_cash": "x_cash_less_orders"}, inplace=True)
    # 股票源样本这一列恒为 0。四组共用的冻结模型给它的权重严格为 0。
    x["x_margin_used"] = data.x_margin_used
    return x


def path_samples(name: str, seed: int, training: bool, output: Path, save: bool) -> tuple[pd.DataFrame, dict, list]:
    config = study_config(REGIMES[name], seed, 100)
    experiment = f"account-{name}-{seed}"
    result = run_simulation(config, experiment, strategy_factory=lambda i: ManagedStrategy(heterogeneous_strategy(i)))
    events, states, transitions = tables_from_result(result)
    checks = audit(events, states, config.rules)
    if save:
        folder = output / "runs" / experiment
        export_tables(events, states, transitions, folder)
        names = {str(i): type(heterogeneous_strategy(i)).__name__ for i in range(1, config.num_agents + 1)}
        export_experiment_metadata(folder, config, experiment, names, {"signal": 0, "managed": True})
        checks.to_csv(folder / "audit.csv", index=False, encoding="utf-8-sig")
    data = observe(result)
    data = data.loc[data.time.lt(60) if training else data.time.ge(80)].copy()
    data["scenario"], data["seed"] = name, seed
    data["strategy"] = data.agent_id.map({i: type(heterogeneous_strategy(i)).__name__ for i in range(1, 13)})
    record = {"experiment_id": experiment, "scenario": name, "seed": seed, "training": training,
              "rows": len(data), "replayed_steps": len(checks) - 1, "trades": checks.trade_count.sum(),
              "cash_error_cents": (states.total_cash_cents - states.total_cash_cents[0]).abs().max(),
              "net_error": (states.total_shares - states.total_shares[0]).abs().max()}
    return data, record, result.arrival_orders


def fit_source(train: pd.DataFrame) -> dict[str, DirectionRidge]:
    """检查所有源规则的转换前后数值相等，再拟合一次含规则模型和一次无规则参照。"""
    if (not set(train.seed).issubset(TRAIN_SEEDS) or not train.time.between(0, 59).all()
            or not set(train.scenario).issubset(SOURCE) or train.x_margin_used.ne(0).any()
            or train.duplicated(["seed", "time", "agent_id"]).any()):
        raise ValueError("训练集含非源场景、交叉时段或重复样本")
    original = account_inputs(train, "original").to_numpy(float)
    for variant in ("sell_split", "margin_split", "joint"):
        np.testing.assert_array_equal(original, account_inputs(train, variant).to_numpy(float))
    model = DirectionRidge.fit(original, train.y_side.to_numpy())
    if np.any(model.weights[-1] != 0):
        raise ValueError("纯股票训练不应学到持仓保证金权重")
    plain = DirectionRidge.fit(account_inputs(train, "plain").to_numpy(float), train.y_side.to_numpy())
    return {v: plain if v == "plain" else model for v in VARIANTS}


def evaluate(data: pd.DataFrame, models: dict[str, DirectionRidge], output: Path) -> pd.DataFrame:
    """同一笔决策接受五次评分。身份、种子、策略仅用于分组和追踪。"""
    if (set(data.seed) & set(TRAIN_SEEDS) or not data.time.between(80, 99).all()
            or data.duplicated(["seed", "scenario", "time", "agent_id"]).any()
            or set(data.scenario) != set(MARKETS) or not data.agent_id.isin(range(1, 13)).all()
            or len(data) != data.seed.nunique() * len(MARKETS) * 20 * 12):
        raise ValueError("复验样本不满足配对条件")
    data = data.reset_index(drop=True)
    index = data[["experiment_id", "scenario", "seed", "time", "agent_id", "strategy", "y_side"]].copy()
    rows = []
    for variant in VARIANTS:
        x = account_inputs(data, variant)
        p = models[variant].predict(x.to_numpy(float))
        index[variant + "_side"] = p.argmax(axis=1) - 1
        for j, direction in enumerate(["sell", "no_quote", "buy"]):
            index[f"{variant}_p_{direction}"] = p[:, j]
        for (scenario, seed), group in data.groupby(["scenario", "seed"]):
            for strategy, part in [("all", group), *group.groupby("strategy")]:
                y = part.y_side.to_numpy(int) + 1
                prob = p[part.index]
                row = {"scenario": scenario, "seed": seed, "strategy": strategy, "variant": variant,
                       "rows": len(y), "true_buys": int((y == 2).sum()),
                       "correct_buys": int(((y == 2) & (prob.argmax(axis=1) == 2)).sum()),
                       **_score(y, prob)}
                rows.append(row)
    index.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    scores = pd.DataFrame(rows)
    scores.to_csv(output / "scores_by_seed.csv", index=False, encoding="utf-8-sig")
    summary = scores.groupby(["scenario", "strategy", "variant"], as_index=False).agg(
        **{c: (c, "mean") for c in ("accuracy_pct", "brier", "pred_sell", "pred_no_quote", "pred_buy",
                                     "recall_sell", "recall_no_quote", "recall_buy")},
        seeds=("seed", "nunique"), rows=("rows", "sum"), true_buys=("true_buys", "sum"),
        correct_buys=("correct_buys", "sum"))
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    return scores


def contrasts(scores: pd.DataFrame) -> pd.DataFrame:
    """每个种子产生一个差值，正值代表改善。每个市场的所有主体一起评估。"""
    rows = []
    for name, group in scores[scores.strategy == "all"].groupby("scenario"):
        for metric in ("brier", "accuracy_pct", "recall_buy", "recall_sell", "recall_no_quote"):
            table = group.pivot(index="seed", columns="variant", values=metric)
            if set(table) != set(VARIANTS) or table.isna().any().any():
                raise ValueError("缺少同种子对照或方向标签")
            for new, old in PAIRS:
                benefit = (table[new] - table[old]) * (-1 if metric == "brier" else 1)
                low, high = mean_interval(benefit)
                rows.append({"scenario": name, "metric": metric, "new": new, "old": old,
                             "seeds": len(benefit), "improvement": benefit.mean(), "low95": low, "high95": high,
                             "better_seeds": int((benefit > 0).sum()), "worse_seeds": int((benefit < 0).sum())})
    return pd.DataFrame(rows)


def diagnose(output: Path) -> None:
    """读回冻结系数和逐行预测。检验方向概率，输出混淆矩阵和线性得分分解。"""
    rows, parts, by_position = [], [], []
    predictions = pd.read_csv(output / "predictions.csv")
    with np.load(output / "account_inputs.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(predictions.y_side, arrays["Y_evaluation"])
        col = arrays["names_original"].tolist().index("x_position")
        net = np.sign(arrays["X_evaluation_original"][:, col])
        for variant in VARIANTS:
            # 两个单项拆分只需从原始与联合矩阵中选择对应的账户列。
            key = variant if variant in ("joint", "plain") else "original"
            x = arrays["X_evaluation_" + key]
            names = arrays["names_" + key]
            if variant in ("sell_split", "margin_split"):
                fields = ["x_free_sell"] if variant == "sell_split" else ["x_reserved", "x_free_cash"]
                mask = np.isin(names, fields)
                x[:, mask] = arrays["X_evaluation_joint"][:, mask]
                names = np.where(mask, arrays["names_joint"], names)
            model = DirectionRidge(*(arrays[k + "_" + key] for k in ("mean", "scale", "weights", "intercept")))
            p = model.predict(x)
            cols = [f"{variant}_p_{label}" for label in ("sell", "no_quote", "buy")]
            np.testing.assert_allclose(predictions[cols], p, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(predictions[variant + "_side"], p.argmax(axis=1) - 1)
            for scenario, frame in predictions.groupby("scenario"):
                ids = frame.index
                y = frame.y_side.to_numpy(int) + 1
                predicted = p[ids].argmax(axis=1)
                # 事后诊断使用决策前的净头寸分组。保留全零行以显示组别缺失。
                for sign, label in ((-1, "short"), (0, "flat"), (1, "long")):
                    for actual in (0, 1, 2):
                        selected = predicted[(net[ids] == sign) & (y == actual)]
                        counts = np.bincount(selected, minlength=3)
                        by_position.append({"scenario": scenario, "variant": variant, "position": label,
                                            "actual": actual - 1, "rows": len(selected), "sell": counts[0],
                                            "no_quote": counts[1], "buy": counts[2]})
                matrix = np.bincount(3 * y + predicted, minlength=9).reshape(3, 3)
                for i, counts in enumerate(matrix):
                    for j, count in enumerate(counts):
                        rows.append({"scenario": scenario, "variant": variant, "actual": i - 1,
                                     "predicted": j - 1, "count": count, "actual_n": counts.sum(),
                                     "row_rate": count / counts.sum() if counts.sum() else np.nan})
                # 对截断与归一化之前的线性分数，特征贡献加截距严格等于买卖得分差。
                z = (x[ids] - model.mean) / model.scale
                contribution = z.mean(axis=0) * (model.weights[:, 2] - model.weights[:, 0])
                intercept = model.intercept[2] - model.intercept[0]
                for name, value in zip([*names, "intercept"], [*contribution, intercept]):
                    parts.append({"scenario": scenario, "variant": variant, "feature": name,
                                  "mean_buy_minus_sell": value})
    pd.DataFrame(rows).to_csv(output / "confusion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_position).to_csv(output / "position_confusion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(parts).to_csv(output / "contributions.csv", index=False, encoding="utf-8-sig")


def run(output: Path, *, quick: bool = False, save_runs: bool = False, plots: bool = True) -> None:
    """先落盘实验设计，固定训练集和对照，再生成新测试样本。"""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("请选择空的输出目录")
    output.mkdir(parents=True, exist_ok=True)
    sources = TRAIN_SEEDS[:3] if quick else TRAIN_SEEDS
    targets = DEV_SEEDS if quick else CHECK_SEEDS
    design = {"quick": quick, "train_seeds": sources, "evaluation_seeds": targets,
              "windows": {"train": [0, 60], "evaluation": [80, 100]}, "stop_exclusive": True,
              "scenarios": MARKETS, "variants": VARIANTS, "contrasts": PAIRS,
              "primary": "contract mean Brier(original) - Brier(joint), paired by seed",
              "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS}, "save_runs": save_runs,
              "source_scenarios": list(SOURCE), "source_rule": "one per training seed in cyclic order",
              "model": "frozen multi-regime stock ridge, penalty=0.01*n",
              "features": {"x_position_after_sells": "position minus open sell orders, excluding short capacity",
                           "x_cash_less_orders": "ledger cash less order reserve, before margin",
                           "x_order_reserve": "cash reserved for outstanding orders, excluding margin",
                           "x_margin_used": "initial margin on settled positions at decision time"},
              "units": "money and marked quantities divided by initial personal equity"}
    (output / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    frames, records = [], []
    for j, seed in enumerate(sources):
        part, row, _ = path_samples(tuple(SOURCE)[j % len(SOURCE)], seed, True, output, save_runs)
        frames.append(part)
        records.append(row)
    train = pd.concat(frames, ignore_index=True)
    models = fit_source(train)
    frames = []
    for seed in targets:
        order = None
        for name in MARKETS:
            part, row, arrival = path_samples(name, seed, False, output, save_runs)
            if order is not None and order != arrival:
                raise ValueError("同种子下入簿顺序不同")
            order = arrival
            frames.append(part)
            records.append(row)
    test = pd.concat(frames, ignore_index=True)
    pd.DataFrame(records).to_csv(output / "runs.csv", index=False, encoding="utf-8-sig")
    scores = evaluate(test, models, output)
    pairs = contrasts(scores)
    pairs.to_csv(output / "paired.csv", index=False, encoding="utf-8-sig")
    # 只存未标准化的对照输入与冻结参数。复验数据的行序与 predictions.csv 一致。
    arrays = {}
    for subset, source in (("train", train), ("evaluation", test)):
        for variant in ("original", "joint", "plain"):
            inputs = account_inputs(source, variant)
            model = models[variant]
            arrays[f"X_{subset}_{variant}"] = inputs.to_numpy(float)
            arrays[f"names_{variant}"] = np.array(inputs.columns.tolist(), dtype=str)
            for param in ("mean", "scale", "weights", "intercept"):
                arrays[f"{param}_{variant}"] = getattr(model, param)
        arrays["Y_" + subset] = source.y_side.to_numpy(int)
    np.savez_compressed(output / "account_inputs.npz", **arrays)
    diagnose(output)
    if plots and find_spec("matplotlib") is not None:
        from visualization import plot_accounts
        plot_accounts(output)
    main = pairs.query("scenario == 'contract' and metric == 'brier' and new == 'joint' and old == 'original'").iloc[0]
    print(f"{len(train)} 条训练样本，{len(test)} 条复验样本，类期货 Brier 改善 {main.improvement:+.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比较账户字段拆分前后的冻结股票模型")
    parser.add_argument("--output", type=Path, default=Path("results/account_study"))
    parser.add_argument("--quick", action="store_true", help="仅用开发种子进行流程检查")
    parser.add_argument("--save-runs", action="store_true", help="保留各次实验的逐笔事件、状态及配置")
    parser.add_argument("--no-plots", action="store_true", help="跳过混淆矩阵图")
    args = parser.parse_args()
    try:
        run(args.output, quick=args.quick, save_runs=args.save_runs, plots=not args.no_plots)
    except ValueError as exc:
        parser.error(str(exc))

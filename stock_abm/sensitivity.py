"""同种子、单因素的规则与行为实验。直接复用 study.py 的股票条件频率基线。"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from config import MarketRules
from dataset import build_order_table, export_experiment_metadata, export_tables, tables_from_result
from representation import behavior_samples
from simulation import SimulationResult, run_simulation
from strategy import BreakoutStrategy, CostSensitiveStrategy, MomentumStrategy, Strategy, heterogeneous_strategy
from study import SOURCE, TARGET, DirectionTable, split_samples, study_config


@dataclass(frozen=True)
class Scenario:
    rules: MarketRules
    behavior: str = "standard"

    def strategy(self, agent_id: int) -> Strategy:
        standard = heterogeneous_strategy(agent_id)
        if self.behavior == "no_filter" and isinstance(standard, CostSensitiveStrategy):
            return CostSensitiveStrategy(react_to_fee=False)
        if self.behavior == "breakout" and isinstance(standard, MomentumStrategy):
            return BreakoutStrategy()
        return standard


STOCK = TARGET["unseen"]
CONTRACT = TARGET["contract"]
SCENARIOS = {
    "stock": Scenario(STOCK),
    "free": Scenario(replace(STOCK, fee_bps=0)),
    "free_passive": Scenario(replace(STOCK, fee_bps=0), "no_filter"),
    "fee40": Scenario(replace(STOCK, fee_bps=40)),
    "fee40_passive": Scenario(replace(STOCK, fee_bps=40), "no_filter"),
    "limit75": Scenario(replace(STOCK, price_limit_bps=75)),
    "limit300": Scenario(replace(STOCK, price_limit_bps=300)),
    "short10": Scenario(replace(STOCK, allow_short=True, max_short_shares=10)),
    "short100": Scenario(TARGET["short_stock"]),
    "contract": Scenario(CONTRACT),
    "margin10": Scenario(replace(CONTRACT, margin_bps=1_000)),
    "margin40": Scenario(replace(CONTRACT, margin_bps=4_000)),
    "stock_breakout": Scenario(STOCK, "breakout"),
    "contract_breakout": Scenario(CONTRACT, "breakout"),
}

# 每项差值均为前者减后者。零费用下另跑一组关闭费用过滤的轨迹，检查随机流。
CONTRASTS = {
    "fee_0_to_20": ("stock", "free"),
    "fee_0_to_40": ("fee40", "free"),
    "fee_settlement": ("fee40_passive", "free_passive"),
    "fee_behavior": ("fee40", "fee40_passive"),
    "limit_150_to_75": ("limit75", "stock"),
    "limit_150_to_300": ("limit300", "stock"),
    "short_0_to_10": ("short10", "stock"),
    "short_0_to_100": ("short100", "stock"),
    "margin_20_to_10": ("margin10", "contract"),
    "margin_20_to_40": ("margin40", "contract"),
    "new_stock_strategy": ("stock_breakout", "stock"),
    "new_contract_strategy": ("contract_breakout", "contract"),
}
METRICS = (
    "orders", "volume", "trades", "reject_pct", "fill_pct", "fees_cents", "price_rejections",
    "margin_rejections", "reductions", "short_peak", "peak_leverage", "abs_return_bps",
    "single_accuracy_pct", "multi_accuracy_pct", "accuracy_gain_pp", "single_brier", "multi_brier",
    "always_hold_pct",
)

BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 5000


def mean_interval(values: pd.Series) -> tuple[float, float]:
    """按完整种子重采样，给出均值的描述性区间。固定拟合结果，不重训模型。"""
    sample = values.dropna().to_numpy(dtype=float)
    if len(sample) < 2:
        return np.nan, np.nan
    # 同一批种子沿用相同抽样索引。这个生成器不参与任何主体决策。
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = rng.choice(sample, size=(BOOTSTRAP_DRAWS, len(sample))).mean(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return float(low), float(high)


def train_baselines() -> dict[str, DirectionTable]:
    """固定原研究中 42 至 53 号种子的训练数据。无需读取任何目标市场轨迹。"""
    source_rows = []
    for seed in range(42, 54):
        for name, rules in SOURCE.items():
            if name not in ("base", tuple(SOURCE)[(seed - 42) % len(SOURCE)]):
                continue
            result = run_simulation(study_config(rules, seed, 100), f"{name}-{seed}",
                                    strategy_factory=heterogeneous_strategy)
            data = split_samples(behavior_samples(result), name, seed, 42, 100)
            source_rows.append(data.loc[data.split == "train"])
    data = pd.concat(source_rows, ignore_index=True)
    models = {}
    for pool in ("single", "multi"):
        train = data.loc[data["train_" + pool]]
        if len(train) != 8640 or train.time.max() != 59:
            raise RuntimeError("训练样本量或时间划分偏离原实验")
        models[pool] = DirectionTable(train)
    return models


def order_metrics(orders: pd.DataFrame) -> dict:
    """拒单率按订单数，成交率按受理数量。分母为零时留空。"""
    accepted = orders.loc[orders.accepted == 1]
    submitted = int(accepted.submitted_quantity.sum())
    filled = int(accepted.filled_quantity.sum())
    rejected = len(orders) - len(accepted)
    return {
        "orders": len(orders), "rejected": rejected, "accepted_quantity": submitted,
        "filled_quantity": filled, "fees_cents": int(orders.fee_cents.sum()),
        "reject_pct": 100 * rejected / len(orders) if len(orders) else np.nan,
        "fill_pct": 100 * filled / submitted if submitted else np.nan,
    }


def forecast_scores(sample: pd.DataFrame, models: dict[str, DirectionTable]) -> list[dict]:
    """同组主体的方向预测。按真实值所在行、预测值所在列报告 3×3 混淆矩阵。"""
    result = []
    names = ("sell", "hold", "buy")
    y = sample.y_side.to_numpy(dtype=int) + 1
    hold = float((y == 1).mean())
    for pool, model in models.items():
        prob = model.predict(sample)
        predictions = prob.argmax(axis=1)
        matrix = np.bincount(3 * y + predictions, minlength=9).reshape(3, 3)
        accuracy = float((predictions == y).mean())
        result.append({
            "pool": pool, "test_rows": len(y), "accuracy_pct": 100 * accuracy,
            "always_hold_pct": 100 * hold, "vs_hold_pp": 100 * (accuracy - hold),
            "brier": float(np.square(prob - np.eye(3)[y]).sum(axis=1).mean()),
            **{f"actual_{a}_pred_{b}": int(matrix[i, j])
               for i, a in enumerate(names) for j, b in enumerate(names)},
        })
    return result


def analyze_run(result: SimulationResult, orders: pd.DataFrame, states: pd.DataFrame,
                names: dict[int, str], models: dict[str, DirectionTable]) -> tuple[dict, list, list]:
    """市场与策略交易指标覆盖全程。方向评分只用最后 20 个决策时点。"""
    cash = states.filter(regex=r"^a[0-9]+_cash_cents$").sum(axis=1) + states.get("fee_account_cents", 0)
    holdings = states.filter(regex=r"^a[0-9]+_shares$")
    net = holdings.sum(axis=1)
    volume = int(states.volume.sum())
    market = order_metrics(orders)
    market.update({
        "volume": volume, "trades": int(states.trade_count.sum()),
        "cash_max_error_cents": int((cash - cash.iloc[0]).abs().max()),
        "net_max_error": int((net - net.iloc[0]).abs().max()),
        "short_peak": int((-holdings.clip(upper=0)).sum(axis=1).max()),
        "price_rejections": int(orders.reject_reason.eq("price_out_of_limit").sum()),
        "margin_rejections": int(orders.reject_reason.eq("insufficient_margin").sum()),
        "reductions": sum(e["event_type"] == "margin_reduction" for e in result.events),
        "abs_return_bps": float(states.price_cents.pct_change().abs().mean() * 10_000),
        "peak_leverage": np.nan,
    })
    # 每笔交易同时核销两张订单。总成交量直接读取市场，委托量按两侧分别核对。
    for side in ("buy", "sell"):
        if orders.loc[orders.side == side, "filled_quantity"].sum() != volume:
            raise RuntimeError("委托和市场成交量不一致")
    if (market["cash_max_error_cents"] or market["net_max_error"]
            or market["fees_cents"] != result.states[-1].get("fee_account_cents", 0)
            or not orders.fee_cents.eq(orders.filled_amount_cents.map(result.rules.fee)).all()):
        raise RuntimeError(f"{result.experiment_id} 账本异常")
    if result.rules.margin_bps is not None:
        # 盯市后的现金已含冻结保证金。零现金零头寸的账户杠杆记零。
        market["peak_leverage"] = max(
            float((states[f"a{i}_shares"].abs() * states.price_cents /
                   states[f"a{i}_cash_cents"].clip(lower=1)).max()) for i in names
        )

    samples = behavior_samples(result)
    test = samples.loc[samples.time >= 80]
    score_rows, strategy_rows = [], []
    for label in ["all", *sorted(set(names.values()))]:
        members = [i for i, kind in names.items() if label == "all" or kind == label]
        group = test.loc[test.agent_id.isin(members)]
        if label != "all":
            stats = order_metrics(orders.loc[orders.agent_id.isin(members)])
            decisions = len(members) * len(result.actions)
            strategy_rows.append({"strategy": label, **stats, "decisions": decisions,
                                  "participation_pct": 100 * stats["orders"] / decisions})
        for score in forecast_scores(group, models):
            score_rows.append({"strategy": label, **score})
            if label == "all":
                market["always_hold_pct"] = score["always_hold_pct"]
                market[score["pool"] + "_accuracy_pct"] = score["accuracy_pct"]
                market[score["pool"] + "_brier"] = score["brier"]
    market["accuracy_gain_pp"] = market["multi_accuracy_pct"] - market["single_accuracy_pct"]
    return market, strategy_rows, score_rows


def paired_effects(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐种子计算差值，再按种子汇总。保留四分位区间和方向不一致的次数。"""
    groups = {name: group.set_index("seed").sort_index() for name, group in runs.groupby("scenario")}
    seeds = runs.seed.nunique()
    if (set(groups) != set(SCENARIOS) or runs.duplicated(["scenario", "seed"]).any()
            or any(len(group) != seeds for group in groups.values())):
        raise ValueError("每个种子须恰好覆盖所有场景一次")
    pairs, summary = [], []
    for name, (treatment, control) in CONTRASTS.items():
        delta = groups[treatment][list(METRICS)] - groups[control][list(METRICS)]
        pairs.append(delta.reset_index().assign(contrast=name))
        for metric in METRICS:
            values = delta[metric].dropna()
            if values.empty:
                continue
            low, high = mean_interval(values)
            summary.append({
                "contrast": name, "treatment": treatment, "control": control, "metric": metric,
                "n": len(values), "mean": values.mean(), "median": values.median(),
                "mean_ci_low": low, "mean_ci_high": high,
                "q25": values.quantile(.25), "q75": values.quantile(.75),
                "higher": int((values > 0).sum()), "same": int((values == 0).sum()),
                "lower": int((values < 0).sum()),
            })
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(summary)


def run_sensitivity(output: Path, first_seed: int = 200, seeds: int = 30,
                    *, save_runs: bool = False) -> pd.DataFrame:
    """成对运行干预。默认仅输出分析表，--save-runs 可额外保存逐次完整轨迹。"""
    if type(first_seed) is not int or first_seed < 0 or type(seeds) is not int or seeds < 1:
        raise ValueError("起始种子须为非负整数，种子数量须为正整数")
    if first_seed < 54 and first_seed + seeds > 42:
        raise ValueError("测试种子不得与训练种子 42 至 53 重叠")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("请使用新目录或空目录，保留原有实验")
    output.mkdir(parents=True, exist_ok=True)
    models = train_baselines()
    runs, strategies, forecasts = [], [], []
    for seed in range(first_seed, first_seed + seeds):
        schedule = None
        zero_fee = None
        for label, scenario in SCENARIOS.items():
            config = study_config(scenario.rules, seed, 100)
            experiment = f"{label}-{seed}"
            result = run_simulation(config, experiment, strategy_factory=scenario.strategy)
            if schedule is not None and schedule != result.arrival_orders:
                raise RuntimeError("同种子不同条件的入簿顺序不一致")
            schedule = result.arrival_orders
            if label == "free":
                zero_fee = result
            elif label == "free_passive":
                if (zero_fee is None or zero_fee.actions != result.actions or zero_fee.states != result.states):
                    raise RuntimeError("零费率下两组动作或经济状态不一致")
            events, states, transitions = tables_from_result(result)
            orders = build_order_table(events)
            names = {i: type(scenario.strategy(i)).__name__ for i in range(1, config.num_agents + 1)}
            if save_runs:
                folder = output / "runs" / experiment
                export_tables(events, states, transitions, folder, orders=orders)
                export_experiment_metadata(folder, config, experiment, {str(i): n for i, n in names.items()},
                                           {"signal": 0, "behavior": scenario.behavior})
            metrics, rates, scores = analyze_run(result, orders, states, names, models)
            key = {"experiment_id": experiment, "seed": seed, "scenario": label}
            runs.append({**key, **metrics})
            strategies.extend({**key, **row} for row in rates)
            forecasts.extend({**key, **row} for row in scores)

    trials = pd.DataFrame(runs)
    by_strategy = pd.DataFrame(strategies)
    scores = pd.DataFrame(forecasts)
    paired, effects = paired_effects(trials)
    summary = trials.groupby("scenario", sort=False)[list(METRICS)].mean().reset_index()
    rates = by_strategy.groupby(["scenario", "strategy"], as_index=False)[
        ["participation_pct", "reject_pct", "fill_pct"]].mean()
    grouped = scores.groupby(["scenario", "strategy", "pool"])
    performance = grouped[
        ["accuracy_pct", "always_hold_pct", "vs_hold_pp", "brier"]].mean()
    intervals = [mean_interval(group.vs_hold_pp) for _, group in grouped]
    performance[["vs_hold_ci_low", "vs_hold_ci_high"]] = intervals
    performance = performance.reset_index()
    for filename, table in (("runs", trials), ("strategy_by_seed", by_strategy),
                            ("confusion_by_seed", scores), ("paired", paired), ("effects", effects),
                            ("scenario_summary", summary), ("strategy_summary", rates),
                            ("performance_summary", performance)):
        table.to_csv(output / f"{filename}.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "first_seed": first_seed, "seeds": seeds, "training_seeds": [42, 53],
        "training_rows_per_model": 8640, "steps": 100, "forecast_times": [80, 99],
        "scenarios": {key: asdict(s) for key, s in SCENARIOS.items()},
        "training_rules": {key: asdict(rules) for key, rules in SOURCE.items()},
        "training_rotation": list(SOURCE), "training_times": [0, 59],
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "unit": "test_seed"},
        "contrasts": CONTRASTS, "save_runs": save_runs, "experiments": len(runs),
        "cash_max_error_cents": int(trials.cash_max_error_cents.max()),
        "net_max_error": int(trials.net_max_error.max()),
    }
    (output / "design.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="市场规则单因素与未见策略检验")
    parser.add_argument("--first-seed", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/sensitivity"))
    parser.add_argument("--save-runs", action="store_true", help="同时保存每组四张原始表与配置")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    try:
        report = run_sensitivity(args.output, args.first_seed, args.seeds, save_runs=args.save_runs)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.no_plots and find_spec("matplotlib") is not None:
        from visualization import plot_sensitivity

        plot_sensitivity(args.output)
    print(report[["scenario", "volume", "reject_pct", "fill_pct", "accuracy_gain_pp"]].round(3).to_string(index=False))
    print(f"输出目录 {args.output.resolve()}")

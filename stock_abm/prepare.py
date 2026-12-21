"""神经网络之前的数据准备。可用普通 CPU 从头生成实验、核对事件并计算基线。"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from config import BookRules
from dataset import (book_table, build_order_table, export_experiment_metadata,
                     export_tables, tables_from_result)
from replay import audit
from representation import behavior_samples, behavior_xy
from sensitivity import mean_interval
from strategy import ManagedStrategy, heterogeneous_strategy
from simulation import run_simulation
from study import SOURCE, TARGET, DirectionTable, study_config


# 每条轨迹只属于一个集合，不把同一时点的不同投资者拆开。
WINDOWS = {"train": (0, 60), "validation": (60, 80), "test": (80, 100)}
BOOK = BookRules(ttl_steps=5, session_steps=20)
REGIMES = {name: replace(rules, book=BOOK) for name, rules in (SOURCE | TARGET).items()}
# 相同股票条件下只改变参考价周期或委托有效期。
REGIMES["rolling"] = replace(TARGET["unseen"], book=BookRules(1, 1))
REGIMES["fixed"] = replace(TARGET["unseen"], book=BookRules(1, 20))
TESTS = (*TARGET, "rolling", "fixed")
KEY = ["experiment_id", "time", "agent_id"]


def generate(output: Path, counts: tuple[int, int, int], save_runs: bool) -> pd.DataFrame:
    """三组独立种子。验证集仅含股票源规则，目标集完全不进入拟合。"""
    samples, summary = [], []
    for split, start_seed, count in zip(WINDOWS, (300, 330, 360), counts):
        start, stop = WINDOWS[split]
        for index in range(count):
            seed = start_seed + index
            schedule = None
            for name in (TESTS if split == "test" else SOURCE):
                config = study_config(REGIMES[name], seed, 100)
                experiment = f"{split}-{name}-{seed}"
                result = run_simulation(config, experiment,
                                        strategy_factory=lambda i: ManagedStrategy(heterogeneous_strategy(i)))
                if schedule is not None and result.arrival_orders != schedule:
                    raise RuntimeError("同一种子下的处理顺序不匹配")
                schedule = result.arrival_orders
                events, states, changes = tables_from_result(result)
                orders = build_order_table(events, book_mode=True)
                checks = audit(events, states, config.rules)
                if save_runs or index == 0:
                    folder = output / "runs" / experiment
                    export_tables(events, states, changes, folder, orders=orders)
                    names = {str(i): type(heterogeneous_strategy(i)).__name__ for i in range(1, config.num_agents + 1)}
                    export_experiment_metadata(folder, config, experiment, names, {"signal": 0, "managed": True})
                    checks.to_csv(folder / "audit.csv", index=False, encoding="utf-8-sig")

                data = behavior_samples(result)
                part = data.loc[data.time.between(start, stop - 1)].copy()
                part["seed"], part["split"], part["scenario"] = seed, split, name
                part["train_single"] = split == "train" and name == "base"
                part["train_multi"] = split == "train" and name == tuple(SOURCE)[index % len(SOURCE)]
                samples.append(part)
                book = book_table(states).iloc[start:stop]
                price = changes.iloc[start:stop]
                pct = (price.next_price_cents - price.state_price_cents).abs() / price.state_price_cents
                event_counts = events.event_type.value_counts()
                summary.append({
                    "experiment_id": experiment, "split": split, "scenario": name, "seed": seed,
                    "time_start": start, "time_stop_exclusive": stop, "rows": len(part),
                    "price_hold_mae_bps": float(pct.mean() * 10000),
                    "no_two_sided_pct": float((1 - book.two_sided).mean() * 100),
                    "empty_pct": float((book.open_orders == 0).mean() * 100),
                    "mean_spread_bps": float(book.relative_spread.mean() * 10000),
                    "active_steps": int((price.next_volume > 0).sum()),
                    "window_volume": int(price.next_volume.sum()),
                    "full_trades": int(checks.trade_count.sum()),
                    "full_cash_max_error_cents": int((states.total_cash_cents - states.total_cash_cents[0]).abs().max()),
                    "full_position_max_error": int((states.total_shares - states.total_shares[0]).abs().max()),
                    "replayed_steps": len(checks) - 1,
                    **{"full_" + k: int(event_counts.get(k, 0)) for k in
                       ["order_cancelled", "order_replaced", "order_expired", "order_risk_cancelled",
                        "order_control_rejected", "order_rejected"]},
                })
    dataset = pd.concat(samples, ignore_index=True)
    dataset.to_csv(output / "behavior_samples.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(output / "runs.csv", index=False, encoding="utf-8-sig")
    return dataset


def validate_samples(data: pd.DataFrame) -> None:
    """核对完整时段、角色、主体、标签与两个等量训练方案。"""
    if (data.empty or data[KEY + ["seed", "scenario", "split"]].isna().any().any()
            or set(data.split) != set(WINDOWS) or data.duplicated(KEY).any()
            or data.groupby("seed").split.nunique().max() != 1
            or data.groupby(["seed", "scenario"]).experiment_id.nunique().max() != 1
            or data.groupby("experiment_id").seed.nunique().max() != 1
            or data.groupby("experiment_id").scenario.nunique().max() != 1):
        raise ValueError("样本标识或种子隔离失败")
    for name, (start, stop) in WINDOWS.items():
        part = data.loc[data.split == name]
        scenarios = TESTS if name == "test" else tuple(SOURCE)
        if (set(part.scenario) != set(scenarios)
                or not part.time.isin(range(start, stop)).all()
                or not part.agent_id.isin(range(1, 13)).all()
                or part.duplicated(["seed", "scenario", "time", "agent_id"]).any()
                or len(part) != part.seed.nunique() * len(scenarios) * (stop - start) * 12):
            raise ValueError(f"{name} 场景、时间窗口或同步决策不完整")
    train = data.split == "train"
    if (not data.train_single.eq(train & data.scenario.eq("base")).all()
            or not data.train_multi.eq(train & data.scenario.eq((data.seed % len(SOURCE)).map(
                dict(enumerate(SOURCE))))).all() or data.train_single.sum() != data.train_multi.sum()):
        raise ValueError("训练方案标记或预算异常")
    if (not data.y_operation.isin(range(4)).all() or not data.y_side.isin([-1, 0, 1]).all()
            or not data.y_side.ne(0).eq(data.y_has_order).all()
            or not data.y_operation.isin([1, 3]).eq(data.y_has_order).all()):
        raise ValueError("方向、申报掩码或撤改标签异常")
    for proportional in (True, False):
        x, y = behavior_xy(data, proportional=proportional)
        if not np.isfinite(x.to_numpy(dtype=float)).all() or not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError("存在缺失或非有限的模型输入与目标")


def make_arrays(data: pd.DataFrame, output: Path) -> None:
    """每种表征都保留独立的训练均值与标准差。未变化的列按标准差 1 处理。"""
    validate_samples(data)
    arrays = {}
    for label, mask in (("single", data.train_single), ("multi", data.train_multi),
                        ("validation", data.split == "validation"), ("test", data.split == "test")):
        arrays["idx_" + label] = np.flatnonzero(mask.to_numpy())
    for proportional in (True, False):
        for rules in (True, False):
            variant = ("ratio" if proportional else "raw") + ("_rules" if rules else "_plain")
            x, y = behavior_xy(data, proportional=proportional, include_rules=rules)
            matrix = x.to_numpy(dtype=np.float64)
            arrays["X_" + variant] = matrix
            arrays["names_" + variant] = np.array(x.columns.tolist(), dtype=str)
            for pool in ("single", "multi"):
                fit = matrix[arrays["idx_" + pool]]
                arrays[f"mean_{pool}_{variant}"] = fit.mean(axis=0)
                scale = fit.std(axis=0)
                arrays[f"scale_{pool}_{variant}"] = np.where(scale > 1e-12, scale, 1.0)
    arrays["Y"] = y.to_numpy(dtype=np.float64)
    arrays["targets"] = np.array(y.columns.tolist(), dtype=str)
    np.savez_compressed(output / "ready.npz", **arrays)
    data[KEY + ["seed", "scenario", "split", "train_single", "train_multi"]].to_csv(
        output / "sample_index.csv", index=False, encoding="utf-8-sig")


def load_split(path: Path, pool: str, variant: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """返回已按选定训练集参数标准化的 X 和未经归一化的标签矩阵 Y。"""
    if (pool not in ("single", "multi") or split not in WINDOWS
            or variant not in ("ratio_rules", "ratio_plain", "raw_rules", "raw_plain")):
        raise ValueError("训练方案、特征版本或数据分区无效")
    with np.load(path, allow_pickle=False) as z:
        subset = z["idx_" + (pool if split == "train" else split)]
        x = z["X_" + variant][subset]
        continuous = (x - z[f"mean_{pool}_{variant}"]) / z[f"scale_{pool}_{variant}"]
        return continuous, z["Y"][subset]


def verify_data(output: Path) -> int:
    """从磁盘独立读取行为表、索引与矩阵，逐行核对特征、标签和训练统计量。"""
    data = pd.read_csv(output / "behavior_samples.csv")
    validate_samples(data)
    manifest = json.loads((output / "manifest.json").read_text("utf-8"))
    if data.split.value_counts().to_dict() != manifest["rows_by_split"]:
        raise ValueError("分区行数与清单不一致")
    index = pd.read_csv(output / "sample_index.csv")
    expected = data[KEY + ["seed", "scenario", "split", "train_single", "train_multi"]]
    if not expected.equals(index):
        raise ValueError("样本索引与行为表不一致")
    with np.load(output / "ready.npz", allow_pickle=False) as z:
        for split in WINDOWS:
            if split != "train":
                np.testing.assert_array_equal(z["idx_" + split], np.flatnonzero(data.split == split))
        for variant in ("ratio_rules", "ratio_plain", "raw_rules", "raw_plain"):
            x, y = behavior_xy(data, proportional=variant.startswith("ratio"), include_rules=variant.endswith("rules"))
            np.testing.assert_array_equal(z["names_" + variant], x.columns.to_numpy())
            np.testing.assert_array_equal(z["targets"], y.columns.to_numpy())
            # CSV 小数文本读回时可能有末位舍入。整数类字段的容差远小于一个最小单位。
            np.testing.assert_allclose(z["X_" + variant], x.to_numpy(float), rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(z["Y"], y.to_numpy(float), rtol=1e-14, atol=1e-15)
            for pool in ("single", "multi"):
                mask = data["train_" + pool]
                np.testing.assert_array_equal(z["idx_" + pool], np.flatnonzero(mask))
                train = x.loc[mask].to_numpy(float)
                # 不同内存布局下的浮点求和顺序可能不同。
                scale = train.std(axis=0)
                np.testing.assert_allclose(z[f"mean_{pool}_{variant}"], train.mean(axis=0), rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(z[f"scale_{pool}_{variant}"], np.where(scale > 1e-12, scale, 1.0),
                                           rtol=1e-10, atol=1e-12)
    return len(data)


def _score(y: np.ndarray, probabilities: np.ndarray) -> dict:
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("方向概率无效")
    prediction = probabilities.argmax(axis=1)
    truth = np.eye(3)[y]
    return {
        "accuracy_pct": 100 * float((prediction == y).mean()),
        "brier": float(np.square(probabilities - truth).sum(axis=1).mean()),
        **{f"pred_{name}": float((prediction == i).mean())
           for i, name in enumerate(("sell", "no_quote", "buy"))},
        **{f"recall_{name}": float((prediction[y == i] == i).mean()) if np.any(y == i) else np.nan
           for i, name in enumerate(("sell", "no_quote", "buy"))},
    }


@dataclass(frozen=True)
class DirectionRidge:
    """三列独热目标的闭式岭回归。调用方只能传入所选训练行拟合。"""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, observed: np.ndarray, sides: np.ndarray) -> "DirectionRidge":
        if (not len(observed) or len(observed) != len(sides) or not np.isin(sides, [-1, 0, 1]).all()
                or not np.isfinite(observed).all()):
            raise ValueError("方向训练样本不完整")
        mean, scale = observed.mean(axis=0), observed.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1)
        fit = (observed - mean) / scale
        truth = np.eye(3)[sides.astype(int) + 1]
        strength = .01 * len(fit)
        weights = np.linalg.solve(fit.T @ fit + strength * np.eye(fit.shape[1]), fit.T @ truth)
        return cls(mean, scale, weights, truth.mean(axis=0))

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.scale
        scores = np.maximum(z @ self.weights + self.intercept, 0)
        return scores / scores.sum(axis=1, keepdims=True)


def baselines(data: pd.DataFrame, output: Path) -> None:
    """在固定划分上比较频率、惯性和闭式线性回归。禁止用测试标签拟合或选参。"""
    validate_samples(data)
    data = data.reset_index(drop=True)
    rows, shifts = [], []
    for pool in ("single", "multi"):
        selected = data["train_" + pool]
        train = data.loc[selected]
        model = DirectionTable(train)
        variants = {}
        for proportional in (True, False):
            for include_rules in (True, False):
                key = ("ratio" if proportional else "raw") + ("_rules" if include_rules else "_plain")
                frame = behavior_xy(data, proportional=proportional, include_rules=include_rules)[0]
                x = frame.to_numpy(float)
                observed = x[selected]
                ridge = DirectionRidge.fit(observed, train.y_side.to_numpy())
                variants[key] = ridge.predict(x)
                # 分解截断、归一化之前的买卖得分差。只作诊断，不用于筛除测试样本或重拟合。
                if key == "ratio_rules":
                    z = (x - ridge.mean) / ridge.scale
                    weights = ridge.weights
                    for scenario, group in data[data.split == "test"].groupby("scenario"):
                        target = x[group.index]
                        mean_z = z[group.index].mean(axis=0)
                        lower, upper = observed.min(axis=0), observed.max(axis=0)
                        outside = ((target < lower) | (target > upper)).mean(axis=0)
                        for j, feature in enumerate(frame.columns):
                            shifts.append({"pool": pool, "scenario": scenario, "feature": feature,
                                           "train_min": lower[j], "train_max": upper[j],
                                           "target_mean": target[:, j].mean(), "outside_rate": outside[j],
                                           "mean_buy_minus_sell": mean_z[j] * (weights[j, 2] - weights[j, 0])})
        evaluation = data[data.split != "train"]
        for (split, scenario, seed), part in evaluation.groupby(["split", "scenario", "seed"]):
            y = part.y_side.to_numpy(dtype=int) + 1
            probs = {
                "always_no_quote": np.tile([0., 1., 0.], (len(y), 1)),
                "frequency": np.tile(model.history, (len(y), 1)),
                "repeat": np.eye(3)[part.x_previous_side.to_numpy(dtype=int) + 1],
                "conditional": model.predict(part),
                **{"ridge_" + k: v[part.index] for k, v in variants.items()},
            }
            for method, prob in probs.items():
                rows.append({"pool": pool, "split": split, "scenario": scenario, "seed": seed,
                             "method": method, "rows": len(y), **_score(y, prob)})
    scores = pd.DataFrame(rows)
    pd.DataFrame(shifts).to_csv(output / "feature_shift.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(output / "scores_by_seed.csv", index=False, encoding="utf-8-sig")
    summary = scores.groupby(["pool", "split", "scenario", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), accuracy_pct=("accuracy_pct", "mean"), brier=("brier", "mean"),
        brier_std=("brier", "std"), recall_sell=("recall_sell", "mean"),
        recall_no_quote=("recall_no_quote", "mean"), recall_buy=("recall_buy", "mean"),
        pred_sell=("pred_sell", "mean"), pred_no_quote=("pred_no_quote", "mean"), pred_buy=("pred_buy", "mean"))
    summary.to_csv(output / "baseline_summary.csv", index=False, encoding="utf-8-sig")
    paired_contrasts(scores).to_csv(output / "paired.csv", index=False, encoding="utf-8-sig")


def paired_contrasts(scores: pd.DataFrame) -> pd.DataFrame:
    """按相同测试种子配对。准确率上升或 Brier 下降都记作正向改善。"""
    rows = []
    for scenario, part in scores[scores.split == "test"].groupby("scenario"):
        for metric, sign in (("accuracy_pct", 1), ("brier", -1)):
            table = part.pivot(index="seed", columns=["pool", "method"], values=metric)
            for name, baseline in (("add_rules", ("multi", "ridge_ratio_plain")),
                                   ("use_ratios", ("multi", "ridge_raw_rules")),
                                   ("multi_training", ("single", "ridge_ratio_rules")),
                                   ("vs_conditional", ("multi", "conditional"))):
                benefit = sign * (table["multi", "ridge_ratio_rules"] - table[baseline])
                if benefit.isna().any():
                    raise ValueError("对照组未按测试种子配对")
                low, high = mean_interval(benefit)
                rows.append({"scenario": scenario, "contrast": name, "metric": metric, "seeds": len(benefit),
                             "improvement": benefit.mean(), "low95": low, "high95": high,
                             "worse_seeds": int((benefit < 0).sum())})
    return pd.DataFrame(rows)


BUCKETS = ("ask_only", "ask_heavy", "balanced", "bid_heavy", "bid_only", "empty")


def imbalance_analysis(data: pd.DataFrame, output: Path) -> pd.DataFrame:
    """用 t 时点开盘五档解释 t→t+1 的申报倾向。空簿、单边和双边分别统计。"""
    test = data.loc[data.split == "test"].copy()
    test["bucket"] = np.select([
        test.x_has_depth.eq(0), test.x_bid_depth.eq(0), test.x_ask_depth.eq(0),
        test.x_imbalance.lt(-.2), test.x_imbalance.gt(.2)],
        ["empty", "ask_only", "bid_only", "ask_heavy", "bid_heavy"], default="balanced")
    test["buy"], test["sell"] = test.y_side.eq(1), test.y_side.eq(-1)
    test["cancel"] = test.y_operation.eq(2)
    test["no_quote"] = test.y_side.eq(0)
    test["replace"] = test.y_operation.eq(3)
    summaries = []
    for segment, group in (("all", test), ("no_live_order", test.loc[test.x_live == 0])):
        table = group.groupby(["scenario", "bucket"], as_index=False).agg(
            decisions=("agent_id", "size"), seeds=("seed", "nunique"), buy_rate=("buy", "mean"),
            sell_rate=("sell", "mean"), no_quote_rate=("no_quote", "mean"),
            cancel_rate=("cancel", "mean"), replace_rate=("replace", "mean"))
        summaries.append(table.assign(segment=segment))
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(output / "imbalance.csv", index=False, encoding="utf-8-sig")
    stats = pd.read_csv(output / "runs.csv")
    by_scenario = stats.loc[stats.split == "test"].groupby("scenario", as_index=False).agg(
        seeds=("seed", "size"), no_two_sided_pct=("no_two_sided_pct", "mean"), empty_pct=("empty_pct", "mean"),
        mean_spread_bps=("mean_spread_bps", "mean"), active_steps=("active_steps", "mean"),
        window_volume=("window_volume", "mean"), price_hold_mae_bps=("price_hold_mae_bps", "mean"))
    by_scenario.to_csv(output / "liquidity.csv", index=False, encoding="utf-8-sig")
    return result


def finalize(data: pd.DataFrame, output: Path, counts: tuple[int, int, int], save_runs: bool) -> None:
    make_arrays(data, output)
    baselines(data, output)
    imbalance_analysis(data, output)
    from fields import dictionary

    dictionary(data).to_csv(output / "dictionary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "seed_counts": dict(zip(WINDOWS, counts)), "seed_starts": [300, 330, 360],
        "windows_start_stop": WINDOWS, "steps": 100, "agents": 12, "save_runs": save_runs,
        "scenarios": {key: asdict(regime) for key, regime in REGIMES.items()},
        "rows_by_split": data.split.value_counts().to_dict(),
        "single_train_rows": int(data.train_single.sum()), "multi_train_rows": int(data.train_multi.sum()),
        "targets": {"side": [-1, 0, 1], "operation": ["hold", "submit", "cancel", "replace"]},
        "scaler": "fit on the selected training rows only, population std, constant scale=1",
        "baselines": ["always_no_quote", "frequency", "repeat", "conditional", "ridge"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare(output: Path, *, quick: bool = False, save_runs: bool = False, plots: bool = True) -> None:
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("请为新实验指定一个空目录")
    output.mkdir(parents=True, exist_ok=True)
    counts = (3, 1, 1) if quick else (12, 6, 20)
    data = generate(output, counts, save_runs)
    finalize(data, output, counts, save_runs)
    verify_data(output)
    if plots and find_spec("matplotlib") is not None:
        from visualization import plot_imbalance
        plot_imbalance(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成跨步订单簿训练前数据与非神经网络基线")
    parser.add_argument("--output", type=Path, default=Path("results/prepared"))
    parser.add_argument("--quick", action="store_true", help="小样本检查，不用于正式推断")
    parser.add_argument("--save-runs", action="store_true", help="保留全部原始轨迹，默认每组只留首个种子")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="只核对已有的样本、索引和矩阵，不生成新实验")
    args = parser.parse_args()
    try:
        if args.verify_only:
            print(f"样本、划分、标签和标准化核对通过，共 {verify_data(args.output):,} 行。")
            raise SystemExit(0)
        prepare(args.output, quick=args.quick, save_runs=args.save_runs, plots=not args.no_plots)
    except (ValueError, AssertionError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"已生成行为样本、预处理参数、评分和订单簿分析。输出目录 {args.output.resolve()}")

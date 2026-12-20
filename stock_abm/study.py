"""第一阶段实验。运行股票训练组、未见规则与类期货测试组，输出可复核的基础对照。"""

import argparse
import json
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config, MarketRules
from dataset import build_order_table, export_experiment_metadata, export_tables, tables_from_result
from representation import FEATURES, TARGETS, behavior_samples
from simulation import run_simulation
from strategy import heterogeneous_strategy


# 股票训练只改变一个条件。目标组先换参数，再开放净空头，最后更换结算方式。
SOURCE = {
    "base": MarketRules(price_limit_bps=200),
    "fee": MarketRules(price_limit_bps=200, fee_bps=40),
    "tight": MarketRules(price_limit_bps=100),
}
TARGET = {
    "seen": SOURCE["base"],
    "unseen": MarketRules(price_limit_bps=150, fee_bps=20),
    "short_stock": MarketRules(True, 100, 150, 20),
    "contract": MarketRules(True, 100, 150, 20, 2_000),
}


def study_config(rules: MarketRules, seed: int, steps: int) -> Config:
    """12 人、每类 3 人。两个市场按每人初始权益 20000 分配平。"""
    contract = rules.margin_bps is not None
    return Config(num_agents=12, seed=seed, steps=steps, arrival_mode="random",
                  initial_price_cents=1_000, initial_shares=0 if contract else 10,
                  initial_cash_cents=20_000 if contract else 10_000,
                  asset_id="LINEAR" if contract else "STK1", rules=rules)


def split_samples(data: pd.DataFrame, scenario: str, seed: int, first_seed: int,
                  steps: int) -> pd.DataFrame:
    """按完整时间步分段，同步决策不会跨集合。目标环境早期轨迹只预热。"""
    frame = data.copy()
    frame["seed"] = seed
    frame["scenario"] = scenario
    t = frame["time"]
    if scenario in SOURCE:
        frame["split"] = np.where(t < steps * 3 // 5, "train",
                                  np.where(t < steps * 4 // 5, "validation", "source_check"))
    elif scenario in TARGET:
        frame["split"] = np.where(t < steps * 4 // 5, "warmup", "test")
    else:
        raise ValueError("未知实验场景")
    # 每个种子在每个训练方案中只贡献一条轨迹，两组具有完全相同的训练行数。
    selected = tuple(SOURCE)[(seed - first_seed) % len(SOURCE)]
    frame["train_single"] = (frame["split"] == "train") & (scenario == "base")
    frame["train_multi"] = (frame["split"] == "train") & (scenario == selected)
    return frame


def _direction_counts(data: pd.DataFrame) -> np.ndarray:
    # 类别顺序为卖、持有、买。每类加一次伪计数，避免概率为零。
    return np.bincount(data["y_side"].to_numpy(dtype=int) + 1, minlength=3) + 1


def _context(data: pd.DataFrame) -> np.ndarray:
    """简单条件频率表，仅用上一动作、最近涨跌和偏离均值的方向。"""
    return (9 * data.x_previous_side + 3 * np.sign(data.x_return) + np.sign(data.x_mean_gap)).to_numpy()


class DirectionTable:
    """只根据训练集估计三类行为概率。在新场景中保持概率表固定。"""

    def __init__(self, train: pd.DataFrame) -> None:
        if train.empty or not train.split.eq("train").all() or not set(train.scenario).issubset(SOURCE):
            raise ValueError("条件频率表只接受股票训练集")
        counts = _direction_counts(train)
        self.history = counts / counts.sum()
        self.conditioned = {}
        for key, part in train.groupby(_context(train)):
            count = _direction_counts(part)
            self.conditioned[key] = count / count.sum()

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return np.array([self.conditioned.get(key, self.history) for key in _context(data)])


def evaluate(samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按目标种子分别评分。测试时只读既有历史，不滚动生成新状态。"""
    test = samples.loc[samples.split == "test"]
    if test.empty or not set(test.scenario).issubset(TARGET):
        raise ValueError("测试样本不存在或包含错误场景")
    per_seed = []
    for pool in ("single", "multi"):
        train = samples.loc[samples["train_" + pool]]
        if (train.empty or not train.split.eq("train").all() or not set(train.scenario).issubset(SOURCE)
                or set(train.seed) & set(test.seed) or train.time.max() >= test.time.min()):
            raise ValueError("训练与测试存在种子、规则或时间污染")
        model = DirectionTable(train)
        for (scenario, seed), group in test.groupby(["scenario", "seed"]):
            y = group.y_side.to_numpy(dtype=int) + 1
            distributions = {
                "frequency": np.tile(model.history, (len(group), 1)),
                "repeat_side": np.eye(3)[group.x_previous_side.to_numpy(dtype=int) + 1],
                "conditional_count": model.predict(group),
            }
            for method, prob in distributions.items():
                # 多分类 Brier 分数取三个类别误差平方和的样本平均，越小越好。
                per_seed.append({
                    "pool": pool, "scenario": scenario, "seed": seed, "method": method,
                    "training_rows": 0 if method == "repeat_side" else len(train),
                    "test_rows": len(group), "accuracy": float((prob.argmax(axis=1) == y).mean()),
                    "brier": float(np.square(prob - np.eye(3)[y]).sum(axis=1).mean()),
                })
    scores = pd.DataFrame(per_seed)
    summary = scores.groupby(["pool", "scenario", "method"], as_index=False).agg(
        seeds=("seed", "nunique"), training_rows=("training_rows", "first"),
        accuracy=("accuracy", "mean"), brier=("brier", "mean"), brier_sd=("brier", "std"))
    return scores, summary


def paired_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """先对齐场景与种子再相减，保留每次变差的记录。"""
    chosen = scores.loc[scores.method == "conditional_count"]
    paired = chosen.pivot(index=["scenario", "seed"], columns="pool", values=["accuracy", "brier"])
    if paired.isna().any().any():
        raise ValueError("单规则与多规则结果未配对")
    delta = pd.DataFrame({
        "accuracy_delta_pp": 100 * (paired["accuracy", "multi"] - paired["accuracy", "single"]),
        "brier_delta": paired["brier", "multi"] - paired["brier", "single"],
    })
    return delta.reset_index()


def run_study(output: Path, *, steps: int = 100, first_seed: int = 42,
              source_seeds: int = 12, test_seeds: int = 6, test_first_seed: int | None = None) -> pd.DataFrame:
    """各训练种子跑 3 种股票规则，各独立测试种子跑 4 种规则。"""
    if (any(type(x) is not int for x in (steps, first_seed, source_seeds, test_seeds))
            or steps < 5 or first_seed < 0 or source_seeds < 3 or source_seeds % 3 or test_seeds < 1):
        raise ValueError("至少 5 步，起始种子非负，训练种子数须为 3 的正倍数，测试种子数须为正")
    if test_first_seed is None:
        test_first_seed = first_seed + source_seeds
    if type(test_first_seed) is not int or test_first_seed < first_seed + source_seeds:
        raise ValueError("测试种子必须与训练种子分离，且在训练种子区间之后")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("请提供空目录，以免覆盖已有实验")
    output.mkdir(parents=True, exist_ok=True)
    samples, runs = [], []
    for index in range(source_seeds + test_seeds):
        seed = first_seed + index if index < source_seeds else test_first_seed + index - source_seeds
        for scenario, rules in (SOURCE if index < source_seeds else TARGET).items():
            config = study_config(rules, seed, steps)
            name = f"{scenario}-{seed}"
            result = run_simulation(config, name, strategy_factory=heterogeneous_strategy)
            events, states, transitions = tables_from_result(result)
            orders = build_order_table(events)
            folder = output / "runs" / name
            export_tables(events, states, transitions, folder, orders=orders)
            strategies = {str(i): type(heterogeneous_strategy(i)).__name__ for i in range(1, config.num_agents + 1)}
            export_experiment_metadata(folder, config, name, strategies, {"signal": 0})
            data = split_samples(behavior_samples(result), scenario, seed, first_seed, steps)
            samples.append(data)
            # 按原始账户列和逐单手续费独立复算总量，不依赖市场的汇总字段。
            fees = states.get("fee_account_cents", pd.Series(0, index=states.index))
            cash = states.filter(regex=r"^a[0-9]+_cash_cents$").sum(axis=1) + fees
            positions = states.filter(regex=r"^a[0-9]+_shares$").sum(axis=1)
            cash_error = int((cash - config.num_agents * config.initial_cash_cents).abs().max())
            position_error = int((positions - config.num_agents * config.initial_shares).abs().max())
            if (cash_error or position_error or orders.fee_cents.sum() != fees.iloc[-1]
                    or not orders.fee_cents.eq(orders.filled_amount_cents.map(rules.fee)).all()):
                raise RuntimeError(f"{name} 的现金、净头寸或手续费对账失败")
            # 状态保持基线只预测下一步价格不变。按时间步计量，不将同一价格重复算 12 次。
            last = transitions.loc[transitions.time >= steps * 4 // 5]
            error = (last.next_price_cents - last.state_price_cents).abs() / last.state_price_cents
            runs.append({
                "experiment_id": name, "scenario": scenario, "seed": seed,
                "is_target": int(scenario in TARGET), "steps": steps,
                "cash_max_error_cents": cash_error, "net_position_max_error": position_error,
                "fee_account_cents": int(fees.iloc[-1]), "trades": int(states.trade_count.sum()),
                "rejections": int(orders.accepted.eq(0).sum()),
                "margin_reductions": int(events.event_type.eq("margin_reduction").sum()),
                "last_fifth_price_hold_mae_bps": float(error.mean() * 10_000),
                "last_fifth_action_rate": float(data.loc[data.time >= steps * 4 // 5, "y_has_order"].mean()),
            })
    dataset = pd.concat(samples, ignore_index=True)
    scores, summary = evaluate(dataset)
    for name, table in [("behavior_samples", dataset), ("runs", pd.DataFrame(runs)),
                        ("scores_by_seed", scores), ("baseline_summary", summary),
                        ("paired_scores", paired_scores(scores))]:
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "steps": steps, "first_seed": first_seed, "source_seeds": source_seeds, "test_seeds": test_seeds,
        "test_first_seed": test_first_seed,
        "rules": {k: asdict(v) for k, v in (SOURCE | TARGET).items()},
        "features": list(FEATURES), "targets": list(TARGETS), "rows": len(dataset),
        "split_counts": dataset.split.value_counts().to_dict(),
        "train_single": int(dataset.train_single.sum()), "train_multi": int(dataset.train_multi.sum()),
        "multi_rotation": list(SOURCE), "sample_unit": "agent_decision",
    }
    (output / "study.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多规则预实验、行为样本与基础对照")
    parser.add_argument("--output", type=Path, default=Path("results/study"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--source-seeds", type=int, default=12)
    parser.add_argument("--test-seeds", type=int, default=6)
    parser.add_argument("--test-first-seed", type=int, help="独立测试种子起点，可跳过已用于调试的区间")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    try:
        table = run_study(args.output, steps=args.steps, first_seed=args.first_seed,
                          source_seeds=args.source_seeds, test_seeds=args.test_seeds,
                          test_first_seed=args.test_first_seed)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.no_plots and find_spec("matplotlib") is not None:
        from visualization import plot_study

        plot_study(pd.read_csv(args.output / "paired_scores.csv"), args.output)
    print(table.round(4).to_string(index=False))
    print(f"已写入 {args.output.resolve()}")

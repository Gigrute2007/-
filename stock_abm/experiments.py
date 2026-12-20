"""相同种子下比较外部冲击与入簿顺序，输出每次实验及配对差值。"""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

from config import Config, MarketRules
from dataset import build_order_table, export_experiment_metadata, export_tables, tables_from_result
from simulation import default_strategy, run_simulation, shock_environment


METRICS = (
    "rule_buy_requested_shares", "rule_sell_requested_shares",
    "buy_accepted_shares", "sell_accepted_shares", "buy_fill_rate", "sell_fill_rate",
    "buy_expired_shares", "sell_expired_shares", "rejected_orders",
    "volume_shares", "trade_count", "price_change_cents", "rule_net_holding_change_shares",
)


def summarize_window(
    states: pd.DataFrame, orders: pd.DataFrame, start: int, end: int, num_agents: int,
) -> dict:
    """统计决策时点 [start, end)；对应成交的事件时间戳为 start+1 至 end。"""
    window = orders.loc[(orders["timestamp"] > start) & (orders["timestamp"] <= end)]
    completed = states.loc[(states["time"] > start) & (states["time"] <= end)]
    opening = states.loc[states["time"] == start].iloc[0]
    closing = states.loc[states["time"] == end].iloc[0]
    volume = int(completed["volume"].sum())
    metrics = {
        "volume_shares": volume,
        "trade_count": int(completed["trade_count"].sum()),
        "price_change_cents": int(closing["price_cents"] - opening["price_cents"]),
        "rejected_orders": int(window["accepted"].eq(0).sum()),
        "rule_net_holding_change_shares": sum(
            int(closing[f"a{i}_shares"] - opening[f"a{i}_shares"])
            for i in range(2, num_agents + 1, 2)
        ),
    }
    # 默认偶数编号使用目标仓位策略。申报量包含被规则拒绝的有效数量请求。
    for side in ("buy", "sell"):
        attempted = window.loc[window["side"] == side]
        accepted = attempted.loc[attempted["accepted"] == 1]
        rule_orders = attempted.loc[attempted["agent_id"].isin(range(2, num_agents + 1, 2))]
        requested = int(rule_orders["submitted_quantity"].sum())
        submitted = int(accepted["submitted_quantity"].sum())
        filled = int(accepted["filled_quantity"].sum())
        expired = int(accepted["expired_quantity"].sum())
        if filled != volume or submitted != filled + expired:
            raise RuntimeError("订单汇总与市场成交量或余量不一致")
        metrics[f"rule_{side}_requested_shares"] = requested
        metrics[f"{side}_accepted_shares"] = submitted
        metrics[f"{side}_fill_rate"] = filled / submitted if submitted else float("nan")
        metrics[f"{side}_expired_shares"] = expired
    return metrics


def run_comparison(
    config: Config, seeds: Sequence[int], *, shock_start: int, shock_signal: int,
    window_steps: int, output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """以同一批种子运行固定/随机入簿 × 无/有冲击的四种条件。"""
    if config.rules.book:
        raise ValueError("本实验按申报期归组，不能统计跨步成交。持续订单簿实验请使用 prepare.py")
    if config.rules.margin_bps is not None:
        raise ValueError("仓位冲击实验仅适用于股票。类期货请使用 study.py")
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds 必须包含互不重复的非负整数")
    if (type(shock_start) is not int or type(window_steps) is not int
            or shock_start < 0 or window_steps <= 0 or shock_start + window_steps > config.steps):
        raise ValueError("冲击时点和观察窗口必须落在实验步数范围内")
    if type(shock_signal) is not int or shock_signal == 0:
        raise ValueError("对照实验的冲击信号必须为非零整数")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("请为批量实验指定一个空目录，避免混入旧实验")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    paired_rows = []
    end = shock_start + window_steps
    strategy_names = {str(i): type(default_strategy(i)).__name__ for i in range(1, config.num_agents + 1)}
    for seed in seeds:
        outcomes = {}
        for mode in ("fixed", "random"):
            for condition, signal in (("control", 0), ("shock", shock_signal)):
                setting = replace(config, seed=seed, arrival_mode=mode)
                experiment_id = f"seed-{seed}_{mode}_{condition}"
                result = run_simulation(setting, experiment_id,
                                        environment_at=shock_environment(shock_start, signal))
                events, states, transitions = tables_from_result(result)
                orders = build_order_table(events)
                folder = output_dir / "runs" / experiment_id
                export_tables(events, states, transitions, folder, orders=orders)
                export_experiment_metadata(folder, setting, experiment_id, strategy_names,
                                           {"signal": signal, "shock_start": shock_start})
                metrics = summarize_window(states, orders, shock_start, end, config.num_agents)
                outcomes[mode, condition] = metrics
                summary_rows.append({
                    "experiment_id": experiment_id, "seed": seed, "arrival_mode": mode,
                    "condition": condition, "signal": signal, "window_start": shock_start, "window_end": end,
                    **metrics,
                    "final_price_cents": int(states["price_cents"].iloc[-1]),
                    "full_volume_shares": int(states["volume"].sum()),
                    "cash_max_error_cents": int((states["total_cash_cents"] - states["total_cash_cents"].iloc[0]).abs().max()),
                    "shares_max_error": int((states["total_shares"] - states["total_shares"].iloc[0]).abs().max()),
                })

        # 每个差值均在同一随机种子下计算，避免把不同初始随机路径混在一起。
        comparisons = (
            ("shock_effect_fixed", ("fixed", "shock"), ("fixed", "control")),
            ("shock_effect_random", ("random", "shock"), ("random", "control")),
            ("arrival_effect_control", ("random", "control"), ("fixed", "control")),
            ("arrival_effect_shock", ("random", "shock"), ("fixed", "shock")),
        )
        differences = {}
        for name, treatment, control in comparisons:
            differences[name] = {
                metric: outcomes[treatment][metric] - outcomes[control][metric] for metric in METRICS
            }
        differences["interaction"] = {
            metric: differences["shock_effect_random"][metric] - differences["shock_effect_fixed"][metric]
            for metric in METRICS
        }
        paired_rows.extend({"seed": seed, "comparison": name, **delta} for name, delta in differences.items())

    summary = pd.DataFrame(summary_rows)
    paired = pd.DataFrame(paired_rows)
    long = paired.melt(id_vars=["seed", "comparison"], value_vars=METRICS,
                       var_name="metric", value_name="difference")
    aggregated = long.groupby(["comparison", "metric"], sort=False)["difference"].agg(
        n="count", mean="mean", median="median", q25=lambda values: values.quantile(0.25),
        q75=lambda values: values.quantile(0.75),
    ).reset_index()
    for name, table in (
        ("experiment_summary", summary), ("paired_effects", paired), ("effect_summary", aggregated),
    ):
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    return summary, paired, aggregated


def main() -> None:
    parser = argparse.ArgumentParser(description="四组配对实验：有无冲击 × 固定或随机入簿")
    parser.add_argument("--seed-start", type=int, default=42, help="首个种子")
    parser.add_argument("--seeds", type=int, default=20, help="连续种子的数量")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--agents", type=int, default=10)
    parser.add_argument("--shock-start", type=int, default=50)
    parser.add_argument("--signal", type=int, default=5, help="冲击信号（百分点）")
    parser.add_argument("--window", type=int, default=20, help="自冲击时点起统计的步数")
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument("--max-short-shares", type=int, default=0)
    parser.add_argument("--price-limit-bps", type=int)
    parser.add_argument("--fee-bps", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/comparison"))
    parser.add_argument("--no-plots", action="store_true", help="仅导出数据，跳过对照图")
    args = parser.parse_args()
    try:
        rules = MarketRules(args.allow_short, args.max_short_shares, args.price_limit_bps, args.fee_bps)
        config = Config(steps=args.steps, num_agents=args.agents, rules=rules)
        summary, paired, _ = run_comparison(
            config, list(range(args.seed_start, args.seed_start + args.seeds)),
            shock_start=args.shock_start, shock_signal=args.signal, window_steps=args.window,
            output_dir=args.output,
        )
    except ValueError as error:
        parser.error(str(error))
    if not args.no_plots and find_spec("matplotlib") is None:
        print("未安装 Matplotlib，已跳过对照图，全部数据照常导出。")
    elif not args.no_plots:
        from visualization import plot_comparison

        plot_comparison(paired, args.output, start=args.shock_start,
                        end=args.shock_start + args.window, signal=args.signal)
    print(f"完成 {len(summary)} 个实验和 {len(paired)} 组配对差值")
    print(f"结果位于 {args.output.resolve()}")


if __name__ == "__main__":
    main()

"""命令行入口。在本项目目录执行 python main.py 即可运行基准实验。"""

import argparse
from importlib.util import find_spec
from pathlib import Path

from config import BookRules, Config, MarketRules
from dataset import export_experiment_metadata, export_tables, tables_from_result
from simulation import default_strategy, run_simulation, shock_environment
from strategy import ManagedStrategy, heterogeneous_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description="运行单股票多智能体市场，导出逐笔事件与状态转移。")
    defaults = Config()
    parser.add_argument("--steps", type=int, default=defaults.steps, help="离散时间步数")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="非负整数随机种子")
    parser.add_argument("--agents", type=int, default=defaults.num_agents, help="投资者人数")
    parser.add_argument("--arrival-mode", choices=("fixed", "random"), default=defaults.arrival_mode,
                        help="固定按编号入簿，或每步重新随机排列")
    parser.add_argument("--signal", type=int, default=0, help="外部信号（百分点）")
    parser.add_argument("--fee-bps", type=int, default=0, help="买卖双方各自按整单累计成交额缴纳的手续费基点")
    parser.add_argument("--heterogeneous", action="store_true", help="使用随机、追涨、均值回归与成本敏感策略")
    parser.add_argument("--book", action="store_true", help="启用跨步订单簿、委托维护及五档快照")
    parser.add_argument("--ttl-steps", type=int, default=5, help="有效步数，含提交当步")
    parser.add_argument("--session-steps", type=int, default=20, help="固定参考价时段长度")
    parser.add_argument("--shock-start", type=int, default=0, help="从此决策时点起施加信号")
    parser.add_argument("--allow-short", action="store_true", default=defaults.rules.allow_short,
                        help="允许卖空，须同时用 --max-short-shares 指定正整数上限")
    parser.add_argument("--max-short-shares", type=int, default=defaults.rules.max_short_shares,
                        help="允许卖空时每个账户的最大空头股数")
    parser.add_argument("--price-limit-bps", type=int, default=defaults.rules.price_limit_bps,
                        help="相对期初价的涨跌幅限制，1 基点为 0.01%%，省略表示不限")
    parser.add_argument("--experiment-id", default="baseline", help="合并多个实验时请使用不同编号")
    parser.add_argument("--output", type=Path, default=Path("results"), help="本次实验的输出文件夹")
    parser.add_argument("--no-plots", action="store_true", help="只导出数据与实验配置，跳过绘图")
    args = parser.parse_args()
    try:
        rules = MarketRules(allow_short=args.allow_short, max_short_shares=args.max_short_shares,
                            price_limit_bps=args.price_limit_bps, fee_bps=args.fee_bps,
                            book=BookRules(args.ttl_steps, args.session_steps) if args.book else None)
        config = Config(steps=args.steps, seed=args.seed, num_agents=args.agents, rules=rules,
                        arrival_mode=args.arrival_mode)
        if args.shock_start > config.steps or (args.signal and args.shock_start == config.steps):
            raise ValueError("冲击须在最后一次决策时点或之前开始")
        base = heterogeneous_strategy if args.heterogeneous else default_strategy
        strategy_factory = (lambda i: ManagedStrategy(base(i))) if args.book else base
        result = run_simulation(config, args.experiment_id, strategy_factory=strategy_factory,
                                environment_at=shock_environment(args.shock_start, args.signal))
    except ValueError as error:
        parser.error(str(error))

    events, states, transitions = tables_from_result(result)
    export_tables(events, states, transitions, args.output)
    if args.book:
        from replay import audit
        from representation import behavior_samples

        audit(events, states, rules).to_csv(args.output / "audit.csv", index=False, encoding="utf-8-sig")
        behavior_samples(result).to_csv(args.output / "behavior_samples.csv", index=False, encoding="utf-8-sig")
        print(f"逐步回放通过，期末仍在簿 {states.open_orders.iloc[-1]} 张委托")
    if not args.no_plots and find_spec("matplotlib") is None:
        print("未安装 Matplotlib，已跳过绘图，全部数据照常导出。")
    elif not args.no_plots:
        from visualization import plot_results

        plot_results(events, states, args.output)
    # 在 CSV 旁保存复现实验所用的参数、软件版本和决策规则。
    export_experiment_metadata(
        args.output, config, result.experiment_id,
        {str(i): type(base(i)).__name__ for i in range(1, config.num_agents + 1)},
        {"signal": args.signal, "shock_start": args.shock_start},
    )
    cash_error = (states["total_cash_cents"] - states.at[0, "total_cash_cents"]).abs().max()
    share_error = (states["total_shares"] - states.at[0, "total_shares"]).abs().max()
    print(f"实验 {result.experiment_id}，{config.num_agents} 名投资者，{config.steps} 步")
    print(f"产生 {len(events)} 条事件，成交 {states['trade_count'].sum()} 笔，"
          f"累计成交量 {states['volume'].sum()} 股，期末价 {states['price_cents'].iloc[-1]} 分")
    print(f"各步现金总量最大偏差 {cash_error} 分，持股总量最大偏差 {share_error} 股")
    if args.fee_bps:
        print(f"累计手续费 {states['fee_account_cents'].iloc[-1]} 分，已计入市场现金总额")
    print(f"文件已保存至 {args.output.resolve()}")


if __name__ == "__main__":
    main()

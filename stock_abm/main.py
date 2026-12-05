"""命令行入口。在本项目目录执行 python main.py 即可运行基准实验。"""

import argparse
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from config import Config, MarketRules
from dataset import build_tables, export_tables
from simulation import default_strategy, fixed_environment, run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="运行单股票多智能体市场，导出逐笔事件与状态转移。")
    defaults = Config()
    parser.add_argument("--steps", type=int, default=defaults.steps, help="离散时间步数")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="非负整数随机种子")
    parser.add_argument("--agents", type=int, default=defaults.num_agents, help="投资者人数")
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
                            price_limit_bps=args.price_limit_bps)
        config = Config(steps=args.steps, seed=args.seed, num_agents=args.agents, rules=rules)
        result = run_simulation(config, args.experiment_id)
    except ValueError as error:
        parser.error(str(error))

    events, states, transitions = build_tables(
        result.states, result.actions, result.events, result.environments, result.experiment_id,
        rules=result.rules,
    )
    export_tables(events, states, transitions, args.output)
    if not args.no_plots:
        from visualization import plot_results

        plot_results(events, states, args.output)
    # 在 CSV 旁保存复现实验所用的参数、软件版本和决策规则。
    metadata = {
        "experiment_id": result.experiment_id,
        "config": asdict(config),
        "strategy_by_agent": {str(i): type(default_strategy(i)).__name__
                              for i in range(1, config.num_agents + 1)},
        "environment": asdict(fixed_environment(0)),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "matplotlib")},
    }
    (args.output / "experiment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cash_error = (states["total_cash_cents"] - states.at[0, "total_cash_cents"]).abs().max()
    share_error = (states["total_shares"] - states.at[0, "total_shares"]).abs().max()
    print(f"实验 {result.experiment_id}，{config.num_agents} 名投资者，{config.steps} 步")
    print(f"产生 {len(events)} 条事件，成交 {states['trade_count'].sum()} 笔，"
          f"累计成交量 {states['volume'].sum()} 股，期末价 {states['price_cents'].iloc[-1]} 分")
    print(f"各步现金总量最大偏差 {cash_error} 分，持股总量最大偏差 {share_error} 股")
    print(f"文件已保存至 {args.output.resolve()}")


if __name__ == "__main__":
    main()

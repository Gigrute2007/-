"""构造初始市场，将主体的同期决策交给交易所，并收集完整轨迹。"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from agent import Agent
from asset import Stock
from book import depth
from config import ArrivalMode, Config, Environment, MarketRules
from event import EventLog
from market import Market
from margin import MarginMarket
from order import Action
from strategy import DecisionView, RandomStrategy, RuleStrategy, Strategy


@dataclass
class SimulationResult:
    """若运行 T 步，states 有 T+1 项，actions 与 environments 各有 T 项。"""

    experiment_id: str
    states: list[dict[str, int]]
    actions: list[dict[int, Action]]
    events: list[dict[str, object]]
    environments: list[Environment]
    rules: MarketRules = MarketRules()
    arrival_mode: ArrivalMode = "fixed"
    arrival_orders: list[tuple[int, ...]] = field(default_factory=list)


def default_strategy(agent_id: int) -> Strategy:
    """奇数编号随机申报，偶数编号按目标仓位再平衡。"""
    return RandomStrategy() if agent_id % 2 else RuleStrategy()


def fixed_environment(time: int) -> Environment:
    """默认所有时点均使用零信号。替换此函数即可设置已知的外部信息。"""
    return Environment(signal=0)


def shock_environment(start: int, signal: int) -> Callable[[int], Environment]:
    """在决策时点 start 起把外部信号从 0 改为 signal。"""
    if type(start) is not int or start < 0:
        raise ValueError("冲击开始时点必须为非负整数")
    changed = Environment(signal)
    return lambda time: changed if time >= start else Environment()


def run_simulation(
    config: Config,
    experiment_id: str = "baseline",
    *,
    strategy_factory: Callable[[int], Strategy] = default_strategy,
    environment_at: Callable[[int], Environment] = fixed_environment,
) -> SimulationResult:
    """每次调用都重建账户、事件编号和随机流，可使用相同设置重放实验。"""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("实验编号必须是非空字符串")
    agent_ids = range(1, config.num_agents + 1)
    agents = [
        Agent(i, config.initial_cash_cents, config.initial_shares, strategy_factory(i))
        for i in agent_ids
    ]
    stock = Stock(config.asset_id, config.initial_price_cents, config.num_agents * config.initial_shares)
    logger = EventLog(experiment_id)
    market_type = MarginMarket if config.rules.margin_bps is not None else Market
    market = market_type(agents, stock, logger, rules=config.rules)
    # 各主体持有独立 NumPy 随机流。一个主体多抽一次随机数不会占用另一主体的序列。
    seeds = np.random.SeedSequence(config.seed).spawn(config.num_agents + 1)
    generators = {i: np.random.default_rng(seed) for i, seed in zip(agent_ids, seeds[:-1])}
    # 最后一个随机流专用于入簿排序，固定和随机模式共享相同的主体随机流。
    arrival_rng = np.random.default_rng(seeds[-1])
    result = SimulationResult(
        experiment_id, [market.snapshot()], [], logger.rows, [],
        rules=config.rules, arrival_mode=config.arrival_mode,
    )

    for _ in range(config.steps):
        environment = environment_at(market.time)
        prices = tuple(state["price_cents"] for state in result.states[-5:])
        actions: dict[int, Action] = {}
        levels = depth(market.live.values())
        opening = result.states[-1]
        for agent in market.agents.values():
            view = DecisionView(
                agent_id=agent.agent_id, cash_cents=agent.cash_cents, shares=agent.shares,
                price_cents=stock.price_cents, time=market.time, environment=environment, rules=config.rules,
                previous_price_cents=prices[-2] if len(prices) > 1 else None, recent_prices=prices,
                reference_cents=opening.get("reference_cents"), book=levels,
                own_orders=market.own_quotes(agent.agent_id),
                free_cash_cents=opening.get(f"a{agent.agent_id}_free_cash_cents"),
                free_sell=opening.get(f"a{agent.agent_id}_free_sell"),
            )
            actions[agent.agent_id] = agent.strategy.decide(view, generators[agent.agent_id])
        # 所有人提交决定后才开始撮合，后决策的主体看不到本步的成交。
        arrival_order = tuple(agent_ids)
        if config.arrival_mode == "random":
            arrival_order = tuple(int(i) for i in arrival_rng.permutation(arrival_order))
        market.step(actions, environment, arrival_order=arrival_order)
        result.arrival_orders.append(arrival_order)
        result.actions.append(actions)
        result.environments.append(environment)
        result.states.append(market.snapshot())
    return result

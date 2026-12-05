"""投资者可替换的决策规则。所有决策均使用本期开始时的信息。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from config import Environment, MarketRules
from order import Action, Side


@dataclass(frozen=True)
class DecisionView:
    """策略可以观察到的个人账户、公共价格和外部信号。"""

    agent_id: int
    cash_cents: int
    shares: int
    price_cents: int
    time: int
    environment: Environment
    rules: MarketRules = MarketRules()


class Strategy(Protocol):
    """新策略只需实现此方法，即可装配给 Agent。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        ...


class RandomStrategy:
    """等概率选择买、卖、持有；买卖申报量为 1 至 8 股。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        side = Side(int(rng.integers(-1, 2)))
        if side == Side.HOLD:
            return Action(Side.HOLD)

        # 随机的是投资者愿意接受的限价；实际成交价由市场撮合确定。
        # 1 个基点 = 0.01%，报价在参考价上下 2% 范围取样后四舍五入。
        offset_bps = int(rng.integers(-200, 201))
        limit = max(1, (view.price_cents * (10_000 + offset_bps) + 5_000) // 10_000)
        quantity = int(rng.integers(1, 9))
        return Action(side, limit, quantity)


class RuleStrategy:
    """按目标仓位进行再平衡，每一步最多调整 8 股。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        # 两组投资者分别偏好 40% 和 60% 股票仓位，分组在实验中保持固定。
        base_percent = 40 if view.agent_id % 4 < 2 else 60
        target_percent = min(100, base_percent + view.environment.signal)
        if not view.rules.allow_short:
            target_percent = max(0, target_percent)
        wealth = view.cash_cents + view.shares * view.price_cents
        # 负信号抵消基础仓位后可形成空头。净值非正时以零持仓为目标。
        target_shares = max(0, wealth) * target_percent // (100 * view.price_cents)
        target_shares = max(view.rules.min_shares, target_shares)
        gap = target_shares - view.shares

        # 给出约 1% 的成交余地，且最小价差为 1 分。用买入限价验算预算。
        tick_allowance = max(1, view.price_cents // 100)
        bounds = view.rules.price_bounds(view.price_cents)
        if gap > 0:
            limit = view.price_cents + tick_allowance
            if bounds is not None:
                limit = min(limit, bounds[1])
            quantity = min(gap, 8, view.cash_cents // limit)
            if quantity > 0:
                return Action(Side.BUY, limit, quantity)
        elif gap < 0:
            limit = max(1, view.price_cents - tick_allowance)
            if bounds is not None:
                limit = max(limit, bounds[0])
            return Action(Side.SELL, limit, min(-gap, 8))
        return Action(Side.HOLD)

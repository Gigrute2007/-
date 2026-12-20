"""投资者可替换的决策规则。所有决策均使用本期开始时的信息。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from book import Depth, Quote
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
    previous_price_cents: int | None = None
    recent_prices: tuple[int, ...] = ()
    reference_cents: int | None = None
    book: Depth = Depth()
    own_orders: tuple[Quote, ...] = ()
    free_cash_cents: int | None = None
    free_sell: int | None = None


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
        wealth = view.cash_cents
        if view.rules.margin_bps is None:
            wealth += view.shares * view.price_cents
        # 负信号抵消基础仓位后可形成空头。净值非正时以零持仓为目标。
        target_shares = max(0, wealth) * target_percent // (100 * view.price_cents)
        target_shares = max(view.rules.min_shares, target_shares)
        gap = target_shares - view.shares

        # 给出约 1% 的成交余地，且最小价差为 1 分。用买入限价验算预算。
        tick_allowance = max(1, view.price_cents // 100)
        bounds = view.rules.price_bounds(view.reference_cents or view.price_cents)
        if gap > 0:
            limit = view.price_cents + tick_allowance
            if bounds is not None:
                limit = min(limit, bounds[1])
            quantity = min(gap, 8)
            if view.rules.margin_bps is None:
                quantity = min(quantity, view.rules.buy_capacity(view.cash_cents, limit))
            if quantity > 0:
                return Action(Side.BUY, limit, quantity)
        elif gap < 0:
            limit = max(1, view.price_cents - tick_allowance)
            if bounds is not None:
                limit = max(limit, bounds[0])
            return Action(Side.SELL, limit, min(-gap, 8))
        return Action(Side.HOLD)


def _directional_order(view: DecisionView, rng: np.random.Generator, signal: int) -> Action:
    """有方向时以接近市价的主动报价申报。静止时保留少量随机交易。"""
    if signal == 0:
        return RandomStrategy().decide(view, rng)
    side = Side.BUY if signal > 0 else Side.SELL
    price = view.price_cents
    limit = max(1, price + int(side) * max(1, price // 100))
    bounds = view.rules.price_bounds(view.reference_cents or price)
    if bounds is not None:
        limit = min(bounds[1], max(bounds[0], limit))
    return Action(side, limit, int(rng.integers(1, 9)))


class MomentumStrategy:
    """跟随上一步涨跌。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        previous = view.previous_price_cents or view.price_cents
        return _directional_order(view, rng, view.price_cents - previous)


class MeanReversionStrategy:
    """向最近最多五个已知价格的均值反向调仓。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        gap = sum(view.recent_prices) - len(view.recent_prices) * view.price_cents
        return _directional_order(view, rng, gap)


@dataclass(frozen=True)
class CostSensitiveStrategy:
    """每步先抽取报价和可接受的单边费率，再决定是否发送委托。"""

    react_to_fee: bool = True

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        action = RandomStrategy().decide(view, rng)
        # 关闭行为反应时仍抽取同一随机数，保留和原策略逐步配对的随机序列。
        willingness_bps = int(rng.integers(1, 61))
        if self.react_to_fee and willingness_bps <= view.rules.fee_bps:
            return Action(Side.HOLD)
        return action


class BreakoutStrategy:
    """只在最近已知价格突破此前四个价格的区间时跟随交易，供未见策略检验。"""

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        if len(view.recent_prices) < 5:
            return Action(Side.HOLD)
        previous = view.recent_prices[-5:-1]
        if view.price_cents > max(previous):
            return _directional_order(view, rng, 1)
        if view.price_cents < min(previous):
            return _directional_order(view, rng, -1)
        return Action(Side.HOLD)


def heterogeneous_strategy(agent_id: int) -> Strategy:
    """每四人一组，避免把某类策略全部固定在一端。"""
    kinds = (RandomStrategy, MomentumStrategy, MeanReversionStrategy, CostSensitiveStrategy)
    return kinds[(agent_id - 1) % len(kinds)]()


@dataclass(frozen=True)
class ManagedStrategy:
    """管理一张在簿委托。仍由底层策略决定期望的方向、限价和数量。"""

    base: Strategy

    def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
        desired = self.base.decide(view, rng)
        if not view.own_orders:
            return desired
        old = view.own_orders[0]
        # 让旧单至少再排一轮。之后若不再想交易则主动撤单。
        if view.time == old.submitted_at:
            return Action(Side.HOLD)
        if desired.side == Side.HOLD:
            return Action.cancel(old.order_id)
        # 同向小幅变价时保留旧单的排队优先权，其他情况改价或换向重报。
        if desired.side == old.side and abs(desired.limit_cents - old.limit_cents) * 200 <= view.price_cents:
            return Action(Side.HOLD)
        return Action.replace(old.order_id, desired.side, desired.limit_cents, desired.quantity)

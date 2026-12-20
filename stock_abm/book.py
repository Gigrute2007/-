"""持续订单簿的只读报价、五档聚合和资金预留。所有实际结算仍由市场完成。"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from config import MarketRules
from order import Order, Side


@dataclass(frozen=True)
class Quote:
    """提交给策略的只读副本。策略不能修改交易所的原始订单。"""

    order_id: int
    side: Side
    limit_cents: int
    remaining: int
    submitted_at: int
    expires_at: int


@dataclass(frozen=True)
class Depth:
    bids: tuple[tuple[int, int], ...] = ()
    asks: tuple[tuple[int, int], ...] = ()


def depth(orders: Iterable[Order]) -> Depth:
    """同价合量。买方取最高五档、卖方取最低五档。更深的订单仍在簿上。"""
    sides = {Side.BUY: defaultdict(int), Side.SELL: defaultdict(int)}
    for order in orders:
        if order.remaining:
            sides[order.side][order.limit_cents] += order.remaining
    return Depth(tuple(sorted(sides[Side.BUY].items(), reverse=True)[:5]),
                 tuple(sorted(sides[Side.SELL].items())[:5]))


def depth_fields(levels: Depth) -> dict[str, int]:
    fields = {}
    for label, side in (("bid", levels.bids), ("ask", levels.asks)):
        for rank in range(1, 6):
            price, qty = side[rank - 1] if rank <= len(side) else (0, 0)
            fields[f"{label}{rank}_cents"] = price
            fields[f"{label}{rank}_qty"] = qty
        fields[f"{label}_depth"] = sum(q for _, q in side)
    bid, ask = fields["bid1_cents"], fields["ask1_cents"]
    fields["two_sided"] = int(bool(bid and ask))
    fields["spread_cents"] = ask - bid if bid and ask else 0
    return fields


def reservations(rules: MarketRules, position: int, price: int, reference: int,
                 orders: list[Order]) -> tuple[int, int]:
    """返回额外冻结的现金与卖出额度。保证金账户先扣除已有头寸的保证金。"""
    sells = sum(o.remaining for o in orders if o.side == Side.SELL)
    if rules.margin_bps is None:
        cash = 0
        for order in orders:
            if order.side == Side.BUY:
                amount = order.limit_cents * order.remaining
                cash += amount + rules.fee(order.filled_amount_cents + amount) - rules.fee(order.filled_amount_cents)
        return cash, sells

    # 任意部分成交组合下，净头寸极值在所有买单或所有卖单独立成交时取得。
    lower, upper = rules.price_bounds(reference)
    buys = sum(o.remaining for o in orders if o.side == Side.BUY)
    largest = max(abs(position + buys), abs(position - sells))
    current_margin = (abs(position) * price * rules.margin_bps + 9999) // 10000
    required = (largest * price * rules.margin_bps + 9999) // 10000
    fees = 0
    for order in orders:
        worst = order.limit_cents if order.side == Side.BUY else upper
        fees += rules.fee(order.filled_amount_cents + worst * order.remaining) - rules.fee(order.filled_amount_cents)
    # 固定一个结算价后，每张单可独立取零或全部成交，逐单累加不利的损失。
    stress = max(position * (price - mark) + sum(
        max(0, int(o.side) * o.remaining * (o.limit_cents - mark)) for o in orders
    ) for mark in (lower, upper))
    return max(0, max(required, stress) + fees - current_margin), sells


def book_snapshot(orders: list[Order], state: dict[str, int], rules: MarketRules,
                  agent_ids: Iterable[int], reference: int) -> dict[str, int]:
    """时点 t 已结算、下一步申报前的盘口。无报价的价位用 0 占位。"""
    fields = depth_fields(depth(orders))
    fields.update(reference_cents=reference, open_orders=len(orders),
                  session_age=state["time"] % rules.book.session_steps)
    grouped = defaultdict(list)
    for order in orders:
        grouped[order.agent_id].append(order)
    for i in agent_ids:
        key = f"a{i}_"
        position = state[key + "shares"]
        cash, sells = reservations(rules, position, state["price_cents"], reference, grouped[i])
        fields[key + "reserved_cents"] = cash
        fields[key + "reserved_sell"] = sells
        fields[key + "free_cash_cents"] = state[key + "cash_cents"] - state.get(key + "margin_cents", 0) - cash
        fields[key + "free_sell"] = position - rules.min_shares - sells
        fields[key + "open_orders"] = len(grouped[i])
    return fields

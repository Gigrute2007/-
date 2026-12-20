"""单股票市场的状态转移规则。价格、现金和成交额的单位都是分。"""

from collections.abc import Sequence
from math import isfinite
from numbers import Integral

import numpy as np

from agent import Agent
from asset import Stock
from book import Quote, book_snapshot, reservations
from config import Environment, MarketRules
from event import EventLog
from order import Action, Order, Side


def _integer(value: object) -> bool:
    """接受 Python 和 NumPy 整数。布尔值不能作为金额或股数。"""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _log_value(value: object) -> object:
    """非法报价也需要落盘；将 NumPy 标量及非有限数转为可写入 JSON 的值。"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


class Market:
    uses_margin = False

    def __init__(
        self, agents: list[Agent], stock: Stock, logger: EventLog, rules: MarketRules = MarketRules(),
    ) -> None:
        if not isinstance(rules, MarketRules):
            raise ValueError("rules 必须是 MarketRules 实例")
        self.rules = rules
        if (rules.margin_bps is not None) != self.uses_margin:
            raise ValueError("结算方式不匹配，请为保证金实验使用 MarginMarket")
        self.fee_account_cents = 0
        if not agents or any(not _integer(a.agent_id) for a in agents):
            raise ValueError("应至少有一名投资者，并为每名投资者指定整数编号")
        self.agents = {a.agent_id: a for a in sorted(agents, key=lambda a: a.agent_id)}
        if len(self.agents) != len(agents):
            raise ValueError("投资者编号必须唯一")
        self.stock = stock
        self.logger = logger
        if not _integer(stock.price_cents) or stock.price_cents <= 0:
            raise ValueError("初始股价必须为正整数分")
        if not _integer(stock.total_shares) or stock.total_shares < 0:
            raise ValueError("股票总量必须为非负整数")
        stock.price_cents = int(stock.price_cents)
        stock.total_shares = int(stock.total_shares)
        for agent in agents:
            if not _integer(agent.cash_cents) or not _integer(agent.shares):
                raise ValueError("现金和持仓必须为整数")
            if agent.cash_cents < 0:
                raise ValueError("初始账户不能有负现金")
            if agent.shares < rules.min_shares:
                raise ValueError("初始净持仓低于该市场允许的下限")
            # 此处统一成 Python int，后续乘法使用任意精度整数。
            agent.agent_id = int(agent.agent_id)
            agent.cash_cents = int(agent.cash_cents)
            agent.shares = int(agent.shares)
        if sum(a.shares for a in agents) != stock.total_shares:
            raise ValueError("股票发行量必须与所有投资者的初始净持仓之和相等")
        self.initial_cash_cents = sum(a.cash_cents for a in agents)
        self.time = 0
        self.volume = 0
        self.trade_count = 0
        self._next_order_id = 1
        self.live: dict[int, Order] = {}
        self.reference_cents = self.stock.price_cents

    def own_quotes(self, agent_id: int) -> tuple[Quote, ...]:
        return tuple(Quote(o.order_id, o.side, o.limit_cents, o.remaining, o.submitted_at, o.expires_at)
                     for o in self.live.values() if o.agent_id == agent_id)

    def snapshot(self) -> dict[str, int]:
        """收盘截面。volume 和 trade_count 仅统计刚完成的这一个时间步。"""
        state = {
            "time": self.time, "price_cents": self.stock.price_cents,
            "volume": self.volume, "trade_count": self.trade_count,
            "total_cash_cents": sum(a.cash_cents for a in self.agents.values()) + self.fee_account_cents,
            "total_shares": sum(a.shares for a in self.agents.values()),
        }
        if self.rules.fee_bps:
            state["fee_account_cents"] = self.fee_account_cents
        for agent in self.agents.values():
            state[f"a{agent.agent_id}_cash_cents"] = agent.cash_cents
            state[f"a{agent.agent_id}_shares"] = agent.shares
        if self.rules.margin_bps is not None:
            for i, agent in self.agents.items():
                state[f"a{i}_margin_cents"] = (abs(agent.shares) * self.stock.price_cents * self.rules.margin_bps + 9999) // 10000
        if self.rules.book:
            state.update(book_snapshot(list(self.live.values()), state, self.rules, self.agents, self.reference_cents))
        return state

    def step(
        self, actions: dict[int, Action], environment: Environment,
        *, arrival_order: Sequence[int] | None = None,
    ) -> None:
        """从 S(t) 推进到 S(t+1)。当前环境可以影响决策，撮合规则保持固定。"""
        if actions.keys() != self.agents.keys():
            raise ValueError("每一时间步必须为每个已登记的主体提供一个动作，可选择持有")
        if any(not isinstance(action, Action) for action in actions.values()):
            raise TypeError("每名投资者的动作必须是 Action 实例")
        sequence = list(self.agents if arrival_order is None else arrival_order)
        if (any(not _integer(agent_id) for agent_id in sequence)
                or len(sequence) != len(self.agents)
                or set(sequence) != self.agents.keys()):
            raise ValueError("arrival_order 必须恰好包含每个投资者一次")
        self.time += 1
        self.volume = 0
        self.trade_count = 0
        accepted: list[tuple[Order, int]] = []
        # 先用同一个期初截面逐笔验资。每名主体每步只能下一单，避免重复使用资金。
        for agent_id in sequence:
            agent, action = self.agents[agent_id], actions[agent_id]
            if action.target_order_id is not None and not self._control(agent, action):
                continue
            result = self._submit(agent, action)
            if result is not None:
                accepted.append(result)

        # 同一步内先处理撤改单与验资，随后新单依到达顺序和仍有效的旧单撮合。
        bids = sorted((o for o in self.live.values() if o.side == Side.BUY),
                      key=lambda o: (-o.limit_cents, o.order_id))
        asks = sorted((o for o in self.live.values() if o.side == Side.SELL),
                      key=lambda o: (o.limit_cents, o.order_id))
        for incoming, _ in accepted:
            own_book, other_book = (bids, asks) if incoming.side == Side.BUY else (asks, bids)
            # 对手簿首位是最优报价。同价时先入簿者优先。
            while incoming.remaining and other_book:
                resting = other_book[0]
                bid, ask = (incoming, resting) if incoming.side == Side.BUY else (resting, incoming)
                if bid.limit_cents < ask.limit_cents:
                    break
                self._settle(bid, ask, resting.limit_cents, incoming)
                if resting.remaining == 0:
                    other_book.pop(0)
            if incoming.remaining:
                own_book.append(incoming)
                # bids 从高到低；asks 从低到高。第二排序键统一使用到达序号。
                own_book.sort(key=lambda o: (-int(o.side) * o.limit_cents, o.order_id))

        if self.rules.book:
            self._close_book(accepted)
            return
        for order, submission_id in accepted:
            if order.remaining:
                unfilled = order.remaining
                order.remaining = 0  # 期末清空可继续撮合的数量，保留未成交数量供研究。
                self._record(
                    "order_expired", order.agent_id, order.side.name.lower(),
                    {"order_id": order.order_id, "quantity": unfilled, "limit_cents": order.limit_cents},
                    {"status": "open", "remaining": unfilled},
                    {"status": "expired", "remaining": 0}, submission_id,
                )
        self._end_step()
        self._check_invariants()

    def _end_step(self) -> None:
        """现货已逐笔交收。类期货子类在这里按期末价统一结算。"""

    def _retire(self, order: Order, event_type: str, reason: str) -> None:
        del self.live[order.order_id]
        params = {"order_id": order.order_id, "quantity": order.remaining,
                  "limit_cents": order.limit_cents, "reason": reason}
        if event_type == "order_replaced":
            params["new_order_id"] = self._next_order_id
        self._record(event_type, order.agent_id, order.side.name.lower(), params,
                     {"status": "open", "remaining": order.remaining},
                     {"status": event_type.removeprefix("order_"), "remaining": 0}, order.event_id)
        order.remaining = 0

    def _control(self, agent: Agent, action: Action) -> bool:
        """返回是否继续提交替代单。所有权与新单校验均在撤旧单之前完成。"""
        target = action.target_order_id
        old = self.live.get(target) if _integer(target) else None
        cancel = action.side is Side.HOLD
        if old is None or old.agent_id != agent.agent_id:
            reason = "unknown_or_foreign_order"
        elif cancel:
            reason = None if (_integer(action.limit_cents) and _integer(action.quantity)
                              and action.limit_cents == action.quantity == 0) else "invalid_cancel"
        else:
            reason = self._rejection_reason(agent, action, old.order_id)
        if reason:
            unchanged = {"cash_cents": agent.cash_cents, "shares": agent.shares}
            self._record("order_control_rejected", agent.agent_id, "cancel" if cancel else "replace",
                         {"target_order_id": _log_value(target), "reason": reason,
                          "limit_cents": _log_value(action.limit_cents), "quantity": _log_value(action.quantity)},
                         unchanged, unchanged)
            return False
        self._retire(old, "order_cancelled" if cancel else "order_replaced", "agent_request")
        return not cancel

    def _close_book(self, accepted: list[tuple[Order, int]]) -> None:
        calendar = self.rules.book
        self.live.update({order.order_id: order for order, _ in accepted})
        session_end = self.time % calendar.session_steps == 0
        for order in list(self.live.values()):
            if order.remaining == 0:
                del self.live[order.order_id]
            elif self.time >= order.expires_at:
                self._retire(order, "order_expired", "session_end" if session_end else "ttl")
        self._end_step()
        if session_end:
            self.reference_cents = self.stock.price_cents
        # 盯市与配对减仓可能改变承受能力。先撤该账户最新的挂单，直到风险预算充分。
        if self.uses_margin:
            for agent in self.agents.values():
                pending = [o for o in self.live.values() if o.agent_id == agent.agent_id]
                while pending and self._book_funding(agent, pending):
                    self._retire(pending.pop(), "order_risk_cancelled", "margin_recheck")
        self._check_invariants()
        state = self.snapshot()
        if state["two_sided"] and state["spread_cents"] <= 0:
            raise RuntimeError("收盘盘口仍有未撮合的交叉报价")
        if any(min(state[f"a{i}_free_cash_cents"], state[f"a{i}_free_sell"]) < 0 for i in self.agents):
            raise RuntimeError("订单预留超过可用资金或卖出额度")

    def _book_funding(self, agent: Agent, orders: list[Order]) -> str | None:
        cash, sells = reservations(self.rules, agent.shares, self.stock.price_cents, self.reference_cents, orders)
        if agent.shares - sells < self.rules.min_shares:
            return "short_limit_exceeded" if self.rules.allow_short else "insufficient_shares"
        if self.uses_margin:
            cash += (abs(agent.shares) * self.stock.price_cents * self.rules.margin_bps + 9999) // 10000
        if cash > agent.cash_cents:
            return "insufficient_margin" if self.uses_margin else "insufficient_cash"
        return None

    def _submit(self, agent: Agent, action: Action) -> tuple[Order, int] | None:
        if (action.side is Side.HOLD and _integer(action.quantity) and _integer(action.limit_cents)
                and action.quantity == 0 and action.limit_cents == 0):
            return None
        order_id = self._next_order_id
        self._next_order_id += 1
        side_name = action.side.name.lower() if isinstance(action.side, Side) else str(action.side)
        reason = self._rejection_reason(agent, action)
        if reason is not None:
            account = {
                "cash_cents": agent.cash_cents, "shares": agent.shares,
                "price_cents": self.stock.price_cents,
            }
            self._record(
                "order_rejected", agent.agent_id, side_name,
                {"order_id": order_id, "limit_cents": _log_value(action.limit_cents),
                 "quantity": _log_value(action.quantity), "reason": reason},
                account, account,
            )
            return None
        order = Order(
            order_id=order_id, agent_id=agent.agent_id, side=action.side,
            limit_cents=int(action.limit_cents), quantity=int(action.quantity),
            remaining=int(action.quantity),
        )
        params = {"order_id": order_id, "limit_cents": order.limit_cents, "quantity": order.quantity}
        if self.rules.book:
            calendar = self.rules.book
            end = ((self.time - 1) // calendar.session_steps + 1) * calendar.session_steps
            order.submitted_at = self.time
            order.expires_at = min(self.time + calendar.ttl_steps - 1, end)
            params["expires_at"] = order.expires_at
            if action.target_order_id is not None:
                params["replaces_order_id"] = int(action.target_order_id)
        event_id = self._record(
            "buy_order_submitted" if order.side == Side.BUY else "sell_order_submitted",
            agent.agent_id, side_name,
            params,
            {"status": "absent", "remaining": 0}, {"status": "open", "remaining": order.quantity},
        )
        order.event_id = event_id
        return order, event_id

    def _rejection_reason(self, agent: Agent, action: Action, exclude: int | None = None) -> str | None:
        if not isinstance(action.side, Side) or action.side == Side.HOLD:
            return "invalid_side_or_hold_parameters"
        if not _integer(action.limit_cents) or action.limit_cents <= 0:
            return "invalid_limit_cents"
        if not _integer(action.quantity) or action.quantity <= 0:
            return "invalid_quantity"
        # 持续模式在整个交易时段使用同一参考价，单步模式用步初最近成交价。
        bounds = self.rules.price_bounds(self.reference_cents if self.rules.book else self.stock.price_cents)
        if bounds is not None and not bounds[0] <= int(action.limit_cents) <= bounds[1]:
            return "price_out_of_limit"
        if self.rules.book:
            pending = [o for o in self.live.values() if o.agent_id == agent.agent_id and o.order_id != exclude]
            if any(o.side != action.side and int(action.side) * (int(action.limit_cents) - o.limit_cents) >= 0
                   for o in pending):
                return "self_cross"
            qty = int(action.quantity)
            pending.append(Order(0, agent.agent_id, action.side, int(action.limit_cents), qty, qty))
            return self._book_funding(agent, pending)
        # 验的是整单全部成交后的净持仓；部分成交只会使用其中一部分卖出额度。
        if action.side == Side.SELL and agent.shares - int(action.quantity) < self.rules.min_shares:
            return "short_limit_exceeded" if self.rules.allow_short else "insufficient_shares"
        return self._funding_rejection(agent, action)

    def _funding_rejection(self, agent: Agent, action: Action) -> str | None:
        if action.side == Side.BUY:
            if int(action.quantity) > self.rules.buy_capacity(agent.cash_cents, int(action.limit_cents)):
                return "insufficient_cash"
        return None

    def _settle(self, bid: Order, ask: Order, price_cents: int, incoming: Order) -> None:
        """一对交叉报价产生一笔成交，双方按静置订单的报价结算。"""
        buyer = self.agents[bid.agent_id]
        seller = self.agents[ask.agent_id]
        quantity = min(bid.remaining, ask.remaining)
        amount = price_cents * quantity
        before_trade = {
            "buy_remaining": bid.remaining, "sell_remaining": ask.remaining,
            "volume": self.volume, "trade_count": self.trade_count,
        }
        bid.remaining -= quantity
        ask.remaining -= quantity
        self.volume += quantity
        self.trade_count += 1
        trade_id = self._record(
            "trade", incoming.agent_id, incoming.side.name.lower(),
            {"quantity": quantity, "price_cents": price_cents, "amount_cents": amount,
             "buyer_id": buyer.agent_id, "seller_id": seller.agent_id,
             "buy_order_id": bid.order_id, "sell_order_id": ask.order_id},
            before_trade,
            {"buy_remaining": bid.remaining, "sell_remaining": ask.remaining,
             "volume": self.volume, "trade_count": self.trade_count},
        )

        self._book_fill(buyer, seller, quantity, amount, trade_id)
        for order in (bid, ask):
            previous_fee = self.rules.fee(order.filled_amount_cents)
            order.filled_amount_cents += amount
            fee = self.rules.fee(order.filled_amount_cents) - previous_fee
            if fee:
                payer = self.agents[order.agent_id]
                before = {"cash_cents": payer.cash_cents, "fee_account_cents": self.fee_account_cents}
                payer.cash_cents -= fee
                self.fee_account_cents += fee
                self._record("fee_transfer", payer.agent_id, order.side.name.lower(),
                             {"order_id": order.order_id, "amount_cents": fee},
                             before, {"cash_cents": payer.cash_cents, "fee_account_cents": self.fee_account_cents},
                             trade_id)
        if price_cents != self.stock.price_cents:
            old_price = self.stock.price_cents
            self.stock.price_cents = price_cents
            self._record(
                "price_update", None, incoming.side.name.lower(), {"price_cents": price_cents},
                {"price_cents": old_price}, {"price_cents": price_cents}, trade_id,
            )

    def _book_fill(self, buyer: Agent, seller: Agent, quantity: int, amount: int, trade_id: int) -> None:
        """以下事件解释同一笔成交，不再次增加成交量或成交笔数。"""
        before_cash = {"buyer_cash_cents": buyer.cash_cents, "seller_cash_cents": seller.cash_cents}
        buyer.cash_cents -= amount
        seller.cash_cents += amount
        self._record(
            "cash_transfer", buyer.agent_id, "buy",
            {"from_agent_id": buyer.agent_id, "to_agent_id": seller.agent_id, "amount_cents": amount},
            before_cash, {"buyer_cash_cents": buyer.cash_cents, "seller_cash_cents": seller.cash_cents},
            trade_id,
        )
        before_shares = {"buyer_shares": buyer.shares, "seller_shares": seller.shares}
        seller.shares -= quantity
        buyer.shares += quantity
        self._record(
            "asset_transfer", seller.agent_id, "sell",
            {"from_agent_id": seller.agent_id, "to_agent_id": buyer.agent_id, "quantity": quantity},
            before_shares, {"buyer_shares": buyer.shares, "seller_shares": seller.shares}, trade_id,
        )

    def _record(
        self, event_type: str, agent_id: int | None, action: str, parameters: dict[str, object],
        pre_state: dict[str, object], post_state: dict[str, object], related: int | None = None,
    ) -> int:
        return self.logger.record(
            event_type=event_type, timestamp=self.time, agent_id=agent_id,
            asset_id=self.stock.asset_id, action=action, parameters=parameters,
            pre_state=pre_state, post_state=post_state, related_event_id=related,
        )

    def _check_invariants(self) -> None:
        agents = self.agents.values()
        if any(a.cash_cents < 0 for a in agents):
            raise RuntimeError("交易规则失效：有账户的现金为负")
        if any(a.shares < self.rules.min_shares for a in agents):
            raise RuntimeError("交易规则失效：有账户的净持仓低于市场允许的下限")
        if self.fee_account_cents < 0 or sum(a.cash_cents for a in agents) + self.fee_account_cents != self.initial_cash_cents:
            raise RuntimeError("交易规则失效：现金总量发生变化")
        if sum(a.shares for a in agents) != self.stock.total_shares:
            raise RuntimeError("交易规则失效：股票净持仓总量发生变化")

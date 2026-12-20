"""单一线性合约的研究环境。复用现货的申报、撮合与手续费，单独处理结算。"""

from agent import Agent
from asset import Stock
from config import MarketRules
from event import EventLog
from market import Market
from order import Action


class MarginMarket(Market):
    """每份合约乘数为 1。shares 表示有符号净合约数，现金包含冻结保证金。"""

    uses_margin = True

    def __init__(self, agents: list[Agent], stock: Stock, logger: EventLog, rules: MarketRules) -> None:
        super().__init__(agents, stock, logger, rules)
        if self.stock.total_shares != 0:
            raise ValueError("类期货多空净合约之和必须为零")
        self._reset_basis()
        self._check_invariants()

    def _reset_basis(self) -> None:
        # 期初存量按上期结算价计价，期间新增头寸按各自成交价计价。
        self.basis = {i: a.shares * self.stock.price_cents for i, a in self.agents.items()}

    def _required(self, position: int, price: int) -> int:
        return (abs(position) * price * self.rules.margin_bps + 9_999) // 10_000

    def snapshot(self) -> dict[str, int]:
        state = super().snapshot()
        for i, agent in self.agents.items():
            state[f"a{i}_margin_cents"] = self._required(agent.shares, self.stock.price_cents)
        return state

    def _funding_rejection(self, agent: Agent, action: Action) -> str | None:
        price = self.stock.price_cents
        lower, upper = self.rules.price_bounds(price)
        qty = int(action.quantity)
        after = agent.shares + int(action.side) * qty
        # 买卖单最不利成交价都是各自限价。盈亏对结算价和成交量分别线性，
        # 在区间两端检查零成交与全成交即可覆盖部分成交。平仓会抵销旧头寸风险。
        signed_qty = int(action.side) * qty
        stress = max(
            agent.shares * (price - mark) + fill * (int(action.limit_cents) - mark)
            for mark in (lower, upper) for fill in (0, signed_qty)
        )
        max_price = int(action.limit_cents) if signed_qty > 0 else upper
        needed = max(self._required(after, price), stress) + self.rules.fee(max_price * qty)
        return "insufficient_margin" if needed > agent.cash_cents else None

    def _book_fill(self, buyer: Agent, seller: Agent, quantity: int, amount: int, trade_id: int) -> None:
        before = {"buyer_contracts": buyer.shares, "seller_contracts": seller.shares}
        buyer.shares += quantity
        seller.shares -= quantity
        self.basis[buyer.agent_id] += amount
        self.basis[seller.agent_id] -= amount
        self._record("position_transfer", seller.agent_id, "sell",
                     {"buyer_id": buyer.agent_id, "seller_id": seller.agent_id, "quantity": quantity,
                      "notional_cents": amount}, before,
                     {"buyer_contracts": buyer.shares, "seller_contracts": seller.shares}, trade_id)

    def _end_step(self) -> None:
        price = self.stock.price_cents
        pnl = {i: a.shares * price - self.basis[i] for i, a in self.agents.items()}
        if sum(pnl.values()) != 0:
            raise RuntimeError("合约结算盈亏未抵消")
        if any(pnl.values()):
            before = {str(i): a.cash_cents for i, a in self.agents.items()}
            for i, agent in self.agents.items():
                agent.cash_cents += pnl[i]
            self._record("variation_margin", None, "settle",
                         {"mark_cents": price, "pnl_cents": {str(i): n for i, n in pnl.items()}},
                         before, {str(i): a.cash_cents for i, a in self.agents.items()})

        # 简化清算：保证金不足者按结算价减仓，与最大反向头寸配对抵销。
        # 不收取第二笔交易费，不产生市场成交量，不借用外部资金。
        for i, agent in self.agents.items():
            if agent.cash_cents < 0:
                raise RuntimeError("合约风险预算不足")
            capacity = agent.cash_cents * 10_000 // (price * self.rules.margin_bps)
            while abs(agent.shares) > capacity:
                opposite = max((a for a in self.agents.values() if a.shares * agent.shares < 0),
                               key=lambda a: abs(a.shares))
                qty = min(abs(agent.shares) - capacity, abs(opposite.shares))
                change = qty if agent.shares > 0 else -qty
                before = {"contracts": agent.shares, "other_contracts": opposite.shares}
                agent.shares -= change
                opposite.shares += change
                self._record("margin_reduction", i, "reduce",
                             {"other_id": opposite.agent_id, "quantity": qty, "mark_cents": price},
                             before, {"contracts": agent.shares, "other_contracts": opposite.shares})
        self._reset_basis()

    def _check_invariants(self) -> None:
        super()._check_invariants()
        for agent in self.agents.values():
            if self._required(agent.shares, self.stock.price_cents) > agent.cash_cents:
                raise RuntimeError("期末合约保证金不足")

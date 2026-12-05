"""金融主体的账户与行为策略。"""

from dataclasses import dataclass

from strategy import Strategy


@dataclass
class Agent:
    """agent_id 用于关联订单、事件及各时点的账户记录。"""

    agent_id: int
    cash_cents: int
    shares: int
    strategy: Strategy

    def wealth_cents(self, price_cents: int) -> int:
        """按给定市价计算总资产，单位为分。"""
        return self.cash_cents + self.shares * price_cents

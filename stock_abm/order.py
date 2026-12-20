"""主体选择的操作，与交易所接受后跟踪的订单。"""

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    SELL = -1
    HOLD = 0
    BUY = 1


@dataclass(frozen=True)
class Action:
    """一次决策的原始指令；是否符合交易规则由市场检查。"""

    side: Side
    limit_cents: int = 0
    quantity: int = 0
    target_order_id: int | None = None

    @classmethod
    def cancel(cls, order_id: int) -> "Action":
        return cls(Side.HOLD, target_order_id=order_id)

    @classmethod
    def replace(cls, order_id: int, side: Side, limit_cents: int, quantity: int) -> "Action":
        """撤销原余量，以新的总申报量重新排队。校验失败时原单继续有效。"""
        return cls(side, limit_cents, quantity, order_id)

    @property
    def operation(self) -> int:
        """持有、提交、撤单、替换分别编码为 0、1、2、3。"""
        return (2 if self.target_order_id is not None else 0) + int(self.side != Side.HOLD)


@dataclass
class Order:
    """通过校验的限价单。remaining 随每一次成交递减。"""

    order_id: int
    agent_id: int
    side: Side
    limit_cents: int
    quantity: int
    remaining: int
    filled_amount_cents: int = 0
    submitted_at: int = 0
    expires_at: int = 0
    event_id: int = 0

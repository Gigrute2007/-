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

"""金融原子事件与内存日志。日志保存的是事件发生时的快照。"""

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class FinancialEvent:
    experiment_id: str
    event_id: int
    event_type: str
    timestamp: int
    agent_id: int | None
    asset_id: str
    action: str
    parameters: dict[str, object]
    pre_state: dict[str, object]
    post_state: dict[str, object]
    related_event_id: int | None


# 即使实验没有产生任何事件，也可以按相同的列顺序导出空表。
EVENT_COLUMNS = tuple(field.name for field in fields(FinancialEvent))
EVENT_TYPES = (
    "buy_order_submitted", "sell_order_submitted", "trade", "order_rejected",
    "order_expired", "asset_transfer", "cash_transfer", "price_update",
    "fee_transfer", "position_transfer", "variation_margin", "margin_reduction",
    "order_cancelled", "order_replaced", "order_control_rejected", "order_risk_cancelled",
)


class EventLog:
    """同一实验内 event_id 从 1 递增，与 experiment_id 组成跨实验主键。"""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        self.rows: list[dict[str, object]] = []

    def record(
        self,
        *,
        event_type: str,
        timestamp: int,
        agent_id: int | None,
        asset_id: str,
        action: str,
        parameters: dict[str, object],
        pre_state: dict[str, object],
        post_state: dict[str, object],
        related_event_id: int | None = None,
    ) -> int:
        event_id = len(self.rows) + 1
        event = FinancialEvent(
            self.experiment_id, event_id, event_type, timestamp, agent_id, asset_id,
            action, parameters, pre_state, post_state, related_event_id,
        )
        # asdict 同时复制嵌套字典，随后更改账户或订单不会改写过去的记录。
        self.rows.append(asdict(event))
        return event_id

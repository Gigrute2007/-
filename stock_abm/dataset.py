"""把逐笔事件、期末快照和同期指令整理为可核对的实验数据。"""

from __future__ import annotations

import json
import platform
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from config import ArrivalMode, Config, Environment, MarketRules
from event import EVENT_COLUMNS
from order import Action

if TYPE_CHECKING:
    from simulation import SimulationResult


JSON_COLUMNS = ("parameters", "pre_state", "post_state")
ORDER_COLUMNS = (
    "experiment_id", "timestamp", "asset_id", "order_id", "agent_id", "side",
    "attempt_rank", "limit_cents", "submitted_quantity", "accepted", "status",
    "filled_quantity", "expired_quantity", "filled_amount_cents", "fill_count",
    "reject_reason", "order_event_id", "first_trade_event_id", "last_trade_event_id",
    "expiry_event_id", "fee_cents",
)
BOOK_ORDER_COLUMNS = (
    "expires_at", "remaining_quantity", "cancelled_quantity", "end_time", "end_reason",
    "replaces_order_id", "new_order_id", "close_event_id",
)


def _json_scalar(value: object) -> object:
    """自定义策略可能返回 NumPy 标量，写 JSON 时需转回 Python 数值。"""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"事件字段无法写为 JSON：{type(value).__name__}")


def account_ids(columns: Iterable[str]) -> list[int]:
    """从 a3_cash_cents 等账户列读出投资者编号，按数值排序。"""
    ids = []
    for name in columns:
        match = re.fullmatch(r"a(-?\d+)_cash_cents", name)
        if match:
            ids.append(int(match.group(1)))
    return sorted(ids)


def tables_from_result(result: SimulationResult) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """从仿真结果统一传递规则和实际入簿顺序，避免各入口漏记实验条件。"""
    return build_tables(
        result.states, result.actions, result.events, result.environments, result.experiment_id,
        rules=result.rules, arrival_mode=result.arrival_mode,
        arrival_orders=result.arrival_orders or None,
    )


def build_tables(
    states: list[dict[str, int]],
    actions: list[dict[int, Action]],
    events: list[dict[str, Any]],
    environments: list[Environment],
    experiment_id: str,
    rules: MarketRules = MarketRules(),
    *,
    arrival_mode: ArrivalMode = "fixed",
    arrival_orders: Sequence[Sequence[int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """每步保留联合动作和规则元数据；自定义规则实验请传入 result.rules。"""
    if len(states) != len(actions) + 1 or len(environments) != len(actions):
        raise ValueError("T 次决策需要 T 份环境记录与 T+1 份市场快照")

    event_table = pd.DataFrame.from_records(events, columns=EVENT_COLUMNS)
    # 某些事件没有单一主体或父事件。用可空整数把 1 和记作缺失的空值区分开。
    for column in ("event_id", "timestamp", "agent_id", "related_event_id"):
        event_table[column] = pd.array([event[column] for event in events], dtype="Int64")
    state_table = pd.DataFrame.from_records(states)
    state_table.insert(0, "experiment_id", experiment_id)

    ids_by_time: dict[int, list[int]] = defaultdict(list)
    for event in events:
        ids_by_time[event["timestamp"]].append(event["event_id"])

    # 统一列顺序，即使零步实验也有完整的表头。a3_cash_cents 对应主体 3。
    state_fields = [field for field in states[0] if field != "time"]
    agent_ids = account_ids(state_fields)
    if arrival_mode not in ("fixed", "random"):
        raise ValueError("arrival_mode 必须为 fixed 或 random")
    if arrival_orders is None:
        if arrival_mode == "random" and actions:
            raise ValueError("随机入簿实验必须提供实际 arrival_orders")
        arrival_orders = [agent_ids] * len(actions)
    if len(arrival_orders) != len(actions):
        raise ValueError("每步必须提供一份入簿顺序")
    action_fields = ("side", "limit_cents", "quantity")
    if rules.book:
        action_fields += ("operation", "target_order_id")
    transition_columns = [
        "experiment_id", "time", "end_time", "first_event_id", "last_event_id", "event_count",
        *(f"state_{field}" for field in state_fields),
        *(f"action_a{agent_id}_{field}" for agent_id in agent_ids for field in action_fields),
        "env_signal", *(f"next_{field}" for field in state_fields),
        "rule_allow_short", "rule_max_short_shares", "rule_price_limit_bps",
        "arrival_mode", *(f"arrival_rank_a{agent_id}" for agent_id in agent_ids),
        "rule_fee_bps", "rule_margin_bps",
    ]
    rows: list[dict[str, Any]] = []
    if rules.book:
        transition_columns.extend(["rule_ttl_steps", "rule_session_steps"])
    for index, (step_actions, environment) in enumerate(zip(actions, environments)):
        current, following = states[index], states[index + 1]
        event_ids = ids_by_time[following["time"]]
        sequence = list(arrival_orders[index])
        if (any(not isinstance(i, Integral) or isinstance(i, bool) for i in sequence)
                or len(sequence) != len(agent_ids) or set(sequence) != set(agent_ids)
                or (arrival_mode == "fixed" and sequence != agent_ids)):
            raise ValueError("实际入簿顺序与主体或模式不一致")
        row = {
            "experiment_id": experiment_id,
            "time": current["time"],
            "end_time": following["time"],
            "first_event_id": event_ids[0] if event_ids else None,
            "last_event_id": event_ids[-1] if event_ids else None,
            "event_count": len(event_ids),
            "rule_allow_short": int(rules.allow_short),
            "rule_fee_bps": rules.fee_bps,
            "rule_margin_bps": np.nan if rules.margin_bps is None else rules.margin_bps,
            "rule_max_short_shares": rules.max_short_shares,
            # 空值表示不限价；零是只准按期初价申报的有效规则。实际限值保留整数。
            "rule_price_limit_bps": np.nan if rules.price_limit_bps is None else rules.price_limit_bps,
            "env_signal": environment.signal,
            "arrival_mode": arrival_mode,
        }
        for rank, agent_id in enumerate(sequence, start=1):
            row[f"arrival_rank_a{agent_id}"] = rank
        if rules.book:
            row["rule_ttl_steps"] = rules.book.ttl_steps
            row["rule_session_steps"] = rules.book.session_steps
        for field in state_fields:
            row[f"state_{field}"] = current[field]
            row[f"next_{field}"] = following[field]
        for agent_id in agent_ids:
            action = step_actions[agent_id]
            prefix = f"action_a{agent_id}_"
            row[prefix + "side"] = int(action.side)
            row[prefix + "limit_cents"] = action.limit_cents
            row[prefix + "quantity"] = action.quantity
            if rules.book:
                row[prefix + "operation"] = action.operation
                row[prefix + "target_order_id"] = action.target_order_id or 0
        rows.append(row)

    transitions = pd.DataFrame.from_records(rows, columns=transition_columns)
    if transitions.empty:
        # Pandas 对空列默认推断为 object；零步实验也应得到可用于数值计算的 X、Y。
        types = {c: "int64" for c in transition_columns if c not in ("experiment_id", "arrival_mode")}
        transitions = transitions.astype(types)
    for column in ("first_event_id", "last_event_id"):
        transitions[column] = pd.array([row[column] for row in rows], dtype="Int64")
    return event_table, state_table, transitions


def build_order_table(events: pd.DataFrame, *, book_mode: bool = False) -> pd.DataFrame:
    """从完整的逐笔事件重建一单一行的委托账本。支持内存事件及 CSV 回读。"""
    orders: dict[tuple[str, int], dict[str, Any]] = {}
    ranks: dict[tuple[str, int], int] = defaultdict(int)
    submission_types = {"buy_order_submitted", "sell_order_submitted", "order_rejected"}
    closures = {"order_cancelled", "order_replaced", "order_expired", "order_risk_cancelled"}
    last_times = events.groupby("experiment_id").timestamp.max().to_dict()
    replacements = {}

    for event in events.sort_values(["experiment_id", "event_id"]).itertuples(index=False):
        kind = event.event_type
        if kind not in submission_types and kind not in closures and kind not in ("trade", "fee_transfer"):
            continue
        params = json.loads(event.parameters) if isinstance(event.parameters, str) else event.parameters
        experiment_id = event.experiment_id
        if kind in submission_types:
            key = (experiment_id, params["order_id"])
            if key in orders:
                raise ValueError(f"重复的订单编号 {key}")
            rank_key = (experiment_id, int(event.timestamp))
            ranks[rank_key] += 1
            accepted = kind != "order_rejected"
            if "expires_at" in params:
                book_mode = True
            if params.get("replaces_order_id") != replacements.pop(key, None):
                raise ValueError(f"新旧订单关联不一致 {key}")
            orders[key] = {
                "experiment_id": experiment_id, "timestamp": int(event.timestamp),
                "asset_id": event.asset_id, "order_id": params["order_id"],
                "agent_id": int(event.agent_id), "side": event.action,
                "attempt_rank": ranks[rank_key], "limit_cents": params["limit_cents"],
                "submitted_quantity": params["quantity"], "accepted": int(accepted),
                "status": "open" if accepted else "rejected",
                "filled_quantity": 0, "expired_quantity": 0, "filled_amount_cents": 0,
                "fill_count": 0, "reject_reason": params.get("reason"),
                "order_event_id": int(event.event_id), "first_trade_event_id": None,
                "last_trade_event_id": None, "expiry_event_id": None,
                "fee_cents": 0,
                "expires_at": params.get("expires_at"), "remaining_quantity": 0,
                "cancelled_quantity": 0, "end_time": None if accepted else int(event.timestamp),
                "end_reason": None if accepted else params["reason"],
                "replaces_order_id": params.get("replaces_order_id"), "new_order_id": None,
                "close_event_id": None if accepted else int(event.event_id),
            }
            continue

        if kind == "fee_transfer":
            key = (experiment_id, params["order_id"])
            order = orders.get(key)
            if (order is None or order["agent_id"] != event.agent_id or order["side"] != event.action
                    or not order["timestamp"] <= event.timestamp <= (order["expires_at"] or order["timestamp"])
                    or order["asset_id"] != event.asset_id
                    or pd.isna(event.related_event_id) or order["last_trade_event_id"] != event.related_event_id
                    or type(params["amount_cents"]) is not int or params["amount_cents"] <= 0):
                raise ValueError(f"手续费无法与成交对应 {key}")
            order["fee_cents"] += params["amount_cents"]
            continue

        if kind == "trade":
            quantity = params["quantity"]
            price = params["price_cents"]
            if (type(quantity) is not int or quantity <= 0
                    or type(price) is not int or price <= 0
                    or type(params["amount_cents"]) is not int
                    or params["amount_cents"] != quantity * price):
                raise ValueError(f"成交金额或数量异常 {event.event_id}")
            # 一笔成交同时核销买卖两张订单，各计一次。市场成交量只统计一侧。
            for side, participant in (("buy", "buyer_id"), ("sell", "seller_id")):
                key = (experiment_id, params[f"{side}_order_id"])
                order = orders.get(key)
                if (order is None or order["status"] != "open" or order["side"] != side
                        or not order["timestamp"] <= event.timestamp <= (order["expires_at"] or order["timestamp"])
                        or order["asset_id"] != event.asset_id
                        or order["agent_id"] != params[participant]):
                    raise ValueError(f"成交无法与订单对应 {key}")
                if ((side == "buy" and price > order["limit_cents"])
                        or (side == "sell" and price < order["limit_cents"])):
                    raise ValueError(f"成交价违反委托限价 {key}")
                order["filled_quantity"] += quantity
                if order["filled_quantity"] > order["submitted_quantity"]:
                    raise ValueError(f"成交股数超过申报量 {key}")
                order["filled_amount_cents"] += quantity * price
                order["fill_count"] += 1
                if order["first_trade_event_id"] is None:
                    order["first_trade_event_id"] = int(event.event_id)
                order["last_trade_event_id"] = int(event.event_id)
                if order["filled_quantity"] == order["submitted_quantity"]:
                    order["status"] = "filled"
                    order.update(end_time=int(event.timestamp), end_reason="filled", close_event_id=int(event.event_id))
            continue

        key = (experiment_id, params["order_id"])
        order = orders.get(key)
        if (order is None or order["status"] != "open"
                or not order["timestamp"] <= event.timestamp <= (order["expires_at"] or order["timestamp"])
                or order["asset_id"] != event.asset_id or order["agent_id"] != event.agent_id
                or pd.isna(event.related_event_id) or order["order_event_id"] != event.related_event_id):
            raise ValueError(f"终止事件无法与订单对应 {key}")
        if (params["limit_cents"] != order["limit_cents"] or event.action != order["side"]
                or params["quantity"] != order["submitted_quantity"] - order["filled_quantity"]):
            raise ValueError(f"订单终止余量不一致 {key}")
        order.update(end_time=int(event.timestamp), end_reason=params.get("reason", "ttl"),
                     close_event_id=int(event.event_id))
        if kind == "order_expired":
            if event.timestamp != (order["expires_at"] or order["timestamp"]):
                raise ValueError(f"到期时间错误 {key}")
            order["expired_quantity"] = params["quantity"]
            order["expiry_event_id"] = int(event.event_id)
            order["status"] = "partial" if order["filled_quantity"] else "expired"
        else:
            order["cancelled_quantity"] = params["quantity"]
            order["status"] = kind.removeprefix("order_")
            if kind == "order_replaced":
                order["new_order_id"] = params["new_order_id"]
                replacements[experiment_id, params["new_order_id"]] = order["order_id"]

    if replacements:
        raise ValueError("缺少改价后的新委托")
    rows = list(orders.values())
    for order in rows:
        if order["status"] == "open":
            if order["expires_at"] is None or order["expires_at"] <= last_times[order["experiment_id"]]:
                raise ValueError("存在未结清订单，请提供完整时间步的事件记录")
            order["remaining_quantity"] = order["submitted_quantity"] - order["filled_quantity"]
    columns = ORDER_COLUMNS + (BOOK_ORDER_COLUMNS if book_mode else ())
    table = pd.DataFrame.from_records(rows, columns=columns)
    ids = ("order_event_id", "first_trade_event_id", "last_trade_event_id", "expiry_event_id")
    if book_mode:
        ids += ("expires_at", "end_time", "replaces_order_id", "new_order_id", "close_event_id")
    for column in ids:
        table[column] = pd.array([row[column] for row in rows], dtype="Int64")
    # 拒单的原始报价、数量可能为无效值，避免缺失值导致有效整数变成浮点数。
    for column in ("limit_cents", "submitted_quantity"):
        table[column] = pd.Series([row[column] for row in rows], dtype=object)
    return table


def export_tables(
    events: pd.DataFrame,
    states: pd.DataFrame,
    transitions: pd.DataFrame,
    output_dir: Path,
    *,
    orders: pd.DataFrame | None = None,
) -> None:
    """用 UTF-8 BOM 兼容常见表格软件，字典列用 json.loads 即可还原。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    event_csv = events.copy()
    orders = build_order_table(events, book_mode="reference_cents" in states) if orders is None else orders
    for column in JSON_COLUMNS:
        event_csv[column] = event_csv[column].map(
            lambda value: json.dumps(
                value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=_json_scalar
            )
        )
    for name, table in (
        ("events", event_csv), ("market_states", states), ("transitions", transitions), ("orders", orders)
    ):
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    if "reference_cents" in states:
        book_table(states).to_csv(output_dir / "book.csv", index=False, encoding="utf-8-sig")


def book_table(states: pd.DataFrame) -> pd.DataFrame:
    """导出五档、限幅参考价与流动性指标。单边或空簿没有可交易价差。"""
    fields = ["experiment_id", "time", "price_cents", "reference_cents", "session_age",
              "open_orders", "two_sided", "spread_cents", "bid_depth", "ask_depth"]
    table = states[fields + [c for c in states if re.fullmatch(r"(bid|ask)[1-5]_(qty|cents)", c)]].copy()
    total = table.bid_depth + table.ask_depth
    table["imbalance"] = (table.bid_depth - table.ask_depth) / total.where(total > 0)
    table["relative_spread"] = table.spread_cents.where(table.two_sided == 1) / table.price_cents
    return table


def export_experiment_metadata(
    output_dir: Path, config: Config, experiment_id: str,
    strategy_by_agent: dict[str, str], environment: dict[str, object],
) -> None:
    """命令行与批量实验共同使用的复现信息。"""
    packages = {name: version(name) for name in ("numpy", "pandas")}
    # 无图批量实验和网页端可以在未安装 Matplotlib 的环境运行。
    try:
        packages["matplotlib"] = version("matplotlib")
    except PackageNotFoundError:
        pass
    metadata = {
        "experiment_id": experiment_id,
        "config": asdict(config),
        "strategy_by_agent": strategy_by_agent,
        "environment": environment,
        "python": platform.python_version(),
        "packages": packages,
    }
    (Path(output_dir) / "experiment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def supervised_xy(transitions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """X 只取决策时可见的状态、联合动作和环境。Y 包含同一步完成后的数值状态。"""
    x_columns = [c for c in transitions if c.startswith(("state_", "action_", "env_"))]
    y_columns = [c for c in transitions if c.startswith("next_")]
    if not x_columns or not y_columns:
        raise ValueError("转移表缺少输入或目标，请传入 build_tables 生成的 transitions 表")
    if transitions.empty:
        # 从只有表头的 CSV 重新读入时，pandas 无法自动恢复数据类型。
        return transitions[x_columns].astype("int64"), transitions[y_columns].astype("int64")
    return transitions[x_columns].copy(), transitions[y_columns].copy()

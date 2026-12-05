"""把逐笔事件、期末快照和同期指令整理为可核对的实验数据。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Environment, MarketRules
from event import EVENT_COLUMNS
from order import Action


JSON_COLUMNS = ("parameters", "pre_state", "post_state")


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


def build_tables(
    states: list[dict[str, int]],
    actions: list[dict[int, Action]],
    events: list[dict[str, Any]],
    environments: list[Environment],
    experiment_id: str,
    rules: MarketRules = MarketRules(),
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
    action_fields = ("side", "limit_cents", "quantity")
    transition_columns = [
        "experiment_id", "time", "end_time", "first_event_id", "last_event_id", "event_count",
        *(f"state_{field}" for field in state_fields),
        *(f"action_a{agent_id}_{field}" for agent_id in agent_ids for field in action_fields),
        "env_signal", *(f"next_{field}" for field in state_fields),
        "rule_allow_short", "rule_max_short_shares", "rule_price_limit_bps",
    ]
    rows: list[dict[str, Any]] = []
    for index, (step_actions, environment) in enumerate(zip(actions, environments)):
        current, following = states[index], states[index + 1]
        event_ids = ids_by_time[following["time"]]
        row = {
            "experiment_id": experiment_id,
            "time": current["time"],
            "end_time": following["time"],
            "first_event_id": event_ids[0] if event_ids else None,
            "last_event_id": event_ids[-1] if event_ids else None,
            "event_count": len(event_ids),
            "rule_allow_short": int(rules.allow_short),
            "rule_max_short_shares": rules.max_short_shares,
            # 空值表示不限价；零是只准按期初价申报的有效规则。实际限值保留整数。
            "rule_price_limit_bps": np.nan if rules.price_limit_bps is None else rules.price_limit_bps,
            "env_signal": environment.signal,
        }
        for field in state_fields:
            row[f"state_{field}"] = current[field]
            row[f"next_{field}"] = following[field]
        for agent_id in agent_ids:
            action = step_actions[agent_id]
            prefix = f"action_a{agent_id}_"
            row[prefix + "side"] = int(action.side)
            row[prefix + "limit_cents"] = action.limit_cents
            row[prefix + "quantity"] = action.quantity
        rows.append(row)

    transitions = pd.DataFrame.from_records(rows, columns=transition_columns)
    if transitions.empty:
        # Pandas 对空列默认推断为 object；零步实验也应得到可用于数值计算的 X、Y。
        types = {c: "int64" for c in transition_columns if c != "experiment_id"}
        transitions = transitions.astype(types)
    for column in ("first_event_id", "last_event_id"):
        transitions[column] = pd.array([row[column] for row in rows], dtype="Int64")
    return event_table, state_table, transitions


def export_tables(
    events: pd.DataFrame,
    states: pd.DataFrame,
    transitions: pd.DataFrame,
    output_dir: Path,
) -> None:
    """用 UTF-8 BOM 兼容常见表格软件，字典列用 json.loads 即可还原。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    event_csv = events.copy()
    for column in JSON_COLUMNS:
        event_csv[column] = event_csv[column].map(
            lambda value: json.dumps(
                value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=_json_scalar
            )
        )
    for name, table in (
        ("events", event_csv), ("market_states", states), ("transitions", transitions)
    ):
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")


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

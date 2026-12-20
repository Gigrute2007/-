"""轻量级交互式金融仿真可视化平台（基于 stock_abm）。

放置于 stock_abm/ 根目录（与 main.py 同级），直接复用：
- config.Config, config.MarketRules
- simulation.run_simulation
- dataset.tables_from_result, dataset.build_order_table
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

try:
    import altair as alt
except ImportError:  # pragma: no cover - streamlit 默认自带 altair
    alt = None

from config import ArrivalMode, BookRules, Config, MarketRules
from dataset import account_ids, book_table, build_order_table, tables_from_result
from replay import audit
from representation import behavior_samples
from simulation import default_strategy, run_simulation, shock_environment
from strategy import ManagedStrategy, heterogeneous_strategy


EVENT_JSON_COLUMNS = ("parameters", "pre_state", "post_state")


def _serialize_cell(value: Any) -> Any:
    """将 dict/list 等嵌套对象序列化为紧凑 JSON 字符串，避免 Arrow 序列化报错。"""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def prepare_dataframe_for_display(
    df: pd.DataFrame,
    json_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """返回可安全用于 st.dataframe 展示和 CSV 导出的 DataFrame 副本。"""
    safe_df = df.copy()
    if safe_df.empty:
        return safe_df

    candidate_cols = set(json_columns).intersection(safe_df.columns)
    for col in safe_df.columns:
        if col in candidate_cols:
            safe_df[col] = safe_df[col].map(_serialize_cell)
        elif safe_df[col].dtype == "object":
            has_nested = safe_df[col].map(
                lambda v: isinstance(v, (dict, list, tuple))
            ).any()
            if has_nested:
                safe_df[col] = safe_df[col].map(_serialize_cell)
    return safe_df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """导出带 UTF-8 BOM 的 CSV 字节流，兼容 Excel 直接打开中文。"""
    return df.to_csv(index=False).encode("utf-8-sig")


def compute_conservation_errors(states: pd.DataFrame) -> tuple[int, int]:
    """计算资金与持股守恒最大绝对偏差（单位：分 / 股）。"""
    if states.empty:
        return 0, 0
    initial_cash = (
        states.at[0, "total_cash_cents"]
        if 0 in states.index
        else states["total_cash_cents"].iloc[0]
    )
    initial_shares = (
        states.at[0, "total_shares"]
        if 0 in states.index
        else states["total_shares"].iloc[0]
    )
    cash_error = int((states["total_cash_cents"] - initial_cash).abs().max())
    share_error = int((states["total_shares"] - initial_shares).abs().max())
    return cash_error, share_error


def resolve_agent_columns(states: pd.DataFrame, agent_id: Any) -> tuple[str, str]:
    """解析指定 agent_id 在 states 表中对应的现金与持股列名。"""
    aid = str(agent_id)
    direct_cash = f"{aid}_cash_cents"
    direct_shares = f"{aid}_shares"
    if direct_cash in states.columns and direct_shares in states.columns:
        return direct_cash, direct_shares

    prefixed_cash = f"a{aid}_cash_cents"
    prefixed_shares = f"a{aid}_shares"
    if prefixed_cash in states.columns and prefixed_shares in states.columns:
        return prefixed_cash, prefixed_shares

    raise KeyError(f"无法在 states 表中找到投资者 {agent_id} 对应的资金/持股列。")


def build_agent_timeseries(
    states: pd.DataFrame,
    selected_agents: list[str],
) -> pd.DataFrame:
    """构建选中投资者的现金（元）、持股（股）和总资产（元）长表用于绘图。"""
    records: list[pd.DataFrame] = []
    for aid in selected_agents:
        cash_col, shares_col = resolve_agent_columns(states, aid)
        cash_cents = states[cash_col]
        shares = states[shares_col]
        total_assets_cents = cash_cents + shares * states["price_cents"]
        records.append(
            pd.DataFrame(
                {
                    "time": states["time"],
                    "agent_id": str(aid),
                    "cash_yuan": cash_cents / 100.0,
                    "shares": shares,
                    "total_assets_yuan": total_assets_cents / 100.0,
                }
            )
        )
    if not records:
        return pd.DataFrame(
            columns=["time", "agent_id", "cash_yuan", "shares", "total_assets_yuan"]
        )
    return pd.concat(records, ignore_index=True)


def execute_simulation(
    *,
    steps: int,
    num_agents: int,
    seed: int,
    signal_val: int,
    initial_cash_cents: int = 100_000,
    initial_shares: int = 100,
    initial_price_cents: int = 1_000,
    asset_id: str = "STK1",
    experiment_id: str = "interactive",
    arrival_mode: ArrivalMode = "fixed",
    rules: MarketRules = MarketRules(),
    shock_start: int = 0,
    heterogeneous: bool = False,
) -> dict[str, Any]:
    """调用 stock_abm 核心接口运行仿真并生成数据表。"""
    config = Config(
        seed=int(seed),
        steps=int(steps),
        num_agents=int(num_agents),
        initial_cash_cents=int(initial_cash_cents),
        initial_shares=int(initial_shares),
        initial_price_cents=int(initial_price_cents),
        asset_id=str(asset_id),
        arrival_mode=arrival_mode,
        rules=rules,
    )
    signal_int = int(signal_val)
    base = heterogeneous_strategy if heterogeneous else default_strategy
    result = run_simulation(
        config,
        experiment_id=experiment_id,
        strategy_factory=(lambda i: ManagedStrategy(base(i))) if rules.book else base,
        environment_at=shock_environment(shock_start, signal_int),
    )
    events, states, transitions = tables_from_result(result)
    orders = build_order_table(events, book_mode=rules.book is not None)
    return {
        "book": book_table(states) if rules.book else None,
        "audit": audit(events, states, rules) if rules.book else None,
        "samples": behavior_samples(result) if rules.book else None,
        "events": events,
        "states": states,
        "transitions": transitions,
        "orders": orders,
        "events_display": prepare_dataframe_for_display(
            events, json_columns=EVENT_JSON_COLUMNS
        ),
        "states_display": prepare_dataframe_for_display(states),
        "transitions_display": prepare_dataframe_for_display(transitions),
        "params": {
            "steps": int(steps),
            "num_agents": int(num_agents),
            "seed": int(seed),
            "signal": signal_int,
            "shock_start": shock_start,
            "arrival_mode": arrival_mode,
            "short_limit": -rules.min_shares,
            "price_limit_bps": rules.price_limit_bps,
            "fee_bps": rules.fee_bps,
            "heterogeneous": heterogeneous,
            "book": rules.book,
            "initial_cash_cents": int(initial_cash_cents),
            "initial_shares": int(initial_shares),
            "initial_price_cents": int(initial_price_cents),
            "asset_id": str(asset_id),
            "experiment_id": result.experiment_id,
        },
    }


def _render_market_overview(events: pd.DataFrame, states: pd.DataFrame) -> None:
    """渲染“市场概览”标签页。"""
    if states.empty:
        st.warning("当前仿真未产生市场状态数据。")
        return

    initial_price_yuan = float(states["price_cents"].iloc[0]) / 100.0
    final_price_yuan = float(states["price_cents"].iloc[-1]) / 100.0
    price_delta = final_price_yuan - initial_price_yuan
    price_pct = (price_delta / initial_price_yuan * 100.0) if initial_price_yuan else 0.0

    total_volume = int(states["volume"].sum())
    total_trades = int(states["trade_count"].sum()) if "trade_count" in states.columns else 0
    total_events = int(len(events))
    cash_error, share_error = compute_conservation_errors(states)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        label="期末价格（元）",
        value=f"¥{final_price_yuan:,.2f}",
        delta=f"{price_delta:+.2f} ({price_pct:+.2f}%)",
    )
    col2.metric(
        label="累计成交量（股）",
        value=f"{total_volume:,}",
        delta=f"成交 {total_trades:,} 笔",
        delta_color="off",
    )
    col3.metric(
        label="总事件数",
        value=f"{total_events:,}",
    )
    conservation_ok = cash_error == 0 and share_error == 0
    col4.metric(
        label="资金 / 持股守恒最大偏差",
        value=f"¥{cash_error / 100.0:.2f} / {share_error:,} 股",
        delta="守恒校验通过" if conservation_ok else f"现金偏差 {cash_error} 分",
        delta_color="normal" if conservation_ok else "inverse",
        help="资金守恒最大绝对偏差（分换算为元）与持股守恒最大绝对偏差（股）。",
    )

    chart_df = states[["time", "price_cents", "volume"]].copy()
    chart_df["price_yuan"] = chart_df["price_cents"] / 100.0
    if "trade_count" in states.columns:
        chart_df["trade_count"] = states["trade_count"]

    st.subheader("价格走势")
    if alt is not None:
        price_tooltips = [
            alt.Tooltip("time:Q", title="时间步"),
            alt.Tooltip("price_yuan:Q", title="价格（元）", format=",.2f"),
            alt.Tooltip("volume:Q", title="成交量（股）", format=","),
        ]
        if "trade_count" in chart_df.columns:
            price_tooltips.append(
                alt.Tooltip("trade_count:Q", title="成交笔数", format=",")
            )
        price_chart = (
            alt.Chart(chart_df)
            .mark_line(color="#1f77b4", strokeWidth=2.5, point=False)
            .encode(
                x=alt.X("time:Q", title="时间步 (time)"),
                y=alt.Y(
                    "price_yuan:Q",
                    title="价格（元）",
                    scale=alt.Scale(zero=False),
                ),
                tooltip=price_tooltips,
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(price_chart, width="stretch")
    else:
        st.line_chart(chart_df.set_index("time")["price_yuan"], width="stretch")

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("成交量分布")
        if alt is not None:
            vol_chart = (
                alt.Chart(chart_df)
                .mark_bar(color="#2ca02c")
                .encode(
                    x=alt.X("time:Q", title="时间步 (time)"),
                    y=alt.Y("volume:Q", title="成交量（股）"),
                    tooltip=[
                        alt.Tooltip("time:Q", title="时间步"),
                        alt.Tooltip("volume:Q", title="成交量（股）", format=","),
                    ],
                )
                .properties(height=300)
                .interactive()
            )
            st.altair_chart(vol_chart, width="stretch")
        else:
            st.bar_chart(chart_df.set_index("time")["volume"], width="stretch")

    with right_col:
        st.subheader("事件类型分布")
        if events.empty or "event_type" not in events.columns:
            st.info("暂无事件记录。")
        else:
            event_counts = (
                events["event_type"]
                .value_counts()
                .rename_axis("event_type")
                .reset_index(name="count")
            )
            event_counts["ratio"] = event_counts["count"] / float(len(events))
            if alt is not None:
                event_chart = (
                    alt.Chart(event_counts)
                    .mark_bar(color="#ff7f0e")
                    .encode(
                        x=alt.X("count:Q", title="事件次数"),
                        y=alt.Y("event_type:N", sort="-x", title="事件类型"),
                        tooltip=[
                            alt.Tooltip("event_type:N", title="事件类型"),
                            alt.Tooltip("count:Q", title="次数", format=","),
                            alt.Tooltip("ratio:Q", title="占比", format=".1%"),
                        ],
                    )
                    .properties(height=300)
                    .interactive()
                )
                st.altair_chart(event_chart, width="stretch")
            else:
                st.bar_chart(
                    event_counts.set_index("event_type")["count"],
                    width="stretch",
                )


def _render_agent_line_chart(
    panel_df: pd.DataFrame,
    y_col: str,
    y_title: str,
    value_format: str,
) -> None:
    """绘制多投资者对比折线图。"""
    if alt is not None:
        chart = (
            alt.Chart(panel_df)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("time:Q", title="时间步 (time)"),
                y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(zero=False)),
                color=alt.Color("agent_id:N", title="投资者"),
                tooltip=[
                    alt.Tooltip("time:Q", title="时间步"),
                    alt.Tooltip("agent_id:N", title="投资者"),
                    alt.Tooltip(f"{y_col}:Q", title=y_title, format=value_format),
                ],
            )
            .properties(height=280)
            .interactive()
        )
        st.altair_chart(chart, width="stretch")
    else:
        pivoted = panel_df.pivot(index="time", columns="agent_id", values=y_col)
        st.line_chart(pivoted, width="stretch")


def _render_investor_accounts(states: pd.DataFrame) -> None:
    """渲染“投资者账户”标签页。"""
    if states.empty:
        st.warning("当前仿真未产生投资者账户状态数据。")
        return

    all_agents = [str(aid) for aid in account_ids(states.columns)]
    if not all_agents:
        st.warning("未在 market_states 表中检测到投资者账户列。")
        return

    default_agents = all_agents[: min(3, len(all_agents))]
    selected_agents = st.multiselect(
        "选择要追踪的投资者 (agent_id)",
        options=all_agents,
        default=default_agents,
    )
    if not selected_agents:
        st.info("请至少选择一位投资者以查看现金、持股和总资产变化曲线。")
        return

    panel_df = build_agent_timeseries(states, selected_agents)

    st.subheader("现金变化曲线（元）")
    _render_agent_line_chart(panel_df, "cash_yuan", "现金（元）", ",.2f")

    st.subheader("持股变化曲线（股）")
    _render_agent_line_chart(panel_df, "shares", "持股（股）", ",")

    st.subheader("总资产变化曲线（元）")
    _render_agent_line_chart(panel_df, "total_assets_yuan", "总资产（元）", ",.2f")

    latest_time = states["time"].iloc[-1]
    latest_snapshot = (
        panel_df[panel_df["time"] == latest_time]
        .rename(
            columns={
                "agent_id": "投资者",
                "cash_yuan": "期末现金（元）",
                "shares": "期末持股（股）",
                "total_assets_yuan": "期末总资产（元）",
            }
        )[["投资者", "期末现金（元）", "期末持股（股）", "期末总资产（元）"]]
        .reset_index(drop=True)
    )
    st.subheader("选中投资者期末账户快照")
    st.dataframe(latest_snapshot, width="stretch", hide_index=True)


def _render_data_ledger(
    events_display: pd.DataFrame,
    states_display: pd.DataFrame,
    transitions_display: pd.DataFrame,
    experiment_id: str,
    orders: pd.DataFrame,
) -> None:
    """渲染“数据账本”标签页。"""
    st.subheader("1. 事件账本 (events)")
    if events_display.empty:
        filtered_events = events_display
        st.info("当前仿真未产生事件记录。")
    else:
        available_types = sorted(events_display["event_type"].dropna().unique().tolist())
        selected_types = st.multiselect(
            "按事件类型筛选 (event_type)",
            options=available_types,
            default=available_types,
            key="ledger_event_type_filter",
        )
        filtered_events = events_display[
            events_display["event_type"].isin(selected_types)
        ].reset_index(drop=True)
        st.caption(f"当前显示 {len(filtered_events):,} / {len(events_display):,} 条事件")

    st.download_button(
        label="下载 events CSV",
        data=dataframe_to_csv_bytes(filtered_events),
        file_name=f"{experiment_id}_events.csv",
        mime="text/csv",
        key="download_events_csv",
    )
    st.dataframe(filtered_events, width="stretch", height=320)

    st.subheader("2. 市场状态表 (market_states)")
    st.caption(f"共 {len(states_display):,} 行")
    st.download_button(
        label="下载 market_states CSV",
        data=dataframe_to_csv_bytes(states_display),
        file_name=f"{experiment_id}_market_states.csv",
        mime="text/csv",
        key="download_market_states_csv",
    )
    st.dataframe(states_display, width="stretch", height=320)

    st.subheader("3. 状态转移表 (transitions)")
    st.caption(f"共 {len(transitions_display):,} 行")
    st.download_button(
        label="下载 transitions CSV",
        data=dataframe_to_csv_bytes(transitions_display),
        file_name=f"{experiment_id}_transitions.csv",
        mime="text/csv",
        key="download_transitions_csv",
    )
    st.dataframe(transitions_display, width="stretch", height=320)

    st.subheader("4. 委托明细 (orders)")
    statuses = sorted(orders["status"].unique().tolist())
    selected = st.multiselect("按委托结果筛选", options=statuses, default=statuses,
                              key="ledger_order_status_filter")
    filtered_orders = orders.loc[orders["status"].isin(selected)]
    st.caption(f"当前显示 {len(filtered_orders):,} / {len(orders):,} 张委托")
    st.download_button(
        label="下载全部委托 CSV", data=dataframe_to_csv_bytes(orders),
        file_name=f"{experiment_id}_orders.csv", mime="text/csv", key="download_orders_csv",
    )
    st.dataframe(filtered_orders, width="stretch", height=320)


def _render_book(data: dict[str, Any]) -> None:
    book = data["book"]
    if book is None:
        st.info("在左侧勾选“持续订单簿”并运行仿真，即可按时间查看五档报价、委托与冻结资金。")
        return
    rules = data["params"]["book"]
    st.caption(f"订单最多有效 {rules.ttl_steps} 步，每 {rules.session_steps} 步重设参考价。"
               f"事件回放已核对 {len(data['audit'])} 个快照。")
    at = st.slider("查看时点（本步已结算）", 0, len(book) - 1, int(book.open_orders.idxmax()))
    row = book.iloc[at]
    state = data["states"].iloc[at]
    a, b, c, d = st.columns(4)
    a.metric("参考价（分）", int(row.reference_cents))
    b.metric("最近成交价（分）", int(row.price_cents))
    c.metric("买卖价差（分）", int(row.spread_cents) if row.two_sided else "缺少双边报价")
    d.metric("五档失衡", f"{row.imbalance:+.1%}" if pd.notna(row.imbalance) else "空簿")
    st.subheader("买卖五档")
    ladder = [{"档位": i, "买量（股）": int(row[f"bid{i}_qty"]),
               "买价（分）": int(row[f"bid{i}_cents"]) or None,
               "卖价（分）": int(row[f"ask{i}_cents"]) or None,
               "卖量（股）": int(row[f"ask{i}_qty"])} for i in range(1, 6)]
    st.dataframe(pd.DataFrame(ladder).astype("Int64"), hide_index=True, width="stretch")
    st.line_chart(book.set_index("time")[["bid_depth", "ask_depth"]].rename(
        columns={"bid_depth": "五档买量", "ask_depth": "五档卖量"}), height=220)
    st.subheader("投资者可用额度")
    accounts = [{"投资者": i, "在簿单数": state[f"a{i}_open_orders"],
                 "冻结现金（分）": state[f"a{i}_reserved_cents"], "可用现金（分）": state[f"a{i}_free_cash_cents"],
                 "预留卖出量（股）": state[f"a{i}_reserved_sell"], "可卖量（股）": state[f"a{i}_free_sell"]}
                for i in account_ids(data["states"].columns)]
    st.dataframe(pd.DataFrame(accounts), hide_index=True, width="stretch")
    st.subheader("该步发生的事件")
    events = data["events_display"]
    st.dataframe(events.loc[events.timestamp == at], width="stretch", hide_index=True)
    for col, name, label in zip(st.columns(3), ("book", "samples", "audit"), ("五档盘口", "行为样本", "回放核对")):
        col.download_button("下载" + label, dataframe_to_csv_bytes(data[name]),
                            file_name=f"{name}.csv", mime="text/csv")


def main() -> None:
    st.set_page_config(
        page_title="stock_abm 金融仿真可视化平台",
        layout="wide",
    )
    st.title("stock_abm 轻量级交互式金融仿真可视化平台")

    with st.sidebar:
        st.header("仿真参数配置")
        steps = st.slider(
            "仿真步数 (steps)",
            min_value=1,
            max_value=1000,
            value=100,
            step=10,
        )
        num_agents = st.slider(
            "投资者数量 (num_agents)",
            min_value=2,
            max_value=100,
            value=10,
            step=1,
        )
        seed = st.number_input(
            "随机种子 (seed)",
            min_value=0,
            max_value=1_000_000,
            value=42,
            step=1,
        )
        heterogeneous = st.checkbox("使用四类异质策略", help="随机、追涨、均值回归和成本敏感策略不使用仓位信号。")
        signal_val = st.slider(
            "外部信号 (signal，单位：百分点)",
            min_value=-100,
            max_value=100,
            value=0,
            step=1,
            disabled=heterogeneous,
        )
        shock_start = st.number_input("冲击开始时点", min_value=0, max_value=steps - 1,
                                     value=0, step=1, disabled=heterogeneous)
        arrival_mode = st.selectbox("委托入簿顺序", ("fixed", "random"),
                                   format_func=lambda mode: "按主体编号" if mode == "fixed" else "每步随机排列")

        persistent = st.checkbox("持续订单簿", help="允许跨步挂单、主动撤单和重新报价。")
        if persistent:
            ttl = st.number_input("订单有效步数", min_value=1, value=5, step=1)
            session = st.number_input("固定参考价时段（步）", min_value=1, value=20, step=1)

        with st.expander("市场交易规则", expanded=False):
            fee_bps = st.number_input("单边手续费（基点）", min_value=0, max_value=10000, value=0, step=1)
            allow_short = st.checkbox("允许做空", value=False)
            max_short = st.number_input("每人最大空头股数", min_value=1, value=5, step=1,
                                        disabled=not allow_short)
            limit_enabled = st.checkbox("启用涨跌幅限制", value=False)
            price_limit_bps = st.number_input("涨跌幅（基点）", min_value=0, value=100, step=1,
                                              disabled=not limit_enabled)

        with st.expander("高级初始参数（可选）", expanded=False):
            initial_cash_cents = st.number_input(
                "初始现金（分，initial_cash_cents）",
                min_value=100,
                max_value=100_000_000,
                value=100_000,
                step=10_000,
            )
            initial_shares = st.number_input(
                "初始持股（股，initial_shares）",
                min_value=0,
                max_value=1_000_000,
                value=100,
                step=10,
            )
            initial_price_cents = st.number_input(
                "初始价格（分，initial_price_cents）",
                min_value=1,
                max_value=1_000_000,
                value=1_000,
                step=100,
            )
            asset_id = st.text_input("标的资产代码 (asset_id)", value="STK1")
            experiment_id = st.text_input("实验标识 (experiment_id)", value="baseline")

        run_clicked = st.button(
            "运行仿真",
            type="primary",
            width="stretch",
        )

    if run_clicked or "book" not in st.session_state.get("sim_data", {}):
        with st.spinner("正在运行金融仿真并构建数据表..."):
            st.session_state["sim_data"] = execute_simulation(
                steps=int(steps),
                num_agents=int(num_agents),
                seed=int(seed),
                signal_val=0 if heterogeneous else int(signal_val),
                initial_cash_cents=int(initial_cash_cents),
                initial_shares=int(initial_shares),
                initial_price_cents=int(initial_price_cents),
                asset_id=asset_id.strip() or "STK1",
                experiment_id=experiment_id.strip() or "baseline",
                arrival_mode=arrival_mode,
                rules=MarketRules(allow_short, int(max_short) if allow_short else 0,
                                  int(price_limit_bps) if limit_enabled else None, int(fee_bps),
                                  book=BookRules(int(ttl), int(session)) if persistent else None),
                shock_start=0 if heterogeneous else int(shock_start), heterogeneous=heterogeneous,
            )

    sim_data = st.session_state["sim_data"]
    params = sim_data["params"]
    band = params["price_limit_bps"]
    band_label = "不限幅" if band is None else f"±{band} 基点"
    strategy_label = "四类异质策略" if params["heterogeneous"] else "随机与目标仓位策略"
    fees = int(sim_data["orders"]["fee_cents"].sum())
    st.caption(
        f"当前结果：experiment_id=`{params['experiment_id']}` | "
        f"asset=`{params['asset_id']}` | steps={params['steps']} | "
        f"num_agents={params['num_agents']} | seed={params['seed']} | "
        f"signal={params['signal']} 百分点，自时点 {params['shock_start']} 起；"
        f"入簿顺序 {params['arrival_mode']} | 空头上限 {params['short_limit']} 股 | {band_label} | "
        f"{strategy_label} | 单边费率 {params['fee_bps']} 基点 | 手续费账户 {fees} 分"
    )

    tab_overview, tab_accounts, tab_book, tab_ledger = st.tabs(
        ["市场概览", "投资者账户", "五档回放", "数据账本"]
    )
    with tab_overview:
        _render_market_overview(sim_data["events"], sim_data["states"])
    with tab_accounts:
        _render_investor_accounts(sim_data["states"])
    with tab_book:
        _render_book(sim_data)
    with tab_ledger:
        _render_data_ledger(
            sim_data["events_display"],
            sim_data["states_display"],
            sim_data["transitions_display"],
            params["experiment_id"],
            sim_data["orders"],
        )


if __name__ == "__main__":
    main()

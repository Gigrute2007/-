"""输出可离线查看的单次及配对实验 PNG 图。使用 Agg 画布，无需图形桌面。"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dataset import account_ids


EVENT_LABELS = {
    "buy_order_submitted": "Buy order submitted",
    "sell_order_submitted": "Sell order submitted",
    "trade": "Trade",
    "order_rejected": "Order rejected",
    "order_expired": "Order expired",
    "asset_transfer": "Share transfer",
    "cash_transfer": "Cash transfer",
    "price_update": "Price update",
    "fee_transfer": "Fee transfer",
    "position_transfer": "Position transfer",
    "variation_margin": "Mark-to-market",
    "margin_reduction": "Margin reduction",
}
AGENT_COLORS = (
    "#24658a", "#d15a35", "#31865a", "#7352a2", "#b78414",
    "#2c9492", "#ba5484", "#73644e", "#677a34", "#516aa2",
)


def _style_time_axis(axis: Axes, title: str, unit: str) -> None:
    """相同的时间坐标和单位标法有助于对照多张图。"""
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axis.set_ylabel(unit)
    axis.grid(axis="y", color="#dce3e6", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)


def _market_chart(events: pd.DataFrame, states: pd.DataFrame, path: Path) -> None:
    figure = Figure(figsize=(12, 8.5), constrained_layout=True)
    canvas = FigureCanvasAgg(figure)
    grid = figure.add_gridspec(3, 2, height_ratios=[1.6, 1, 1])
    figure.suptitle("Market activity and conservation", fontsize=17, fontweight="bold")
    time = states["time"]
    marker = "o" if len(time) == 1 else None

    price = figure.add_subplot(grid[0, 0])
    price.plot(time, states["price_cents"] / 100, color="#24658a", linewidth=1.9, marker=marker)
    _style_time_axis(price, "Last execution price", "Currency units")
    price.set_xlabel("Time step")
    volume = figure.add_subplot(grid[0, 1], sharex=price)
    volume.bar(time, states["volume"], color="#31865a", width=0.85)
    _style_time_axis(volume, "Executed volume per step", "Shares")
    volume.set_xlabel("Time step")
    volume.yaxis.set_major_locator(MaxNLocator(integer=True))

    for grid_row, field, title, unit in (
        (1, "total_cash_cents", "Cash conservation", "Difference (cents)"),
        (2, "total_shares", "Share conservation", "Difference (shares)"),
    ):
        axis = figure.add_subplot(grid[grid_row, 0], sharex=price)
        initial = int(states[field].iloc[0])
        difference = states[field] - initial
        axis.plot(time, difference, color="#24658a", linewidth=1.7, marker=marker)
        _style_time_axis(axis, title, unit)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        if (difference == 0).all():
            axis.set_ylim(-1, 1)
        axis.text(
            0.02, 0.93,
            f"Initial: {initial:,}   |   Max. abs. difference: {int(difference.abs().max()):,}",
            transform=axis.transAxes, va="top", fontsize=8, color="#40545e",
        )
        axis.set_xlabel("Time step")

    counts = events["event_type"].value_counts()
    # 补零后，未出现的事件类型也能在图上找到。新添加的类型会自动追加。
    kinds = list(EVENT_LABELS) + sorted(set(counts.index) - set(EVENT_LABELS))
    labels = [EVENT_LABELS.get(kind, kind) for kind in kinds]
    values = [int(counts.get(kind, 0)) for kind in kinds]
    event_axis = figure.add_subplot(grid[1:, 1])
    bars = event_axis.barh(labels, values, color="#50768a", height=0.62)
    event_axis.bar_label(bars, padding=3, fontsize=8)
    event_axis.invert_yaxis()
    event_axis.set_xlim(0, max(1, max(values) * 1.16))
    event_axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    event_axis.spines["top"].set_visible(False)
    event_axis.spines["right"].set_visible(False)
    event_axis.set_title("Recorded events by type", loc="left", fontsize=11, fontweight="bold")
    event_axis.set_xlabel("Number of event records")
    # print_figure 直接使用 Agg 保存，不会打开阻塞仿真的交互窗口。
    canvas.print_figure(path, dpi=145)


def _portfolio_chart(states: pd.DataFrame, path: Path) -> None:
    agent_ids = account_ids(states.columns)
    legend_rows = math.ceil(len(agent_ids) / 5)
    figure = Figure(figsize=(11, 8.4 + 0.25 * legend_rows), constrained_layout=True)
    canvas = FigureCanvasAgg(figure)
    grid = figure.add_gridspec(4, 1, height_ratios=[1, 1, 1, max(0.12, 0.12 * legend_rows)])
    figure.suptitle("Investor portfolios", fontsize=17, fontweight="bold")
    cash_axis = figure.add_subplot(grid[0])
    share_axis = figure.add_subplot(grid[1], sharex=cash_axis)
    wealth_axis = figure.add_subplot(grid[2], sharex=cash_axis)
    time = states["time"]
    for index, agent_id in enumerate(agent_ids):
        cash = states[f"a{agent_id}_cash_cents"]
        shares = states[f"a{agent_id}_shares"]
        # 总资产以该步最后成交价估值；它随估值变化，不属于守恒量。
        wealth = cash + shares * states["price_cents"]
        style = {
            "color": AGENT_COLORS[index % len(AGENT_COLORS)], "linewidth": 1.4,
            "marker": "o" if len(time) == 1 else None,
        }
        cash_axis.plot(time, cash / 100, label=f"Agent {agent_id}", **style)
        share_axis.step(time, shares, where="post", **style)
        wealth_axis.plot(time, wealth / 100, **style)

    _style_time_axis(cash_axis, "Cash balance", "Currency units")
    _style_time_axis(share_axis, "Shareholdings", "Shares")
    share_axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    _style_time_axis(wealth_axis, "Total wealth at the last execution price", "Currency units")
    wealth_axis.set_xlabel("Time step")
    for axis in (cash_axis, share_axis):
        axis.tick_params(labelbottom=False)
    legend = figure.add_subplot(grid[3])
    legend.axis("off")
    handles, labels = cash_axis.get_legend_handles_labels()
    legend.legend(handles, labels, loc="center", ncol=min(5, len(agent_ids)), frameon=False)
    canvas.print_figure(path, dpi=145)


def plot_results(events: pd.DataFrame, states: pd.DataFrame, output_dir: Path) -> list[Path]:
    """输出市场概览和主体面板；图中 1 货币单位等于 CSV 中的 100 分。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    market_path = output_dir / "market_overview.png"
    portfolio_path = output_dir / "investor_portfolios.png"
    _market_chart(events, states, market_path)
    _portfolio_chart(states, portfolio_path)
    return [market_path, portfolio_path]


def plot_study(pairs: pd.DataFrame, output_dir: Path) -> Path:
    """把两组对照按种子配对。两张图都让正数代表多规则样本有利。"""
    fonts = {item.name for item in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei")
                 if f in fonts), None)
    scenarios = ("seen", "unseen", "short_stock", "contract")
    labels = (["原规则股票", "未见参数股票", "可做空股票", "类期货合约"] if font else
              ["Seen stock", "Unseen stock", "Shortable stock", "Contract"])
    n = pairs.seed.nunique()
    with rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False}):
        fig = Figure(figsize=(12, 5.6), facecolor="white")
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, sharey=True)
        fig.subplots_adjust(left=.15, right=.89, top=.72, bottom=.22, wspace=.39)
        fig.text(.045, .88, "多规则股票样本能改善行为预测吗？" if font else "Do multiple stock regimes help?",
                 color="#162f46", fontsize=19, weight="bold")
        subtitle = (f"条件频率模型    /    {n} 个独立测试种子    /    每个点代表同一种子下的两组差值，菱形为均值"
                    if font else f"Conditional frequencies    /    {n} test seeds    /    Dots are paired differences, diamonds are means")
        fig.text(.045, .80, subtitle, color="#485f73", fontsize=11)
        for number, (axis, name, title, en) in enumerate([
                (axes[0], "accuracy_delta_pp", "方向准确率提高值（百分点）", "Accuracy gain (pp)"),
                (axes[1], "brier_delta", "概率误差减少值（Brier 分数）", "Brier score reduction")]):
            axis.set_title(title if font else en, loc="left", pad=12, color="#162f46", weight="bold")
            axis.axvline(0, color="#758da0", linestyle="--", linewidth=1)
            for row, scenario in enumerate(scenarios):
                values = pairs.loc[pairs.scenario == scenario, name] * (-1 if number else 1)
                y = 3 - row
                # 纵向错开重叠的种子，不改变实际测量值。
                axis.scatter(values, [y + ((j % 7) - 3) * .058 for j in range(len(values))],
                             c=["#167769" if v >= 0 else "#b15231" for v in values],
                             alpha=.44, s=24, edgecolors="none")
                mean = values.mean()
                axis.scatter(mean, y, marker="D", color="#102f4a", edgecolors="white", s=90, zorder=3)
                axis.text(1.025, y, f"{mean:+.4f}" if number else f"{mean:+.2f}",
                          transform=axis.get_yaxis_transform(), va="center", color="#102f4a", weight="bold")
            axis.set_yticks([3, 2, 1, 0], labels)
            axis.set_ylim(-.5, 3.5)
            axis.tick_params(length=0, pad=8, colors="#485f73")
            axis.spines[:].set_visible(False)
            axis.grid(axis="x", color="#e3eaf0")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.set_axisbelow(True)
        note = ("虚线右侧代表多规则组表现更好。左图用多规则减单规则，右图用单规则减多规则。结果仅来自仿真。"
                if font else "Positive values favor multiple regimes. Accuracy uses multi minus single. Brier uses single minus multi. Simulation only.")
        fig.text(.045, .055, note, color="#485f73", fontsize=10)
        path = Path(output_dir) / "study.png"
        canvas.print_figure(path, dpi=145)
        return path


def plot_comparison(paired: pd.DataFrame, output_dir: Path, *, start: int, end: int,
                    signal: int) -> Path:
    """展示各个种子的冲击组减对照组。横线是四分位区间，不是置信区间。"""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei")
    font = next((name for name in fonts if name in installed), None)
    # 电脑上缺少中文字体时改用英文，避免生成无法辨认的方框。
    title = "提高目标仓位后的订单与成交变化" if signal > 0 else "降低目标仓位后的订单与成交变化"
    n = paired.seed.nunique()
    subtitle = (f"目标仓位信号 {signal:+d} 个百分点    /    决策时点 {start} 至 {end-1}    /    "
                f"{n} 个种子分别计算冲击组与对照组之差")
    note = "浅色点为各个种子的差值，粗线为第 25 至 75 百分位区间，深色点和右侧数值为中位数。"
    labels = ["固定入簿", "随机入簿"]
    if not font:
        title = "Orders and trades after a shift in target allocations"
        subtitle = f"Signal {signal:+d} pp    /    Decisions {start} to {end-1}    /    Shock minus control for {n} seeds"
        note = "Light dots show individual seeds. Bars show the middle 50%. Dark dots and labels show medians."
        labels = ["Fixed", "Random"]
    panels = [
        ("buy_accepted_shares", "受理买单量（股）", "Accepted buy quantity (shares)"),
        ("buy_expired_shares", "买单到期余量（股）", "Expired buy quantity (shares)"),
        ("volume_shares", "市场成交量（股）", "Traded volume (shares)"),
        ("price_change_cents", "股价变动（分）", "Price change (cents)"),
    ]
    with rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False}):
        figure = Figure(figsize=(12, 6.5), facecolor="white")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        figure.subplots_adjust(left=.11, right=.90, bottom=.16, top=.74, wspace=.52, hspace=.75)
        figure.text(.045, .89, title, size=19, weight="bold", color="#15334f")
        figure.text(.045, .82, subtitle, size=11, color="#415a72")
        figure.text(.045, .042, note, size=10, color="#415a72")
        for axis, (metric, zh, en) in zip(axes.flat, panels):
            axis.set_title(zh if font else en, loc="left", fontsize=12, weight="bold", color="#15334f")
            axis.axvline(0, color="#8699aa", linewidth=1, linestyle="--")
            for y, mode, color in [(1, "fixed", "#23649b"), (0, "random", "#087c70")]:
                values = paired.loc[paired.comparison == f"shock_effect_{mode}", metric]
                # 仅在纵向错开小点，横向保留每个种子的实际差值。
                offsets = [y + ((i % 5) - 2) * .073 for i in range(len(values))]
                axis.scatter(values, offsets, color=color, s=24, alpha=.31, edgecolors="none")
                q25, median, q75 = values.quantile([.25, .5, .75])
                axis.plot([q25, q75], [y, y], color=color, lw=5, solid_capstyle="round")
                axis.scatter(median, y, color=color, s=87, edgecolors="white", linewidths=1.3, zorder=4)
                axis.text(1.04, y, f"{median:+.1f}", transform=axis.get_yaxis_transform(),
                          va="center", color=color, fontsize=11, weight="bold")
            axis.set_yticks([1, 0], labels)
            axis.set_ylim(-.48, 1.48)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axis.grid(axis="x", color="#e2ebf0", linewidth=.8)
            axis.set_axisbelow(True)
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0, pad=8, colors="#415a72")
        path = Path(output_dir) / "comparison.png"
        canvas.print_figure(path, dpi=150)
        return path

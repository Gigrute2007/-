"""从仿真轨迹构建逐主体的行为样本。特征与待预测行为分开定义。"""

from collections import defaultdict

import pandas as pd

from simulation import SimulationResult


# 只有白名单内的量可以作为行为预测输入。主体、实验编号、时间、当步事件均被排除。
FEATURES = (
    "x_return", "x_mean_gap", "x_volume", "x_imbalance", "x_has_depth",
    "x_spread", "x_two_sided", "x_previous_side", "x_position", "x_cash",
    "x_free_cash", "x_signal", "x_has_limit", "x_limit", "x_upper_gap", "x_lower_gap",
    "x_fee", "x_short_allowed", "x_short_cap", "x_margin", "x_is_contract",
)
TARGETS = ("y_side", "y_aggressiveness", "y_size", "y_has_order")


def _last_book(remaining: list[tuple[str, int, int]], price: int) -> dict[str, float]:
    """上一时间步到期前的残余订单簿。期末清空后，这里只保留历史观测。"""
    bids = [(p, q) for side, p, q in remaining if side == "buy"]
    asks = [(p, q) for side, p, q in remaining if side == "sell"]
    buy, sell = sum(q for _, q in bids), sum(q for _, q in asks)
    both = bool(bids and asks)
    return {
        "x_imbalance": (buy - sell) / (buy + sell) if buy + sell else 0.0,
        "x_has_depth": int(buy + sell > 0),
        "x_spread": (min(asks)[0] - max(bids)[0]) / price if both else 0.0,
        "x_two_sided": int(both),
    }


def behavior_samples(result: SimulationResult) -> pd.DataFrame:
    """每行对应某位主体在 t 的一次决策。y 是其申报意图，包含持有和后续遭拒的申报。"""
    rules = result.rules
    remaining = defaultdict(list)
    for event in result.events:
        if event["event_type"] == "order_expired":
            params = event["parameters"]
            remaining[event["timestamp"]].append((event["action"], params["limit_cents"], params["quantity"]))
    initial = result.states[0]
    rows = []
    for t, actions in enumerate(result.actions):
        state = result.states[t]
        price = state["price_cents"]
        previous = result.states[max(0, t - 1)]["price_cents"]
        prices = [s["price_cents"] for s in result.states[max(0, t - 4):t + 1]]
        bounds = rules.price_bounds(price)
        market = {
            "x_return": (price - previous) / previous,
            "x_mean_gap": (sum(prices) - len(prices) * price) / (len(prices) * price),
            # 时间戳 t 的到期事件来自 t-1 的决策。当步动作产生的 t+1 事件一律不可用。
            **_last_book(remaining[t], price),
            "x_signal": result.environments[t].signal / 100,
            "x_has_limit": int(bounds is not None),
            "x_limit": (rules.price_limit_bps or 0) / 10_000,
            "x_upper_gap": (bounds[1] - price) / price if bounds else 0.0,
            "x_lower_gap": (price - bounds[0]) / price if bounds else 0.0,
            "x_fee": rules.fee_bps / 10_000,
            "x_short_allowed": int(rules.allow_short),
            "x_margin": (rules.margin_bps or 0) / 10_000,
            "x_is_contract": int(rules.margin_bps is not None),
        }
        for i, action in actions.items():
            # 初始权益只使用期初已知量。各合约乘数为 1，已盯市账户不得再加名义本金。
            capital = initial[f"a{i}_cash_cents"]
            if rules.margin_bps is None:
                capital += initial[f"a{i}_shares"] * initial["price_cents"]
            scale = max(1, capital)
            cash = state[f"a{i}_cash_cents"]
            reserved = state.get(f"a{i}_margin_cents", 0)
            side = int(action.side)
            rows.append({
                "experiment_id": result.experiment_id, "time": t, "agent_id": i, **market,
                "x_previous_side": int(result.actions[t - 1][i].side) if t else 0,
                "x_volume": state["volume"] * price / (len(actions) * scale),
                "x_position": state[f"a{i}_shares"] * price / scale,
                "x_cash": cash / scale, "x_free_cash": (cash - reserved) / scale,
                "x_short_cap": -rules.min_shares * price / scale,
                "y_side": side, "y_aggressiveness": side * (action.limit_cents - price) / price,
                "y_size": action.quantity * price / scale, "y_has_order": int(side != 0),
            })
    return pd.DataFrame.from_records(rows, columns=["experiment_id", "time", "agent_id", *FEATURES, *TARGETS])


def behavior_xy(samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """取出数值输入与标签。报价和规模的损失仅在 y_has_order=1 时计算。"""
    return samples.loc[:, list(FEATURES)].copy(), samples.loc[:, list(TARGETS)].copy()

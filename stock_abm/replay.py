"""从初始账户和逐笔事件回放单个实验，逐时点核对账本、预留和盘口。"""

import argparse
import json
from collections import defaultdict
from io import StringIO
from pathlib import Path

import pandas as pd

from book import book_snapshot
from config import BookRules, MarketRules
from dataset import account_ids, book_table, build_order_table
from order import Order, Side


def audit(events: pd.DataFrame, states: pd.DataFrame, rules: MarketRules) -> pd.DataFrame:
    """不调用策略或撮合引擎。以 trade 为唯一经济成交，独立核对其关联事件。"""
    if states.empty or states.time.tolist() != list(range(len(states))) or states.experiment_id.nunique() != 1:
        raise ValueError("请给出单个实验从 0 开始的连续快照")
    events = events.sort_values("event_id")
    if (not events.experiment_id.eq(states.experiment_id.iloc[0]).all()
            or events.event_id.tolist() != list(range(1, len(events) + 1))
            or not events.timestamp.is_monotonic_increasing
            or not events.timestamp.between(1, len(states) - 1).all()):
        raise ValueError("事件编号、时间或实验编号不一致")
    orders = build_order_table(events, book_mode=rules.book is not None)
    by_time = defaultdict(list)
    for event in events.itertuples(index=False):
        by_time[event.timestamp].append(event)

    first = states.iloc[0]
    agents = account_ids(states.columns)
    cash = {i: int(first[f"a{i}_cash_cents"]) for i in agents}
    positions = {i: int(first[f"a{i}_shares"]) for i in agents}
    total, net = sum(cash.values()), sum(positions.values())
    price = reference = int(first.price_cents)
    fees = 0
    live = {}
    results = []
    for t, recorded in enumerate(states.to_dict("records")):
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(f"时点 {t} 回放不一致：{message}")

        basis = {i: positions[i] * price for i in agents}
        volume = count = 0
        children = {}
        marked = False
        for ev in by_time[t]:
            kind = ev.event_type
            p = json.loads(ev.parameters) if isinstance(ev.parameters, str) else ev.parameters
            before = json.loads(ev.pre_state) if isinstance(ev.pre_state, str) else ev.pre_state
            after = json.loads(ev.post_state) if isinstance(ev.post_state, str) else ev.post_state
            if kind in ("buy_order_submitted", "sell_order_submitted"):
                side = Side.BUY if kind.startswith("buy") else Side.SELL
                require(ev.action == side.name.lower() and ev.agent_id in cash
                        and type(p["quantity"]) is int and p["quantity"] > 0
                        and type(p["limit_cents"]) is int and p["limit_cents"] > 0, "委托信息")
                require(before == {"status": "absent", "remaining": 0}
                        and after == {"status": "open", "remaining": p["quantity"]}, "受理状态")
                deadline = t
                if rules.book:
                    end = ((t - 1) // rules.book.session_steps + 1) * rules.book.session_steps
                    deadline = min(t + rules.book.ttl_steps - 1, end)
                require(deadline == (p.get("expires_at") if rules.book else t), "订单到期时点")
                bounds = rules.price_bounds(reference)
                require(not bounds or bounds[0] <= p["limit_cents"] <= bounds[1], "越界委托")
                live[p["order_id"]] = Order(p["order_id"], int(ev.agent_id), side, p["limit_cents"],
                                            p["quantity"], p["quantity"], submitted_at=t, expires_at=deadline)
            elif kind in ("order_cancelled", "order_expired", "order_risk_cancelled", "order_replaced"):
                old = live.pop(p["order_id"])
                require(old.remaining == p["quantity"], "终止余量")
                require(before == {"status": "open", "remaining": old.remaining}
                        and after == {"status": kind.removeprefix("order_"), "remaining": 0}, "终止状态")
                if rules.book:
                    reason = "agent_request"
                    if kind == "order_expired":
                        reason = "session_end" if t % rules.book.session_steps == 0 else "ttl"
                    elif kind == "order_risk_cancelled":
                        reason = "margin_recheck"
                    require(reason == p.get("reason"), "订单终止原因")
            elif kind == "trade":
                buy, sell = live[p["buy_order_id"]], live[p["sell_order_id"]]
                buyer, seller = buy.agent_id, sell.agent_id
                qty, amount = p["quantity"], p["amount_cents"]
                taker = max((buy, sell), key=lambda o: o.order_id)
                require(ev.agent_id == taker.agent_id and ev.action == taker.side.name.lower(), "主动成交方")
                require(before == {"buy_remaining": buy.remaining, "sell_remaining": sell.remaining,
                                   "volume": volume, "trade_count": count}, "成交前状态")
                require(after == {"buy_remaining": buy.remaining - qty, "sell_remaining": sell.remaining - qty,
                                  "volume": volume + qty, "trade_count": count + 1}, "成交后状态")
                resting = min((buy, sell), key=lambda o: o.order_id)
                require(buyer != seller and p["price_cents"] == resting.limit_cents, "自成交或定价")
                require(qty == min(buy.remaining, sell.remaining), "未按最小余量成交")
                # 只比较新单到达时已在簿的对手单。后续提交即使报价更好也不能抢先。
                incoming = max(buy.order_id, sell.order_id)
                eligible = [o for o in live.values() if o.side == resting.side and o.order_id < incoming]
                best = min(eligible, key=lambda o: (-int(o.side) * o.limit_cents, o.order_id))
                require(best.order_id == resting.order_id, "价格或时间优先级")
                volume += qty
                count += 1
                unit = "shares" if rules.margin_bps is None else "contracts"
                old_positions = {"buyer_" + unit: positions[buyer], "seller_" + unit: positions[seller]}
                positions[buyer] += qty
                positions[seller] -= qty
                new_positions = {"buyer_" + unit: positions[buyer], "seller_" + unit: positions[seller]}
                if rules.margin_bps is None:
                    old_cash = {"buyer_cash_cents": cash[buyer], "seller_cash_cents": cash[seller]}
                    cash[buyer] -= amount
                    cash[seller] += amount
                    children[ev.event_id, "cash_transfer", buyer] = (
                        {"from_agent_id": buyer, "to_agent_id": seller, "amount_cents": amount},
                        old_cash, {"buyer_cash_cents": cash[buyer], "seller_cash_cents": cash[seller]})
                    children[ev.event_id, "asset_transfer", seller] = (
                        {"from_agent_id": seller, "to_agent_id": buyer, "quantity": qty},
                        old_positions, new_positions)
                else:
                    basis[buyer] += amount
                    basis[seller] -= amount
                    children[ev.event_id, "position_transfer", seller] = (
                        {"buyer_id": buyer, "seller_id": seller, "quantity": qty, "notional_cents": amount},
                        old_positions, new_positions)
                for order in (buy, sell):
                    old_fee = rules.fee(order.filled_amount_cents)
                    order.remaining -= qty
                    order.filled_amount_cents += amount
                    extra = rules.fee(order.filled_amount_cents) - old_fee
                    if extra:
                        old_balance = {"cash_cents": cash[order.agent_id], "fee_account_cents": fees}
                        cash[order.agent_id] -= extra
                        fees += extra
                        children[ev.event_id, "fee_transfer", order.agent_id] = (
                            {"order_id": order.order_id, "amount_cents": extra}, old_balance,
                            {"cash_cents": cash[order.agent_id], "fee_account_cents": fees})
                    if order.remaining == 0:
                        del live[order.order_id]
                if price != p["price_cents"]:
                    previous = price
                    price = p["price_cents"]
                    children[ev.event_id, "price_update", None] = (
                        {"price_cents": price}, {"price_cents": previous}, {"price_cents": price})
            elif kind in ("price_update", "fee_transfer", "cash_transfer", "asset_transfer", "position_transfer"):
                key = ev.related_event_id, kind, None if pd.isna(ev.agent_id) else int(ev.agent_id)
                require(children.pop(key, None) == (p, before, after), f"成交关联事件 {ev.event_id}")
            elif kind == "variation_margin":
                pnl = {i: positions[i] * price - basis[i] for i in agents}
                require(rules.margin_bps is not None and not marked and sum(pnl.values()) == 0
                        and p["mark_cents"] == price and p["pnl_cents"] == {str(i): v for i, v in pnl.items()},
                        "盯市盈亏")
                require(before == {str(i): v for i, v in cash.items()}, "盯市前账户")
                for i, change in pnl.items():
                    cash[i] += change
                require(after == {str(i): v for i, v in cash.items()}, "盯市后账户")
                marked = True
            elif kind == "margin_reduction":
                i, j = int(ev.agent_id), p["other_id"]
                require(rules.margin_bps is not None and positions[i] * positions[j] < 0
                        and p["mark_cents"] == price, "减仓方向或价格")
                capacity = cash[i] * 10000 // (price * rules.margin_bps)
                require(p["quantity"] == min(abs(positions[i]) - capacity, abs(positions[j]))
                        and p["quantity"] > 0, "减仓数量")
                change = p["quantity"] if positions[i] > 0 else -p["quantity"]
                require(before == {"contracts": positions[i], "other_contracts": positions[j]}, "减仓前头寸")
                positions[i] -= change
                positions[j] += change
                require(after == {"contracts": positions[i], "other_contracts": positions[j]}, "减仓后头寸")
                basis[i] -= change * price
                basis[j] += change * price
            elif kind in ("order_rejected", "order_control_rejected"):
                require(before == after, "拒单改变状态")
            else:
                raise ValueError(f"无法回放未知事件 {kind}")
        require(not children, "缺少成交关联事件")
        require(not any(o.expires_at <= t for o in live.values()), "有效期结束后仍有挂单")
        if rules.margin_bps and not marked:
            require(all(positions[i] * price == basis[i] for i in agents), "缺少盯市结算")
        if not rules.book or t % rules.book.session_steps == 0:
            reference = price
        require(sum(cash.values()) + fees == total and sum(positions.values()) == net, "资产守恒")
        expected = {"price_cents": price, "volume": volume, "trade_count": count,
                    "total_cash_cents": total, "total_shares": net}
        if rules.fee_bps:
            expected["fee_account_cents"] = fees
        for i in agents:
            require(cash[i] >= 0 and positions[i] >= rules.min_shares, "账户下限")
            expected[f"a{i}_cash_cents"] = cash[i]
            expected[f"a{i}_shares"] = positions[i]
            if rules.margin_bps:
                margin = (abs(positions[i]) * price * rules.margin_bps + 9999) // 10000
                require(margin <= cash[i], "保证金")
                expected[f"a{i}_margin_cents"] = margin
        if rules.book:
            expected["time"] = t
            expected.update(book_snapshot(list(live.values()), expected, rules, agents, reference))
            require(all(min(expected[f"a{i}_free_sell"], expected[f"a{i}_free_cash_cents"]) >= 0
                        for i in agents), "冻结额度")
        for field, value in expected.items():
            require(recorded.get(field) == value, field)
        results.append({"time": t, "open_orders": len(live), "trade_count": count, "volume": volume,
                        "fee_account_cents": fees, "price_cents": price, "verified": 1})
    if orders.fee_cents.sum() != fees:
        raise ValueError("整单费用不匹配")
    return pd.DataFrame(results)


def replay_directory(folder: Path) -> pd.DataFrame:
    """直接回读已导出的 CSV，适合复核他人交付的实验文件。"""
    meta = json.loads((folder / "experiment.json").read_text("utf-8"))
    config = meta["config"]
    raw = config["rules"]
    if raw.get("book"):
        raw["book"] = BookRules(**raw["book"])
    rules = MarketRules(**raw)
    states = pd.read_csv(folder / "market_states.csv", dtype={"experiment_id": str}, keep_default_na=False)
    events = pd.read_csv(folder / "events.csv", dtype={"experiment_id": str, "asset_id": str},
                         keep_default_na=False, na_values={"agent_id": [""], "related_event_id": [""]})
    ids = account_ids(states.columns)
    if (len(states) != config["steps"] + 1 or not states.experiment_id.eq(meta["experiment_id"]).all()
            or not events.asset_id.eq(config["asset_id"]).all() or ids != list(range(1, config["num_agents"] + 1))
            or states.price_cents.iloc[0] != config["initial_price_cents"]
            or any(states[f"a{i}_{k}"].iloc[0] != config["initial_" + k]
                   for k in ("cash_cents", "shares") for i in ids)):
        raise ValueError("快照或事件与实验配置不一致")
    checks = audit(events, states, rules)
    # 在数据落盘后再检验派生表，保留空值和整数编号的文本精度。
    if (folder / "orders.csv").exists():
        orders = build_order_table(events, book_mode=rules.book is not None)
        actual = pd.read_csv(folder / "orders.csv", dtype=str, keep_default_na=False)
        expected = pd.read_csv(StringIO(orders.to_csv(index=False)), dtype=str, keep_default_na=False)
        if not actual.equals(expected):
            raise ValueError("orders.csv 与事件重建结果不一致")
    if rules.book and (folder / "book.csv").exists():
        actual = pd.read_csv(folder / "book.csv", dtype={"experiment_id": str}, keep_default_na=False,
                             na_values={"imbalance": [""], "relative_spread": [""]})
        try:
            pd.testing.assert_frame_equal(actual, book_table(states), check_dtype=False, rtol=1e-12, atol=1e-15)
        except AssertionError as error:
            raise ValueError("book.csv 与重建盘口不一致") from error
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="回放单次仿真的事件，逐时点核对市场快照")
    parser.add_argument("folder", type=Path)
    report = replay_directory(parser.parse_args().folder)
    print(f"回放通过：{len(report)} 个快照，{report.trade_count.sum()} 笔成交。")

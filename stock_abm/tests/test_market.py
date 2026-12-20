"""手算小市场的撮合、结算与事件关联。默认按主体编号从小到大处理订单。"""

import unittest

from agent import Agent
from asset import Stock
from config import Config, Environment, MarketRules
from event import EventLog
from market import Market
from order import Action, Side
from strategy import RandomStrategy


class MarketTests(unittest.TestCase):
    def make_market(self, accounts: list[tuple[int, int]], rules: MarketRules = MarketRules(),
                    price_cents: int = 100) -> Market:
        """每个元组是一个主体的初始（现金分，股数），主体从 1 编号。"""
        self.log = EventLog("unit")
        agents = [
            Agent(i, cash, shares, RandomStrategy())
            for i, (cash, shares) in enumerate(accounts, start=1)
        ]
        stock = Stock("TEST", price_cents, sum(shares for _, shares in accounts))
        return Market(agents, stock, self.log, rules=rules)

    def events(self, event_type: str) -> list[dict[str, object]]:
        return [row for row in self.log.rows if row["event_type"] == event_type]

    def test_arrival_sequence_sets_resting_price(self) -> None:
        actions = {1: Action(Side.SELL, 99, 3), 2: Action(Side.BUY, 102, 3)}
        for sequence, expected in [(None, 99), ((2, 1), 102)]:
            market = self.make_market([(0, 3), (310, 0)])
            market.step(actions, Environment(), arrival_order=sequence)
            state = market.snapshot()
            self.assertEqual((state["price_cents"], state["volume"]), (expected, 3))
            self.assertEqual((state["total_cash_cents"], state["total_shares"]), (310, 3))
            self.assertEqual(state["a1_cash_cents"], expected * 3)

    def test_invalid_arrival_sequence_leaves_market_untouched(self) -> None:
        market = self.make_market([(0, 3), (310, 0)])
        before = market.snapshot()
        actions = {1: Action(Side.SELL, 99, 3), 2: Action(Side.BUY, 102, 3)}
        for sequence in [(1, 1), (2,), (2, 3), (True, 2), (1, 2, 1)]:
            with self.assertRaises(ValueError):
                market.step(actions, Environment(), arrival_order=sequence)
            self.assertEqual(before, market.snapshot())
            self.assertEqual(self.log.rows, [])

    def test_short_sale_to_limit_then_cover(self) -> None:
        rules = MarketRules(allow_short=True, max_short_shares=3)
        market = self.make_market([(0, 2), (1_000, 4)], rules)
        market.step({1: Action(Side.SELL, 100, 5), 2: Action(Side.BUY, 100, 5)}, Environment())
        opened = market.snapshot()
        self.assertEqual((opened["a1_shares"], opened["a2_shares"], opened["a1_cash_cents"]), (-3, 9, 500))
        self.assertEqual((opened["total_shares"], opened["total_cash_cents"]), (6, 1_000))
        self.assertEqual(self.events("asset_transfer")[0]["post_state"]["seller_shares"], -3)

        market.step({1: Action(Side.SELL, 100, 1), 2: Action(Side.BUY, 100, 1)}, Environment())
        rejected, = self.events("order_rejected")
        self.assertEqual(rejected["parameters"]["reason"], "short_limit_exceeded")
        self.assertEqual(rejected["pre_state"], rejected["post_state"])
        self.assertEqual((market.snapshot()["volume"], market.snapshot()["a1_shares"]), (0, -3))

        market.step({1: Action(Side.BUY, 90, 3), 2: Action(Side.SELL, 90, 3)}, Environment())
        closed = market.snapshot()
        self.assertEqual((closed["a1_shares"], closed["a2_shares"], closed["a1_cash_cents"]), (0, 6, 230))
        self.assertEqual((closed["total_shares"], closed["total_cash_cents"]), (6, 1_000))

    def test_short_limit_validation_and_default_no_shorting(self) -> None:
        for limits in [MarketRules(), MarketRules(max_short_shares=3)]:
            with self.subTest(limits=limits):
                market = self.make_market([(0, 1), (1_000, 2)], limits)
                market.step({1: Action(Side.SELL, 100, 2), 2: Action(Side.BUY, 100, 2)}, Environment())
                self.assertEqual(self.events("order_rejected")[0]["parameters"]["reason"], "insufficient_shares")
                self.assertEqual((market.snapshot()["a1_shares"], market.snapshot()["volume"]), (1, 0))
        for kwargs in [dict(allow_short=1), dict(max_short_shares=-1), dict(max_short_shares=True),
                       dict(allow_short=True, max_short_shares=0), dict(price_limit_bps=-1),
                       dict(price_limit_bps=True), dict(price_limit_bps=2.5)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MarketRules(**kwargs)
        with self.assertRaises(ValueError):
            Config(rules={})  # type: ignore[arg-type]

    def test_both_quote_sides_must_use_integer_price_band(self) -> None:
        # 101 分的 10% 为 10.1 分，合法整数价格为 [91, 111]。
        rules = MarketRules(price_limit_bps=1_000)
        for side in (Side.SELL, Side.BUY):
            for price in (90, 91, 111, 112):
                with self.subTest(side=side, price=price):
                    market = self.make_market([(1_000, 5), (1_000, 5)], rules, price_cents=101)
                    opposite = Action(Side.BUY, 111, 1) if side == Side.SELL else Action(Side.SELL, 91, 1)
                    market.step({1: Action(side, price, 1), 2: opposite}, Environment())
                    state = market.snapshot()
                    if price in (91, 111):
                        self.assertEqual((state["price_cents"], state["volume"]), (price, 1))
                        self.assertEqual(self.events("order_rejected"), [])
                    else:
                        rejected, = self.events("order_rejected")
                        self.assertEqual(rejected["parameters"]["reason"], "price_out_of_limit")
                        self.assertEqual(rejected["pre_state"], rejected["post_state"])
                        self.assertEqual((state["price_cents"], state["volume"], state["a1_shares"]), (101, 0, 5))
        self.assertEqual(MarketRules(price_limit_bps=0).price_bounds(101), (101, 101))
        self.assertEqual(MarketRules(price_limit_bps=20_000).price_bounds(2), (1, 6))

    def test_price_band_uses_one_reference_per_step(self) -> None:
        market = self.make_market([(0, 5), (0, 5), (1_000, 0)], MarketRules(price_limit_bps=1_000),
                                  price_cents=101)
        market.step({1: Action(Side.SELL, 91, 1), 2: Action(Side.SELL, 111, 1),
                     3: Action(Side.BUY, 111, 2)}, Environment())
        # 第一笔 91 分不会使本期的 111 分失效。下一期以上期末价 111 分为基准。
        self.assertEqual([e["parameters"]["price_cents"] for e in self.events("trade")], [91, 111])
        market.step({1: Action(Side.SELL, 122, 1), 2: Action(Side.HOLD),
                     3: Action(Side.BUY, 122, 1)}, Environment())
        self.assertEqual((market.snapshot()["price_cents"], market.snapshot()["volume"]), (122, 1))

    def test_settlement_at_resting_sell_limit(self) -> None:
        market = self.make_market([(1_000, 5), (2_000, 2)])
        market.step({1: Action(Side.SELL, 95, 2), 2: Action(Side.BUY, 105, 3)}, Environment())

        state = market.snapshot()
        self.assertEqual((state["price_cents"], state["volume"], state["trade_count"]), (95, 2, 1))
        self.assertEqual((state["a1_cash_cents"], state["a1_shares"]), (1_190, 3))
        self.assertEqual((state["a2_cash_cents"], state["a2_shares"]), (1_810, 4))
        self.assertEqual((state["total_cash_cents"], state["total_shares"]), (3_000, 7))
        self.assertEqual(len(self.events("order_expired")), 1)
        trade = self.events("trade")[0]["parameters"]
        self.assertEqual((trade["buyer_id"], trade["seller_id"]), (2, 1))
        self.assertEqual((trade["price_cents"], trade["quantity"]), (95, 2))

    def test_settlement_at_resting_buy_limit(self) -> None:
        market = self.make_market([(500, 0), (0, 3)])
        market.step({1: Action(Side.BUY, 108, 3), 2: Action(Side.SELL, 92, 3)}, Environment())
        state = market.snapshot()
        self.assertEqual((state["price_cents"], state["a1_cash_cents"], state["a2_cash_cents"]),
                         (108, 176, 324))
        self.assertEqual((state["a1_shares"], state["a2_shares"]), (3, 0))
        self.assertEqual(self.events("order_expired"), [])

    def test_price_and_time_priority_on_both_sides(self) -> None:
        # 订单 1 较早到但报价差；订单 2 和 3 同价，订单 2 的 2 股先成交。
        for passive_side, prices, incoming_price in [
            (Side.SELL, (103, 101, 101), 105),
            (Side.BUY, (100, 103, 103), 99),
        ]:
            with self.subTest(passive_side=passive_side):
                market = self.make_market([(2_000, 10)] * 4)
                incoming_side = Side.BUY if passive_side == Side.SELL else Side.SELL
                actions = {
                    4: Action(incoming_side, incoming_price, 4),
                    3: Action(passive_side, prices[2], 3),
                    2: Action(passive_side, prices[1], 2),
                    1: Action(passive_side, prices[0], 4),
                }
                market.step(actions, Environment())
                fills = [e["parameters"] for e in self.events("trade")]
                passive_id = "seller_id" if passive_side == Side.SELL else "buyer_id"
                self.assertEqual([(f[passive_id], f["price_cents"], f["quantity"]) for f in fills],
                                 [(2, prices[1], 2), (3, prices[2], 2)])
                state = market.snapshot()
                self.assertEqual((state["volume"], state["trade_count"]), (4, 2))
                self.assertEqual(len(self.events("order_expired")), 2)

    def test_order_can_trade_at_two_prices_and_mark_uses_last_fill(self) -> None:
        market = self.make_market([(0, 2), (0, 3), (1_000, 0)])
        market.step({1: Action(Side.SELL, 95, 2), 2: Action(Side.SELL, 99, 3),
                     3: Action(Side.BUY, 102, 4)}, Environment())
        state = market.snapshot()
        self.assertEqual([(e["parameters"]["price_cents"], e["parameters"]["quantity"])
                          for e in self.events("trade")], [(95, 2), (99, 2)])
        self.assertEqual((state["a3_cash_cents"], state["a3_shares"]), (612, 4))
        self.assertEqual((state["price_cents"], state["volume"]), (99, 4))

    def test_rejections_leave_accounts_and_price_unchanged(self) -> None:
        # 买方只有 100 分。即使能按 95 分成交，也不能提交限价 105 分的买单。
        cases = [
            Action(Side.BUY, 105, 1),
            Action(Side.SELL, 95, 2),   # 卖方只有一股
            Action(Side.BUY, 0, 1),
            Action(Side.BUY, 95, 0),
            Action(Side.SELL, 95, -1),
            Action(Side.BUY, 95.5, 1),  # type: ignore[arg-type]
            Action(Side.BUY, True, 1),
            Action(Side.BUY, 95, 0.5),  # type: ignore[arg-type]
            Action(Side.HOLD, 10, 0),
            Action(Side.HOLD, 0, False),
            Action(7, 95, 1),  # type: ignore[arg-type]
        ]
        for bad_action in cases:
            with self.subTest(action=bad_action):
                market = self.make_market([(1_000, 10), (100, 1)])
                initial = market.snapshot()
                other = Action(Side.SELL, 95, 1) if bad_action.side == Side.BUY else Action(Side.BUY, 95, 2)
                market.step({1: other, 2: bad_action}, Environment())
                after = market.snapshot()
                self.assertEqual(after["time"], initial["time"] + 1)
                self.assertEqual({k: v for k, v in after.items() if k != "time"},
                                 {k: v for k, v in initial.items() if k != "time"})
                rejected = self.events("order_rejected")
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]["agent_id"], 2)
                self.assertEqual(rejected[0]["pre_state"], rejected[0]["post_state"])
                self.assertEqual(self.events("trade"), [])
                self.assertEqual(self.events("cash_transfer"), [])
                self.assertEqual(self.events("asset_transfer"), [])

    def test_uncrossed_orders_expire_and_cannot_match_next_step(self) -> None:
        market = self.make_market([(500, 5), (500, 5)])
        market.step({1: Action(Side.BUY, 95, 1), 2: Action(Side.SELL, 105, 1)}, Environment())
        self.assertEqual(len(self.events("order_expired")), 2)
        # 若上一期的 95 分买单仍在簿中，这笔 90 分卖单就会成交。
        market.step({1: Action(Side.HOLD), 2: Action(Side.SELL, 90, 1)}, Environment())
        self.assertEqual(len(self.events("order_expired")), 3)
        self.assertEqual(self.events("trade"), [])
        self.assertEqual((market.snapshot()["price_cents"], market.snapshot()["volume"]), (100, 0))

    def test_hold_only_step_keeps_previous_last_trade_price(self) -> None:
        market = self.make_market([(500, 0), (0, 1)])
        market.step({1: Action(Side.BUY, 103, 1), 2: Action(Side.SELL, 103, 1)}, Environment())
        count = len(self.log.rows)
        market.step({1: Action(Side.HOLD), 2: Action(Side.HOLD)}, Environment())
        state = market.snapshot()
        self.assertEqual((state["time"], state["price_cents"], state["volume"], state["trade_count"]),
                         (2, 103, 0, 0))
        self.assertEqual(len(self.log.rows), count)

    def test_linked_transfers_allow_cash_and_shares_to_be_replayed(self) -> None:
        market = self.make_market([(0, 1), (0, 4), (1_000, 0)])
        market.step({1: Action(Side.SELL, 100, 1), 2: Action(Side.SELL, 103, 4),
                     3: Action(Side.BUY, 105, 3)}, Environment())
        trades = self.events("trade")
        self.assertEqual(len(trades), 2)
        self.assertEqual([r["event_id"] for r in self.log.rows], list(range(1, len(self.log.rows) + 1)))
        self.assertTrue(all(r["timestamp"] == 1 and r["asset_id"] == "TEST" for r in self.log.rows))
        balances = {1: 0, 2: 0, 3: 1_000}
        holdings = {1: 1, 2: 4, 3: 0}
        for trade in trades:
            fill = trade["parameters"]
            buyer, seller = fill["buyer_id"], fill["seller_id"]
            qty = fill["quantity"]
            amount = qty * fill["price_cents"]
            self.assertEqual(amount, fill["amount_cents"])
            linked = [r for r in self.log.rows if r["related_event_id"] == trade["event_id"]]
            cash, = [r for r in linked if r["event_type"] == "cash_transfer"]
            stock, = [r for r in linked if r["event_type"] == "asset_transfer"]
            self.assertEqual(cash["parameters"], dict(from_agent_id=buyer, to_agent_id=seller, amount_cents=amount))
            self.assertEqual(stock["parameters"], dict(from_agent_id=seller, to_agent_id=buyer, quantity=qty))
            self.assertEqual(cash["pre_state"], dict(buyer_cash_cents=balances[buyer], seller_cash_cents=balances[seller]))
            self.assertEqual(stock["pre_state"], dict(buyer_shares=holdings[buyer], seller_shares=holdings[seller]))
            balances[buyer] -= amount
            balances[seller] += amount
            holdings[buyer] += qty
            holdings[seller] -= qty
            self.assertEqual(cash["post_state"], dict(buyer_cash_cents=balances[buyer], seller_cash_cents=balances[seller]))
            self.assertEqual(stock["post_state"], dict(buyer_shares=holdings[buyer], seller_shares=holdings[seller]))
        state = market.snapshot()
        for identity in balances:
            self.assertEqual(state[f"a{identity}_cash_cents"], balances[identity])
            self.assertEqual(state[f"a{identity}_shares"], holdings[identity])
        # 首笔等于上期末价，仅第二笔触发价格变化。
        price_change, = self.events("price_update")
        self.assertEqual(price_change["related_event_id"], trades[1]["event_id"])
        self.assertEqual((price_change["pre_state"], price_change["post_state"]),
                         ({"price_cents": 100}, {"price_cents": 103}))
        self.assertEqual((state["trade_count"], state["volume"]), (2, 3))

    def test_each_order_is_filled_or_expired_exactly_once_per_share(self) -> None:
        market = self.make_market([(0, 1), (0, 4), (1_000, 0)])
        market.step({1: Action(Side.SELL, 100, 1), 2: Action(Side.SELL, 103, 4),
                     3: Action(Side.BUY, 105, 3)}, Environment())
        remaining: dict[int, int] = {}
        submissions: dict[int, int] = {}
        for row in self.log.rows:
            params = row["parameters"]
            if row["event_type"] in {"buy_order_submitted", "sell_order_submitted"}:
                order_id = params["order_id"]
                self.assertNotIn(order_id, submissions)
                submissions[order_id] = row["event_id"]
                remaining[order_id] = params["quantity"]
            elif row["event_type"] == "trade":
                for side in ("buy", "sell"):
                    order_id = params[f"{side}_order_id"]
                    self.assertEqual(row["pre_state"][f"{side}_remaining"], remaining[order_id])
                    self.assertGreaterEqual(remaining[order_id], params["quantity"])
                    remaining[order_id] -= params["quantity"]
                    self.assertEqual(row["post_state"][f"{side}_remaining"], remaining[order_id])
            elif row["event_type"] == "order_expired":
                order_id = params["order_id"]
                self.assertEqual(row["related_event_id"], submissions[order_id])
                self.assertEqual(row["pre_state"]["remaining"], remaining[order_id])
                self.assertEqual(params["quantity"], remaining[order_id])
                remaining[order_id] -= params["quantity"]
                self.assertEqual(row["post_state"]["remaining"], remaining[order_id])
        self.assertTrue(all(quantity == 0 for quantity in remaining.values()))


if __name__ == "__main__":
    unittest.main()

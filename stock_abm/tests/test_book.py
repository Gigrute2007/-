"""用手算账户检查跨步撮合、时间优先、撤改、预留与回放。"""

import unittest

import pandas as pd

from agent import Agent
from asset import Stock
from config import BookRules, Environment, MarketRules
from dataset import build_order_table
from event import EventLog
from margin import MarginMarket
from market import Market
from order import Action, Side
from replay import audit
from strategy import RandomStrategy


class BookTests(unittest.TestCase):
    def make(self, accounts: list[tuple[int, int]], rules: MarketRules = MarketRules(book=BookRules())) -> None:
        agents = [Agent(i, cash, shares, RandomStrategy()) for i, (cash, shares) in enumerate(accounts, 1)]
        stock = Stock("STK", 100, sum(a.shares for a in agents))
        engine = MarginMarket if rules.margin_bps else Market
        self.m = engine(agents, stock, EventLog("unit"), rules)
        self.history = [self.m.snapshot()]

    def advance(self, *actions: Action) -> dict:
        orders = {i: Action(Side.HOLD) for i in self.m.agents}
        orders.update(enumerate(actions, 1))
        self.m.step(orders, Environment())
        self.history.append(self.m.snapshot())
        return self.history[-1]

    def events(self) -> pd.DataFrame:
        return pd.DataFrame(self.m.logger.rows)

    def ledger(self) -> pd.DataFrame:
        return build_order_table(self.events(), book_mode=True).set_index("order_id")

    def verify(self) -> pd.DataFrame:
        return audit(self.events(), pd.DataFrame(self.history).assign(experiment_id="unit"), self.m.rules)

    def test_bad_calendar_and_margin(self) -> None:
        for args in [(True, 3), (1.0, 10), (1, 0), (-2, 4)]:
            with self.assertRaises(ValueError):
                BookRules(*args)
        with self.assertRaises(ValueError):
            MarketRules(book=3)
        with self.assertRaises(ValueError):
            MarketRules(True, 10, 500, 0, 1000, BookRules())

    def test_partial_fill_across_steps_and_incremental_fee(self) -> None:
        self.make([(502, 0), (0, 5)], MarketRules(fee_bps=25, book=BookRules()))
        first = self.advance(Action(Side.BUY, 100, 5))
        self.assertEqual(first["a1_reserved_cents"], 502)
        second = self.advance(Action(Side.BUY, 1, 1), Action(Side.SELL, 99, 2))
        self.assertEqual(self.ledger().loc[2, "reject_reason"], "insufficient_cash")
        self.assertEqual((second["a1_cash_cents"], second["a1_reserved_cents"], second["a1_free_cash_cents"]),
                         (301, 301, 0))
        self.assertEqual((second["bid1_qty"], second["fee_account_cents"]), (3, 2))
        close = self.advance(Action(Side.HOLD), Action(Side.SELL, 100, 3))
        self.assertEqual((close["a1_cash_cents"], close["a2_cash_cents"], close["fee_account_cents"]), (0, 498, 4))
        self.assertEqual(self.ledger().loc[1, ["fill_count", "fee_cents", "end_time"]].tolist(), [2, 2, 3])
        self.assertEqual(self.verify().volume.tolist(), [0, 0, 2, 3])

    def test_sell_capacity_and_cancel_release(self) -> None:
        for short, reason in [(0, "insufficient_shares"), (2, "short_limit_exceeded")]:
            self.make([(0, 1)], MarketRules(bool(short), short, book=BookRules()))
            self.advance(Action(Side.SELL, 100, short + 1))
            result = self.advance(Action(Side.SELL, 101, 1))
            self.assertEqual(result["a1_free_sell"], 0)
            self.assertEqual(self.ledger().loc[2, "reject_reason"], reason)
            self.assertEqual(self.advance(Action.cancel(1))["a1_free_sell"], 1 + short)
            self.assertEqual(self.ledger().loc[1, "cancelled_quantity"], short + 1)
            self.verify()

    def test_prevent_self_trade_but_allow_non_crossing(self) -> None:
        self.make([(300, 1)])
        self.advance(Action(Side.BUY, 100, 1))
        self.advance(Action(Side.SELL, 100, 1))
        self.assertEqual(self.ledger().loc[2, "reject_reason"], "self_cross")
        state = self.advance(Action(Side.SELL, 102, 1))
        self.assertEqual((state["open_orders"], state["spread_cents"], state["volume"]), (2, 2, 0))
        self.verify()

    def test_unauthorized_cancel_and_failed_amend_preserve_priority(self) -> None:
        self.make([(100, 0), (100, 0), (0, 1)])
        self.advance(Action(Side.BUY, 100, 1), Action(Side.BUY, 100, 1))
        self.advance(Action.replace(1, Side.BUY, 101, 1), Action.cancel(1), Action(Side.SELL, 100, 1))
        reasons = [e["parameters"]["reason"] for e in self.m.logger.rows if e["event_type"] == "order_control_rejected"]
        self.assertEqual(reasons, ["insufficient_cash", "unknown_or_foreign_order"])
        self.assertEqual(self.m.agents[1].shares, 1)
        self.assertEqual(self.ledger().loc[2, "remaining_quantity"], 1)
        self.verify()

    def test_valid_replacement_loses_priority(self) -> None:
        self.make([(200, 0), (100, 0), (0, 1)])
        self.advance(Action(Side.BUY, 100, 1), Action(Side.BUY, 100, 1))
        state = self.advance(Action.replace(1, Side.BUY, 100, 2), Action(Side.HOLD), Action(Side.SELL, 99, 1))
        self.assertEqual((state["a2_shares"], state["a1_reserved_cents"]), (1, 200))
        rows = self.ledger()
        self.assertEqual(rows.loc[1, ["status", "new_order_id"]].tolist(), ["replaced", 3])
        self.assertEqual(rows.loc[3, ["replaces_order_id", "remaining_quantity"]].tolist(), [1, 2])
        self.verify()

    def test_depth_aggregates_same_price_and_keeps_sixth_level(self) -> None:
        self.make([(100, 0)] * 7 + [(0, 7)])
        first = self.advance(*(Action(Side.BUY, p, 1) for p in (95, 96, 97, 98, 99, 100, 100)))
        self.assertEqual((first["bid1_qty"], first["bid5_cents"], first["bid_depth"]), (2, 96, 6))
        self.assertEqual(first["open_orders"], 7)
        state = self.advance(*([Action(Side.HOLD)] * 7), Action(Side.SELL, 95, 6))
        self.assertEqual((state["price_cents"], state["bid1_cents"], state["volume"]), (96, 95, 6))
        self.verify()

    def test_ttl_and_session_expire_separately(self) -> None:
        self.make([(500, 0)], MarketRules(book=BookRules(2, 3)))
        self.advance(Action(Side.BUY, 100, 1))
        self.advance()
        self.advance(Action(Side.BUY, 99, 1))
        self.assertEqual(self.ledger().end_reason.tolist(), ["ttl", "session_end"])
        self.assertEqual(self.verify().open_orders.tolist(), [0, 1, 0, 0])

    def test_limit_anchor_is_fixed_until_session_close(self) -> None:
        self.make([(0, 2), (300, 0)], MarketRules(price_limit_bps=500, book=BookRules(5, 2)))
        state = self.advance(Action(Side.SELL, 105, 1), Action(Side.BUY, 105, 1))
        self.assertEqual((state["price_cents"], state["reference_cents"]), (105, 100))
        self.assertEqual(self.advance(Action(Side.SELL, 110, 1))["reference_cents"], 105)
        self.assertEqual(self.ledger().loc[3, "reject_reason"], "price_out_of_limit")
        self.assertEqual(self.advance(Action(Side.SELL, 110, 1))["ask1_cents"], 110)
        self.verify()

    def test_margin_recheck_releases_pending_order(self) -> None:
        # 原有多头一份，现金40分刚好再挂一份。盯市价跌至96后，36分已不能覆盖两份的39分。
        self.make([(40, 1), (500, -1), (500, 0)], MarketRules(True, 10, 500, 0, 2000, BookRules()))
        self.advance(Action(Side.BUY, 95, 1))
        state = self.advance(Action(Side.HOLD), Action(Side.BUY, 96, 1), Action(Side.SELL, 96, 1))
        self.assertEqual((state["price_cents"], state["a1_cash_cents"], state["open_orders"]), (96, 36, 0))
        self.assertEqual(self.ledger().loc[1, "status"], "risk_cancelled")
        self.assertEqual(state["total_shares"], 0)
        self.verify()

    def test_replay_rejects_corrupt_cash_transfer_or_snapshot(self) -> None:
        self.make([(100, 0), (0, 1)])
        self.advance(Action(Side.BUY, 100, 1), Action(Side.SELL, 100, 1))
        self.verify()
        self.history[-1]["a1_cash_cents"] += 1
        with self.assertRaisesRegex(ValueError, "a1_cash_cents"):
            self.verify()
        self.history[-1]["a1_cash_cents"] -= 1
        child = next(e for e in self.m.logger.rows if e["event_type"] == "cash_transfer")
        child["post_state"]["buyer_cash_cents"] = 1
        with self.assertRaisesRegex(ValueError, "关联事件"):
            self.verify()

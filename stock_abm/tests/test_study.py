"""手续费、跨期结算、信息时点以及训练和测试隔离的手算与回归测试。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd

from agent import Agent
from asset import Stock
from config import Config, Environment, MarketRules
from dataset import build_order_table, tables_from_result
from event import EventLog
from margin import MarginMarket
from market import Market
from order import Action, Side
from representation import FEATURES, TARGETS, behavior_samples, behavior_xy
from simulation import run_simulation
from strategy import RandomStrategy, heterogeneous_strategy
from study import SOURCE, TARGET, evaluate, run_study, study_config


def make_market(balances: list[tuple[int, int]], rules: MarketRules) -> Market:
    agents = [Agent(i, cash, position, RandomStrategy())
              for i, (cash, position) in enumerate(balances, start=1)]
    stock = Stock("UNIT", 100, sum(a.shares for a in agents))
    cls = Market if rules.margin_bps is None else MarginMarket
    return cls(agents, stock, EventLog("unit"), rules)


class ClearingTests(unittest.TestCase):
    def test_zero_fee_baseline_is_preserved(self) -> None:
        result = run_simulation(Config(), "baseline-42")
        events, states, _ = tables_from_result(result)
        self.assertEqual((len(events), states.volume.sum(), states.trade_count.sum(),
                          states.price_cents.iloc[-1]), (1469, 351, 175, 1022))
        self.assertNotIn("fee_transfer", events.event_type.tolist())

    def test_fee_is_rounded_per_order_even_across_fills(self) -> None:
        rules = MarketRules(fee_bps=25)
        # 两张卖单分别收 1 分；买方 200 分拆成两笔成交，累计只收 1 分。
        market = make_market([(0, 1), (0, 1), (201, 0)], rules)
        market.step({1: Action(Side.SELL, 100, 1), 2: Action(Side.SELL, 100, 1),
                     3: Action(Side.BUY, 100, 2)}, Environment())
        state = market.snapshot()
        self.assertEqual([state[f"a{i}_cash_cents"] for i in (1, 2, 3)], [99, 99, 0])
        self.assertEqual((state["fee_account_cents"], state["total_cash_cents"]), (3, 201))
        events = pd.DataFrame(market.logger.rows)
        orders = build_order_table(events)
        self.assertEqual(orders.fee_cents.tolist(), [1, 1, 1])
        self.assertEqual(orders.fill_count.tolist(), [1, 1, 2])
        trades = events.loc[events.event_type == "trade", "event_id"]
        fees = events.loc[events.event_type == "fee_transfer"]
        self.assertTrue(fees.related_event_id.isin(trades).all())

    def test_cannot_spend_cash_reserved_for_fee(self) -> None:
        rules = MarketRules(fee_bps=1)
        market = make_market([(100, 0), (0, 1)], rules)
        market.step({1: Action(Side.BUY, 100, 1), 2: Action(Side.SELL, 100, 1)}, Environment())
        self.assertEqual(market.logger.rows[0]["parameters"]["reason"], "insufficient_cash")
        self.assertEqual((market.volume, market.fee_account_cents), (0, 0))
        self.assertEqual(rules.buy_capacity(101, 100), 1)

    def test_invalid_rules_and_unmatched_contracts(self) -> None:
        for fee in (-1, 10_001, True, 0.5):
            with self.assertRaises(ValueError):
                MarketRules(fee_bps=fee)
        with self.assertRaises(ValueError):
            MarketRules(True, 10, 1000, 0, 1000)
        with self.assertRaises(ValueError):
            MarketRules(margin_bps=2000)
        with self.assertRaises(ValueError):
            Config(rules=TARGET["contract"])
        with self.assertRaises(ValueError):
            make_market([(100, 1), (100, 0)], TARGET["contract"])

    def test_leveraged_open_and_close_settles_only_pnl(self) -> None:
        rules = MarketRules(True, 10, 1000, 0, 2000)
        market = make_market([(40, 0), (40, 0)], rules)
        market.step({1: Action(Side.BUY, 100, 2), 2: Action(Side.SELL, 100, 2)}, Environment())
        state = market.snapshot()
        self.assertEqual((state["a1_cash_cents"], state["a1_margin_cents"], state["a2_shares"]),
                         (40, 40, -2))
        market.step({1: Action(Side.SELL, 105, 2), 2: Action(Side.BUY, 105, 2)}, Environment())
        state = market.snapshot()
        self.assertEqual((state["a1_cash_cents"], state["a2_cash_cents"]), (50, 30))
        self.assertEqual((state["a1_shares"], state["a2_shares"], state["a1_margin_cents"]), (0, 0, 0))
        market.step({i: Action(Side.HOLD) for i in (1, 2)}, Environment())
        self.assertEqual(market.snapshot()["a1_cash_cents"], 50)
        kinds = [r["event_type"] for r in market.logger.rows]
        self.assertEqual(kinds.count("variation_margin"), 1)
        self.assertNotIn("cash_transfer", kinds)

    def test_margin_rejection_both_sides(self) -> None:
        market = make_market([(19, 0), (19, 0)], TARGET["contract"])
        market.step({1: Action(Side.BUY, 100, 1), 2: Action(Side.SELL, 100, 1)}, Environment())
        self.assertEqual([e["parameters"]["reason"] for e in market.logger.rows], ["insufficient_margin"] * 2)
        self.assertEqual(market.snapshot()["total_cash_cents"], 38)

    def test_end_of_step_reduction_offsets_opposite_without_extra_trade(self) -> None:
        rules = MarketRules(True, 10, 1000, 0, 2000)
        market = make_market([(20, 1), (20, -1), (100, 0), (100, 0)], rules)
        market.step({1: Action(Side.HOLD), 2: Action(Side.HOLD),
                     3: Action(Side.BUY, 110, 1), 4: Action(Side.SELL, 110, 1)}, Environment())
        state = market.snapshot()
        self.assertEqual((state["a1_cash_cents"], state["a2_cash_cents"]), (30, 10))
        self.assertEqual((state["a2_shares"], state["total_shares"], state["volume"]), (0, 0, 1))
        self.assertEqual(state["total_cash_cents"], 240)
        self.assertEqual(sum(e["event_type"] == "margin_reduction" for e in market.logger.rows), 1)

    def test_new_contracts_at_two_prices_use_fill_basis(self) -> None:
        market = make_market([(100, 0)] * 3, MarketRules(True, 10, 1000, 0, 2000))
        market.step({1: Action(Side.SELL, 95, 1), 2: Action(Side.SELL, 100, 1),
                     3: Action(Side.BUY, 100, 2)}, Environment())
        state = market.snapshot()
        self.assertEqual([state[f"a{i}_cash_cents"] for i in (1, 2, 3)], [95, 100, 105])


class BehaviorTests(unittest.TestCase):
    def test_current_action_and_future_events_cannot_change_current_inputs(self) -> None:
        result = run_simulation(Config(steps=10))
        original = behavior_samples(result)
        t = 4
        result.actions[t][1] = Action(Side.BUY, 5000, 99)
        result.states[t + 1]["price_cents"] = 5000
        result.events[:] = [event for event in result.events if event["timestamp"] <= t]
        changed = behavior_samples(result)
        before, labels = behavior_xy(original)
        after, new_labels = behavior_xy(changed)
        self.assertEqual(list(before), list(FEATURES))
        self.assertEqual(list(labels), list(TARGETS))
        pd.testing.assert_frame_equal(before[original.time <= t], after[changed.time <= t])
        self.assertFalse(labels[original.time == t].equals(new_labels[changed.time == t]))
        self.assertFalse(original.loc[original.time == 0, "x_has_depth"].any())

    def test_proportional_features_match_under_price_rescaling(self) -> None:
        from strategy import DecisionView

        class FixedQuote:
            def decide(self, view: DecisionView, rng) -> Action:
                return Action(Side.BUY, view.price_cents * 99 // 100, 2) if view.agent_id == 1 else (
                    Action(Side.SELL, view.price_cents * 101 // 100, 1))

        small = Config(steps=3, num_agents=2, initial_price_cents=100, initial_cash_cents=1000)
        large = replace(small, initial_price_cents=1000, initial_cash_cents=10000)
        frames = [behavior_samples(run_simulation(config, strategy_factory=lambda _: FixedQuote()))
                  for config in (small, large)]
        pd.testing.assert_frame_equal(*frames)
        self.assertAlmostEqual(frames[0].iloc[2].x_imbalance, 1 / 3)
        self.assertAlmostEqual(frames[0].iloc[2].x_spread, .02)

    def test_fees_change_cost_sensitive_participation(self) -> None:
        base = study_config(SOURCE["base"], 42, 30)
        high = replace(base, rules=replace(base.rules, fee_bps=60))
        a, b = [run_simulation(c, strategy_factory=heterogeneous_strategy) for c in (base, high)]
        self.assertTrue(any(step[4].side != Side.HOLD for step in a.actions))
        self.assertTrue(all(step[4].side == Side.HOLD for step in b.actions))

    def test_study_splits_equal_budget_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            options = dict(steps=10, source_seeds=3, test_seeds=2)
            first = run_study(path / "a", **options)
            second = run_study(path / "b", **options)
            pd.testing.assert_frame_equal(first, second)
            data = pd.read_csv(path / "a" / "behavior_samples.csv")
            train = data[data.train_multi]
            test = data[data.split == "test"]
            self.assertEqual(len(train), data.train_single.sum())
            self.assertEqual(set(train.scenario), set(SOURCE))
            self.assertEqual(set(test.scenario), set(TARGET))
            self.assertFalse(set(train.seed) & set(test.seed))
            self.assertTrue((train.time < 6).all() and (test.time >= 8).all())
            self.assertEqual(data.groupby(["experiment_id", "time"]).split.nunique().max(), 1)
            self.assertTrue(first.accuracy.between(0, 1).all() and first.brier.between(0, 2).all())
            self.assertTrue((first.seeds == 2).all())
            data.loc[test.index[0], "train_multi"] = True
            with self.assertRaises(ValueError):
                evaluate(data)
            with self.assertRaises(ValueError):
                run_study(path / "a", **options)

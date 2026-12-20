"""按委托重建交易，并验证同一种子下的对照实验。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config, MarketRules
from dataset import ORDER_COLUMNS, build_order_table, export_tables, tables_from_result
from experiments import METRICS, run_comparison, summarize_window
from order import Action, Side
from simulation import run_simulation
from strategy import DecisionView


class OrderLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        class ScriptedStrategy:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                return {
                    1: Action(Side.HOLD),
                    2: Action(Side.SELL, 98, 2),
                    3: Action(Side.SELL, 100, 1),
                    4: Action(Side.BUY, 102, 5),
                    5: Action(Side.SELL, 120, 1),
                    6: Action(Side.BUY, 101, 100),
                }[view.agent_id]

        config = Config(steps=1, num_agents=6, initial_cash_cents=1000, initial_price_cents=100)
        result = run_simulation(config, strategy_factory=lambda _: ScriptedStrategy())
        self.events, self.states, self.transitions = tables_from_result(result)

    def test_partial_order_multiple_prices_expiry_and_rejection(self) -> None:
        orders = build_order_table(self.events)
        self.assertEqual(orders.agent_id.tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(orders.attempt_rank.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(orders.status.tolist(), ["filled", "filled", "partial", "expired", "rejected"])
        buyer = orders.iloc[2]
        self.assertEqual((buyer.fill_count, buyer.filled_quantity, buyer.expired_quantity), (2, 3, 2))
        self.assertEqual(buyer.filled_amount_cents, 2 * 98 + 100)
        self.assertEqual(orders.iloc[4].reject_reason, "insufficient_cash")
        self.assertEqual(orders.iloc[4].accepted, 0)
        trades = self.events[self.events.event_type == "trade"]
        self.assertEqual([buyer.first_trade_event_id, buyer.last_trade_event_id], trades.event_id.tolist())
        expiry = self.events.set_index("event_id").loc[buyer.expiry_event_id]
        self.assertEqual(expiry.related_event_id, buyer.order_event_id)
        for side in ("buy", "sell"):
            accepted = orders[(orders.side == side) & (orders.accepted == 1)]
            self.assertEqual(accepted.filled_quantity.sum(), self.states.volume.sum())
            self.assertTrue((accepted.submitted_quantity ==
                             accepted.filled_quantity + accepted.expired_quantity).all())

    def test_order_reconstruction_after_csv_export_and_merged_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            export_tables(self.events, self.states, self.transitions, output)
            read = pd.read_csv(output / "events.csv")
            recovered = build_order_table(read.iloc[::-1])
            pd.testing.assert_frame_equal(recovered, build_order_table(self.events))
            exported = pd.read_csv(output / "orders.csv")
            self.assertEqual(exported.status.tolist(), recovered.status.tolist())
            merged = pd.concat([read, read.assign(experiment_id="another")])
            self.assertEqual(len(build_order_table(merged)), 2 * len(recovered))

    def test_detects_missing_expiry_or_inconsistent_trade(self) -> None:
        with self.assertRaises(ValueError):
            build_order_table(self.events[self.events.event_type != "order_expired"])
        trade = self.events.loc[self.events.event_type == "trade", "parameters"].iloc[0]
        trade["amount_cents"] += 1
        with self.assertRaises(ValueError):
            build_order_table(self.events)
        trade.update(price_cents=103, amount_cents=103 * trade["quantity"])
        with self.assertRaises(ValueError):
            build_order_table(self.events)

    def test_no_orders_means_undefined_fill_rates(self) -> None:
        class Hold:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                return Action(Side.HOLD)

        result = run_simulation(Config(steps=1, num_agents=1), strategy_factory=lambda _: Hold())
        events, states, _ = tables_from_result(result)
        self.assertTrue(events.empty)
        orders = build_order_table(events)
        self.assertEqual(list(orders), list(ORDER_COLUMNS))
        metrics = summarize_window(states, orders, 0, 1, 1)
        self.assertEqual(metrics["volume_shares"], 0)
        self.assertTrue(pd.isna(metrics["buy_fill_rate"]) and pd.isna(metrics["sell_fill_rate"]))


class ComparisonTests(unittest.TestCase):
    def test_paired_windows_and_contrasts_are_reproducible(self) -> None:
        config = Config(steps=9, num_agents=6, rules=MarketRules(price_limit_bps=100))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = dict(shock_start=3, shock_signal=5, window_steps=4)
            first = run_comparison(config, [42, 43], output_dir=root / "a", **settings)
            repeated = run_comparison(config, [42, 43], output_dir=root / "b", **settings)
            for actual, replay in zip(first, repeated):
                pd.testing.assert_frame_equal(actual, replay)
            summary, paired, aggregated = first
            self.assertEqual((len(summary), len(paired), len(aggregated)), (8, 10, 5 * len(METRICS)))
            for row in aggregated[aggregated.metric == "volume_shares"].itertuples():
                values = paired.loc[paired.comparison == row.comparison, "volume_shares"]
                self.assertEqual((row.n, row.mean, row.median), (2, values.mean(), values.median()))
            self.assertTrue(summary[["cash_max_error_cents", "shares_max_error"]].eq(0).all().all())
            rows = summary.set_index("experiment_id")
            for seed in [42, 43]:
                effects = paired[paired.seed == seed].set_index("comparison")
                for mode in ["fixed", "random"]:
                    prefix = f"seed-{seed}_{mode}_"
                    folder = root / "a" / "runs"
                    control = pd.read_csv(folder / (prefix + "control") / "transitions.csv")
                    shock = pd.read_csv(folder / (prefix + "shock") / "transitions.csv")
                    self.assertEqual(shock.env_signal.tolist(), [0] * 3 + [5] * 6)
                    pd.testing.assert_frame_equal(control.iloc[:3, 1:], shock.iloc[:3, 1:])
                    pd.testing.assert_frame_equal(control.filter(like="arrival_rank_"),
                                                  shock.filter(like="arrival_rank_"))
                    metadata = json.loads((folder / (prefix + "shock") / "experiment.json").read_text("utf-8"))
                    self.assertEqual(metadata["config"]["arrival_mode"], mode)
                    self.assertEqual(metadata["config"]["rules"]["price_limit_bps"], 100)
                    self.assertEqual(metadata["environment"], {"signal": 5, "shock_start": 3})
                    states = pd.read_csv(folder / (prefix + "shock") / "market_states.csv")
                    row = rows.loc[prefix + "shock"]
                    self.assertEqual(row.volume_shares, states.volume.iloc[4:8].sum())
                    self.assertEqual(row.price_change_cents, states.price_cents[7] - states.price_cents[3])
                    self.assertEqual(effects.loc[f"shock_effect_{mode}", "volume_shares"],
                                     row.volume_shares - rows.loc[prefix + "control", "volume_shares"])
                for metric in ["volume_shares", "price_change_cents"]:
                    self.assertEqual(effects.loc["interaction", metric],
                                     effects.loc["shock_effect_random", metric]
                                     - effects.loc["shock_effect_fixed", metric])
                    self.assertEqual(effects.loc["interaction", metric],
                                     effects.loc["arrival_effect_shock", metric]
                                     - effects.loc["arrival_effect_control", metric])

    def test_no_liquidity_excludes_missing_rates_from_sample_size(self) -> None:
        config = Config(steps=2, initial_cash_cents=0, initial_shares=0)
        with tempfile.TemporaryDirectory() as temp:
            _, _, grouped = run_comparison(config, [0], shock_start=0, shock_signal=-5,
                                           window_steps=2, output_dir=Path(temp))
            rates = grouped[grouped.metric.str.endswith("_rate")]
            self.assertTrue(rates.n.eq(0).all())
            self.assertTrue(rates["median"].isna().all())
            self.assertTrue(grouped.loc[grouped.metric == "volume_shares", "n"].eq(1).all())

    def test_invalid_comparisons_and_existing_results_are_protected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            options = dict(seeds=[1], shock_start=1, shock_signal=5, window_steps=1, output_dir=folder)
            for change in [dict(seeds=[1, 1]), dict(seeds=[]), dict(window_steps=2),
                           dict(shock_start=-1), dict(shock_signal=0)]:
                with self.assertRaises(ValueError):
                    run_comparison(Config(steps=2), **(options | change))
            self.assertFalse(any(folder.iterdir()))
            previous = folder / "experiment_summary.csv"
            previous.write_text("previous", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_comparison(Config(steps=2), **options)
            self.assertEqual(previous.read_text("utf-8"), "previous")

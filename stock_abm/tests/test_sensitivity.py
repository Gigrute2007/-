"""规则单因素对照、策略隔离、方向预测及配对统计的验证。"""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import Environment, MarketRules
from order import Side
from sensitivity import (CONTRASTS, METRICS, SCENARIOS, Scenario, forecast_scores, mean_interval,
                         order_metrics, paired_effects, run_sensitivity)
from simulation import run_simulation
from strategy import BreakoutStrategy, CostSensitiveStrategy, DecisionView
from study import DirectionTable, study_config


class SensitivityTests(unittest.TestCase):
    def test_bootstrap_only_resamples_valid_seed_differences(self) -> None:
        self.assertTrue(all(np.isnan(x) for x in mean_interval(pd.Series([3, np.nan]))))
        self.assertEqual(mean_interval(pd.Series([4, 4, np.nan, 4])), (4., 4.))
        values = pd.Series([-2.5, 3.5, .5, 7.0, np.nan])
        lo, hi = mean_interval(values)
        self.assertEqual((lo, hi), mean_interval(values.dropna()))
        self.assertLess(lo, values.mean())
        self.assertGreater(hi, values.mean())

    def test_each_pair_changes_one_effective_factor(self) -> None:
        for key, (left, right) in CONTRASTS.items():
            def factors(name: str) -> tuple:
                s = SCENARIOS[name]
                return (s.rules.fee_bps, s.rules.price_limit_bps, s.rules.min_shares,
                        s.rules.margin_bps, s.behavior)

            self.assertEqual(sum(a != b for a, b in zip(factors(left), factors(right))), 1, key)
            self.assertEqual(SCENARIOS[left].rules.margin_bps is None,
                             SCENARIOS[right].rules.margin_bps is None)

    def test_zero_fee_pair_preserves_complete_trajectory(self) -> None:
        free = SCENARIOS["free"]
        config = study_config(free.rules, 200, 12)
        a = run_simulation(config, strategy_factory=free.strategy)
        b = run_simulation(config, strategy_factory=Scenario(free.rules, "no_filter").strategy)
        self.assertEqual(a, b)

    def test_fee_filter_does_not_shift_random_numbers(self) -> None:
        view = DecisionView(4, 10_000, 10, 1000, 0, Environment(), MarketRules(fee_bps=60))
        first, second = np.random.default_rng(38), np.random.default_rng(38)
        reactive, passive = CostSensitiveStrategy(), CostSensitiveStrategy(False)
        for _ in range(30):
            self.assertEqual(reactive.decide(view, first).side, Side.HOLD)
            passive.decide(view, second)
        self.assertEqual(first.integers(10**9), second.integers(10**9))

    def test_breakout_requires_four_prior_prices_and_strict_break(self) -> None:
        base = DecisionView(2, 1_000, 10, 100, 4, Environment())
        rng = np.random.default_rng(0)
        for previous, expected in [((90, 90, 90), Side.HOLD), ((95, 98, 99, 100), Side.HOLD),
                                   ((90, 91, 92, 95), Side.BUY), ((105, 104, 101, 102), Side.SELL)]:
            view = replace(base, recent_prices=(*previous, 100))
            self.assertEqual(BreakoutStrategy().decide(view, rng).side, expected)

    def test_order_and_quantity_denominators(self) -> None:
        orders = pd.DataFrame({"accepted": [1, 1, 0], "submitted_quantity": [1, 9, 20],
                               "filled_quantity": [1, 2, 0], "fee_cents": [1, 1, 0]})
        stats = order_metrics(orders)
        self.assertEqual(stats["fill_pct"], 30)
        self.assertAlmostEqual(stats["reject_pct"], 100 / 3)
        self.assertTrue(np.isnan(order_metrics(orders.iloc[2:])["fill_pct"]))
        self.assertTrue(np.isnan(order_metrics(orders.iloc[0:0])["reject_pct"]))

    def test_forecast_only_uses_frozen_history_and_known_context(self) -> None:
        rows = pd.DataFrame({"x_previous_side": [0, 0, 0], "x_return": [0, 0, 0],
                             "x_mean_gap": [0, 0, 0], "y_side": [1, 1, -1],
                             "split": ["train"] * 3, "scenario": ["base"] * 3})
        model = DirectionTable(rows)
        with self.assertRaises(ValueError):
            DirectionTable(rows.assign(split="test"))
        unseen = rows.assign(x_previous_side=1, y_side=[-1, 0, 1])
        np.testing.assert_allclose(model.predict(unseen), np.tile([2/6, 1/6, 3/6], (3, 1)))
        entry, = forecast_scores(unseen, {"multi": model})
        self.assertEqual((entry["actual_sell_pred_buy"], entry["actual_hold_pred_buy"],
                          entry["actual_buy_pred_buy"]), (1, 1, 1))
        self.assertAlmostEqual(entry["accuracy_pct"], 100 / 3)
        self.assertAlmostEqual(entry["always_hold_pct"], 100 / 3)
        self.assertAlmostEqual(entry["vs_hold_pp"], 0)
        self.assertAlmostEqual(entry["brier"], 13/18)

    def test_pairing_uses_keys_and_detects_missing_or_duplicate_scenarios(self) -> None:
        rows = pd.DataFrame([{"scenario": name, "seed": seed,
                              **dict.fromkeys(METRICS, seed + (3 if name == "fee40" else 0))}
                             for name in SCENARIOS for seed in (200, 201)])
        paired, _ = paired_effects(rows.sample(frac=1, random_state=10))
        self.assertTrue(paired.loc[paired.contrast == "fee_0_to_40", "volume"].eq(3).all())
        for invalid in (rows.iloc[1:], pd.concat([rows, rows.iloc[:1]])):
            with self.assertRaises(ValueError):
                paired_effects(invalid)

    def test_study_audit_and_confusion_totals(self) -> None:
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            with self.assertRaises(ValueError):
                run_sensitivity(root, first_seed=41, seeds=2)
            self.assertFalse(any(root.iterdir()))
            summary = run_sensitivity(root, seeds=1)
            self.assertEqual(len(summary), len(SCENARIOS))
            design = json.loads((root / "design.json").read_text("utf-8"))
            self.assertEqual((design["cash_max_error_cents"], design["net_max_error"]), (0, 0))
            scores = pd.read_csv(root / "confusion_by_seed.csv")
            self.assertTrue(scores.filter(like="actual_").sum(axis=1).eq(scores.test_rows).all())
            self.assertTrue(scores.loc[scores.strategy == "all", "test_rows"].eq(240).all())
            by_type = scores.loc[scores.strategy != "all"].groupby(["scenario", "pool"])
            self.assertTrue(by_type.test_rows.sum().eq(240).all())
            d = pd.read_csv(root / "paired.csv").set_index("contrast")
            self.assertEqual(d.at["fee_0_to_40", "volume"],
                             d.at["fee_settlement", "volume"] + d.at["fee_behavior", "volume"])
            with self.assertRaises(ValueError):
                run_sensitivity(root, seeds=1)

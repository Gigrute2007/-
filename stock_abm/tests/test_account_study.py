"""核对账户表示的对照只改变模型可见字段。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from account_study import (CHECK_SEEDS, DEV_SEEDS, TRAIN_SEEDS, VARIANTS,
                           account_inputs, contrasts, diagnose, fit_source, observe, run)
from prepare import REGIMES, DirectionRidge
from simulation import run_simulation
from study import study_config


class AccountStudyTests(unittest.TestCase):
    def test_seeds_do_not_overlap_previously_examined_paths(self) -> None:
        self.assertFalse(set(CHECK_SEEDS) & (set(TRAIN_SEEDS) | set(DEV_SEEDS) | set(range(360, 380))))
        self.assertEqual(len(set(CHECK_SEEDS)), 20)

    def test_split_uses_only_pre_decision_account_and_preserves_ledger(self) -> None:
        result = run_simulation(study_config(REGIMES["contract"], DEV_SEEDS[0], 15))
        data = observe(result)
        before = data.copy()
        x = account_inputs(data, "joint")
        self.assertTrue((x.x_margin_used > 0).any())
        for j, row in data.iterrows():
            s, key = result.states[row.time], f"a{row.agent_id}_"
            self.assertAlmostEqual(x.x_margin_used[j] * 20000, s[key + "margin_cents"])
            self.assertAlmostEqual(x.x_order_reserve[j] * 20000, s[key + "reserved_cents"])
            self.assertAlmostEqual(x.x_cash_less_orders[j] * 20000,
                                   s[key + "cash_cents"] - s[key + "reserved_cents"])
            self.assertAlmostEqual(x.x_position_after_sells[j] * 20000,
                                   (s[key + "shares"] - s[key + "reserved_sell"]) * s["price_cents"])
        pd.testing.assert_frame_equal(data, before)
        pd.testing.assert_frame_equal(x, account_inputs(data.assign(y_side=-1, y_operation=2), "joint"))
        result.states[-1]["a1_margin_cents"] += 101
        pd.testing.assert_frame_equal(x, account_inputs(observe(result), "joint"))

    def test_failed_account_consistency_check_is_reported(self) -> None:
        result = run_simulation(study_config(REGIMES["contract"], DEV_SEEDS[0], 2))
        result.states[1]["a2_margin_cents"] += 1
        with self.assertRaisesRegex(ValueError, "保证金"):
            observe(result)

    def test_stock_equivalence_and_no_training_on_target_scenarios(self) -> None:
        train = observe(run_simulation(study_config(REGIMES["base"], 300, 10)))
        train["seed"], train["scenario"] = 300, "base"
        models = fit_source(train)
        original = account_inputs(train, "original").to_numpy(float)
        for variant in ("sell_split", "margin_split", "joint"):
            self.assertIs(models["original"], models[variant])
            np.testing.assert_array_equal(original, account_inputs(train, variant).to_numpy(float))
        model = models["original"]
        old = DirectionRidge.fit(original[:, :-1], train.y_side.to_numpy())
        np.testing.assert_allclose(old.predict(original[:, :-1]), model.predict(original), atol=1e-12)
        self.assertTrue((model.weights[-1] == 0).all())
        for invalid in (train.assign(scenario="contract"), train.assign(seed=400), train.assign(time=80)):
            with self.assertRaises(ValueError):
                fit_source(invalid)
        with self.assertRaises(ValueError):
            account_inputs(train, "other")

    def test_development_run_and_independent_probability_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            run(folder, quick=True, plots=False)
            predictions = pd.read_csv(folder / "predictions.csv")
            self.assertEqual(set(predictions.seed), set(DEV_SEEDS))
            self.assertEqual(len(predictions), 2 * 4 * 20 * 12)
            with np.load(folder / "account_inputs.npz", allow_pickle=False) as z:
                for variant in ("original", "joint", "plain"):
                    x = (z["X_evaluation_" + variant] - z["mean_" + variant]) / z["scale_" + variant]
                    scores = np.maximum(x @ z["weights_" + variant] + z["intercept_" + variant], 0)
                    p = scores / scores.sum(axis=1, keepdims=True)
                    cols = [f"{variant}_p_{name}" for name in ("sell", "no_quote", "buy")]
                    np.testing.assert_allclose(predictions[cols], p, atol=1e-12)
                    np.testing.assert_array_equal(predictions[variant + "_side"], p.argmax(axis=1) - 1)
                np.testing.assert_array_equal(predictions.y_side, z["Y_evaluation"])
            metrics = pd.read_csv(folder / "scores_by_seed.csv")
            self.assertEqual(set(metrics.variant), set(VARIANTS))
            summary = pd.read_csv(folder / "summary.csv")
            by_strategy = summary[summary.strategy != "all"].groupby(["scenario", "variant"])
            total = summary[summary.strategy == "all"].set_index(["scenario", "variant"]).sort_index()
            for field in ("rows", "true_buys", "correct_buys"):
                pd.testing.assert_series_equal(by_strategy[field].sum(), total[field])
            pairs = contrasts(metrics)
            primary = pairs.query("scenario=='contract' and new=='joint' and old=='original' and metric=='brier'")
            expected = total.loc[("contract", "original"), "brier"] - total.loc[("contract", "joint"), "brier"]
            self.assertAlmostEqual(primary.improvement.item(), expected)
            with self.assertRaises(ValueError):
                contrasts(metrics[metrics.variant != "joint"])
            with self.assertRaises(ValueError):
                run(folder, quick=True)
            matrix = pd.read_csv(folder / "confusion.csv")
            position = pd.read_csv(folder / "position_confusion.csv")
            totals = position.groupby(["scenario", "variant", "actual"])[["sell", "no_quote", "buy"]].sum()
            full = matrix.pivot(index=["scenario", "variant", "actual"], columns="predicted", values="count")
            np.testing.assert_array_equal(totals.to_numpy(), full.to_numpy())
            self.assertTrue(matrix.groupby(["scenario", "variant"])["count"].sum().eq(480).all())
            np.testing.assert_allclose(matrix.groupby(["scenario", "variant", "actual"]).row_rate.sum(), 1)
            predictions.loc[0, "margin_split_p_sell"] += .1
            predictions.to_csv(folder / "predictions.csv", index=False)
            with self.assertRaises(AssertionError):
                diagnose(folder)

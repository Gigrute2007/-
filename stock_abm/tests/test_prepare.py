"""核对行为标签、样本隔离、标准化和导出后的回放。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import BookRules, Config, MarketRules
from dataset import build_order_table, tables_from_result
from order import Action, Side
from prepare import TESTS, WINDOWS, load_split, make_arrays, prepare, validate_samples, verify_data
from replay import audit, replay_directory
from representation import BOOK_TARGETS, RULE_DERIVED, RULE_FEATURES, behavior_samples, behavior_xy
from simulation import run_simulation


class BehaviorTests(unittest.TestCase):
    def test_labels_and_future_states_do_not_enter_inputs(self) -> None:
        result = run_simulation(Config(steps=3, rules=MarketRules(book=BookRules())))
        original = behavior_samples(result).query("time == 1")
        result.states[2]["price_cents"] += 500
        result.states[2]["bid_depth"] += 100
        result.actions[1][1] = Action.cancel(5)
        result.actions[1][2] = Action.replace(3, Side.SELL, 1234, 7)
        changed = behavior_samples(result).query("time == 1")
        for proportional in (False, True):
            x, y = behavior_xy(changed, proportional=proportional)
            pd.testing.assert_frame_equal(x, behavior_xy(original, proportional=proportional)[0])
            self.assertEqual(y.iloc[0][["y_has_order", "y_side", "y_operation"]].tolist(), [0, 0, 2])
            self.assertEqual(y.iloc[1][["y_has_order", "y_side", "y_operation"]].tolist(), [1, -1, 3])

    def test_book_seed_repeats_and_empty_schema(self) -> None:
        settings = Config(steps=10, arrival_mode="random", rules=MarketRules(book=BookRules()))
        self.assertEqual(run_simulation(settings), run_simulation(settings))
        result = run_simulation(Config(steps=0, rules=settings.rules))
        events, states, changes = tables_from_result(result)
        self.assertEqual(audit(events, states, settings.rules).verified.tolist(), [1])
        self.assertIn("action_a1_operation", changes)
        self.assertIn("remaining_quantity", build_order_table(events, book_mode=True))
        x, y = behavior_xy(behavior_samples(result))
        self.assertEqual((x.shape, y.shape), ((0, 30), (0, 5)))


class PreparedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        prepare(cls.folder, quick=True, plots=False)
        cls.samples = pd.read_csv(cls.folder / "behavior_samples.csv")

    def test_equal_budget_window_and_seed_isolation(self) -> None:
        data = self.samples
        validate_samples(data)
        self.assertEqual(data.train_single.sum(), 2160)
        self.assertEqual(data.train_multi.sum(), 2160)
        self.assertEqual(data.groupby("seed").split.nunique().max(), 1)
        self.assertEqual(set(data[data.split == "test"].scenario), set(TESTS))
        for split, (start, stop) in WINDOWS.items():
            self.assertEqual(set(data[data.split == split].time), set(range(start, stop)))
        self.assertEqual(pd.read_csv(self.folder / "dictionary.csv")["字段"].tolist(), data.columns.tolist())

    def test_reject_duplicate_leakage_missing_row_and_false_labels(self) -> None:
        data = self.samples
        for broken in [data.iloc[1:], pd.concat([data, data.iloc[:1]]),
                       data.assign(seed=data.seed.replace(360, 300)),
                       data.assign(time=data.time.replace(80, 79)),
                       data.assign(y_has_order=1), data.assign(train_multi=True),
                       data.assign(x_spread=np.inf)]:
            with self.assertRaises(ValueError):
                validate_samples(broken)

    def test_all_four_variants_and_label_order(self) -> None:
        path = self.folder / "ready.npz"
        with np.load(path, allow_pickle=False) as prepared:
            self.assertEqual(prepared["targets"].tolist(), list(BOOK_TARGETS))
            for kind in ("ratio", "raw"):
                for rules in ("rules", "plain"):
                    variant = f"{kind}_{rules}"
                    names = prepared["names_" + variant].tolist()
                    self.assertTrue(all(c.startswith(("x_", "raw_")) for c in names))
                    if rules == "plain":
                        self.assertFalse(set(c.replace("raw_", "x_") for c in names) &
                                         set(RULE_FEATURES + RULE_DERIVED))
                    for pool in ("single", "multi"):
                        train, y = load_split(path, pool, variant, "train")
                        self.assertEqual(train.shape, (2160, 30 if rules == "rules" else 15))
                        np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-10)
                        self.assertEqual(y.shape, (2160, 5))
                        self.assertTrue(np.isfinite(train).all())
        with self.assertRaises(ValueError):
            load_split(path, "multi", "unknown", "train")

    def test_test_set_cannot_change_training_transform(self) -> None:
        path = self.folder / "ready.npz"
        data = self.samples.copy()
        data.loc[data.split == "test", "x_cash"] += 10000
        with tempfile.TemporaryDirectory() as tmp:
            make_arrays(data, Path(tmp))
            for split in ("train", "validation", "test"):
                args = ("multi", "ratio_rules", split)
                original = load_split(path, *args)[0]
                modified = load_split(Path(tmp) / "ready.npz", *args)[0]
                self.assertEqual(np.allclose(original, modified, atol=1e-10), split != "test")

    def test_replay_on_disk_and_corrupt_files(self) -> None:
        folder = self.folder / "runs" / "test-contract-360"
        checks = replay_directory(folder)
        self.assertEqual(len(checks), 101)
        self.assertGreater(checks.trade_count.sum(), 0)
        for source, field in [("book", "open_orders"), ("orders", "filled_quantity")]:
            path = folder / (source + ".csv")
            content = path.read_bytes()
            try:
                data = pd.read_csv(path, dtype=str, keep_default_na=False)
                data.loc[0, field] = "1234567"
                data.to_csv(path, index=False, encoding="utf-8-sig")
                with self.assertRaisesRegex(ValueError, source):
                    replay_directory(folder)
            finally:
                path.write_bytes(content)
        metadata = json.loads((folder / "experiment.json").read_text("utf-8"))
        self.assertEqual(metadata["config"]["rules"]["book"]["ttl_steps"], 5)

    def test_scores_diagnostics_and_imbalance(self) -> None:
        stats = pd.read_csv(self.folder / "runs.csv")
        self.assertEqual(len(stats), 18)
        self.assertTrue((stats.full_position_max_error == 0).all())
        self.assertTrue((stats.full_cash_max_error_cents == 0).all())
        scores = pd.read_csv(self.folder / "scores_by_seed.csv")
        self.assertEqual(scores.method.nunique(), 8)
        self.assertTrue(scores.brier.between(0, 2).all())
        np.testing.assert_allclose(scores[["pred_buy", "pred_sell", "pred_no_quote"]].sum(axis=1), 1)
        self.assertEqual(scores[scores.method == "always_no_quote"].pred_no_quote.min(), 1)
        paired = pd.read_csv(self.folder / "paired.csv")
        self.assertTrue(paired.low95.isna().all())  # 只有一个测试种子的快速运行没有区间
        self.assertEqual(len(paired), len(TESTS) * 4 * 2)
        shift = pd.read_csv(self.folder / "feature_shift.csv")
        self.assertTrue(shift.outside_rate.between(0, 1).all())
        groups = pd.read_csv(self.folder / "imbalance.csv")
        totals = groups[groups.segment == "all"].groupby("scenario").decisions.sum()
        self.assertEqual(set(totals.index), set(TESTS))
        self.assertTrue(totals.eq(240).all())
        self.assertEqual(set(groups[groups.scenario == "rolling"].bucket), {"empty"})

    def test_never_overwrite_existing_study(self) -> None:
        with self.assertRaisesRegex(ValueError, "空目录"):
            prepare(self.folder, quick=True, plots=False)

    def test_verify_detects_reordered_sample_index(self) -> None:
        path = self.folder / "sample_index.csv"
        original = path.read_bytes()
        try:
            pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "样本索引"):
                verify_data(self.folder)
        finally:
            path.write_bytes(original)

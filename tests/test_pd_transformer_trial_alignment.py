"""Pure math and write-once regression tests of frozen-prediction alignment diagnostics."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_pd_transformer_trial_alignment as ctl
from build_pd_five_band_multilayer import sha256_file


class TrialAlignmentTests(unittest.TestCase):
    @staticmethod
    def fixture():
        return {
            "G01": {"y": np.array([0, 0, 1, 1, 0, 1]),
                    "probs": {"full": np.array([.1, .2, .9, .8, .3, .7]),
                              "inter": np.array([.2, .1, .8, .9, .3, .7])}},
            "G02": {"y": np.ones(6, dtype=np.int64),
                    "probs": {"full": np.full(6, .9), "inter": np.full(6, .7)}},
        }

    def test_basic_measure_keeps_single_class_group_for_pooled_ba(self):
        m = ctl.measure(self.fixture(), "full")
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["pooled_balanced_accuracy"], 1.0)
        self.assertAlmostEqual(m["mean_group_auc_dualclass"], 1.0)
        self.assertEqual(m["groups_with_both_classes"], 1)

    def test_both_disruptions_preserve_probability_multiset_and_labels(self):
        data = self.fixture()
        old = {g: (s["y"].copy(), s["probs"]["full"].copy()) for g, s in data.items()}
        for method in ctl.METHODS:
            moved = ctl.disrupt(data, "full", method, np.random.default_rng(42))
            for g, s in data.items():
                np.testing.assert_array_equal(np.sort(moved[g]), np.sort(old[g][1]))
                np.testing.assert_array_equal(s["y"], old[g][0])
                np.testing.assert_array_equal(s["probs"]["full"], old[g][1])
        with self.assertRaises(ValueError):
            ctl.disrupt(data, "full", "unknown", np.random.default_rng(1))

    def test_permutation_repeat_is_deterministic(self):
        d = self.fixture()
        a, r = ctl.analyze(d, repeats=30, seed=33)
        b, t = ctl.analyze(d, repeats=30, seed=33)
        self.assertEqual(a, b)
        self.assertEqual(r, t)
        self.assertEqual(len(a), 4)
        self.assertEqual(len(r), 120)

    def test_shuffles_reduce_perfect_alignment_on_average(self):
        a, _ = ctl.analyze(self.fixture(), repeats=200, seed=777)
        for row in a:
            self.assertEqual(row["observed_pooled_balanced_accuracy"], 1)
            self.assertLess(row["null_mean_pooled_balanced_accuracy"], .9)
            self.assertLess(row["null_mean_group_auc_dualclass"], .8)
            self.assertGreater(row["diagnostic_tail_pooled_ba"], 0)

    def test_rejects_bad_shapes_and_too_few_dualclass_groups(self):
        d = self.fixture()
        d["G01"]["y"] = np.ones(6, dtype=np.int64)
        with self.assertRaises(ValueError):
            ctl.measure(d, "full")
        with self.assertRaises(ValueError):
            ctl.analyze(self.fixture(), repeats=0)
        with self.assertRaises(ValueError):
            ctl.analyze(self.fixture(), views=("full", "full"), repeats=1)

    def test_write_once_and_detect_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "aggregate"
            data = self.fixture()
            summaries, nulls = ctl.analyze(data, repeats=2)
            config = {"repeats": 2, "seed": 2026}
            sources = {"test.csv": "abcdef"}
            ctl.write_results(root, summaries, nulls, config, sources)
            ctl.verify_results(root, config, sources)
            with self.assertRaises(FileExistsError):
                ctl.write_results(root, summaries, nulls, config, sources)
            with self.assertRaises(ValueError):
                ctl.verify_results(root, {"repeats": 5}, sources)
            (root / "alignment_summary.csv").write_text("altered")
            with self.assertRaises(ValueError):
                ctl.verify_results(root, config, sources)

    def test_audited_original_prediction_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            group = "G01"
            folder = root / f"heldout_{group}"
            folder.mkdir()
            rows = []
            for view in ("full", "inter"):
                for i, choice in enumerate(("DDD", "CCC", "DDD", "CCD"), 1):
                    p = (.1 if choice == "DDD" else .8)
                    rows.append({"model": "transformer", "view": view, "trial_id": i,
                                 "choice_pattern": choice, "true_majority_C": int(p >= .5),
                                 "predicted_majority_C": int(p >= .5),
                                 "probability_majority_C": p, "heldout_group": group,
                                 "task": "pddecision"})
            with (folder / "test_predictions.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            manifest = {"locked_test_group": group,
                        "frequency_bands": ["delta", "theta", "alpha", "beta", "gamma"],
                        "test_predictions_sha256": sha256_file(folder / "test_predictions.csv")}
            (folder / "manifest.json").write_text(json.dumps(manifest))
            data, hashes = ctl.read_original_predictions(root, groups=(group,), n_trials=4)
            self.assertEqual(len(data), 1)
            self.assertEqual(len(hashes), 1)
            data[group]["probs"]["full"][0] = 0.4  # does not modify original file
            manifest["test_predictions_sha256"] = "wrong"
            (folder / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "provenance"):
                ctl.read_original_predictions(root, groups=(group,), n_trials=4)


if __name__ == "__main__":
    unittest.main()

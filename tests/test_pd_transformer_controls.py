"""Group-isolated sanity controls for trial index and groupwise shuffled labels."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
import audit_pd_transformer_controls as audit
import run_pd_five_band_transformer as original


class TransformerControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def mock_samples(n_trials: int = 12):
        rng = np.random.default_rng(123)
        samples = {}
        for i, group in enumerate(original.GROUPS):
            labels = np.asarray([(j + (i % 3)) % 2 for j in range(n_trials)], dtype=np.int64)
            pattern = tuple("CCC" if y else "DDD" for y in labels)
            features = rng.normal(size=(n_trials, 5, 102)).astype(np.float32)
            samples[group] = original.GroupTrials(
                group, "pddecision", tuple(range(1, n_trials + 1)), pattern,
                features, labels, {"manifest": {"path": "mock", "sha256": "fake"}})
        return samples

    def test_groupwise_permutation_preserves_counts_does_not_touch_original(self):
        samples = self.mock_samples(n_trials=20)
        original_y = {g: samples[g].labels.copy() for g in samples}
        train, val, test = original.fixed_group_split("G01")
        result = audit.independent_label_permutation(samples, (*train, val), 2026)
        self.assertNotIn(test, result)
        for group, perm in result.items():
            np.testing.assert_array_equal(np.sort(perm), np.sort(original_y[group]))
            np.testing.assert_array_equal(samples[group].labels, original_y[group])
        self.assertTrue(any(not np.array_equal(result[g], original_y[g]) for g in train))
        second = audit.independent_label_permutation(samples, (*train, val), 2026)
        for group in result:
            np.testing.assert_array_equal(result[group], second[group])

    def test_index_uses_train_only(self):
        original_arrays = [np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0])]
        prob = audit.index_probabilities(original_arrays, 4, bins=2, alpha=1.0)
        np.testing.assert_allclose(prob, [5 / 6, 5 / 6, 1 / 6, 1 / 6])
        with self.assertRaises(ValueError):
            audit.index_probabilities([original_arrays[0][:-1]], 4, bins=2, alpha=1.0)
        samples = self.mock_samples(n_trials=12)
        tr, va, te = original.fixed_group_split("G01")
        p1, b1, a1, l1 = audit.fit_index_baseline(samples, tr, va, 12)
        samples[te] = original.GroupTrials(te, "pddecision", samples[te].ids,
                     tuple("DDD" for _ in range(12)), samples[te].features,
                     np.zeros(12, dtype=int), samples[te].hashes)
        p2, b2, a2, l2 = audit.fit_index_baseline(samples, tr, va, 12)
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual((b1, a1, l1), (b2, a2, l2))

    def test_null_fold_does_not_train_on_test_labels(self):
        samples = self.mock_samples(n_trials=12)
        scores, rows = audit.fold_scores(
            samples=samples, heldout="G01", original_root=None,
            views=("full",), permutations=1, seed=2026,
            epochs=2, patience=1, batch_size=64, lr=.001)
        self.assertEqual(len(scores), 2)
        self.assertEqual(len(rows), 24)
        self.assertEqual({s["arm"] for s in scores},
                         {"trial_index_only", "shuffled_labels_transformer_full"})
        self.assertTrue(all(r["heldout_group"] == "G01" for r in rows))
        self.assertEqual(sum(int(r["true_majority_C"]) for r in rows), 12)
        self.assertEqual(len(audit.compute_aggregate(scores, rows)), 2)

    def test_original_prediction_alignment_rejects_label_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = self.mock_samples(n_trials=12)["G01"]
            fold = root / "heldout_G01"
            fold.mkdir()
            rows = [{"model":"transformer", "view":"full", "trial_id": str(sample.ids[i]),
                     "true_majority_C": str(sample.labels[i]), "choice_pattern": sample.choices[i],
                     "probability_majority_C": str(.7)} for i in range(12)]
            path = fold / "test_predictions.csv"
            audit.csv_out(path, tuple(rows[0]), rows)
            (fold / "manifest.json").write_text(json.dumps({
                "locked_test_group": "G01", "frequency_bands":
                ["delta", "theta", "alpha", "beta", "gamma"],
                "test_predictions_sha256": audit.sha256_file(path)}))
            pred = audit.read_existing_predictions(root, "G01", sample, ("full",))
            self.assertEqual(len(pred["full"]), 12)
            rows[3]["true_majority_C"] = str(1-int(rows[3]["true_majority_C"]))
            audit.csv_out(path, tuple(rows[0]), rows)
            data = json.loads((fold / "manifest.json").read_text())
            data["test_predictions_sha256"] = audit.sha256_file(path)
            (fold / "manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "alignment"):
                audit.read_existing_predictions(root, "G01", sample, ("full",))

    def test_atomic_write_resume_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            sample = self.mock_samples(n_trials=12)["G01"]
            rows, preds = [], []
            audit.add_predictions("G01", "trial_index_only", 0, sample, np.full(12, .7), rows, preds)
            folder = home / "heldout_G01"
            audit.write_fold(folder, rows, preds, {"x":1}, {"sha":"fake"})
            read_score, read_pred = audit.read_fold(folder, {"x":1}, {"sha":"fake"})
            self.assertEqual(len(read_score), 1)
            self.assertEqual(len(read_pred), 12)
            with self.assertRaises(FileExistsError):
                audit.write_fold(folder, rows, preds, {"x":1}, {"sha":"fake"})
            with self.assertRaisesRegex(ValueError, "do not match"):
                audit.read_fold(folder, {"x":2}, {"sha":"fake"})
            with (folder / "predictions.csv").open("a") as f:
                f.write("tamper")
            with self.assertRaisesRegex(ValueError, "do not match"):
                audit.read_fold(folder, {"x":1}, {"sha":"fake"})

    def test_pooled_balanced_accuracy_counts_all_negatives(self):
        all_scores, all_preds = [], []
        for group, y, p in [("G01", np.array([0,1]), np.array([.1,.9])),
                            ("G02", np.array([1,1]), np.array([.1,.8]))]:
            sample = original.GroupTrials(group, "pddecision", (1,2),
                        tuple("CCC" if v else "DDD" for v in y),
                        np.zeros((2,5,102), dtype=np.float32), y, {})
            audit.add_predictions(group, "trial_index_only", 0, sample, p,
                                  all_scores, all_preds)
        result = audit.compute_aggregate(all_scores, all_preds)[0]
        self.assertEqual(result["folds"], 2)
        self.assertEqual(result["groups_with_both_classes"], 1)
        self.assertEqual(result["trials"], 4)
        self.assertAlmostEqual(result["pooled_accuracy"], .75)
        self.assertAlmostEqual(result["pooled_balanced_accuracy"], (1+2/3)/2)


if __name__ == "__main__":
    unittest.main()

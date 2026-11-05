"""Synthetic tests for descriptive group-level PLV aggregation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_plv_groups import summarize


class GroupSummaryTests(unittest.TestCase):
    @staticmethod
    def make_report(group: str, task: str, *, delta: float = 0.01) -> dict:
        matched = [0.2, 0.21, 0.22]
        null = [v - delta for v in matched]
        return {
            "dataset": "ds007822", "group": group, "task": task,
            "band": "alpha", "channel_set": "nonfrontal", "qc_mode": "clean",
            "brain_pairs": [[0, 1], [0, 2], [1, 2]],
            "observed_trial_count": 6,
            "retained_trial_ids": [1, 2, 3, 4, 5, 6],
            "channels_per_brain": 16,
            "observed_mean_intra_by_brain": [0.3, 0.31, 0.32],
            "observed_mean_inter_by_brain_pair": matched,
            "synchronization": {"sample_level_independently_verified": False},
            "amplitude_scale": {"physical_calibration_independently_verified": False},
            "partner_shuffle": {
                "n_eligible_trials": 5, "permutations": 20,
                "matched_observed_mean_inter": matched,
                "null_mean_inter": null,
                "descriptive_observed_minus_null": [delta] * 3,
            },
        }

    def test_summarize_and_equal_group_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("G01", "G02"):
                for task in ("pddecision", "pdfeedback"):
                    delta = 0.01 if group == "G01" else -0.005
                    payload = self.make_report(group, task, delta=delta)
                    file = root / f"{group}_{task}_alpha_nonfrontal_clean.json"
                    file.write_text(json.dumps(payload), encoding="utf-8")
            rows, result = summarize(root, ["G01", "G02"], band="alpha",
                                     channel_set="nonfrontal", qc_mode="clean")
            self.assertEqual(len(rows), 4)
            s = result["task_summaries"]["pddecision"]
            self.assertEqual(s["number_of_independent_triads"], 2)
            self.assertEqual(s["total_retained_trials_NOT_independent"], 12)
            self.assertAlmostEqual(s["triad_equal_weighted_mean_delta"], 0.0025)
            self.assertEqual(s["triads_with_positive_mean_delta"], 1)
            self.assertEqual(s["triads_with_negative_mean_delta"], 1)

    def test_missing_file_fails_without_partial_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                summarize(Path(tmp), ["G01"], band="alpha",
                          channel_set="nonfrontal", qc_mode="clean")

    def test_rejects_inconsistent_stored_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in ("pddecision", "pdfeedback"):
                payload = self.make_report("G01", task)
                if task == "pddecision":
                    payload["partner_shuffle"]["descriptive_observed_minus_null"] = [0.2] * 3
                (root / f"G01_{task}_alpha_nonfrontal_clean.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
            with self.assertRaises(ValueError):
                summarize(root, ["G01"], band="alpha",
                          channel_set="nonfrontal", qc_mode="clean")


if __name__ == "__main__":
    unittest.main()

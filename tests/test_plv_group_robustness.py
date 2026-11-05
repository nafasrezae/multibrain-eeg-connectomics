"""Tests for triad-level descriptive PLV robustness reporting."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.check_plv_group_robustness import analyze, read_group_rows


class TriadRobustnessTests(unittest.TestCase):
    def make_csv(self, root: Path):
        path = root / "triads.csv"
        fields = ["group", "task", "retained_trials", "eligible_control_trials",
                  "shuffles", "mean_delta_three_pairs"]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for i, group in enumerate(("G01", "G02", "G03"), start=1):
                writer.writerow({"group": group, "task": "pddecision", "retained_trials": 20,
                                 "eligible_control_trials": 18, "shuffles": 20,
                                 "mean_delta_three_pairs": 0.01 * i})
                writer.writerow({"group": group, "task": "pdfeedback", "retained_trials": 21,
                                 "eligible_control_trials": 19, "shuffles": 20,
                                 "mean_delta_three_pairs": 0.02 * i})
        return path

    def test_group_weighting_and_paired_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = read_group_rows(self.make_csv(Path(tmp)))
            report = analyze(rows, n_bootstrap=1000, seed=1)
            d = report["estimates"]["pddecision"]
            f = report["estimates"]["pdfeedback"]
            diff = report["estimates"]["feedback_minus_decision"]
            self.assertAlmostEqual(d["equal_triad_weighted_mean"], 0.02)
            self.assertAlmostEqual(f["equal_triad_weighted_mean"], 0.04)
            self.assertAlmostEqual(diff["equal_triad_weighted_mean"], 0.02)
            self.assertEqual(d["positive_triads"], 3)
            self.assertAlmostEqual(d["leave_one_triad_out_mean_range"][0], 0.015)
            self.assertAlmostEqual(d["leave_one_triad_out_mean_range"][1], 0.025)

    def test_duplicate_row_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_csv(Path(tmp))
            with path.open("a", encoding="utf-8") as f:
                f.write("G01,pddecision,20,18,20,0.01\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_group_rows(path)

    def test_missing_task_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_csv(Path(tmp))
            text = path.read_text()
            text = text.replace("G03,pdfeedback,21,19,20,0.06\n", "")
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "both tasks"):
                read_group_rows(path)


if __name__ == "__main__":
    unittest.main()

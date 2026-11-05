"""Synthetic, IO-only tests of cross-group pre-ICA audit."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_pd_preica_qa.py"
spec = importlib.util.spec_from_file_location("summarize_pd_preica_qa", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

CHANNELS = ["Fp1", "Fp2"] + [f"C{i}" for i in range(17)]
TASKS = ("pddecision", "pdfeedback")


def create_fixture(root: Path, group: str = "G01", corrupt: str = "") -> Path:
    folder = root / group / "before"
    folder.mkdir(parents=True)
    persons = [f"{group}S0{i}" for i in range(1, 4)]
    report = {
        "dataset": "ds007822", "group": group, "mode": "before", "n_people": 3,
        "n_tasks": 2, "n_channels_per_person": 19, "n_channel_rows": 114,
        "n_trial_rows": 240, "people": persons, "tasks": list(TASKS),
        "channel_names": CHANNELS, "no_trial_person_or_channel_removed": True,
        "no_ica_components_approved_or_persistently_removed": True,
        "no_cleaned_eeg_saved": True,
    }
    if corrupt == "mode":
        report["mode"] = "preview"
    (folder / "group_quality_summary.json").write_text(json.dumps(report), encoding="utf-8")
    cr = []
    tr = []
    for p in persons:
        for t in TASKS:
            for c in CHANNELS:
                flags = "persistent_extreme_as_loaded;across_channel_amplitude_anomaly_after" if (p == persons[0] and c == "Fp1") else ""
                cr.append({"person": p, "task": t, "channel": c,
                           "channel_health_flags_for_review": flags,
                           "ica_effect_flags_for_review": ("theta_power_ratio_requires_review" if corrupt == "effect" and c == "Fp1" else ""),
                           "median_ptp_as_loaded_uv": "110", "median_ptp_average_ref_uv": "100",
                           "n_trials_flat_as_loaded": "0", "n_trials_gt_500uv_as_loaded": "40" if flags else "0"})
            for i in range(1, 41):
                tr.append({"person": p, "task": t, "trial_id": i,
                           "n_channels_gt_150uv_comparison": 1})
    if corrupt == "duplicate":
        cr[1] = cr[0].copy()
    for name, rows in (("channel_quality.csv", cr), ("trial_quality.csv", tr)):
        with (folder / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return folder


class CrossGroupQA(unittest.TestCase):
    def test_valid_and_separates_reference_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root)
            summary, people, channels = module.summarize(root, ("G01",))
            self.assertEqual(summary["n_channel_task_rows_verified"], 114)
            self.assertEqual(summary["n_trial_rows_verified"], 240)
            self.assertEqual(len(people), 3)
            self.assertEqual(len(channels), 57)
            self.assertEqual(summary["n_participant_channels_with_as_loaded_flags_either_task"], 1)
            self.assertEqual(summary["n_participant_channels_with_after_average_reference_flags_either_task"], 1)
            fp = next(c for c in channels if c["person"] == "G01S01" and c["channel"] == "Fp1")
            self.assertEqual(fp["as_loaded_flags_either_task"], "persistent_extreme_as_loaded")
            self.assertEqual(fp["after_average_reference_flags_either_task"], "across_channel_amplitude_anomaly_after")
            self.assertIn("persistent_extreme_as_loaded", fp["recurring_both_tasks"])

    def test_missing_report_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root)
            with self.assertRaises(FileNotFoundError):
                module.summarize(root, ("G01", "G02"))

    def test_mislabeled_preview_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root, corrupt="mode")
            with self.assertRaisesRegex(ValueError, "provenance"):
                module.summarize(root, ("G01",))

    def test_ica_flag_in_before_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root, corrupt="effect")
            with self.assertRaisesRegex(ValueError, "ICA-effect flags"):
                module.summarize(root, ("G01",))

    def test_duplicate_channels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture(root, corrupt="duplicate")
            with self.assertRaisesRegex(ValueError, "incomplete/duplicate"):
                module.summarize(root, ("G01",))


if __name__ == "__main__":
    unittest.main()

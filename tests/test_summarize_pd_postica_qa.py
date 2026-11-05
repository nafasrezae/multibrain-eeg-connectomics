"""Synthetic fail-closed tests of dataset-wide ICA-preview review summaries."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_pd_postica_qa import analyze, _write_csv

CHANNELS = ("P3", "C3", "F3", "Fz", "F4", "C4", "P4", "O1", "O2", "Fp1", "Fp2",
            "F7", "F8", "T7", "T8", "P7", "P8", "Cz", "Pz")
TASKS = ("pddecision", "pdfeedback")
BANDS = ("theta", "alpha", "beta")


def save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def save_csv(p: Path, rows: list[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(p, rows)


def fixture(base: Path, groups=("G01", "G02")):
    preview = base / "preview"
    before = base / "before"
    models = base / "models"
    for group in groups:
        people = [f"{group}S0{i}" for i in (1, 2, 3)]
        stages = {}
        for mode, root in (("preview", preview), ("before", before)):
            channel_rows = []
            trial_rows = []
            for person in people:
                for task in TASKS:
                    for channel in CHANNELS:
                        r = {
                            "person": person, "task": task, "channel": channel,
                            "channel_health_flags_for_review": "",
                            "ica_effect_flags_for_review": "theta_power_ratio_requires_review" if mode == "preview" and person.endswith("S02") else "",
                            "median_ptp_as_loaded_uv": 100.0,
                            "median_ptp_average_ref_uv": 95.0,
                        }
                        for band in BANDS:
                            factor = (0.1 if band == "theta" and person.endswith("S02") else
                                      0.7 if band == "alpha" and person.endswith("S02") else 1.0)
                            ratio = factor if mode == "preview" else 1.0
                            r[f"median_power_before_{band}_v2"] = 1e-11
                            r[f"median_power_comparison_{band}_v2"] = 1e-11 * ratio
                            r[f"power_ratio_{band}"] = ratio
                        channel_rows.append(r)
                    for tid in range(1, 41):
                        trial_rows.append({"person": person, "task": task, "trial_id": tid,
                                           "n_channels_gt_150uv_comparison": 0})
            folder = root / group / mode
            save_csv(folder / "channel_quality.csv", channel_rows)
            save_csv(folder / "trial_quality.csv", trial_rows)
            stages[mode] = folder
        per_person = []
        for person in people:
            model = models / group / f"{person}-ica.fif"
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes((person + "_model").encode())
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            suggested = [0, 1] if person.endswith("S02") else [0]
            save_json(models / group / f"{person}_ICA_report.json", {
                "participant_id": person, "group": group,
                "ica_file_sha256": digest,
                "ica": {"method": "picard-extended-infomax", "mne_method": "picard",
                        "hit_iteration_limit_needs_manual_stability_check": False},
                "iclabel": {"suggested_exclude_components": suggested},
            })
            save_json(models / group / f"{person}_review.json", {
                "participant_id": person, "ica_file_sha256": digest,
                "approved": False, "exclude_components": suggested,
            })
            per_person.append({"person": person, "component_selection": "ICLabel suggested, NOT human approved",
                               "ica": {"sha256": digest, "selected": suggested, "suggested": suggested,
                                       "n_components": 18}})
        for mode, folder in stages.items():
            save_json(folder / "group_quality_summary.json", {
                "status": "REVIEW_ONLY_NO_CLEANED_EEG_OR_APPROVAL",
                "dataset": "ds007822", "group": group, "mode": mode,
                "n_people": 3, "people": people, "n_tasks": 2, "tasks": list(TASKS),
                "n_channels_per_person": 19, "channel_names": list(CHANNELS),
                "n_channel_rows": 114, "n_trial_rows": 240, "window_seconds": 3.0,
                "scale_convention": "provisional", "no_trial_person_or_channel_removed": True,
                "no_ica_components_approved_or_persistently_removed": True,
                "no_cleaned_eeg_saved": True,
                "model_root": str(models) if mode == "preview" else None,
                "preview_map": None, "per_person": per_person if mode == "preview" else [],
            })
    return preview, before, models


class PostIcaQaAuditTests(unittest.TestCase):
    def setUp(self):
        self.ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.ctx.cleanup)
        self.root = Path(self.ctx.name)
        self.groups = ("G01", "G02")
        self.preview, self.before, self.models = fixture(self.root, self.groups)

    def report(self):
        return analyze(self.preview, self.before, self.models, groups=self.groups)

    def test_summarize_uses_all_33_per_person_tasks_and_read_only(self):
        overview, participants, person_tasks, group_tasks = self.report()
        self.assertEqual(overview["n_participants"], 6)
        self.assertEqual(overview["n_person_task_rows"], 12)
        self.assertEqual(len(group_tasks), 4)
        self.assertEqual(overview["n_ica_candidates_not_removed"], 8)
        self.assertEqual(participants[0]["review_tier"], "A_review_first")
        self.assertEqual({r["person"] for r in participants if r["review_tier"] == "A_review_first"},
                         {"G01S02", "G02S02"})
        self.assertAlmostEqual(next(x for x in person_tasks if x["person"] == "G01S02")["median_theta_power_ratio"], .1)
        self.assertFalse((self.root / "results").exists())

    def test_missing_group_fails_closed(self):
        with self.assertRaises(FileNotFoundError):
            analyze(self.preview, self.before, self.models, groups=("G01", "G02", "G03"))

    def test_duplicate_channel_fails(self):
        path = self.preview / "G01" / "preview" / "channel_quality.csv"
        with path.open(newline="", encoding="utf8") as fh:
            rows = list(csv.DictReader(fh))
        rows[1]["channel"] = rows[0]["channel"]
        save_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "channel rows"):
            self.report()

    def test_modified_trial_identifier_fails(self):
        path = self.preview / "G01" / "preview" / "trial_quality.csv"
        with path.open(newline="", encoding="utf8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["trial_id"] = "500"
        save_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "trial IDs"):
            self.report()

    def test_wrong_stored_power_ratio_fails(self):
        path = self.preview / "G01" / "preview" / "channel_quality.csv"
        with path.open(newline="", encoding="utf8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["power_ratio_theta"] = "0.09"
        save_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "stored power ratio"):
            self.report()

    def test_source_provenance_mismatch_fails(self):
        path = self.before / "G01" / "before" / "channel_quality.csv"
        with path.open(newline="", encoding="utf8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["median_ptp_as_loaded_uv"] = "500"
        save_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "source amplitude mismatch"):
            self.report()

    def test_model_hash_mismatch_fails(self):
        (self.models / "G01" / "G01S01-ica.fif").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "SHA"):
            self.report()

    def test_approved_review_fails(self):
        path = self.models / "G01" / "G01S01_review.json"
        obj = json.loads(path.read_text())
        obj["approved"] = True
        save_json(path, obj)
        with self.assertRaisesRegex(ValueError, "SHA/review"):
            self.report()

    def test_preview_map_override_fails(self):
        path = self.preview / "G01" / "preview" / "group_quality_summary.json"
        obj = json.loads(path.read_text())
        obj["preview_map"] = "override.json"
        save_json(path, obj)
        with self.assertRaisesRegex(ValueError, "unmodified ICLabel"):
            self.report()

    def test_nonconverged_model_fails(self):
        path = self.models / "G01" / "G01S01_ICA_report.json"
        obj = json.loads(path.read_text())
        obj["ica"]["hit_iteration_limit_needs_manual_stability_check"] = True
        save_json(path, obj)
        with self.assertRaisesRegex(ValueError, "nonconvergence"):
            self.report()


if __name__ == "__main__":
    unittest.main()

"""Synthetic read-only checks for per-person, per-channel EEG QA.

Does not establish the accuracy of experimental EEG units or ICLabel decisions.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from multibrain_eeg_connectomics.preprocessing.eeg_quality_assessment import (
    center_window, common_average, evaluate_person_task, plot_person_task,
)
from scripts.assess_pd_eeg_quality import read_preview_map, run, load_models

NAMES = (
    "P3", "C3", "F3", "Fz", "F4", "C4", "P4", "O1", "O2",
    "Fp1", "Fp2", "F7", "F8", "T7", "T8", "P7", "P8", "Cz", "Pz",
)


class TestEEGQualityAssessment(unittest.TestCase):
    @staticmethod
    def make_data(n_trials=6, n_times=900, seed=10):
        rng = np.random.default_rng(seed)
        times = np.arange(n_times) / 300.0
        signal = 8e-6 * np.sin(2 * np.pi * 10 * times)
        return rng.normal(0, 2e-6, (n_trials, 19, n_times)) + signal

    def test_reference_and_center_crop_do_not_mutate(self):
        x = self.make_data(2, 1500)
        original = x.copy()
        crop = center_window(x, 300, 3.0)
        self.assertEqual(crop.shape, (2, 19, 900))
        np.testing.assert_array_equal(crop, original[:, :, 300:1200])
        car = common_average(crop)
        np.testing.assert_allclose(car.mean(axis=1), 0, atol=1e-18)
        crop[0, 0, 0] = 9e9
        np.testing.assert_array_equal(x, original)

    def test_band_power_ratio_identity_and_shape(self):
        x = self.make_data()
        original = x.copy()
        car = common_average(x)
        report, channels, trials = evaluate_person_task(
            x, preview_volts=car, channel_names=NAMES, trial_ids=range(1, 7),
            sfreq_hz=300, participant_id="G01S01", task="pdfeedback",
            preview_components=(0,),
        )
        self.assertEqual(report["shape"], [6, 19, 900])
        self.assertEqual(report["ica_preview_components_not_approved"], [0])
        self.assertEqual(len(channels), 19)
        self.assertEqual(len(trials), 6)
        for row in channels:
            for band in ("theta", "alpha", "beta", "high_30_45"):
                self.assertAlmostEqual(row[f"power_ratio_{band}"], 1.0, places=9)
        np.testing.assert_array_equal(x, original)

    def test_candidate_flag_is_not_rejection(self):
        x = self.make_data(8)
        # Simulate consistently non-functional channel, not an eye artifact.
        x[:, NAMES.index("P8"), :] = 0.0
        report, channels, trials = evaluate_person_task(
            x, preview_volts=None, channel_names=NAMES, trial_ids=range(1, 9),
            sfreq_hz=300, participant_id="G01S01", task="pddecision",
        )
        flat = next(row for row in channels if row["channel"] == "P8")
        self.assertEqual(flat["n_trials_flat_as_loaded"], 8)
        self.assertIn("persistent_near_flat_as_loaded", flat["channel_health_flags_for_review"])
        self.assertEqual(report["no_trial_or_channel_rejection"], True)
        self.assertEqual(len(trials), 8)

    def test_strict_trial_and_preview_dimensions(self):
        x = self.make_data()
        kwargs = dict(channel_names=NAMES, trial_ids=(1, 2, 3, 4, 5, 6),
                      sfreq_hz=300, participant_id="G01S01", task="pddecision")
        with self.assertRaisesRegex(ValueError, "preview must preserve"):
            evaluate_person_task(x, preview_volts=x[:-1], **kwargs)
        with self.assertRaisesRegex(ValueError, "trial identifiers"):
            evaluate_person_task(x, preview_volts=None, **(kwargs | {"trial_ids": [1] * 6}))
        bad = x.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            evaluate_person_task(bad, preview_volts=None, **kwargs)

    def test_override_map_requires_all_people_and_valid_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "map.json"
            persons = ("G01S01", "G01S02", "G01S03")
            p.write_text(json.dumps({"G01S01": [0]}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "exactly"):
                read_preview_map(p, persons)
            p.write_text(json.dumps({"G01S01": [0], "G01S02": [1, 1], "G01S03": []}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_preview_map(p, persons)
            p.write_text(json.dumps({"G01S01": [1, 0], "G01S02": [], "G01S03": [2]}), encoding="utf8")
            self.assertEqual(read_preview_map(p, persons)["G01S01"], [0, 1])

    @staticmethod
    def fake_triads():
        rng = np.random.default_rng(22)
        people = ("G01S01", "G01S02", "G01S03")
        a = rng.normal(0, 9, (4, 3, 19, 1500))
        b = rng.normal(0, 9, (4, 3, 19, 900))
        def triad(data):
            return SimpleNamespace(
                eeg_volts=data, participant_ids=people, channel_names=NAMES,
                trial_ids=(1, 2, 3, 4), choice_patterns=("CCC", "DDD", "CDC", "DCD"),
                sfreq_hz=300.0,
            )
        return {"pddecision": triad(a), "pdfeedback": triad(b)}

    def test_run_before_writes_114_rows_and_no_eeg(self):
        triads = self.fake_triads()
        original = {k: v.eeg_volts.copy() for k, v in triads.items()}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scripts.assess_pd_eeg_quality.load_matched_triads", return_value=triads,
        ), patch("scripts.assess_pd_eeg_quality.plot_person_task") as plot:
            target = run(dataset_root=Path(tmp), group="G01", mode="before",
                         model_root=Path(tmp), output_root=Path(tmp) / "qa")
            self.assertTrue((target / "channel_quality.csv").is_file())
            self.assertTrue((target / "trial_quality.csv").is_file())
            report = json.loads((target / "group_quality_summary.json").read_text())
            self.assertEqual(report["n_channel_rows"], 114)
            self.assertEqual(report["n_trial_rows"], 24)
            self.assertTrue(report["no_cleaned_eeg_saved"])
            self.assertEqual(plot.call_count, 6)
            self.assertFalse(list(target.rglob("*.npz")))
            for task in triads:
                np.testing.assert_array_equal(triads[task].eeg_volts, original[task])
            with self.assertRaises(FileExistsError):
                run(dataset_root=Path(tmp), group="G01", mode="before",
                    model_root=Path(tmp), output_root=Path(tmp) / "qa")

    def test_run_preview_uses_unapproved_in_memory_only(self):
        triads = self.fake_triads()
        fake_models = {
            person: {"ica": object(), "selected": [0], "suggested": [0, 1],
                     "sha256": "deadbeef", "ica_method": "picard-extended-infomax",
                     "n_iter": 60, "n_components": 18, "model_path": "synthetic-ica.fif",
                     "report_path": "synthetic-report.json"}
            for person in triads["pddecision"].participant_ids
        }
        calls = []
        def fake_clean(x, names, sfreq, model, exclude):
            calls.append(tuple(exclude))
            return common_average(x) * .8
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scripts.assess_pd_eeg_quality.load_matched_triads", return_value=triads,
        ), patch("scripts.assess_pd_eeg_quality.load_models", return_value=fake_models), patch(
            "scripts.assess_pd_eeg_quality.clean_task", side_effect=fake_clean,
        ), patch("scripts.assess_pd_eeg_quality.plot_person_task"):
            target = run(dataset_root=Path(tmp), group="G01", mode="preview",
                         model_root=Path(tmp), output_root=Path(tmp) / "qa")
            report = json.loads((target / "group_quality_summary.json").read_text())
            self.assertEqual(calls, [(0,)] * 6)
            self.assertTrue(report["no_ica_components_approved_or_persistently_removed"])
            self.assertFalse(list(target.rglob("*.npz")))
            self.assertEqual(report["n_channel_rows"], 114)

    def test_png_diagnostics_generate_without_eeg_derivatives(self):
        x = self.make_data(n_trials=3, n_times=900, seed=42)
        car = common_average(x)
        report, rows, _ = evaluate_person_task(
            x, preview_volts=car * .8, channel_names=NAMES,
            trial_ids=(1, 2, 3), sfreq_hz=300,
            participant_id="G01S01", task="pdfeedback",
        )
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "qa"
            plot_person_task(
                rows, source_volts=x, preview_volts=car * .8,
                channel_names=NAMES, sfreq_hz=300, seconds=3.0,
                title="Synthetic QA", output_prefix=prefix,
            )
            self.assertGreater(Path(str(prefix) + "_channel_metrics.png").stat().st_size, 5000)
            self.assertGreater(Path(str(prefix) + "_psd.png").stat().st_size, 5000)
            self.assertFalse(list(Path(tmp).glob("*.npz")))

    def test_model_sha_guard_rejects_before_writing(self):
        class FakeICA:
            n_components_ = 18
            ch_names = list(NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "G01"
            d.mkdir()
            (d / "G01S01-ica.fif").write_bytes(b"test-fixture")
            report = {
                "participant_id": "G01S01", "group": "G01", "ica_file_sha256": "WRONG",
                "channel_names": list(NAMES), "sampling_rate_hz": 300.0,
                "ica": {"hit_iteration_limit_needs_manual_stability_check": False},
                "iclabel": {"suggested_exclude_components": [0]},
            }
            (d / "G01S01_ICA_report.json").write_text(json.dumps(report))
            with patch("mne.preprocessing.read_ica", return_value=FakeICA()):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    load_models(root, "G01", ("G01S01",), NAMES, 300.0, None)


if __name__ == "__main__":
    unittest.main()

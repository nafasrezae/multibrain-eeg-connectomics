"""Synthetic-only tests for read-only, provenance-checked ICA source diagnostics."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.build_ica_activation_evidence import (
    _check_fit_provenance, build, component_features, fit_keep_labels,
    plot_component,
)


class ActivationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "activations"
        self.models = self.root / "models"
        (self.models / "G01").mkdir(parents=True)
        self.person = "G01S02"
        self.model_file = self.models / "G01" / f"{self.person}-ica.fif"
        self.model_file.write_bytes(b"dummy readonly ICA file for isolated synthetic test")
        self.sha = hashlib.sha256(self.model_file.read_bytes()).hexdigest()
        self.channels = tuple(f"E{i:02d}" for i in range(19))
        self.ica = SimpleNamespace(ch_names=list(self.channels), n_components_=18)
        self.components = [
            {"component": str(i), "candidate_for_review": "1" if i == 2 else "0",
             "predicted_label": "eye blink" if i == 2 else "brain",
             "p_eye": "0.94" if i == 2 else "0.02",
             "p_muscle": "0.02", "p_brain": "0.03"}
            for i in range(18)
        ]
        self.item = {"priority": {"group": "G01", "person": self.person,
                                  "review_tier": "A_review_first"},
                     "sha256": self.sha, "components": self.components}
        self.report = {
            "participant_id": self.person, "ica_file_sha256": self.sha,
            "channel_names": list(self.channels), "sampling_rate_hz": 300.0,
            "input_decision_trial_count": 10,
            "input_feedback_trial_count": 10,
            "ica": {"mne_method": "picard", "hit_iteration_limit_needs_manual_stability_check": False},
            "iclabel": {"suggested_exclude_components": [2]},
            "fit": {"fitting_window_samples": 900, "fit_band_hz": [1.0, 100.0],
                    "gross_ptp_uv": 2000.0, "fit_segments_total": 20,
                    "fit_segments_included": 20,
                    "fit_segments_rejected_gross_ptp": 0},
        }
        self.review = {"participant_id": self.person,
                       "ica_file_sha256": self.sha, "approved": False}
        (self.models / "G01" / f"{self.person}_ICA_report.json").write_text(json.dumps(self.report))
        (self.models / "G01" / f"{self.person}_review.json").write_text(json.dumps(self.review))

    def test_clean_oscillation_has_finite_relative_psd(self):
        sfreq = 300.0
        t = np.arange(900) / sfreq
        rng = np.random.default_rng(9)
        z = np.array([2 * np.sin(2 * np.pi * 10 * t + j / 3) +
                      0.01 * rng.normal(size=len(t)) for j in range(20)])
        before = z.copy()
        result = component_features(z, sfreq, ["pddecision"] * 10 + ["pdfeedback"] * 10)
        self.assertTrue(np.array_equal(z, before))
        self.assertEqual(result["per_task"]["pddecision"]["n_segments"], 10)
        self.assertGreater(result["median_source_ptp_au"], 3.5)
        self.assertLess(result["relative_psd_fraction_1_4hz"], 0.01)
        self.assertLess(result["relative_psd_fraction_20_45hz"], 0.01)
        self.assertTrue(np.isfinite(result["epoch_psd"]).all())

    def test_component_features_rejects_misaligned_and_invalid(self):
        data = np.ones((20, 900))
        with self.assertRaisesRegex(ValueError, "labels"):
            component_features(data, 300, ["pddecision"] * 19)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            component_features(data, 300, ["other"] * 20)
        data[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            component_features(data, 300, ["pddecision"] * 20)

    def test_fit_keep_labels_mirrors_gross_ptp_selection(self):
        d = np.zeros((2, 19, 1500))
        f = np.zeros((2, 19, 900))
        d[1, 0, 600] = 0.004  # 4000 provisional uV, exclude
        labels = fit_keep_labels(d, f, 300, 2000)
        self.assertEqual(labels, ["pddecision", "pdfeedback", "pdfeedback"])

    def test_provenance_rejects_wrong_channel_order_or_approval(self):
        _check_fit_provenance(self.item, self.report, self.review, self.ica,
                              channels=self.channels, sfreq=300,
                              n_decision=10, n_feedback=10)
        with self.assertRaisesRegex(ValueError, "channel order"):
            _check_fit_provenance(self.item, self.report, self.review, self.ica,
                                  channels=tuple(reversed(self.channels)), sfreq=300,
                                  n_decision=10, n_feedback=10)
        with self.assertRaisesRegex(ValueError, "provenance"):
            _check_fit_provenance(self.item, self.report,
                                  {**self.review, "approved": True}, self.ica,
                                  channels=self.channels, sfreq=300,
                                  n_decision=10, n_feedback=10)

    def test_provenance_rejects_wrong_model_method_or_window(self):
        bad = {**self.report, "ica": {**self.report["ica"], "mne_method": "infomax"}}
        with self.assertRaisesRegex(ValueError, "unexpected ICA"):
            _check_fit_provenance(self.item, bad, self.review, self.ica,
                                  channels=self.channels, sfreq=300,
                                  n_decision=10, n_feedback=10)
        bad = {**self.report, "fit": {**self.report["fit"], "fitting_window_samples": 899}}
        with self.assertRaisesRegex(ValueError, "fit window"):
            _check_fit_provenance(self.item, bad, self.review, self.ica,
                                  channels=self.channels, sfreq=300,
                                  n_decision=10, n_feedback=10)

    def test_plot_component_produces_png(self):
        t = np.arange(900) / 300
        z = np.stack([np.sin(t * 2 * np.pi * (8 + i % 3)) for i in range(20)])
        labels = ["pddecision"] * 10 + ["pdfeedback"] * 10
        features = component_features(z, 300, labels)
        path = self.root / "IC002.png"
        plot_component(z, 300, labels, features, person=self.person,
                       component=2, predicted="eye blink", destination=path)
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 10_000)

    def _mock_build(self):
        data = np.zeros((10, 3, 19, 1500), dtype=np.float64)
        feedback_data = np.zeros((10, 3, 19, 900), dtype=np.float64)
        ids = ("G01S01", "G01S02", "G01S03")
        def fake_load(root, group, task):
            return SimpleNamespace(
                participant_ids=ids, channel_names=self.channels, sfreq_hz=300.0,
                trial_ids=tuple(range(10)), choice_patterns=tuple("CCC" for _ in range(10)),
                eeg_volts=data if task == "pddecision" else feedback_data)
        rng = np.random.default_rng(4)
        fake_sources = rng.normal(size=(20, 18, 900))
        self.ica.get_sources = lambda epochs: SimpleNamespace(
            get_data=lambda copy=True: fake_sources.copy())
        class FitEpochs:
            def __len__(self): return 20
        fake_fit = (FitEpochs(), {**self.report["fit"], "fit_segments_included": 20})
        return (
            patch("scripts.build_ica_activation_evidence.collect", return_value=([self.item], [])),
            patch("scripts.build_ica_activation_evidence.load_triad", side_effect=fake_load),
            patch("scripts.build_ica_activation_evidence.prepare_fitting_data", return_value=fake_fit),
            patch("mne.preprocessing.read_ica", return_value=self.ica),
        )

    def _run(self):
        return build(self.root / "unused_dataset", self.models,
                     self.root / "qa", self.root / "fit", self.root / "preview",
                     None, self.out, tier="A")

    def test_build_writes_only_diagnostic_data_and_checks_non_overwrite(self):
        initial_model = self.model_file.read_bytes()
        initial_review = (self.models / "G01" / f"{self.person}_review.json").read_bytes()
        from contextlib import ExitStack
        with ExitStack() as stack:
            for cm in self._mock_build(): stack.enter_context(cm)
            manifest = self._run()
            self.assertEqual(manifest["n_people"], 1)
            self.assertEqual(manifest["n_candidates"], 1)
            self.assertEqual(len(list((self.out / "images").glob("*.png"))), 1)
            self.assertTrue((self.out / "index.html").exists())
            with (self.out / "component_activation_metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["human_decision"], "UNREVIEWED")
            self.assertIn("ICA source", (self.out / f"{self.person}.html").read_text())
            with self.assertRaises(FileExistsError):
                self._run()
        self.assertEqual(self.model_file.read_bytes(), initial_model)
        self.assertEqual((self.models / "G01" / f"{self.person}_review.json").read_bytes(), initial_review)

    def test_build_rejects_changed_fit_provenance_without_partial_output(self):
        self.report["fit"]["fit_segments_included"] = 19
        (self.models / "G01" / f"{self.person}_ICA_report.json").write_text(json.dumps(self.report))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for cm in self._mock_build(): stack.enter_context(cm)
            with self.assertRaisesRegex(ValueError, "selection differs"):
                self._run()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob("ica_sources_tmp_*")), [])


if __name__ == "__main__":
    unittest.main()

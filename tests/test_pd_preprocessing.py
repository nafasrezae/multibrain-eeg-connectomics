"""Synthetic checks for the review-gated EEG preprocessing code.

Not a substitute for real-data ICA topomap review, validated hardware timing,
or repeatability on held-out triads.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.preprocessing.artifact_removal import (
    central_crop, prepare_fitting_data, qc_descriptives, _make_epochs,
)
from scripts.run_pd_preprocessing import _read_review


CHANNEL_NAMES = (
    "P3", "C3", "F3", "Fz", "F4", "C4", "P4", "O1", "O2",
    "Fp1", "Fp2", "F7", "F8", "T7", "T8", "P7", "P8", "Cz", "Pz",
)


class TestPdPreprocessing(unittest.TestCase):
    def test_central_crop_and_original_unchanged(self):
        x = np.arange(2 * 19 * 1500, dtype=float).reshape(2, 19, 1500)
        original = x.copy()
        y = central_crop(x, 900)
        self.assertEqual(y.shape, (2, 19, 900))
        np.testing.assert_array_equal(y, x[:, :, 300:1200])
        y[0, 0, 0] = -5
        np.testing.assert_array_equal(x, original)

    def test_fitting_epochwise_filters_equal_lengths_and_reference(self):
        rng = np.random.default_rng(19)
        decision = rng.normal(0, 10e-6, (20, 19, 1500))
        feedback = rng.normal(0, 10e-6, (20, 19, 900))
        ep, info = prepare_fitting_data(decision, feedback, CHANNEL_NAMES, 300)
        self.assertEqual(ep.get_data().shape, (40, 19, 900))
        self.assertEqual(info["fit_segments_included"], 40)
        self.assertAlmostEqual(ep.info["highpass"], 1.0)
        self.assertAlmostEqual(ep.info["lowpass"], 100.0)
        np.testing.assert_allclose(ep.get_data().mean(axis=1), 0, atol=1e-16)
        self.assertEqual(info["epoch_boundary_limitation"], True)

    def test_gross_corrupt_segment_flagged_only_for_ica_fit(self):
        rng = np.random.default_rng(17)
        decision = rng.normal(0, 10e-6, (20, 19, 1500))
        feedback = rng.normal(0, 10e-6, (20, 19, 900))
        decision[0, 0, 750] = 0.01
        ep, info = prepare_fitting_data(decision, feedback, CHANNEL_NAMES, 300)
        self.assertEqual(info["fit_segments_rejected_gross_ptp"], 1)
        self.assertEqual(len(ep), 39)
        self.assertEqual(len(decision), 20)  # Source EEG unchanged

    def test_invalid_review_never_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G01S01_review.json"
            candidate = {"participant_id": "G01S01", "approved": False,
                         "exclude_components": [0], "reviewer_note": "inspected"}
            path.write_text(json.dumps(candidate), encoding="utf8")
            with self.assertRaises(ValueError):
                _read_review(path, "G01S01", 18)
            candidate["approved"] = True
            candidate["exclude_components"] = [18]
            path.write_text(json.dumps(candidate), encoding="utf8")
            with self.assertRaises(ValueError):
                _read_review(path, "G01S01", 18)
            candidate["exclude_components"] = [4, 2]
            path.write_text(json.dumps(candidate), encoding="utf8")
            self.assertEqual(_read_review(path, "G01S01", 18)[0], [2, 4])


    def test_mne_epoch_creation_does_not_mutate_source_eeg(self):
        rng = np.random.default_rng(1729)
        eeg = rng.normal(0.0, 10e-6, (3, 19, 900))
        original = eeg.copy()

        epochs = _make_epochs(eeg, CHANNEL_NAMES, 300.0)

        np.testing.assert_array_equal(eeg, original)
        np.testing.assert_allclose(
            epochs.get_data().mean(axis=1), 0.0, atol=1e-16
        )

    def test_qc_unit_scale_metrics(self):
        data = np.tile(np.array([-20e-6, 20e-6], dtype=float), (2, 19, 1))
        report = qc_descriptives(data)
        self.assertAlmostEqual(report["median_channel_trial_std_uv"], 20)
        self.assertAlmostEqual(report["p95_channel_trial_ptp_uv"], 40)
        self.assertEqual(report["channel_trial_cells_ptp_over_500uv"], 0)


if __name__ == "__main__":
    unittest.main()

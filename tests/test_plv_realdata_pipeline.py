"""Synthetic regression tests for the exploratory ds007822 PLV runner.

These tests do NOT validate device synchronization or physiological calibration.
"""
from __future__ import annotations

import unittest

import numpy as np

from scripts.run_plv_baseline import (
    _within_pattern_partners, compute_baseline,
)
from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import TriadEpochs


class ExploratoryPlvTests(unittest.TestCase):
    def _triad(self):
        rng = np.random.default_rng(22)
        sample_rate = 300.0
        n_times = 900
        n_trials = 9
        times = np.arange(n_times) / sample_rate
        names = ("P3", "Fp1", "C3", "Fp2", "F8", "O1")
        # Existing adapter stores volt values before its provisional extra
        # 1e-6, so 10 in this synthetic example represents 10µV after it.
        raw_adapter_volts = rng.normal(0.0, 10.0, (n_trials, 3, len(names), n_times))
        patterns = ("CCC",) * 3 + ("CDC",) * 3 + ("DDD",) * 3
        return TriadEpochs(
            eeg_volts=raw_adapter_volts,
            sfreq_hz=sample_rate,
            times_s=times,
            trial_ids=tuple(range(1, n_trials + 1)),
            participant_ids=("G01S01", "G01S02", "G01S03"),
            channel_names=names,
            choices=np.ones((n_trials, 3), dtype=np.int8),
            choice_patterns=patterns,
            sidecar_references=("unknown",) * 3,
            source_files=("synthetic",) * 3,
        )

    def test_partner_shuffle_preserves_pattern_and_excludes_same_trial(self):
        patterns = ("CCC",) * 3 + ("CDC",) * 3 + ("DDD",) * 3
        eligible, b, c = _within_pattern_partners(patterns, np.random.default_rng(42))
        np.testing.assert_array_equal(eligible, np.arange(9))
        for i in range(len(patterns)):
            self.assertNotEqual(i, b[i])
            self.assertNotEqual(i, c[i])
            self.assertNotEqual(b[i], c[i])
            self.assertEqual(patterns[i], patterns[b[i]])
            self.assertEqual(patterns[i], patterns[c[i]])

    def test_pipeline_shapes_symmetry_shuffle_and_amplitude_invariance(self):
        triad = self._triad()
        params = dict(band_name="alpha", channel_set="nonfrontal", qc_mode="all", n_shuffles=2, seed=42)
        summary, full, supra, intra, inter, null = compute_baseline(triad, **params)
        self.assertEqual(summary["observed_trial_count"], 9)
        self.assertEqual(full.shape, (9, 3, 3, 3, 3))
        self.assertEqual(supra.shape, (9, 9, 9))
        self.assertEqual(intra.shape, (9, 3))
        self.assertEqual(inter.shape, (9, 3))
        self.assertEqual(null.shape, (2, 3))
        np.testing.assert_allclose(supra, supra.swapaxes(-1, -2), atol=1e-12)
        np.testing.assert_allclose(np.diagonal(supra, axis1=-2, axis2=-1), 1., atol=1e-12)
        self.assertTrue(np.all((supra >= 0) & (supra <= 1)))
        self.assertTrue(np.all((null >= 0) & (null <= 1)))
        # Positive rescaling of ALL sources must not alter phase-only PLV.
        from dataclasses import replace
        more_amplitude = replace(triad, eeg_volts=triad.eeg_volts * 2)
        _, _, supra_scaled, _, _, _ = compute_baseline(more_amplitude, **params)
        np.testing.assert_allclose(supra_scaled, supra, atol=1e-11, rtol=0)


if __name__ == "__main__":
    unittest.main()

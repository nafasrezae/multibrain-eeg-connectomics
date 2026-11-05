"""Synthetic-only regression tests for read-only G01S02 ICA scenario comparison."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.compare_g01s02_ica_scenarios import (
    SCENARIOS, central_crop, choose_trials, psd_and_power, plot_eeg, plot_psd,
)

class ComparisonTests(unittest.TestCase):
    def test_center_crop_preserves_source(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(3, 19, 1500))
        original = x.copy()
        cropped = central_crop(x, 300)
        self.assertEqual(cropped.shape, (3, 19, 900))
        np.testing.assert_array_equal(cropped, x[..., 300:1200])
        cropped[:] = 0
        np.testing.assert_array_equal(x, original)

    def test_choice_depends_only_on_baseline(self):
        x = np.zeros((4, 19, 1500))
        x[2, 0, 700] = 4
        x[0, 0, 700] = 1
        x[1, 0, 700] = 2
        x[3, 0, 700] = 3
        choice = choose_trials(x, 300, 0)
        self.assertEqual(choice["largest_baseline_fp1_ptp"], 2)
        self.assertEqual(choice["median_baseline_fp1_ptp"], 1)

    def test_psd_sine_alpha_dominant(self):
        t = np.arange(900)/300.0
        x = np.broadcast_to(np.sin(2*np.pi*10*t), (4, 19, 900)).copy()*1e-6
        f, psd, bands = psd_and_power(x, 300)
        self.assertEqual(psd.shape, (19, len(f)))
        self.assertGreater(bands["alpha"][0], bands["theta"][0] * 100)
        self.assertTrue(np.isfinite(psd).all())

    def test_scenario_definitions(self):
        self.assertEqual(tuple(SCENARIOS), (
            ("baseline_avg_ref", ()), ("exclude_000", (0,)),
            ("exclude_000_001", (0, 1)), ("exclude_000_005", (0, 5)),
            ("exclude_000_001_005", (0, 1, 5))))

    def test_plotting_uses_matched_trials_and_saves(self):
        with tempfile.TemporaryDirectory() as temp:
            names = ("Fp1", "Fp2", "C3", "Pz", "O1")
            tasks = {}
            conditions = {}
            psds = {}
            rng = np.random.default_rng(5)
            for task in ("pddecision", "pdfeedback"):
                length = 1500 if task == "pddecision" else 900
                tasks[task] = SimpleNamespace(sfreq_hz=300, trial_ids=(1, 2, 3))
                conditions[task] = {}
                psds[task] = {}
                for name, _ in SCENARIOS:
                    data = rng.normal(size=(3, 5, length))*1e-6
                    conditions[task][name] = data
                    psds[task][name] = psd_and_power(data, 300)[:2]
            a = Path(temp)/"time.png"
            b = Path(temp)/"psd.png"
            plot_eeg(conditions, tasks, {"largest_baseline_fp1_ptp": 1}, names,
                     trial_type="largest_baseline_fp1_ptp", dest=a)
            plot_psd(psds, names, b)
            self.assertGreater(a.stat().st_size, 10000)
            self.assertGreater(b.stat().st_size, 10000)

if __name__ == "__main__":
    unittest.main()

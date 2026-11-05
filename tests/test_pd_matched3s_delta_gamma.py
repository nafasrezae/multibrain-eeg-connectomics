"""Synthetic delta/gamma PLV extension tests. NOT real EEG validation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_pd_matched3s_delta_gamma as added
from test_pd_provisional_matched3s_plv import fake_signal


class DeltaGammaTests(unittest.TestCase):
    def test_bands_are_exact_and_existing_unchanged(self):
        self.assertEqual(added.EXTRA_BANDS, {"delta": (1.0, 4.0), "gamma": (30.0, 45.0)})
        self.assertEqual(len(added.ALL_BANDS), 5)
        self.assertEqual(set(added.matched.BANDS), {"theta", "alpha", "beta"})
        self.assertEqual(added.effective_samples(300., 900, (1., 4.)), 300)
        self.assertEqual(added.effective_samples(300., 900, (30., 45.)), 880)
        with self.assertRaises(ValueError):
            added.effective_samples(300., 500, (1., 4.))

    def test_synthetic_calculation_and_input_integrity(self):
        input_data = fake_signal("pdfeedback")
        saved = input_data["eeg_volts"].copy()
        for band, n in (("delta", 300), ("gamma", 880)):
            array, meta = added.calculate_extra(input_data, band=band, channel_set="nonfrontal")
            self.assertEqual(array["full_plv"].shape, (4, 3, 16, 3, 16))
            self.assertEqual(array["supra"].shape, (4, 48, 48))
            self.assertEqual(meta["phase_samples_after_edge_trim"], n)
            self.assertFalse(meta["sample_level_synchronization_verified"])
            self.assertTrue(np.isfinite(array["supra"]).all())
            self.assertTrue(np.all((array["supra"] >= 0) & (array["supra"] <= 1)))
            if band == "delta":
                self.assertIn("1 Hz", meta["delta_caveat"])
            else:
                self.assertIn("muscle", meta["gamma_emg_caveat"])
        np.testing.assert_array_equal(saved, input_data["eeg_volts"])
        with self.assertRaises(ValueError):
            added.calculate_extra(input_data, band="theta", channel_set="nonfrontal")

    def _make_one_group(self, home: Path):
        source = home / "source" / "G01"
        source.mkdir(parents=True)
        (source / "G01_provisional_manifest.json").write_text('{"test":"synthetic"}', encoding="utf-8")
        fake = {task: fake_signal(task) for task in added.TASKS}
        with patch.object(added, "read_group_task", side_effect=lambda src, g, t: (fake[t], {"test":"synthetic"})):
            added.run_group(home / "source", home / "new", "G01", "nonfrontal")
        return fake

    def test_new_group_is_atomic_and_auditable(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            self._make_one_group(home)
            files = list((home / "new" / "G01").glob("*.npz"))
            self.assertEqual(len(files), 4)
            meta = json.loads(files[0].with_suffix(".json").read_text())
            self.assertEqual(meta["matching"]["selected_samples"], 900)
            self.assertIn(meta["band"], {"delta", "gamma"})
            self.assertTrue(meta["phase_filtering_applied_after_matching"])
            self.assertFalse(meta["window_equivalent_in_event_time"])
            rows = added.audit_extras(home / "new", home / "source", "nonfrontal", groups=("G01",), required_trials=4)
            self.assertEqual(len(rows), 4)
            fake = {task: fake_signal(task) for task in added.TASKS}
            with patch.object(added, "read_group_task", side_effect=lambda src, g, t: (fake[t], {"test": "synthetic"})):
                with self.assertRaises(FileExistsError):
                    added.run_group(home / "source", home / "new", "G01", "nonfrontal")

    def test_source_task_mismatch_fails_without_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            src = home / "source" / "G01"
            src.mkdir(parents=True)
            (src / "G01_provisional_manifest.json").write_text("{}")
            fake = {task: fake_signal(task) for task in added.TASKS}
            fake["pdfeedback"]["trial_ids"][0] = 999
            with patch.object(added, "read_group_task", side_effect=lambda s, g, t: (fake[t], {})):
                with self.assertRaisesRegex(ValueError, "trial_ids"):
                    added.run_group(home / "source", home / "new", "G01", "nonfrontal")
            self.assertFalse((home / "new" / "G01").exists())

    def test_audit_rejects_changed_metadata_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            self._make_one_group(home)
            root = home / "new" / "G01"
            jp = root / "G01_pddecision_delta_nonfrontal_matched3s.json"
            meta = json.loads(jp.read_text())
            meta["phase_samples_after_edge_trim"] = 900
            jp.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "metadata"):
                added.audit_extras(home / "new", home / "source", "nonfrontal", groups=("G01",), required_trials=4)
            meta["phase_samples_after_edge_trim"] = 300
            jp.write_text(json.dumps(meta))
            npz = root / "G01_pddecision_delta_nonfrontal_matched3s.npz"
            with npz.open("ab") as file:
                file.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                added.audit_extras(home / "new", home / "source", "nonfrontal", groups=("G01",), required_trials=4)

    def test_five_band_paired_stats_holm10(self):
        rows = []
        for g in added.GROUPS:
            for task in added.TASKS:
                for band in added.ALL_BANDS:
                    step = 0.05 if task == "pdfeedback" else 0
                    value = (int(g[1:]) - 6) * 0.002
                    values = [0.20 + value + step] * 3 + [0.12 + value + step] * 3
                    rows.append(dict(zip(added.COLUMNS, [g, task, band, 40, 16, *values])))
        differences, stats = added.summarize_five(rows)
        self.assertEqual(len(differences), 55)
        self.assertEqual(len(stats), 10)
        self.assertEqual({r["band"] for r in stats}, set(added.ALL_BANDS))
        self.assertTrue(all(s["positive_triads"] == 11 for s in stats))
        self.assertTrue(all(abs(s["mean_feedback_minus_decision"] - .05) < 1e-10 for s in stats))
        self.assertAlmostEqual(stats[0]["holm_adjusted_p_exploratory"], 10 * 2 / 2048)
        with self.assertRaisesRegex(ValueError, "110"):
            added.summarize_five(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            added.summarize_five(rows[:-1] + [rows[0]])

    def test_aggregate_write_once_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            rows = []
            for g in added.GROUPS:
                for task in added.TASKS:
                    for band in added.ALL_BANDS:
                        vals = [0.2] * 6
                        rows.append(dict(zip(added.COLUMNS, [g, task, band, 40, 16, *vals])))
            deltas, stats = added.summarize_five(rows)
            out = added.write_aggregate(home, "nonfrontal", rows, deltas, stats, home / "old")
            self.assertEqual(len(list(csv_rows(out / "descriptive_plv_by_group_task_band.csv"))), 110)
            info = json.loads((out / "overview.json").read_text())
            self.assertEqual(info["networks_new"], 44)
            self.assertEqual(info["networks_reused"], 66)
            self.assertEqual(len(stats), 10)
            with self.assertRaises(FileExistsError):
                added.write_aggregate(home, "nonfrontal", rows, deltas, stats, home / "old")

    def test_cross_branch_detects_mismatched_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            self._make_one_group(home)
            old = home / "old" / "G01"
            old.mkdir(parents=True)
            for task in added.TASKS:
                stem = f"G01_{task}_theta_nonfrontal_matched3s"
                new_stem = f"G01_{task}_delta_nonfrontal_matched3s"
                new_path = home / "new" / "G01" / f"{new_stem}.npz"
                with np.load(new_path, allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
                if task == "pdfeedback":
                    arrays["trial_ids"] = arrays["trial_ids"] + 100
                np.savez_compressed(old / f"{stem}.npz", **arrays)
                meta = json.loads((home / "new" / "G01" / f"{new_stem}.json").read_text())
                (old / f"{stem}.json").write_text(json.dumps(meta))
            with patch.object(added, "GROUPS", ("G01",)):
                with self.assertRaisesRegex(ValueError, "not matched"):
                    added.validate_cross_branch(home / "new", home / "old", home / "source", "nonfrontal")


def csv_rows(path):
    import csv
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


if __name__ == "__main__":
    unittest.main()

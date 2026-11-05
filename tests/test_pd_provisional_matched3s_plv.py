"""Synthetic tests of matched-length PLV contract; not real-device validation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_pd_provisional_matched3s_plv as matched


def fake_signal(task, group="G01", n=4):
    t = 1500 if task == "pddecision" else 900
    rng = np.random.default_rng(47 if task == "pddecision" else 48)
    data = rng.normal(0, .1, (n, 3, 19, t)).astype(np.float64)
    return {
        "eeg_volts": data,
        "sfreq": 300.0,
        "time_axis_s": np.arange(t, dtype=float) / 300,
        "trial_ids": np.arange(1, n + 1),
        "participant_ids": np.array([f"{group}S01", f"{group}S02", f"{group}S03"]),
        "channel_names": np.array(["P3", "C3", "F3", "Fz", "F4", "C4", "P4", "Cz", "Pz",
                                   "Fp1", "Fp2", "T3", "T5", "O1", "O2", "F7", "F8", "T6", "T4"]),
        "choice_patterns": np.array(["CCC"] * n),
    }


def complete_rows():
    output = []
    for group in matched.GROUPS:
        for task in matched.TASKS:
            for band in matched.BANDS:
                step = 0.05 if task == "pdfeedback" else 0
                delta = (int(group[1:]) - 6) * 0.002
                base = [0.2 + step + delta] * 3 + [0.12 + step + delta] * 3
                output.append(dict(zip(matched.COLUMNS, [group, task, band, 40, 16, *base])))
    return output


class MatchedThreeSecondsTests(unittest.TestCase):
    def test_exact_center_crop_and_original_unmodified(self):
        d = fake_signal("pddecision")
        f = fake_signal("pdfeedback")
        original = d["eeg_volts"].copy()
        dc, dm = matched.matched_three_seconds(d, "pddecision")
        fc, fm = matched.matched_three_seconds(f, "pdfeedback")
        self.assertEqual(dm["start_sample_inclusive"], 300)
        self.assertEqual(dm["end_sample_exclusive"], 1200)
        self.assertEqual(fm["start_sample_inclusive"], 0)
        self.assertEqual(dc["eeg_volts"].shape, (4, 3, 19, 900))
        self.assertEqual(fc["eeg_volts"].shape, (4, 3, 19, 900))
        np.testing.assert_array_equal(original, d["eeg_volts"])
        np.testing.assert_array_equal(dc["eeg_volts"], original[..., 300:1200])
        self.assertFalse(np.shares_memory(dc["eeg_volts"], d["eeg_volts"]))

    def test_crop_rejects_bad_length_and_timestamps(self):
        d = fake_signal("pddecision")
        d["eeg_volts"] = d["eeg_volts"][..., :-1]
        with self.assertRaises(ValueError):
            matched.matched_three_seconds(d, "pddecision")
        d = fake_signal("pddecision")
        d["time_axis_s"][8] += 0.5
        with self.assertRaisesRegex(ValueError, "time axis"):
            matched.matched_three_seconds(d, "pddecision")

    def test_exact_signflip_and_bad_n(self):
        self.assertAlmostEqual(matched.exact_paired_signflip([1.0]*11), 2/2048)
        self.assertEqual(matched.exact_paired_signflip([0.0]*11), 1.0)
        with self.assertRaises(ValueError):
            matched.exact_paired_signflip([1.0]*10)

    def test_summarize_11_triads_and_holm(self):
        delta, stats = matched.summarize(complete_rows())
        self.assertEqual(len(delta), 33)
        self.assertEqual(len(stats), 6)
        self.assertTrue(all(x["positive_triads"] == 11 for x in stats))
        self.assertTrue(all(abs(x["mean_feedback_minus_decision"] - .05)<1e-12 for x in stats))
        self.assertTrue(all(x["holm_adjusted_p_exploratory"] <= 1 for x in stats))
        with self.assertRaisesRegex(ValueError, "Requires all 66"):
            matched.summarize(complete_rows()[:-1])

    def test_one_group_real_calculation_and_write_once(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src = base / "src" / "G01"
            src.mkdir(parents=True)
            (src / "G01_provisional_manifest.json").write_text('{"test":"synthetic"}')
            source = {task: fake_signal(task) for task in matched.TASKS}
            with patch.object(matched, "read_group_task", side_effect=lambda root, group, task: (source[task], {"status": "synthetic"})):
                matched.run_group(base / "src", base / "out", "G01", "nonfrontal")
            files = list((base / "out" / "G01").glob("*.npz"))
            self.assertEqual(len(files), 6)
            with np.load(files[0], allow_pickle=False) as z:
                self.assertEqual(z["supra"].shape, (4, 48, 48))
                self.assertTrue(np.allclose(z["supra"], np.swapaxes(z["supra"], -1, -2)))
            meta = json.loads(files[0].with_suffix(".json").read_text())
            self.assertEqual(meta["matching"]["selected_samples"], 900)
            self.assertFalse(meta["window_equivalent_in_event_time"])
            with self.assertRaises(FileExistsError):
                matched.run_group(base / "src", base / "out", "G01", "nonfrontal")
            with self.assertRaisesRegex(ValueError, "Invalid matched3s metadata"):
                matched.audit_all(base / "out", "nonfrontal")

    def test_fail_atomically_on_invalid_source(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src = base / "src" / "G01"
            src.mkdir(parents=True)
            (src / "G01_provisional_manifest.json").write_text('{}')
            d = fake_signal("pddecision")
            f = fake_signal("pdfeedback")
            f["trial_ids"] += 1
            srcmap = {"pddecision": d, "pdfeedback": f}
            with patch.object(matched, "read_group_task", side_effect=lambda root, group, task: (srcmap[task], {"status": "synthetic"})):
                with self.assertRaisesRegex(ValueError, "trial_ids"):
                    matched.run_group(base / "src", base / "out", "G01", "nonfrontal")
            self.assertFalse((base / "out/G01").exists())

    def test_summary_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            records = complete_rows()
            deltas, stats = matched.summarize(records)
            destination = matched.write_summary(base, "nonfrontal", records, deltas, stats)
            self.assertTrue((destination / "triad_paired_deltas.csv").exists())
            with self.assertRaises(FileExistsError):
                matched.write_summary(base, "nonfrontal", records, deltas, stats)


if __name__ == "__main__":
    unittest.main()

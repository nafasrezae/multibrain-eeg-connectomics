"""Fail-closed synthetic tests for independent EEG/BIDS/Transformer provenance audit."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import audit_pd_transformer_final_provenance as audit
import run_pd_five_band_transformer as tr
from multibrain_eeg_connectomics.models.frequency_tokens import plv_to_tokens
from run_pd_provisional_matched3s_plv import matched_three_seconds
from run_pd_provisional_plv import calculate_plv
from run_pd_matched3s_delta_gamma import calculate_extra
import test_pd_five_band_transformer as test_transformer


class FinalAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ids = (1, 2, 3, 4)
        self.patterns = ("CCC", "CDD", "DCC", "DDD")
        self.sample = tr.GroupTrials("G01", "pddecision", self.ids, self.patterns,
                                     np.zeros((4, 5, 102), dtype=np.float32),
                                     np.asarray([1, 0, 1, 0]), {})

    def _write_events(self, altered: tuple[str, str, int] | None = None):
        for task in ("pddecision", "pdfeedback"):
            for slot_idx, slot in enumerate(("S01", "S02", "S03")):
                person = f"G01{slot}"
                path = (self.root / "dataset" / f"sub-{person}" / "eeg" /
                        f"sub-{person}_task-{task}_events.tsv")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=("trial", "choice", "onset",
                                        "group", "subject", "trial_type"), delimiter="\t")
                    writer.writeheader()
                    for i, pattern in enumerate(self.patterns):
                        code = 1 if pattern[slot_idx] == "C" else 2
                        if altered == (task, slot, i):
                            code = 3 - code
                        writer.writerow({"trial": self.ids[i], "choice": code,
                                         "onset": 10 * i + (1 if task == "pdfeedback" else 0),
                                         "group": "G01", "subject": slot,
                                         "trial_type": "decision" if task == "pddecision" else "feedback"})

    def _fake_eeg(self, task):
        n = 1500 if task == "pddecision" else 900
        return ({"trial_ids": np.asarray(self.ids),
                 "participant_ids": np.asarray(["G01S01", "G01S02", "G01S03"]),
                 "channel_names": np.asarray(["Fp1", "Fp2", "F8"] + [f"E{i}" for i in range(16)]),
                 "choice_patterns": np.asarray(self.patterns),
                 "eeg_volts": np.zeros((4, 3, 19, n), dtype=np.float64),
                 "time_axis_s": np.arange(n)/300, "sfreq": 300.0},
                {"tasks": {"pddecision": {"input_source_files": ["a.set","b.set","c.set"]}}})

    def test_bids_event_independent_alignment_success(self):
        self._write_events()
        with patch.object(audit, "read_group_task", side_effect=lambda _, __, task: self._fake_eeg(task)):
            trials, report = audit.verify_bids_group(self.root/"dataset", "G01", self.sample, self.root)
        self.assertEqual(len(trials), 4)
        self.assertEqual([r["label_majority_C"] for r in trials], [1,0,1,0])
        self.assertEqual(trials[0]["decision_start_sample"], 300)
        self.assertFalse(report["pre_choice_decoding_established"])
        self.assertFalse(report["sample_level_cross_device_synchrony_established"])

    def test_bids_changed_original_label_fails(self):
        self._write_events(altered=("pddecision", "S01", 0))
        with patch.object(audit, "read_group_task", side_effect=lambda _, __, task: self._fake_eeg(task)):
            with self.assertRaisesRegex(ValueError, "LABEL/CHOICE MISMATCH"):
                audit.verify_bids_group(self.root/"dataset", "G01", self.sample, self.root)

    def test_bids_onset_disagreement_fails(self):
        self._write_events()
        path = self.root/"dataset/sub-G01S02/eeg/sub-G01S02_task-pddecision_events.tsv"
        text = path.read_text().replace("\t0\tG01\tS02", "\t2\tG01\tS02", 1)
        path.write_text(text)
        with patch.object(audit, "read_group_task", side_effect=lambda _, __, task: self._fake_eeg(task)):
            with self.assertRaisesRegex(ValueError, "onset differs"):
                audit.verify_bids_group(self.root/"dataset", "G01", self.sample, self.root)

    def test_bids_bad_trial_id_fails(self):
        self._write_events()
        path = self.root/"dataset/sub-G01S01/eeg/sub-G01S01_task-pddecision_events.tsv"
        content = path.read_text().replace("\n1\t", "\n99\t", 1)
        path.write_text(content)
        with self.assertRaisesRegex(ValueError, "trial/identity"):
            audit.read_bids_events(path, "G01", "S01", "pddecision", self.ids)

    def test_bids_absent_fails_closed(self):
        with patch.object(audit, "read_group_task", side_effect=lambda _, __, task: self._fake_eeg(task)):
            with self.assertRaises(FileNotFoundError):
                audit.verify_bids_group(self.root/"dataset", "G01", self.sample, self.root)

    def test_deterministic_spread_trial_indices(self):
        np.testing.assert_array_equal(audit.pick_trials(40, 3), [0,20,39])
        np.testing.assert_array_equal(audit.pick_trials(40, 40), np.arange(40))
        with self.assertRaises(ValueError):
            audit.pick_trials(40, 41)

    def test_eeg_to_five_band_plv_and_tokens_recomputed(self):
        rng = np.random.default_rng(2026)
        data, _ = self._fake_eeg("pddecision")
        data["eeg_volts"] = rng.normal(size=(4,3,19,1500)).astype(np.float64)
        cropped, _ = matched_three_seconds(data, "pddecision")
        old_root, new_root = self.root/"old", self.root/"new"
        mats = []
        for band in audit.BANDS:
            calc, _ = (calculate_extra(cropped, band=band, channel_set="nonfrontal")
                       if band in ("delta", "gamma") else
                       calculate_plv(cropped, band=band, channel_set="nonfrontal"))
            root = new_root if band in ("delta", "gamma") else old_root
            path = root/"G01"/f"G01_pddecision_{band}_nonfrontal_matched3s.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **calc)
            mats.append(calc["supra"])
        tokens = plv_to_tokens(np.stack(mats, axis=1))
        sample = tr.GroupTrials("G01", "pddecision", self.ids, self.patterns, tokens,
                                self.sample.labels, {})
        with patch.object(audit, "read_group_task", return_value=(data, {})):
            result = audit.verify_plv_from_saved_eeg(self.root, old_root, new_root,
                                                      "G01", sample, 2)
        self.assertEqual(len(result), 5)
        self.assertEqual(result[0]["recomputed_trial_count"], 2)
        self.assertLess(max(x["max_abs_token_difference"] for x in result), 1e-5)
        path = old_root/"G01/G01_pddecision_theta_nonfrontal_matched3s.npz"
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["supra"][0, 0, 1] += 0.12
        np.savez_compressed(path, **arrays)
        with patch.object(audit, "read_group_task", return_value=(data, {})):
            with self.assertRaisesRegex(ValueError, "EEG->PLV mismatch"):
                audit.verify_plv_from_saved_eeg(self.root, old_root, new_root,
                                                  "G01", sample, 2)

    def test_checkpoint_prediction_replay_and_normalizer(self):
        import torch
        torch.set_num_threads(2)
        samples = test_transformer.GroupTransformerTests.make_fixture(self.root)
        output = self.root/"training"
        tr.run_fold(samples=samples, heldout="G01", output_root=output,
                    models=("transformer",), views=("full",), seed=123,
                    epochs=2, patience=2, batch_size=16, learning_rate=.002)
        result = audit.replay_saved_predictions(original_root=output, samples=samples,
                                  views=("full",), heldout_groups=("G01",))
        self.assertEqual(len(result), 1)
        self.assertLess(result[0]["max_abs_prediction_difference"], 1e-5)
        path = output/"heldout_G01/normalizer_full.npz"
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["mean"] += 1
        np.savez_compressed(path, **arrays)
        with self.assertRaisesRegex(ValueError, "normalization mismatch"):
            audit.replay_saved_predictions(original_root=output, samples=samples,
                                      views=("full",), heldout_groups=("G01",))

    def test_immutable_report_and_resume_checks(self):
        folder = self.root/"output"/"aggregate"
        rows = [{name: "" for name in audit.TRIAL_FIELDS}]
        configs = {"task": "pddecision", "recompute_trials_per_group": 2}
        hashes = {"files": {"original": "abc"}}
        audit.write_report(folder=folder, trial_rows=rows, plv_rows=[], replay_rows=[],
                           summary={"configuration": configs}, source_hashes=hashes)
        audit.verify_report(folder, hashes, configs)
        with self.assertRaises(FileExistsError):
            audit.write_report(folder=folder, trial_rows=rows, plv_rows=[], replay_rows=[],
                               summary={"configuration": configs}, source_hashes=hashes)
        with self.assertRaisesRegex(ValueError, "config/source mismatch"):
            audit.verify_report(folder, {"wrong": 1}, configs)
        with (folder/"trial_evidence.csv").open("a") as f:
            f.write("tamper")
        with self.assertRaisesRegex(ValueError, "tampered"):
            audit.verify_report(folder, hashes, configs)


if __name__ == "__main__":
    unittest.main()

"""Synthetic contract/integrity tests; NEVER claims scientific EEG validity."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import run_pd_provisional_ica as clean
from scripts import run_pd_provisional_plv as plv
from multibrain_eeg_connectomics.preprocessing.provisional_contract import POLICY, STATUS, sha256_file

NAMES = ("P3", "C3", "F3", "Fz", "F4", "C4", "P4", "Cz", "Pz",
         "Fp1", "Fp2", "T3", "T5", "O1", "O2", "F7", "F8", "T6", "T4")


class DummyIca:
    ch_names = list(NAMES)
    n_components_ = 18


def report_template(*, p_eye=0.98, predicted="eye blink", candidates=(0,)):
    components = []
    for i in range(18):
        components.append({
            "component": i,
            "predicted_label": predicted if i == 0 else "brain",
            "class_probabilities": {"eye blink": p_eye if i == 0 else 0.02},
        })
    return {
        "iclabel": {"components": components, "suggested_exclude_components": list(candidates)},
        "ica": {
            "method": "picard-extended-infomax", "ica_iterations": 50,
            "max_iter": 1000,
            "hit_iteration_limit_needs_manual_stability_check": False,
        },
    }


def fake_triad(group, task, n=4):
    rng = np.random.default_rng(42 if task == "pddecision" else 43)
    t = 1500 if task == "pddecision" else 900
    eeg = rng.normal(size=(n, 3, 19, t)) * 1e-2  # existing adapter values, fake only
    return SimpleNamespace(
        eeg_volts=eeg, sfreq_hz=300.0,
        times_s=np.arange(t) / 300.0,
        trial_ids=tuple(range(1, n+1)),
        participant_ids=tuple(f"{group}S0{i}" for i in (1, 2, 3)),
        channel_names=NAMES, choice_patterns=("CCC", "CDC", "DDC", "DDD")[:n],
        source_files=tuple(f"source-{i}-{task}" for i in range(3)),
        sidecar_references=("mastoid",) * 3,
    )


def fake_clean_task(x, names, sfreq, ica, exclude):
    assert tuple(names) == NAMES
    return x - x.mean(axis=1, keepdims=True)


class ProvisionalPipelineTests(unittest.TestCase):
    def test_select_eye0_only_if_both_threshold_and_candidate(self):
        self.assertEqual(clean.select_components(report_template())[0], [0])
        self.assertEqual(clean.select_components(report_template(p_eye=.949))[0], [])
        self.assertEqual(clean.select_components(report_template(predicted="muscle artifact"))[0], [])
        self.assertEqual(clean.select_components(report_template(candidates=(1,)))[0], [])

    def test_select_rejects_duplicate_and_component_order(self):
        r = report_template(candidates=(0, 0))
        with self.assertRaises(ValueError):
            clean.select_components(r)
        r = report_template()
        r["iclabel"]["components"][3]["component"] = 2
        with self.assertRaises(ValueError):
            clean.select_components(r)

    def test_validation_prevents_fake_approved_or_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            person = "G01S01"
            model = root / f"{person}-ica.fif"
            model.write_bytes(b"dummy ICA")
            sha = sha256_file(model)
            report = report_template()
            report.update({"participant_id": person, "channel_names": list(NAMES),
                           "sampling_rate_hz": 300., "ica_file_sha256": sha})
            (root / f"{person}_ICA_report.json").write_text(json.dumps(report))
            review_path = root / f"{person}_review.json"
            review = {"participant_id": person, "ica_file_sha256": sha, "approved": False}
            review_path.write_text(json.dumps(review))
            with patch("mne.preprocessing.read_ica", return_value=DummyIca()):
                result = clean.validate_person(root, person, NAMES, 300.)
                self.assertEqual(result[1], [0])
                review["approved"] = True
                review_path.write_text(json.dumps(review))
                with self.assertRaisesRegex(ValueError, "approved|status"):
                    clean.validate_person(root, person, NAMES, 300.)
                review["approved"] = False
                review["ica_file_sha256"] = "bad"
                review_path.write_text(json.dumps(review))
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    clean.validate_person(root, person, NAMES, 300.)

    def test_validation_prevents_nonconverged_ica(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            person = "G01S01"
            model = root / f"{person}-ica.fif"
            model.write_bytes(b"dummy")
            sha = sha256_file(model)
            report = report_template()
            report.update({"participant_id": person, "channel_names": list(NAMES),
                           "sampling_rate_hz": 300., "ica_file_sha256": sha})
            report["ica"]["hit_iteration_limit_needs_manual_stability_check"] = True
            (root / f"{person}_ICA_report.json").write_text(json.dumps(report))
            (root / f"{person}_review.json").write_text(json.dumps({
                "participant_id": person, "ica_file_sha256": sha, "approved": False,
            }))
            with self.assertRaisesRegex(ValueError, "iteration-limit"):
                clean.validate_person(root, person, NAMES, 300.)

    def test_preserves_source_and_empty_exclusion_reference(self):
        triad = fake_triad("G01", "pdfeedback")
        before = triad.eeg_volts.copy()
        decisions = {person: (DummyIca(), [] if i else [0], {})
                     for i, person in enumerate(triad.participant_ids)}
        with patch.object(clean, "clean_task", side_effect=fake_clean_task):
            derived, metrics = clean.make_task_derivative(triad, decisions)
        np.testing.assert_array_equal(triad.eeg_volts, before)
        self.assertEqual(derived.shape, before.shape)
        np.testing.assert_allclose(derived.mean(axis=2), 0, atol=1e-16)
        self.assertEqual(len(metrics), 3)

    def test_write_two_tasks_atomic_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_rows = {}
            for i in (1, 2, 3):
                person = f"G01S0{i}"
                fake_rows[person] = (DummyIca(), [0] if i == 1 else [], {
                    "participant_id": person, "model_sha256": f"fake{i}",
                    "excluded_components_provisional": [0] if i == 1 else [],
                })
            def loader(root, group, task):
                return fake_triad(group, task)
            def validator(root, person, channels, sfreq):
                return fake_rows[person]
            out = root / "derivatives"
            with (patch.object(clean, "load_triad", side_effect=loader),
                  patch.object(clean, "validate_person", side_effect=validator),
                  patch.object(clean, "clean_task", side_effect=fake_clean_task)):
                clean.process_group(root / "fake", root / "model", out, "G01", dry_run=True)
                self.assertFalse(out.exists())
                clean.process_group(root / "fake", root / "model", out, "G01")
            self.assertEqual(len(list((out / "G01").glob("*.npz"))), 2)
            manifest = json.loads((out / "G01/G01_provisional_manifest.json").read_text())
            self.assertEqual(manifest["status"], STATUS)
            self.assertEqual(manifest["policy"], POLICY)
            self.assertEqual(len(manifest["people"]), 3)
            with self.assertRaises(FileExistsError):
                clean.process_group(root / "fake", root / "model", out, "G01")

    def test_atomic_fail_does_not_publish_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_rows = {f"G01S0{i}": (DummyIca(), [], {"participant_id": f"G01S0{i}", "excluded_components_provisional": []})
                         for i in (1, 2, 3)}
            with (patch.object(clean, "load_triad", side_effect=lambda root, group, task: fake_triad(group, task)),
                  patch.object(clean, "validate_person", side_effect=lambda root, person, channels, sfreq: fake_rows[person]),
                  patch.object(clean, "clean_task", side_effect=RuntimeError("fail"))):
                with self.assertRaisesRegex(RuntimeError, "fail"):
                    clean.process_group(root, root, root / "out", "G01")
            self.assertFalse((root / "out/G01").exists())

    def test_plv_uses_saved_eeg_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_rows = {f"G01S0{i}": (DummyIca(), [0], {"participant_id": f"G01S0{i}", "excluded_components_provisional": [0]})
                         for i in (1, 2, 3)}
            with (patch.object(clean, "load_triad", side_effect=lambda root, group, task: fake_triad(group, task)),
                  patch.object(clean, "validate_person", side_effect=lambda root, person, channels, sfreq: fake_rows[person]),
                  patch.object(clean, "clean_task", side_effect=fake_clean_task)):
                clean.process_group(root, root, root / "deriv", "G01")
            data, manifest = plv.read_group_task(root / "deriv", "G01", "pdfeedback")
            self.assertEqual(data["eeg_volts"].shape, (4, 3, 19, 900))
            self.assertEqual(manifest["status"], STATUS)
            arrays, summary = plv.calculate_plv(data, band="theta", channel_set="nonfrontal")
            self.assertEqual(arrays["supra"].shape, (4, 48, 48))
            self.assertEqual(arrays["mean_inter_per_trial"].shape, (4, 3))
            self.assertTrue(np.allclose(arrays["supra"], arrays["supra"].swapaxes(-1,-2), atol=1e-10))
            self.assertFalse(summary["statistical_inference_performed"])
            self.assertFalse(summary["sample_level_synchronization_verified"])
            # A modified derivative must not silently enter the PLV workflow.
            npz = root / "deriv/G01/G01_pdfeedback_ica_provisional.npz"
            with npz.open("ab") as f:
                f.write(b"mutation")
            with self.assertRaisesRegex(ValueError, "changed"):
                plv.read_group_task(root / "deriv", "G01", "pdfeedback")

    def test_plv_generates_six_networks_from_cleaned_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_rows = {f"G01S0{i}": (DummyIca(), [0], {"participant_id": f"G01S0{i}", "excluded_components_provisional": [0]})
                         for i in (1, 2, 3)}
            with (patch.object(clean, "load_triad", side_effect=lambda root, group, task: fake_triad(group, task)),
                  patch.object(clean, "validate_person", side_effect=lambda root, person, channels, sfreq: fake_rows[person]),
                  patch.object(clean, "clean_task", side_effect=fake_clean_task)):
                clean.process_group(root, root, root / "deriv", "G01")
            self.assertEqual(plv.process_group(root / "deriv", root / "plv", "G01"), 6)
            output = root / "plv/G01"
            self.assertEqual(len(list(output.glob("*.npz"))), 6)
            self.assertEqual(len(list(output.glob("*.json"))), 6)
            with self.assertRaises(FileExistsError):
                plv.process_group(root / "deriv", root / "plv", "G01")


if __name__ == "__main__":
    unittest.main()

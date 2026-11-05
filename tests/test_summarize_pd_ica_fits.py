"""Synthetic regression checks for the read-only 33-person ICA fit audit."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_pd_ica_fits.py"
spec = importlib.util.spec_from_file_location("summarize_pd_ica_fits", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(root: Path, group: str = "G01", *, n_candidates: int = 2) -> Path:
    folder = root / group
    folder.mkdir(parents=True, exist_ok=True)
    for i in (1, 2, 3):
        person = f"{group}S0{i}"
        model = folder / f"{person}-ica.fif"
        model.write_bytes(b"fictional synthetic model" + person.encode())
        sha = hashlib.sha256(model.read_bytes()).hexdigest()
        candidates = list(range(n_candidates))
        items = []
        for ic in range(18):
            p = {cls: 0.0 for cls in module.CLASSES}
            if ic in candidates:
                p["eye blink"] = 0.91
                p["brain"] = 0.09
            else:
                p["brain"] = 0.95
                p["other"] = 0.05
            items.append({"component": ic,
                          "predicted_label": "eye blink" if ic in candidates else "brain",
                          "class_probabilities": p,
                          "suggested_exclusion": ic in candidates})
        report = {
            "group": group, "participant_id": person,
            "ica_file_sha256": sha,
            "input_decision_trial_count": 40,
            "input_feedback_trial_count": 40,
            "channel_names": [f"c{x}" for x in range(19)],
            "ica": {"method": "picard-extended-infomax", "mne_method": "picard",
                    "fit_params": {"ortho": False, "extended": True},
                    "number_of_ica_components": 18,
                    "ica_iterations": 70, "max_iter": 1000,
                    "hit_iteration_limit_needs_manual_stability_check": False},
            "fit": {"fit_segments_total": 80,
                    "fit_segments_included": 78,
                    "fit_segments_rejected_gross_ptp": 2},
            "iclabel": {"threshold": 0.8, "suggestions_automatically_applied": False,
                        "suggested_exclude_components": candidates,
                        "components": items},
        }
        review = {"participant_id": person, "ica_file_sha256": sha,
                  "approved": False, "exclude_components": candidates}
        (folder / f"{person}_ICA_report.json").write_text(json.dumps(report))
        (folder / f"{person}_review.json").write_text(json.dumps(review))
    return folder


class IcaAuditTests(unittest.TestCase):
    def test_success_counts_and_no_change_to_models_or_reviews(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            before = {x.name: x.read_bytes() for x in folder.iterdir()}
            people, comps, summary = module.audit(root, groups=("G01",))
            self.assertEqual(len(people), 3)
            self.assertEqual(len(comps), 54)
            self.assertEqual(summary["n_candidate_components"], 6)
            self.assertEqual(summary["candidate_predicted_classes"], {"eye blink": 6})
            self.assertEqual(before, {x.name: x.read_bytes() for x in folder.iterdir()})

    def test_missing_model_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            (folder / "G01S02-ica.fif").unlink()
            with self.assertRaises(FileNotFoundError):
                module.audit(root, groups=("G01",))

    def test_modified_model_fails_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            (folder / "G01S01-ica.fif").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                module.audit(root, groups=("G01",))

    def test_manual_approval_blocks_fit_stage_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            path = folder / "G01S01_review.json"
            review = json.loads(path.read_text())
            review["approved"] = True
            path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "approved"):
                module.audit(root, groups=("G01",))

    def test_inconsistent_candidate_flags_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            path = folder / "G01S01_ICA_report.json"
            report = json.loads(path.read_text())
            report["iclabel"]["components"][0]["suggested_exclusion"] = False
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "inconsistent suggested exclusion"):
                module.audit(root, groups=("G01",))

    def test_full_dataset_required_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            with self.assertRaises(FileNotFoundError):
                module.audit(root)


if __name__ == "__main__":
    unittest.main()

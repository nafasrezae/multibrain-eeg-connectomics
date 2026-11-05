"""Synthetic contracts for read-only ICA candidate review packet generation."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_ica_review_dossiers import build, collect


class DossierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.qa = base / "post"
        self.fit = base / "audit"
        self.models = base / "models"
        self.preview = base / "preview"
        self.out = base / "dossiers"
        self.qa.mkdir()
        self.fit.mkdir()
        rows = []
        comps = []
        for i in range(33):
            group = f"G{i//3+1:02d}"
            person = f"{group}S0{i%3+1}"
            tier = "A_review_first" if i < 10 else ("B_review_next" if i < 21 else "C_routine_review")
            n = 6 if i == 0 else (5 if i < 10 else (2 if i < 21 else 1))
            # 6 + 9*5 + 11*2 + 12*1 = 85.
            rows.append({
                "group": group, "person": person, "review_tier": tier,
                "n_candidate_ics": n, "candidate_ics": ";".join(map(str,range(n))),
                **{f"{t}_median_{b}_ratio": "0.5" for t in ("decision", "feedback")
                   for b in ("theta", "alpha", "beta")},
            })
            directory = self.models / group
            directory.mkdir(parents=True, exist_ok=True)
            model = directory / f"{person}-ica.fif"
            model.write_bytes(f"fake ICA model bytes - {person}".encode())
            sha = hashlib.sha256(model.read_bytes()).hexdigest()
            (directory / f"{person}_ICA_report.json").write_text(json.dumps({
                "participant_id": person, "ica_file_sha256": sha,
                "iclabel": {"suggested_exclude_components": list(range(n))},
            }))
            (directory / f"{person}_review.json").write_text(json.dumps({
                "participant_id": person, "ica_file_sha256": sha, "approved": False,
            }))
            (directory / f"{person}_ICA_topographies_1.png").write_bytes(b"PNG placeholder")
            for task in ("pddecision", "pdfeedback"):
                q = self.preview / group / "preview"
                q.mkdir(parents=True, exist_ok=True)
                for kind in ("channel_metrics", "psd"):
                    (q / f"{person}_{task}_{kind}.png").write_bytes(b"PNG placeholder")
            for ic in range(18):
                comps.append({
                    "group": group, "person": person, "component": str(ic),
                    "candidate_for_review": "1" if ic < n else "0",
                    "predicted_label": "eye blink" if ic < n else "brain",
                    "p_eye": "0.95" if ic < n else "0.01",
                    "p_muscle": "0.02", "p_brain": "0.02" if ic < n else "0.95",
                    "p_channel_noise": "0.01", "p_other": "0.00",
                })
        self._write_csv(self.qa / "participant_review_queue.csv", rows)
        self._write_csv(self.fit / "components.csv", comps)
        (self.qa / "overview.json").write_text(json.dumps({
            "status": "DESCRIPTIVE_UNAPPROVED_ICA_PREVIEW_REVIEW_ONLY",
            "n_participants": 33, "n_ica_candidates_not_removed": 85,
        }))
        (self.fit / "overview.json").write_text(json.dumps({
            "status": "FIT_STAGE_QA_ONLY_NO_COMPONENT_REMOVAL",
            "n_participants": 33, "n_components": 594,
            "n_candidate_components": 85,
        }))

    @staticmethod
    def _write_csv(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _run(self, tier="A"):
        return build(self.qa, self.fit, self.models, self.preview, self.out, tier=tier)

    def test_priority_a_packet_is_readonly_and_linked(self):
        original = (self.models / "G01" / "G01S01_review.json").read_bytes()
        result = self._run()
        self.assertEqual(result["n_people"], 10)
        self.assertEqual(result["n_candidate_rows"], 51)
        self.assertEqual(len(list(self.out.glob("G*.html"))), 10)
        page = (self.out / "G01S01.html").read_text()
        self.assertIn("ICA_topographies_1.png", page)
        self.assertIn("pddecision_psd.png", page)
        self.assertIn("IC000", page)
        self.assertEqual((self.models / "G01" / "G01S01_review.json").read_bytes(), original)
        with (self.out / "candidate_review_worksheet.csv").open(newline="") as f:
            cells = list(csv.DictReader(f))
        self.assertEqual(len(cells), 51)
        self.assertTrue(all(c["human_decision_retain_exclude_uncertain"] == "" for c in cells))

    def test_all_creates_85_candidates_and_33_pages(self):
        result = self._run(tier="all")
        self.assertEqual(result["n_people"], 33)
        self.assertEqual(result["n_candidate_rows"], 85)
        self.assertEqual(len(list(self.out.glob("G*.html"))), 33)

    def test_missing_qa_image_fails_without_partial_directory(self):
        (self.preview / "G01" / "preview" / "G01S01_pdfeedback_psd.png").unlink()
        with self.assertRaises(FileNotFoundError):
            self._run()
        self.assertFalse(self.out.exists())

    def test_model_hash_mismatch_fails_without_output(self):
        (self.models / "G02" / "G02S01-ica.fif").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self._run()
        self.assertFalse(self.out.exists())

    def test_approved_review_fails(self):
        path = self.models / "G11" / "G11S03_review.json"
        data = json.loads(path.read_text())
        data["approved"] = True
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self._run()
        self.assertFalse(self.out.exists())

    def test_never_overwrites_existing_packet(self):
        self._run()
        with self.assertRaises(FileExistsError):
            self._run()

    def test_incomplete_queue_fails(self):
        path = self.qa / "participant_review_queue.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self._write_csv(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self._run()


if __name__ == "__main__":
    unittest.main()

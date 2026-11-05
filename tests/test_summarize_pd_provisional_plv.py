"""Complete-matrix fail-closed checks on synthetic 66-network summaries."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.summarize_pd_provisional_plv import audit, save_summary, PLV_STATUS, POLICY


def fixture(root: Path) -> None:
    count, nch = 2, 16
    full = np.ones((count, 3, nch, 3, nch), dtype=float) * 0.5
    supra = full.reshape(count, 3*nch, 3*nch)
    for i in range(3*nch):
        supra[:, i, i] = 1.0
    intra = np.ones((count, 3), dtype=float) * 0.5
    inter = np.ones((count, 3), dtype=float) * 0.5
    for n in range(1, 12):
        group = f"G{n:02d}"
        folder = root / group
        folder.mkdir(parents=True)
        for task in ("pddecision", "pdfeedback"):
            for band in ("theta", "alpha", "beta"):
                stem = f"{group}_{task}_{band}_nonfrontal_provisional"
                meta = {
                    "status": PLV_STATUS, "group": group,
                    "task": task, "band": band, "channel_set": "nonfrontal",
                    "n_channels_per_brain": 16,
                    "provisional_ica_policy": POLICY,
                    "provisional_ica_manifest_sha256": "a" * 64,
                    "sample_level_synchronization_verified": False,
                    "statistical_inference_performed": False,
                    "trial_count": count,
                    "mean_intra_plv_by_person": [0.5]*3,
                    "mean_inter_plv_by_pair": [0.5]*3,
                }
                (folder / f"{stem}.json").write_text(json.dumps(meta))
                np.savez_compressed(
                    folder / f"{stem}.npz",
                    full_plv=full, supra=supra,
                    mean_intra_per_trial=intra,
                    mean_inter_per_trial=inter,
                    trial_ids=np.arange(1,count+1),
                    participant_ids=np.array([f"{group}S01", f"{group}S02", f"{group}S03"]),
                    channel_names=np.array([f"X{i}" for i in range(nch)]),
                    choice_patterns=np.array(["CCC", "CDC"]),
                )


class SummaryTests(unittest.TestCase):
    def test_complete_66_validation_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / "network")
            rows = audit(root / "network", channel_set="nonfrontal")
            self.assertEqual(len(rows), 66)
            target = root / "summary"
            save_summary(rows, target, channel_set="nonfrontal")
            self.assertEqual(len((target / "descriptive_plv_by_group_task_band.csv").read_text().splitlines()), 67)
            with self.assertRaises(FileExistsError):
                save_summary(rows, target, channel_set="nonfrontal")

    def test_missing_network_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            (root / "G07/G07_pdfeedback_beta_nonfrontal_provisional.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                audit(root, channel_set="nonfrontal")

    def test_wrong_stored_intra_means_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            path = root / "G11/G11_pdfeedback_beta_nonfrontal_provisional.json"
            meta = json.loads(path.read_text())
            meta["mean_intra_plv_by_person"][0] = 0.12
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "means disagree"):
                audit(root, channel_set="nonfrontal")


if __name__ == "__main__":
    unittest.main()

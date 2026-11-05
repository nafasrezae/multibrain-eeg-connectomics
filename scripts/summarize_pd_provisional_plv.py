#!/usr/bin/env python3
"""Fail-closed descriptive audit of all 66 UNREVIEWED provisional PLV networks."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.preprocessing.provisional_contract import POLICY, TASKS
BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
PLV_STATUS = "EXPLORATORY_PLV_FROM_PROVISIONAL_UNREVIEWED_ICA"

COLS = ("group", "task", "band", "trial_count", "channels_per_brain",
        "intra_s01", "intra_s02", "intra_s03", "inter_s01_s02", "inter_s01_s03", "inter_s02_s03")


def audit(input_root: Path, *, channel_set: str) -> list[dict]:
    """Validate presence, shape and provenance of the entire 11x2x3 matrix."""
    if channel_set not in {"nonfrontal", "all"}:
        raise ValueError("Invalid channel_set")
    expected_nch = 16 if channel_set == "nonfrontal" else 19
    rows = []
    for n in range(1, 12):
        group = f"G{n:02d}"
        group_manifest = None
        cross_task_trials = {}
        for task in TASKS:
            for band in BANDS:
                stem = f"{group}_{task}_{band}_{channel_set}_provisional"
                meta_path = input_root / group / f"{stem}.json"
                npz_path = input_root / group / f"{stem}.npz"
                if not meta_path.is_file() or not npz_path.is_file():
                    raise FileNotFoundError(f"Missing PLV derivative {stem}")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta.get("status") != PLV_STATUS or meta.get("group") != group
                        or meta.get("task") != task or meta.get("band") != band
                        or meta.get("channel_set") != channel_set
                        or meta.get("n_channels_per_brain") != expected_nch
                        or meta.get("provisional_ica_policy") != POLICY
                        or meta.get("sample_level_synchronization_verified") is not False
                        or meta.get("statistical_inference_performed") is not False):
                    raise ValueError(f"Invalid metadata/status in {stem}")
                sha = meta.get("provisional_ica_manifest_sha256")
                if not isinstance(sha, str) or len(sha) != 64:
                    raise ValueError(f"Missing ICA manifest hash for {stem}")
                if group_manifest is None:
                    group_manifest = sha
                elif group_manifest != sha:
                    raise ValueError(f"Different ICA input manifest within {group}")
                a = meta.get("mean_intra_plv_by_person")
                b = meta.get("mean_inter_plv_by_pair")
                if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 3):
                    raise ValueError(f"Incorrect PLV means in {stem}")
                nums = np.array(a + b, dtype=np.float64)
                if not np.isfinite(nums).all() or np.any(nums < 0) or np.any(nums > 1):
                    raise ValueError(f"Out-of-range means in {stem}")
                with np.load(npz_path, allow_pickle=False) as z:
                    for key in ("full_plv", "supra", "mean_intra_per_trial",
                                "mean_inter_per_trial", "trial_ids", "participant_ids", "channel_names"):
                        if key not in z:
                            raise ValueError(f"Missing {key} in {stem}")
                    count = int(meta["trial_count"])
                    n_nodes = 3 * expected_nch
                    if (z["full_plv"].shape != (count, 3, expected_nch, 3, expected_nch)
                            or z["supra"].shape != (count, n_nodes, n_nodes)
                            or z["mean_intra_per_trial"].shape != (count, 3)
                            or z["mean_inter_per_trial"].shape != (count, 3)
                            or z["trial_ids"].shape != (count,)
                            or z["participant_ids"].shape != (3,)
                            or z["channel_names"].shape != (expected_nch,)):
                        raise ValueError(f"Invalid PLV dimensions in {stem}")
                    if not np.isfinite(z["full_plv"]).all() or not np.isfinite(z["supra"]).all():
                        raise ValueError(f"Nonfinite PLV data in {stem}")
                    if not np.allclose(z["supra"], z["supra"].swapaxes(-1,-2), rtol=0, atol=1e-10):
                        raise ValueError(f"Asymmetric PLV matrix in {stem}")
                    if not np.allclose(z["supra"], z["full_plv"].reshape(count, n_nodes, n_nodes)):
                        raise ValueError(f"Supra and tensor disagree in {stem}")
                    if not np.allclose(z["mean_intra_per_trial"].mean(axis=0), a, atol=1e-10):
                        raise ValueError(f"Intra means disagree in {stem}")
                    if not np.allclose(z["mean_inter_per_trial"].mean(axis=0), b, atol=1e-10):
                        raise ValueError(f"Inter means disagree in {stem}")
                    ids = tuple(int(x) for x in z["trial_ids"])
                    if len(set(ids)) != count:
                        raise ValueError(f"Duplicate trial IDs in {stem}")
                    if task not in cross_task_trials:
                        cross_task_trials[task] = ids
                    elif cross_task_trials[task] != ids:
                        raise ValueError(f"Trial IDs differ across bands in {group}/{task}")
                rows.append(dict(zip(COLS, [group, task, band, count, expected_nch, *nums.tolist()])))
        if cross_task_trials[TASKS[0]] != cross_task_trials[TASKS[1]]:
            raise ValueError(f"{group}: Decision and Feedback trial IDs disagree")
    if len(rows) != 66:
        raise RuntimeError(f"Expected 66 rows, got {len(rows)}")
    return rows


def save_summary(rows: list[dict], output_dir: Path, *, channel_set: str) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aggregate-staging-", dir=output_dir.parent) as folder:
        stage = Path(folder)
        with (stage / "descriptive_plv_by_group_task_band.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLS)
            writer.writeheader()
            writer.writerows(rows)
        report = {
            "status": PLV_STATUS,
            "policy": POLICY,
            "group_count": 11,
            "task_count": 2,
            "band_count": 3,
            "network_count": 66,
            "channel_set": channel_set,
            "no_statistical_inference": True,
            "source_eeg_automatically_provisionally_cleaned": True,
            "inter_device_sample_level_synchronization_verified": False,
            "physical_amplitude_calibration_verified": False,
            "note": "Network averages are descriptive; do not claim task-related neural coupling",
        }
        (stage / "overview.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("outputs/plv_ica_provisional") / POLICY)
    parser.add_argument("--channel-set", choices=("all", "nonfrontal"), default="nonfrontal")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_root / f"aggregate_{args.channel_set}"
    rows = audit(args.input_root, channel_set=args.channel_set)
    save_summary(rows, output_dir, channel_set=args.channel_set)
    print(f"SUCCESS: 66/66 exploratory PLV networks checked across 11 groups; saved {output_dir}")
    print("No statistical inference; no ICA approval. Synchronization/calibration unverified.")


if __name__ == "__main__":
    main()

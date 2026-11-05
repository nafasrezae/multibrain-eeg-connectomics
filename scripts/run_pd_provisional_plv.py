#!/usr/bin/env python3
"""Compute 66 EXPLORATORY theta/alpha/beta PLV networks from provisional ICA EEG.

The script NEVER loads raw BIDS and NEVER multiplies by SCALE_EXTRA again.
No cross-device sample alignment or calibrated EEG has been independently verified.
The saved PLV is descriptive, NOT publication-grade inference.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.connectivity.plv import plv_from_eeg
from multibrain_eeg_connectomics.connectivity.intra_brain import (
    extract_intra_brain_plv, mean_intra_brain_plv,
)
from multibrain_eeg_connectomics.connectivity.inter_brain import (
    extract_inter_brain_plv, mean_inter_brain_plv, brain_pair_indices,
)
from multibrain_eeg_connectomics.networks.multilayer import build_multilayer_network

from multibrain_eeg_connectomics.preprocessing.provisional_contract import (
    POLICY, STATUS, TASKS, sha256_file,
)

BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
NONFRONTAL = frozenset({"FP1", "FP2", "F8"})
PLV_STATUS = "EXPLORATORY_PLV_FROM_PROVISIONAL_UNREVIEWED_ICA"


def read_group_task(clean_root: Path, group: str, task: str) -> tuple[dict, dict]:
    group_dir = clean_root / group
    manifest_path = group_dir / f"{group}_provisional_manifest.json"
    npz_path = group_dir / f"{group}_{task}_ica_provisional.npz"
    if not manifest_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"Missing provisional EEG manifest/NPZ for {group}/{task}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != STATUS or manifest.get("policy") != POLICY:
        raise ValueError("Input is not the expected unreviewed provisional ICA derivative")
    if manifest.get("group") != group or manifest.get("policy_is_human_approval") is not False:
        raise ValueError("Incorrect provenance/approval metadata")
    if (manifest.get("physical_calibration_verified") is not False
            or manifest.get("sample_level_between_device_synchronization_verified") is not False):
        raise ValueError("Unexpected change in calibration/timing metadata")
    if sha256_file(npz_path) != manifest["tasks"][task]["derivative_sha256"]:
        raise ValueError("Provisional NPZ has changed since it was generated")
    with np.load(npz_path, allow_pickle=False) as npz:
        expected_keys = {"eeg_volts", "sfreq_hz", "trial_ids", "participant_ids",
                         "channel_names", "choice_patterns", "time_axis_s"}
        if set(npz.files) != expected_keys:
            raise ValueError("Unexpected NPZ schema")
        data = {k: npz[k].copy() for k in expected_keys}
    eeg = data["eeg_volts"]
    sfreq = float(data["sfreq_hz"])
    names = [str(x) for x in data["channel_names"]]
    persons = [str(x) for x in data["participant_ids"]]
    ids = data["trial_ids"].tolist()
    if (eeg.ndim != 4 or eeg.shape[1:3] != (3, 19)
            or eeg.shape[0] != len(ids) or len(ids) < 2
            or len(names) != 19 or len(set(names)) != 19
            or persons != [f"{group}S0{i}" for i in range(1, 4)]
            or len(set(ids)) != len(ids)
            or len(data["choice_patterns"]) != len(ids)
            or data["time_axis_s"].shape != (eeg.shape[-1],)
            or not np.isfinite(eeg).all()
            or not np.isfinite(sfreq) or sfreq <= 60):
        raise ValueError("Invalid/misaligned provisional EEG data")
    if list(eeg.shape) != manifest["tasks"][task]["eeg_shape_trial_person_channel_sample"]:
        raise ValueError("Input dimensions differ from manifest")
    data["sfreq"] = sfreq
    return data, manifest


def calculate_plv(data: dict, *, band: str, channel_set: str) -> tuple[dict, dict]:
    if band not in BANDS or channel_set not in {"all", "nonfrontal"}:
        raise ValueError("Invalid band/channel set")
    names = [str(x) for x in data["channel_names"]]
    selected = [i for i, name in enumerate(names)
                if channel_set == "all" or name.upper() not in NONFRONTAL]
    eeg = data["eeg_volts"][:, :, selected, :]
    full = plv_from_eeg(eeg, sfreq=data["sfreq"], band=BANDS[band], filter_order=4)
    supra = build_multilayer_network(full)
    intra = mean_intra_brain_plv(extract_intra_brain_plv(full))
    inter = mean_inter_brain_plv(extract_inter_brain_plv(full))
    if full.shape != (len(eeg), 3, len(selected), 3, len(selected)):
        raise RuntimeError("PLV dimensions not preserved")
    if not np.isfinite(supra).all() or not np.allclose(supra, supra.swapaxes(-1, -2), atol=1e-10, rtol=0):
        raise RuntimeError("PLV graph is nonfinite/asymmetric")
    arrays = {
        "full_plv": full,
        "supra": supra,
        "mean_intra_per_trial": intra,
        "mean_inter_per_trial": inter,
        "trial_ids": data["trial_ids"],
        "participant_ids": data["participant_ids"],
        "channel_names": np.asarray([names[i] for i in selected], dtype=str),
        "choice_patterns": data["choice_patterns"],
    }
    summary = {
        "status": PLV_STATUS,
        "band": band, "band_hz": list(BANDS[band]),
        "channel_set": channel_set,
        "chosen_channels": [names[i] for i in selected],
        "channel_selection_is_data_informed": channel_set == "nonfrontal",
        "channel_selection_note": "Nonfrontal excludes Fp1/Fp2/F8 as exploratory sensitivity policy, NOT a priori or finalized; all 19 EEG channels remain stored in the derivative" if channel_set == "nonfrontal" else "All 19 channels retained for exploratory sensitivity",
        "n_brains": 3, "n_channels_per_brain": len(selected),
        "trial_count": len(eeg), "epoch_length_samples": eeg.shape[-1],
        "sampling_rate_hz": data["sfreq"],
        "epochwise_filter": "4th order Butterworth SOS; zero phase; per epoch",
        "phase": "Hilbert analytic signal; 1/lowest-band-Hz edge trim each side",
        "no_trial_rejection_after_ica": True,
        "mean_intra_plv_by_person": intra.mean(axis=0).tolist(),
        "mean_inter_plv_by_pair": inter.mean(axis=0).tolist(),
        "inter_person_pairs": [list(p) for p in brain_pair_indices(3)],
        "statistical_inference_performed": False,
        "surrogates_performed": False,
        "sample_level_synchronization_verified": False,
        "physical_calibration_verified": False,
        "choices_and_trial_indices_are_only_behaviorally_aligned": True,
        "cross_device_timing_unverified": True,
        "plv_is_not_evidence_of_social_neural_coupling": True,
        "note": "Exploratory descriptive networks; no inferential claims, no source-level control of volume conduction or common stimulus",
    }
    return arrays, summary


def process_group(clean_root: Path, output_root: Path, group: str,
                  channel_set: str = "nonfrontal") -> int:
    target = output_root / group
    if target.exists():
        raise FileExistsError(f"No overwrites: {target}")
    loaded = {}
    manifest = None
    for task in TASKS:
        data, task_manifest = read_group_task(clean_root, group, task)
        loaded[task] = data
        if manifest is None:
            manifest = task_manifest
        elif manifest != task_manifest:
            raise ValueError(f"{group}: task manifests differ")
    first, second = (loaded[t] for t in TASKS)
    for field in ("trial_ids", "participant_ids", "channel_names", "choice_patterns"):
        if not np.array_equal(first[field], second[field]):
            raise ValueError(f"{group}: Decision/Feedback {field} differs")
    # Inputs verified; stage ALL six networks so no half-written group appears.
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{group}-plv-staging-", dir=output_root) as dirname:
        stage = Path(dirname)
        for task, data in loaded.items():
            for band in BANDS:
                arrays, summary = calculate_plv(data, band=band, channel_set=channel_set)
                summary["group"] = group
                summary["task"] = task
                summary["provisional_ica_policy"] = POLICY
                summary["provisional_ica_manifest_sha256"] = sha256_file(
                    clean_root / group / f"{group}_provisional_manifest.json"
                )
                stem = f"{group}_{task}_{band}_{channel_set}_provisional"
                np.savez_compressed(stage / f"{stem}.npz", **arrays)
                (stage / f"{stem}.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
        stage.rename(target)
    print(f"SUCCESS {group}: 6 theta/alpha/beta × Decision/Feedback exploratory PLV networks")
    return 6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path,
                        default=Path("data/derivatives/pd_ica_provisional") / POLICY)
    parser.add_argument("--output-root", type=Path,
                        default=Path("outputs/plv_ica_provisional") / POLICY)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--group", choices=[f"G{i:02d}" for i in range(1, 12)])
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--channel-set", choices=("nonfrontal", "all"), default="nonfrontal")
    args = parser.parse_args()
    groups = [f"G{i:02d}" for i in range(1, 12)] if args.all else [args.group]
    if any((args.output_root / group).exists() for group in groups):
        parser.error("At least one output group directory exists; no overwrites allowed")
    count = sum(process_group(args.clean_root, args.output_root, group, args.channel_set)
                for group in groups)
    print(f"COMPLETED: {count} exploratory networks across {len(groups)} groups.")
    print("No statistical inference; source calibration and cross-device timing NOT verified.")


if __name__ == "__main__":
    main()

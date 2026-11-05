#!/usr/bin/env python3
"""Read-only calibration-path audit for ds007822 EEGLAB EEG.

Compares a direct scipy.io loadmat read, our BIDS loader and the MNE
EEGLAB reader.  The additional 1e-6 used in the authors' preprocessing
is a *reproduction convention*, not an independently verified physical
calibration.  Does not change EEG data or the project's loader.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad


AUTHORS_BIDS_READER = (
    "https://github.com/heegyukim4043/PD_EEG_hyperscan_processing/"
    "blob/main/pd_eeg_analysis/preprocess_bids.py"
)
AUTHORS_PREPROCESSOR = (
    "https://github.com/heegyukim4043/PD_EEG_hyperscan_processing/"
    "blob/main/pd_eeg_analysis/preprocessing_core.py"
)


def audit_scale(dataset_root: Path, group: str, task: str) -> dict:
    triad = load_triad(dataset_root, group=group, task=task)
    report = {
        "dataset": "ds007822",
        "group": group,
        "task": task,
        "file_units_from_adapter": "V (EEGLAB stored values times channel TSV unit factor)",
        "additional_author_style_factor": 1e-6,
        "physical_calibration_independently_verified": False,
        "sample_synchronization_independently_verified": False,
        "author_source_reader": AUTHORS_BIDS_READER,
        "author_source_preprocessor": AUTHORS_PREPROCESSOR,
        "participants": [],
    }

    for p, (person, path_string) in enumerate(zip(triad.participant_ids, triad.source_files)):
        path = Path(path_string)
        mat = loadmat(path, simplify_cells=True)
        record = mat.get("EEG")
        if not isinstance(record, dict):
            record = mat
        stored = np.asarray(record["data"], dtype=np.float64)
        if stored.shape != (len(triad.channel_names), triad.eeg_volts.shape[-1], len(triad.trial_ids)):
            raise ValueError(f"Unexpected stored shape: {person} {stored.shape}")
        # EEGLAB: [channel, sample, trial] -> our [trial, channel, sample]
        stored_trial_major = stored.transpose(2, 0, 1)
        adapter_volts = triad.eeg_volts[:, p]
        np.testing.assert_allclose(
            adapter_volts,
            stored_trial_major * 1e-6,
            rtol=1e-12,
            atol=0.0,
            err_msg=f"Adapter/EEGLAB mismatch for {person}",
        )

        author_style_volts = adapter_volts * 1e-6
        # Standard deviation in µV, across trials and channels.
        stats = {
            "subject": person,
            "stored_median_std_numeric": float(np.median(stored_trial_major.std(axis=-1))),
            "adapter_median_std_uv": float(np.median(adapter_volts.std(axis=-1)) * 1e6),
            "author_style_median_std_uv": float(np.median(author_style_volts.std(axis=-1)) * 1e6),
            "direct_reader_matches_adapter": True,
        }
        # Cross-check the actual MNE loader: we do not assume its scale.
        try:
            import mne
            try:
                epochs = mne.read_epochs_eeglab(str(path), verbose=False)
            except AttributeError:
                epochs = mne.io.read_epochs_eeglab(str(path), verbose=False)
            mne_volts = np.asarray(epochs.get_data(), dtype=np.float64)
            if mne_volts.shape != stored_trial_major.shape:
                raise ValueError(f"MNE shape {mne_volts.shape} != {stored_trial_major.shape}")
            if tuple(epochs.ch_names) != triad.channel_names:
                raise ValueError("MNE channel order differs from the BIDS loader")
            # Robust scale measurement (not a claim about physical calibration).
            mask = np.abs(stored_trial_major) > 1e-12
            factor = float(np.median(mne_volts[mask] / stored_trial_major[mask]))
            relative_max_error = float(
                np.max(np.abs(mne_volts - factor * stored_trial_major))
                / max(float(np.max(np.abs(mne_volts))), 1e-20)
            )
            stats.update({
                "mne_status": "OK",
                "mne_version": mne.__version__,
                "mne_scale_relative_to_stored": factor,
                "mne_scale_relative_max_error": relative_max_error,
                "mne_matches_adapter": bool(np.allclose(mne_volts, adapter_volts, rtol=1e-6, atol=1e-12)),
            })
        except Exception as error:
            stats["mne_status"] = "UNAVAILABLE_OR_INCOMPATIBLE"
            stats["mne_error"] = f"{type(error).__name__}: {str(error)[:400]}"
        report["participants"].append(stats)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--task", choices=("pddecision", "pdfeedback"), default="pddecision")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qc"))
    args = parser.parse_args()
    report = audit_scale(args.dataset_root, args.group, args.task)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / f"{args.group}_{args.task}_scale_audit.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"SCALE AUDIT: {args.group} {args.task}")
    for s in report["participants"]:
        print(f"  {s['subject']}: stored median std={s['stored_median_std_numeric']:.2f} numeric")
        print(f"    BIDS adapter median std={s['adapter_median_std_uv']:.2f} uV")
        print(f"    Author-style extra 1e-6: median std={s['author_style_median_std_uv']:.2f} uV")
        print(f"    MNE status: {s['mne_status']}")
        if s["mne_status"] == "OK":
            print(f"    MNE/stored scale: {s['mne_scale_relative_to_stored']:.9g}")
            print(f"    MNE matches project loader: {s['mne_matches_adapter']}")
        else:
            print(f"    MNE note: {s['mne_error']}")
    print("STATUS: AUTHOR-CODE SCALE REPRODUCED; PHYSICAL CALIBRATION NOT INDEPENDENTLY VERIFIED")
    print("Read-only report:", destination)


if __name__ == "__main__":
    main()

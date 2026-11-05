#!/usr/bin/env python3
"""Read-only screening of real ds007822 epochs; no epoch exclusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.quality_control import screen_epochs


def run_task(dataset_root: Path, group: str, task: str, output_dir: Path) -> None:
    triad = load_triad(dataset_root, group=group, task=task)
    qc = screen_epochs(triad.eeg_volts)

    n_trials, n_people, n_channels, n_samples = triad.eeg_volts.shape
    flags = qc.flagged_mask
    flagged_trials = qc.flagged_trials
    people_summary = []

    for person_index, person in enumerate(triad.participant_ids):
        people_summary.append({
            "participant_id": person,
            "median_channel_std_uv": float(np.median(qc.std_uv[:, person_index])),
            "p95_channel_ptp_uv": float(np.percentile(qc.peak_to_peak_uv[:, person_index], 95)),
            "max_abs_uv": float(np.max(qc.peak_abs_uv[:, person_index])),
            "flagged_channel_epoch_cells": int(flags[:, person_index].sum()),
            "flat_cells": int(qc.flat_mask[:, person_index].sum()),
            "high_ptp_cells": int(qc.high_ptp_mask[:, person_index].sum()),
            "high_abs_cells": int(qc.high_abs_mask[:, person_index].sum()),
        })

    flagged_details = []
    for trial_index, trial_id in enumerate(triad.trial_ids):
        for person_index, person in enumerate(triad.participant_ids):
            for channel_index, channel in enumerate(triad.channel_names):
                if not flags[trial_index, person_index, channel_index]:
                    continue
                reasons = []
                if qc.flat_mask[trial_index, person_index, channel_index]:
                    reasons.append("near_flat")
                if qc.high_ptp_mask[trial_index, person_index, channel_index]:
                    reasons.append("large_peak_to_peak")
                if qc.high_abs_mask[trial_index, person_index, channel_index]:
                    reasons.append("large_absolute_value")
                flagged_details.append({
                    "trial_id": int(trial_id),
                    "person": person,
                    "channel": channel,
                    "reasons": reasons,
                    "std_uv": round(float(qc.std_uv[trial_index, person_index, channel_index]), 4),
                    "peak_to_peak_uv": round(float(qc.peak_to_peak_uv[trial_index, person_index, channel_index]), 4),
                    "peak_abs_uv": round(float(qc.peak_abs_uv[trial_index, person_index, channel_index]), 4),
                })

    report = {
        "group": group,
        "task": task,
        "shape": [n_trials, n_people, n_channels, n_samples],
        "sfreq_hz": triad.sfreq_hz,
        "units": "volts for input; microvolts for QC metrics",
        "thresholds_provisional_uv": {
            "flat_std_below": 0.1,
            "peak_to_peak_above": 500.0,
            "absolute_peak_above": 250.0,
        },
        "flagged_trial_ids_for_review": [
            int(triad.trial_ids[i])
            for i in np.flatnonzero(flagged_trials)
        ],
        "trial_flags_count": {
            str(trial_id): int(flags[i].sum())
            for i, trial_id in enumerate(triad.trial_ids)
        },
        "participant_summary": people_summary,
        "flagged_channel_details": flagged_details,
        "automatic_epoch_exclusion": False,
        "independent_sample_level_synchronization_proven": False,
        "event_zero_convention_verified": False,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{group}_{task}_signal_qc.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {group}: {task} ===")
    print("Input EEG shape:", triad.eeg_volts.shape)
    print("Sampling rate:", triad.sfreq_hz, "Hz")
    print("Trials with at least one screening flag:", int(flagged_trials.sum()), "of", n_trials)
    print("Trial IDs flagged for review:", report["flagged_trial_ids_for_review"])
    for row in people_summary:
        print(
            f"  {row['participant_id']}: median std={row['median_channel_std_uv']:.2f} uV, "
            f"p95 p2p={row['p95_channel_ptp_uv']:.2f} uV, "
            f"flagged channel-trial cells={row['flagged_channel_epoch_cells']}"
        )
    print("No trials were excluded. Thresholds are provisional screening flags, NOT artifact diagnoses.")
    print("Report:", output.resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--task", choices=("pddecision", "pdfeedback", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qc"))
    args = parser.parse_args()

    for task in (("pddecision", "pdfeedback") if args.task == "both" else (args.task,)):
        run_task(args.dataset_root, args.group, task, args.output_dir)
    print("\nSUCCESS: descriptive EEG QC finished; PLV not yet computed.")


if __name__ == "__main__":
    main()

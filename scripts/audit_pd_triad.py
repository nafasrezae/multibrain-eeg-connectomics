#!/usr/bin/env python3
"""Read-only inspection of three already epoched Prisoner's Dilemma EEG files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


TASKS = ("pddecision", "pdfeedback")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def scalar(value):
    array = np.asarray(value)
    if array.size != 1:
        return None
    return array.item()


def inspect_person(root: Path, subject: str, task: str) -> dict:
    base = root / f"sub-{subject}" / "eeg" / f"sub-{subject}_task-{task}"
    eeg_path = Path(str(base) + "_eeg.set")
    event_path = Path(str(base) + "_events.tsv")
    channel_path = Path(str(base) + "_channels.tsv")
    sidecar_path = Path(str(base) + "_eeg.json")

    for path in (eeg_path, event_path, channel_path, sidecar_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing or inaccessible: {path}")

    try:
        mat = loadmat(eeg_path, simplify_cells=True)
    except NotImplementedError as error:
        raise RuntimeError(
            f"Cannot read MATLAB v7.3 .set via scipy: {eeg_path}. "
            "Inspect the file with an HDF5-compatible EEGLAB reader."
        ) from error

    eeg = mat.get("EEG")
    if not isinstance(eeg, dict):
        required = {"data", "srate", "pnts", "trials", "xmin", "xmax"}
        if required.issubset(mat):
            eeg = mat
    if not isinstance(eeg, dict):
        raise ValueError(
            f"Expected EEGLAB 'EEG' struct in {eeg_path}; "
            f"MAT keys: {[key for key in mat if not key.startswith('__')]}"
        )

    data = eeg.get("data")
    if isinstance(data, (str, bytes)):
        raise ValueError(f"EEG.data references an external file: {data!r}")

    data = np.asarray(data)
    if data.ndim != 3 or not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"Expected epoched EEG [channels,time,trials], got {data.shape}")

    n_channels, n_samples, n_epochs = map(int, data.shape)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG samples in {eeg_path}")

    sfreq = float(scalar(eeg.get("srate")))
    xmin = float(scalar(eeg.get("xmin")))
    xmax = float(scalar(eeg.get("xmax")))

    rows = read_tsv(event_path)
    channels = read_tsv(channel_path)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    channel_names = [row.get("name", "") for row in channels]
    trial_ids = [row.get("trial", "") for row in rows]
    ids_present = all(trial_ids) and len(set(trial_ids)) == len(trial_ids)

    return {
        "subject": subject,
        "task": task,
        "eeg_shape_channels_time_trials": [n_channels, n_samples, n_epochs],
        "sfreq_hz": sfreq,
        "epoch_time_limits_seconds": [xmin, xmax],
        "declared_samples": scalar(eeg.get("pnts")),
        "declared_epochs": scalar(eeg.get("trials")),
        "recording_type": sidecar.get("RecordingType"),
        "bids_sfreq_hz": sidecar.get("SamplingFrequency"),
        "channel_names": channel_names,
        "channel_rows": len(channels),
        "event_rows": len(rows),
        "trial_ids": trial_ids,
        "unique_trial_ids": bool(ids_present),
        "choice_examples": [row.get("choice", "") for row in rows[:5]],
        "outcome_examples": [row.get("triad_outcome", "") for row in rows[:5]],
        "events": rows,
    }


def compare(group_records: list[dict]) -> dict:
    shapes = [x["eeg_shape_channels_time_trials"] for x in group_records]
    sample_rates = [x["sfreq_hz"] for x in group_records]
    limits = [x["epoch_time_limits_seconds"] for x in group_records]
    channels = [x["channel_names"] for x in group_records]
    trials = [x["trial_ids"] for x in group_records]

    matching_trials = bool(trials[0]) and all(x == trials[0] for x in trials[1:])
    matching_shapes = all(x == shapes[0] for x in shapes[1:])
    matching_sfreqs = all(x == sample_rates[0] for x in sample_rates[1:])
    matching_limits = all(np.allclose(x, limits[0], atol=1e-9) for x in limits[1:])
    matching_channels = all(x == channels[0] for x in channels[1:])

    trial_outcome_agreement = None
    if matching_trials:
        outcomes = [[row.get("triad_outcome", "") for row in rec["events"]]
                    for rec in group_records]
        if all(all(v != "" for v in group) for group in outcomes):
            trial_outcome_agreement = all(x == outcomes[0] for x in outcomes[1:])

    return {
        "matching_shapes": matching_shapes,
        "matching_sample_rates": matching_sfreqs,
        "matching_epoch_time_limits": matching_limits,
        "matching_channel_order": matching_channels,
        "matching_trial_id_sequence": matching_trials,
        "trial_outcome_agreement_if_present": trial_outcome_agreement,
        "metadata_consistent": all((matching_shapes, matching_sfreqs,
                                    matching_limits, matching_channels, matching_trials)),
        "synchronization_proven": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()

    report = {"group": args.group, "tasks": {}}
    for task in args.tasks:
        print(f"\n===== {args.group}: {task} =====")
        records = []
        for slot in ("S01", "S02", "S03"):
            rec = inspect_person(args.dataset_root, f"{args.group}{slot}", task)
            records.append(rec)
            print(f"{rec['subject']}: shape={rec['eeg_shape_channels_time_trials']}, "
                  f"sfreq={rec['sfreq_hz']}, "
                  f"time={rec['epoch_time_limits_seconds']}, "
                  f"events={rec['event_rows']}, "
                  f"unique_trial_ids={rec['unique_trial_ids']}")
            print("  channel examples:", rec["channel_names"][:5])
            print("  trial examples:", rec["trial_ids"][:6])
            print("  choices:", rec["choice_examples"],
                  "outcomes:", rec["outcome_examples"])
            if rec["channel_rows"] != rec["eeg_shape_channels_time_trials"][0]:
                print("  WARNING: channel TSV count differs from EEG data")
            if rec["event_rows"] != rec["eeg_shape_channels_time_trials"][2]:
                print("  WARNING: event TSV count differs from EEG epoch count")
            if rec["declared_samples"] != rec["eeg_shape_channels_time_trials"][1]:
                print("  WARNING: declared pnts differs from EEG data")
            if rec["declared_epochs"] != rec["eeg_shape_channels_time_trials"][2]:
                print("  WARNING: declared trials differs from EEG data")
        check = compare(records)
        print("Cross-person checks:")
        for name, value in check.items():
            print(f"  {name}: {value}")
        report["tasks"][task] = {
            "participants": [{k: v for k, v in rec.items() if k != "events"}
                             for rec in records],
            "comparison": check,
        }

    out = Path("outputs/dataset_inventory") / f"{args.group}_pd_triad_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUCCESS: read-only triad audit completed.")
    print("Report:", out.resolve())
    print("NOTE: Matching epoched metadata does not independently prove precise synchronization.")


if __name__ == "__main__":
    main()

"""Validated trial-wise loader for OpenNeuro ds007822 triadic EEGLAB EEG.

Only pddecision and pdfeedback are supported. The loader does not infer
sample-accurate cross-device synchronization or experimental onset times.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class TriadEpochs:
    eeg_volts: np.ndarray        # [trial, person, channel, sample]
    sfreq_hz: float
    times_s: np.ndarray         # time axis as STORED in each .set file
    trial_ids: tuple[int, ...]
    participant_ids: tuple[str, ...]
    channel_names: tuple[str, ...]
    choices: np.ndarray          # [trial, person], 1=C, 2=D
    choice_patterns: tuple[str, ...]  # e.g. 'CDC'; DERIVED, not supplied group outcome
    sidecar_references: tuple[str, ...]
    source_files: tuple[str, ...]


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _load_person(root: Path, group: str, slot: str, task: str) -> dict:
    person = f"{group}{slot}"
    base = root / f"sub-{person}" / "eeg" / f"sub-{person}_task-{task}"
    eeg_path = Path(str(base) + "_eeg.set")
    events_path = Path(str(base) + "_events.tsv")
    channels_path = Path(str(base) + "_channels.tsv")
    sidecar_path = Path(str(base) + "_eeg.json")

    for path in (eeg_path, events_path, channels_path, sidecar_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing or unavailable: {path}")

    mat = loadmat(eeg_path, simplify_cells=True)
    eeg = mat.get("EEG")
    if not isinstance(eeg, dict):
        eeg = mat
    required = {"data", "srate", "xmin", "xmax", "trials", "pnts", "nbchan"}
    if not required.issubset(eeg):
        raise ValueError(f"Unsupported EEGLAB structure: {eeg_path}")

    data = np.asarray(eeg["data"])
    if data.ndim != 3 or not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"Expected [channel, sample, trial]: {eeg_path}, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite EEG data: {eeg_path}")

    n_channels, n_times, n_trials = data.shape
    sfreq = float(np.asarray(eeg["srate"]).item())
    xmin = float(np.asarray(eeg["xmin"]).item())
    xmax = float(np.asarray(eeg["xmax"]).item())
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"Invalid sample rate: {eeg_path}")
    if (int(np.asarray(eeg["trials"]).item()),
        int(np.asarray(eeg["pnts"]).item()),
        int(np.asarray(eeg["nbchan"]).item())) != (n_trials, n_times, n_channels):
        raise ValueError(f"EEGLAB dimensions disagree with data: {eeg_path}")

    times = xmin + np.arange(n_times, dtype=np.float64) / sfreq
    if not np.isclose(times[-1], xmax, atol=0.5 / sfreq, rtol=0):
        raise ValueError(f"EEGLAB xmin/xmax/srate inconsistent: {eeg_path}")

    channel_rows = _read_tsv(channels_path)
    if len(channel_rows) != n_channels:
        raise ValueError(f"Channel metadata mismatch: {channels_path}")
    if any(row.get("type", "").upper() != "EEG" for row in channel_rows):
        raise ValueError(f"Non-EEG channel found: {channels_path}")
    channel_names = tuple(row.get("name", "") for row in channel_rows)
    if not all(channel_names) or len(set(channel_names)) != n_channels:
        raise ValueError(f"Invalid channel names: {channels_path}")

    unit_factors = {"uv": 1e-6, "µv": 1e-6, "μv": 1e-6,
                    "mv": 1e-3, "v": 1.0}
    unit_keys = {row.get("units", "").strip().lower() for row in channel_rows}
    if len(unit_keys) != 1 or next(iter(unit_keys)) not in unit_factors:
        raise ValueError(f"Mixed/unknown EEG units {unit_keys}: {channels_path}")
    factor = unit_factors[next(iter(unit_keys))]

    event_rows = _read_tsv(events_path)
    if len(event_rows) != n_trials:
        raise ValueError(f"Event count != trial count: {events_path}")
    try:
        event_trials = tuple(int(row["trial"]) for row in event_rows)
        choices = np.asarray([int(row["choice"]) for row in event_rows], dtype=np.int8)
        onsets = np.asarray([float(row["onset"]) for row in event_rows])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Bad trial/choice/onset metadata: {events_path}") from exc
    if len(set(event_trials)) != n_trials or not np.all(np.isin(choices, (1, 2))):
        raise ValueError(f"Duplicate trial IDs or invalid choice codes: {events_path}")
    if not np.isfinite(onsets).all() or np.any(np.diff(onsets) < 0):
        raise ValueError(f"Nonmonotonic event onsets: {events_path}")
    if any(row.get("group") != group or row.get("subject") != slot
           for row in event_rows):
        raise ValueError(f"Group/subject metadata mismatch: {events_path}")
    if any(row.get("trial_type") != ("decision" if task == "pddecision" else "feedback")
           for row in event_rows):
        raise ValueError(f"Unexpected trial type: {events_path}")

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not np.isclose(float(sidecar["SamplingFrequency"]), sfreq):
        raise ValueError(f"Sampling-frequency sidecar mismatch: {sidecar_path}")
    if sidecar.get("RecordingType") != "epoched":
        raise ValueError(f"Expected epoched recording: {sidecar_path}")

    return {
        "data": data.astype(np.float64, copy=False) * factor,
        "sfreq": sfreq,
        "times": times,
        "trials": event_trials,
        "choices": choices,
        "onsets": onsets,
        "channels": channel_names,
        "reference": str(sidecar.get("EEGReference", "unknown")),
        "file": str(eeg_path),
    }


def load_triad(
    dataset_root: str | Path,
    group: str = "G01",
    task: str = "pddecision",
) -> TriadEpochs:
    """Align three participants by explicit trial identifiers (NOT by guessed timestamps)."""
    if task not in {"pddecision", "pdfeedback"}:
        raise ValueError("Task must be pddecision or pdfeedback")
    if len(group) != 3 or group[0] != "G" or not group[1:].isdigit():
        raise ValueError("Group should look like G01")

    root = Path(dataset_root)
    records = [_load_person(root, group, slot, task) for slot in ("S01", "S02", "S03")]
    first = records[0]
    for idx, rec in enumerate(records[1:], start=2):
        if rec["trials"] != first["trials"]:
            raise ValueError(f"Participant {idx}: trial ID order mismatch")
        if rec["channels"] != first["channels"]:
            raise ValueError(f"Participant {idx}: EEG channel order mismatch")
        if not np.isclose(rec["sfreq"], first["sfreq"]):
            raise ValueError(f"Participant {idx}: sampling rate mismatch")
        if not np.array_equal(rec["times"], first["times"]):
            raise ValueError(f"Participant {idx}: epoch time axis mismatch")
        if not np.allclose(rec["onsets"], first["onsets"], atol=1e-6, rtol=0):
            raise ValueError(f"Participant {idx}: BIDS event onset mismatch")
        if rec["data"].shape != first["data"].shape:
            raise ValueError(f"Participant {idx}: EEG dimensions mismatch")

    combined = np.stack([r["data"].transpose(2, 0, 1) for r in records], axis=1)
    choices = np.stack([r["choices"] for r in records], axis=1)
    patterns = tuple("".join("C" if v == 1 else "D" for v in row) for row in choices)

    return TriadEpochs(
        eeg_volts=combined,
        sfreq_hz=first["sfreq"],
        times_s=first["times"].copy(),
        trial_ids=first["trials"],
        participant_ids=tuple(f"{group}{slot}" for slot in ("S01", "S02", "S03")),
        channel_names=first["channels"],
        choices=choices,
        choice_patterns=patterns,
        sidecar_references=tuple(r["reference"] for r in records),
        source_files=tuple(r["file"] for r in records),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--task", choices=("pddecision", "pdfeedback"),
                        default="pddecision")
    args = parser.parse_args()
    triad = load_triad(args.dataset_root, args.group, args.task)
    print("SUCCESS: three-person EEG loaded and trial IDs aligned.")
    print("EEG shape [trial, brain, channel, time]:", triad.eeg_volts.shape)
    print("Units: volts (converted from channel TSV units)")
    print("Sampling frequency:", triad.sfreq_hz)
    print("Time limits stored in EEG:", (triad.times_s[0], triad.times_s[-1]))
    print("Participant IDs:", triad.participant_ids)
    print("First 5 trial IDs:", triad.trial_ids[:5])
    print("First 15 triad choice patterns:", triad.choice_patterns[:15])
    print("Choice-pattern counts:", dict(sorted(
        (p, triad.choice_patterns.count(p)) for p in set(triad.choice_patterns))))
    print("Sidecar EEG references:", triad.sidecar_references)
    print("Sample-level synchronization independently verified: NO")
    print("EEG event-zero convention independently verified: NO")
    print("No filtering, PLV estimation, or artifact rejection was performed.")


if __name__ == "__main__":
    main()

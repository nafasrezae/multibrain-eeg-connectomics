#!/usr/bin/env python3
"""Read-only trial/event audit for one ds007471 hyperscanning pair.

Uses the repaired BrainVision header created by the dataset adapter.
Reads annotations and BIDS sidecars, never preloads EEG samples.
This script does NOT construct analysis epochs or assign model labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


MARKERS = {
    1: "test_section_start",
    10: "musical_duets_block",
    11: "constant_pitch_block",
    105: "trial_start",
    128: "metronome_or_left_tone",
    4: "right_tone",
    2: "left_performance_end",
    3: "right_performance_end",
    106: "trial_end_after_ratings",
    107: "block_end",
}


def marker_number(description: str) -> int | None:
    """Parse BrainVision Stimulus/S10, Stimulus/S 10, etc."""
    match = re.fullmatch(
        r"(?:Stimulus/)?S\s*0*(\d+)",
        str(description).strip(),
        flags=re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


def read_tsv_preview(path: Path) -> dict:
    if not path.is_file():
        return {"present": False, "path": str(path)}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    summaries = {}
    for column in ("trial_type", "value", "event_type", "condition"):
        if column in columns:
            summaries[column] = dict(
                Counter(str(row.get(column, "")) for row in rows).most_common(12)
            )

    return {
        "present": True,
        "path": str(path),
        "columns": columns,
        "row_count": len(rows),
        "first_rows": rows[:5],
        "selected_column_distributions": summaries,
    }


def audit_trials(events: list[tuple[float, int | None]]) -> dict:
    """Descriptive parsing only; no epochs are created or discarded."""
    has_test_start = any(code == 1 for _, code in events)
    inside_test = not has_test_start
    condition = None
    pending = None
    trials = []
    issues = Counter()
    block_markers = Counter()

    for onset, code in events:
        if code == 1:
            inside_test = True
            condition = None
            continue
        if not inside_test:
            continue
        if code in (10, 11):
            condition = "musical_duets" if code == 10 else "constant_pitch"
            block_markers[condition] += 1
        elif code == 105:
            if pending is not None:
                issues["trial_start_before_prior_end"] += 1
            pending = {
                "start_seconds": onset,
                "condition_from_last_block_marker": condition,
                "S128_count": 0,
                "S4_count": 0,
                "left_end_seen": False,
                "right_end_seen": False,
            }
        elif code == 106:
            if pending is None:
                issues["trial_end_without_start"] += 1
            else:
                pending["end_seconds"] = onset
                pending["duration_seconds"] = round(onset - pending["start_seconds"], 6)
                if pending["duration_seconds"] <= 0:
                    issues["nonpositive_trial_duration"] += 1
                trials.append(pending)
                pending = None
        elif code == 107:
            condition = None
        elif pending is not None:
            if code == 128:
                pending["S128_count"] += 1
            elif code == 4:
                pending["S4_count"] += 1
            elif code == 2:
                pending["left_end_seen"] = True
            elif code == 3:
                pending["right_end_seen"] = True

    if pending is not None:
        issues["unfinished_trial_at_end_of_recording"] += 1

    return {
        "test_start_marker_present": has_test_start,
        "block_marker_counts": dict(block_markers),
        "completed_trial_count": len(trials),
        "trial_condition_counts": dict(Counter(
            str(t["condition_from_last_block_marker"]) for t in trials
        )),
        "trial_marker_issues": dict(issues),
        "trial_examples": trials[:8],
        "trial_duration_seconds_range": (
            [min(t["duration_seconds"] for t in trials),
             max(t["duration_seconds"] for t in trials)]
            if trials else None
        ),
        "expected_test_trials_from_dataset_readme": 40,
        "trial_count_matches_readme": len(trials) == 40,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("v1.0.0"))
    parser.add_argument("--pair", type=int, default=1)
    parser.add_argument(
        "--sidecar-root", type=Path,
        default=Path("outputs/dataset_inventory/brainvision_sidecars"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/dataset_inventory"),
    )
    args = parser.parse_args()
    if args.pair < 1:
        parser.error("--pair must be positive")

    subject = f"sub-{args.pair:02d}"
    stem = f"{subject}_task-jointaction"
    header = args.sidecar_root / subject / f"{stem}_eeg.vhdr"
    if not header.is_file():
        raise FileNotFoundError(
            f"Repaired header not found: {header}. "
            "Run the dataset adapter for this pair first."
        )

    events_path = args.dataset_root / subject / "eeg" / f"{stem}_events.tsv"
    channels_path = args.dataset_root / subject / "eeg" / f"{stem}_channels.tsv"
    behaviour_path = args.dataset_root / subject / "beh" / f"{stem}_beh.tsv"

    import mne
    raw = mne.io.read_raw_brainvision(header, preload=False, verbose="ERROR")
    try:
        annotations = [
            (float(onset), str(description))
            for onset, description in zip(raw.annotations.onset, raw.annotations.description)
        ]
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        n_times = int(raw.n_times)
        preloaded = bool(raw.preload)
    finally:
        raw.close()

    events = [(onset, marker_number(description)) for onset, description in annotations]
    counts = Counter(code for _, code in events if code is not None)
    other = Counter(description for _, description in annotations
                    if marker_number(description) is None)

    result = {
        "pair": args.pair,
        "repaired_header": str(header.resolve()),
        "sampling_frequency_hz": sfreq,
        "total_samples": n_times,
        "preloaded_eeg": preloaded,
        "annotation_count": len(annotations),
        "marker_counts": {f"S{code}": count for code, count in sorted(counts.items())},
        "unparsed_annotation_examples": other.most_common(12),
        "first_20_annotations": [
            {"time_s": round(onset, 5), "description": description}
            for onset, description in annotations[:20]
        ],
        "first_32_channel_names": ch_names[:32],
        "last_32_channel_names": ch_names[32:],
        "first_32_right_suffix_count": sum(name.endswith("_R") for name in ch_names[:32]),
        "first_32_left_suffix_count": sum(name.endswith("_L") for name in ch_names[:32]),
        "last_32_right_suffix_count": sum(name.endswith("_R") for name in ch_names[32:]),
        "last_32_left_suffix_count": sum(name.endswith("_L") for name in ch_names[32:]),
        "events_tsv": read_tsv_preview(events_path),
        "channels_tsv": read_tsv_preview(channels_path),
        "behaviour_tsv": read_tsv_preview(behaviour_path),
        "trial_audit": audit_trials(events),
        "scientific_caveat": (
            "Block-condition assignments are provisional until EEG event markers "
            "are reconciled with BIDS events.tsv and behavioural trial order. "
            "No trial epochs or group-level labels are generated here."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{subject}_joint_agency_event_audit.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("PAIR:", subject)
    print("EEG sample rate:", sfreq, "Hz; samples:", n_times)
    print("EEG preloaded:", preloaded)
    print("Annotation count:", len(annotations))
    print("Marker count summary:")
    for code in (1, 10, 11, 105, 128, 4, 2, 3, 106, 107):
        print(f"  S{code} ({MARKERS[code]}): {counts.get(code, 0)}")
    print("Unparsed annotation types:", other.most_common(8))
    print("First 32 channel suffixes: L=", result["first_32_left_suffix_count"],
          "R=", result["first_32_right_suffix_count"])
    print("Last 32 channel suffixes: L=", result["last_32_left_suffix_count"],
          "R=", result["last_32_right_suffix_count"])
    for kind in ("events_tsv", "channels_tsv", "behaviour_tsv"):
        table = result[kind]
        print(kind, "present:", table["present"])
        if table["present"]:
            print("  rows:", table["row_count"], "columns:", table["columns"])
            if kind == "events_tsv":
                print("  first 3 rows:", table["first_rows"][:3])
                print("  distributions:", table["selected_column_distributions"])
    trials = result["trial_audit"]
    print("Completed candidate trials:", trials["completed_trial_count"])
    print("Conditions by block marker:", trials["trial_condition_counts"])
    print("Trial pairing issues:", trials["trial_marker_issues"])
    print("First 3 candidate trials:", trials["trial_examples"][:3])
    print("Matches README 40-trial expectation:", trials["trial_count_matches_readme"])
    print("SUCCESS: read-only event audit finished.")
    print("JSON report:", output.resolve())


if __name__ == "__main__":
    main()

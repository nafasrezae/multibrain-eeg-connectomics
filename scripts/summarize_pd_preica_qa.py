#!/usr/bin/env python3
"""Strict, read-only, cross-triad audit of PRE-ICA ds007822 EEG QA reports.

Inputs: outputs/eeg_quality_assessment/before_ica/Gxx/before/
        group_quality_summary.json, channel_quality.csv, trial_quality.csv.

Outputs: summary JSON, one row per participant, one row per channel.

All flags are REVIEW REQUESTS, never automatic bad-channel, bad-trial,
artifact diagnoses or physical calibration claims. No EEG data is loaded,
modified or deleted by this program.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

TASKS = ("pddecision", "pdfeedback")
DEFAULT_GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
AS_LOADED_SUFFIX = "_as_loaded"


def _csv_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
        return list(reader)


def _write_csv(path: Path, rows: list[dict], cols: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cols))
        writer.writeheader()
        writer.writerows(rows)


def _flags(raw: str) -> tuple[str, ...]:
    return tuple(s for s in str(raw).split(";") if s)


def _number(row: dict, field: str) -> float:
    try:
        value = float(row[field])
    except (ValueError, TypeError, KeyError) as e:
        raise ValueError(f"Invalid numeric field {field}") from e
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid nonnegative finite {field}")
    return value


def summarize(root: Path, groups: tuple[str, ...]) -> tuple[dict, list[dict], list[dict]]:
    if not groups or len(groups) != len(set(groups)):
        raise ValueError("Empty or repeated group IDs")
    channel_output = []
    participant_output = []
    global_flags = Counter()
    n_original_flags = n_reref_flags = 0
    for group in groups:
        folder = root / group / "before"
        summary_path = folder / "group_quality_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if any((report.get(k) != v) for k, v in {
            "dataset": "ds007822", "group": group, "mode": "before",
            "n_people": 3, "n_tasks": 2, "n_channels_per_person": 19,
            "n_channel_rows": 114, "n_trial_rows": 240,
            "no_trial_person_or_channel_removed": True,
            "no_ica_components_approved_or_persistently_removed": True,
            "no_cleaned_eeg_saved": True,
        }.items()):
            raise ValueError(f"{summary_path}: invalid QA provenance or dimensions")
        persons = report.get("people")
        channels = report.get("channel_names")
        if not (isinstance(persons, list) and len(persons) == 3 and len(set(persons)) == 3):
            raise ValueError(f"{summary_path}: invalid participant IDs")
        if not (isinstance(channels, list) and len(channels) == 19 and len(set(channels)) == 19):
            raise ValueError(f"{summary_path}: invalid channel names")
        if any(not p.startswith(group) for p in persons):
            raise ValueError(f"{summary_path}: group/participant mismatch")
        if report.get("tasks") != list(TASKS):
            raise ValueError(f"{summary_path}: wrong tasks")
        channel_rows = _csv_rows(folder / "channel_quality.csv", {
            "person", "task", "channel", "channel_health_flags_for_review",
            "ica_effect_flags_for_review", "median_ptp_as_loaded_uv",
            "median_ptp_average_ref_uv", "n_trials_flat_as_loaded",
            "n_trials_gt_500uv_as_loaded",
        })
        trial_rows = _csv_rows(folder / "trial_quality.csv", {
            "person", "task", "trial_id", "n_channels_gt_150uv_comparison",
        })
        expected_channels = {(p, task, ch) for p in persons for task in TASKS for ch in channels}
        keys = [(r["person"], r["task"], r["channel"]) for r in channel_rows]
        if len(keys) != 114 or len(set(keys)) != 114 or set(keys) != expected_channels:
            raise ValueError(f"{folder}: incomplete/duplicate channel rows")
        expected_pt = {(p, task) for p in persons for task in TASKS}
        trial_index: dict[tuple[str, str], set[int]] = {k: set() for k in expected_pt}
        for r in trial_rows:
            k = (r["person"], r["task"])
            if k not in trial_index:
                raise ValueError(f"{folder}: trial with unexpected person/task {k}")
            try:
                tid = int(r["trial_id"])
            except ValueError as e:
                raise ValueError(f"{folder}: malformed trial ID") from e
            if tid in trial_index[k]:
                raise ValueError(f"{folder}: duplicated trial ID")
            trial_index[k].add(tid)
            _number(r, "n_channels_gt_150uv_comparison")
        if any(len(ids) != 40 for ids in trial_index.values()):
            raise ValueError(f"{folder}: expected 40 trials for each person/task")
        by_channel = {(r["person"], r["task"], r["channel"]): r for r in channel_rows}
        for person in persons:
            original_flagged = set()
            reref_flagged = set()
            persistent_original = set()
            for ch in channels:
                ds = by_channel[(person, "pddecision", ch)]
                fs = by_channel[(person, "pdfeedback", ch)]
                dflags = _flags(ds["channel_health_flags_for_review"])
                fflags = _flags(fs["channel_health_flags_for_review"])
                if _flags(ds["ica_effect_flags_for_review"]) or _flags(fs["ica_effect_flags_for_review"]):
                    raise ValueError(f"{group}/{person}/{ch}: ICA-effect flags in before mode")
                flags_original = sorted({flag for flag in dflags + fflags if flag.endswith(AS_LOADED_SUFFIX)})
                flags_reref = sorted({flag for flag in dflags + fflags if not flag.endswith(AS_LOADED_SUFFIX)})
                common = sorted(set(dflags).intersection(fflags))
                if flags_original:
                    original_flagged.add(ch)
                    n_original_flags += 1
                if flags_reref:
                    reref_flagged.add(ch)
                    n_reref_flags += 1
                if any(flag.endswith(AS_LOADED_SUFFIX) for flag in common):
                    persistent_original.add(ch)
                global_flags.update(set(dflags + fflags))
                row = {
                    "group": group, "person": person, "channel": ch,
                    "decision_flags": ";".join(dflags),
                    "feedback_flags": ";".join(fflags),
                    "recurring_both_tasks": ";".join(common),
                    "as_loaded_flags_either_task": ";".join(flags_original),
                    "after_average_reference_flags_either_task": ";".join(flags_reref),
                    "decision_median_ptp_as_loaded_uv_provisional": _number(ds, "median_ptp_as_loaded_uv"),
                    "feedback_median_ptp_as_loaded_uv_provisional": _number(fs, "median_ptp_as_loaded_uv"),
                    "decision_n_flat_trials_as_loaded": int(_number(ds, "n_trials_flat_as_loaded")),
                    "feedback_n_flat_trials_as_loaded": int(_number(fs, "n_trials_flat_as_loaded")),
                    "decision_n_extreme_trials_as_loaded": int(_number(ds, "n_trials_gt_500uv_as_loaded")),
                    "feedback_n_extreme_trials_as_loaded": int(_number(fs, "n_trials_gt_500uv_as_loaded")),
                }
                channel_output.append(row)
            participant_output.append({
                "group": group, "person": person,
                "n_channels_with_as_loaded_flags_either_task": len(original_flagged),
                "n_channels_with_after_reference_flags_either_task": len(reref_flagged),
                "n_channels_with_as_loaded_flags_in_both_tasks": len(persistent_original),
                "as_loaded_flagged_channels": ";".join(sorted(original_flagged)),
                "as_loaded_recurrent_channels": ";".join(sorted(persistent_original)),
                "after_reference_flagged_channels": ";".join(sorted(reref_flagged)),
            })
    summary = {
        "status": "DESCRIPTIVE_PRE_ICA_REVIEW_ONLY",
        "groups": list(groups),
        "n_groups": len(groups),
        "n_participants": len(participant_output),
        "n_channel_rows_collapsed_across_two_tasks": len(channel_output),
        "n_channel_task_rows_verified": 114 * len(groups),
        "n_trial_rows_verified": 240 * len(groups),
        "n_participant_channels_with_as_loaded_flags_either_task": n_original_flags,
        "n_participant_channels_with_after_average_reference_flags_either_task": n_reref_flags,
        "flag_occurrence_across_participant_channels_either_task": dict(sorted(global_flags.items())),
        "no_channel_trial_person_or_component_excluded": True,
        "notes": [
            "All flags request review; none establishes a defective electrode.",
            "'after' in before-mode QA means after common-average reference, NOT after ICA.",
            "As-loaded means source file reference; reference itself is not independently verified.",
            "Physical µV calibration remains unverified; amplitude thresholds are provisional.",
            "Common stimuli and sample-level cross-device synchronization remain unverified.",
            "A repeated flag in both tasks is useful for review, not proof of bad channel.",
        ],
    }
    return summary, participant_output, channel_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path,
                        default=Path("outputs/eeg_quality_assessment/before_ica"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/eeg_quality_assessment/aggregate_preica"))
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    args = parser.parse_args()
    summary, participants, channels = summarize(args.input_root, tuple(args.groups))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output already exists and is nonempty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "participant_review.csv", participants, tuple(participants[0]))
    _write_csv(args.output_dir / "channel_review.csv", channels, tuple(channels[0]))
    (args.output_dir / "overview.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("SUCCESS: all before-ICA QA reports validated and summarized (NO EEG modified).")
    print("Groups:", summary["n_groups"], "| participants:", summary["n_participants"])
    print("Channel-task rows:", summary["n_channel_task_rows_verified"],
          "| trial rows:", summary["n_trial_rows_verified"])
    print("Participant-channels with as-loaded flags (either task):",
          summary["n_participant_channels_with_as_loaded_flags_either_task"])
    print("Participant-channels with post-average-reference flags (either task):",
          summary["n_participant_channels_with_after_average_reference_flags_either_task"])
    print("Prioritize reviewing repeated as-loaded flags; do not automatically reject channels.")
    print("Saved:", args.output_dir / "participant_review.csv")
    print("Saved:", args.output_dir / "channel_review.csv")
    print("Saved:", args.output_dir / "overview.json")


if __name__ == "__main__":
    main()

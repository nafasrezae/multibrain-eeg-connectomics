#!/usr/bin/env python3
"""Create a read-only channel-review queue from the audited ds007822 QA CSV.

This script does NOT classify bad electrodes, use ICA, or modify EEG. It
separates as-loaded warnings from reference-related warnings, and uses
prespecified descriptive ordering for independent human review.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
FRONTAL = frozenset({"FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"})
REQUIRED = {
    "group", "person", "channel", "decision_flags", "feedback_flags",
    "recurring_both_tasks", "as_loaded_flags_either_task",
    "after_average_reference_flags_either_task",
    "decision_median_ptp_as_loaded_uv_provisional",
    "feedback_median_ptp_as_loaded_uv_provisional",
    "decision_n_flat_trials_as_loaded", "feedback_n_flat_trials_as_loaded",
    "decision_n_extreme_trials_as_loaded", "feedback_n_extreme_trials_as_loaded",
}


def _parts(value: str) -> set[str]:
    return {x.strip() for x in value.split(";") if x.strip()}


def read_audit(path: Path, *, require_complete: bool = True) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED.issubset(reader.fieldnames):
            raise ValueError(f"Missing audit columns: {sorted(REQUIRED - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty audit")
    keyset = set()
    person_channels = defaultdict(set)
    for r in rows:
        group, person, channel = (r[k].strip() for k in ("group", "person", "channel"))
        if not group or not person.startswith(group) or not channel:
            raise ValueError("Invalid group/person/channel")
        key = (group, person, channel)
        if key in keyset:
            raise ValueError(f"Duplicate person-channel: {key}")
        keyset.add(key)
        person_channels[(group, person)].add(channel)
        for field in ("decision_n_flat_trials_as_loaded", "feedback_n_flat_trials_as_loaded",
                      "decision_n_extreme_trials_as_loaded", "feedback_n_extreme_trials_as_loaded"):
            try:
                n = int(r[field])
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid count in {key}/{field}") from e
            if n < 0 or n > 40:
                raise ValueError(f"Count outside 0..40 in {key}/{field}")
        d, f, both = (_parts(r[col]) for col in
                      ("decision_flags", "feedback_flags", "recurring_both_tasks"))
        raw = _parts(r["as_loaded_flags_either_task"])
        ref = _parts(r["after_average_reference_flags_either_task"])
        if both != d.intersection(f):
            raise ValueError(f"Incorrect shared-task flags in {key}")
        if raw != {x for x in d | f if x.endswith("_as_loaded")}:
            raise ValueError(f"Incorrect raw flags in {key}")
        if ref != {x for x in d | f if not x.endswith("_as_loaded")}:
            raise ValueError(f"Incorrect post-reference flags in {key}")
    if require_complete:
        if {g for g, _ in person_channels} != set(EXPECTED_GROUPS):
            raise ValueError("Expected every group G01..G11")
        for group in EXPECTED_GROUPS:
            persons = {p for g, p in person_channels if g == group}
            if persons != {f"{group}S0{i}" for i in range(1, 4)}:
                raise ValueError(f"Unexpected participants in {group}")
        if len(rows) != 627 or len(person_channels) != 33:
            raise ValueError("Expected 33 participants x 19 channels = 627 rows")
        channel_template = next(iter(person_channels.values()))
        if len(channel_template) != 19 or any(ch != channel_template for ch in person_channels.values()):
            raise ValueError("Inconsistent 19-channel montage")
    return rows


def triage(rows: list[dict]) -> tuple[list[dict], dict]:
    queue = []
    by_ch = defaultdict(lambda: Counter())
    label_counts = Counter()
    for r in rows:
        ch = r["channel"].strip()
        raw = _parts(r["as_loaded_flags_either_task"])
        ref = _parts(r["after_average_reference_flags_either_task"])
        repeated = _parts(r["recurring_both_tasks"])
        recurring_raw = {x for x in repeated if x.endswith("_as_loaded")}
        n_flat = max(int(r["decision_n_flat_trials_as_loaded"]),
                     int(r["feedback_n_flat_trials_as_loaded"]))
        n_extreme = max(int(r["decision_n_extreme_trials_as_loaded"]),
                        int(r["feedback_n_extreme_trials_as_loaded"]))
        frontal = ch.upper() in FRONTAL
        reasons = []
        # Priorities are administrative order-of-review labels, NOT automated
        # electrode diagnoses and NOT clinical/validated confidence scores.
        if n_flat >= 20 or "persistent_near_flat_as_loaded" in raw:
            reasons.append("persistent_flatness_as_loaded")
        elif n_flat:
            reasons.append("intermittent_flatness_as_loaded")
        if n_extreme >= 20:
            reasons.append("many_large_epochs_as_loaded_provisional")
        elif n_extreme:
            reasons.append("some_large_epochs_as_loaded_provisional")
        if recurring_raw:
            reasons.append("raw_warning_in_both_tasks")
        if raw and not recurring_raw:
            reasons.append("raw_warning_in_one_or_both_tasks")
        if ref and not raw:
            reasons.append("reference_stage_only_warning")
        if frontal and raw:
            reasons.append("frontal_ocular_or_muscle_confound_possible")
        if not frontal and raw:
            reasons.append("nonfrontal_signal_requires_visual_review")
        if "persistent_flatness_as_loaded" in reasons:
            priority = 1
        elif not frontal and n_extreme >= 20:
            priority = 1
        elif not frontal and recurring_raw:
            priority = 2
        elif frontal and recurring_raw:
            priority = 2
        elif raw or n_flat or n_extreme:
            priority = 3
        elif ref:
            priority = 4
        else:
            priority = 5
        by_ch[ch]["with_raw_flags"] += bool(raw)
        by_ch[ch]["recurring_raw_flags"] += bool(recurring_raw)
        by_ch[ch]["with_reference_flags"] += bool(ref)
        by_ch[ch]["flat_in_any_trial"] += bool(n_flat)
        by_ch[ch]["extreme_in_any_trial"] += bool(n_extreme)
        label_counts[priority] += 1
        queue.append({
            "review_priority": priority,
            "group": r["group"], "person": r["person"], "channel": ch,
            "channel_region": "frontal" if frontal else "other",
            "reason_tags": ";".join(reasons),
            "as_loaded_flags": ";".join(sorted(raw)),
            "recurring_as_loaded_flags": ";".join(sorted(recurring_raw)),
            "post_reference_flags": ";".join(sorted(ref)),
            "max_flat_trials_as_loaded": n_flat,
            "max_extreme_trials_as_loaded": n_extreme,
            "decision_median_ptp_uv_provisional": r["decision_median_ptp_as_loaded_uv_provisional"],
            "feedback_median_ptp_uv_provisional": r["feedback_median_ptp_as_loaded_uv_provisional"],
        })
    queue.sort(key=lambda x: (x["review_priority"], x["person"], x["channel"]))
    channel_counts = [{"channel": ch, **dict(sorted(counts.items()))}
                      for ch, counts in sorted(by_ch.items(),
                          key=lambda item: (-item[1]["with_raw_flags"], item[0]))]
    summary = {
        "status": "READ_ONLY_DESCRIPTIVE_REVIEW_QUEUE_NOT_BAD_CHANNEL_CLASSIFICATION",
        "participants": len({x["person"] for x in queue}),
        "participant_channels": len(queue),
        "priority_counts": {str(p): label_counts[p] for p in range(1, 6)},
        "per_channel": channel_counts,
        "priority_definition": {
            "1": "Repeated flatness, or nonfrontal extreme amplitude in >=20 trials of either task",
            "2": "As-loaded warning recurring across both tasks",
            "3": "Other as-loaded warning",
            "4": "Only post-reference warning",
            "5": "No warning",
        },
        "notes": [
            "Priority is ordering for human review, not electrode classification.",
            "Frontal large amplitudes can arise from eye activity and do not imply a bad electrode.",
            "Post-reference anomaly is not proof that common-average referencing damaged data.",
            "Physical amplitude calibration is not independently established; microvolt thresholds are provisional.",
            "No ICA fitted, channels dropped, trials dropped, or EEG files modified.",
        ],
    }
    return queue, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("outputs/eeg_quality_assessment/aggregate_preica/channel_review.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/eeg_quality_assessment/preica_triage"))
    args = parser.parse_args()
    if args.output_dir.resolve() == args.input.parent.resolve():
        parser.error("Output directory must differ from aggregate input directory")
    rows = read_audit(args.input)
    queue, summary = triage(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = args.output_dir / "channel_review_queue.csv"
    with queue_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    (args.output_dir / "review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUCCESS: before-ICA human-review queue created; no EEG or ICA modified.")
    print("Participants:", summary["participants"], "| channels:", summary["participant_channels"])
    print("Review priority counts:", summary["priority_counts"])
    print("Most frequently flagged channels (as loaded):")
    for entry in summary["per_channel"][:10]:
        print(" ", entry["channel"], "raw=", entry["with_raw_flags"],
              "recurring=", entry["recurring_raw_flags"])
    print("\nPriority 1/2 review candidates (first 20):")
    for r in [x for x in queue if x["review_priority"] <= 2][:20]:
        print(" ", r["person"], r["channel"], "P" + str(r["review_priority"]), r["reason_tags"])
    print("\nSaved:", queue_path)
    print("Saved:", args.output_dir / "review_summary.json")


if __name__ == "__main__":
    main()

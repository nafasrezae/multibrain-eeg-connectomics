#!/usr/bin/env python3
"""Read-only reconciliation of ds007471 EEG markers with paired behaviour.

Diagnostic only: this script DOES NOT select epochs or align the behavioural
trial ordinal to an EEG candidate unless an independent mapping is verified.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def marker_code(value: str) -> str:
    match = re.fullmatch(r"\s*S\s*0*(\d+)\s*", value, re.IGNORECASE)
    return f"S{int(match.group(1))}" if match else value.strip()


def read_events(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"onset", "trial_type"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing onset/trial_type in {path}")
        events = []
        for line, row in enumerate(reader, 2):
            events.append({
                "time": float(row["onset"]),
                "code": marker_code(row["trial_type"]),
                "line": line,
            })
    if any(not (ev["time"] >= 0 and ev["time"] < float("inf")) for ev in events):
        raise ValueError("Invalid event timestamps")
    if any(events[i]["time"] > events[i + 1]["time"] for i in range(len(events) - 1)):
        raise ValueError("events.tsv is not in chronological order")
    return events


def read_behaviour(path: Path) -> tuple[list[dict], dict[int, dict]]:
    with path.open(encoding="utf-8-sig") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"Empty behavioural file: {path}")
    header = re.split(r"\s+", lines[0])
    required = {"ParticipantNumber", "BlockNumber", "TrialNumber", "ExperimentalCondition"}
    if not required.issubset(header):
        raise ValueError(f"Missing behavioural columns: {sorted(required - set(header))}")
    rows = []
    for line_no, line in enumerate(lines[1:], 2):
        cells = re.split(r"\s+", line)
        if len(cells) != len(header):
            raise ValueError(f"Malformed behavioural row {line_no}")
        rows.append(dict(zip(header, cells)))

    by_trial = defaultdict(list)
    by_block = defaultdict(list)
    for row in rows:
        trial = int(row["TrialNumber"])
        block = int(row["BlockNumber"])
        by_trial[trial].append(row)
        by_block[block].append(row)

    issues = []
    if len(by_trial) != 40:
        issues.append(f"expected_40_unique_behavioural_trials_found_{len(by_trial)}")
    for trial, entries in sorted(by_trial.items()):
        if len(entries) != 2 or len({r["ParticipantNumber"] for r in entries}) != 2:
            issues.append(f"trial_{trial}_not_two_distinct_participants")
        if len({r["BlockNumber"] for r in entries}) != 1:
            issues.append(f"trial_{trial}_different_blocks_across_participants")
        if len({r["ExperimentalCondition"] for r in entries}) != 1:
            issues.append(f"trial_{trial}_different_conditions_across_participants")
    for block, entries in sorted(by_block.items()):
        trials = {int(r["TrialNumber"]) for r in entries}
        if len(trials) != 5:
            issues.append(f"block_{block}_expected_5_unique_behavioural_trials_found_{len(trials)}")
        if len({r["ExperimentalCondition"] for r in entries}) != 1:
            issues.append(f"block_{block}_mixed_behavioural_conditions")

    blocks = {
        block: {
            "unique_trial_count": len({int(r["TrialNumber"]) for r in entries}),
            "conditions": sorted({int(r["ExperimentalCondition"]) for r in entries}),
        }
        for block, entries in sorted(by_block.items())
    }
    return rows, {"unique_trials": len(by_trial), "blocks": blocks, "issues": issues}


def audit(events: list[dict], behavioural_summary: dict) -> tuple[dict, list[dict]]:
    s1 = [ev for ev in events if ev["code"] == "S1"]
    if len(s1) != 1:
        raise ValueError(f"Expected exactly one test-section S1; found {len(s1)}")
    start = s1[0]["time"]
    before = [ev for ev in events if ev["time"] < start]
    test = [ev for ev in events if ev["time"] >= start]
    prior_counts = Counter(ev["code"] for ev in before)
    test_counts = Counter(ev["code"] for ev in test)

    # A test block ends at S107. Do not assume S10/S11 are unique block markers.
    blocks: dict[int, list[dict]] = defaultdict(list)
    block_idx = 1
    for ev in test:
        if ev["code"] == "S1":
            continue
        blocks[block_idx].append(ev)
        if ev["code"] == "S107":
            block_idx += 1

    candidates = []
    block_reports = []
    for block, entries in sorted(blocks.items()):
        if not entries:
            continue
        starts = [i for i, e in enumerate(entries) if e["code"] == "S105"]
        for index, loc in enumerate(starts):
            # Only markers until the next trial start or the block end belong
            # unambiguously to this candidate.
            stop = starts[index + 1] if index + 1 < len(starts) else len(entries)
            part = entries[loc:stop]
            ends = [e for e in part if e["code"] == "S106"]
            s2 = [e for e in part if e["code"] == "S2"]
            s3 = [e for e in part if e["code"] == "S3"]
            tone_left = sum(e["code"] == "S128" for e in part)
            tone_right = sum(e["code"] == "S4" for e in part)
            conditions = [e["code"] for e in entries[:loc] if e["code"] in {"S10", "S11"}]
            last_condition = conditions[-1] if conditions else None
            # This is a *candidate*, never an accepted test trial.
            issues = []
            if len(ends) != 1:
                issues.append(f"S106_count_{len(ends)}")
            if len(s2) != 1:
                issues.append(f"S2_count_{len(s2)}")
            if len(s3) != 1:
                issues.append(f"S3_count_{len(s3)}")
            if tone_left < 5:
                issues.append("fewer_than_5_S128")
            if last_condition is None:
                issues.append("condition_marker_missing")
            candidates.append({
                "candidate_id": len(candidates) + 1,
                "marker_block": block,
                "start_seconds": entries[loc]["time"],
                "end_S106_seconds": ends[0]["time"] if len(ends) == 1 else "",
                "last_condition_marker": last_condition or "",
                "S2_count": len(s2),
                "S3_count": len(s3),
                "S106_count": len(ends),
                "S128_count": tone_left,
                "S4_count": tone_right,
                "diagnostic_status": "markers_present" if not issues else "needs_review",
                "issues": ";".join(issues),
            })

        expected = behavioural_summary["blocks"].get(block, {})
        per_block = [x for x in candidates if x["marker_block"] == block]
        condition_markers = Counter(e["code"] for e in entries if e["code"] in {"S10", "S11"})
        block_reports.append({
            "marker_block": block,
            "S105": sum(e["code"] == "S105" for e in entries),
            "S106": sum(e["code"] == "S106" for e in entries),
            "S107": sum(e["code"] == "S107" for e in entries),
            "candidate_with_S106": sum(x["S106_count"] == 1 for x in per_block),
            "candidate_with_both_performances": sum(x["S2_count"] == 1 and x["S3_count"] == 1 for x in per_block),
            "condition_marker_counts": dict(condition_markers),
            "behavioural_unique_trials": expected.get("unique_trial_count"),
            "behavioural_conditions": expected.get("conditions"),
        })

    closed = [c for c in candidates if c["S106_count"] == 1]
    warnings = []
    if len(test_counts) and test_counts["S107"] != 8:
        warnings.append(f"expected_8_test_block_ends_found_{test_counts['S107']}")
    if len(closed) != 40:
        warnings.append(f"expected_40_closed_marker_candidates_found_{len(closed)}")
    if len(candidates) != 40:
        warnings.append(f"expected_40_trial_starts_found_{len(candidates)}")
    if behavioural_summary["issues"]:
        warnings.append("behavioural_table_has_inconsistencies")
    if any(x["S105"] != 5 or x["S106"] != 5 for x in block_reports[:8]):
        warnings.append("not_exactly_five_S105_and_S106_per_test_block")
    if any(c["diagnostic_status"] != "markers_present" for c in candidates):
        warnings.append("some_candidates_have_missing_or_duplicate_markers")
    # This is a structural check only, NOT proof of one-to-one behaviour/EEG mapping.
    report = {
        "test_start_S1_seconds": start,
        "before_S1_counts": dict(sorted(prior_counts.items())),
        "at_or_after_S1_counts": dict(sorted(test_counts.items())),
        "behaviour": behavioural_summary,
        "test_block_summaries": block_reports,
        "candidate_start_count": len(candidates),
        "candidate_with_one_S106_count": len(closed),
        "warnings": warnings,
        "behaviour_to_EEG_trial_mapping_verified": False,
        "approved_for_epoching": False,
        "approval_note": "No automatic ordinal matching or deletion of extra EEG candidates.",
    }
    return report, candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("v1.0.0"))
    parser.add_argument("--pair", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_inventory"))
    args = parser.parse_args()
    if args.pair < 1:
        parser.error("--pair must be positive")
    subject = f"sub-{args.pair:02d}"
    base = args.dataset_root / subject
    events_path = base / "eeg" / f"{subject}_task-jointaction_events.tsv"
    behaviour_path = base / "beh" / f"{subject}_task-jointaction_beh.tsv"
    if not events_path.is_file():
        raise FileNotFoundError(events_path)
    if not behaviour_path.is_file():
        raise FileNotFoundError(behaviour_path)

    events = read_events(events_path)
    behaviour_rows, behaviour_summary = read_behaviour(behaviour_path)
    report, candidates = audit(events, behaviour_summary)
    report["pair"] = subject
    report["event_file"] = str(events_path.resolve())
    report["behaviour_file"] = str(behaviour_path.resolve())
    report["behaviour_row_count"] = len(behaviour_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{subject}_trial_reconciliation.json"
    csv_path = args.output_dir / f"{subject}_marker_candidates.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        if candidates:
            writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
            writer.writeheader()
            writer.writerows(candidates)

    print(f"PAIR: {subject}")
    print(f"Test S1 onset: {report['test_start_S1_seconds']:.3f} s")
    print("Marker counts before/after S1:")
    for code in ("S105", "S106", "S107", "S10", "S11", "S2", "S3"):
        print(f"  {code}: before={report['before_S1_counts'].get(code, 0)} "
              f"after={report['at_or_after_S1_counts'].get(code, 0)}")
    print(f"Behaviour: {len(behaviour_rows)} rows, "
          f"{behaviour_summary['unique_trials']} unique joint trials")
    print("Block | Starts | Ends | One-end candidates | Both-performance candidates | Beh trials | Beh cond")
    for block in report["test_block_summaries"]:
        print(f"  {block['marker_block']:>2}  |  {block['S105']:>3}  | "
              f" {block['S106']:>3} | {block['candidate_with_S106']:>3} "
              f"| {block['candidate_with_both_performances']:>3} "
              f"| {str(block['behavioural_unique_trials']):>3} "
              f"| {block['behavioural_conditions']}")
    print("Diagnostic marker candidates:", len(candidates))
    print("Candidates with exactly one S106:", report["candidate_with_one_S106_count"])
    print("Warnings:", report["warnings"] or "none")
    print("Automatic behaviour-to-EEG matching: DISABLED")
    print("Approved for epoching: NO (awaits alignment validation)")
    print("Saved JSON:", json_path.resolve())
    print("Saved CSV:", csv_path.resolve())


if __name__ == "__main__":
    main()

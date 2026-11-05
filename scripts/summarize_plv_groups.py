#!/usr/bin/env python3
"""Read-only descriptive summary of exploratory ds007822 PLV across triads.

Each triad contributes equally to descriptive across-group summaries;
trials and brain-pairs are NOT treated as independent replicates.
No group-level significance tests, p-values, or causal claims are made.

Input: JSON outputs saved by scripts/run_plv_baseline.py.
Output: CSV and JSON descriptive summaries outside the input folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

TASKS = ("pddecision", "pdfeedback")
PAIRS = ("S01-S02", "S01-S03", "S02-S03")
EXPECTED_PAIRS = [[0, 1], [0, 2], [1, 2]]


def _three_floats(values: object, *, field: str, plv: bool = False) -> list[float]:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{field}: expected three numeric values")
    try:
        numbers = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: invalid numeric value") from exc
    if not all(math.isfinite(x) for x in numbers):
        raise ValueError(f"{field}: non-finite numeric value")
    if plv and not all(0 <= x <= 1 for x in numbers):
        raise ValueError(f"{field}: PLV outside [0, 1]")
    return numbers


def _read_report(path: Path, group: str, task: str,
                 band: str, channel_set: str, qc_mode: str) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    for field, expected in {
        "dataset": "ds007822",
        "group": group,
        "task": task,
        "band": band,
        "channel_set": channel_set,
        "qc_mode": qc_mode,
    }.items():
        if report.get(field) != expected:
            raise ValueError(f"{path}: {field} mismatch: {report.get(field)!r}")
    if report.get("brain_pairs") != EXPECTED_PAIRS:
        raise ValueError(f"{path}: unexpected brain pair mapping")
    if report.get("synchronization", {}).get("sample_level_independently_verified") is True:
        raise ValueError(f"{path}: unexpected synchronization audit status; review pipeline")
    if report.get("amplitude_scale", {}).get("physical_calibration_independently_verified") is True:
        raise ValueError(f"{path}: unexpected calibration status; review pipeline")

    n = report.get("observed_trial_count")
    trial_ids = report.get("retained_trial_ids")
    if not isinstance(n, int) or not 0 <= n <= 40:
        raise ValueError(f"{path}: invalid retained count")
    if not isinstance(trial_ids, list) or len(trial_ids) != n or len(set(trial_ids)) != n:
        raise ValueError(f"{path}: retained trial IDs disagree with count")

    shuffle = report.get("partner_shuffle", {})
    eligible = shuffle.get("n_eligible_trials")
    permutations = shuffle.get("permutations")
    if not isinstance(eligible, int) or not 0 <= eligible <= n:
        raise ValueError(f"{path}: invalid eligible trial count")
    if not isinstance(permutations, int) or permutations < 1:
        raise ValueError(f"{path}: no valid shuffle control")

    observed = _three_floats(
        report.get("observed_mean_inter_by_brain_pair"),
        field="observed_mean_inter_by_brain_pair", plv=True,
    )
    matched = _three_floats(
        shuffle.get("matched_observed_mean_inter"),
        field="matched_observed_mean_inter", plv=True,
    )
    null = _three_floats(
        shuffle.get("null_mean_inter"), field="null_mean_inter", plv=True,
    )
    delta = _three_floats(
        shuffle.get("descriptive_observed_minus_null"),
        field="descriptive_observed_minus_null",
    )
    if any(abs((a - b) - c) > 1e-6 for a, b, c in zip(matched, null, delta)):
        raise ValueError(f"{path}: stored observed-minus-control is inconsistent")
    if eligible < 3:
        raise ValueError(f"{path}: fewer than three shuffle-eligible trials")
    intra = _three_floats(
        report.get("observed_mean_intra_by_brain"),
        field="observed_mean_intra_by_brain", plv=True,
    )

    return {
        "group": group,
        "task": task,
        "retained_trials": n,
        "eligible_control_trials": eligible,
        "shuffles": permutations,
        "channels_per_brain": int(report["channels_per_brain"]),
        "mean_intra_three_brains": statistics.mean(intra),
        "mean_inter_three_pairs_all_retained": statistics.mean(observed),
        "mean_inter_three_pairs_matched": statistics.mean(matched),
        "mean_inter_three_pairs_shuffle": statistics.mean(null),
        "mean_delta_three_pairs": statistics.mean(delta),
        "by_pair": [
            {
                "pair": pair,
                "mean_inter_all_retained": observed[i],
                "matched_observed": matched[i],
                "shuffled_control": null[i],
                "delta_matched_minus_shuffle": delta[i],
            }
            for i, pair in enumerate(PAIRS)
        ],
    }


def summarize(input_dir: Path, groups: list[str], *, band: str,
              channel_set: str, qc_mode: str) -> tuple[list[dict], dict]:
    if len(set(groups)) != len(groups):
        raise ValueError("Duplicate group IDs")

    all_rows: list[dict] = []
    for group in groups:
        for task in TASKS:
            file = input_dir / f"{group}_{task}_{band}_{channel_set}_{qc_mode}.json"
            if not file.is_file():
                raise FileNotFoundError(f"Missing report: {file}")
            all_rows.append(_read_report(file, group, task, band, channel_set, qc_mode))

    expected_channels = {row["channels_per_brain"] for row in all_rows}
    if len(expected_channels) != 1:
        raise ValueError("Channel counts differ between reports; cannot compare directly")
    permutations = {row["shuffles"] for row in all_rows}
    if len(permutations) != 1:
        raise ValueError("Shuffle counts differ between reports; rerun consistently")

    group_summary = {}
    for task in TASKS:
        task_rows = [row for row in all_rows if row["task"] == task]
        deltas = [row["mean_delta_three_pairs"] for row in task_rows]
        group_summary[task] = {
            "number_of_independent_triads": len(task_rows),
            "total_retained_trials_NOT_independent": sum(row["retained_trials"] for row in task_rows),
            "total_control_eligible_trials_NOT_independent": sum(
                row["eligible_control_trials"] for row in task_rows
            ),
            "retained_trials_min": min(row["retained_trials"] for row in task_rows),
            "retained_trials_max": max(row["retained_trials"] for row in task_rows),
            "triad_equal_weighted_mean_delta": statistics.mean(deltas),
            "triad_equal_weighted_median_delta": statistics.median(deltas),
            "triads_with_positive_mean_delta": sum(d > 0 for d in deltas),
            "triads_with_negative_mean_delta": sum(d < 0 for d in deltas),
            "triad_equal_weighted_mean_intra": statistics.mean(
                row["mean_intra_three_brains"] for row in task_rows
            ),
            "triad_equal_weighted_mean_inter_all_retained": statistics.mean(
                row["mean_inter_three_pairs_all_retained"] for row in task_rows
            ),
            "triad_equal_weighted_mean_inter_matched_control_subset": statistics.mean(
                row["mean_inter_three_pairs_matched"] for row in task_rows
            ),
            "triad_equal_weighted_mean_shuffle_control": statistics.mean(
                row["mean_inter_three_pairs_shuffle"] for row in task_rows
            ),
            "per_pair_equal_group_mean_delta": {
                pair: statistics.mean(row["by_pair"][i]["delta_matched_minus_shuffle"] for row in task_rows)
                for i, pair in enumerate(PAIRS)
            },
        }
    report = {
        "study_status": "EXPLORATORY_DESCRIPTIVE_ONLY_NO_P_VALUES",
        "dataset": "ds007822",
        "band": band,
        "channel_set": channel_set,
        "qc_mode": qc_mode,
        "n_shuffles_per_triad": next(iter(permutations)),
        "groups": groups,
        "n_groups": len(groups),
        "task_summaries": group_summary,
        "limitations": [
            "Group/triad is the independent unit; trials and participant pairs are nested.",
            "Matched control uses a subset of retained trials; never compare matched and unmatched averages.",
            "Averages over three brain pairs are descriptive, not extra independent samples.",
            "20 shuffle replicates are insufficient for final inferential conclusions.",
            "Decision and feedback differ in epoch length and potentially retained trial IDs.",
            "QC thresholds and omitted channels were explored using these data.",
            "Device-to-device sample synchronization and physical calibration remain unverified.",
            "This script does not claim group statistical significance or cooperation effects.",
        ],
    }
    return all_rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/plv_exploratory"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/plv_exploratory/group_summary"))
    parser.add_argument("--band", default="alpha")
    parser.add_argument("--channel-set", default="nonfrontal")
    parser.add_argument("--qc-mode", default="clean")
    parser.add_argument("--groups", nargs="+", default=[f"G{i:02d}" for i in range(1, 12)])
    args = parser.parse_args()

    rows, summary = summarize(
        args.input_dir, args.groups,
        band=args.band, channel_set=args.channel_set, qc_mode=args.qc_mode,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.band}_{args.channel_set}_{args.qc_mode}"
    group_csv = args.output_dir / f"{prefix}_triads.csv"
    pair_csv = args.output_dir / f"{prefix}_brain_pairs.csv"
    json_file = args.output_dir / f"{prefix}_summary.json"

    fields = [
        "group", "task", "retained_trials", "eligible_control_trials",
        "shuffles", "channels_per_brain", "mean_intra_three_brains",
        "mean_inter_three_pairs_all_retained", "mean_inter_three_pairs_matched",
        "mean_inter_three_pairs_shuffle", "mean_delta_three_pairs",
    ]
    with group_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fields})

    pair_fields = [
        "group", "task", "pair", "retained_trials", "eligible_control_trials",
        "matched_observed", "shuffled_control", "delta_matched_minus_shuffle",
    ]
    with pair_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=pair_fields)
        writer.writeheader()
        for row in rows:
            for pair in row["by_pair"]:
                writer.writerow({
                    "group": row["group"], "task": row["task"],
                    "retained_trials": row["retained_trials"],
                    "eligible_control_trials": row["eligible_control_trials"],
                    **{key: pair[key] for key in (
                        "pair", "matched_observed", "shuffled_control",
                        "delta_matched_minus_shuffle"
                    )},
                })

    json_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    print("SUCCESS: exploratory triad-level PLV summary created.")
    print("Unique independent triads:", len(args.groups))
    print("No p-values or causality claims calculated.")
    for task, s in summary["task_summaries"].items():
        print("\n" + task)
        print("  Retained trials (nested, not independent):", s["total_retained_trials_NOT_independent"])
        print("  Control-eligible trials:", s["total_control_eligible_trials_NOT_independent"])
        print("  Mean observed-minus-control, equal triad weight:",
              f"{s['triad_equal_weighted_mean_delta']:+.6f}")
        print("  Positive/negative triad means:",
              s["triads_with_positive_mean_delta"], "/",
              s["triads_with_negative_mean_delta"])
        print("  Trial retention range:", s["retained_trials_min"], "to", s["retained_trials_max"])
    print("\nSaved:", group_csv)
    print("Saved:", pair_csv)
    print("Saved:", json_file)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute length-matched (3 s) exploratory EEG PLV and triad-level contrasts.

READ ONLY for source EEG/model; outputs are new and write-once.
The 3-s decision crop is centered, feedback uses full 3-s epoch.
This does not validate event anchors, clock sync, or ICA approvals.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.preprocessing.provisional_contract import POLICY, TASKS, sha256_file
from run_pd_provisional_plv import BANDS, calculate_plv, read_group_task

GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
STATUS = "EXPLORATORY_MATCHED3S_UNREVIEWED_ICA_NOT_NEURAL_INFERENCE"
LABELS = ("intra", "inter")
COLUMNS = ("group", "task", "band", "trial_count", "channels_per_brain",
           "intra_s01", "intra_s02", "intra_s03", "inter_s01_s02",
           "inter_s01_s03", "inter_s02_s03")
OUTPUT_DIR = Path("outputs/plv_ica_provisional") / f"{POLICY}_matched3s"
SOURCE_DIR = Path("data/derivatives/pd_ica_provisional") / POLICY


def matched_three_seconds(data: dict, task: str) -> tuple[dict, dict]:
    """Cut data before filtering to ensure the same duration and edge policy."""
    if task not in TASKS:
        raise ValueError("Unexpected task")
    sfreq = float(data["sfreq"])
    ns = int(round(3.0 * sfreq))
    if not np.isclose(ns, 3.0 * sfreq, rtol=0, atol=1e-8):
        raise ValueError("Nonintegral 3-s sample count")
    eeg = data["eeg_volts"]
    actual = int(eeg.shape[-1])
    expected = int(round((5.0 if task == "pddecision" else 3.0) * sfreq))
    if actual != expected or actual < ns:
        raise ValueError(f"Unexpected source epoch length for {task}: {actual}, expected {expected}")
    times = np.asarray(data["time_axis_s"], dtype=np.float64)
    if (times.shape != (actual,) or not np.isfinite(times).all() or
            not np.allclose(np.diff(times), 1.0 / sfreq, atol=1e-8, rtol=1e-6)):
        raise ValueError("Source time axis has invalid sampling intervals")
    start = (actual - ns) // 2 if task == "pddecision" else 0
    end = start + ns
    result = dict(data)
    result["eeg_volts"] = eeg[..., start:end].copy()
    result["time_axis_s"] = times[start:end].copy()
    return result, {
        "original_samples": actual,
        "start_sample_inclusive": start,
        "end_sample_exclusive": end,
        "selected_samples": ns,
        "window_seconds": 3.0,
        "original_window_seconds": actual / sfreq,
        "source_time_start_s_unverified_event_anchor": float(times[start]),
        "filtering_performed_after_crop": True,
    }


def run_group(source_root: Path, out_root: Path, group: str, channel_set: str) -> None:
    if group not in GROUPS or channel_set not in {"all", "nonfrontal"}:
        raise ValueError("Unknown group/channel_set")
    target = out_root / group
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    input_data = {}
    input_manifests = {}
    for task in TASKS:
        input_data[task], input_manifests[task] = read_group_task(source_root, group, task)
    if input_manifests[TASKS[0]] != input_manifests[TASKS[1]]:
        raise ValueError("Task manifests differ")
    for key in ("trial_ids", "participant_ids", "channel_names", "choice_patterns"):
        if not np.array_equal(input_data[TASKS[0]][key], input_data[TASKS[1]][key]):
            raise ValueError(f"Tasks do not match: {key}")
    matched = {t: matched_three_seconds(input_data[t], t) for t in TASKS}
    if matched[TASKS[0]][0]["eeg_volts"].shape != matched[TASKS[1]][0]["eeg_volts"].shape:
        raise ValueError("Unequal lengths/shapes after matching")
    manifest_sha = sha256_file(source_root / group / f"{group}_provisional_manifest.json")

    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{group}-matched3s-", dir=out_root) as directory:
        stage = Path(directory)
        for task in TASKS:
            signal, crop = matched[task]
            for band in BANDS:
                arrays, meta = calculate_plv(signal, band=band, channel_set=channel_set)
                meta.update({
                    "status": STATUS,
                    "group": group, "task": task, "band": band,
                    "matching": crop,
                    "matched_between_tasks": True,
                    "window_equivalent_in_event_time": False,
                    "provisional_ica_manifest_sha256": manifest_sha,
                    "provisional_ica_policy": POLICY,
                    "statistical_inference_performed": False,
                    "common_stimulus_confounds_controlled": False,
                    "surrogates_performed": False,
                    "sample_level_synchronization_verified": False,
                    "phase_filtering_applied_after_matching": True,
                })
                stem = f"{group}_{task}_{band}_{channel_set}_matched3s"
                network_path = stage / f"{stem}.npz"
                np.savez_compressed(network_path, **arrays)
                meta["network_sha256"] = sha256_file(network_path)
                (stage / f"{stem}.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
        stage.rename(target)
    print(f"SUCCESS {group}: six matched-3s exploratory networks, {len(signal['trial_ids'])} paired trials")


def audit_all(out_root: Path, channel_set: str) -> list[dict]:
    if channel_set not in {"nonfrontal", "all"}:
        raise ValueError("Invalid channel set")
    nch = 16 if channel_set == "nonfrontal" else 19
    records = []
    for group in GROUPS:
        ids_by_task = {}
        manifest_sha = None
        for task in TASKS:
            for band in BANDS:
                stem = f"{group}_{task}_{band}_{channel_set}_matched3s"
                npz_path = out_root / group / f"{stem}.npz"
                meta_path = out_root / group / f"{stem}.json"
                if not npz_path.is_file() or not meta_path.is_file():
                    raise FileNotFoundError(f"Missing matched PLV: {stem}")
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                crop = m["matching"]
                if (m.get("status") != STATUS or m.get("group") != group or
                        m.get("task") != task or m.get("band") != band or
                        m.get("channel_set") != channel_set or
                        m.get("n_channels_per_brain") != nch or
                        m.get("provisional_ica_policy") != POLICY or
                        m.get("phase_filtering_applied_after_matching") is not True or
                        m.get("sample_level_synchronization_verified") is not False or
                        m.get("surrogates_performed") is not False or
                        m.get("window_equivalent_in_event_time") is not False or
                        crop.get("selected_samples") != 900 or
                        crop.get("window_seconds") != 3.0 or
                        crop.get("original_samples") != (1500 if task == "pddecision" else 900) or
                        crop.get("start_sample_inclusive") != (300 if task == "pddecision" else 0) or
                        crop.get("end_sample_exclusive") != (1200 if task == "pddecision" else 900) or
                        m.get("trial_count") != 40):
                    raise ValueError(f"Invalid matched3s metadata: {stem}")
                if sha256_file(npz_path) != m.get("network_sha256"):
                    raise ValueError(f"Network hash mismatch: {stem}")
                sha = m.get("provisional_ica_manifest_sha256")
                if not isinstance(sha, str) or len(sha) != 64:
                    raise ValueError(f"Missing source manifest hash: {stem}")
                if manifest_sha is None:
                    manifest_sha = sha
                elif manifest_sha != sha:
                    raise ValueError(f"Source manifest changed across networks: {group}")
                with np.load(npz_path, allow_pickle=False) as z:
                    n = m["trial_count"]
                    nodes = 3 * nch
                    if (z["full_plv"].shape != (n, 3, nch, 3, nch) or
                            z["supra"].shape != (n, nodes, nodes) or
                            z["mean_intra_per_trial"].shape != (n, 3) or
                            z["mean_inter_per_trial"].shape != (n, 3) or
                            z["trial_ids"].shape != (n,) or
                            z["channel_names"].shape != (nch,)):
                        raise ValueError(f"Unexpected array shapes: {stem}")
                    if not np.all(np.isfinite(z["supra"])) or not np.all((z["supra"] >= 0) & (z["supra"] <= 1)):
                        raise ValueError(f"Bad PLV values: {stem}")
                    if not np.allclose(z["supra"], z["supra"].swapaxes(-1, -2), rtol=0, atol=1e-10):
                        raise ValueError(f"Asymmetric PLV: {stem}")
                    if not np.allclose(z["supra"], z["full_plv"].reshape(n, nodes, nodes), rtol=0, atol=1e-12):
                        raise ValueError(f"Full/supra disagree: {stem}")
                    i = z["mean_intra_per_trial"].mean(axis=0)
                    e = z["mean_inter_per_trial"].mean(axis=0)
                    if (not np.allclose(i, m["mean_intra_plv_by_person"], atol=1e-10) or
                            not np.allclose(e, m["mean_inter_plv_by_pair"], atol=1e-10)):
                        raise ValueError(f"Means differ from stored arrays: {stem}")
                    ids = tuple(int(x) for x in z["trial_ids"])
                    if len(set(ids)) != n:
                        raise ValueError(f"Duplicate trial IDs: {stem}")
                    if task not in ids_by_task:
                        ids_by_task[task] = ids
                    elif ids_by_task[task] != ids:
                        raise ValueError(f"Trials differ across bands: {group}/{task}")
                records.append(dict(zip(COLUMNS, [group, task, band, m["trial_count"], nch,
                                                        *np.asarray(i).tolist(), *np.asarray(e).tolist()])))
        if ids_by_task[TASKS[0]] != ids_by_task[TASKS[1]]:
            raise ValueError(f"Trial IDs differ across tasks for {group}")
    if len(records) != 66:
        raise ValueError("Expected 66 networks")
    return records


def exact_paired_signflip(deltas: list[float] | np.ndarray) -> float:
    """Two-sided exact permutation p under 11 triad-level sign-exchangeability."""
    delta = np.asarray(deltas, dtype=float)
    if delta.shape != (11,) or not np.isfinite(delta).all():
        raise ValueError("Requires 11 finite triad-level paired differences")
    observed = abs(float(delta.mean()))
    flips = np.asarray(list(itertools.product((-1.0, 1.0), repeat=11)), dtype=float)
    simulated = abs((flips * delta).mean(axis=1))
    return float(np.mean(simulated >= observed - 1e-12))


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(rows) != 66:
        raise ValueError("Requires all 66 entries")
    by_key = {}
    for row in rows:
        key = (row["group"], row["task"], row["band"])
        if key in by_key:
            raise ValueError(f"Duplicate {key}")
        by_key[key] = row
    expected = {(g, t, b) for g in GROUPS for t in TASKS for b in BANDS}
    if set(by_key) != expected:
        raise ValueError("Incomplete 11x2x3 matrix")
    group_delta = []
    stats = []
    for band in BANDS:
        differences = {"intra": [], "inter": []}
        for group in GROUPS:
            d, f = (by_key[(group, task, band)] for task in TASKS)
            vals = {}
            for kind, columns in (("intra", COLUMNS[5:8]), ("inter", COLUMNS[8:11])):
                decision = float(np.mean([float(d[col]) for col in columns]))
                feedback = float(np.mean([float(f[col]) for col in columns]))
                vals[f"{kind}_decision"] = decision
                vals[f"{kind}_feedback"] = feedback
                vals[f"delta_{kind}"] = feedback - decision
                differences[kind].append(feedback - decision)
            group_delta.append({"group": group, "band": band, **vals})
        for kind in LABELS:
            x = np.asarray(differences[kind], dtype=float)
            stats.append({"band": band, "kind": kind,
                          "n_triads": len(x), "mean_feedback_minus_decision": float(x.mean()),
                          "median_feedback_minus_decision": float(np.median(x)),
                          "positive_triads": int(np.sum(x > 0)),
                          "negative_triads": int(np.sum(x < 0)),
                          "exact_two_sided_signflip_p_exploratory": exact_paired_signflip(x)})
    # Holm family-wise correction across the 6 predefined intra/inter x 3-band contrasts.
    ranked = sorted(range(len(stats)), key=lambda i: stats[i]["exact_two_sided_signflip_p_exploratory"])
    adjusted = 0.0
    for rank, i in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, (len(ranked) - rank) * stats[i]["exact_two_sided_signflip_p_exploratory"]))
        stats[i]["holm_adjusted_p_exploratory"] = adjusted
    return group_delta, stats


def write_summary(out_root: Path, channel_set: str, rows: list[dict], deltas: list[dict], stats: list[dict]) -> Path:
    destination = out_root / f"aggregate_{channel_set}"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    with tempfile.TemporaryDirectory(prefix=".matched-summary-", dir=out_root) as directory:
        stage = Path(directory)
        for filename, table in (("descriptive_plv_by_group_task_band.csv", rows),
                                ("triad_paired_deltas.csv", deltas),
                                ("exploratory_exact_signflip.csv", stats)):
            with (stage / filename).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        overview = {
            "status": STATUS, "policy": POLICY, "networks": 66,
            "triads": 11, "window_duration_seconds": 3.0,
            "decision_crop_sample_range_half_open": [300, 1200],
            "feedback_crop_sample_range_half_open": [0, 900],
            "statistical_method": "two-sided exact paired sign-flip on 11 triad means; Holm across 6 contrasts; purely exploratory",
            "source_eeg_reviewed": False,
            "physical_amplitude_calibration_verified": False,
            "sample_accurate_inter_device_synchronization_verified": False,
            "event_anchor_equivalence_verified": False,
            "common_event_and_trial_shuffled_surrogates_performed": False,
            "interpretation": "Statistical outputs do NOT establish between-brain neuronal coupling, and do not correct common events or device timing",
        }
        (stage / "overview.json").write_text(json.dumps(overview, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--channel-set", choices=("nonfrontal", "all"), default="nonfrontal")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--group", choices=GROUPS)
    choice.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        groups = GROUPS if args.all else (args.group,)
        if any((args.output_root / g).exists() for g in groups):
            parser.error("At least one output directory exists; no overwrite permitted")
        for g in groups:
            run_group(args.source_root, args.output_root, g, args.channel_set)
    if args.all or args.summarize_only:
        rows = audit_all(args.output_root, args.channel_set)
        deltas, stats = summarize(rows)
        output = write_summary(args.output_root, args.channel_set, rows, deltas, stats)
        print(f"SUCCESS: audited 66/66 matched 3-s PLV networks -> {output}")
        for item in stats:
            print(f"  {item['band']:5} {item['kind']:5} delta={item['mean_feedback_minus_decision']:+.4f} "
                  f"positive={item['positive_triads']}/11 "
                  f"p(exploratory)={item['exact_two_sided_signflip_p_exploratory']:.5f} "
                  f"Holm={item['holm_adjusted_p_exploratory']:.5f}")
        print("LIMITATION: unknown event-clock equivalence/common stimulus; this is NOT neural-coupling inference.")


if __name__ == "__main__":
    main()

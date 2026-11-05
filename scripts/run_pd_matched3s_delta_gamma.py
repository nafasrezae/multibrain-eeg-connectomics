#!/usr/bin/env python3
"""Add exploratory delta/gamma to the already computed matched-3s theta/alpha/beta PLV.

Write-once branch: does not alter existing 66 networks or provisional EEG.
A complete 5-band aggregate re-evaluates Holm across TEN intra/inter contrasts.
Delta (1-4 Hz) has only 1s effective data after original 1/low edge trims;
with 1 Hz high-pass in upstream EEG it is especially fragile. Gamma is EMG-prone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.connectivity.plv import plv_from_eeg
from multibrain_eeg_connectomics.connectivity.intra_brain import (
    extract_intra_brain_plv, mean_intra_brain_plv,
)
from multibrain_eeg_connectomics.connectivity.inter_brain import (
    extract_inter_brain_plv, mean_inter_brain_plv, brain_pair_indices,
)
from multibrain_eeg_connectomics.networks.multilayer import build_multilayer_network
from multibrain_eeg_connectomics.preprocessing.provisional_contract import POLICY, TASKS, sha256_file
from run_pd_provisional_plv import NONFRONTAL, read_group_task
import run_pd_provisional_matched3s_plv as matched

GROUPS = matched.GROUPS
COLUMNS = matched.COLUMNS
EXTRA_BANDS = {"delta": (1.0, 4.0), "gamma": (30.0, 45.0)}
ALL_BANDS = {"delta": EXTRA_BANDS["delta"], **dict(matched.BANDS), "gamma": EXTRA_BANDS["gamma"]}
STATUS = "EXPLORATORY_MATCHED3S_DELTA_GAMMA_UNREVIEWED_ICA"
SOURCE_DIR = matched.SOURCE_DIR
EXISTING_3BAND_DIR = matched.OUTPUT_DIR
OUTPUT_DIR = Path("outputs/plv_ica_provisional") / f"{POLICY}_matched3s_delta_gamma"


def effective_samples(sfreq: float, n_samples: int, band: tuple[float, float]) -> int:
    trim = int(math.ceil(sfreq / band[0]))
    value = n_samples - 2 * trim
    if value < 2:
        raise ValueError("Too few samples after PLV edge trimming")
    return value


def calculate_extra(data: dict, *, band: str, channel_set: str) -> tuple[dict, dict]:
    if band not in EXTRA_BANDS or channel_set not in {"all", "nonfrontal"}:
        raise ValueError("Invalid extra band or channel set")
    freq = EXTRA_BANDS[band]
    sfreq = float(data["sfreq"])
    names = [str(name) for name in data["channel_names"]]
    pick = [i for i, name in enumerate(names)
            if channel_set == "all" or name.upper() not in NONFRONTAL]
    eeg = np.asarray(data["eeg_volts"][:, :, pick, :], dtype=np.float64)
    if not (freq[1] < sfreq / 2):
        raise ValueError("Band must fall below Nyquist")
    n_effective = effective_samples(sfreq, eeg.shape[-1], freq)
    full = plv_from_eeg(eeg, sfreq=sfreq, band=freq, filter_order=4)
    supra = build_multilayer_network(full)
    intra = mean_intra_brain_plv(extract_intra_brain_plv(full))
    inter = mean_inter_brain_plv(extract_inter_brain_plv(full))
    n, brains, channels, _ = eeg.shape
    if (full.shape != (n, brains, channels, brains, channels) or
            supra.shape != (n, brains * channels, brains * channels) or
            not np.all(np.isfinite(supra)) or
            not np.allclose(supra, supra.swapaxes(-1, -2), atol=1e-10, rtol=0)):
        raise RuntimeError("Invalid computed PLV matrix")
    arrays = {
        "full_plv": full,
        "supra": supra,
        "mean_intra_per_trial": intra,
        "mean_inter_per_trial": inter,
        "trial_ids": data["trial_ids"],
        "participant_ids": data["participant_ids"],
        "channel_names": np.asarray([names[i] for i in pick], dtype=str),
        "choice_patterns": data["choice_patterns"],
    }
    meta = {
        "status": STATUS,
        "band": band,
        "band_hz": list(freq),
        "channel_set": channel_set,
        "chosen_channels": [names[i] for i in pick],
        "channel_selection_is_data_informed": channel_set == "nonfrontal",
        "n_brains": brains,
        "n_channels_per_brain": channels,
        "trial_count": n,
        "epoch_length_samples": eeg.shape[-1],
        "sampling_rate_hz": sfreq,
        "epochwise_filter": "4th order Butterworth SOS; zero-phase; per epoch",
        "phase": "Hilbert analytic signal; 1/lowest-band-Hz edge trim each side",
        "phase_samples_after_edge_trim": n_effective,
        "effective_phase_seconds": n_effective / sfreq,
        "delta_low_frequency_limit": band == "delta",
        "delta_caveat": "1 Hz upstream high-pass; 3s window and 1s trim on each side leave 1s; delta phase/PLV fragile" if band == "delta" else None,
        "gamma_emg_caveat": "Scalp/face muscle activity overlaps gamma; preliminary exploratory estimate" if band == "gamma" else None,
        "mean_intra_plv_by_person": intra.mean(axis=0).tolist(),
        "mean_inter_plv_by_pair": inter.mean(axis=0).tolist(),
        "inter_person_pairs": [list(pair) for pair in brain_pair_indices(3)],
        "no_trial_rejection_after_ica": True,
        "physical_calibration_verified": False,
        "surrogates_performed": False,
        "sample_level_synchronization_verified": False,
        "plv_is_not_evidence_of_social_neural_coupling": True,
        "statistical_inference_performed": False,
    }
    return arrays, meta


def run_group(source_root: Path, output_root: Path, group: str, channel_set: str) -> None:
    if group not in GROUPS or channel_set not in {"all", "nonfrontal"}:
        raise ValueError("Invalid group/channel set")
    destination = output_root / group
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    task_data = {}
    manifests = []
    for task in TASKS:
        source, manifest = read_group_task(source_root, group, task)
        task_data[task] = source
        manifests.append(manifest)
    if manifests[0] != manifests[1]:
        raise ValueError("Task manifests disagree")
    for key in ("trial_ids", "participant_ids", "channel_names", "choice_patterns"):
        if not np.array_equal(task_data[TASKS[0]][key], task_data[TASKS[1]][key]):
            raise ValueError(f"Task alignment mismatch: {key}")
    cropped = {task: matched.matched_three_seconds(task_data[task], task) for task in TASKS}
    if cropped[TASKS[0]][0]["eeg_volts"].shape != cropped[TASKS[1]][0]["eeg_volts"].shape:
        raise ValueError("Unequal matched EEG shapes")
    manifest_hash = sha256_file(source_root / group / f"{group}_provisional_manifest.json")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{group}-fiveband-stage-", dir=output_root) as tmp:
        stage = Path(tmp)
        for task in TASKS:
            data, crop = cropped[task]
            for band in EXTRA_BANDS:
                arrays, meta = calculate_extra(data, band=band, channel_set=channel_set)
                meta.update({
                    "group": group,
                    "task": task,
                    "matching": crop,
                    "matched_between_tasks": True,
                    "window_equivalent_in_event_time": False,
                    "phase_filtering_applied_after_matching": True,
                    "provisional_ica_manifest_sha256": manifest_hash,
                    "provisional_ica_policy": POLICY,
                    "statistical_inference_performed": False,
                })
                stem = f"{group}_{task}_{band}_{channel_set}_matched3s"
                npz = stage / f"{stem}.npz"
                np.savez_compressed(npz, **arrays)
                meta["network_sha256"] = sha256_file(npz)
                (stage / f"{stem}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    print(f"SUCCESS {group}: 4 new Delta/Gamma matched-3s exploratory PLV networks")


def audit_extras(output_root: Path, source_root: Path, channel_set: str,
                 *, groups: tuple[str, ...] = GROUPS, required_trials: int = 40) -> list[dict]:
    if channel_set not in {"nonfrontal", "all"}:
        raise ValueError("Invalid channel set")
    nch = 16 if channel_set == "nonfrontal" else 19
    rows = []
    for group in groups:
        manifest_path = source_root / group / f"{group}_provisional_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing original EEG source manifest: {group}")
        source_hash = sha256_file(manifest_path)
        task_ids = {}
        task_names = {}
        for task in TASKS:
            for band, freq in EXTRA_BANDS.items():
                stem = f"{group}_{task}_{band}_{channel_set}_matched3s"
                npz = output_root / group / f"{stem}.npz"
                jp = output_root / group / f"{stem}.json"
                if not npz.is_file() or not jp.is_file():
                    raise FileNotFoundError(f"Missing Delta/Gamma PLV: {stem}")
                meta = json.loads(jp.read_text(encoding="utf-8"))
                crop = meta.get("matching", {})
                expected_start = 300 if task == "pddecision" else 0
                effective = 300 if band == "delta" else 880
                if (meta.get("status") != STATUS or meta.get("group") != group or
                        meta.get("task") != task or meta.get("band") != band or
                        meta.get("band_hz") != list(freq) or
                        meta.get("channel_set") != channel_set or
                        meta.get("provisional_ica_policy") != POLICY or
                        meta.get("provisional_ica_manifest_sha256") != source_hash or
                        meta.get("phase_filtering_applied_after_matching") is not True or
                        meta.get("window_equivalent_in_event_time") is not False or
                        meta.get("sample_level_synchronization_verified") is not False or
                        meta.get("surrogates_performed") is not False or
                        meta.get("trial_count") != required_trials or
                        meta.get("n_channels_per_brain") != nch or
                        meta.get("epoch_length_samples") != 900 or
                        meta.get("sampling_rate_hz") != 300.0 or
                        meta.get("phase_samples_after_edge_trim") != effective or
                        crop.get("selected_samples") != 900 or
                        crop.get("start_sample_inclusive") != expected_start or
                        crop.get("end_sample_exclusive") != expected_start + 900 or
                        crop.get("window_seconds") != 3.0 or
                        crop.get("original_samples") != (1500 if task == "pddecision" else 900)):
                    raise ValueError(f"Invalid Delta/Gamma metadata: {stem}")
                if sha256_file(npz) != meta.get("network_sha256"):
                    raise ValueError(f"Delta/Gamma hash mismatch: {stem}")
                with np.load(npz, allow_pickle=False) as z:
                    n = required_trials
                    nodes = 3 * nch
                    if (set(z.files) != {"full_plv", "supra", "mean_intra_per_trial", "mean_inter_per_trial",
                                         "trial_ids", "participant_ids", "channel_names", "choice_patterns"} or
                            z["full_plv"].shape != (n, 3, nch, 3, nch) or
                            z["supra"].shape != (n, nodes, nodes) or
                            z["mean_intra_per_trial"].shape != (n, 3) or
                            z["mean_inter_per_trial"].shape != (n, 3) or
                            z["trial_ids"].shape != (n,) or
                            z["channel_names"].shape != (nch,) or
                            z["participant_ids"].shape != (3,) or
                            z["choice_patterns"].shape != (n,)):
                        raise ValueError(f"Invalid Delta/Gamma NPZ dimensions: {stem}")
                    if (not np.isfinite(z["supra"]).all() or
                            np.any((z["supra"] < 0) | (z["supra"] > 1)) or
                            not np.allclose(z["supra"], z["supra"].swapaxes(-1, -2), rtol=0, atol=1e-10) or
                            not np.allclose(z["supra"], z["full_plv"].reshape(n, nodes, nodes), rtol=0, atol=1e-12)):
                        raise ValueError(f"Invalid Delta/Gamma PLV values: {stem}")
                    ids = tuple(int(x) for x in z["trial_ids"])
                    names = tuple(str(x) for x in z["channel_names"])
                    if len(set(ids)) != n or len(set(names)) != nch:
                        raise ValueError(f"Duplicate trial/channel ID: {stem}")
                    if task in task_ids and task_ids[task] != ids:
                        raise ValueError(f"Misaligned trials across bands: {group}/{task}")
                    if task in task_names and task_names[task] != names:
                        raise ValueError(f"Misaligned channels across bands: {group}/{task}")
                    task_ids[task], task_names[task] = ids, names
                    if (tuple(map(str, z["participant_ids"])) != tuple(f"{group}S0{i}" for i in (1, 2, 3)) or
                            not np.allclose(z["mean_intra_per_trial"].mean(axis=0), meta["mean_intra_plv_by_person"], atol=1e-10) or
                            not np.allclose(z["mean_inter_per_trial"].mean(axis=0), meta["mean_inter_plv_by_pair"], atol=1e-10)):
                        raise ValueError(f"Invalid Delta/Gamma participant/means: {stem}")
                    im = z["mean_intra_per_trial"].mean(axis=0)
                    em = z["mean_inter_per_trial"].mean(axis=0)
                    rows.append(dict(zip(COLUMNS, [group, task, band, n, nch, *im.tolist(), *em.tolist()])))
        if task_ids[TASKS[0]] != task_ids[TASKS[1]]:
            raise ValueError(f"Decision/Feedback Delta/Gamma trial mismatch: {group}")
        if task_names[TASKS[0]] != task_names[TASKS[1]]:
            raise ValueError(f"Decision/Feedback Delta/Gamma channel mismatch: {group}")
    if len(rows) != len(groups) * 2 * len(EXTRA_BANDS):
        raise ValueError("Incomplete Delta/Gamma network count")
    return rows


def validate_cross_branch(extra_root: Path, old_root: Path, source_root: Path, channel_set: str) -> None:
    """Compare old and extra source identifiers, channels, tasks, and trial IDs."""
    for group in GROUPS:
        old_meta = old_root / group / f"{group}_pddecision_theta_{channel_set}_matched3s.json"
        new_meta = extra_root / group / f"{group}_pddecision_delta_{channel_set}_matched3s.json"
        old = json.loads(old_meta.read_text(encoding="utf-8"))
        new = json.loads(new_meta.read_text(encoding="utf-8"))
        source_sha = sha256_file(source_root / group / f"{group}_provisional_manifest.json")
        if (old.get("provisional_ica_manifest_sha256") != source_sha or
                new.get("provisional_ica_manifest_sha256") != source_sha):
            raise ValueError(f"Old/new PLV source provenance differs: {group}")
        for task in TASKS:
            a_path = old_root / group / f"{group}_{task}_theta_{channel_set}_matched3s.npz"
            b_path = extra_root / group / f"{group}_{task}_delta_{channel_set}_matched3s.npz"
            with np.load(a_path, allow_pickle=False) as a, np.load(b_path, allow_pickle=False) as b:
                for key in ("trial_ids", "participant_ids", "channel_names", "choice_patterns"):
                    if not np.array_equal(a[key], b[key]):
                        raise ValueError(f"Delta/Gamma and earlier bands not matched: {group}/{task}/{key}")


def summarize_five(records: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(records) != len(GROUPS) * len(TASKS) * len(ALL_BANDS):
        raise ValueError("Expected exactly 110 five-band networks")
    keyed = {}
    for r in records:
        k = (r["group"], r["task"], r["band"])
        if k in keyed:
            raise ValueError(f"Duplicate five-band network: {k}")
        keyed[k] = r
    expected = {(g, t, b) for g in GROUPS for t in TASKS for b in ALL_BANDS}
    if set(keyed) != expected:
        raise ValueError("Incomplete five-band group/task matrix")
    differences = []
    stats = []
    for band in ALL_BANDS:
        intra_deltas = []
        inter_deltas = []
        for group in GROUPS:
            dec, fb = (keyed[(group, t, band)] for t in TASKS)
            item = {"group": group, "band": band}
            for kind, columns, collector in (("intra", COLUMNS[5:8], intra_deltas),
                                             ("inter", COLUMNS[8:11], inter_deltas)):
                a = float(np.mean([float(dec[c]) for c in columns]))
                b = float(np.mean([float(fb[c]) for c in columns]))
                item[f"{kind}_decision"] = a
                item[f"{kind}_feedback"] = b
                item[f"delta_{kind}"] = b - a
                collector.append(b - a)
            differences.append(item)
        for kind, x in (("intra", intra_deltas), ("inter", inter_deltas)):
            arr = np.asarray(x, dtype=float)
            stats.append({
                "band": band, "kind": kind, "n_triads": 11,
                "mean_feedback_minus_decision": float(arr.mean()),
                "median_feedback_minus_decision": float(np.median(arr)),
                "positive_triads": int(np.sum(arr > 0)),
                "negative_triads": int(np.sum(arr < 0)),
                "exact_two_sided_signflip_p_exploratory": matched.exact_paired_signflip(arr),
            })
    ranked = sorted(range(len(stats)), key=lambda i: stats[i]["exact_two_sided_signflip_p_exploratory"])
    adjusted = 0.0
    for index, i in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, (len(stats) - index) * stats[i]["exact_two_sided_signflip_p_exploratory"]))
        stats[i]["holm_adjusted_p_exploratory"] = adjusted
    return differences, stats


def write_aggregate(output_root: Path, channel_set: str, rows: list[dict],
                    deltas: list[dict], stats: list[dict], old_root: Path) -> Path:
    destination = output_root / f"aggregate_{channel_set}"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    if (len(rows), len(deltas), len(stats)) != (110, 55, 10):
        raise ValueError("Incomplete five-band aggregation")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fiveband-aggregate-stage-", dir=output_root) as tmp:
        stage = Path(tmp)
        for filename, values in (("descriptive_plv_by_group_task_band.csv", rows),
                                 ("triad_paired_deltas.csv", deltas),
                                 ("exploratory_exact_signflip.csv", stats)):
            with (stage / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        overview = {
            "status": STATUS,
            "input_existing_threeband_root": str(old_root),
            "new_delta_gamma_output_root": str(output_root),
            "source_ica_policy": POLICY,
            "networks_total": 110,
            "networks_reused": 66,
            "networks_new": 44,
            "groups": 11, "tasks": list(TASKS),
            "bands_hz": {b: list(f) for b, f in ALL_BANDS.items()},
            "window_seconds": 3.0,
            "phase_samples_after_trim_delta": 300,
            "phase_samples_after_trim_gamma": 880,
            "paired_statistical_unit": "triad (n=11)",
            "statistical_method": "two-sided exact signflip; Holm across TEN exploratory comparisons (five bands x intra/inter)",
            "caveats": [
                "Delta 1-4 Hz is heavily affected by 1 Hz upstream high-pass and too few cycles in 3s epochs",
                "Gamma 30-45 Hz is highly vulnerable to remaining muscle activity (EMG)",
                "Existing ICA exclusion was provisional and not human approved",
                "Inter-device sample timing, event anchor equivalence and common-event confounds remain unverified",
                "No trial-shuffle or event-control surrogates performed; no neuronal coupling claims",
            ],
        }
        (stage / "overview.json").write_text(json.dumps(overview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stage.rename(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_DIR)
    parser.add_argument("--old-root", type=Path, default=EXISTING_3BAND_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--channel-set", choices=("nonfrontal", "all"), default="nonfrontal")
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--all", action="store_true")
    select.add_argument("--group", choices=GROUPS)
    select.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        chosen = GROUPS if args.all else (args.group,)
        if any((args.output_root / group).exists() for group in chosen):
            parser.error("Output group already exists; no overwrite permitted")
        for group in chosen:
            run_group(args.source_root, args.output_root, group, args.channel_set)
    if args.all or args.summarize_only:
        old_rows = matched.audit_all(args.old_root, args.channel_set)
        new_rows = audit_extras(args.output_root, args.source_root, args.channel_set)
        validate_cross_branch(args.output_root, args.old_root, args.source_root, args.channel_set)
        all_rows = old_rows + new_rows
        deltas, stats = summarize_five(all_rows)
        output = write_aggregate(args.output_root, args.channel_set, all_rows, deltas, stats, args.old_root)
        print(f"SUCCESS: {len(all_rows)}/110 five-band matched3s networks (66 existing + 44 new) -> {output}")
        for item in stats:
            print(f"  {item['band']:5s} {item['kind']:5s} delta={item['mean_feedback_minus_decision']:+.4f} "
                  f"positive={item['positive_triads']}/11 "
                  f"p={item['exact_two_sided_signflip_p_exploratory']:.5f} "
                  f"Holm10={item['holm_adjusted_p_exploratory']:.5f}")
        print("LIMITATIONS: Delta short effective window; Gamma EMG; ICA/timing/synchrony unverified. Exploratory only.")


if __name__ == "__main__":
    main()

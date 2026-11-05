#!/usr/bin/env python3
"""Audited, descriptive five-frequency-layer PLV multiplex from saved 3s networks.

Each frequency layer is already a 3-brain x 16-channel PLV adjacency.
The resulting [240,240] matrix is BLOCK DIAGONAL: no unmeasured
cross-frequency edge is invented. These are unreviewed, exploratory sources.

Read-only for all existing PLV and EEG data. Writes a separate, write-once
aggregate with per-band node strengths and mean multilayer adjacencies.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
TASKS = ("pddecision", "pdfeedback")
GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
BAND_HZ = {
    "delta": (1.0, 4.0), "theta": (4.0, 7.0),
    "alpha": (8.0, 13.0), "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
POLICY = "v1_eye0_p95_provisional"
OLD_STATUS = "EXPLORATORY_MATCHED3S_UNREVIEWED_ICA_NOT_NEURAL_INFERENCE"
NEW_STATUS = "EXPLORATORY_MATCHED3S_DELTA_GAMMA_UNREVIEWED_ICA"
DEFAULT_OLD = Path("outputs/plv_ica_provisional") / f"{POLICY}_matched3s"
DEFAULT_NEW = Path("outputs/plv_ica_provisional") / f"{POLICY}_matched3s_delta_gamma"
DEFAULT_MANIFEST = Path("data/derivatives/pd_ica_provisional") / POLICY
DEFAULT_OUT = Path("outputs/multilayer_ica_provisional") / f"{POLICY}_matched3s_5band_nonfrontal"

NETWORK_FIELDS = (
    "group", "task", "band", "trial_count", "nodes_per_layer",
    "intra_mean", "inter_mean", "mean_node_intra", "mean_node_inter",
)
NODE_FIELDS = (
    "group", "task", "band", "participant_id", "channel",
    "within_brain_strength_sum", "between_brain_strength_sum",
    "within_brain_mean_plv", "between_brain_mean_plv", "total_mean_plv",
)
DELTA_FIELDS = ("group", "band", "participant_id", "channel",
                "delta_intra_node_strength", "delta_inter_node_strength")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_network(*, group: str, task: str, band: str, channel_set: str,
                 old_root: Path, extra_root: Path, manifest_hash: str,
                 n_trials: int) -> dict:
    root = extra_root if band in ("delta", "gamma") else old_root
    stem = f"{group}_{task}_{band}_{channel_set}_matched3s"
    path = root / group / f"{stem}.npz"
    meta_path = root / group / f"{stem}.json"
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Missing source network or metadata: {stem}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (meta.get("status") != (NEW_STATUS if band in ("delta", "gamma") else OLD_STATUS)
            or meta.get("group") != group or meta.get("task") != task
            or meta.get("band") != band or meta.get("band_hz") != list(BAND_HZ[band])
            or meta.get("channel_set") != channel_set
            or meta.get("provisional_ica_policy") != POLICY
            or meta.get("provisional_ica_manifest_sha256") != manifest_hash
            or meta.get("trial_count") != n_trials
            or meta.get("n_brains") != 3
            or meta.get("n_channels_per_brain") != (16 if channel_set == "nonfrontal" else 19)
            or meta.get("epoch_length_samples") != 900
            or meta.get("phase_filtering_applied_after_matching") is not True
            or meta.get("sample_level_synchronization_verified") is not False
            or meta.get("surrogates_performed") is not False
            or meta.get("window_equivalent_in_event_time") is not False
            or meta.get("matching", {}).get("start_sample_inclusive") != (300 if task == "pddecision" else 0)
            or meta.get("matching", {}).get("selected_samples") != 900
            or meta.get("matching", {}).get("window_seconds") != 3.0):
        raise ValueError(f"Unverified/mismatched source metadata: {stem}")
    if sha256_file(path) != meta.get("network_sha256"):
        raise ValueError(f"Source network SHA256 mismatch: {stem}")
    nch = 16 if channel_set == "nonfrontal" else 19
    nodes = nch * 3
    with np.load(path, allow_pickle=False) as z:
        if not {"supra", "trial_ids", "participant_ids", "channel_names",
                "mean_intra_per_trial", "mean_inter_per_trial", "choice_patterns"}.issubset(z.files):
            raise ValueError(f"Required arrays missing: {stem}")
        matrices = np.asarray(z["supra"], dtype=np.float64)
        trial_ids = np.asarray(z["trial_ids"])
        choices = np.asarray(z["choice_patterns"])
        person_ids = np.asarray(z["participant_ids"])
        channels = np.asarray(z["channel_names"])
        intra_original = np.asarray(z["mean_intra_per_trial"], dtype=float)
        inter_original = np.asarray(z["mean_inter_per_trial"], dtype=float)
    if (matrices.shape != (n_trials, nodes, nodes)
            or trial_ids.shape != (n_trials,)
            or choices.shape != (n_trials,)
            or channels.shape != (nch,)
            or person_ids.shape != (3,)
            or intra_original.shape != (n_trials, 3)
            or inter_original.shape != (n_trials, 3)
            or len(set(map(int, trial_ids))) != n_trials
            or len(set(map(str, channels))) != nch
            or tuple(map(str, person_ids)) != tuple(f"{group}S0{x}" for x in (1, 2, 3))
            or tuple(map(str, channels)) != tuple(meta.get("chosen_channels", []))
            or not np.isfinite(matrices).all()
            or np.any((matrices < 0) | (matrices > 1))
            or not np.allclose(matrices, matrices.swapaxes(-1, -2), atol=1e-10, rtol=0)
            or not np.allclose(np.diagonal(matrices, axis1=1, axis2=2), 1, atol=1e-8)):
        raise ValueError(f"Invalid PLV arrays/identifiers: {stem}")
    return {"matrix": matrices.mean(axis=0), "trial_ids": tuple(map(int, trial_ids)),
            "choice_patterns": tuple(map(str, choices)),
            "participant_ids": tuple(map(str, person_ids)),
            "channel_names": tuple(map(str, channels)),
            "source_sha256": meta["network_sha256"],
            "intra_per_trial": intra_original, "inter_per_trial": inter_original}


def strength_metrics(matrix: np.ndarray, channel_names: tuple[str, ...],
                     group: str, task: str, band: str) -> tuple[list[dict], dict]:
    """Mean across edges, not across frequency or across (nonindependent) channels."""
    n = len(channel_names)
    if matrix.shape != (3*n, 3*n):
        raise ValueError("Unexpected 3-brain adjacency shape")
    clean = matrix.copy()
    np.fill_diagonal(clean, 0.0)
    node_rows = []
    for brain in range(3):
        sl = slice(brain*n, (brain+1)*n)
        for i, name in enumerate(channel_names):
            idx = brain*n+i
            intra_sum = float(clean[idx, sl].sum())
            inter_sum = float(clean[idx, :].sum() - intra_sum)
            node_rows.append({
                "group": group, "task": task, "band": band,
                "participant_id": f"{group}S0{brain+1}", "channel": name,
                "within_brain_strength_sum": intra_sum,
                "between_brain_strength_sum": inter_sum,
                "within_brain_mean_plv": intra_sum/(n-1),
                "between_brain_mean_plv": inter_sum/(2*n),
                "total_mean_plv": (intra_sum+inter_sum)/(3*n-1),
            })
    mean_intra = float(np.mean([r["within_brain_mean_plv"] for r in node_rows]))
    mean_inter = float(np.mean([r["between_brain_mean_plv"] for r in node_rows]))
    summary = {"group": group, "task": task, "band": band,
               "trial_count": "", "nodes_per_layer": 3*n,
               "intra_mean": mean_intra, "inter_mean": mean_inter,
               "mean_node_intra": mean_intra, "mean_node_inter": mean_inter}
    return node_rows, summary


def compute(*, old_root: Path, extra_root: Path, manifest_root: Path,
            groups: tuple[str, ...], n_trials: int, channel_set: str) -> tuple[list, list, list, dict]:
    if (not groups or len(set(groups)) != len(groups) or not set(groups).issubset(GROUPS)
            or channel_set not in {"nonfrontal", "all"} or n_trials < 1):
        raise ValueError("Invalid group/trial count/channel set")
    networks, nodes, differences, matrices = [], [], [], {}
    for group in groups:
        manifest_path = manifest_root / group / f"{group}_provisional_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Source ICA provenance manifest missing: {manifest_path}")
        original_hash = sha256_file(manifest_path)
        across_tasks = {}
        for task in TASKS:
            expected_ids = expected_people = expected_channels = expected_choices = None
            stacked = []
            prev_nodes = {}
            for band in BANDS:
                item = read_network(group=group, task=task, band=band,
                                    channel_set=channel_set, old_root=old_root,
                                    extra_root=extra_root, manifest_hash=original_hash,
                                    n_trials=n_trials)
                refs = (item["trial_ids"], item["participant_ids"], item["channel_names"], item["choice_patterns"])
                if expected_ids is None:
                    expected_ids, expected_people, expected_channels, expected_choices = refs
                elif refs != (expected_ids, expected_people, expected_channels, expected_choices):
                    raise ValueError(f"Misaligned trials/participants/channels: {group}/{task}/{band}")
                mean_matrix = item["matrix"]
                node_rows, summary = strength_metrics(mean_matrix, expected_channels, group, task, band)
                summary["trial_count"] = n_trials
                # The independently stored per-trial intra/inter means must agree.
                if (not np.allclose(np.mean(item["intra_per_trial"], axis=0).mean(),
                                    summary["intra_mean"], atol=1e-10, rtol=0)
                        or not np.allclose(np.mean(item["inter_per_trial"], axis=0).mean(),
                                           summary["inter_mean"], atol=1e-10, rtol=0)):
                    raise ValueError(f"Stored and derived PLV means disagree: {group}/{task}/{band}")
                networks.append(summary)
                nodes.extend(node_rows)
                prev_nodes[band] = node_rows
                stacked.append(mean_matrix)
            if task == TASKS[0]:
                across_tasks[group] = (expected_ids, expected_people, expected_channels, expected_choices)
            elif (expected_ids, expected_people, expected_channels, expected_choices) != across_tasks[group]:
                raise ValueError(f"Misaligned trials/participants/channels across tasks: {group}")
            stack = np.stack(stacked, axis=0)
            side = stack.shape[1]
            supra = np.zeros((5*side, 5*side), dtype=float)
            for k in range(5):
                supra[k*side:(k+1)*side, k*side:(k+1)*side] = stack[k]
            matrices[(group, task)] = (stack, supra, np.asarray(expected_ids),
                                       np.asarray(expected_people), np.asarray(expected_channels))
            across_tasks[(group, task)] = prev_nodes
        for band in BANDS:
            a = across_tasks[(group, TASKS[0])][band]
            b = across_tasks[(group, TASKS[1])][band]
            for dec, fb in zip(a, b):
                if (dec["participant_id"], dec["channel"]) != (fb["participant_id"], fb["channel"]):
                    raise ValueError("Node order differs across tasks")
                differences.append({
                    "group": group, "band": band, "participant_id": dec["participant_id"],
                    "channel": dec["channel"],
                    "delta_intra_node_strength": fb["within_brain_mean_plv"]-dec["within_brain_mean_plv"],
                    "delta_inter_node_strength": fb["between_brain_mean_plv"]-dec["between_brain_mean_plv"],
                })
    return networks, nodes, differences, matrices


def write_output(*, output_dir: Path, network_rows: list, node_rows: list,
                 node_deltas: list, matrices: dict, groups: tuple[str, ...],
                 channel_set: str, n_trials: int, old_root: Path, extra_root: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".multilayer-stage-", dir=output_dir.parent) as tmp:
        stage = Path(tmp)
        for filename, rows, fields in (
            ("band_network_metrics.csv", network_rows, NETWORK_FIELDS),
            ("node_strengths.csv", node_rows, NODE_FIELDS),
            ("paired_node_deltas.csv", node_deltas, DELTA_FIELDS),
        ):
            with (stage / filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        sha_files = {}
        for (group, task), (layers, supra, ids, people, channels) in matrices.items():
            filename = f"{group}_{task}_fiveband_mean_multiplex.npz"
            target = stage / filename
            np.savez_compressed(target, layer_adjacencies=layers,
                                supra_block_diagonal=supra,
                                frequency_layers=np.asarray(BANDS),
                                trial_ids=ids, participant_ids=people,
                                channel_names=channels)
            sha_files[filename] = sha256_file(target)
        meta = {
            "status": "EXPLORATORY_FIVE_FREQUENCY_LAYERS_NO_CROSS_FREQUENCY_EDGES",
            "groups": list(groups), "tasks": list(TASKS),
            "bands_hz": {b: list(BAND_HZ[b]) for b in BANDS},
            "channel_set": channel_set, "channels_per_brain": 16 if channel_set == "nonfrontal" else 19,
            "brains": 3, "frequency_layers": 5, "nodes_per_layer": (16 if channel_set == "nonfrontal" else 19)*3,
            "total_node_layers": (16 if channel_set == "nonfrontal" else 19)*15,
            "trials_per_group_task": n_trials,
            "adjacency_definition": "Mean of trial-wise PLV within each band; frequency block diagonal only",
            "inter_frequency_edges": "zero; not measured and not claimed absent physiologically",
            "node_strength_normalization": "intra / (channels_per_brain-1), inter / (2*channels_per_brain)",
            "source_existing_three_bands": str(old_root),
            "source_new_delta_gamma": str(extra_root),
            "npz_sha256": sha_files,
            "statistical_inference": "none; no nodewise inference or permutation test",
            "warnings": ["Unreviewed provisional ICA", "No validated device synchronization/event-clock alignment",
                         "Delta has only 1s effective phase after edge trim", "Gamma may contain scalp EMG",
                         "Frequency layers are NOT observed cross-frequency coupling"],
        }
        (stage / "overview.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--extra-root", type=Path, default=DEFAULT_NEW)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--channel-set", choices=("all", "nonfrontal"), default="nonfrontal")
    args = parser.parse_args()
    if args.channel_set == "all" and args.output_dir == DEFAULT_OUT:
        parser.error("For --channel-set all specify a distinct --output-dir (19-channel result)")
    if args.output_dir.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output_dir}")
    networks, nodes, changes, matrices = compute(old_root=args.old_root,
        extra_root=args.extra_root, manifest_root=args.manifest_root,
        groups=GROUPS, n_trials=40, channel_set=args.channel_set)
    destination = write_output(output_dir=args.output_dir, network_rows=networks,
        node_rows=nodes, node_deltas=changes, matrices=matrices,
        groups=GROUPS, channel_set=args.channel_set, n_trials=40,
        old_root=args.old_root, extra_root=args.extra_root)
    print(f"SUCCESS: 5-frequency-layer exploratory multiplex, {len(matrices)} group-task matrices -> {destination}")
    print(f"  Band rows: {len(networks)} | node rows: {len(nodes)} | paired node deltas: {len(changes)}")
    print("  Every 240x240 supra matrix has five diagonal 48x48 PLV layers; NO cross-frequency links inferred.")
    print("  Read-only original network data; no ICA approval or statistical inference.")


if __name__ == "__main__":
    main()

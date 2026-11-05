#!/usr/bin/env python3
"""Exploratory, write-once five-band weighted PLV topology analysis.

Reads saved 22 five-band group-task NPZs. Does NOT infer cross-band edges.
Metrics on each 48-node triad layer AND mean of three 16-node brain graphs:
mean weighted node strength, Onnela weighted clustering, weighted efficiency.
Analyses are descriptive with triad-level paired exploratory sign-flip tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
TASKS = ("pddecision", "pdfeedback")
GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
POLICY = "v1_eye0_p95_provisional_matched3s_5band_nonfrontal"
DEFAULT_SOURCE = Path("outputs/multilayer_ica_provisional") / POLICY
DEFAULT_OUTPUT = Path("outputs/topology_ica_provisional") / (POLICY + "_weighted_topology_v1")
METRICS = (
    "triad_mean_strength", "triad_weighted_clustering", "triad_global_efficiency",
    "mean_brain_strength", "mean_brain_weighted_clustering", "mean_brain_global_efficiency",
)
LAYER_FIELDS = ("group", "task", "band", *METRICS)
PERSON_FIELDS = ("group", "task", "band", "participant_id", "mean_strength", "weighted_clustering", "global_efficiency")
DELTA_FIELDS = ("group", "band", *("delta_" + m for m in METRICS))
STAT_FIELDS = ("band", "metric", "n_groups", "mean_delta", "median_delta", "positive_groups", "exact_signflip_p_two_sided", "holm30_p")


def sha256(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            dig.update(chunk)
    return dig.hexdigest()


def validate_matrix(a: np.ndarray, nodes: int) -> None:
    if (a.shape != (nodes, nodes) or not np.isfinite(a).all() or
            np.any(a < 0) or np.any(a > 1) or
            not np.allclose(a, a.T, rtol=0, atol=1e-10) or
            not np.allclose(np.diag(a), 1.0, rtol=0, atol=1e-8)):
        raise ValueError("Invalid PLV adjacency: expected symmetric [0,1], diagonal 1")


def graph_metrics(plv: np.ndarray) -> tuple[float, float, float]:
    """Return normalized mean strength, Onnela clustering, weighted efficiency.

    Edge weights are [0,1] PLV; diagonal 1 is excluded from all metrics.
    Onnela weighted clustering uses cube-root product per closed triangle,
    normalized by k_i(k_i-1), where k_i is binary positive-degree.
    Weighted shortest-path edge length is 1/PLV, absent edges infinite.
    Global efficiency mean is over ordered, non-self vertex pairs.
    """
    n = plv.shape[0]
    validate_matrix(plv, n)
    if n < 3:
        raise ValueError("At least three nodes required for clustering")
    w = plv.copy()
    np.fill_diagonal(w, 0.0)
    strength = float(w.sum() / (n * (n - 1)))
    k = (w > 0).sum(axis=1)
    cube_root = np.cbrt(w)
    triangle_intensity = np.diag((cube_root @ cube_root) @ cube_root)
    denominators = k * (k - 1)
    clustering_by_node = np.divide(triangle_intensity, denominators,
                                    out=np.zeros(n, dtype=np.float64), where=denominators > 0)
    clustering = float(clustering_by_node.mean())
    d = np.divide(1.0, w, out=np.full_like(w, np.inf), where=w > 0)
    np.fill_diagonal(d, 0.0)
    for middle in range(n):
        np.minimum(d, d[:, [middle]] + d[[middle], :], out=d)
    reciprocal = np.divide(1.0, d, out=np.zeros_like(d), where=(d > 0) & np.isfinite(d))
    efficiency = float(reciprocal.sum() / (n * (n - 1)))
    return strength, clustering, efficiency


def read_source(source: Path, groups: tuple[str, ...], channels: int = 16) -> tuple[list[dict], list[dict]]:
    overview_path = source / "overview.json"
    if not overview_path.is_file():
        raise FileNotFoundError(f"Missing source overview: {overview_path}")
    overview = json.loads(overview_path.read_text(encoding="utf-8"))
    if (overview.get("status") != "EXPLORATORY_FIVE_FREQUENCY_LAYERS_NO_CROSS_FREQUENCY_EDGES"
            or overview.get("frequency_layers") != 5
            or overview.get("channel_set") != "nonfrontal"
            or overview.get("channels_per_brain") != channels
            or overview.get("groups") != list(GROUPS)
            or overview.get("tasks") != list(TASKS)
            or overview.get("trials_per_group_task") != 40
            or overview.get("inter_frequency_edges") != "zero; not measured and not claimed absent physiologically"):
        raise ValueError("Unverified/incompatible upstream multilayer overview")
    hashes = overview.get("npz_sha256", {})
    if not isinstance(hashes, dict) or len(hashes) != 22:
        raise ValueError("Upstream NPZ manifest must list exactly 22 matrices")
    rows, persons = [], []
    expected_channels = None
    for group in groups:
        ids_ref = names_ref = trials_ref = None
        for task in TASKS:
            filename = f"{group}_{task}_fiveband_mean_multiplex.npz"
            path = source / filename
            if not path.is_file() or hashes.get(filename) != sha256(path):
                raise ValueError(f"Missing/mismatched source SHA256: {filename}")
            with np.load(path, allow_pickle=False) as npz:
                required = {"layer_adjacencies", "supra_block_diagonal", "frequency_layers",
                            "trial_ids", "participant_ids", "channel_names"}
                if not required.issubset(npz.files):
                    raise ValueError(f"Missing array fields: {filename}")
                layers = np.asarray(npz["layer_adjacencies"], dtype=np.float64)
                supra = np.asarray(npz["supra_block_diagonal"], dtype=np.float64)
                bands = tuple(map(str, npz["frequency_layers"]))
                ids = tuple(map(str, npz["participant_ids"]))
                names = tuple(map(str, npz["channel_names"]))
                trials = tuple(map(int, npz["trial_ids"]))
            n = channels * 3
            if (layers.shape != (5, n, n) or supra.shape != (5*n, 5*n)
                    or bands != BANDS
                    or ids != tuple(f"{group}S0{p}" for p in (1, 2, 3))
                    or len(names) != channels or len(set(names)) != channels
                    or len(trials) != 40 or len(set(trials)) != 40):
                raise ValueError(f"Wrong shape or identifiers: {filename}")
            if ids_ref is None:
                ids_ref, names_ref, trials_ref = ids, names, trials
            elif (ids, names, trials) != (ids_ref, names_ref, trials_ref):
                raise ValueError(f"Task misalignment: {group}")
            if expected_channels is None:
                expected_channels = names
            elif names != expected_channels:
                raise ValueError(f"Channel order differs across group/task: {group} {task}")
            for j, band in enumerate(BANDS):
                graph = layers[j]
                validate_matrix(graph, n)
                sl = slice(j*n, (j+1)*n)
                if not np.allclose(supra[sl, sl], graph, atol=1e-10, rtol=0):
                    raise ValueError(f"Supra block mismatch {filename} {band}")
                for other in range(5):
                    if other != j and np.any(supra[sl, other*n:(other+1)*n] != 0):
                        raise ValueError("Unexpected cross-frequency links in source multiplex")
                triad = graph_metrics(graph)
                within = []
                for p in range(3):
                    block = graph[p*channels:(p+1)*channels, p*channels:(p+1)*channels]
                    vals = graph_metrics(block)
                    within.append(vals)
                    persons.append({"group": group, "task": task, "band": band,
                                    "participant_id": ids[p], "mean_strength": vals[0],
                                    "weighted_clustering": vals[1], "global_efficiency": vals[2]})
                avg = np.mean(within, axis=0)
                rows.append({"group": group, "task": task, "band": band,
                             **dict(zip(METRICS, (*triad, *avg)))})
    return rows, persons


def exact_signflip_p(deltas: np.ndarray) -> float:
    vals = np.asarray(deltas, dtype=np.float64)
    if vals.ndim != 1 or len(vals) != 11 or not np.isfinite(vals).all():
        raise ValueError("Expected 11 paired, finite triad deltas")
    signs = np.array(list(itertools.product((-1, 1), repeat=11)), dtype=np.int8)
    distribution = np.abs((signs * vals).mean(axis=1))
    observed = abs(float(vals.mean()))
    return float(np.mean(distribution >= observed - 1e-12))


def holm(pvalues: list[float]) -> list[float]:
    count = len(pvalues)
    order = sorted(range(count), key=lambda i: pvalues[i])
    out = [1.0] * count
    maximum = 0.0
    for i, index in enumerate(order):
        maximum = max(maximum, min(1.0, (count - i) * pvalues[index]))
        out[index] = maximum
    return out


def paired_analysis(rows: list[dict], groups: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    items = {(r["group"], r["task"], r["band"]): r for r in rows}
    if len(items) != len(rows) or len(items) != len(groups)*10:
        raise ValueError("Missing/duplicate group-task-band metrics")
    deltas = []
    for group in groups:
        for band in BANDS:
            before, after = items[(group, TASKS[0], band)], items[(group, TASKS[1], band)]
            deltas.append({"group": group, "band": band,
                           **{"delta_" + m: after[m]-before[m] for m in METRICS}})
    statistics = []
    for band in BANDS:
        for metric in METRICS:
            values = np.asarray([r["delta_"+metric] for r in deltas if r["band"] == band], dtype=float)
            if len(values) != 11:
                # The exact sign-flip is intentionally defined for the 11-triad full data set.
                raise ValueError("All 11 triads required for exploratory exact tests")
            statistics.append({"band": band, "metric": metric, "n_groups": 11,
                               "mean_delta": float(values.mean()), "median_delta": float(np.median(values)),
                               "positive_groups": int(np.count_nonzero(values > 0)),
                               "exact_signflip_p_two_sided": exact_signflip_p(values)})
    corrected = holm([r["exact_signflip_p_two_sided"] for r in statistics])
    for row, p in zip(statistics, corrected):
        row["holm30_p"] = p
    return deltas, statistics


def publish(output: Path, source: Path, groups: tuple[str, ...], rows: list[dict],
            persons: list[dict], deltas: list[dict], tests: list[dict]) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing topology output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".topology-stage-", dir=output.parent) as folder:
        stage = Path(folder)
        for filename, data, fields in (
            ("band_topology.csv", rows, LAYER_FIELDS),
            ("participant_within_brain_topology.csv", persons, PERSON_FIELDS),
            ("paired_triad_topology_deltas.csv", deltas, DELTA_FIELDS),
            ("exploratory_topology_signflip_holm30.csv", tests, STAT_FIELDS),
        ):
            with (stage / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(data)
        overview = {
            "status": "EXPLORATORY_TOPOLOGY_OF_FIVE_BAND_MEAN_PLV_NO_INTERLAYER_EDGES",
            "source": str(source), "source_overview_sha256": sha256(source / "overview.json"),
            "groups": list(groups), "bands": list(BANDS), "tasks": list(TASKS),
            "network_nodes": 48, "within_brain_nodes": 16,
            "rows": {"band_topology": len(rows), "participant_topology": len(persons),
                     "paired_deltas": len(deltas), "exploratory_tests": len(tests)},
            "methods": {
                "node_strength": "sum(nonself PLV)/(n-1); mean over nodes",
                "onnela_clustering": "mean_i sum_(j,k) (w_ij*w_ik*w_jk)^(1/3)/[k_i(k_i-1)]; PLV 0..1",
                "global_efficiency": "average_(i!=j) reciprocal shortest-path length, each edge length=1/PLV",
                "source_graphs": "mean of 40 trial-wise PLV matrices, not trial-wise topology means",
                "paired_test": "two-sided exact 2^11 sign flip of triad-level feedback-decision mean",
                "multiple_comparisons": "Holm familywise correction for 5 bands x 6 metrics = 30 tests",
            },
            "limitations": [
                "Exploratory provisional ICA (unapproved); no EEG/PLV source modified",
                "Dense PLV networks: binary edge density is not informative and weighted clustering covaries with mean PLV",
                "All weighted metrics remain vulnerable to finite-sample phase bias and shared signals",
                "No sample-level device synchronization or event-clock equivalence verified",
                "No cross-frequency edges are measured; block diagonal supra is not a connected 240-node graph",
                "Delta short effective segment / 1 Hz highpass; Gamma residual EMG",
                "Tests use triads (n=11), not nodes, participants, or trials as independent units",
            ],
        }
        (stage / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    rows, persons = read_source(args.source, GROUPS)
    differences, tests = paired_analysis(rows, GROUPS)
    publish(args.output, args.source, GROUPS, rows, persons, differences, tests)
    print(f"SUCCESS: five-band exploratory topology: {len(rows)} group-task-band metrics, "
          f"{len(persons)} within-brain rows, {len(differences)} paired deltas, {len(tests)} paired tests")
    print("Input matrices and ICA unchanged; 30 paired tests Holm-corrected across all five bands.")
    print("Saved:", args.output)
    for t in tests:
        if t["holm30_p"] < .05:
            print(" EXPLORATORY corrected p<.05:", t["band"], t["metric"],
                  "mean_delta=", f"{t['mean_delta']:+.5f}",
                  "Holm30=", f"{t['holm30_p']:.5f}")


if __name__ == "__main__":
    main()

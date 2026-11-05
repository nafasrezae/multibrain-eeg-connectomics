#!/usr/bin/env python3
"""Fixed-model within-triad alignment controls for ds007822 five-band Transformer.

Shuffles the *already held-out* prediction probabilities relative to the trial
labels, separately within each triad. No retraining, no refitting, no leakage
of labels into a new model. Because inference is sample-independent, this is
mathematically identical to shuffling trial features at test inference for a
frozen model. Two null diagnostics are reported: random permutation and
nonzero circular shift of the 40 trial predictions within every triad.

This is NOT a test of pre-choice decoding, source-level neural synchrony, or
formal population-level significance: temporal exchangeability is unverified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

import run_pd_five_band_transformer as original
from build_pd_five_band_multilayer import sha256_file
from multibrain_eeg_connectomics.models.frequency_tokens import behavior_labels

VERSION = "fixed_model_trial_alignment_v1"
DEFAULT_OUTPUT = Path("outputs/group_bci_transformer") / (
    "v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1_trial_alignment_v1"
)
VIEWS = ("full", "inter")
METHODS = ("within_group_permutation", "within_group_nonzero_circular_shift")
SUMMARY_COLS = (
    "view", "method", "n_repeats", "groups_with_both_classes",
    "observed_accuracy", "null_mean_accuracy", "null_q95_accuracy",
    "observed_pooled_balanced_accuracy", "null_mean_pooled_balanced_accuracy",
    "null_q95_pooled_balanced_accuracy", "diagnostic_tail_pooled_ba",
    "observed_mean_group_auc_dualclass", "null_mean_group_auc_dualclass",
    "null_q95_mean_group_auc_dualclass", "diagnostic_tail_mean_group_auc",
)
NULL_COLS = ("view", "method", "repeat", "accuracy", "pooled_balanced_accuracy",
             "mean_group_auc_dualclass")


def read_original_predictions(root: Path, groups: tuple[str, ...] = original.GROUPS,
                              views: tuple[str, ...] = VIEWS, n_trials: int = 40):
    """Verify original result checksum and trial/choice alignment, read only."""
    data = {}
    hashes = {}
    for g in groups:
        folder = root / f"heldout_{g}"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        pred_file = folder / "test_predictions.csv"
        digest = sha256_file(pred_file)
        if (manifest.get("locked_test_group") != g or
                manifest.get("test_predictions_sha256") != digest or
                tuple(manifest.get("frequency_bands", ())) !=
                ("delta", "theta", "alpha", "beta", "gamma")):
            raise ValueError(f"Invalid source prediction provenance for {g}")
        with pred_file.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        view_data = {}
        reference = None
        for view in views:
            selected = [r for r in rows if r.get("model") == "transformer" and r.get("view") == view]
            if len(selected) != n_trials:
                raise ValueError(f"Missing or duplicated predictions for {g}/{view}")
            ids = tuple(int(r["trial_id"]) for r in selected)
            choices = tuple(r["choice_pattern"] for r in selected)
            y = np.asarray([int(r["true_majority_C"]) for r in selected], dtype=np.int64)
            p = np.asarray([float(r["probability_majority_C"]) for r in selected], dtype=np.float64)
            if (len(set(ids)) != n_trials or np.any((p < 0) | (p > 1)) or
                    not np.isfinite(p).all() or
                    not np.array_equal(y, behavior_labels(choices)) or
                    any(r.get("heldout_group") != g or r.get("task") != "pddecision" for r in selected) or
                    any(int(r["predicted_majority_C"]) != int(p[i] >= .5) for i, r in enumerate(selected))):
                raise ValueError(f"Invalid labels, probabilities or trial IDs in {g}/{view}")
            if reference is None:
                reference = (ids, choices, tuple(y))
            elif reference != (ids, choices, tuple(y)):
                raise ValueError(f"Misaligned original Transformer views for {g}")
            view_data[view] = p
        data[g] = {"y": y.copy(), "probs": view_data}
        hashes[str(pred_file)] = digest
    return data, hashes


def measure(data: dict, view: str, shifted: dict | None = None) -> dict:
    ys, ps, aucs = [], [], []
    for group, s in data.items():
        y = s["y"]
        p = s["probs"][view] if shifted is None else shifted[group]
        if y.shape != p.shape:
            raise ValueError("Mismatched test prediction lengths")
        ys.append(y)
        ps.append(p)
        a = original._safe_auc(y, p)
        if a is not None:
            aucs.append(a)
    if not aucs:
        raise ValueError("At least one held-out group must have both classes")
    pooled = original.metrics(np.concatenate(ys), np.concatenate(ps))
    return {
        "accuracy": pooled["accuracy"],
        "pooled_balanced_accuracy": pooled["balanced_accuracy"],
        "mean_group_auc_dualclass": float(np.mean(aucs)),
        "groups_with_both_classes": len(aucs),
    }


def disrupt(data: dict, view: str, method: str, rng: np.random.Generator) -> dict:
    if method not in METHODS:
        raise ValueError(f"Unknown permutation method: {method}")
    out = {}
    for group, s in data.items():
        p = s["probs"][view]
        if len(p) < 2:
            raise ValueError("At least two trials per group required")
        if method == "within_group_permutation":
            idx = rng.permutation(len(p))
            if np.array_equal(idx, np.arange(len(p))):
                idx = np.roll(idx, 1)
            out[group] = p[idx].copy()
        else:
            k = int(rng.integers(1, len(p)))
            out[group] = np.roll(p, k).copy()
        if not np.array_equal(np.sort(out[group]), np.sort(p)):
            raise AssertionError("The control changed the group distribution of model predictions")
    return out


def analyze(data: dict, *, views: tuple[str, ...] = VIEWS,
            repeats: int = 2000, seed: int = 2026):
    if repeats < 1 or not views or len(set(views)) != len(views):
        raise ValueError("Positive repetitions and unique views are required")
    rng = np.random.default_rng(seed)
    null_rows, summary_rows = [], []
    for view in views:
        observed = measure(data, view)
        for method in METHODS:
            stats = []
            for r in range(1, repeats + 1):
                s = measure(data, view, disrupt(data, view, method, rng))
                stats.append(s)
                null_rows.append({"view": view, "method": method, "repeat": r,
                                  "accuracy": s["accuracy"],
                                  "pooled_balanced_accuracy": s["pooled_balanced_accuracy"],
                                  "mean_group_auc_dualclass": s["mean_group_auc_dualclass"]})
            acc = np.array([s["accuracy"] for s in stats])
            ba = np.array([s["pooled_balanced_accuracy"] for s in stats])
            auc = np.array([s["mean_group_auc_dualclass"] for s in stats])
            # Monte-Carlo tail proportion only; NOT a formal EEG/behavior p-value.
            summary_rows.append({
                "view": view, "method": method, "n_repeats": repeats,
                "groups_with_both_classes": observed["groups_with_both_classes"],
                "observed_accuracy": observed["accuracy"],
                "null_mean_accuracy": float(np.mean(acc)),
                "null_q95_accuracy": float(np.quantile(acc, .95)),
                "observed_pooled_balanced_accuracy": observed["pooled_balanced_accuracy"],
                "null_mean_pooled_balanced_accuracy": float(np.mean(ba)),
                "null_q95_pooled_balanced_accuracy": float(np.quantile(ba, .95)),
                "diagnostic_tail_pooled_ba": float((1 + np.sum(ba >= observed["pooled_balanced_accuracy"] - 1e-12)) / (repeats+1)),
                "observed_mean_group_auc_dualclass": observed["mean_group_auc_dualclass"],
                "null_mean_group_auc_dualclass": float(np.mean(auc)),
                "null_q95_mean_group_auc_dualclass": float(np.quantile(auc, .95)),
                "diagnostic_tail_mean_group_auc": float((1 + np.sum(auc >= observed["mean_group_auc_dualclass"] - 1e-12)) / (repeats+1)),
            })
    return summary_rows, null_rows


def write_results(folder: Path, summaries: list[dict], null_rows: list[dict],
                  config: dict, sources: dict):
    if folder.exists():
        raise FileExistsError(f"Refusing overwrite: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage_alignment_", dir=folder.parent) as tmp:
        stage = Path(tmp)
        for name, fields, rows in (("alignment_summary.csv", SUMMARY_COLS, summaries),
                                   ("alignment_null_distributions.csv", NULL_COLS, null_rows)):
            with (stage / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                writer.writerows(rows)
        manifest = {
            "version": VERSION, "status": "EXPLORATORY_TRIAL_ALIGNMENT_DIAGNOSTIC_ONLY",
            "configuration": config, "original_prediction_hashes": sources,
            "summary_sha256": sha256_file(stage / "alignment_summary.csv"),
            "null_sha256": sha256_file(stage / "alignment_null_distributions.csv"),
            "interpretation": (
                "Fixed predictions were randomly reassigned or circularly shifted within each held-out triad. "
                "This does not test event timing, stimulus confounds, sample-level synchronization, "
                "or population-level significance; group folds share training groups. "
                "The reported empirical tail fractions are diagnostic, not confirmatory p-values."
            ),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)


def verify_results(folder: Path, config: dict, sources: dict):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("version") != VERSION or
            manifest.get("configuration") != config or
            manifest.get("original_prediction_hashes") != sources or
            manifest.get("summary_sha256") != sha256_file(folder / "alignment_summary.csv") or
            manifest.get("null_sha256") != sha256_file(folder / "alignment_null_distributions.csv")):
        raise ValueError("Existing trial-alignment output does not match verified inputs/configuration")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-root", type=Path, default=original.DEFAULT_OUTPUT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--task", choices=("pddecision",), default="pddecision")
    p.add_argument("--repeats", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be >= 1")
    source_root = args.original_root / args.task
    original.summarize(root=source_root, require_complete=True)
    data, sources = read_original_predictions(source_root)
    print("VERIFIED: 11 original held-out Transformer folds; five-band predictions and checksums")
    print("Original models and PLV matrices are read-only; NO retraining")
    dest = args.output_root / args.task / "aggregate"
    config = {"task": args.task, "views": list(VIEWS), "methods": list(METHODS),
              "repeats": args.repeats, "seed": args.seed, "n_groups": len(data),
              "n_trials_per_group": 40}
    if dest.exists():
        if not args.resume:
            raise FileExistsError(f"Refusing overwrite: {dest}; use --resume for verified outputs")
        verify_results(dest, config, sources)
        print(f"SKIP: existing alignment control verified: {dest}")
        return
    summary, raw = analyze(data, repeats=args.repeats, seed=args.seed)
    write_results(dest, summary, raw, config, sources)
    print(f"SUCCESS: {len(raw)} within-group alignment controls, {len(summary)} comparisons -> {dest}")
    for s in summary:
        print(f"  {s['view']:5s} {s['method']:38s} "
              f"BA={s['observed_pooled_balanced_accuracy']:.3f} "
              f"null_mean={s['null_mean_pooled_balanced_accuracy']:.3f} "
              f"null95={s['null_q95_pooled_balanced_accuracy']:.3f} "
              f"macroAUC={s['observed_mean_group_auc_dualclass']:.3f} "
              f"null95AUC={s['null_q95_mean_group_auc_dualclass']:.3f}")
    print("LIMITATIONS: diagnostic reassignment, not formal p-values, prospective decoding, or neural synchrony inference")


if __name__ == "__main__":
    main()

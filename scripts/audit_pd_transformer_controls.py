#!/usr/bin/env python3
"""Out-of-group Transformer sanity controls: index-only and within-group label permutation.

All controls are fit with nine TRAIN triads; one independent VALIDATION
triad selects hyperparameters/checkpoints; the held-out triad is scored only.
No original PLV/ICA/Transformer results are modified. Exploratory only.

The permutation test shuffles training and validation labels *separately within
original groups*, preserving per-group class counts. Test labels remain TRUE.
One/few repeats are diagnostic nulls, NOT formal permutation p-values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import run_pd_five_band_transformer as original
from multibrain_eeg_connectomics.models.frequency_tokens import TrainOnlyStandardizer, mask_view

CONTROL_VERSION = "trialindex_and_groupwise_permuted_labels_v1"
DEFAULT_OUTPUT = Path(str(original.DEFAULT_OUTPUT) + "_sanity_controls_v1")
ORIGINAL_ROOT = original.DEFAULT_OUTPUT
ORIGINAL_MODELS = ("full", "inter", "within")
SCORE_COLUMNS = ("heldout_group", "arm", "rep", "n_test", "test_positive", "accuracy",
                 "balanced_accuracy", "auroc", "logloss", "brier", "negative_recall",
                 "positive_recall", "validation_loss", "checkpoint_epoch", "index_bins", "index_alpha")
PRED_COLUMNS = ("heldout_group", "arm", "rep", "trial_id", "trial_position",
                "true_majority_C", "probability_majority_C", "predicted_majority_C")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_out(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def independent_label_permutation(samples: dict, groups: tuple[str, ...], seed: int) -> dict[str, np.ndarray]:
    """Return group-local permutations; never access labels in held-out groups."""
    rng = np.random.default_rng(seed)
    result = {}
    for group in groups:
        y = np.asarray(samples[group].labels, dtype=np.int64)
        if y.ndim != 1 or len(y) < 2 or not np.isin(y, (0, 1)).all():
            raise ValueError("Invalid training/validation labels")
        result[group] = y[rng.permutation(len(y))].copy()
        if not np.array_equal(np.sort(result[group]), np.sort(y)):
            raise AssertionError("Permutation changed class prevalence")
    return result


def index_probabilities(y_train_groups: list[np.ndarray], n_test: int, *, bins: int, alpha: float) -> np.ndarray:
    """A label-only trial POSITION baseline, pooled exclusively from training groups.

    Bins are index buckets, not behavior labels; alpha is Beta prior pseudo-count.
    Accepts variable trial counts, but requires same count across all groups.
    """
    if not y_train_groups or n_test < 2 or bins < 1 or bins > n_test or alpha <= 0:
        raise ValueError("Invalid index-only baseline configuration")
    if any(len(y) != n_test or not np.isin(y, (0, 1)).all() for y in y_train_groups):
        raise ValueError("Trial counts/labels differ across groups")
    pos_bucket = np.minimum(np.arange(n_test) * bins // n_test, bins - 1)
    y = np.concatenate(y_train_groups)
    b = np.tile(pos_bucket, len(y_train_groups))
    successes = np.bincount(b, weights=y, minlength=bins)
    samples = np.bincount(b, minlength=bins)
    rates = (successes + alpha) / (samples + 2 * alpha)
    return rates[pos_bucket].astype(np.float64)


def fit_index_baseline(samples: dict, train_groups: tuple[str, ...], validation: str, n_test: int):
    train_y = [samples[g].labels for g in train_groups]
    val_y = samples[validation].labels
    candidates = []
    for n_bins in (1, 2, 4, 8, 20, 40):
        if n_bins > n_test:
            continue
        for alpha in (0.5, 2.0, 10.0):
            p = index_probabilities(train_y, n_test, bins=n_bins, alpha=alpha)
            candidates.append((original.metrics(val_y, p)["logloss"], n_bins, alpha, p))
    if not candidates:
        raise ValueError("No valid index baseline candidate")
    loss, n_bins, alpha, pred = min(candidates, key=lambda r: (r[0], r[1], r[2]))
    return pred, n_bins, alpha, float(loss)


def add_predictions(heldout: str, arm: str, rep: int, sample, probs: np.ndarray, score_rows: list, pred_rows: list,
                    *, validation_loss: float | None = None, epoch: int | None = None,
                    index_bins: int | None = None, index_alpha: float | None = None) -> None:
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(sample.labels, dtype=int)
    if probs.shape != y.shape:
        raise ValueError("Predictions do not match held-out trial count")
    score = original.metrics(y, probs)
    pred = probs >= .5
    neg = (y == 0)
    pos = (y == 1)
    score_rows.append({"heldout_group": heldout, "arm": arm, "rep": rep, **score,
                       "negative_recall": float(np.mean(~pred[neg])) if neg.any() else None,
                       "positive_recall": float(np.mean(pred[pos])) if pos.any() else None,
                       "validation_loss": validation_loss,
                       "checkpoint_epoch": epoch, "index_bins": index_bins, "index_alpha": index_alpha})
    pred_rows.extend({"heldout_group": heldout, "arm": arm, "rep": rep,
                      "trial_id": sample.ids[i], "trial_position": i+1,
                      "true_majority_C": int(y[i]), "probability_majority_C": float(probs[i]),
                      "predicted_majority_C": int(pred[i])}
                     for i in range(len(y)))


def read_existing_predictions(orig_root: Path, group: str, sample, views: tuple[str, ...]):
    """Only read a previously audited original 11-fold run, never refit on the test set."""
    fold = orig_root / f"heldout_{group}"
    manifest = json.loads((fold / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("locked_test_group") != group or tuple(manifest.get("frequency_bands", [])) !=
            ("delta", "theta", "alpha", "beta", "gamma") or
            sha256_file(fold / "test_predictions.csv") != manifest.get("test_predictions_sha256")):
        raise ValueError(f"Original predictions provenance mismatch: {group}")
    with (fold / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for view in views:
        matches = [r for r in rows if r["model"] == "transformer" and r["view"] == view]
        if len(matches) != len(sample.ids):
            raise ValueError(f"Missing reference predictions: {group}/{view}")
        if tuple(int(r["trial_id"]) for r in matches) != sample.ids or any(
            int(r["true_majority_C"]) != int(sample.labels[i]) or
            r["choice_pattern"] != sample.choices[i] for i, r in enumerate(matches)
        ):
            raise ValueError(f"Reference trial alignment mismatch: {group}/{view}")
        result[view] = np.array([float(r["probability_majority_C"]) for r in matches], dtype=float)
    return result


def fold_scores(*, samples: dict, heldout: str, original_root: Path | None,
                views: tuple[str, ...], permutations: int, seed: int,
                epochs: int, patience: int, batch_size: int, lr: float) -> tuple[list, list]:
    if permutations < 0 or epochs < 1 or patience < 1:
        raise ValueError("Invalid number of permutations or training epochs")
    train_groups, validation, _ = original.fixed_group_split(heldout)
    test = samples[heldout]
    n = len(test.labels)
    if any(len(samples[g].labels) != n for g in (*train_groups, validation)):
        raise ValueError("Inconsistent trial counts")
    score_rows, pred_rows = [], []
    if original_root is not None:
        for view, probs in read_existing_predictions(original_root, heldout, test, views).items():
            add_predictions(heldout, f"original_transformer_{view}", 0, test, probs, score_rows, pred_rows)
    # Trial-order-only baseline; all tuning on the validation group.
    idx_probs, bins, alpha, validation_loss = fit_index_baseline(samples, train_groups, validation, n)
    add_predictions(heldout, "trial_index_only", 0, test, idx_probs, score_rows, pred_rows,
                    validation_loss=validation_loss, index_bins=bins, index_alpha=alpha)
    # Label-permutation null model, holding FULL feature input fixed. Shuffle only
    # TRAIN and VALIDATION labels within their OWN groups, never the held-out labels.
    for repeat in range(permutations):
        perm_seed = seed + repeat * 10007 + original.GROUPS.index(heldout) * 101
        perm = independent_label_permutation(samples, (*train_groups, validation), perm_seed)
        train_y = np.concatenate([perm[g] for g in train_groups])
        val_y = perm[validation]
        for view in views:
            x_train = np.concatenate([mask_view(samples[g].features, view) for g in train_groups])
            x_val = mask_view(samples[validation].features, view)
            x_test = mask_view(test.features, view)
            normalizer = TrainOnlyStandardizer().fit(x_train)
            x_train = normalizer.transform(x_train)
            x_val = normalizer.transform(x_val)
            x_test = normalizer.transform(x_test)
            _state, p, epoch, loss = original.train_one(
                train_x=x_train, train_y=train_y, val_x=x_val, val_y=val_y,
                test_x=x_test, model_name="transformer",
                seed=perm_seed + 3000 + original.VIEWS.index(view),
                epochs=epochs, patience=patience, batch_size=batch_size, learning_rate=lr,
            )
            add_predictions(heldout, f"shuffled_labels_transformer_{view}", repeat+1,
                            test, p, score_rows, pred_rows,
                            validation_loss=loss, epoch=epoch)
    return score_rows, pred_rows


def compute_aggregate(score_rows: list[dict], pred_rows: list[dict]):
    """Distinct folds are the independent units; additionally report pooled 440-trial sensitivity."""
    keyset = sorted({(r["arm"], int(r["rep"])) for r in score_rows})
    summary = []
    for arm, rep in keyset:
        per_group = [r for r in score_rows if r["arm"] == arm and int(r["rep"]) == rep]
        held = [r["heldout_group"] for r in per_group]
        if len(set(held)) != len(held):
            raise ValueError("Repeated held-out group in control score")
        pr = [r for r in pred_rows if r["arm"] == arm and int(r["rep"]) == rep]
        y = np.array([int(r["true_majority_C"]) for r in pr])
        p = np.array([float(r["probability_majority_C"]) for r in pr])
        pooled = original.metrics(y, p)
        dualclass = [float(r["balanced_accuracy"]) for r in per_group if r["balanced_accuracy"] is not None]
        pergroup_auc = [float(r["auroc"]) for r in per_group if r["auroc"] is not None]
        summary.append({"arm": arm, "rep": rep, "folds": len(per_group), "trials": len(y),
                        "mean_group_accuracy": float(np.mean([r["accuracy"] for r in per_group])),
                        "mean_group_balanced_accuracy_dualclass": float(np.mean(dualclass)) if dualclass else None,
                        "groups_with_both_classes": len(dualclass),
                        "mean_group_auc_dualclass": float(np.mean(pergroup_auc)) if pergroup_auc else None,
                        "pooled_accuracy": pooled["accuracy"],
                        "pooled_balanced_accuracy": pooled["balanced_accuracy"],
                        "pooled_auc": pooled["auroc"],
                        "pooled_logloss": pooled["logloss"],
                        "pooled_brier": pooled["brier"],
                        "negative_recall": float(np.mean(p[y == 0] < .5)) if (y == 0).any() else None,
                        "positive_recall": float(np.mean(p[y == 1] >= .5)) if (y == 1).any() else None})
    return summary


def write_fold(folder: Path, rows: list[dict], predictions: list[dict], config: dict, hashes: dict):
    if folder.exists():
        raise FileExistsError(f"Refusing overwrite: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage_sanity_", dir=folder.parent) as d:
        stage = Path(d)
        csv_out(stage / "scores.csv", SCORE_COLUMNS, rows)
        csv_out(stage / "predictions.csv", PRED_COLUMNS, predictions)
        manifest = {"status": "EXPLORATORY_NULL_CONTROLS_NOT_NEURAL_INFERENCE",
                    "control_version": CONTROL_VERSION, "settings": config, "source_hashes": hashes,
                    "scores_sha256": sha256_file(stage / "scores.csv"),
                    "predictions_sha256": sha256_file(stage / "predictions.csv"),
                    "limitations": "Permutation repeats are diagnostic unless a large pre-specified repeat count is used. Unknown behavioral event anchors and synchronized clocks."}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        stage.rename(folder)


def read_fold(folder: Path, config: dict, hashes: dict):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("control_version") != CONTROL_VERSION or
            manifest.get("settings") != config or manifest.get("source_hashes") != hashes or
            sha256_file(folder / "scores.csv") != manifest.get("scores_sha256") or
            sha256_file(folder / "predictions.csv") != manifest.get("predictions_sha256")):
        raise ValueError(f"Existing controls do not match this run: {folder}")
    with (folder / "scores.csv").open(newline="", encoding="utf-8") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as f:
        predictions = [dict(r) for r in csv.DictReader(f)]
    for r in rows:
        for field in ("accuracy", "balanced_accuracy", "auroc", "logloss", "brier"):
            r[field] = None if r[field] in ("", "None") else float(r[field])
    return rows, predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-root", type=Path, default=original.DEFAULT_OLD)
    p.add_argument("--extra-root", type=Path, default=original.DEFAULT_NEW)
    p.add_argument("--manifest-root", type=Path, default=original.DEFAULT_MANIFEST)
    p.add_argument("--original-root", type=Path, default=ORIGINAL_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--task", choices=original.TASKS, default="pddecision")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--fold", choices=original.GROUPS)
    mode.add_argument("--dry-run", action="store_true")
    p.add_argument("--views", default="full,inter")
    p.add_argument("--permutations", type=int, default=1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    views = original._parse_csv_names(args.views, ORIGINAL_MODELS)
    if args.permutations < 0:
        p.error("--permutations must be nonnegative")
    if args.all and args.permutations == 0:
        print("INFO: baseline-only trial-position control; no shuffled-label models")
    import torch
    torch.set_num_threads(2)
    samples = {g: original.load_group(group=g, task=args.task, old_root=args.old_root,
                extra_root=args.extra_root, manifest_root=args.manifest_root) for g in original.GROUPS}
    print("VERIFIED: 11 triads x 40 trials x 5 PLV bands, original source unchanged")
    # Audit all original output folds, including model weights and prediction hashes.
    original.summarize(root=args.original_root / args.task, require_complete=True)
    print("VERIFIED: all 11 original Transformer fold results; no refit of original models")
    if args.dry_run:
        print("DRY RUN: read-only source verification; no files written")
        return
    root = args.output_root / args.task
    selected = original.GROUPS if args.all else (args.fold,)
    for heldout in selected:
        config = {"task": args.task, "heldout_group": heldout,
                  "views": list(views), "permutations": args.permutations,
                  "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                  "batch_size": args.batch_size, "learning_rate": args.lr,
                  "validation_group": original.fixed_group_split(heldout)[1],
                  "train_groups": list(original.fixed_group_split(heldout)[0])}
        hashes = {g: samples[g].hashes for g in original.GROUPS}
        hashes["original_test_predictions"] = {
            "path": str(args.original_root / args.task / f"heldout_{heldout}" / "test_predictions.csv"),
            "sha256": sha256_file(args.original_root / args.task / f"heldout_{heldout}" / "test_predictions.csv")}
        folder = root / f"heldout_{heldout}"
        if folder.exists():
            if not args.resume:
                raise FileExistsError(f"Refusing overwrite: {folder}; use --resume for verified runs")
            read_fold(folder, config, hashes)
            print(f"SKIP {heldout}: verified existing sanity controls")
            continue
        rows, predictions = fold_scores(samples=samples, heldout=heldout,
                                        original_root=args.original_root / args.task,
                                        views=views, permutations=args.permutations,
                                        seed=args.seed, epochs=args.epochs,
                                        patience=args.patience, batch_size=args.batch_size, lr=args.lr)
        write_fold(folder, rows, predictions, config, hashes)
        print(f"SUCCESS heldout={heldout}: trial-index baseline + original comparison + "
              f"{args.permutations} per-group shuffled-label null(s) x {len(views)} view(s)")
    if args.all:
        aggdir = root / "aggregate"
        if aggdir.exists():
            print(f"Aggregate exists, unchanged: {aggdir}")
            return
        all_scores, all_predictions = [], []
        for heldout in original.GROUPS:
            config = {"task": args.task, "heldout_group": heldout,
                      "views": list(views), "permutations": args.permutations,
                      "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                      "batch_size": args.batch_size, "learning_rate": args.lr,
                      "validation_group": original.fixed_group_split(heldout)[1],
                      "train_groups": list(original.fixed_group_split(heldout)[0])}
            hashes = {g: samples[g].hashes for g in original.GROUPS}
            hashes["original_test_predictions"] = {
                "path": str(args.original_root / args.task / f"heldout_{heldout}" / "test_predictions.csv"),
                "sha256": sha256_file(args.original_root / args.task / f"heldout_{heldout}" / "test_predictions.csv")}
            scores, preds = read_fold(root / f"heldout_{heldout}", config, hashes)
            all_scores.extend(scores)
            all_predictions.extend(preds)
        aggregate = compute_aggregate(all_scores, all_predictions)
        with tempfile.TemporaryDirectory(prefix=".stage_aggregate_", dir=root) as d:
            stage = Path(d)
            cols = ("arm", "rep", "folds", "trials", "mean_group_accuracy",
                    "mean_group_balanced_accuracy_dualclass", "groups_with_both_classes",
                    "mean_group_auc_dualclass", "pooled_accuracy", "pooled_balanced_accuracy",
                    "pooled_auc", "pooled_logloss", "pooled_brier", "negative_recall", "positive_recall")
            csv_out(stage / "control_comparison.csv", cols, aggregate)
            (stage / "README.txt").write_text(
                "TRAIN/VALIDATION only selection; held-out test group never shuffled/trained.\n"
                "Original Transformer predictions are read unchanged. Group prevalence is preserved under label shuffling.\n"
                "Trial-index baseline uses within-group row POSITION, not EEG.\n"
                "One or a few shuffled-label runs do not establish permutation p-values.\n"
                "11 group folds; per-group BA/AUC require dual-class test groups (7 of 11 in current dataset).\n"
                "Pooled test metrics descriptively combine all 440 held-out trials and are not 440 independent groups.\n",
                encoding="utf-8")
            stage.rename(aggdir)
        print(f"SUCCESS: sanity control comparison -> {aggdir / 'control_comparison.csv'}")
        for r in aggregate:
            print(f"  {r['arm']:38s} rep={r['rep']} acc={r['pooled_accuracy']:.3f} "
                  f"BA={r['pooled_balanced_accuracy']:.3f} "
                  f"AUC={r['mean_group_auc_dualclass']:.3f}")
        print("EXPLORATORY ONLY: shuffled-label runs are diagnostic, not formal significance testing")


if __name__ == "__main__":
    main()

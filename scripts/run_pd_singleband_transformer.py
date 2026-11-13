#!/usr/bin/env python3
"""Run independent, group-isolated single-frequency EEG/PLV Transformer experiments.

This intentionally keeps the ORIGINAL five-slot Transformer architecture intact;
only the named band contains participant PLV features. All other band slots are
exactly ZERO through the train-only normalizer. This is single-band *information*,
not a new one-token attention architecture. Existing 5-band results stay intact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from multibrain_eeg_connectomics.models.frequency_tokens import (
    BANDS, FEATURE_DIM, TrainOnlyStandardizer, VIEWS, mask_view,
)
from multibrain_eeg_connectomics.models.single_layer_encoder import (
    SingleLayerFrequencyTransformer,
)
from run_pd_five_band_transformer import (
    DEFAULT_MANIFEST, DEFAULT_NEW, DEFAULT_OLD, DEFAULT_OUTPUT,
    GROUPS, MODELS, PRED_FIELDS, SCORE_FIELDS, TASKS,
    GroupTrials, fixed_group_split, load_group, metrics, train_one, _parse_csv_names,
    _write_csv,
)
from build_pd_five_band_multilayer import sha256_file

STATUS = "EXPLORATORY_SINGLE_BAND_INPUT_FIVE_SLOT_TRANSFORMER_V1"
DEFAULT_SINGLE_OUTPUT = DEFAULT_OUTPUT.parent / (
    "v1_eye0_p95_provisional_matched3s_singleband_majorityC_v1"
)
SUMMARY_COLUMNS = (
    "source", "band", "model", "view", "n_test", "test_positive",
    "correct", "accuracy", "balanced_accuracy", "auroc", "logloss", "brier",
    "mean_group_accuracy", "mean_group_balanced_accuracy_defined",
    "groups_with_two_classes", "mean_group_auroc_defined",
)


def isolate_band(features: np.ndarray, band: str, view: str = "full") -> np.ndarray:
    """Return [trials,5,102] with information ONLY from ``band``.

    Other frequency slots and excluded intra/inter feature regions remain zero.
    The original model's token count and parameterization are not changed.
    """
    if band not in BANDS or view not in VIEWS:
        raise ValueError("Unknown frequency band or connectivity view")
    x = np.asarray(features)
    if x.ndim != 3 or x.shape[1:] != (5, FEATURE_DIM) or not np.isfinite(x).all():
        raise ValueError("Expected valid [trials,5,102] frequency features")
    source = mask_view(x, view)
    masked = np.zeros_like(source)
    index = BANDS.index(band)
    masked[:, index, :] = source[:, index, :]
    return masked


def _verify_masked(normalized: np.ndarray, band: str, view: str) -> None:
    j = BANDS.index(band)
    if normalized.ndim != 3 or normalized.shape[1:] != (5, FEATURE_DIM):
        raise RuntimeError("Unexpected normalized shape")
    if np.any(normalized[:, np.arange(5) != j, :] != 0):
        raise RuntimeError("Other frequency bands contain nonzero information")
    if view == "within" and (np.any(normalized[:, j, 48:96] != 0) or np.any(normalized[:, j, 99:] != 0)):
        raise RuntimeError("Inter-brain features leaked into Within view")
    if view == "inter" and (np.any(normalized[:, j, :48] != 0) or np.any(normalized[:, j, 96:99] != 0)):
        raise RuntimeError("Intra-brain features leaked into Inter view")


def seed_for(*, seed: int, band: str, group: str, model: str, view: str) -> int:
    if band not in BANDS or group not in GROUPS or model not in MODELS or view not in VIEWS:
        raise ValueError("Invalid seed identifiers")
    # Distinct seed per band, group, and arm; deterministic and recorded.
    return seed + 10000*BANDS.index(band) + 100*GROUPS.index(group) + 10*VIEWS.index(view) + MODELS.index(model)


def _configuration(*, task: str, band: str, models: tuple[str, ...], views: tuple[str, ...],
                   seed: int, epochs: int, patience: int, batch_size: int, lr: float) -> dict:
    return {"task": task, "band": band, "models": list(models), "views": list(views),
            "seed": seed, "max_epochs": epochs, "patience": patience,
            "batch_size": batch_size, "learning_rate": lr,
            "input_layout": "[trial,5,102], one active frequency band; four zeroed slots",
            "model_type": "original unchanged SingleLayerFrequencyTransformer"}


def _source_hashes(samples: dict[str, GroupTrials]) -> dict:
    return {g: samples[g].hashes for g in GROUPS}


def run_fold(*, samples: dict[str, GroupTrials], heldout: str, band: str,
             output_root: Path, models: tuple[str, ...] = ("transformer",),
             views: tuple[str, ...] = ("full",), seed: int = 2026,
             epochs: int = 40, patience: int = 8, batch_size: int = 64,
             learning_rate: float = .001) -> list[dict]:
    import torch
    if band not in BANDS or not models or not views or not set(models).issubset(MODELS) or not set(views).issubset(VIEWS):
        raise ValueError("Invalid band, models, or views")
    if epochs < 1 or patience < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Invalid training parameters")
    if set(samples) != set(GROUPS) or len({s.task for s in samples.values()}) != 1:
        raise ValueError("Expected all 11 groups for one task")
    train_groups, val, test = fixed_group_split(heldout)
    folder = output_root / band / f"heldout_{heldout}"
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite {folder}")
    train_y = np.concatenate([samples[g].labels for g in train_groups])
    val_y = samples[val].labels
    test_y = samples[test].labels
    if set(np.unique(train_y).tolist()) != {0, 1}:
        raise ValueError("Only one training class")
    config = _configuration(task=samples[heldout].task, band=band, models=models, views=views,
                            seed=seed, epochs=epochs, patience=patience,
                            batch_size=batch_size, lr=learning_rate)
    path_root = output_root / band
    path_root.mkdir(parents=True, exist_ok=True)
    fold_scores: list[dict] = []
    fold_preds: list[dict] = []
    specifications: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(dir=path_root, prefix=f".stage_{heldout}_") as temp:
        stage = Path(temp)
        prior = float(train_y.mean())
        prior_proba = np.full(len(test_y), prior, dtype=np.float64)
        prior_score = metrics(test_y, prior_proba)
        prior_score.update(heldout_group=heldout, validation_group=val,
                           model="train_prior", view="none", task=samples[test].task,
                           validation_logloss_selected=None, best_epoch=0)
        fold_scores.append(prior_score)
        for i, p in enumerate(prior_proba):
            fold_preds.append(dict(heldout_group=heldout, validation_group=val,
                                   model="train_prior", view="none", task=samples[test].task,
                                   trial_id=samples[test].ids[i],
                                   choice_pattern=samples[test].choices[i],
                                   true_majority_C=int(test_y[i]),
                                   predicted_majority_C=int(p >= .5),
                                   probability_majority_C=float(p)))
        for view in views:
            raw_train = np.concatenate([isolate_band(samples[g].features, band, view) for g in train_groups])
            raw_val = isolate_band(samples[val].features, band, view)
            raw_test = isolate_band(samples[test].features, band, view)
            scale = TrainOnlyStandardizer().fit(raw_train)
            x_train, x_val, x_test = (scale.transform(v) for v in (raw_train, raw_val, raw_test))
            for matrix in (x_train, x_val, x_test):
                _verify_masked(matrix, band, view)
            norm_path = stage / f"normalizer_{view}.npz"
            np.savez_compressed(norm_path, mean=scale.mean, scale=scale.scale,
                                train_groups=np.asarray(train_groups),
                                active_band=np.asarray(band), active_band_index=np.asarray(BANDS.index(band)))
            for model_name in models:
                run_seed = seed_for(seed=seed, band=band, group=heldout, model=model_name, view=view)
                state, probs, best_epoch, best_val_loss = train_one(
                    train_x=x_train, train_y=train_y, val_x=x_val, val_y=val_y,
                    test_x=x_test, model_name=model_name, seed=run_seed,
                    epochs=epochs, patience=patience, batch_size=batch_size,
                    learning_rate=learning_rate)
                score = metrics(test_y, probs)
                score.update(heldout_group=heldout, validation_group=val,
                             model=model_name, view=view, task=samples[test].task,
                             validation_logloss_selected=best_val_loss, best_epoch=best_epoch)
                fold_scores.append(score)
                for i, p in enumerate(probs):
                    fold_preds.append(dict(heldout_group=heldout, validation_group=val,
                                           model=model_name, view=view, task=samples[test].task,
                                           trial_id=samples[test].ids[i],
                                           choice_pattern=samples[test].choices[i],
                                           true_majority_C=int(test_y[i]),
                                           predicted_majority_C=int(p >= .5),
                                           probability_majority_C=float(p)))
                checkpoint = stage / f"{model_name}_{view}.pt"
                torch.save(state, checkpoint)
                specifications[f"{model_name}_{view}"] = {
                    "checkpoint": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint),
                    "normalizer": norm_path.name, "normalizer_sha256": sha256_file(norm_path),
                    "initial_seed": run_seed, "best_epoch_validation_only": best_epoch,
                    "best_validation_logloss": best_val_loss,
                }
        _write_csv(stage / "scores.csv", SCORE_FIELDS, fold_scores)
        _write_csv(stage / "test_predictions.csv", PRED_FIELDS, fold_preds)
        manifest = {
            "status": STATUS,
            "configuration": config,
            "target": "majority_C: 1 iff >=2 of 3 people chose C",
            "frequency_input": {"active_band": band, "active_index": BANDS.index(band),
                                "inactive_bands": [b for b in BANDS if b != band],
                                "inactive_tokens_zero_after_normalization": True,
                                "five_slot_transformer_unchanged": True,
                                "attention_to_constant_tokens_is_not_cross_frequency_connectivity": True},
            "train_groups": list(train_groups), "validation_group": val,
            "locked_test_group": test,
            "source_hashes": _source_hashes(samples),
            "test_trial_ids": list(samples[test].ids),
            "test_labels": [int(x) for x in test_y],
            "model_specs": specifications,
            "scores_sha256": sha256_file(stage / "scores.csv"),
            "test_predictions_sha256": sha256_file(stage / "test_predictions.csv"),
            "scientific_limitations": [
                "Exploratory; no independent source/device synchronization or event-clock verification",
                "ICA is provisional", "Delta short effective phase window, Gamma EMG possible",
                "Single-frequency Transformer uses original 5 token slots with four all-zero slots",
                "No claim of causal neural interaction or prospective pre-choice decoding",
                "Held-out group is independent unit; repeated use for model comparisons is exploratory"],
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)
    return fold_scores


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_fold(*, folder: Path, samples: dict[str, GroupTrials], band: str,
                config: dict, expected_models: tuple[str, ...],
                expected_views: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    test = folder.name.removeprefix("heldout_")
    train, val, _ = fixed_group_split(test)
    if (manifest.get("status") != STATUS or manifest.get("configuration") != config
            or manifest.get("locked_test_group") != test or manifest.get("validation_group") != val
            or manifest.get("train_groups") != list(train)
            or manifest.get("source_hashes") != _source_hashes(samples)
            or manifest.get("test_trial_ids") != list(samples[test].ids)
            or manifest.get("test_labels") != [int(y) for y in samples[test].labels]
            or manifest.get("frequency_input", {}).get("active_band") != band
            or manifest.get("frequency_input", {}).get("inactive_tokens_zero_after_normalization") is not True):
        raise ValueError(f"Incompatible or altered fold provenance: {folder}")
    scores_path = folder / "scores.csv"
    preds_path = folder / "test_predictions.csv"
    if (sha256_file(scores_path) != manifest["scores_sha256"]
            or sha256_file(preds_path) != manifest["test_predictions_sha256"]):
        raise ValueError(f"Tampered fold scores/predictions: {folder}")
    specs = manifest.get("model_specs", {})
    expected_specs = {f"{m}_{v}" for m in expected_models for v in expected_views}
    if set(specs) != expected_specs:
        raise ValueError(f"Missing or extra model arms: {folder}")
    for spec in specs.values():
        if (sha256_file(folder / spec["checkpoint"]) != spec["checkpoint_sha256"]
                or sha256_file(folder / spec["normalizer"]) != spec["normalizer_sha256"]):
            raise ValueError(f"Tampered checkpoint/normalizer: {folder}")
        with np.load(folder / spec["normalizer"], allow_pickle=False) as z:
            if (str(z["active_band"]) != band or int(z["active_band_index"]) != BANDS.index(band)
                    or tuple(map(str, z["train_groups"])) != train
                    or z["mean"].shape != (5, FEATURE_DIM)
                    or z["scale"].shape != (5, FEATURE_DIM)):
                raise ValueError("Invalid normalization provenance")
            if np.any(z["mean"][np.arange(5) != BANDS.index(band)] != 0):
                raise ValueError("Other-band mean values not zero")
    scores, preds = _load_csv(scores_path), _load_csv(preds_path)
    names = {("train_prior", "none")} | {(m, v) for m in expected_models for v in expected_views}
    if len(scores) != len(names) or {(r["model"], r["view"]) for r in scores} != names:
        raise ValueError("Unexpected score rows")
    groups_by_arm = {key: [] for key in names}
    for row in preds:
        key = (row["model"], row["view"])
        if key not in groups_by_arm:
            raise ValueError("Unexpected model/view prediction")
        groups_by_arm[key].append(row)
    if any(len(v) != len(samples[test].ids) for v in groups_by_arm.values()):
        raise ValueError("Missing predictions")
    for arm, arm_rows in groups_by_arm.items():
        for i, r in enumerate(arm_rows):
            if (r["trial_id"] != str(samples[test].ids[i])
                    or r["choice_pattern"] != samples[test].choices[i]
                    or int(r["true_majority_C"]) != samples[test].labels[i]
                    or r["heldout_group"] != test or r["validation_group"] != val
                    or r["task"] != config["task"]):
                raise ValueError(f"Misaligned trial/labels in {folder}")
        y = np.asarray([int(r["true_majority_C"]) for r in arm_rows])
        p = np.asarray([float(r["probability_majority_C"]) for r in arm_rows])
        actual = metrics(y, p)
        saved = next(s for s in scores if (s["model"], s["view"]) == arm)
        for field in ("accuracy", "balanced_accuracy", "auroc", "logloss", "brier"):
            expected = actual[field]
            stored = saved[field]
            if expected is None and stored in ("", "None", None):
                continue
            if expected is None or stored in ("", "None", None) or not math.isclose(float(stored), expected, abs_tol=1e-7, rel_tol=0):
                raise ValueError(f"Saved metrics do not match predictions: {folder}/{arm}/{field}")
        if any(int(r["predicted_majority_C"]) != int(float(r["probability_majority_C"]) >= .5) for r in arm_rows):
            raise ValueError("Disagreement between stored probabilities and predicted class")
    return scores, preds


def _summary_row(*, source: str, band: str, model: str, view: str,
                 rows: list[dict]) -> dict:
    if len(rows) != 440:
        raise ValueError(f"Expected 440 test predictions: {source}/{band}/{model}/{view}, got {len(rows)}")
    y = np.asarray([int(r["true_majority_C"]) for r in rows])
    p = np.asarray([float(r["probability_majority_C"]) for r in rows])
    out = metrics(y, p)
    per_group = []
    for g in GROUPS:
        g_rows = [r for r in rows if r["heldout_group"] == g]
        if len(g_rows) != 40:
            raise ValueError(f"Expected 40 trials for {g}")
        per_group.append(metrics(np.array([int(r["true_majority_C"]) for r in g_rows]),
                                 np.array([float(r["probability_majority_C"]) for r in g_rows])))
    valid_ba = [m["balanced_accuracy"] for m in per_group if m["balanced_accuracy"] is not None]
    valid_auc = [m["auroc"] for m in per_group if m["auroc"] is not None]
    return dict(source=source, band=band, model=model, view=view,
                n_test=out["n_test"], test_positive=out["test_positive"],
                correct=int(np.sum((p >= .5) == y)),
                accuracy=out["accuracy"], balanced_accuracy=out["balanced_accuracy"],
                auroc=out["auroc"], logloss=out["logloss"], brier=out["brier"],
                mean_group_accuracy=float(np.mean([m["accuracy"] for m in per_group])),
                mean_group_balanced_accuracy_defined=(float(np.mean(valid_ba)) if valid_ba else None),
                groups_with_two_classes=len(valid_ba),
                mean_group_auroc_defined=(float(np.mean(valid_auc)) if valid_auc else None))


def make_summary(*, task_root: Path, samples: dict[str, GroupTrials], bands: tuple[str, ...],
                 models: tuple[str, ...], views: tuple[str, ...], config_values: dict,
                 fiveband_root: Path | None = None) -> list[dict]:
    """Fail-closed, read-only until final atomic report publishing."""
    if not bands or len(set(bands)) != len(bands) or not set(bands).issubset(BANDS):
        raise ValueError("Invalid summary bands")
    if set(samples) != set(GROUPS):
        raise ValueError("Need all eleven group samples")
    aggregate = task_root / "aggregate"
    json_config = json.loads(json.dumps(config_values))  # tuple -> JSON list, stable across reruns
    rows_out: list[dict] = []
    source_manifests: dict[str, str] = {}
    aggregate_predictions: list[dict] = []
    for band in bands:
        band_predictions: dict[tuple[str, str], list[dict]] = {
            (m, v): [] for m in models for v in views
        }
        prior_rows: list[dict] = []
        for heldout in GROUPS:
            folder = task_root / band / f"heldout_{heldout}"
            conf = _configuration(band=band, **config_values)
            _scores, predictions = verify_fold(folder=folder, samples=samples, band=band,
                                                 config=conf, expected_models=models,
                                                 expected_views=views)
            source_manifests[f"{band}/{heldout}"] = sha256_file(folder / "manifest.json")
            for r in predictions:
                if (r["model"], r["view"]) == ("train_prior", "none"):
                    prior_rows.append(r)
                else:
                    band_predictions[(r["model"], r["view"])].append(r)
                    aggregate_predictions.append({"band": band, **r})
        if len(prior_rows) != 440:
            raise ValueError("Incomplete group prior")
        if band == bands[0]:
            rows_out.append(_summary_row(source="no_EEG", band="none", model="train_prior", view="none", rows=prior_rows))
        for (model, view), these in sorted(band_predictions.items()):
            rows_out.append(_summary_row(source="single_band", band=band, model=model,
                                         view=view, rows=these))
    original_manifests: dict[str, str] = {}
    if fiveband_root is not None and fiveband_root.is_dir():
        # Verify the original 5-band fold's stored hashes and compare only the
        # EXACT same held-out trials/ground-truth outcomes.
        import run_pd_five_band_transformer as original
        original.summarize(root=fiveband_root, require_complete=True)
        collected = {(m, v): [] for m in models for v in views}
        for g in GROUPS:
            original_manifests[g] = sha256_file(fiveband_root / f"heldout_{g}" / "manifest.json")
            path = fiveband_root / f"heldout_{g}" / "test_predictions.csv"
            original_rows = _load_csv(path)
            for r in original_rows:
                key = (r["model"], r["view"])
                if key not in collected:
                    continue
                if (r["heldout_group"] != g or r["task"] != config_values["task"]
                    or int(r["trial_id"]) not in samples[g].ids):
                    raise ValueError("Five-band baseline trial identity mismatch")
                i = samples[g].ids.index(int(r["trial_id"]))
                if (r["choice_pattern"] != samples[g].choices[i]
                        or int(r["true_majority_C"]) != int(samples[g].labels[i])):
                    raise ValueError("Five-band baseline outcome mismatch")
                collected[key].append(r)
        for (model, view), comparison_rows in sorted(collected.items()):
            rows_out.append(_summary_row(source="original_five_band", band="all_five",
                                         model=model, view=view, rows=comparison_rows))
    if aggregate.exists():
        meta = json.loads((aggregate / "manifest.json").read_text(encoding="utf-8"))
        if (meta.get("source_fold_manifests_sha256") != source_manifests
                or meta.get("config") != json_config
                or meta.get("bands") != list(bands)
                or meta.get("models") != list(models) or meta.get("views") != list(views)
                or meta.get("fiveband_root") != (str(fiveband_root) if fiveband_root and fiveband_root.is_dir() else None)
                or meta.get("original_fiveband_manifests_sha256") != original_manifests
                or sha256_file(aggregate / "single_band_comparison.csv") != meta.get("comparison_sha256")
                or sha256_file(aggregate / "single_band_predictions.csv") != meta.get("predictions_sha256")):
            raise ValueError("Incompatible or altered existing aggregate")
        return rows_out
    task_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage_singleband_", dir=task_root) as tmp:
        stage = Path(tmp)
        _write_csv(stage / "single_band_comparison.csv", SUMMARY_COLUMNS, rows_out)
        _write_csv(stage / "single_band_predictions.csv", ("band",) + PRED_FIELDS, aggregate_predictions)
        meta = {"status": STATUS, "bands": list(bands), "models": list(models), "views": list(views),
                "config": json_config, "source_fold_manifests_sha256": source_manifests,
                "fiveband_root": (str(fiveband_root) if fiveband_root and fiveband_root.is_dir() else None),
                "original_fiveband_manifests_sha256": original_manifests,
                "comparison_sha256": sha256_file(stage / "single_band_comparison.csv"),
                "predictions_sha256": sha256_file(stage / "single_band_predictions.csv"),
                "warning": "post-hoc exploratory; pooled 440 dependent trials; infer on 11 groups, not 440 independent subjects"}
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stage.rename(aggregate)
    return rows_out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-root", type=Path, default=DEFAULT_OLD)
    p.add_argument("--extra-root", type=Path, default=DEFAULT_NEW)
    p.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output-root", type=Path, default=DEFAULT_SINGLE_OUTPUT)
    p.add_argument("--fiveband-root", type=Path, default=None,
                   help="Original 5-band held-out results; default existing project location")
    p.add_argument("--task", choices=TASKS, default="pddecision")
    p.add_argument("--band", choices=("all",) + BANDS, default="all")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--fold", choices=GROUPS)
    g.add_argument("--all", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--models", default="transformer", help="transformer or transformer,linear")
    p.add_argument("--views", default="full", help="full or full,inter,within")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    try:
        models = _parse_csv_names(args.models, MODELS)
        views = _parse_csv_names(args.views, VIEWS)
    except ValueError as ex:
        p.error(str(ex))
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.lr <= 0:
        p.error("Training hyperparameters must be positive")
    if not (args.all or args.fold or args.dry_run or args.summary_only):
        p.error("Choose --all, --fold, --dry-run or --summary-only")
    bands = BANDS if args.band == "all" else (args.band,)
    import torch
    torch.set_num_threads(2)
    samples = {gr: load_group(group=gr, task=args.task, old_root=args.old_root,
                              extra_root=args.extra_root, manifest_root=args.manifest_root)
               for gr in GROUPS}
    print(f"VERIFIED: {len(samples)} groups x 40 aligned trials x 5 source PLV bands; no EEG/PLV modified")
    for gname in GROUPS:
        print(f"  {gname}: positive={int(samples[gname].labels.sum())}/40")
    if args.dry_run:
        print(f"DRY RUN: would train {len(bands)} band(s), {len(GROUPS) if args.all else 1} fold(s), "
              f"{len(models)*len(views)} learned arm(s) per fold; no files written")
        return
    task_root = args.output_root / args.task
    conf = dict(task=args.task, models=models, views=views, seed=args.seed,
                epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, lr=args.lr)
    if not args.summary_only:
        folds = GROUPS if args.all else (args.fold,)
        for band in bands:
            for heldout in folds:
                folder = task_root / band / f"heldout_{heldout}"
                contract = _configuration(band=band, **conf)
                if folder.exists() and args.resume:
                    verify_fold(folder=folder, samples=samples, band=band,
                                config=contract, expected_models=models, expected_views=views)
                    print(f"SKIP VERIFIED {band} {heldout}")
                    continue
                result = run_fold(samples=samples, heldout=heldout, band=band,
                                  output_root=task_root, models=models, views=views,
                                  seed=args.seed, epochs=args.epochs,
                                  patience=args.patience, batch_size=args.batch_size,
                                  learning_rate=args.lr)
                print(f"SUCCESS {band:5s} heldout={heldout}: {len(result)-1} learned arm(s), "
                      f"40 test trials, independent validation={fixed_group_split(heldout)[1]}")
    if (args.all or args.summary_only) and args.band == "all":
        orig = args.fiveband_root if args.fiveband_root is not None else DEFAULT_OUTPUT / args.task
        comparison = make_summary(task_root=task_root, samples=samples,
                                  bands=BANDS, models=models, views=views,
                                  config_values=conf, fiveband_root=orig)
        print(f"SUCCESS: single-band comparison: {task_root / 'aggregate' / 'single_band_comparison.csv'}")
        for r in comparison:
            if r["model"] == "train_prior":
                continue
            ba = "NA" if r["balanced_accuracy"] is None else f"{r['balanced_accuracy']:.3f}"
            print(f" {r['source']:19s} {r['band']:9s} {r['model']:11s} {r['view']:6s} "
                  f"correct={r['correct']}/440 acc={r['accuracy']:.3f} BA={ba} AUC={r['auroc']:.3f}")
    elif args.all:
        print("Completed one band; use --all --band all --resume to finish all bands and aggregate")
    elif args.summary_only:
        p.error("Summary-only requires --band all")
    print("EXPLORATORY: frequency-only input comparison; no pre-choice/causal-neural claim")


if __name__ == "__main__":
    main()

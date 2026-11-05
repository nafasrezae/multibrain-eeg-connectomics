#!/usr/bin/env python3
"""Leakage-safe exploratory single-layer Transformer, ds007822 5-band PLV.

Adapts the old TokenIdentityExpert token->projection->position->encoder->pool
pattern, NOT its pretrained weights, fatigue labels, identity heads or teacher.
Uses *trial-level* verified PLV (not trial-mean multiplex matrices).

11 group-isolated outer folds: each 1 test triad, 1 validation triad,
9 training triads. Explicit within / inter / full ablations, plus a linear
no-attention comparator. Label is majority C (>=2 C of 3) in the BIDS
choice pattern; does NOT assert event-timed pre-choice decoding.

All outputs write once, staged atomically, source read only. Scientific status:
exploratory, unreviewed ICA, no verified synchronized clocks/event anchor.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from multibrain_eeg_connectomics.models.frequency_tokens import (
    BANDS, FEATURE_DIM, TrainOnlyStandardizer, VIEWS, behavior_labels,
    mask_view, plv_to_tokens,
)
from multibrain_eeg_connectomics.models.single_layer_encoder import (
    FlattenedLinearBaseline, SingleLayerFrequencyTransformer,
)
from build_pd_five_band_multilayer import (
    BAND_HZ, DEFAULT_MANIFEST, DEFAULT_NEW, DEFAULT_OLD, GROUPS, POLICY,
    read_network, sha256_file,
)

TASKS = ("pddecision", "pdfeedback")
MODELS = ("linear", "transformer")
DEFAULT_OUTPUT = Path("outputs/group_bci_transformer") / f"{POLICY}_matched3s_fiveband_majorityC_v1"
PRED_FIELDS = ("heldout_group", "validation_group", "model", "view", "task",
               "trial_id", "choice_pattern", "true_majority_C", "predicted_majority_C",
               "probability_majority_C")
SCORE_FIELDS = ("heldout_group", "validation_group", "model", "view", "task", "n_test",
                "test_positive", "accuracy", "balanced_accuracy", "auroc", "logloss",
                "brier", "validation_logloss_selected", "best_epoch")


@dataclass(frozen=True)
class GroupTrials:
    group: str
    task: str
    ids: tuple[int, ...]
    choices: tuple[str, ...]
    features: np.ndarray  # [trial, five frequency bands, 102]
    labels: np.ndarray    # majority C, derived from original choices
    hashes: dict[str, dict[str, str]]


def load_group(*, group: str, task: str, old_root: Path, extra_root: Path,
               manifest_root: Path, n_trials: int = 40, channel_set: str = "nonfrontal") -> GroupTrials:
    if group not in GROUPS or task not in TASKS or channel_set != "nonfrontal":
        raise ValueError("Expected known ds007822 group/task and exploratory 16-channel policy")
    if n_trials < 2:
        raise ValueError("Too few trials")
    manifest_file = manifest_root / group / f"{group}_provisional_manifest.json"
    manifest_hash = sha256_file(manifest_file)
    full = []
    first = None
    hashes = {"manifest": {"path": str(manifest_file), "sha256": manifest_hash}}
    for band in BANDS:
        verified = read_network(
            group=group, task=task, band=band, channel_set=channel_set,
            old_root=old_root, extra_root=extra_root,
            manifest_hash=manifest_hash, n_trials=n_trials,
        )
        root = extra_root if band in ("delta", "gamma") else old_root
        path = root / group / f"{group}_{task}_{band}_{channel_set}_matched3s.npz"
        meta_path = path.with_suffix(".json")
        with np.load(path, allow_pickle=False) as archive:
            mats = np.asarray(archive["supra"], dtype=np.float64)
            ids = tuple(map(int, archive["trial_ids"]))
            choices = tuple(map(str, archive["choice_patterns"]))
            persons = tuple(map(str, archive["participant_ids"]))
            channels = tuple(map(str, archive["channel_names"]))
            stored_intra = np.asarray(archive["mean_intra_per_trial"])
            stored_inter = np.asarray(archive["mean_inter_per_trial"])
        refs = (ids, choices, persons, channels)
        if refs != (verified["trial_ids"], verified["choice_patterns"],
                    verified["participant_ids"], verified["channel_names"]):
            raise ValueError(f"Source modified between verification and read: {group}/{band}")
        if first is None:
            first = refs
        elif refs != first:
            raise ValueError(f"Misaligned trials/labels across five frequency bands: {group}/{task}/{band}")
        if mats.shape != (n_trials, 48, 48):
            raise ValueError(f"Unexpected trial-wise adjacency: {path}")
        # Audit the independently stored per-trial pair/block means.
        intra = np.stack([
            (mats[..., j*16:(j+1)*16, j*16:(j+1)*16].sum(axis=(-2, -1)) - 16) / (16*15)
            for j in range(3)], axis=-1)
        inter = np.stack([
            mats[..., a*16:(a+1)*16, b*16:(b+1)*16].mean(axis=(-2, -1))
            for a, b in ((0, 1), (0, 2), (1, 2))], axis=-1)
        if (not np.allclose(intra, stored_intra, atol=1e-9, rtol=0)
                or not np.allclose(inter, stored_inter, atol=1e-9, rtol=0)):
            raise ValueError(f"Stored per-trial PLV means mismatch: {path}")
        hashes[band] = {"network": sha256_file(path), "metadata": sha256_file(meta_path)}
        full.append(mats)
    assert first is not None
    ids, choices, persons, channels = first
    features = plv_to_tokens(np.stack(full, axis=1))
    labels = behavior_labels(choices)
    if len(set(ids)) != n_trials or len(choices) != n_trials:
        raise ValueError("Duplicate trials or missing choices")
    return GroupTrials(group, task, ids, choices, features, labels, hashes)


def fixed_group_split(heldout: str) -> tuple[tuple[str, ...], str, str]:
    if heldout not in GROUPS:
        raise ValueError("Unknown group")
    validation = GROUPS[(GROUPS.index(heldout) + 1) % len(GROUPS)]
    train = tuple(g for g in GROUPS if g not in {heldout, validation})
    if len(train) != 9 or len(set(train) | {heldout, validation}) != 11:
        raise RuntimeError("Invalid group-isolated split")
    return train, validation, heldout


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n0 or not n1:
        return None
    # Mann-Whitney U, average ranks for ties. No sklearn dependency.
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(y), dtype=float)
    v = p[order]
    i = 0
    while i < len(y):
        j = i + 1
        while j < len(y) and v[j] == v[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return float((ranks[y == 1].sum() - n1*(n1+1)/2) / (n1*n0))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) == 0 or p.shape != y.shape or not np.all(np.isin(y, (0, 1))) or not np.isfinite(p).all() or np.any((p<0) | (p>1)):
        raise ValueError("Invalid predictions")
    pred = (p >= .5).astype(int)
    clipped = np.clip(p, 1e-7, 1-1e-7)
    recall = [float(np.mean(pred[y == v] == v)) for v in (0, 1) if np.any(y == v)]
    return {
        "n_test": len(y), "test_positive": int(y.sum()),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recall)) if len(recall) == 2 else None,
        "auroc": _safe_auc(y, p),
        "logloss": float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
        "brier": float(np.mean((p-y)**2)),
    }


def train_one(*, train_x: np.ndarray, train_y: np.ndarray,
              val_x: np.ndarray, val_y: np.ndarray,
              test_x: np.ndarray, model_name: str, seed: int,
              epochs: int = 40, patience: int = 8,
              batch_size: int = 64, learning_rate: float = .001):
    import torch
    import torch.nn.functional as F
    if model_name not in MODELS or epochs < 1 or patience < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Invalid training specification")
    if train_x.shape[1:] != (5, FEATURE_DIM) or val_x.shape[1:] != train_x.shape[1:] or test_x.shape[1:] != train_x.shape[1:]:
        raise ValueError("Feature shapes differ")
    if any(len(x) == 0 for x in (train_x, val_x, test_x)) or train_y.shape != (len(train_x),) or val_y.shape != (len(val_x),):
        raise ValueError("Invalid split sizes")
    if set(np.unique(train_y).tolist()) != {0, 1}:
        raise ValueError("TRAIN groups have only one class; cannot train a binary classifier")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = (SingleLayerFrequencyTransformer() if model_name == "transformer"
             else FlattenedLinearBaseline())
    model.cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=.01)
    counts = np.bincount(train_y, minlength=2)
    weights = torch.tensor(len(train_y)/(2.0*counts), dtype=torch.float32)
    train_t = torch.from_numpy(train_x).float()
    train_y_t = torch.from_numpy(train_y).long()
    val_t = torch.from_numpy(val_x).float()
    val_y_t = torch.from_numpy(val_y).long()
    test_t = torch.from_numpy(test_x).float()
    best_loss, best_epoch, best_state = math.inf, -1, None
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(train_t), generator=generator)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_t[indices])
            loss = F.cross_entropy(logits, train_y_t[indices], weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            # Validation ONLY selects checkpoint, no test evaluation here.
            current_loss = float(F.cross_entropy(model(val_t), val_y_t).item())
        if current_loss < best_loss - 1e-8:
            best_loss, best_epoch = current_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.softmax(model(test_t), dim=-1)[:, 1].numpy().copy()
    return best_state, test_probs, best_epoch, best_loss


def _parse_csv_names(text: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    parts = tuple(v.strip() for v in text.split(","))
    if not parts or len(set(parts)) != len(parts) or not set(parts).issubset(allowed):
        raise ValueError(f"Expected unique comma-separated values among: {allowed}")
    return parts


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def run_fold(*, samples: dict[str, GroupTrials], heldout: str, output_root: Path,
             models: tuple[str, ...], views: tuple[str, ...], seed: int,
             epochs: int, patience: int, batch_size: int, learning_rate: float) -> list[dict]:
    import torch
    train_groups, val_group, test_group = fixed_group_split(heldout)
    folder = output_root / f"heldout_{heldout}"
    if folder.exists():
        raise FileExistsError(f"Refusing overwrite: {folder}")
    train_y = np.concatenate([samples[g].labels for g in train_groups])
    val_y = samples[val_group].labels
    test_y = samples[test_group].labels
    if set(np.unique(train_y).tolist()) != {0, 1}:
        raise ValueError("TRAIN groups do not contain both behavioral labels")
    output_root.mkdir(parents=True, exist_ok=True)
    score_rows, prediction_rows, model_manifest = [], [], {}
    with tempfile.TemporaryDirectory(prefix=f".stage_{heldout}_", dir=output_root) as d:
        stage = Path(d)
        # Non-EEG baseline uses TRAIN prevalence, never test prevalence.
        prior = float(train_y.mean())
        prior_probs = np.full(len(test_y), prior)
        prior_metrics = metrics(test_y, prior_probs)
        clipped_prior = float(np.clip(prior, 1e-7, 1 - 1e-7))
        val_prior_loss = float(-np.mean(val_y*np.log(clipped_prior) + (1-val_y)*np.log1p(-clipped_prior)))
        prior_metrics.update({"heldout_group": heldout, "validation_group": val_group,
                              "model": "train_prior", "view": "none",
                              "task": samples[heldout].task,
                              "validation_logloss_selected": val_prior_loss,
                              "best_epoch": 0})
        score_rows.append(prior_metrics)
        for j, p in enumerate(prior_probs):
            prediction_rows.append({
                "heldout_group": heldout, "validation_group": val_group,
                "model": "train_prior", "view": "none", "task": samples[heldout].task,
                "trial_id": samples[heldout].ids[j],
                "choice_pattern": samples[heldout].choices[j],
                "true_majority_C": int(test_y[j]),
                "predicted_majority_C": int(p >= .5),
                "probability_majority_C": float(p),
            })
        for view in views:
            raw_train = np.concatenate([mask_view(samples[g].features, view) for g in train_groups])
            raw_val = mask_view(samples[val_group].features, view)
            raw_test = mask_view(samples[test_group].features, view)
            standardizer = TrainOnlyStandardizer().fit(raw_train)
            train_x = standardizer.transform(raw_train)
            val_x = standardizer.transform(raw_val)
            test_x = standardizer.transform(raw_test)
            # Exact masked dimensions remain zero after train-only normalization.
            if view != "full":
                unavailable = slice(48, 96) if view == "within" else slice(0, 48)
                if np.any(test_x[..., unavailable] != 0):
                    raise RuntimeError("Masked features became nonzero")
            np.savez_compressed(stage / f"normalizer_{view}.npz",
                                mean=standardizer.mean, scale=standardizer.scale,
                                train_groups=np.asarray(train_groups))
            for model_name in models:
                spec_seed = seed + 100 * GROUPS.index(heldout) + 10 * VIEWS.index(view) + MODELS.index(model_name)
                state, probabilities, best_epoch, selected = train_one(
                    train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y,
                    test_x=test_x, model_name=model_name, seed=spec_seed,
                    epochs=epochs, patience=patience, batch_size=batch_size,
                    learning_rate=learning_rate,
                )
                score = metrics(test_y, probabilities)
                score.update({"heldout_group": heldout, "validation_group": val_group,
                              "model": model_name, "view": view,
                              "task": samples[heldout].task,
                              "validation_logloss_selected": selected,
                              "best_epoch": best_epoch})
                score_rows.append(score)
                for j, p in enumerate(probabilities):
                    prediction_rows.append({
                        "heldout_group": heldout, "validation_group": val_group,
                        "model": model_name, "view": view, "task": samples[heldout].task,
                        "trial_id": samples[heldout].ids[j],
                        "choice_pattern": samples[heldout].choices[j],
                        "true_majority_C": int(test_y[j]),
                        "predicted_majority_C": int(p >= .5),
                        "probability_majority_C": float(p),
                    })
                filename = f"{model_name}_{view}.pt"
                torch.save(state, stage / filename)
                extra = {}
                if model_name == "transformer":
                    # Reconstruct the selected model on TEST only after model
                    # selection finished; no test feedback into training.
                    selected_model = SingleLayerFrequencyTransformer()
                    selected_model.load_state_dict(state)
                    selected_model.eval()
                    with torch.no_grad():
                        attention = selected_model.attention_maps(torch.from_numpy(test_x)).numpy()
                    if attention.shape != (len(test_x), 5, 5) or not np.allclose(
                            attention.sum(axis=-1), 1, atol=1e-5):
                        raise RuntimeError("Invalid Transformer attention map")
                    attention_file = f"attention_{view}.npz"
                    np.savez_compressed(stage / attention_file,
                                        attention=attention,
                                        trial_ids=np.asarray(samples[test_group].ids),
                                        band_names=np.asarray(BANDS))
                    extra = {"attention_map": attention_file,
                             "attention_sha256": sha256_file(stage / attention_file)}
                model_manifest[f"{model_name}_{view}"] = {
                    "initial_seed": spec_seed, "checkpoint": filename,
                    "checkpoint_sha256": sha256_file(stage / filename),
                    "normalizer": f"normalizer_{view}.npz",
                    "best_epoch_validation_only": best_epoch,
                    "best_validation_logloss": selected,
                    **extra,
                }
        _write_csv(stage / "scores.csv", SCORE_FIELDS, score_rows)
        _write_csv(stage / "test_predictions.csv", PRED_FIELDS, prediction_rows)
        manifest = {
            "status": "EXPLORATORY_PROVISIONAL_NOT_NEURAL_INFERENCE",
            "model_source_adapted_from": "TokenIdentityExpert frequency-band token -> projection -> learned positional embedding -> TransformerEncoder -> token norm -> token-mean pooling -> normalized embedding",
            "original_legacy_weights_reused": False,
            "transformer_layers": 1, "frequency_bands": list(BANDS),
            "frequency_band_hz": {b: list(BAND_HZ[b]) for b in BANDS},
            "feature_dim_per_band": FEATURE_DIM, "n_brains": 3,
            "channels_per_brain": 16,
            "task": samples[heldout].task,
            "target": "majority_C: 1 iff 2 or 3 players chose C",
            "target_source": "original trial-wise ds007822 choice_patterns; not identity or fatigue labels",
            "train_groups": list(train_groups), "validation_group": val_group,
            "locked_test_group": test_group,
            "train_trial_count": int(sum(len(samples[g].labels) for g in train_groups)),
            "validation_trial_count": int(len(val_y)),
            "test_trial_count": int(len(test_y)),
            "train_class_counts": np.bincount(train_y, minlength=2).tolist(),
            "validation_class_counts": np.bincount(val_y, minlength=2).tolist(),
            "test_class_counts_for_reporting_only": np.bincount(test_y, minlength=2).tolist(),
            "non_eeg_baseline": "train_prior; probability is proportion majority-C in 9 training groups",
            "model_specs": model_manifest,
            "test_predictions_sha256": sha256_file(stage / "test_predictions.csv"),
            "scores_sha256": sha256_file(stage / "scores.csv"),
            "source_hashes": {g: samples[g].hashes for g in GROUPS},
            "training": {"seed": seed, "max_epochs": epochs, "early_stop_patience": patience,
                         "batch_size": batch_size, "learning_rate": learning_rate,
                         "optimizer": "AdamW", "selection": "best validation-group logloss",
                         "normalization": "fit on 9 train groups only, per band and feature; clip +/-8"},
            "limitations": ["Provisional unreviewed ICA", "Not verified: cross-device synchronization or event-clock equivalence",
                            "No pseudo-triad / stimulus surrogate control", "Delta effective phase 1 second",
                            "Gamma susceptible to muscle EMG", "Choice timing relative to EEG epoch unverified; NOT prospective prediction",
                            "16-channel data-informed selection; full versus inter-only ablations exploratory"],
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)
    return score_rows


def summarize(*, root: Path, require_complete: bool, output: Path | None = None) -> list[dict]:
    folders = [root / f"heldout_{g}" for g in GROUPS]
    if require_complete and any(not d.is_dir() for d in folders):
        raise FileNotFoundError("All 11 held-out groups required for final aggregate")
    rows = []
    for folder in folders:
        if not folder.is_dir():
            continue
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        hold = folder.name.removeprefix("heldout_")
        expected_train, expected_val, _ = fixed_group_split(hold)
        if (manifest.get("status") != "EXPLORATORY_PROVISIONAL_NOT_NEURAL_INFERENCE"
                or manifest.get("locked_test_group") != hold
                or manifest.get("validation_group") != expected_val
                or tuple(manifest.get("train_groups", [])) != expected_train):
            raise ValueError(f"Invalid fold provenance: {folder}")
        path = folder / "scores.csv"
        if sha256_file(path) != manifest["scores_sha256"] or sha256_file(folder / "test_predictions.csv") != manifest["test_predictions_sha256"]:
            raise ValueError(f"Tampered fold results: {folder}")
        for spec in manifest["model_specs"].values():
            if sha256_file(folder / spec["checkpoint"]) != spec["checkpoint_sha256"]:
                raise ValueError(f"Tampered model checkpoint: {folder}")
            if "attention_map" in spec and sha256_file(folder / spec["attention_map"]) != spec["attention_sha256"]:
                raise ValueError(f"Tampered attention map: {folder}")
        with path.open(encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise FileNotFoundError("No complete folds found")
    # Cross-fold aggregation: each triad contributes exactly one independent
    # held-out score per model/view. No per-trial significance tests.
    keys = {(r["model"], r["view"]) for r in rows}
    aggregate = []
    for model, view in sorted(keys):
        subset = [r for r in rows if (r["model"], r["view"]) == (model, view)]
        groups = [r["heldout_group"] for r in subset]
        if len(groups) != len(set(groups)) or (require_complete and set(groups) != set(GROUPS)):
            raise ValueError("Duplicate/missing held-out group for model/view")
        def summary_metric(key: str):
            nums = [float(r[key]) for r in subset if r[key] not in ("", "None", None)]
            return (float(np.mean(nums)) if nums else None, len(nums))
        acc, _ = summary_metric("accuracy")
        ba, nba = summary_metric("balanced_accuracy")
        auc, nauc = summary_metric("auroc")
        loss, _ = summary_metric("logloss")
        aggregate.append({"model": model, "view": view, "folds": len(subset),
                          "mean_group_accuracy": acc, "mean_group_balanced_accuracy": ba,
                          "groups_with_both_classes_balanced_acc": nba,
                          "mean_group_auroc": auc, "groups_with_both_classes_auroc": nauc,
                          "mean_group_logloss": loss})
    if output is not None:
        if output.exists():
            raise FileExistsError(f"Refusing overwrite: {output}")
        output.mkdir(parents=True)
        columns = ("model", "view", "folds", "mean_group_accuracy", "mean_group_balanced_accuracy",
                   "groups_with_both_classes_balanced_acc", "mean_group_auroc",
                   "groups_with_both_classes_auroc", "mean_group_logloss")
        _write_csv(output / "group_isolated_model_comparison.csv", columns, aggregate)
        (output / "README.txt").write_text(
            "EXPLORATORY: independent held-out group metrics; no test-group model selection, no claims about neural coupling.\n"
            "Comparisons between 6 model/view arms are descriptive, not confirmatory.\n",
            encoding="utf-8",
        )
    return aggregate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-root", type=Path, default=DEFAULT_OLD)
    p.add_argument("--extra-root", type=Path, default=DEFAULT_NEW)
    p.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--task", choices=TASKS, default="pddecision")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--fold", choices=GROUPS)
    pick.add_argument("--all", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--resume", action="store_true", help="Skip VERIFIED existing folds; never overwrite")
    p.add_argument("--models", default="linear,transformer")
    p.add_argument("--views", default="full,within,inter")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    try:
        models = _parse_csv_names(args.models, MODELS)
        views = _parse_csv_names(args.views, VIEWS)
    except ValueError as e:
        p.error(str(e))
    if args.summary_only:
        task_root = args.output_root / args.task
        agg = summarize(root=task_root, require_complete=True,
                        output=task_root / "aggregate")
        for row in agg:
            print("MODEL", row)
        return
    if not (args.dry_run or args.all or args.fold):
        p.error("Choose --dry-run, --all, or --fold G01")
    import torch
    torch.set_num_threads(2)
    samples = {
        g: load_group(group=g, task=args.task, old_root=args.old_root,
                      extra_root=args.extra_root, manifest_root=args.manifest_root)
        for g in GROUPS
    }
    print("AUDITED: 11 groups x 40 trials x 5 bands x 48 nodes; token tensor [440,5,102]")
    for g in GROUPS:
        print(f"{g}: majority_C={int(samples[g].labels.sum())}/{len(samples[g].labels)}; "
              f"source={args.task}")
    if args.dry_run:
        print("DRY RUN: all 55 frequency-layer source networks verified; no training or files written")
        return
    folds = GROUPS if args.all else (args.fold,)
    output_root = args.output_root / args.task
    for heldout in folds:
        folder = output_root / f"heldout_{heldout}"
        if folder.exists() and args.resume:
            # Validate existing outputs and exact contract before skipping.
            summarize(root=output_root, require_complete=False)
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if (meta["task"] != args.task or meta["training"]["seed"] != args.seed
                    or meta["training"]["max_epochs"] != args.epochs
                    or meta["training"]["early_stop_patience"] != args.patience
                    or meta["training"]["batch_size"] != args.batch_size
                    or meta["training"]["learning_rate"] != args.lr
                    or set(meta["model_specs"]) != {f"{m}_{v}" for m in models for v in views}
                    or meta["source_hashes"] != {g: samples[g].hashes for g in GROUPS}):
                raise ValueError(f"Cannot --resume incompatible existing fold: {heldout}")
            print(f"SKIP {heldout}: existing verified fold (--resume)")
            continue
        scores = run_fold(samples=samples, heldout=heldout, output_root=output_root,
                          models=models, views=views, seed=args.seed, epochs=args.epochs,
                          patience=args.patience, batch_size=args.batch_size,
                          learning_rate=args.lr)
        print(f"SUCCESS heldout={heldout}, validation={fixed_group_split(heldout)[1]}, "
              f"arms={len(scores)}, independent_test_trials={len(samples[heldout].labels)}")
    if args.all:
        aggregate_dir = output_root / "aggregate"
        if not aggregate_dir.exists():
            table = summarize(root=output_root, require_complete=True, output=aggregate_dir)
            print(f"SUCCESS all 11 group-isolated folds; {len(table)} model/view arms -> {aggregate_dir}")
            for row in table:
                print(f"  {row['model']:11s} {row['view']:6s}: group_accuracy={row['mean_group_accuracy']:.3f} "
                      f"balanced={row['mean_group_balanced_accuracy']} AUC={row['mean_group_auroc']}")
        else:
            print("Aggregate already exists; not modified")
    print("EXPLORATORY ONLY: behavioral labels/event anchor/synchronization unresolved; no neural coupling claim")


if __name__ == "__main__":
    main()

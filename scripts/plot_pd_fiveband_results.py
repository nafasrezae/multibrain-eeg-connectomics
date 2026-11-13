#!/usr/bin/env python3
"""Plot real saved ds007822 five-band PLV/Transformer results (read-only).

Each figure is exported as high-resolution PNG and editable SVG. Every metric
is recomputed from the saved CSVs, not hard-coded from terminal output.
Optional sanity controls, trial-alignment data, PLV and topology results are
plotted when their verified output folders are present.

Exploratory figures only: label timing, ICA approval and synchronized clocks
are unresolved. Attention is model attention, NOT brain cross-frequency coupling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
VIEWS = ("full", "inter", "within")
ARMS = (("transformer", "full"), ("transformer", "inter"),
        ("transformer", "within"), ("linear", "full"),
        ("linear", "inter"), ("linear", "within"), ("train_prior", "none"))
ROOT = Path("outputs/group_bci_transformer")
BASENAME = "v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1"
DEFAULT_MODELS = ROOT / BASENAME / "pddecision"
DEFAULT_CONTROLS = ROOT / (BASENAME + "_sanity_controls_v1") / "pddecision" / "aggregate" / "control_comparison.csv"
DEFAULT_ALIGNMENT = ROOT / (BASENAME + "_trial_alignment_v1") / "pddecision" / "aggregate"
DEFAULT_PLV = (Path("outputs/plv_ica_provisional") /
               "v1_eye0_p95_provisional_matched3s_delta_gamma" /
               "aggregate_nonfrontal")
DEFAULT_TOPOLOGY = (Path("outputs/topology_ica_provisional") /
                    "v1_eye0_p95_provisional_matched3s_5band_nonfrontal_weighted_topology_v1")
DEFAULT_OUTPUT = Path("outputs/figures_pd_fiveband_transformer_v1")
C = {"full": "#2563eb", "inter": "#0d9488", "within": "#d97706",
     "linear": "#64748b", "prior": "#9ca3af", "positive": "#2563eb",
     "negative": "#e07a5f"}


def read_csv(path: Path, required: tuple[str, ...] = ()) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required source not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"CSV missing required columns {required}: {path}; got {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty source: {path}")
    return rows


def sha256(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            dig.update(chunk)
    return dig.hexdigest()


def checked_int(s: str, name: str) -> int:
    try:
        v = int(s)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {name}: {s}") from exc
    return v


def checked_probability(s: str) -> float:
    try:
        p = float(s)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid prediction probability: {s}") from exc
    if not np.isfinite(p) or p < 0 or p > 1:
        raise ValueError(f"Invalid prediction probability: {s}")
    return p


def load_predictions(root: Path, groups=GROUPS) -> tuple[dict, dict]:
    data, hashes = {}, {}
    for group in groups:
        folder = root / f"heldout_{group}"
        pred_path = folder / "test_predictions.csv"
        manifest_path = folder / "manifest.json"
        rows = read_csv(pred_path, ("heldout_group", "trial_id", "choice_pattern", "model", "view",
                                    "true_majority_C", "predicted_majority_C", "probability_majority_C"))
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("locked_test_group") != group or manifest.get("test_predictions_sha256") != sha256(pred_path):
                raise ValueError(f"Manifest/prediction checksum disagreement: {group}")
            hashes[str(manifest_path)] = sha256(manifest_path)
        if len(rows) != 40 * len(ARMS):
            raise ValueError(f"Expected {40*len(ARMS)} predictions for {group}, found {len(rows)}")
        hashes[str(pred_path)] = sha256(pred_path)
        group_arms = {}
        ref_trials = None
        for model, view in ARMS:
            chosen = [r for r in rows if r["model"] == model and r["view"] == view]
            if len(chosen) != 40:
                raise ValueError(f"Expected 40 examples for {group}/{model}/{view}, found {len(chosen)}")
            ids = [checked_int(r["trial_id"], "trial_id") for r in chosen]
            labels = np.array([checked_int(r["true_majority_C"], "label") for r in chosen], dtype=int)
            pred = np.array([checked_int(r["predicted_majority_C"], "predicted label") for r in chosen], dtype=int)
            probs = np.array([checked_probability(r["probability_majority_C"]) for r in chosen])
            choices = [r["choice_pattern"] for r in chosen]
            if len(set(ids)) != 40 or not np.all(np.isin(labels, [0, 1])) or not np.all(np.isin(pred, [0, 1])):
                raise ValueError(f"Invalid trials or labels for {group}/{model}/{view}")
            if any(len(c) != 3 or any(x.upper() not in "CD" for x in c) or
                   int(c.upper().count("C") >= 2) != int(labels[i]) for i, c in enumerate(choices)):
                raise ValueError(f"Inconsistent source choices and majority_C: {group}")
            if not np.array_equal(pred, (probs >= .5).astype(int)):
                raise ValueError(f"Inconsistent stored predictions: {group}/{model}/{view}")
            if any(r["heldout_group"] != group for r in chosen):
                raise ValueError(f"Incorrect heldout labels: {group}")
            trial_ref = (tuple(ids), tuple(choices), tuple(labels))
            if ref_trials is None:
                ref_trials = trial_ref
            elif ref_trials != trial_ref:
                raise ValueError(f"Trial alignment mismatch between models: {group}")
            group_arms[(model, view)] = (labels, probs)
        data[group] = group_arms
    return data, hashes


def roc_points(y: np.ndarray, scores: np.ndarray):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or not set(np.unique(y)).issubset({0, 1}) or y.min() == y.max():
        raise ValueError("ROC requires two observed classes")
    order = np.argsort(-scores, kind="mergesort")
    y = y[order]
    scores = scores[order]
    selected = np.r_[np.nonzero(np.diff(scores))[0], len(scores)-1]
    tps = np.cumsum(y == 1)[selected]
    fps = np.cumsum(y == 0)[selected]
    tpr = np.r_[0., tps / np.sum(y == 1)]
    fpr = np.r_[0., fps / np.sum(y == 0)]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, auc


def collect(data: dict, arm: tuple[str, str]):
    ys = np.concatenate([data[g][arm][0] for g in data])
    probs = np.concatenate([data[g][arm][1] for g in data])
    return ys, probs


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p >= .5
    tn = int(np.sum((y == 0) & (~pred)))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & (~pred)))
    tp = int(np.sum((y == 1) & pred))
    _, _, auc = roc_points(y, p)
    return {"accuracy": (tn + tp)/len(y), "balanced_accuracy": .5*(tn/(tn+fp)+tp/(tp+fn)),
            "auc": auc, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def pretty(ax, title: str, subtitle: str = ""):
    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=17)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=9,
                color="#596579", ha="left", va="bottom")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.16)
    ax.set_axisbelow(True)


def export(fig, destination: Path, name: str, hashes: dict):
    fig.savefig(destination / (name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(destination / (name + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    hashes[name + ".png"] = sha256(destination / (name + ".png"))
    hashes[name + ".svg"] = sha256(destination / (name + ".svg"))


def fig_class_counts(data, directory, generated):
    positives = [int(data[g][("transformer", "full")][0].sum()) for g in data]
    negatives = [40-v for v in positives]
    fig, ax = plt.subplots(figsize=(10.7, 5.2))
    x = np.arange(len(data))
    ax.bar(x, positives, color=C["positive"], width=.70, label="Majority C (label 1)")
    ax.bar(x, negatives, bottom=positives, color=C["negative"], width=.70, label="Majority D (label 0)")
    ax.set_xticks(x, list(data)); ax.set_ylim(0, 46); ax.set_ylabel("Trials per held-out triad")
    pretty(ax, "Behavioral class distribution", "Observed trial-wise choices; 40 trials in each of 11 groups")
    ax.legend(loc="upper right", frameon=False)
    export(fig, directory, "01_class_balance", generated)


def fig_model_comparison(data, directory, generated):
    names = ["Transformer\nFull", "Transformer\nInter", "Transformer\nWithin",
             "Linear\nFull", "Linear\nInter", "Linear\nWithin", "Train prior\n(no EEG)"]
    vals = [summary(*collect(data, arm)) for arm in ARMS]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5.4))
    w = .36
    ax.bar(x-w/2, [v["accuracy"] for v in vals], width=w, color="#1d4ed8", label="Accuracy")
    ax.bar(x+w/2, [v["balanced_accuracy"] for v in vals], width=w, color="#0f766e", label="Pooled balanced accuracy")
    ax.set_xticks(x, names); ax.set_ylim(0, 1.11); ax.set_ylabel("Score")
    for i, v in enumerate(vals):
        ax.text(i-w/2, v["accuracy"]+.018, f'{v["accuracy"]:.3f}', ha="center", fontsize=8, rotation=90)
        ax.text(i+w/2, v["balanced_accuracy"]+.018, f'{v["balanced_accuracy"]:.3f}', ha="center", fontsize=8, rotation=90)
    pretty(ax, "Model comparison on group-held-out predictions", "Pooled descriptive metrics: 440 trials from 11 independent triads")
    ax.legend(frameon=False, ncol=2)
    export(fig, directory, "02_model_comparison", generated)


def fig_group_accuracy(data, directory, generated):
    fig, ax = plt.subplots(figsize=(11.3, 5.4))
    x = np.arange(len(data)); width=.22
    for k, view in enumerate(VIEWS):
        vals = [np.mean((data[g][("transformer", view)][1]>=.5) == data[g][("transformer", view)][0]) for g in data]
        ax.bar(x+(k-1)*width, vals, width, label=view.capitalize(), color=C[view])
    y = [data[g][("transformer", "full")][0] for g in data]
    singles = [i for i, arr in enumerate(y) if len(set(arr)) == 1]
    for i in singles:
        ax.axvspan(i-.48, i+.48, color="#f4b183", alpha=.15, zorder=0)
        ax.text(i, 1.04, "1 class", ha="center", fontsize=8, color="#a65328")
    ax.set_xticks(x, list(data)); ax.set_ylim(0, 1.16); ax.set_ylabel("Accuracy in held-out triad")
    pretty(ax, "Transformer generalization by held-out group", "Shaded groups contain only one behavioral class; their within-group AUC is undefined")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    export(fig, directory, "03_groupwise_accuracy", generated)


def fig_confusions(data, directory, generated):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), constrained_layout=True)
    for ax, view in zip(axes, VIEWS):
        v = summary(*collect(data, ("transformer", view)))
        m = np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(1, v["tp"]))
        for (i, j), count in np.ndenumerate(m):
            ax.text(j, i, f"{count}", ha="center", va="center", fontsize=20,
                    color="white" if count >= max(1, v["tp"])*.5 else "#16283b", weight="bold")
        ax.set_xticks((0,1), ("0 (D-majority)", "1 (C-majority)"), rotation=20, fontsize=8)
        ax.set_yticks((0,1), ("0 (D-majority)", "1 (C-majority)"), fontsize=8)
        ax.set_xlabel("Predicted label"); ax.set_ylabel("Observed label")
        ax.set_title(f"{view.capitalize()} — {v['accuracy']:.1%}", weight="bold")
    fig.suptitle("Transformer confusion matrices | 11 held-out triads combined", fontsize=14, weight="bold")
    export(fig, directory, "04_confusion_matrices", generated)


def fig_rocs(data, directory, generated):
    fig, ax = plt.subplots(figsize=(6.8, 6.3))
    for view in VIEWS:
        fpr, tpr, auc = roc_points(*collect(data, ("transformer", view)))
        ax.plot(fpr, tpr, lw=2.5, label=f"Transformer {view} (AUC {auc:.3f})", color=C[view])
    fpr, tpr, auc = roc_points(*collect(data, ("train_prior", "none")))
    ax.plot(fpr, tpr, linestyle=":", lw=1.8, color="#64748b", label=f"Train prior (AUC {auc:.3f})")
    ax.plot([0,1],[0,1], "--", color="#b2b9c4", linewidth=1)
    ax.set(xlim=(-.02,1.02), ylim=(-.02,1.02), xlabel="False positive rate", ylabel="True positive rate")
    pretty(ax, "ROC curves: held-out Transformer predictions", "Pooled trial-level AUC; not the mean of seven dual-class group AUCs")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    export(fig, directory, "05_roc_curves", generated)


def fig_attention(root, groups, directory, generated, sources):
    view = "full"
    mats=[]
    for group in groups:
        folder = root / f"heldout_{group}"
        path = folder / f"attention_{view}.npz"
        with np.load(path, allow_pickle=False) as a:
            att = np.asarray(a["attention"], dtype=float)
            bands = tuple(map(str, a["band_names"]))
            ids = list(map(int, a["trial_ids"]))
        if att.shape != (40,5,5) or bands != BANDS or len(set(ids))!=40 or not np.isfinite(att).all():
            raise ValueError(f"Invalid full Transformer attention: {path}")
        if not np.allclose(att.sum(axis=-1), 1, atol=1e-5):
            raise ValueError(f"Attention not row-normalized: {path}")
        sources[str(path)] = sha256(path)
        mats.append(np.mean(att, axis=0))
    avg = np.mean(mats, axis=0)
    fig, ax = plt.subplots(figsize=(6.8, 5.7))
    image=ax.imshow(avg, cmap="viridis", vmin=0, vmax=max(.4, float(avg.max())))
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f"{avg[i,j]:.3f}", ha="center", va="center",
                    color="white" if avg[i,j] < .30 else "#101828", fontsize=10)
    ax.set_xticks(range(5), [b.title() for b in BANDS]); ax.set_yticks(range(5), [b.title() for b in BANDS])
    ax.set(xlabel="Key frequency token", ylabel="Query frequency token")
    ax.set_title("Transformer Full: average frequency-token attention", loc="left", fontsize=13, weight="bold", pad=15)
    fig.colorbar(image, ax=ax, shrink=.82, label="Attention weight (mean over 440 held-out trials)")
    fig.text(.12,.01,"MODEL attention only — not measured cross-frequency connectivity or causal importance", fontsize=8, color="#6b7280")
    export(fig, directory, "06_frequency_attention", generated)


def fig_sanity(path, directory, generated, sources):
    rows = read_csv(path, ("arm", "rep", "pooled_balanced_accuracy"))
    sources[str(path)] = sha256(path)
    lookup = defaultdict(list)
    for r in rows:
        k = r["arm"]
        lookup[k].append(checked_probability(r["pooled_balanced_accuracy"]))
    expected = ("original_transformer_full", "original_transformer_inter", "trial_index_only",
                "shuffled_labels_transformer_full", "shuffled_labels_transformer_inter")
    if not all(k in lookup for k in expected):
        raise ValueError(f"Control arms missing in {path}: {set(expected)-set(lookup)}")
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    xloc={"original_transformer_full":0, "shuffled_labels_transformer_full":1,
          "original_transformer_inter":2.6, "shuffled_labels_transformer_inter":3.6,
          "trial_index_only":5.2}
    labels={"original_transformer_full":"Original\nFull", "shuffled_labels_transformer_full":"Shuffled labels\nFull",
            "original_transformer_inter":"Original\nInter", "shuffled_labels_transformer_inter":"Shuffled labels\nInter",
            "trial_index_only":"Trial index\n(no EEG)"}
    rng = np.random.default_rng(2026)
    for name in expected:
        vals=lookup[name]
        x = xloc[name]
        is_original = name.startswith("original")
        color=C["full"] if "_full" in name else C["inter"] if "_inter" in name else "#64748b"
        for value in vals:
            ax.scatter(x + (rng.random()-.5)*.18, value, s=92 if is_original else 55,
                       color=color if is_original else "#b9c4d0", edgecolor="white", linewidth=.7, zorder=3)
        ax.hlines(float(np.mean(vals)), x-.23,x+.23, lw=2.2, color=color)
    ax.set_xticks([xloc[k] for k in expected], [labels[k] for k in expected]); ax.set_ylim(.3,1.07)
    ax.set_ylabel("Pooled balanced accuracy")
    pretty(ax, "Sanity controls: original vs shuffled-label training", "Each dot is a control repetition; shuffled labels preserve class counts within groups")
    export(fig, directory, "07_training_sanity_controls", generated)


def fig_alignment(folder, directory, generated, sources):
    null_file = folder / "alignment_null_distributions.csv"
    sums_file = folder / "alignment_summary.csv"
    rows=read_csv(null_file, ("view","method","pooled_balanced_accuracy"))
    stats=read_csv(sums_file, ("view","method","observed_pooled_balanced_accuracy",
                              "null_q95_pooled_balanced_accuracy"))
    sources[str(null_file)] = sha256(null_file)
    sources[str(sums_file)] = sha256(sums_file)
    fig, axes=plt.subplots(2,2,figsize=(10.8,7.2),constrained_layout=True)
    for i, view in enumerate(("full","inter")):
        for j, method in enumerate(("within_group_permutation","within_group_nonzero_circular_shift")):
            ax=axes[i,j]
            vals=np.array([float(r["pooled_balanced_accuracy"]) for r in rows if r["view"]==view and r["method"]==method], dtype=float)
            s=[r for r in stats if r["view"]==view and r["method"]==method]
            if len(vals)<10 or len(s)!=1 or not np.isfinite(vals).all():
                raise ValueError(f"Incomplete alignment distribution: {view}/{method}")
            obs=checked_probability(s[0]["observed_pooled_balanced_accuracy"])
            q95=checked_probability(s[0]["null_q95_pooled_balanced_accuracy"])
            ax.hist(vals, bins=35, color="#a5b4fc" if view=="full" else "#99f6e4", edgecolor="white", alpha=.92)
            ax.axvline(q95,color="#b45309",lw=1.9,linestyle="--",label=f"Null 95th: {q95:.3f}")
            ax.axvline(obs,color=C[view],lw=2.4,label=f"Observed: {obs:.3f}")
            ax.set_xlabel("Pooled balanced accuracy"); ax.set_ylabel("Number of reassigned runs")
            ax.set_title(f"{view.title()} | {'Permutation' if j==0 else 'Circular shift'}",weight="bold")
            ax.legend(fontsize=8,frameon=False)
    fig.suptitle("Trial alignment diagnostics | frozen Transformer predictions", fontsize=15, weight="bold")
    export(fig, directory, "08_trial_alignment_nulls", generated)


def fig_plv(folder, directory, generated, sources):
    file=folder / "triad_paired_deltas.csv"
    rows=read_csv(file,("group","band","delta_intra","delta_inter"))
    if len(rows)!=55 or len({(r["group"], r["band"]) for r in rows})!=55:
        raise ValueError("Expected 11 groups x 5 bands in PLV paired deltas")
    sources[str(file)]=sha256(file)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),sharey=True,constrained_layout=True)
    for ax,kind in zip(axes,("intra","inter")):
        for j, band in enumerate(BANDS):
            vals=np.array([float(r[f"delta_{kind}"]) for r in rows if r["band"]==band],float)
            if len(vals)!=11 or not np.isfinite(vals).all():
                raise ValueError(f"Incomplete five-band PLV deltas: {band}/{kind}")
            jitter=np.linspace(-.19,.19,len(vals))
            ax.scatter(j+jitter, vals, s=17,color="#9ca3af",alpha=.8,zorder=2)
            ax.scatter(j, vals.mean(), marker="D",s=69,color="#2563eb" if kind=="intra" else "#0d9488",zorder=3)
        ax.axhline(0,linewidth=1,color="#64748b")
        ax.set_xticks(range(5), [b.title() for b in BANDS]);ax.set_ylabel("PLV difference: Feedback − Decision")
        ax.set_title("Within-brain" if kind=="intra" else "Between-brain",weight="bold")
        ax.grid(axis="y",alpha=.17);ax.set_axisbelow(True)
    fig.suptitle("Five-band matched-3s PLV differences | n=11 triads",weight="bold",fontsize=14)
    fig.text(.28,.01,"Small dots: triads   |   Diamonds: triad means   |   Exploratory / provisional ICA",fontsize=9,color="#64748b")
    export(fig,directory,"09_fiveband_plv_deltas",generated)


def fig_topology(folder, directory, generated, sources):
    file=folder / "paired_triad_topology_deltas.csv"
    rows=read_csv(file,("group","band","delta_mean_brain_strength","delta_triad_mean_strength"))
    if len(rows)!=55 or len({(r["group"],r["band"]) for r in rows}) != 55:
        raise ValueError("Expected 55 paired topology rows")
    sources[str(file)]=sha256(file)
    fig,ax=plt.subplots(figsize=(10.2,5.0))
    x=np.arange(5)
    for i,(kind,label,color) in enumerate((("delta_mean_brain_strength","Within-brain strength",C["full"]),
                                           ("delta_triad_mean_strength","48-node triad strength",C["inter"]))):
        means=[]
        for band in BANDS:
            vals=np.array([float(r[kind]) for r in rows if r["band"]==band])
            if len(vals)!=11 or not np.isfinite(vals).all():
                raise ValueError(f"Invalid topology deltas: {band}")
            means.append(float(vals.mean()))
        ax.bar(x+(i-.5)*.33,means,width=.33,label=label,color=color)
    ax.axhline(0,color="#64748b",lw=1)
    ax.set_xticks(x,[b.title() for b in BANDS]); ax.set_ylabel("Mean strength difference (Feedback − Decision)")
    pretty(ax,"Weighted graph strength changes in all five layers","Mean of 11 matched triad differences; topology metrics may track overall PLV")
    ax.legend(frameon=False)
    export(fig,directory,"10_multilayer_topology_strength",generated)


def generate(model_root: Path, output: Path, *, controls: Path = DEFAULT_CONTROLS,
             alignment: Path = DEFAULT_ALIGNMENT, plv: Path = DEFAULT_PLV,
             topology: Path = DEFAULT_TOPOLOGY, include_optional: bool = True):
    if output.exists():
        raise FileExistsError(f"Output exists; refusing overwrite: {output}\nUse --output with a fresh folder name.")
    data, sources = load_predictions(model_root)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig_hashes={}
    skipped=[]
    with tempfile.TemporaryDirectory(prefix=".pd_figures_stage_", dir=output.parent) as tmp:
        stage=Path(tmp)
        fig_class_counts(data,stage,fig_hashes)
        fig_model_comparison(data,stage,fig_hashes)
        fig_group_accuracy(data,stage,fig_hashes)
        fig_confusions(data,stage,fig_hashes)
        fig_rocs(data,stage,fig_hashes)
        fig_attention(model_root,tuple(data),stage,fig_hashes,sources)
        if include_optional:
            for path,call in ((controls,lambda:fig_sanity(controls,stage,fig_hashes,sources)),
                              (alignment / "alignment_summary.csv",lambda:fig_alignment(alignment,stage,fig_hashes,sources)),
                              (plv / "triad_paired_deltas.csv",lambda:fig_plv(plv,stage,fig_hashes,sources)),
                              (topology / "paired_triad_topology_deltas.csv",lambda:fig_topology(topology,stage,fig_hashes,sources))):
                if path.is_file():
                    call()
                else:
                    skipped.append(str(path))
        scores={f"{m}/{v}":summary(*collect(data,(m,v))) for m,v in ARMS}
        payload={
            "status":"EXPLORATORY_RESULTS_FIGURES_NOT_PROSPECTIVE_NEURAL_COUPLING_INFERENCE",
            "task":"pddecision", "n_independent_triads":len(data),
            "n_heldout_trial_predictions":sum(len(data[g][("transformer","full")][0]) for g in data),
            "metric_scope":"Pooled descriptive held-out trial metrics (NOT macro averages or independent-trial p-values)",
            "scores":scores,"figure_hashes_sha256":fig_hashes,
            "input_hashes_sha256":sources,"skipped_optional_sources":skipped,
            "cautions":["Unreviewed provisional ICA; physical interdevice synchrony not verified",
                        "EEG window versus choice time not independently verified",
                        "Five-band attention is MODEL attention not physiology / cross-frequency coupling",
                        "Group folds share training triads; 440 trials are not independent groups",
                        "Delta short effective phase window; Gamma sensitive to EMG"],
        }
        (stage / "figures_manifest.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        stage.rename(output)
    return list(sorted(k for k in fig_hashes if k.endswith(".png"))), skipped


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path,default=DEFAULT_MODELS,help="Original model pddecision folder")
    ap.add_argument("--controls",type=Path,default=DEFAULT_CONTROLS)
    ap.add_argument("--alignment",type=Path,default=DEFAULT_ALIGNMENT)
    ap.add_argument("--plv",type=Path,default=DEFAULT_PLV)
    ap.add_argument("--topology",type=Path,default=DEFAULT_TOPOLOGY)
    ap.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument("--core-only",action="store_true",help="Render only Transformer figures (01-06)")
    args=ap.parse_args()
    files,skipped=generate(args.models,args.output,controls=args.controls,
                           alignment=args.alignment,plv=args.plv,topology=args.topology,
                           include_optional=not args.core_only)
    print(f"SUCCESS: {len(files)} publication-style figures (PNG 300 dpi + vector SVG) -> {args.output}")
    for name in files:print(" ",name)
    if skipped:
        print("NOTE: optional missing results were not invented:")
        for p in skipped: print(" -",p)
    print("NO model retraining, no PLV/ICA changes. Descriptive/exploratory figures only.")


if __name__=="__main__":
    main()

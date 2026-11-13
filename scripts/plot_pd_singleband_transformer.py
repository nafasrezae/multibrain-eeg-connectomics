#!/usr/bin/env python3
"""Make two descriptive plots from audited five single-band Transformer outputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from run_pd_singleband_transformer import BANDS, DEFAULT_SINGLE_OUTPUT, GROUPS


def plot_results(*, comparison: Path, predictions: Path, outdir: Path,
                 view: str = "full", model: str = "transformer") -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with comparison.open(newline="", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    with predictions.open(newline="", encoding="utf-8") as f:
        trials = list(csv.DictReader(f))
    if not summary or not trials:
        raise ValueError("Missing metrics/predictions")
    rows = {(r["band"], r["source"]): r for r in summary if r["model"] == model and r["view"] == view}
    if not all((band, "single_band") in rows for band in BANDS):
        raise ValueError("Incomplete five-band comparison")
    selected = [rows[(band, "single_band")] for band in BANDS]
    labels = [b.title() for b in BANDS]
    if ("all_five", "original_five_band") in rows:
        labels.append("All five")
        selected.append(rows[("all_five", "original_five_band")])
    accuracy = [float(r["accuracy"]) for r in selected]
    balanced = [float(r["balanced_accuracy"]) for r in selected]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    bars1 = ax.bar(x - .19, accuracy, width=.38, label="Accuracy")
    bars2 = ax.bar(x + .19, balanced, width=.38, label="Pooled balanced accuracy")
    for bar in (*bars1, *bars2):
        ax.annotate(f"{bar.get_height():.3f}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Held-out score")
    ax.set_title(f"Independent single-band {model.title()} ({view})\n11 held-out triads; 440 test trials")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    first = outdir / f"single_band_{model}_{view}_comparison"
    fig.savefig(first.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(first.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    matrices = np.full((len(BANDS), len(GROUPS)), np.nan)
    for i, band in enumerate(BANDS):
        for j, group in enumerate(GROUPS):
            subset = [r for r in trials if r["band"] == band and r["model"] == model
                      and r["view"] == view and r["heldout_group"] == group]
            if len(subset) != 40:
                raise ValueError(f"Expected 40 {band}/{group} predictions")
            matrices[i, j] = np.mean([int(r["predicted_majority_C"]) == int(r["true_majority_C"])
                                      for r in subset])
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    im = ax.imshow(matrices, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(GROUPS)), GROUPS)
    ax.set_yticks(range(len(BANDS)), [b.title() for b in BANDS])
    ax.set_xlabel("Held-out triad")
    ax.set_title(f"Independent held-out group accuracy: {model.title()} ({view})")
    for i in range(len(BANDS)):
        for j in range(len(GROUPS)):
            ax.text(j, i, f"{matrices[i,j]:.2f}", va="center", ha="center",
                    color="white" if matrices[i,j] < .65 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Accuracy")
    fig.tight_layout()
    second = outdir / f"single_band_{model}_{view}_group_heatmap"
    fig.savefig(second.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(second.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return [first.with_suffix(".png"), second.with_suffix(".png")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_SINGLE_OUTPUT / "pddecision")
    p.add_argument("--view", choices=("full", "inter", "within"), default="full")
    p.add_argument("--model", choices=("transformer", "linear"), default="transformer")
    args = p.parse_args()
    root = args.root / "aggregate"
    figs = plot_results(comparison=root / "single_band_comparison.csv",
                        predictions=root / "single_band_predictions.csv",
                        outdir=args.root / "figures", view=args.view, model=args.model)
    for fig in figs:
        print(f"SAVED {fig} and SVG")

if __name__ == "__main__":
    main()

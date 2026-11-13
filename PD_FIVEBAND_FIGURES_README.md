# Results figures for the five-band EEG Transformer (ds007822)

Creates **up to 10 publication-style plots** from existing saved results, without retraining, recomputing PLV, changing ICA, or modifying saved predictions. Each result is saved as **300-dpi PNG and scalable SVG**, accompanied by `figures_manifest.json` with every input file's SHA-256 and re-computed evaluation metrics.

## Install and run from macOS repository root

```bash
unzip ~/Downloads/pd_publication_figures.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_plot_results.py -v
python3 scripts/plot_pd_fiveband_results.py
```

Only two dependencies: `numpy` and `matplotlib` (both already used in your EEG project). Does not need PyTorch to plot saved results. Figures are saved to:

`outputs/figures_pd_fiveband_transformer_v1/`

**Write once:** running the command again with the same output folder raises `FileExistsError` instead of overwriting results. To make an alternate copy:

```bash
python3 scripts/plot_pd_fiveband_results.py --output outputs/figures_pd_fiveband_transformer_v2
```

## The 10 figures

1. `01_class_balance` — class counts per triad from the actual held-out test labels (majority C vs majority D).
2. `02_model_comparison` — *pooled* accuracy and balanced accuracy for 3 Transformer views, 3 linear baselines and train-prior baseline.
3. `03_groupwise_accuracy` — Transformer held-out accuracy for each of the 11 triads. Highlights groups that have only one observed class.
4. `04_confusion_matrices` — pooled Full, Inter and Within confusion matrices (observed label by predicted label).
5. `05_roc_curves` — *pooled* ROC curves from stored trial probabilities, not training results. This AUC is **not** the average group-wise AUC (which is only defined for seven dual-class groups).
6. `06_frequency_attention` — average 5×5 Transformer **model attention** from all 11 held-out group `attention_full.npz` files. **Not physiological cross-frequency coherence or causal feature importance.**
7. `07_training_sanity_controls` — original and shuffled-label training BA, plus trial-index baseline.
8. `08_trial_alignment_nulls` — empirical trial-reassignment and circular-shift null distributions vs original BA.
9. `09_fiveband_plv_deltas` — Feedback minus Decision, intra/inter-brain, individual group and group-mean, all five frequency bands.
10. `10_multilayer_topology_strength` — the five-band paired changes in within-brain vs full 48-node network mean strength.

Figures 7–10 are optional: if source CSVs are missing, the plot is skipped and the exact missing path is printed. Figures 1–6 require all 11 existing Transformer held-out folders and original 5×5 attention files. The code verifies prediction file hashes against the original fold manifest, 40 unique trial IDs per group, label/choice consistency, and the exact seven expected model arms; it refuses to render invalid sources rather than silently invent values. Existing source files are always read-only.

## Scientific cautions

- The target is **majority-C behavioral choice per three-person triad trial**, not verified mental cooperation or true neural coupling.
- Independent testing unit is the triad (**11 triads**). Trials within triads are correlated. Pooled metrics over 440 trials are descriptive; they are not 440 independent observations for significance testing.
- The current EEG epoch's ordering relative to the behavioral response and sample-level cross-device synchronization are unresolved.
- ICA is provisional; Delta has a short effective analysis window and Gamma may contain EMG contamination.
- Attention matrices describe an inference model's frequency-token attention, not physiology.
- No training history is saved by the current model pipeline, so the script does **not** fabricate training-loss-vs-epoch curves.

Plots use English labels to ensure good PDF/slide compatibility and correct cross-platform font rendering.

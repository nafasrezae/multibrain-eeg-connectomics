# Fixed-model trial-alignment controls for five-band Transformer

This package adds **fast held-out trial-alignment controls** to the existing ds007822 five-band Transformer pipeline. Run after the original `run_pd_five_band_transformer.py` 11-fold training. Does **not** retrain any model or modify EEG/PLV/network files.

## What it checks

The original model made predictions for each held-out group's 40 trials. For each group separately, retain all 40 true labels and the **exact same 40 original model probabilities**, but break their trial-by-trial correspondence:

- **Within-group random permutation:** permutes the 40 frozen model probabilities independently in each held-out group.
- **Within-group nonzero circular shift:** rotates the 40 probabilities by 1..39 trials, preserving their order and autocorrelation while disrupting exact alignment.

Each view (full, inter) runs 2000 repetitions of each method by default (8000 inexpensive diagnostics total). The main outputs compare observed pooled balanced accuracy and the mean AUC across only the 7 dual-class groups with the shuffled/shifted null distributions. Reports diagnostic Monte Carlo tail proportions, **not formal p-values**. The cross-fold trained predictors are not statistically independent and temporal exchangeability is unknown.

Crucial interpretation: if original accuracy remains much larger than these controls, the model is trial-aligned rather than only capturing an overall group class tendency. This still **does not prove neural origin, genuinely pre-choice prediction, or synchronized inter-brain coupling**; the original behavioral event time and sample-level device synchronization are not verified. A stimulus/response artifact could also be trial-aligned.

## Installation and run

From the repository root:

```bash
unzip ~/Downloads/pd_transformer_trial_alignment.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_transformer_trial_alignment.py -v
PYTHONPATH=src python3 scripts/audit_pd_transformer_trial_alignment.py --repeats 2000 --resume
```

The script verifies original 11-fold results and hashes, source prediction labels/choice patterns, unique trial IDs and full/inter trial alignment. It reads original model probabilities; no model weights are loaded or refitted. Original predictions are a deterministic function of each test trial's features, making within-triad probability permutation equivalent to permuting those features for frozen independent-trial inference.

New output:

`outputs/group_bci_transformer/v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1_trial_alignment_v1/pddecision/aggregate/`

Files: `alignment_summary.csv`, `alignment_null_distributions.csv`, `manifest.json` (source hashes and output integrity). With `--resume`, only an exact verified matching result can be skipped; changing `--repeats` requires a new `--output-root`.

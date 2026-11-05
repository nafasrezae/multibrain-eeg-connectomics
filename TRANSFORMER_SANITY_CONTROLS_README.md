# Five-band EEG Transformer: independent sanity controls (v1)

**Exploratory analysis only.** Reuses the existing audited 11-group five-band PLV token loader and original Transformer test predictions. This add-on never overwrites ICA, PLV, networks, checkpoints, or previous predictions.

## Research issue

Previous 11-group leave-one-triad-out evaluation produced Transformer accuracy of 0.959 (full), 0.932 (inter), and 0.907 (within). These are unusually high. They do not establish genuine pre-choice EEG decoding or inter-brain coupling because the behavioral event anchor and synchronization remain unverified.

This script checks two important non-EEG/negative controls:

1. **Trial-position-only baseline:** index bucket frequency model. Uses only row position (1 to 40), not EEG or held-out group labels. Each of 11 folds uses 9 train groups; bucket count and smoothing selected on the *one separate validation group*. Tests whether trial order/protocol timing can predict behavior.
2. **Groupwise shuffled-label Transformer:** original full/inter frequency-token Transformer architecture, with the labels separately permuted *inside each of the 9 train groups and the validation group*, preserving each group's positive count. Held-out EEG features and held-out true labels are untouched. Uses same model training hyperparameters and validation-based checkpoint selection as original. A few repeats are **diagnostic, not an exact permutation p-value**. They do not exclude all types of leakage or common-stimulus confounding.
3. **Original prediction comparison:** original held-out transformer predictions are verified against the current source trial IDs and choice patterns; original 11-fold manifests, scores, predictions, and checkpoint hashes are audited before evaluation.

The aggregate presents **pooled confusion metrics across 440 held-out trials**, plus separate **group-macro** accuracy, BA, and AUC. One-class held-out groups have no defined within-group BA/AUC, so they are not treated as 0 or 1. Trials within a triad are correlated; pooled metrics must not be interpreted as 440 independent groups.

## Install and run from project root

```bash
unzip ~/Downloads/pd_transformer_sanity_controls.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_transformer_controls.py -v
PYTHONPATH=src python3 scripts/audit_pd_transformer_controls.py --all --permutations 3 --resume
```

The last command trains **3 x 2 x 11 = 66 shuffled-label diagnostic Transformer fits** (full and inter) and computes the 11 trial-order baselines. With a slow CPU, run a smoke test first:

```bash
PYTHONPATH=src python3 scripts/audit_pd_transformer_controls.py --fold G01 --permutations 3 --resume
PYTHONPATH=src python3 scripts/audit_pd_transformer_controls.py --all --permutations 3 --resume
```

`--resume` skips only verified same-configuration completed groups. If a run stops part-way, rerun the exact command. To change number of permutations, specify a **new** `--output-root`, rather than overwriting the first run.

To validate the full existing dataset without training, run `PYTHONPATH=src python3 scripts/audit_pd_transformer_controls.py --dry-run`.

## Output

`outputs/group_bci_transformer/v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1_sanity_controls_v1/pddecision/aggregate/control_comparison.csv`

Arms include `original_transformer_full`, `original_transformer_inter`, `trial_index_only`, and `shuffled_labels_transformer_full/inter` with separate repetitions. Fold-level raw predictions, scores, checksums, model config, and source hashes are written to `heldout_Gxx/` folders atomically. Writes are exclusive and cannot overwrite existing files.

### Interpretation

- If **trial-index-only** approaches original Transformer performance, protocol/trial-order shortcut is a strong concern.
- If **shuffled-label training** approaches the original model's performance, dataset imbalance, group prevalence, feature artifacts, or other shortcuts deserve urgent scrutiny.
- Even if **both controls underperform**, this does **not** verify that EEG precedes behavior, or that cross-brain PLV reflects genuine synchronization. These require event-timing checks, independent-signal surrogates, class-stratified group-level evaluation, and replication.
- Linear baselines in previous run already showed near-perfect AUC for some views despite substantially lower accuracy, so calibrating decision thresholds may be more important than added model complexity.

## Scientific status

Unreviewed provisional ICA. Five bands include short-effective-window Delta and artifact-sensitive Gamma. Channel subset selected prior to this model. Time alignment of choices relative to EEG decision epochs, sample-level cross-device synchronization, and common-stimulus controls are outstanding. No neural-coupling or pre-event prediction inference.

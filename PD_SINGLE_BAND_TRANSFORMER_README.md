# Five independent single-band PLV Transformer experiments

This add-on uses your existing **trial-level** matched-3s PLV for Delta (1–4 Hz), Theta (4–7), Alpha (8–13), Beta (13–30) and Gamma (30–45 Hz). It reuses your existing `run_pd_five_band_transformer.py`, `frequency_tokens.py` and `single_layer_encoder.py` **without modifying them**. The original five-band checkpoints, saved EEG, ICA, PLV, matrices and figures remain unchanged.

## IMPORTANT: What is and isn't a single-band Transformer here?

Each experiment uses **only information from the chosen band**, but the **exact original five-token Transformer architecture** is retained for comparability. The four inactive frequency slots are zeroed **before train-only normalization** and verified to remain zero afterward. The encoder can still attend to its learned positional/constant slots. Thus the correct description is a **five-slot Transformer with one informative frequency input**, not a distinct true single-token architecture, and attention involving zeroed slots is NOT meaningful physiological cross-frequency coupling. A one-token encoder would change the mechanism of attention and not provide a direct architecture-matched comparison.

Every Trial's active band contributes 102 features: 48 intra-brain channel strengths, 48 inter-brain channel strengths, three average intra-brain PLVs and three inter-brain-pair PLVs. No participant ID or label enters the feature tensor. The target remains `majority_C=1` iff at least two of three players selected C.

## Install (in the repo root on macOS)

```bash
unzip ~/Downloads/pd_singleband_transformer.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_singleband_transformer.py -v
```

Read-only source audit:

```bash
PYTHONPATH=src python3 scripts/run_pd_singleband_transformer.py --dry-run
```

**Primary five-band experiment: 55 independent training runs (5 bands × 11 held-out triads); only Full features for each band.** The original model uses 40 max epochs, 8 early-stop patience, 64 batch size, AdamW lr 0.001 and seed 2026, all kept:

```bash
PYTHONPATH=src python3 scripts/run_pd_singleband_transformer.py --all --resume
```

Safe restart of the same command if interrupted; verified completed folds are skipped, and existing outputs are never overwritten. All 11 outer folds reserve one entirely unseen triad for TEST, a different one for validation, and the other nine for train. Normalization is fitted on train groups only. An all-C test triad receives a valid accuracy but undefined per-group AUC and balanced accuracy; pooled balanced accuracy uses all 440 trials and both classes. Independent units are 11 triads, NOT 440 people or independent trials.

To test just one band for all 11 held-out groups:

```bash
PYTHONPATH=src python3 scripts/run_pd_singleband_transformer.py --all --band delta --resume
```

Then use `--all --band all --resume` to finish any other bands and create a final five-band aggregate.

**Optional secondary comparison** (new output root required, since the primary run uses Full only):

```bash
PYTHONPATH=src python3 scripts/run_pd_singleband_transformer.py --all --resume --views full,inter,within --output-root outputs/group_bci_transformer_singleband_all_views
```

This runs 165 Transformer fits (5 bands × 11 held-out groups × 3 connectivity views), with each view separately trained/validated. For linear reference models include `--models transformer,linear` in a **new output root**; do not silently overwrite/merge incompatible model protocols.

## Outputs

Default folder:

`outputs/group_bci_transformer/v1_eye0_p95_provisional_matched3s_singleband_majorityC_v1/pddecision/`

Each band has 11 `heldout_Gxx` folders containing `test_predictions.csv`, `scores.csv`, the selected `.pt` checkpoint, the train-only `.npz` normalizer and a provenance manifest. An `aggregate` folder is written only after every requested band and every held-out fold is complete, with:

* `single_band_comparison.csv`: train-prior baseline, five independent band results, and (when the unchanged original 5-band experiment exists and passes checksum/label verification) the original five-band Transformer comparator. Fields include **pooled Accuracy, pooled Balanced Accuracy, pooled AUROC**, plus mean group-level metrics and group coverage.
* `single_band_predictions.csv`: every held-out, trial-level prediction for all five bands, enabling paired group-level comparisons.
* `manifest.json`: integrity hashes, training protocol and exact source references.

The comparison includes original five-band runs **only if their real on-disk files are present and valid**; it never inserts previously reported performance numbers manually.

## Two figures (optional, requires matplotlib)

```bash
python3 scripts/plot_pd_singleband_transformer.py
```

Outputs in `<output_root>/pddecision/figures/`: PNG (300 dpi) and SVG for (a) overall accuracy/balanced accuracy comparison, including original five-band reference if available, and (b) 5 × 11 held-out triad accuracy heatmap.

For Inter/Within view experiments using the alternate root, e.g.:

```bash
python3 scripts/plot_pd_singleband_transformer.py --root outputs/group_bci_transformer_singleband_all_views/pddecision --view inter
```

## Verification & limitations

- Test suite checks original 5-token Transformer forward/backprop, isolation of the other 4 bands, every train/validation/test split, train-only scaling, trial alignment, automatic write-once and refusal to resume altered checkpoints/sources, complete five-band aggregation and actual rendering.
- Internal tests used **synthetic** data; no claim of actual single-band performance until run on the Mac repository.
- These are POST-HOC exploratory model comparisons. Significant differences between bands require properly controlled group-level inference and potentially a separate confirmatory dataset; selecting the best band after inspecting test data is not an unbiased held-out confirmation.
- The decision EEG window's placement relative to the actual choice remains unverified; ICA is provisional; inter-device EEG synchronization, common-stimulus response, Delta's short effective phase window and Gamma EMG remain limitations.

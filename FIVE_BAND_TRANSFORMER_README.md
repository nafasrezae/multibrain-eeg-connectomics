# Five-frequency single-layer Transformer for triadic PD EEG (exploratory)

**New modeling branch.** Reuses the user's **actual 110 trial-wise PLV networks** already saved for `ds007822`; does not refit ICA, recompute PLV, overwrite the 22 mean multiplexes, or alter previous analyses.

## 1. Exact legacy-code adaptation

In earlier submitted `fatigue_identity` code (the provided Transformer interpretability script, whose `encoder_forward_with_stages()` and `transformer_attention_maps()` expose the original `TokenIdentityExpert`), the architecture consists of:

`input_tokenizer -> input_normalization -> input_projection + position_embedding -> TransformerEncoder layers -> token_normalization -> mean token pooling -> embedding_projection -> output head`.

This package implements a **new, independent single-layer** adaptation in `src/multibrain_eeg_connectomics/models/single_layer_encoder.py`. One self-attention Transformer layer with 4 heads replaces the original multi-layer setting. Its **5 tokens correspond to frequency bands** in the fixed order **Delta, Theta, Alpha, Beta, Gamma**. Their features come from observed same-band intra- and inter-brain PLV, not from an identity feature store. `fatigue_identity` source modules, old checkpoints/weights, alert/fatigue labels, PERCLOS, subject identity training, enrollment, teacher/student, common-space classifier and reliability gate are **not** reused. The submitted material showed the *forward stages* but did not provide a self-contained original class definition or transferable pretrained weights; this is an architecture adaptation, not an exact checkpoint or architecture reproduction.

## 2. Dataset, labels, and inputs

- Dataset: OpenNeuro `ds007822`, **11 triads**, 3 participants each, 40 matched trials per task and per triad.
- **Primary example:** `pddecision` only. `pdfeedback` optional as a **separate experiment** using `--task pdfeedback`. The same trial from different stages must not be treated as two independent examples across splits.
- Behavioral label from **original observed** `choice_patterns` for the trial: `1 = >=2 participants chose C`; `0 = >=2 participants chose D`. This is **NOT** an externally annotated group success/payoff/cooperation condition, nor a latent intent label.
- Each trial reads five `[48,48]` undirected full PLV matrices (48 nodes = 3 brains × 16 nonfrontal-policy channels).
- **Do NOT feed the 22 mean multiplexes** to the classifier: they are averages over 40 trials and cannot legitimately be paired with per-trial behavioral labels. The adapter reads the 110 per-trial files directly, with source manifest, band metadata, checksums, trial ID and choice-pattern verification.
- For each band: 48 within-person channel strengths (`sum of 15 neighbors /15`); 48 between-person channel strengths (`sum of 32 neighbors /32`); 3 within-person PLV means; 3 between-brain pair means. Thus **102 features per band** and a sample tensor `[5,102]`.
- Original choice-pattern labels are NEVER copied into the input feature tensor. No group/subject ID is an input feature.
- Frequency tokens participate in **model attention**, which is not a measured physiological cross-frequency edge or phase-amplitude coupling. Attention weights alone are not causal explanations.

## 3. Leakage-resistant evaluation protocol

There are 11 predeclared leave-one-triad-out **test** folds. In each fold:

- 1 triad is reserved for locked test; 1 *different* triad (cyclic successor) is validation; remaining **9 triads** are train.
- Feature standardization (per band, feature) is fitted on the **9 training triads only**, and reused unchanged on validation and test; clipping at ±8 after z-score.
- Early stopping selects the checkpoint with the lowest validation-group cross-entropy. Test labels are consulted only after checkpoint selection for evaluation.
- Random seeds fixed; no training on the held-out group; no sample-wise random train/test split.
- Three connectivity ablations: `full`, `within` (inter-brain features zeroed), `inter` (within-brain features zeroed); each has its own train-only standardizer.
- Two learned models: `linear` (no-attention flattened logistic baseline) and `transformer` (single-layer band token model). Also always reports **`train_prior`**, a no-EEG baseline derived only from train-label prevalence.
- Macro average **per independent held-out group** in the aggregate, not per EEG sample. Balanced accuracy and AUROC are missing when a held-out group contains only one target class; they are not invented.
- Not a preregistered confirmatory evaluation, and comparison across multiple arms/variants involves selection risk. Keep further tuning separate from the held-out reports.

## 4. Install and run on macOS

Execute in the `multibrain-eeg-connectomics` repo directory. Requires NumPy, PyTorch and your existing connectivity dependencies. This initial implementation runs on **CPU**.

```bash
unzip ~/Downloads/pd_five_band_transformer.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_five_band_transformer.py -v
```

First **read-only audit** of 55 decision-network files and observed label balance (will not train):

```bash
PYTHONPATH=src python3 scripts/run_pd_five_band_transformer.py --dry-run
```

Run all 11 held-out groups, `train_prior` + six learned arms per group; safe to resume after an interruption (verified groups are skipped, no overwrite):

```bash
PYTHONPATH=src python3 scripts/run_pd_five_band_transformer.py --all --resume
```

For a single held-out group first (uses 9 other train and 1 other validation group):

```bash
PYTHONPATH=src python3 scripts/run_pd_five_band_transformer.py --fold G01
```

If a single-fold run was done first, use **`--all --resume` with identical settings** to complete other folds.

The default setting is 40 max epochs, 8-epoch early-stopping patience, batch size 64, learning rate 0.001, seed 2026. To do a **faster smoke training**, use a fresh destination, e.g. `--fold G01 --epochs 8 --output-root outputs/group_bci_transformer_smoke`; do not compare smoke output against a 40-epoch run as if it were the frozen protocol.

After all 11 folders exist, if the aggregate is missing:

```bash
PYTHONPATH=src python3 scripts/run_pd_five_band_transformer.py --summary-only
```

Check PyTorch availability:

```bash
python3 -c 'import torch; print("PyTorch", torch.__version__)'
```

If PyTorch is absent, install it into the *same* Python environment used for the project, then rerun the tests.

## 5. Output

Default:

`outputs/group_bci_transformer/v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1/pddecision/`

- `heldout_Gxx/manifest.json`: immutable train/validation/test split, source hashes, original behavior target, exact model config and scientific limitations.
- `heldout_Gxx/test_predictions.csv`: every held-out trial with true label, model predictions and probability; only one independent test triad/fold.
- `heldout_Gxx/scores.csv`: group-level test metrics per model/view.
- `heldout_Gxx/transformer_<view>.pt` and `linear_<view>.pt`: selected PyTorch state dictionaries (not full serialized Python models).
- `heldout_Gxx/normalizer_<view>.npz`: train-only means/scales.
- `heldout_Gxx/attention_<view>.npz`: per-held-out-trial `[5,5]` **model attention** averaged over four heads; band order included. These are **not EEG cross-frequency connectivity** and **not by themselves feature importance**.
- `aggregate/group_isolated_model_comparison.csv`: mean held-out **triad-level** accuracy, balanced accuracy, AUROC, and logloss across 11 test folds, with number of defined group-level AUCs.

Output is staged atomically per group and **cannot overwrite**. `--resume` checks model checkpoints, attention and source network hashes and checks that requested protocol matches before skipping an existing group.

## 6. Scientific warnings

- This is a genuine supervised proof-of-pipeline using real per-trial behavior labels, but no empirical predictive performance is claimed until it is run on the user's Mac.
- **Decision onset vs behavior timestamp is not independently verified**. Do not label this as prospective / real-time prediction of a choice made *later* without verifying timing.
- ICA is provisional and unreviewed; cross-device sampling synchronization and common-stimulus controls remain unverified; interbrain PLV cannot yet be interpreted as verified neural coupling.
- Delta has ~1 second of usable phase following filtering/trimming; Gamma can carry EMG. The selected 16-channel subset is exploratory/data-informed.
- With only 11 independent triads, complex attention models can overfit; compare against the `train_prior` and `linear` controls, and do not declare success because a training loss is low.
- If source hash, trial IDs, choice patterns, or per-trial stored intra/inter summaries disagree, the loader **fails closed** rather than silently aligning by row order.

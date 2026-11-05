# Final technical provenance audit — ds007822 five-band Transformer

**Purpose:** independently audit the technical chain underlying the reported `422 / 440 = 95.91%` held-out accuracy, with no retraining or modifications to the original dataset, provisional ICA, PLV networks, normalizers, checkpoints or predictions.

## Install and run (from repository root)

```bash
unzip ~/Downloads/pd_transformer_final_provenance_audit.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p 'test_pd_transformer_final_provenance.py' -v
PYTHONPATH=src python3 scripts/audit_pd_transformer_final_provenance.py --recompute-trials 2
```

For **all 40 trials per group** rather than two independently recomputed EEG→PLV examples (much more expensive):

```bash
PYTHONPATH=src python3 scripts/audit_pd_transformer_final_provenance.py --recompute-trials 40 \
  --output-root outputs/group_bci_transformer/final_provenance_audit_ALL40
```

Optional flags: `--dataset-root "Prisoner's Dilemma EEG Dataset"` if raw ds007822 is elsewhere, `--dry-run` to check without writing, `--resume` to verify and retain an existing audit report (does not overwrite). An audit written with `--recompute-trials 2` must **not** be reused with `--recompute-trials 40`: select a different output root as shown.

## Tests performed

1. **Raw behavioral labels, per trial, all 11 groups × 40 trials:** independently read the six original per-triad `events.tsv` files (`pddecision` / `pdfeedback`, S01–S03), check trial identity/order, valid choices 1/2, group/person/task identifiers, onset consistency *within BIDS metadata*, reconstruct C/D and `majority_C`, and compare against the separately saved EEG derivatives, all five network bands, and model labels.
2. **Numerical EEG → PLV → Transformer tokens:** load the SHA256-validated provisional EEG derivative, select `[300:1200)` of each 5-second decision epoch (900 samples / 300 Hz), separately filter/Hilbert/trim each selected trial in all Delta/Theta/Alpha/Beta/Gamma bands, compare independently recomputed 48×48 PLV to the frozen saved networks, and compare recomputed `[trial, 5, 102]` tokens with model inputs. Default trial indices 0 and 39 within each group; optional full 40-trial audit.
3. **No train/test leakage in normalization:** recompute each view's normalization from the nine training groups (excluding both the test and validation triad) and compare numerically to saved `normalizer_*.npz`.
4. **Actual checkpoint replay:** independently load the saved frozen Transformer checkpoints for all eleven held-out folds × Full/Within/Inter views and regenerate all predictions. They must numerically match `test_predictions.csv`. Report confusion counts and pooled accuracy from replay (rather than copying the reported accuracy).
5. **Tamper detection / provenance:** validate all PLV hashes, model manifests, saved checkpoint hashes, trial IDs, and output audit hashes. Write the new audit atomically and refuse overwriting it.

## Output

`outputs/group_bci_transformer/v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1_final_provenance_audit_v1/pddecision/aggregate/`

- `trial_evidence.csv` — 440 trial-level original BIDS choice/label checks, EEG crop offsets, original event onsets and epoch-relative sample times.
- `recomputed_plv_evidence.csv` — 55 group×frequency comparisons with numerical PLV and token errors; default 2 trials each, maximum 40 trials each.
- `checkpoint_replay.csv` — 33 held-out checkpoint/view checks with probability reconstruction error and confusion counts.
- `audit_summary.json` — pooled replay accuracy, check statuses and unverified claims.
- `manifest.json` — SHA256 of audit outputs.

## Important scientific limitations — **not a prospective decoding certificate**

- This pipeline inherits `choice == 1 → C` and `choice == 2 → D` from the existing dataset loader. The independent behavioral codebook itself is **not verified** by merely matching TSVs.
- BIDS `events.tsv` **onset** and an EEGLAB epoch's relative `time_axis_s` are not by themselves proof of the EEG interval **preceding a response**. No verified choice-response timestamp on the same physical clock is supplied by this audit. `pre_choice_window_proven` must stay `false`.
- The three persons' identical event onsets in metadata do not prove sample-level cross-device synchronization.
- The audit reconstructs PLV directly from the **saved provisional ICA EEG**, not from refitting ICA to the original `.set` samples. It checks that derivative's manifest and hashes; it does not independently verify upstream source EEG amplitude calibration or ICA quality.
- The label and predicted probabilities being trial-aligned does not exclude response-related motor activity, shared-stimulus confounds, or behavioral artifacts. The reported accuracy is **exploratory behavioral classification**, not proven neural cooperation or pre-choice prediction.
- Delta has only ~1 second of effective phase after edge trimming, and Gamma is vulnerable to EMG.

**Failure behavior:** on any broken BIDS/EEG/PLV/normalizer/checkpoint/trial alignment, the script raises an error before it publishes its output directory. Original files are never modified.

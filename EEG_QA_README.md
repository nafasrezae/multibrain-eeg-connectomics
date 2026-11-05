# Read-only EEG quality assessment (ds007822)

This module is a **descriptive review tool**, not a validated automatic artifact rejection
pipeline or a declaration of article quality. The loaded ds007822 files are already
**epoched and provider-processed**. This workflow never edits original `.set` files,
ICA models, `review.json` files, or cleaned EEG derivatives, and never drops people,
channels or trials.

## Files

- `src/multibrain_eeg_connectomics/preprocessing/eeg_quality_assessment.py`
- `scripts/assess_pd_eeg_quality.py`
- `tests/test_eeg_quality_assessment.py`
- `configs/qa_G01_conservative_preview.json` — **ONLY for the exploratory G01 comparison**, not approval.

## Commands (from the repository root)

First test:

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_eeg_quality_assessment.py -v
```

Before-ICA QA on all 19 channels of the three members of G01, both tasks:

```bash
PYTHONPATH=src python3 scripts/assess_pd_eeg_quality.py \
  --dataset-root "Prisoner's Dilemma EEG Dataset" \
  --group G01 --mode before \
  --output-root outputs/eeg_quality_assessment/before_ica
```

In-memory preview with the existing converged Picard **ICLabel suggestions**:

```bash
PYTHONPATH=src python3 scripts/assess_pd_eeg_quality.py \
  --dataset-root "Prisoner's Dilemma EEG Dataset" \
  --group G01 --mode preview \
  --model-root outputs/preprocessing_ica_picard/seed2026 \
  --output-root outputs/eeg_quality_assessment/picard_all_suggested
```

Sensitivity preview for G01 only, with a **manually specified exploratory comparison**
(G01S01 `[0]`, G01S02 `[0,1]`, G01S03 `[0,1]`):

```bash
PYTHONPATH=src python3 scripts/assess_pd_eeg_quality.py \
  --dataset-root "Prisoner's Dilemma EEG Dataset" \
  --group G01 --mode preview \
  --model-root outputs/preprocessing_ica_picard/seed2026 \
  --preview-map configs/qa_G01_conservative_preview.json \
  --output-root outputs/eeg_quality_assessment/picard_reduced
```

Do NOT change `approved` flags or run `--stage apply` based solely on the QA scores.
For new groups, first fit a separate reviewed ICA model. The `--mode before` command
can be used on G02..G11 without an ICA model.

### Output paths

Each run writes to `<output-root>/<group>/<mode>/`. The program **refuses to
overwrite a nonempty QA output directory**; select a new `--output-root` for reruns.

For G01 (3 persons × 2 tasks × 19 channels × 40 trials):

- `channel_quality.csv`: 114 person/task/channel rows
- `trial_quality.csv`: 240 person/task/trial rows
- `group_quality_summary.json`: model IDs/checksums and data/quality provenance
- Six per-person/task `*_quality.json` reports
- Twelve per-person/task PNGs (`*_channel_metrics.png`, `*_psd.png`)

No output `.npz`, `.set`, or cleaned EEG is written.

### Interpretation and caveats

1. **Three stages are distinct.** `as_loaded` is source provider EEG with its
   original reference, `average_ref_before_ica` uses all 19 scalp channels,
   and `ica_preview` reflects an *unapproved* hypothetical removal. Avoid
   interpreting referencing changes as ICA changes.
2. **Matched central 3-second windows** are used in both tasks for descriptive
   within-task comparisons. They are not confirmed to align with task event zero.
3. Channel metrics include per-channel peak-to-peak and standard deviation,
   provisional flatness and amplitude flags, a robust *within-person* amplitude
   anomaly score, Theta (4–7 Hz), Alpha (8–13 Hz), Beta (13–30 Hz) and
   high-frequency (30–45 Hz) band powers, a 60-Hz line proxy, and
   post/pre median band-power ratios. PSD uses Welch with 2-s windows per
   epoch and preserves the trial structure; nothing is filtered across epochs.
4. **Flags are prompts for human review**, not confirmed broken electrodes,
   muscle contamination or a reason to exclude epochs. PTP can be large from
   eye activity; a flat channel can look nonflat *after* a common-average
   reference, so `as_loaded` flatness is reported separately.
5. Values in microvolts and derived cutoffs remain **provisional** because the
   author-style extra factor of `1e-6` after dataset-loader unit conversion
   has not been independently calibrated against acquisition metadata.
6. The existing ICA was fitted using common-average referencing over all 19
   channels, *without a validated pre-ICA bad-electrode screen*. If a channel
   proves bad, this may require a revised reference, ICA refit, and stability
   re-evaluation **before** applying any ICA model. Do not interpolate blindly:
   interpolation can create dependencies that affect sensor-space PLV.
7. Significant waveform/band-power changes are not by themselves proof of
   bad cleaning, loss of neural information, or successful blink removal.
   Check IC topography, activation times and source calibration too.
8. ICA alone does not validate sample-level inter-device synchronization,
   coupling beyond shared stimuli, or statistical significance of PLV.

## Next steps before rebuilding PLV

Confirm scale and source reference; review bad-electrode candidates and
diagnostics across all three participants; if needed refit ICA after channel
repair/reference policy is frozen; sign component selections with explicit
reasons; validate post-ICA EEG and harmonize trial/window rules; only then
rebuild the triad networks and apply synchronized null controls.

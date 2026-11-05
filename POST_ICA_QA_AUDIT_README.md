# Dataset-wide post-ICA QA preview audit (ds007822)

This is a **read-only, exploratory audit** of the 11 group × 3 participant × 2 task
**unapproved** ICA removal previews. It does not touch source EEG, overwrite ICA
models, change approvals, select/remove components, or calculate PLV.

## Contents

- `scripts/summarize_pd_postica_qa.py`
- `tests/test_summarize_pd_postica_qa.py`
- `POST_ICA_QA_AUDIT_README.md`

## Run from the repository root

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_summarize_pd_postica_qa.py -v

python3 scripts/summarize_pd_postica_qa.py \
  --preview-root outputs/eeg_quality_assessment/picard_all_suggested \
  --before-root outputs/eeg_quality_assessment/before_ica \
  --model-root outputs/preprocessing_ica_picard/seed2026 \
  --output-dir outputs/eeg_quality_assessment/aggregate_postica_preview
```

The output directory must be empty or nonexistent. For a new run, use a new
output directory; do not delete old reports just to rerun.

## Outputs

- `participant_review_queue.csv` — 33 persons ranked for *human review*, including
  worst task-specific median Theta/Alpha/Beta power ratios, candidate IC counts,
  and number of channel-level ICA-effect alerts.
- `person_task_power_ratios.csv` — 66 persons × tasks; within-person median
  ratio across all 19 channels (NOT 19 independent observations).
- `group_task_power_ratios.csv` — 22 groups × tasks; median of three participant
  medians (descriptive, NOT an inter-brain coupling statistic).
- `overview.json` — record counts, heuristic alert levels, descriptive min/median/max.

It verifies all source and preview group metadata, complete and aligned
person/task/channel and trial IDs, same before-ICA baseline PSD and amplitudes,
reported band-power ratio arithmetic, ICA model SHA256, unapproved reviews,
and matching ICLabel-suggested component selections. It fails without writing
summaries if required reports are missing/inconsistent.

### Heuristic review tiers — not diagnostic thresholds

- `A_review_first`: for either task, median Theta power ratio <0.2; Alpha <0.5;
  Beta outside 0.5–2.0; **or** 5+ suggested ICs.
- `B_review_next`: median Theta <0.5; Alpha <0.75; Beta outside 0.75–1.5;
  or 10+ channels with a per-band ICA-effect warning.
- `C_routine_review`: other participants. They STILL require review.

A large power decrease may reflect removal of ocular contamination or removal
of useful neural activity, and a small decrease is NOT proof of good cleaning.
The analysis uses a central 3-second window and the original QA's Welch PSD.
**None** of these tiers approves an IC, diagnoses a broken electrode, or
establishes a published-grade artifact pipeline. Absolute µV calibration,
reference choice, exact event zero, and cross-device synchrony remain unresolved.

## What to do next

Inspect the first-tier participants' ICA component maps, time courses, spectra,
and before/after per-trial signal overlays; examine eye- and muscle-specific
components individually, establish protocol and QC acceptance criteria without
using PLV outcomes, and only then use explicitly reviewed `--stage apply`
for curated lists. Analysis of sensitivity to stricter/looser exclusions is needed.

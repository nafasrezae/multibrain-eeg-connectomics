# ICA human review dossiers — read-only

This step follows the verified Picard/ICLabel and unapproved post-ICA QA audits for
OpenNeuro ds007822. Its output is an evidence *index*, not an automated decision.

## Inputs

- `outputs/eeg_quality_assessment/aggregate_postica_preview/participant_review_queue.csv`
- `outputs/preprocessing_ica_picard/aggregate_fit/components.csv`
- `outputs/preprocessing_ica_picard/seed2026/<group>/` fitted models/reports/topographies
- `outputs/eeg_quality_assessment/picard_all_suggested/<group>/preview/` QA PNGs

Before emitting any file, the script checks that the complete 33-person set,
594 components and 85 ICLabel candidates are present, that review JSONs are
unapproved, that model hashes match, and that the required images exist.

## Installation

Extract the ZIP into the *repository root*. It installs:

- `scripts/build_ica_review_dossiers.py`
- `tests/test_build_ica_review_dossiers.py`
- `ICA_REVIEW_DOSSIERS_README.md`

## Tests

```bash
PYTHONPATH=src:. python3 -m unittest discover \
  -s tests -p test_build_ica_review_dossiers.py -v
```

## Generate high-priority A dossiers

```bash
python3 scripts/build_ica_review_dossiers.py \
  --tier A \
  --output-dir outputs/eeg_quality_assessment/ica_review_dossiers_A
open outputs/eeg_quality_assessment/ica_review_dossiers_A/index.html
```

For all 33 people use `--tier all` and **a different output directory**:

```bash
python3 scripts/build_ica_review_dossiers.py \
  --tier all \
  --output-dir outputs/eeg_quality_assessment/ica_review_dossiers_all
```

The HTML gallery links to *existing* topographies, channel-quality charts,
and channel-level power spectra. It does **not** yet render per-component
activation traces or component-specific PSD for all participants; these are
required before final manual approval and should be examined separately.

## Worksheet

`candidate_review_worksheet.csv` has one row per suggested component and empty
columns for `human_decision_retain_exclude_uncertain`,
`spatial_map_notes`, `activation_psd_notes`, `reason_for_decision`, `reviewer`,
`review_date`. Use decisions `retain`, `exclude`, or `uncertain` with traceable
supporting evidence. This CSV **does not** update `*_review.json`.

## Scientific caveats

- Power ratios are descriptive effects of *unapproved* ICA previews. They are
  not measures of neuronal loss or proof of artifact removal.
- Large frontal voltage can reflect eye activity, not necessarily a bad electrode.
- Existing absolute EEG calibration and sample-level alignment of the three
  participants have not been independently verified.
- The project uses epoched input and an author-style provisional amplitude
  scale. Review filtering, montage, channel status and reference before publication.
- The task does not delete people, channels, trials or components, alter
  original data, approve component exclusions, or reconstruct final networks.

# ICA / ICLabel — Component-level activation evidence (read-only)

This script supplements, and **does not overwrite**, the prior `ica_review_dossiers_A` pages. Run from the repository root with `PYTHONPATH=src:.`. It is designed for ds007822 triad EEG and saved **unapproved** Picard ICA models at `outputs/preprocessing_ica_picard/seed2026`.

## Install / test

```bash
unzip ~/Downloads/ica_component_activation_evidence.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_build_ica_activation_evidence.py -v
```

Tests use **synthetic** data and mocks. They do not validate the user's real EEG or approve any ICs.

## Full 10-person Tier A packet (39 proposed ICs)

```bash
PYTHONPATH=src:. python3 scripts/build_ica_activation_evidence.py \
  --tier A \
  --output-dir outputs/eeg_quality_assessment/ica_component_activation_A
open outputs/eeg_quality_assessment/ica_component_activation_A/index.html
```

For a one-person preflight, use a **different output directory**:

```bash
PYTHONPATH=src:. python3 scripts/build_ica_activation_evidence.py \
  --tier A --person G01S02 \
  --output-dir outputs/eeg_quality_assessment/ica_component_activation_G01S02
open outputs/eeg_quality_assessment/ica_component_activation_G01S02/index.html
```

The `--tier all` option includes all 33 people (85 proposed ICs); use a different output directory.

## Files created

- `index.html` — links to individual participant component pages.
- `GxxSyy.html` — each proposed IC's filtered fitting-epoch activation diagnostics, link to existing topographies and optionally previous dossier.
- `images/GxxSyy_ICnnn_activation_psd.png` — four diagnostics (strongest peak-to-peak fit segment, typical fit segment, 1–60 Hz Welch PSD and 10–90% spread, task-tagged segment peak-to-peak).
- `component_activation_metrics.csv` — candidate, labels/probabilities, number of retained fit segments, relative source PSD fractions for 1–4 and 20–45 Hz, arbitrary-unit amplitude summaries. `human_decision` remains `UNREVIEWED`.
- `manifest.json` — SHA-256 of original ICA models, source processing, limitations and read-only status.

## Scientific caveats / safeguards

- The code loads the original participant Decision/Feedback data and uses the **same three-second central crop**, gross fit-segment rejection, 1–100 Hz **epochwise fitting filter**, average reference, and saved Picard unmixing as the fit stage. Original 5-s/3-s analysis data are never overwritten or concatenated across epoch boundaries.
- Before processing, it calls the existing full 33-model dossier validator and checks the saved per-person ICA SHA-256, method, channel order, number of trials, sampling frequency, and counts of retained/rejected fit segments.
- **No component gets deleted or approved.** The tool never writes cleaned EEG `.npz`, authoritative `*_review.json`, or ICA `.fif` files. It refuses to overwrite the output folder. If output generation fails, its temporary directory is removed.
- ICA component signs, amplitudes and their PSD are in **arbitrary units**; they cannot establish physical microvolt calibration, and raw PSD values must not be compared directly across ICs or people. The spectral fractions are descriptive, not artifact scores.
- Strong low-frequency components can contain ocular activity and genuine neural activity; topology, waveform, PSD and sensor-channel evidence must be evaluated together. The original data lack independently verified physical scaling, precise event-zero and sample-level cross-device synchronization.
- The new audit verifies fit settings and segment *counts* but cannot cryptographically prove that the raw dataset bytes are identical to those used for the original ICA fit, because the old fit reports did not store source file checksums.

## Decision protocol

Open `G01S02.html` first because its unapproved three-IC removal preview reduced the descriptive Theta power ratio to about 0.06. Review component-specific topographies, activity patterns, and PSD. Then inspect G02S03, G08S03, and others. Record decisions and evidence only in the pre-existing **separate** `ica_review_dossiers_A/candidate_review_worksheet.csv`, not `*_review.json` until a documented final review protocol is agreed.

**Do not run `--stage apply` yet.**

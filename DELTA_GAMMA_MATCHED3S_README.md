# Add Delta and Gamma to the 3-second exploratory PLV pipeline

This is **an additive branch**, not an overwrite of theta/alpha/beta PLV or the ICA derivatives.

## Bands and analysis definition

| Band | Bandpass | Status |
|---|---:|---|
| Delta | 1–4 Hz | Exploratory **with important short-window limitation** |
| Theta | 4–7 Hz | Reused from already computed matched-3s networks |
| Alpha | 8–13 Hz | Reused |
| Beta | 13–30 Hz | Reused |
| Gamma (low-gamma) | 30–45 Hz | New, exploratory, vulnerable to residual EMG |

- Sampling frequency is 300 Hz; Decision uses sample indices `[300:1200]`, Feedback `[0:900]` (both 3 s).
- Channel selection retains the existing **data-informed** `nonfrontal` policy (16 channels per participant; Fp1/Fp2/F8 omitted from PLV only).
- After cropping, a **4th-order Butterworth SOS zero-phase bandpass** is run independently within each epoch, followed by Hilbert phase and PLV.
- Existing PLV code trims one cycle of each band’s low edge frequency on each side. At 300 Hz and 900 samples, this leaves **300 samples (1.00 s)** in Delta and **880 samples (2.93 s)** in Gamma. They are **not directly comparable in magnitude across bands**. In particular the Delta 1–4 Hz PLV has very poor robustness in such short epochs, is additionally constrained by the upstream 1 Hz high-pass, and is **not a defensible confirmatory low-frequency inference**. Consider a separate analysis with longer, continuous, synchronized EEG for low Delta.
- Gamma 30–45 Hz is below 60 Hz line noise but neural gamma overlaps facial/scalp muscle EMG. Earlier provisional policy only automatically removed certain ocular IC000 components; muscle artifact rejection is incomplete. This **must not be interpreted as verified neural gamma coupling**. Also check that the original source preprocessing did not low-pass below 45 Hz before accepting gamma analyses.
- Source ICA approvals, electrode reference, physical calibration, device timing, event-anchor alignment, stimulus and shuffle controls remain unverified.

## From project root (macOS zsh)

Download and unzip package in project root, then execute:

```bash
unzip ~/Downloads/pd_matched3s_delta_gamma.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_matched3s_delta_gamma.py -v
PYTHONPATH=src python3 scripts/run_pd_matched3s_delta_gamma.py --all --channel-set nonfrontal
```

**The script uses existing output from**
`outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s/` and EEG derivatives from
`data/derivatives/pd_ica_provisional/v1_eye0_p95_provisional/`.

**New output branch** (never modifies existing files):

```
outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s_delta_gamma/
  G01/      # 4 new PLV NPZ files + 4 JSON files per group
  ...
  G11/
  aggregate_nonfrontal/
    descriptive_plv_by_group_task_band.csv  # 110 rows (11 x 2 x 5)
    triad_paired_deltas.csv                 # 55 rows (11 x 5)
    exploratory_exact_signflip.csv         # 10 contrasts, Holm across all ten
    overview.json
```

Every file is write-once; if the run was interrupted, do **not delete** completed groups. Continue missing groups only:

```bash
PYTHONPATH=src python3 scripts/run_pd_matched3s_delta_gamma.py --group G07 --channel-set nonfrontal
```

After all 11 groups are available (only if aggregate was not already created):

```bash
PYTHONPATH=src python3 scripts/run_pd_matched3s_delta_gamma.py --summarize-only --channel-set nonfrontal
```

Check all bands and statistics:

```bash
python3 - <<'PY'
import csv
from pathlib import Path
folder = Path('outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s_delta_gamma/aggregate_nonfrontal')
with (folder / 'exploratory_exact_signflip.csv').open(newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        print(row['band'], row['kind'],
              'delta=', row['mean_feedback_minus_decision'],
              'Holm(10)=', row['holm_adjusted_p_exploratory'])
PY
```

## Critical interpretation

The script does **not** declare neural inter-brain coupling. Any exact sign-flip p-value remains exploratory (11 independent triads; no event-time equivalence validation, sample-accurate synchronization verification, or common-event surrogate controls). It **recomputes Holm correction across ten comparisons**, rather than silently carrying forward the six-comparison results from the earlier three-band analysis.

Only synthetic tests were run in the creation environment; real full-dataset execution must occur on the user's Mac where the source EEG files exist.

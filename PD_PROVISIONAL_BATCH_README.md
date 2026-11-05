# ds007822 — Provisional ICA + exploratory PLV (NOT the final reviewed pipeline)

This package intentionally **does not** modify BIDS data, Picard model files,
`*_ICA_report.json`, `*_review.json`, or prior EEG/PLV outputs. It cannot
turn incomplete manual ICA review into a claim of final cleaning.

## Fixed, reproducible provisional ICA policy

Per participant, **reject IC000 and ONLY IC000**, provided ALL conditions hold:

1. ICLabel predicts `eye blink` for IC000;
2. `P(eye blink) >= 0.95`;
3. IC000 is in the original `suggested_exclude_components` set.

Otherwise exclude **zero** components. **Other components are never rejected**, even
if ICLabel suggests them. The policy uses classification rather than a real
human approval; it may leave artifacts or remove a signal incorrectly. The
pipeline does not set any `approved=true` flags and does not consume the
provisional human-review worksheet as an approval.

The full existing per-participant Picard ICA is applied to complete task
epochs, with the exact **author-style extra 1e-6 factor already present** in
this project's source pipeline. Scaling is not physically verified. A common
average reference is used. All original trial IDs and all 19 sensors are
preserved in the saved EEG derivatives.

The input must contain 11 groups, 33 Picard models with 18 components each,
valid model hashes, and explicit unapproved reviews. An incompatible model,
changed hash, iteration-limit warning, or mismatched channels stops execution.
Output paths are write-once. Both tasks of a group are published together.

## Run on macOS from repository root

Unzip the archive (containing 3 scripts, 1 contract module, 2 test files, this readme)
into the existing project. **Use a new output root; don't delete prior results.**

```bash
unzip ~/Downloads/pd_provisional_batch_pipeline.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p 'test_*provisional*.py' -v
```

First verify the proposed auto-selections without writing derivatives:

```bash
PYTHONPATH=src python3 scripts/run_pd_provisional_ica.py --all --dry-run
```

Generate provisional EEG for 11 groups (33 people × two tasks):

```bash
PYTHONPATH=src python3 scripts/run_pd_provisional_ica.py --all
```

Produce **66 exploratory** PLV networks (11 groups × 2 tasks × 3 bands),
from the *saved EEG derivatives*, **without converting amplitude units again**:

```bash
PYTHONPATH=src python3 scripts/run_pd_provisional_plv.py --all --channel-set nonfrontal
```

Fail-closed audit of all 66 PLV networks, then aggregate by group:

```bash
PYTHONPATH=src python3 scripts/summarize_pd_provisional_plv.py --channel-set nonfrontal
```

Output folders:

- `data/derivatives/pd_ica_provisional/v1_eye0_p95_provisional/Gxx/`
  - `Gxx_pddecision_ica_provisional.npz`
  - `Gxx_pdfeedback_ica_provisional.npz`
  - `Gxx_provisional_manifest.json` with selected IC indices and model hashes
- `outputs/plv_ica_provisional/v1_eye0_p95_provisional/Gxx/`
  - Six `.npz` files with the full `[trial, brain, channel, brain, channel]` PLV tensors,
    supra-adjacency, intra/inter summaries, source labels and trial identifiers
  - Six matching `.json` files
- `outputs/plv_ica_provisional/v1_eye0_p95_provisional/aggregate_nonfrontal/`
  - `descriptive_plv_by_group_task_band.csv` (66 rows)
  - `overview.json`

`--channel-set nonfrontal` analyzes 16 predefined channels per person by excluding
Fp1, Fp2 and F8 **only from the PLV analysis**. This was a **data-informed**
exploratory policy, not preregistered. All 19 channels stay in the cleaned EEG
NPZ. For a separate sensitivity run over all 19 channels, supply `--channel-set all`
and a **different** PLV output root with `--output-root ...`; never overwrite.

Output from `--all` is resumable per group if a mid-run exception occurs:
review the error, then process ONLY the groups with no published destination
using `--group Gxx` (do not delete completed groups). The scripts do not silently
skip or overwrite an existing directory.

## Scientific interpretation

- These **are not final human-reviewed ICA results**. Uncertain candidate ICs
  are retained by construction. Picard convergence does not establish artifact
  rejection correctness.
- Physical amplitude calibration, EEG reference quality, true event zero,
  individual electrode positions and sample-accurate inter-device synchronization
  remain independently unverified.
- The EEG is already epoched; phase filtering is epochwise with finite edge trims.
  Absolute phase alignment and common-event confounds can create spurious
  inter-brain PLV. No p-values or causal/neural-coupling claims are computed.
- This is a descriptive/engineering intermediate artifact. For publication,
  resolve timing and calibration, finalize reviewed preprocessing, conduct
  appropriate surrogate analyses and participant/triad-level inferential tests.

## Tests

The package tests synthetic integrity, model hash/approval guards, preservation
of source EEG and trial/channel order, atomic group publishing, PLV graph shape
and symmetry, failure on modified inputs, and full 66-network aggregation.
**Synthetic tests do not establish validity on the real dataset.**

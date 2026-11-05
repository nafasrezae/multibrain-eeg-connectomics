# Equal-length 3-second PLV sensitivity — provisional unreviewed EEG

**Scope:** This is a new analysis branch. It never modifies EEG derivatives, existing PLV networks, ICA files, or review decisions. It is **not** a claim of inter-brain neural synchronization.

## Why

Previously, `pddecision` has 1500 samples (5 s), while `pdfeedback` has 900 samples (3 s), at 300 Hz. The conventional magnitude of the mean phase vector (PLV) can be positively biased by a shorter observation window. Before a paired task comparison, both tasks must have exactly the same observation duration and boundary/filter treatment.

## Fixed crop and phase estimator

- Decision: select sample indices **300:1200** (Python half-open; centered 3 s out of 5 s).
- Feedback: select **0:900** (the full 3 s).
- Preserve all 40 aligned trial IDs and 3 participant labels per group; use 16 channels per person with the project's **data-informed** `nonfrontal` policy by default.
- Recompute 4th-order Butterworth, zero-phase, Hilbert phases, and PLV **after** cropping to 900 samples. Preserve the existing one-lowest-frequency-period trim at each edge.
- Create six **new** full `[trial, brain, channel, brain, channel]` PLV networks per group (theta 4–7 Hz, alpha 8–13 Hz, beta 13–30 Hz) and paired triad summary.
- Validate output hashes, shapes, symmetry, 40 trial IDs, metadata, and equal sample window. Do not overwrite.

## Run (from the repository root, macOS)

```bash
unzip ~/Downloads/pd_matched3s_plv.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p 'test_pd_provisional_matched3s_plv.py' -v
PYTHONPATH=src python3 scripts/run_pd_provisional_matched3s_plv.py --all --channel-set nonfrontal
```

If interrupted after one or more groups succeed, **do not delete the existing outputs**; inspect the problem, run each missing group with `--group Gxx`, then use `--summarize-only`. The script refuses pre-existing destination paths.

## Outputs

```
outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s/
  G01/...  # 6 NPZ networks and 6 JSON manifests per triad
  ...
  G11/...
  aggregate_nonfrontal/
    descriptive_plv_by_group_task_band.csv   # 66 rows
    triad_paired_deltas.csv                  # 33 rows: 11 triads x 3 bands
    exploratory_exact_signflip.csv          # 6 exploratory contrasts; Holm correction
    overview.json
```

The paired test uses **11 triads** as the analysis units, *not* 33 people, 40 trials or 66 networks as independent units. Two-sided exact sign flips enumerate all 2^11 patterns. Holm correction applies across six planned contrasts (three bands x intra/inter). Even a small p-value here **does not imply real neural coupling**: task order/randomization assumptions, event-time equivalence, device sample-level synchronization, common stimulus, physiology, surrogate trial pairings, reference and actual ICA cleanup remain unverified. The selected three seconds are **not confirmed equivalent event-time epochs**. Treat inference as exploratory sensitivity only, and perform common-stimulus/trial-shuffle controls before any scientific neural-coupling claim.

**Data integrity:** Only the previously saved `data/derivatives/pd_ica_provisional/v1_eye0_p95_provisional/` source is used. No additional physical amplitude scaling factor is introduced. Tested on synthetic data; no claim of real-data validation until run on the user's Mac.

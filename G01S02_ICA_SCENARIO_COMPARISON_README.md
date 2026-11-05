# G01S02 matched-trial ICA preview comparison

**Diagnostic only. Does not approve or remove ICs in saved EEG.**

This command checks provenance of the saved Picard model and its *unapproved* review file, then runs in-memory reconstructions of **five** G01S02 configurations: baseline average reference, remove IC000, remove IC000+IC001, remove IC000+IC005, and remove IC000+IC001+IC005.

All comparisons use the same **central three-second interval** per task, the same source trial ID, and the same channel order. The two displayed trials are selected only from baseline (one with the largest Fp1 peak-to-peak in Decision and one near the median) and are retained across both tasks and all removal configurations. Welch PSD is calculated within each epoch, then averaged across the original trials. Channel PTP and spectral changes are descriptive, not a measure of retained neural information.

## On macOS from repository root

```bash
unzip ~/Downloads/g01s02_ica_matched_comparison.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_compare_g01s02_ica_scenarios.py -v
PYTHONPATH=src:. python3 scripts/compare_g01s02_ica_scenarios.py \
  --dataset-root "Prisoner's Dilemma EEG Dataset" \
  --model-root outputs/preprocessing_ica_picard/seed2026 \
  --output-dir outputs/eeg_quality_assessment/G01S02_ica_scenario_comparison
open outputs/eeg_quality_assessment/G01S02_ica_scenario_comparison/*.png
```

Outputs:

- `time_largest_baseline_fp1_trial.png` — matched high-amplitude trial, five channels x two tasks, same trials in each scheme.
- `time_median_baseline_fp1_trial.png` — matched representative trial.
- `psd_matched_3s.png` — five configurations, channel-wise PSD, 3-second window in each task.
- `band_power_ratios.csv` — theta, alpha, beta power ratios relative to baseline average-reference, by channel, task and removal scheme.
- `manifest.json` — model hash, scenarios, trial IDs, caveats.

Safety / interpretation:

1. Reports must be for the same saved **G01S02** Picard ICA model with matching model SHA256, channel order and 40-trial datasets. A changed model, approval or suggested component list aborts rather than silently using a different model.
2. The `.fif`, `review.json`, original epochs and saved EEG derivatives are **not modified**. Output only includes PNG, CSV, JSON; the script refuses to overwrite an existing report directory.
3. Signal amplitudes labeled **provisional µV** use the current project's author-reproduction scaling; physical calibration remains unverified.
4. No cleaned EEG is written, no PLV is computed, and neither large band-power changes nor ICLabel probabilities are a neural-loss estimate or automatic removal criterion.
5. Comparing trial waveforms and PSD cannot independently establish whether a component is physiological. Decision to remove IC001 or IC005 remains pending clinical/EEG-methods review, with topography, activation, artifacts and stability considered jointly.

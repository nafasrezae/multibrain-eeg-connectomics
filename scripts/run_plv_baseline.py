#!/usr/bin/env python3
"""EXPLORATORY alpha/theta/beta PLV baseline for ds007822.

This is NOT publication-grade inference: sample-level cross-device timing,
physical amplitude calibration, and experimental time zero remain unverified.

- Loads explicitly trial-aligned triadic EEG.
- Applies the *authors' extra 1e-6 factor* as a documented, provisional
  reproduction convention, without changing source files.
- Runs simple amplitude QC; default excludes Fp1, Fp2, F8 across all subjects
  and retains epochs passing all selected-channel screening flags.
  THIS SELECTION WAS DATA-INFORMED AND IS EXPLORATORY, NOT A PREREGISTERED RULE.
- Epochwise bandpass -> Hilbert -> time-trimmed full PLV supra-adjacency.
- Constructs a within-triad-choice-pattern partner-shuffle descriptive control.
  Only patterns with >=3 retained trials are eligible, ensuring that all
  partners come from *different* trials. No p-values are reported.
- No automatic ICA, independent timing correction, or behavioral claim.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from multibrain_eeg_connectomics.connectivity.plv import plv_from_phase
from multibrain_eeg_connectomics.connectivity.intra_brain import (
    extract_intra_brain_plv, mean_intra_brain_plv,
)
from multibrain_eeg_connectomics.connectivity.inter_brain import (
    extract_inter_brain_plv, mean_inter_brain_plv, brain_pair_indices,
)
from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.networks.multilayer import build_multilayer_network
from multibrain_eeg_connectomics.preprocessing.quality_control import screen_epochs

BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
FRONTAL_EXCLUDED = {"FP1", "FP2", "F8"}
AUTHOR_STYLE_EXTRA_SCALE = 1e-6


def _phase_of_epochs(data_volts: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Return per-epoch Hilbert phase after a conservative edge trim."""
    low, high = band
    trim = int(np.ceil(sfreq / low))
    if data_volts.shape[-1] - 2 * trim < 2:
        raise ValueError("Epochs too short for one-period-per-side phase trimming")
    sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, data_volts, axis=-1)
    analytic = hilbert(filtered, axis=-1)
    phases = np.angle(analytic[..., trim:-trim])
    return phases


def _within_pattern_partners(patterns: tuple[str, ...], rng: np.random.Generator):
    """Create two distinct nonzero cyclic shifts within each pattern.

    Returns eligible indices into patterns, and the matched-control indices
    for the second/third person. Each cross-person comparison uses a distinct
    original trial, preserving the triad-level choice pattern.
    """
    counts = Counter(patterns)
    eligible = np.array([i for i, pattern in enumerate(patterns) if counts[pattern] >= 3], dtype=int)
    if len(eligible) < 3:
        return eligible, None, None
    local_patterns = tuple(patterns[i] for i in eligible)
    idx_b = np.arange(len(eligible))
    idx_c = np.arange(len(eligible))
    for label in sorted(set(local_patterns)):
        positions = np.array([i for i, p in enumerate(local_patterns) if p == label], dtype=int)
        n = len(positions)
        shifts = rng.choice(np.arange(1, n), size=2, replace=False)
        idx_b[positions] = np.roll(positions, int(shifts[0]))
        idx_c[positions] = np.roll(positions, int(shifts[1]))
    # No cross-person pair should originate from the same original trial.
    assert not np.any(idx_b == np.arange(len(eligible)))
    assert not np.any(idx_c == np.arange(len(eligible)))
    assert not np.any(idx_b == idx_c)
    return eligible, idx_b, idx_c


def compute_baseline(triad, *, band_name: str, channel_set: str,
                     qc_mode: str, n_shuffles: int, seed: int):
    band = BANDS[band_name]
    names = tuple(str(ch).strip() for ch in triad.channel_names)
    selected = np.array([
        i for i, name in enumerate(names)
        if channel_set == "all" or name.upper() not in FRONTAL_EXCLUDED
    ], dtype=int)
    if len(selected) < 2:
        raise ValueError("Too few retained channels")

    # Our existing BIDS loader has already multiplied stored 'uV' by 1e-6.
    # Authors apply a further 1e-6 after reading with MNE. This matches that
    # *analysis convention* but does not prove physical source calibration.
    volts = triad.eeg_volts * AUTHOR_STYLE_EXTRA_SCALE
    qc = screen_epochs(volts)
    trial_ok = ~qc.flagged_mask[:, :, selected].any(axis=(1, 2))
    if qc_mode == "all":
        trial_ok[:] = True
    retained = np.flatnonzero(trial_ok)
    if len(retained) < 3:
        raise ValueError(
            f"Only {len(retained)} trials retained. Use --qc-mode all for a "
            "descriptive sensitivity run, not as an inferential result."
        )
    clean = volts[retained][:, :, selected, :]
    phases = _phase_of_epochs(clean, triad.sfreq_hz, band)
    full_plv = plv_from_phase(phases)
    supra = build_multilayer_network(full_plv)
    intra = extract_intra_brain_plv(full_plv)
    inter = extract_inter_brain_plv(full_plv)
    obs_intra = mean_intra_brain_plv(intra)  # [retained_epoch, person]
    obs_inter = mean_inter_brain_plv(inter)  # [retained_epoch, person_pair]
    choice_patterns = tuple(triad.choice_patterns[i] for i in retained)

    rng = np.random.default_rng(seed)
    eligible_idx, _, _ = _within_pattern_partners(choice_patterns, rng)
    null_samples = np.empty((0, len(brain_pair_indices(3))), dtype=np.float64)
    matched_observed = None
    if len(eligible_idx) >= 3 and n_shuffles > 0:
        original_phase = phases[eligible_idx]
        eligible_patterns = tuple(choice_patterns[i] for i in eligible_idx)
        null_rows = []
        matched_observed = obs_inter[eligible_idx].mean(axis=0)
        for _ in range(n_shuffles):
            local_idx, b, c = _within_pattern_partners(eligible_patterns, rng)
            if not np.array_equal(local_idx, np.arange(len(eligible_idx))):
                raise RuntimeError("Unexpected null-control index mismatch")
            permuted = original_phase.copy()
            permuted[:, 1] = original_phase[b, 1]
            permuted[:, 2] = original_phase[c, 2]
            control_plv = plv_from_phase(permuted)
            null_rows.append(mean_inter_brain_plv(
                extract_inter_brain_plv(control_plv)
            ).mean(axis=0))
        null_samples = np.asarray(null_rows, dtype=np.float64)

    summary = {
        "status": "EXPLORATORY_ONLY_NOT_FOR_PUBLICATION_INFERENCE",
        "dataset": "ds007822",
        "group": triad.participant_ids[0][:3],
        "task": None,
        "band": band_name,
        "band_hz": list(band),
        "sampling_hz": float(triad.sfreq_hz),
        "hilbert_edge_trim_seconds_each_side": float(np.ceil(triad.sfreq_hz / band[0]) / triad.sfreq_hz),
        "channel_set": channel_set,
        "channel_names": [names[i] for i in selected],
        "channels_per_brain": len(selected),
        "channel_selection_data_informed": True if channel_set != "all" else False,
        "qc_mode": qc_mode,
        "qc_provisional_thresholds": {"flat_std_uv": 0.1, "high_ptp_uv": 500.0, "high_abs_uv": 250.0},
        "retained_trial_ids": [int(triad.trial_ids[i]) for i in retained],
        "excluded_trial_ids_by_screening": [int(triad.trial_ids[i]) for i in np.flatnonzero(~trial_ok)],
        "observed_trial_count": len(retained),
        "choice_patterns_retained": list(choice_patterns),
        "full_plv_shape": list(full_plv.shape),
        "supra_shape": list(supra.shape),
        "observed_mean_intra_by_brain": obs_intra.mean(axis=0).tolist(),
        "observed_mean_inter_by_brain_pair": obs_inter.mean(axis=0).tolist(),
        "brain_pairs": [list(pair) for pair in brain_pair_indices(3)],
        "partner_shuffle": {
            "description": "Within-same-CCC/CDC/... pattern trial rearrangement; different trial for every brain pair",
            "n_eligible_trials": int(len(eligible_idx)),
            "eligible_trial_ids": [int(triad.trial_ids[retained[i]]) for i in eligible_idx],
            "permutations": len(null_samples),
            "seed": seed,
            "matched_observed_mean_inter": matched_observed.tolist() if matched_observed is not None else None,
            "null_mean_inter": null_samples.mean(axis=0).tolist() if len(null_samples) else None,
            "descriptive_observed_minus_null": (
                (matched_observed - null_samples.mean(axis=0)).tolist()
                if len(null_samples) else None
            ),
            "no_inferential_p_values": True,
        },
        "amplitude_scale": {
            "adapter_converts_metadata_uV_to_V": True,
            "extra_author_style_factor": AUTHOR_STYLE_EXTRA_SCALE,
            "physical_calibration_independently_verified": False,
        },
        "synchronization": {
            "trial_id_and_epoch_axes_match": True,
            "sample_level_independently_verified": False,
            "event_zero_independently_verified": False,
        },
        "other_limitations": [
            "Epochwise filtering/Hilbert processing can introduce boundary artifacts",
            "No ICA/EOG-based artifact identification or removal performed",
            "No independent cross-device timing validation",
            "Common stimuli, references and volume conduction can inflate PLV",
            "Data-informed channel/epoch selection; do not treat as preregistered",
            "Single triad; trials are not independent group-level replicates",
            "No inferential statistics or claims about cooperation versus defection",
        ],
    }
    return summary, full_plv, supra, obs_intra, obs_inter, null_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--task", choices=("pddecision", "pdfeedback"), default="pddecision")
    parser.add_argument("--band", choices=tuple(BANDS), default="alpha")
    parser.add_argument("--channel-set", choices=("nonfrontal", "all"), default="nonfrontal")
    parser.add_argument("--qc-mode", choices=("clean", "all"), default="clean")
    parser.add_argument("--shuffles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/plv_exploratory"))
    args = parser.parse_args()
    if args.shuffles < 0:
        parser.error("--shuffles must be >= 0")
    triad = load_triad(args.dataset_root, group=args.group, task=args.task)
    summary, full, supra, intra, inter, null_samples = compute_baseline(
        triad,
        band_name=args.band,
        channel_set=args.channel_set,
        qc_mode=args.qc_mode,
        n_shuffles=args.shuffles,
        seed=args.seed,
    )
    summary["task"] = args.task
    summary["group"] = args.group
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.group}_{args.task}_{args.band}_{args.channel_set}_{args.qc_mode}"
    (args.output_dir / f"{stem}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / f"{stem}.npz",
        full_plv=full, supra=supra,
        mean_intra_per_trial=intra, mean_inter_per_trial=inter,
        null_means_per_shuffle=null_samples,
        trial_ids=np.asarray(summary["retained_trial_ids"], dtype=int),
        channel_names=np.asarray(summary["channel_names"]),
    )

    # Plot a descriptive, participant-blocked weighted adjacency heatmap.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean_supra = supra.mean(axis=0)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(mean_supra, vmin=0, vmax=1, interpolation="nearest")
    n_ch = summary["channels_per_brain"]
    for cut in (n_ch - 0.5, 2 * n_ch - 0.5):
        ax.axvline(cut, linewidth=1.1)
        ax.axhline(cut, linewidth=1.1)
    ax.set_xticks([(i + 0.5) * n_ch - 0.5 for i in range(3)])
    ax.set_yticks([(i + 0.5) * n_ch - 0.5 for i in range(3)])
    ax.set_xticklabels(triad.participant_ids)
    ax.set_yticklabels(triad.participant_ids)
    ax.set_title(f"EXPLORATORY {args.group} {args.task} {args.band} PLV (mean)\nNot inference")
    fig.colorbar(im, ax=ax, label="PLV (0–1)")
    fig.savefig(args.output_dir / f"{stem}.png", dpi=150)
    plt.close(fig)

    print("SUCCESS: exploratory real-data PLV computed; NOT inferential validation.")
    print("Task/band:", args.task, args.band)
    print("Trial IDs retained:", summary["retained_trial_ids"])
    print("Retained:", summary["observed_trial_count"], "of", len(triad.trial_ids))
    print("Channels per brain:", n_ch)
    print("Full PLV tensor shape:", full.shape)
    print("Supra-adjacency shape:", supra.shape)
    print("Mean intra PLV:", np.round(intra.mean(axis=0), 4))
    print("Mean inter PLV for pairs (0,1),(0,2),(1,2):", np.round(inter.mean(axis=0), 4))
    null = summary["partner_shuffle"]
    print("Shuffled-control eligible trials:", null["n_eligible_trials"])
    print("Shuffles completed:", null["permutations"])
    if null["null_mean_inter"] is not None:
        print("Matched-trial observed inter:", np.round(null["matched_observed_mean_inter"], 4))
        print("Shuffled-control inter:", np.round(null["null_mean_inter"], 4))
        print("Observed-minus-control (descriptive only):", np.round(null["descriptive_observed_minus_null"], 4))
    print("Amplitude scale: author-style, provisional (extra 1e-6)")
    print("Sample-level synchronization independently verified: NO")
    print("No PLV result establishes cooperation or neural coupling causality.")
    print("Saved:", args.output_dir / f"{stem}.json")
    print("Saved:", args.output_dir / f"{stem}.npz")
    print("Saved:", args.output_dir / f"{stem}.png")


if __name__ == "__main__":
    main()

"""Auditable, two-stage ICA preprocessing for epoched ds007822 EEG.

Design choices:
* Same ICA spatial unmixing is fitted per participant using both tasks.
* Epochs are *never concatenated as if they were continuous* before filtering.
* Fitting segments are 3 seconds long in both tasks; no baseline correction.
* Extended Infomax + common-average reference + 1-100 Hz fit copy is
  aligned to ICLabel recommendations (with caveats about epoched input).
* ICLabel suggestions are NEVER applied automatically; signed review required.
* Task source epochs are reconstructed with ICA, preserving trial IDs and all
  19 electrodes, without interpolating bad channels or deleting trials.
* A provisional, explicit author-reproduction scale is used, not presented
  as physical calibration.

ICA does not prove data are artifact-free or that inter-person recordings are
synchronized at the sample level.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np


SCALE_EXTRA = 1e-6  # Additional multiplier AFTER uV->V conversion by loader
ICLABEL_CLASSES = (
    "brain", "muscle artifact", "eye blink", "heart beat",
    "line noise", "channel noise", "other",
)
ARTIFACT_CLASSES = ("muscle artifact", "eye blink")


def check_input(eeg: np.ndarray, names: tuple[str, ...], sfreq: float) -> None:
    """Validate [trials, channels, times] in volts."""
    if eeg.ndim != 3 or min(eeg.shape) < 2:
        raise ValueError(f"Expected [trial, channel, time] nonempty EEG; got {eeg.shape}")
    if eeg.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("EEG channel names and dimensions are inconsistent")
    if not np.isfinite(eeg).all():
        raise ValueError("EEG contains NaN or infinity")
    if not np.isfinite(sfreq) or sfreq <= 200:
        raise ValueError("A sample rate >200 Hz is required for the 1-100 Hz ICA fit")


def central_crop(eeg: np.ndarray, target_samples: int) -> np.ndarray:
    """Fixed-length crop for ICA fitting; does not modify analysis epochs."""
    if target_samples < 2 or eeg.shape[-1] < target_samples:
        raise ValueError("Cannot crop to requested ICA fitting window")
    left = (eeg.shape[-1] - target_samples) // 2
    return eeg[..., left:left + target_samples].copy()


def _make_epochs(eeg: np.ndarray, names: tuple[str, ...], sfreq: float):
    import mne

    check_input(eeg, names, sfreq)
    info = mne.create_info(list(names), float(sfreq), ch_types="eeg")
    epochs = mne.EpochsArray(np.array(eeg, dtype=np.float64, copy=True), info, tmin=0.0, baseline=None, verbose=False)
    # Template montage for ICA maps / ICLabel only, NOT individual measurements.
    montage = mne.channels.make_standard_montage("standard_1020")
    epochs.set_montage(montage, on_missing="raise", verbose=False)
    epochs.set_eeg_reference("average", projection=False, verbose=False)
    return epochs


def prepare_fitting_data(
    decision: np.ndarray,
    feedback: np.ndarray,
    names: tuple[str, ...],
    sfreq: float,
    *,
    gross_ptp_uv: float = 2000.0,
) -> tuple[object, dict]:
    """Return epoched 1-100 Hz fitting set; reject only gross fit transients.

    Both arrays are [trial, channel, time] in volts. ICA fit uses 3-second
    central crops of both tasks. Data are NOT filtered across epoch boundaries.
    """
    check_input(decision, names, sfreq)
    check_input(feedback, names, sfreq)
    if gross_ptp_uv <= 0 or not np.isfinite(gross_ptp_uv):
        raise ValueError("gross_ptp_uv must be positive and finite")
    target_samples = int(round(3.0 * sfreq))
    if feedback.shape[-1] < target_samples:
        raise ValueError("Feedback epochs are shorter than 3 seconds")
    fit_segments = np.concatenate(
        [central_crop(decision, target_samples),
         central_crop(feedback, target_samples)], axis=0,
    )
    p2p = np.ptp(fit_segments, axis=-1).max(axis=-1) * 1e6
    keep = p2p <= gross_ptp_uv
    if keep.sum() < 20:
        raise ValueError(
            f"Only {int(keep.sum())} usable 3-s ICA segments of {len(keep)}; "
            "stop for manual QC rather than lower thresholds automatically"
        )
    fit_epochs = _make_epochs(fit_segments[keep], names, sfreq)
    # Filtering applies independently to each EpochsArray epoch. This is ONLY
    # for ICA estimation/ICLabel; original task data are not bandpass-filtered
    # or joined across missing time between task epochs.
    fit_epochs.filter(
        l_freq=1.0, h_freq=100.0, method="iir",
        iir_params={"order": 4, "ftype": "butter"}, verbose=False,
    )
    report = {
        "fitting_window_seconds": 3.0,
        "fitting_window_samples": int(target_samples),
        "fit_segments_total": int(len(keep)),
        "fit_segments_included": int(keep.sum()),
        "fit_segments_rejected_gross_ptp": int((~keep).sum()),
        "gross_ptp_uv": float(gross_ptp_uv),
        "fit_band_hz": [1.0, 100.0],
        "filter": "epochwise, 4th order Butterworth, zero-phase IIR",
        "reference": "common average, all 19 scalp electrodes",
        "montage": "standard_1020 TEMPLATE; not verified individual positions",
        "epoch_boundary_limitation": True,
    }
    return fit_epochs, report


def fit_extended_infomax(fit_epochs, *, seed: int = 2026, max_iter: int = 1000, ica_method: str = "infomax"):
    from mne.preprocessing import ICA

    if ica_method not in ("infomax", "picard"):
        raise ValueError(f"Unsupported ICA method: {ica_method}")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    n_channels = len(fit_epochs.ch_names)
    # Common-average referencing removes one effective dimension.
    x = fit_epochs.get_data(copy=False).transpose(1, 0, 2).reshape(n_channels, -1)
    svals = np.linalg.svd(x, full_matrices=False, compute_uv=False)
    rank = int((svals > svals[0] * 1e-8).sum())
    if rank < 8:
        raise ValueError(f"Effective EEG rank {rank} is too small for robust ICA")
    n_components = min(rank, n_channels - 1)
    fit_params = ({"extended": True} if ica_method == "infomax"
                  else {"ortho": False, "extended": True})
    ica = ICA(
        n_components=n_components,
        method=ica_method, fit_params=fit_params,
        random_state=int(seed), max_iter=int(max_iter),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(fit_epochs, reject=None, decim=1, verbose=False)
    report = {
        "estimated_data_rank": rank,
        "number_of_ica_components": int(ica.n_components_),
        "method": ("picard-extended-infomax" if ica_method == "picard"
                   else "extended-infomax"),
        "mne_method": ica_method,
        "fit_params": fit_params,
        "random_seed": int(seed),
        "ica_iterations": int(ica.n_iter_),
        "max_iter": int(max_iter),
        "warnings": [str(w.message) for w in caught],
        "hit_iteration_limit_needs_manual_stability_check": bool(ica.n_iter_ >= max_iter),
    }
    if report["hit_iteration_limit_needs_manual_stability_check"]:
        warnings.warn("ICA reached max_iter; assess convergence and stability before cleaning.", RuntimeWarning)
    return ica, report


def predict_iclabel(fit_epochs, ica, *, threshold: float = 0.80) -> tuple[dict, np.ndarray]:
    """Return ALL seven probabilities per component (not just argmax confidence)."""
    if not 0.5 <= threshold < 1.0:
        raise ValueError("ICLabel threshold must be in [0.5, 1)")
    try:
        from mne_icalabel.iclabel import iclabel_label_components
    except ImportError as exc:
        raise RuntimeError(
            "Install ICLabel first: python3 -m pip install 'mne-icalabel>=0.5' "
            "(and its torch or onnxruntime backend)."
        ) from exc
    probs = np.asarray(iclabel_label_components(fit_epochs, ica), dtype=float)
    if probs.shape != (int(ica.n_components_), len(ICLABEL_CLASSES)):
        raise ValueError(f"Unexpected ICLabel output shape: {probs.shape}")
    if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Invalid ICLabel probability output")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=0.02):
        raise ValueError("ICLabel probabilities do not sum to one")
    predicted = np.argmax(probs, axis=1)
    artifact_idx = [ICLABEL_CLASSES.index(x) for x in ARTIFACT_CLASSES]
    candidates = np.flatnonzero(np.max(probs[:, artifact_idx], axis=1) >= threshold)
    entries = [
        {
            "component": int(i),
            "predicted_label": ICLABEL_CLASSES[int(predicted[i])],
            "confidence_predicted_label": float(probs[i, predicted[i]]),
            "class_probabilities": {
                cls: float(probs[i, j]) for j, cls in enumerate(ICLABEL_CLASSES)
            },
            "suggested_exclusion": bool(i in candidates),
        }
        for i in range(len(probs))
    ]
    return {
        "model": "ICLabel",
        "threshold": float(threshold),
        "suggested_exclude_components": [int(i) for i in candidates],
        "components": entries,
        "suggestions_automatically_applied": False,
    }, probs


def clean_task(person_eeg_volts: np.ndarray, names: tuple[str, ...], sfreq: float,
               ica, exclude: list[int]) -> np.ndarray:
    """Apply approved ICA components to one participant's complete epochs."""
    epochs = _make_epochs(np.asarray(person_eeg_volts, dtype=float), names, sfreq)
    # Never reuse the fitting band filter for the saved 5s/3s analysis signal:
    # the approved spatial ICA transform is applied to common-average-referenced
    # epochs. Band-specific filtering happens downstream before PLV.
    clone = ica.copy()
    clone.exclude = list(exclude)
    clone.apply(epochs, verbose=False)
    cleaned = epochs.get_data(copy=True)
    if cleaned.shape != person_eeg_volts.shape or not np.isfinite(cleaned).all():
        raise RuntimeError("ICA reconstruction produced unexpected output")
    return cleaned


def qc_descriptives(eeg_volts: np.ndarray) -> dict:
    """Small diagnostic summary on [trials,channels,times] in volts."""
    x = np.asarray(eeg_volts, dtype=np.float64) * 1e6
    std = x.std(axis=-1)
    p2p = np.ptp(x, axis=-1)
    return {
        "median_channel_trial_std_uv": float(np.median(std)),
        "p95_channel_trial_ptp_uv": float(np.percentile(p2p, 95)),
        "channel_trial_cells_ptp_over_500uv": int((p2p > 500).sum()),
        "channel_trial_cells_std_under_0p1uv": int((std < 0.1).sum()),
        "num_channel_trial_cells": int(std.size),
    }


def save_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_before_after_qa_figure(
    before_volts: np.ndarray,
    average_ref_volts: np.ndarray,
    after_volts: np.ndarray,
    names: tuple[str, ...],
    sfreq: float,
    output: Path,
    *,
    title: str,
) -> None:
    """PSD + time-domain QA; illustrates ICA effect separately from reref.

    This figure is descriptive, not a data quality pass/fail assessment.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    if not (before_volts.shape == average_ref_volts.shape == after_volts.shape):
        raise ValueError("Cannot compare differently shaped EEG recordings")

    arrays = (before_volts, average_ref_volts, after_volts)
    labels = ("Original mastoid reference", "Common-average reference", "After reviewed ICA")
    n_times = before_volts.shape[-1]
    if n_times < 32:
        raise ValueError("QA figure requires >=32 samples per epoch")

    fig, (ax_power, ax_wave) = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for eeg, label in zip(arrays, labels):
        # Mean channel+epoch PSD, convert V^2/Hz -> uV^2/Hz.
        freq, psd = welch(eeg, fs=sfreq, axis=-1,
                          nperseg=min(n_times, int(sfreq * 2)))
        psd_avg = psd.mean(axis=(0, 1)) * 1e12
        freqs = (freq >= 1) & (freq <= 45)
        ax_power.plot(freq[freqs], 10 * np.log10(np.maximum(psd_avg[freqs], 1e-15)),
                      linewidth=1.2, label=label)
    ax_power.set_title("EEG broadband PSD before/after referencing and ICA")
    ax_power.set_xlabel("Frequency (Hz)")
    ax_power.set_ylabel("Mean PSD (dB uV^2/Hz)")
    ax_power.grid(alpha=0.2)
    ax_power.legend(fontsize=9)

    channel_index = next((i for i, x in enumerate(names) if x.upper() == "FP1"), 0)
    t = np.arange(n_times) / sfreq
    for eeg, label in zip(arrays, labels):
        ax_wave.plot(t, eeg[0, channel_index] * 1e6, alpha=0.8,
                     linewidth=0.9, label=label)
    ax_wave.set_title(f"First epoch, channel {names[channel_index]} (not time-aligned to unknown event zero)")
    ax_wave.set_xlabel("Seconds from STORED epoch start")
    ax_wave.set_ylabel("Amplitude (uV)")
    ax_wave.grid(alpha=0.2)
    ax_wave.legend(fontsize=9)
    fig.suptitle(title + " | PROVISIONAL AMPLITUDE CALIBRATION", fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

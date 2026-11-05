"""Read-only, per-channel QA for epoched EEG before / after an ICA preview.

All metrics are descriptive, NOT validated bad-electrode classifications.
No EEG/ICA components/trials/channels are rejected or saved by this module.

Source epochs are already preprocessed by the dataset provider. The provisional
additional amplitude scaling is applied by the separate CLI, never here.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from scipy.signal import welch

BANDS_HZ = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
HIGH_BAND_HZ = (30.0, 45.0)  # Descriptive proxy, not a muscle-artifact diagnosis.
FLAT_STD_UV = 0.1  # PROVISIONAL; requires device-scale calibration verification.
LARGE_PTP_UV = 150.0  # Descriptive only; NOT automatic trial-rejection threshold.
EXTREME_PTP_UV = 500.0  # Descriptive only; NOT automatic trial-rejection threshold.
ROBUST_Z_LIMIT = 3.5  # Intra-person channel anomaly heuristic, not diagnosis.


def validate_epochs(data: np.ndarray, names: Sequence[str], sfreq_hz: float) -> np.ndarray:
    """Verify trial x channel x sample, allowing a single trial for QA."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 2 or x.shape[2] < 32:
        raise ValueError(f"Expected EEG [trial, >=2 channels, >=32 samples]; got {x.shape}")
    if len(names) != x.shape[1] or len(set(names)) != len(names) or not all(names):
        raise ValueError("Invalid or mismatched channel names")
    if not np.isfinite(sfreq_hz) or sfreq_hz <= 130:
        raise ValueError("Sample rate must exceed 130 Hz for 65 Hz line-noise QA")
    if not np.isfinite(x).all():
        raise ValueError("EEG has NaN/Inf")
    return x


def center_window(data: np.ndarray, sfreq_hz: float, seconds: float = 3.0) -> np.ndarray:
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Window seconds must be positive and finite")
    n = int(round(seconds * sfreq_hz))
    if n < 32 or n > data.shape[-1]:
        raise ValueError(f"Cannot take central {seconds:g}s window from {data.shape[-1]} samples")
    left = (data.shape[-1] - n) // 2
    return data[..., left:left + n].copy()


def common_average(data: np.ndarray) -> np.ndarray:
    """New array, never write to caller's data."""
    x = np.asarray(data, dtype=np.float64)
    return x - x.mean(axis=1, keepdims=True)


def _spectral_powers(data: np.ndarray, sfreq_hz: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute per-trial/channel absolute band power (V²), no resampling across trials."""
    nperseg = min(data.shape[-1], int(round(2.0 * sfreq_hz)))
    freqs, psd = welch(data, fs=sfreq_hz, axis=-1, nperseg=nperseg, detrend="constant")
    bands = dict(BANDS_HZ)
    bands["high_30_45"] = HIGH_BAND_HZ
    result = {}
    for name, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs <= high)
        if mask.sum() < 2:
            raise ValueError(f"Spectral resolution too low for band {name}")
        result[name] = np.trapezoid(psd[..., mask], x=freqs[mask], axis=-1)
    # Broadband line-noise proxy (60 Hz vs nearby bins), diagnostic only.
    line = (freqs >= 59.0) & (freqs <= 61.0)
    neighborhood = ((freqs >= 55.0) & (freqs <= 58.0)) | ((freqs >= 62.0) & (freqs <= 65.0))
    if line.sum() >= 1 and neighborhood.sum() >= 2:
        result["line_60_ratio"] = psd[..., line].mean(axis=-1) / np.maximum(
            psd[..., neighborhood].mean(axis=-1), np.finfo(float).tiny
        )
    return freqs, result


def _median_log_anomaly(medians: np.ndarray) -> np.ndarray:
    """Robust within-participant channel anomaly scores (no reference cutoffs)."""
    values = np.log10(np.maximum(medians, np.finfo(float).tiny))
    middle = np.median(values)
    mad = np.median(np.abs(values - middle))
    if mad < 1e-10:
        return np.zeros_like(values)
    return 0.67448975 * (values - middle) / mad


def evaluate_person_task(
    source_volts: np.ndarray,
    *,
    preview_volts: np.ndarray | None,
    channel_names: Sequence[str],
    trial_ids: Sequence[int],
    sfreq_hz: float,
    participant_id: str,
    task: str,
    seconds: float = 3.0,
    preview_components: Sequence[int] = (),
) -> tuple[dict, list[dict], list[dict]]:
    """Return JSON-serializable report and flattened channel/trial CSV rows.

    'source' = as-loaded provider EEG with provisional units;
    'reference_before' = common average from source;
    'preview' = reconstructed signal from selected ICA components, if supplied.
    Only matched central windows are compared within each task.
    """
    names = tuple(channel_names)
    source = validate_epochs(source_volts, names, sfreq_hz)
    if len(trial_ids) != len(source) or len(set(trial_ids)) != len(trial_ids):
        raise ValueError("Missing, repeated or mismatched trial identifiers")
    if preview_volts is not None:
        preview = validate_epochs(preview_volts, names, sfreq_hz)
        if preview.shape != source.shape:
            raise ValueError("ICA preview must preserve full input EEG shape")
    else:
        preview = None
    original_snapshot = source.copy()
    src = center_window(source, sfreq_hz, seconds)
    before = common_average(src)
    after = center_window(preview, sfreq_hz, seconds) if preview is not None else None
    stages = {"as_loaded": src, "average_ref_before_ica": before}
    if after is not None:
        stages["ica_preview"] = after

    ptp_by_stage = {}
    std_by_stage = {}
    powers_by_stage = {}
    for name, signal in stages.items():
        ptp_by_stage[name] = np.ptp(signal, axis=-1) * 1e6
        std_by_stage[name] = np.std(signal, axis=-1) * 1e6
        _, powers_by_stage[name] = _spectral_powers(signal, sfreq_hz)

    ref_stage = "average_ref_before_ica"
    compared_stage = "ica_preview" if after is not None else ref_stage
    raw_med = np.median(std_by_stage["as_loaded"], axis=0)
    after_med = np.median(std_by_stage[compared_stage], axis=0)
    anomaly_raw = _median_log_anomaly(raw_med)
    anomaly_after = _median_log_anomaly(after_med)
    rows = []
    candidate_channels = []
    for ch, channel_name in enumerate(names):
        raw_ptp = ptp_by_stage["as_loaded"][:, ch]
        ref_ptp = ptp_by_stage[ref_stage][:, ch]
        cmp_ptp = ptp_by_stage[compared_stage][:, ch]
        cmp_std = std_by_stage[compared_stage][:, ch]
        health_flags = []
        ica_effect_flags = []
        if np.count_nonzero(std_by_stage["as_loaded"][:, ch] < FLAT_STD_UV) >= (len(cmp_std) + 1) // 2:
            health_flags.append("persistent_near_flat_as_loaded")
        if np.count_nonzero(cmp_std < FLAT_STD_UV) >= (len(cmp_std) + 1) // 2:
            health_flags.append("persistent_near_flat_after")
        if np.count_nonzero(cmp_ptp > LARGE_PTP_UV) >= (len(cmp_ptp) + 1) // 2:
            health_flags.append("persistent_large_ptp_after")
        if np.count_nonzero(raw_ptp > EXTREME_PTP_UV) >= (len(raw_ptp) + 1) // 2:
            health_flags.append("persistent_extreme_as_loaded")
        if abs(anomaly_raw[ch]) > ROBUST_Z_LIMIT:
            health_flags.append("across_channel_amplitude_anomaly_as_loaded")
        if abs(anomaly_after[ch]) > ROBUST_Z_LIMIT:
            health_flags.append("across_channel_amplitude_anomaly_after")
        band_ratios = {}
        for band in (*BANDS_HZ, "high_30_45"):
            p_before = float(np.median(powers_by_stage[ref_stage][band][:, ch]))
            p_after = float(np.median(powers_by_stage[compared_stage][band][:, ch]))
            # Ratio of median powers; unchanged reference is exactly 1 if power >0.
            band_ratios[band] = p_after / max(p_before, np.finfo(float).tiny)
            if after is not None and band in BANDS_HZ and (band_ratios[band] < 0.5 or band_ratios[band] > 2):
                ica_effect_flags.append(f"{band}_power_ratio_requires_review")
        if health_flags or ica_effect_flags:
            candidate_channels.append(channel_name)
        row = {
            "person": participant_id, "task": task, "channel": channel_name,
            "median_ptp_as_loaded_uv": float(np.median(raw_ptp)),
            "median_ptp_average_ref_uv": float(np.median(ref_ptp)),
            "median_ptp_comparison_uv": float(np.median(cmp_ptp)),
            "p90_ptp_comparison_uv": float(np.percentile(cmp_ptp, 90)),
            "median_std_as_loaded_uv": float(raw_med[ch]),
            "median_std_comparison_uv": float(after_med[ch]),
            "robust_log_std_z_as_loaded": float(anomaly_raw[ch]),
            "robust_log_std_z_comparison": float(anomaly_after[ch]),
            "n_trials_flat_as_loaded": int((std_by_stage["as_loaded"][:, ch] < FLAT_STD_UV).sum()),
            "n_trials_flat_comparison": int((cmp_std < FLAT_STD_UV).sum()),
            "n_trials_gt_150uv_comparison": int((cmp_ptp > LARGE_PTP_UV).sum()),
            "n_trials_gt_500uv_as_loaded": int((raw_ptp > EXTREME_PTP_UV).sum()),
            "n_trials_gt_500uv_comparison": int((cmp_ptp > EXTREME_PTP_UV).sum()),
            "median_line60_to_nearby_ratio_before": float(np.median(powers_by_stage[ref_stage]["line_60_ratio"][:, ch])),
            "median_line60_to_nearby_ratio_comparison": float(np.median(powers_by_stage[compared_stage]["line_60_ratio"][:, ch])),
            "channel_health_flags_for_review": ";".join(health_flags),
            "ica_effect_flags_for_review": ";".join(ica_effect_flags),
            "flags_for_review": ";".join(health_flags + ica_effect_flags),
        }
        for band in (*BANDS_HZ, "high_30_45"):
            row[f"median_power_before_{band}_v2"] = float(np.median(powers_by_stage[ref_stage][band][:, ch]))
            row[f"median_power_comparison_{band}_v2"] = float(np.median(powers_by_stage[compared_stage][band][:, ch]))
            row[f"power_ratio_{band}"] = float(band_ratios[band])
        rows.append(row)

    trial_rows = []
    for i, trial_id in enumerate(trial_ids):
        cmp_ptp = ptp_by_stage[compared_stage][i]
        cmp_std = std_by_stage[compared_stage][i]
        trial_rows.append({
            "person": participant_id, "task": task, "trial_id": int(trial_id),
            "max_ptp_as_loaded_uv": float(ptp_by_stage["as_loaded"][i].max()),
            "max_ptp_comparison_uv": float(cmp_ptp.max()),
            "n_channels_gt_150uv_comparison": int((cmp_ptp > LARGE_PTP_UV).sum()),
            "n_channels_gt_500uv_comparison": int((cmp_ptp > EXTREME_PTP_UV).sum()),
            "n_channels_flat_comparison": int((cmp_std < FLAT_STD_UV).sum()),
        })

    if not np.array_equal(source, original_snapshot):
        raise RuntimeError("QA function unexpectedly modified its input EEG")
    report = {
        "person": participant_id, "task": task,
        "status": "DESCRIPTIVE_REVIEW_ONLY_NOT_VALIDATED_BAD_CHANNEL_DETECTION",
        "shape": list(source.shape), "trial_ids": [int(x) for x in trial_ids],
        "channel_names": list(names), "sfreq_hz": float(sfreq_hz),
        "matched_window_seconds": float(seconds),
        "comparison": compared_stage,
        "ica_preview_components_not_approved": [int(x) for x in preview_components],
        "original_signal_changed": False,
        "no_trial_or_channel_rejection": True,
        "channel_flags_for_review_not_diagnoses": candidate_channels,
        "channels_flagged_count": len(candidate_channels),
        "n_trials_with_comparison_ptp_gt_150uv_any_channel": int(sum(
            row["n_channels_gt_150uv_comparison"] > 0 for row in trial_rows
        )),
        "n_trials_with_comparison_ptp_gt_500uv_any_channel": int(sum(
            row["n_channels_gt_500uv_comparison"] > 0 for row in trial_rows
        )),
        "provisional_uv_thresholds": {
            "flat_std_lt": FLAT_STD_UV, "large_ptp_gt": LARGE_PTP_UV,
            "extreme_ptp_gt": EXTREME_PTP_UV, "robust_channel_z_gt": ROBUST_Z_LIMIT,
        },
        "limitations": [
            "EEG stored epochs are not raw continuous acquisitions; underlying provider preprocessing exists.",
            "Stored-unit to volt calibration is independently unverified; uV thresholds are provisional.",
            "Common-average reference includes all 19 channels, even unconfirmed bad electrodes.",
            "Absolute band-power ratios can change without proportional changes in neural information.",
            "PTP and cross-channel anomalies cannot distinguish eye artifacts from faulty electrodes.",
            "The 3-second center crop is not independently tied to experiment event onset.",
            "Without EOG channels and measured electrode positions, artifact identification remains uncertain.",
            "None of these metrics validates sample-level device synchronization or neural coupling.",
        ],
    }
    return report, rows, trial_rows


def plot_person_task(
    channel_rows: list[dict],
    *,
    source_volts: np.ndarray,
    preview_volts: np.ndarray | None,
    channel_names: Sequence[str],
    sfreq_hz: float,
    seconds: float,
    title: str,
    output_prefix,
) -> None:
    """Write only PNG diagnostic plots; never write processed EEG arrays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = tuple(channel_names)
    src = center_window(source_volts, sfreq_hz, seconds)
    before = common_average(src)
    after = center_window(preview_volts, sfreq_hz, seconds) if preview_volts is not None else None
    comparison_label = "ICA preview (unapproved)" if after is not None else "Before ICA (avg reference)"

    p_before = np.array([r["median_ptp_average_ref_uv"] for r in channel_rows])
    p_after = np.array([r["median_ptp_comparison_uv"] for r in channel_rows])
    raw = np.array([r["median_ptp_as_loaded_uv"] for r in channel_rows])
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    ax1.plot(x, raw, marker="o", label="As loaded (source reference)")
    ax1.plot(x, p_before, marker="o", label="Before ICA (avg reference)")
    if after is not None:
        ax1.plot(x, p_after, marker="o", label=comparison_label)
    ax1.axhline(LARGE_PTP_UV, linestyle="--", alpha=0.65, label="150 uV screening ONLY")
    ax1.set_xticks(x, names, rotation=45)
    ax1.set_ylabel("Median trial PTP (provisional uV)")
    ax1.set_title("Per-channel amplitude — matched center window")
    ax1.legend(fontsize=8)
    heat = np.array([[r[f"power_ratio_{band}"] for r in channel_rows] for band in BANDS_HZ])
    # Ratios shown clipped for readability; numerical CSV/JSON holds original values.
    im = ax2.imshow(np.clip(heat, 0, 2), cmap="viridis", vmin=0, vmax=2, aspect="auto")
    ax2.set_xticks(x, names, rotation=45)
    ax2.set_yticks(np.arange(len(BANDS_HZ)), tuple(BANDS_HZ))
    ax2.set_title("Median band-power ratio: comparison / avg-ref before ICA (display clipped 0–2)")
    fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.suptitle(title + " | RESEARCH QA ONLY | NOT BAD CHANNEL DIAGNOSIS")
    fig.savefig(str(output_prefix) + "_channel_metrics.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, name in zip(axes.flat, [c for c in ("Fp1", "C3", "Pz", "O1") if c in names]):
        j = names.index(name)
        for label, data in (("Before ICA (avg ref)", before), (comparison_label, after)):
            if data is None:
                continue
            f, p = welch(data[:, j, :], fs=sfreq_hz, axis=-1,
                         nperseg=min(data.shape[-1], int(round(2 * sfreq_hz))))
            curve = np.median(p, axis=0) * 1e12
            select = (f >= 1) & (f <= 45)
            ax.plot(f[select], 10 * np.log10(np.maximum(curve[select], 1e-20)), label=label)
        ax.set(xlabel="Frequency (Hz)", ylabel="PSD (dB of provisional uV²/Hz)", title=name)
        ax.legend(fontsize=8)
    fig.suptitle(title + " | PSD (median across trials)")
    fig.savefig(str(output_prefix) + "_psd.png", dpi=150)
    plt.close(fig)

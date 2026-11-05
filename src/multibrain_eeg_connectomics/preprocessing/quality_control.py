"""Descriptive screening for epoched, multi-person EEG (volts).

This module does not automatically reject epochs or diagnose artifacts.
Input convention: [trial, person, channel, time].
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EpochQC:
    std_uv: NDArray[np.float64]          # [trial, person, channel]
    peak_to_peak_uv: NDArray[np.float64]
    peak_abs_uv: NDArray[np.float64]
    flat_mask: NDArray[np.bool_]
    high_ptp_mask: NDArray[np.bool_]
    high_abs_mask: NDArray[np.bool_]

    @property
    def flagged_mask(self) -> NDArray[np.bool_]:
        return self.flat_mask | self.high_ptp_mask | self.high_abs_mask

    @property
    def flagged_trials(self) -> NDArray[np.bool_]:
        return self.flagged_mask.any(axis=(1, 2))


def screen_epochs(
    eeg_volts: np.ndarray,
    *,
    flat_std_uv: float = 0.1,
    high_ptp_uv: float = 500.0,
    high_abs_uv: float = 250.0,
) -> EpochQC:
    """Return descriptive metrics and provisional channel-level flags.

    Thresholds are heuristics, NOT validated for any particular dataset.
    No trial is excluded, corrected, rereferenced or filtered here.
    """
    signal = np.asarray(eeg_volts, dtype=np.float64)
    if signal.ndim != 4 or any(size == 0 for size in signal.shape):
        raise ValueError("Expected nonempty [trial, person, channel, time] EEG.")
    if signal.shape[-1] < 2:
        raise ValueError("At least two time points are required.")
    if not np.isfinite(signal).all():
        raise ValueError("EEG contains NaN or infinity; investigate before QC.")
    if (
        not (np.isfinite(flat_std_uv) and np.isfinite(high_ptp_uv) and np.isfinite(high_abs_uv))
        or flat_std_uv < 0 or high_ptp_uv <= 0 or high_abs_uv <= 0
    ):
        raise ValueError("QC thresholds must be finite and nonnegative/positive.")

    uv = signal * 1e6
    std_uv = np.std(uv, axis=-1)
    ptp_uv = np.ptp(uv, axis=-1)
    peak_abs_uv = np.max(np.abs(uv), axis=-1)

    return EpochQC(
        std_uv=std_uv,
        peak_to_peak_uv=ptp_uv,
        peak_abs_uv=peak_abs_uv,
        flat_mask=std_uv < flat_std_uv,
        high_ptp_mask=ptp_uv > high_ptp_uv,
        high_abs_mask=peak_abs_uv > high_abs_uv,
    )

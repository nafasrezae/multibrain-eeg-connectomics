"""Phase-locking value (PLV) for synchronized multi-person EEG.

Input convention:
    [epochs, brains, channels, samples]

All participants must share the same synchronized time axis.

PLV(i, j) = abs(mean_t(exp(1j * (phase_i(t) - phase_j(t)))))

Both intra-brain and inter-brain connections are preserved.
PLV is undirected and does not establish causality.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def _check_signals(data: np.ndarray, *, name: str) -> FloatArray:
    arr = np.asarray(data, dtype=np.float64)

    if arr.ndim != 4:
        raise ValueError(
            f"{name} must have shape "
            "[epochs, brains, channels, samples]; "
            f"got {arr.shape}."
        )

    if any(dim == 0 for dim in arr.shape) or arr.shape[-1] < 2:
        raise ValueError(
            f"{name} must be nonempty and have >=2 time samples."
        )

    if not np.isfinite(arr).all():
        raise ValueError(
            f"{name} contains NaN or infinity; "
            "clean or reject invalid data first."
        )

    return arr


def _check_mask(
    valid_samples: np.ndarray | None,
    n_epochs: int,
    n_times: int,
) -> NDArray[np.bool_]:

    if valid_samples is None:
        return np.ones((n_epochs, n_times), dtype=bool)

    mask = np.asarray(valid_samples)

    if mask.shape != (n_epochs, n_times) or mask.dtype.kind != "b":
        raise ValueError(
            "valid_samples must be boolean with shape "
            f"[{n_epochs}, {n_times}]; "
            f"got {mask.shape}, {mask.dtype}."
        )

    if np.any(mask.sum(axis=-1) < 2):
        raise ValueError(
            "Each epoch must have at least two valid samples."
        )

    return mask


def plv_from_phase(
    phases: np.ndarray,
    *,
    valid_samples: np.ndarray | None = None,
) -> FloatArray:
    """Compute per-epoch PLV from instantaneous phases in radians.

    Parameters
    ----------
    phases:
        Array [epoch, brain, channel, time].
        Phases must be extracted from synchronized EEG.

    valid_samples:
        Optional shared boolean mask [epoch, time].
        The same valid time points are used for every node.

    Returns
    -------
    ndarray:
        [epoch, brain, channel, brain, channel]

        result[:, b, :, b, :] contains intra-brain PLV.
        result[:, b1, :, b2, :] contains inter-brain PLV.
    """

    phase = _check_signals(phases, name="phases")

    n_epochs, n_brains, n_channels, n_times = phase.shape

    mask = _check_mask(
        valid_samples,
        n_epochs,
        n_times,
    )

    n_nodes = n_brains * n_channels

    node_phases = phase.reshape(
        n_epochs,
        n_nodes,
        n_times,
    )

    unit_phase = np.exp(1j * node_phases)

    unit_phase = np.where(
        mask[:, None, :],
        unit_phase,
        0.0j,
    )

    counts = mask.sum(axis=1).astype(np.float64)

    cross_products = np.matmul(
        unit_phase,
        unit_phase.conj().swapaxes(-2, -1),
    )

    adjacency = np.abs(
        cross_products / counts[:, None, None]
    )

    np.clip(
        adjacency,
        0.0,
        1.0,
        out=adjacency,
    )

    return adjacency.reshape(
        n_epochs,
        n_brains,
        n_channels,
        n_brains,
        n_channels,
    )


def plv_from_eeg(
    eeg: np.ndarray,
    *,
    sfreq: float,
    band: Sequence[float],
    filter_order: int = 4,
    trim_seconds: float | None = None,
    valid_samples: np.ndarray | None = None,
) -> FloatArray:
    """Compute band-limited PLV from synchronized EEG epochs.

    This convenience function filters each epoch independently.

    For final scientific analyses, continuous EEG should preferably
    be filtered before epoching to reduce boundary artifacts.

    By default, one period at the lower band frequency is trimmed
    from each edge. Trimming reduces, but cannot eliminate, edge
    artifacts or filtering contamination.
    """

    from scipy.signal import butter, hilbert, sosfiltfilt

    signal = _check_signals(eeg, name="eeg")

    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(
            "sfreq must be positive and finite."
        )

    if len(band) != 2:
        raise ValueError(
            "band must contain (low_hz, high_hz)."
        )

    low = float(band[0])
    high = float(band[1])

    if not (
        np.isfinite(low)
        and np.isfinite(high)
        and 0 < low < high < sfreq / 2
    ):
        raise ValueError(
            "Required frequency band: "
            "0 < low < high < Nyquist."
        )

    if not isinstance(filter_order, int) or filter_order < 1:
        raise ValueError(
            "filter_order must be a positive integer."
        )

    n_epochs, _, _, n_times = signal.shape

    full_mask = _check_mask(
        valid_samples,
        n_epochs,
        n_times,
    )

    trim = (
        1.0 / low
        if trim_seconds is None
        else float(trim_seconds)
    )

    if not np.isfinite(trim) or trim < 0:
        raise ValueError(
            "trim_seconds must be finite and nonnegative."
        )

    trim_samples = int(np.ceil(trim * sfreq))

    if n_times - 2 * trim_samples < 2:
        raise ValueError(
            "Epoch too short after edge trimming."
        )

    sos = butter(
        filter_order,
        (low, high),
        btype="bandpass",
        fs=sfreq,
        output="sos",
    )

    try:
        filtered = sosfiltfilt(
            sos,
            signal,
            axis=-1,
        )
    except ValueError as exc:
        raise ValueError(
            "Epoch too short for zero-phase filtering."
        ) from exc

    phases = np.angle(
        hilbert(filtered, axis=-1)
    )

    if trim_samples:
        phases = phases[
            ...,
            trim_samples:-trim_samples
        ]

        full_mask = full_mask[
            :,
            trim_samples:-trim_samples
        ]

    return plv_from_phase(
        phases,
        valid_samples=full_mask,
    )


def as_supra_adjacency(
    plv: np.ndarray,
) -> FloatArray:
    """Convert [E,B,C,B,C] to [E,B*C,B*C] without losing edges."""

    arr = np.asarray(
        plv,
        dtype=np.float64,
    )

    if (
        arr.ndim != 5
        or arr.shape[1] != arr.shape[3]
        or arr.shape[2] != arr.shape[4]
    ):
        raise ValueError(
            "Expected shape "
            "[epoch, brain, channel, brain, channel]."
        )

    return arr.reshape(
        arr.shape[0],
        arr.shape[1] * arr.shape[2],
        -1,
    )

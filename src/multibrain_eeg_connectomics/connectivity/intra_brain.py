"""Extract intra-brain PLV from synchronized multi-person EEG networks.

Input:  [epoch, brain, channel, brain, channel]
Output: [epoch, brain, channel, channel]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def extract_intra_brain_plv(
    plv: np.ndarray,
    *,
    symmetry_tolerance: float = 1.0e-10,
) -> FloatArray:
    """Extract a complete within-brain PLV matrix for every participant.

    Preserves original edge weights and diagonal entries.
    Does not threshold or average connectivity.
    """
    matrix = np.asarray(plv, dtype=np.float64)

    if matrix.ndim != 5:
        raise ValueError(
            "Expected shape [epochs, brains, channels, brains, channels]; "
            f"received {matrix.shape}."
        )

    epochs, brains, channels, target_brains, target_channels = matrix.shape

    if (
        epochs < 1
        or brains < 1
        or channels < 1
        or brains != target_brains
        or channels != target_channels
    ):
        raise ValueError(f"Invalid PLV tensor dimensions: {matrix.shape}.")

    if not np.isfinite(matrix).all():
        raise ValueError("PLV tensor contains NaN or infinity.")

    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError("PLV values must be within [0, 1].")

    if not np.isfinite(symmetry_tolerance) or symmetry_tolerance < 0:
        raise ValueError("symmetry_tolerance must be finite and nonnegative.")

    intra = np.stack(
        [
            matrix[:, brain, :, brain, :]
            for brain in range(brains)
        ],
        axis=1,
    )

    if not np.allclose(
        intra,
        intra.swapaxes(-2, -1),
        atol=symmetry_tolerance,
        rtol=0.0,
    ):
        raise ValueError("Intra-brain PLV matrices must be symmetric.")

    return intra.copy()


def mean_intra_brain_plv(intra_plv: np.ndarray) -> FloatArray:
    """Mean PLV over unique channel pairs, excluding self-connections.

    Input:  [epochs, brains, channels, channels]
    Output: [epochs, brains]
    """
    matrix = np.asarray(intra_plv, dtype=np.float64)

    if matrix.ndim != 4 or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError(
            "Expected shape [epochs, brains, channels, channels]; "
            f"received {matrix.shape}."
        )

    if (
        matrix.shape[0] < 1
        or matrix.shape[1] < 1
        or matrix.shape[2] < 2
    ):
        raise ValueError(
            "At least one epoch, one brain and two channels are required."
        )

    if (
        not np.isfinite(matrix).all()
        or np.any(matrix < 0.0)
        or np.any(matrix > 1.0)
    ):
        raise ValueError(
            "Intra-brain PLV must contain finite values within [0, 1]."
        )

    i, j = np.triu_indices(matrix.shape[-1], k=1)

    return matrix[..., i, j].mean(axis=-1)

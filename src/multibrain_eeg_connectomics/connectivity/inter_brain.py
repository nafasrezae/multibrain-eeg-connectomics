"""Extract inter-brain PLV from synchronized multi-person EEG.

Input:
    [epoch, source_brain, source_channel, target_brain, target_channel]

Output:
    [epoch, brain_pair, source_channel, target_channel]

Brain pairs are unique, ordered as (0,1), (0,2), (1,2), etc.
No edge weights are changed, averaged, or thresholded during extraction.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def brain_pair_indices(
    n_brains: int,
) -> tuple[tuple[int, int], ...]:
    """Return all unique brain pairs in deterministic order."""

    if isinstance(n_brains, bool) or not isinstance(
        n_brains, (int, np.integer)
    ):
        raise ValueError(
            "n_brains must be an integer >= 2."
        )

    if n_brains < 2:
        raise ValueError(
            "Inter-brain connectivity requires at least two brains."
        )

    return tuple(
        combinations(range(int(n_brains)), 2)
    )


def extract_inter_brain_plv(
    plv: np.ndarray,
    *,
    symmetry_tolerance: float = 1.0e-10,
) -> FloatArray:
    """Extract cross-brain PLV blocks for all unique brain pairs.

    Returns
    -------
    ndarray:
        [epochs, brain_pairs, channels, channels]

    Important
    ---------
    An individual cross-brain block need not be symmetric.

    PLV(A_i, B_j) == PLV(B_j, A_i), but this does not imply
    PLV(A_i, B_j) == PLV(A_j, B_i).
    """

    matrix = np.asarray(
        plv,
        dtype=np.float64,
    )

    if matrix.ndim != 5:
        raise ValueError(
            "Expected shape "
            "[epochs, brains, channels, brains, channels]; "
            f"received {matrix.shape}."
        )

    (
        n_epochs,
        n_brains,
        n_channels,
        other_brains,
        other_channels,
    ) = matrix.shape

    if (
        n_epochs < 1
        or n_brains < 2
        or n_channels < 1
        or other_brains != n_brains
        or other_channels != n_channels
    ):
        raise ValueError(
            f"Invalid PLV dimensions: {matrix.shape}."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "PLV contains NaN or infinity."
        )

    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError(
            "PLV must be within [0, 1]."
        )

    if (
        not np.isfinite(symmetry_tolerance)
        or symmetry_tolerance < 0
    ):
        raise ValueError(
            "symmetry_tolerance must be finite and nonnegative."
        )

    # Validate symmetry of the COMPLETE network,
    # not individual cross-brain blocks.
    n_nodes = n_brains * n_channels

    supra = matrix.reshape(
        n_epochs,
        n_nodes,
        n_nodes,
    )

    if not np.allclose(
        supra,
        supra.swapaxes(-1, -2),
        atol=symmetry_tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            "Full PLV network must be symmetric."
        )

    pairs = brain_pair_indices(n_brains)

    blocks = np.stack(
        [
            matrix[:, brain_a, :, brain_b, :]
            for brain_a, brain_b in pairs
        ],
        axis=1,
    )

    return blocks.copy()


def mean_inter_brain_plv(
    inter_plv: np.ndarray,
) -> FloatArray:
    """Average all cross-brain channel-to-channel connections.

    Input:
        [epochs, brain_pairs, source_channels, target_channels]

    Output:
        [epochs, brain_pairs]

    All cross-brain channel pairs are included, even when
    channel indices are equal, because they belong to
    DIFFERENT people and are not self-connections.
    """

    blocks = np.asarray(
        inter_plv,
        dtype=np.float64,
    )

    if blocks.ndim != 4 or any(
        dimension < 1 for dimension in blocks.shape
    ):
        raise ValueError(
            "Expected nonempty shape "
            "[epochs, brain_pairs, source_channels, target_channels]."
        )

    if not np.isfinite(blocks).all():
        raise ValueError(
            "Inter-brain PLV contains NaN or infinity."
        )

    if np.any(blocks < 0.0) or np.any(blocks > 1.0):
        raise ValueError(
            "Inter-brain PLV must be within [0, 1]."
        )

    return blocks.mean(axis=(-2, -1))

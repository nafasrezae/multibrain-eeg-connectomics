"""Lossless multilayer/supra-adjacency representation of multi-person PLV.

Node order: brain-major, then channel-major.
    global_node_index = brain_index * channels_per_brain + channel_index

Inputs originate from synchronized EEG epochs. Every brain is a layer;
within-brain PLV forms diagonal blocks, and between-brain PLV forms
off-diagonal blocks. No edges are inferred, thresholded, or rescaled.

The current representation requires the same retained channel count in
all brains. Dataset adapters must harmonize/validate channels first.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from multibrain_eeg_connectomics.connectivity.inter_brain import brain_pair_indices


FloatArray = NDArray[np.float64]


def brain_layer_slices(n_brains: int, n_channels: int) -> tuple[slice, ...]:
    """Map each brain's channels into the brain-major supra-adjacency."""

    for name, value in (("n_brains", n_brains), ("n_channels", n_channels)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{name} must be an integer.")

    if n_brains < 2 or n_channels < 1:
        raise ValueError(
            "Requires at least two brains and one channel per brain."
        )

    return tuple(
        slice(brain * n_channels, (brain + 1) * n_channels)
        for brain in range(n_brains)
    )


def _validate_weights(matrix: FloatArray, *, name: str) -> None:
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinity.")

    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError(f"{name} must contain PLV values in [0, 1].")


def _validate_supra(
    supra: FloatArray,
    *,
    symmetry_tolerance: float,
) -> None:

    if not np.isfinite(symmetry_tolerance) or symmetry_tolerance < 0:
        raise ValueError(
            "symmetry_tolerance must be finite and nonnegative."
        )

    _validate_weights(supra, name="Supra-adjacency")

    if not np.allclose(
        supra,
        supra.swapaxes(-1, -2),
        atol=symmetry_tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            "Undirected PLV supra-adjacency must be symmetric."
        )


def build_multilayer_network(
    plv: np.ndarray,
    *,
    symmetry_tolerance: float = 1e-10,
) -> FloatArray:
    """Make a supra-adjacency [epochs, B*C, B*C] from full PLV.

    Input PLV: [epochs, brain, channel, brain, channel].
    The result is a new array; the input is never modified.
    """

    data = np.asarray(plv, dtype=np.float64)

    if data.ndim != 5:
        raise ValueError(
            "PLV must have shape "
            "[epochs, brain, channel, brain, channel]."
        )

    epochs, brains, channels, other_brains, other_channels = data.shape

    if (
        epochs < 1
        or brains < 2
        or channels < 1
        or brains != other_brains
        or channels != other_channels
    ):
        raise ValueError(
            f"Invalid PLV tensor dimensions: {data.shape}."
        )

    supra = data.reshape(
        epochs,
        brains * channels,
        brains * channels,
    )

    _validate_supra(
        supra,
        symmetry_tolerance=symmetry_tolerance,
    )

    return supra.copy()


def reconstruct_multilayer_network(
    intra_brain_plv: np.ndarray,
    inter_brain_plv: np.ndarray,
    *,
    symmetry_tolerance: float = 1e-10,
) -> FloatArray:
    """Reconstruct supra-adjacency from extracted PLV blocks.

    intra_brain_plv: [epochs, brains, channels, channels]
    inter_brain_plv: [epochs, brain_pairs, channels, channels]

    Pair order follows brain_pair_indices:
        (0, 1), (0, 2), (1, 2), ...

    Reverse cross-brain blocks are filled by transposition.
    Original floating-point symmetry differences of machine
    precision may therefore be removed.
    """

    intra = np.asarray(
        intra_brain_plv,
        dtype=np.float64,
    )

    inter = np.asarray(
        inter_brain_plv,
        dtype=np.float64,
    )

    if intra.ndim != 4 or inter.ndim != 4:
        raise ValueError(
            "Expected 4D intra-brain and inter-brain block arrays."
        )

    epochs, brains, channels, other_channels = intra.shape

    if (
        epochs < 1
        or brains < 2
        or channels < 1
        or channels != other_channels
    ):
        raise ValueError(
            f"Invalid intra-brain shape: {intra.shape}."
        )

    pairs = brain_pair_indices(brains)

    expected_inter_shape = (
        epochs,
        len(pairs),
        channels,
        channels,
    )

    if inter.shape != expected_inter_shape:
        raise ValueError(
            "Inter-brain blocks must have shape "
            f"{expected_inter_shape}, got {inter.shape}."
        )

    _validate_weights(
        intra,
        name="Intra-brain blocks",
    )

    _validate_weights(
        inter,
        name="Inter-brain blocks",
    )

    if not np.isfinite(symmetry_tolerance) or symmetry_tolerance < 0:
        raise ValueError(
            "symmetry_tolerance must be finite and nonnegative."
        )

    if not np.allclose(
        intra,
        intra.swapaxes(-1, -2),
        atol=symmetry_tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            "Each intra-brain PLV block must be symmetric."
        )

    supra = np.empty(
        (epochs, brains * channels, brains * channels),
        dtype=np.float64,
    )

    layers = brain_layer_slices(
        brains,
        channels,
    )

    # Diagonal blocks: within-brain connectivity.
    for brain, sl in enumerate(layers):
        supra[:, sl, sl] = intra[:, brain]

    # Off-diagonal blocks: between-brain connectivity.
    for pair_index, (brain_a, brain_b) in enumerate(pairs):

        block = inter[:, pair_index]

        supra[
            :,
            layers[brain_a],
            layers[brain_b],
        ] = block

        supra[
            :,
            layers[brain_b],
            layers[brain_a],
        ] = block.swapaxes(-1, -2)

    _validate_supra(
        supra,
        symmetry_tolerance=symmetry_tolerance,
    )

    return supra

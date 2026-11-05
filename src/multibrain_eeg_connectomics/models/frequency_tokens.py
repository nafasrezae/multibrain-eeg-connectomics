"""Leakage-audited trial-level PLV features for 5 frequency-layer tokens.

Input: [trials, bands, brains*channels, brains*channels] from the *saved*
matched-3s PLV networks, never the 22 trial-averaged multilayer matrices.
Features/band: 3*16 within-person strengths + 3*16 across-person strengths
+ 3 within-brain mean PLVs + 3 between-brain-pair mean PLVs = 102.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
N_BRAINS = 3
N_CHANNELS = 16
FEATURE_DIM = 2 * N_BRAINS * N_CHANNELS + 6
INTRA = slice(0, N_BRAINS * N_CHANNELS)
INTER = slice(N_BRAINS * N_CHANNELS, 2 * N_BRAINS * N_CHANNELS)
INTRA_SUM = slice(2 * N_BRAINS * N_CHANNELS, 2 * N_BRAINS * N_CHANNELS + 3)
INTER_SUM = slice(2 * N_BRAINS * N_CHANNELS + 3, FEATURE_DIM)
VIEWS = ("full", "within", "inter")


def plv_to_tokens(matrices: np.ndarray) -> np.ndarray:
    """Trial-level [trial,band,48,48] -> [trial,band,102]. No label used."""
    x = np.asarray(matrices, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (5, 48, 48) or x.shape[0] < 1:
        raise ValueError("PLV expected [trial,5,48,48]")
    if (not np.isfinite(x).all() or np.any(x < -1e-12) or np.any(x > 1 + 1e-12)
            or not np.allclose(x, x.swapaxes(-1, -2), atol=1e-10, rtol=0)
            or not np.allclose(np.diagonal(x, axis1=-1, axis2=-2), 1, atol=1e-8, rtol=0)):
        raise ValueError("Invalid PLV matrix range/diagonal/symmetry")
    intra_nodes, inter_nodes, intra_means, inter_means = [], [], [], []
    for brain in range(N_BRAINS):
        a, b = brain * N_CHANNELS, (brain + 1) * N_CHANNELS
        block = x[..., a:b, a:b]
        within = (block.sum(axis=-1) - np.diagonal(block, axis1=-1, axis2=-2)) / (N_CHANNELS - 1)
        outside = (x[..., a:b, :].sum(axis=-1) - block.sum(axis=-1)) / (N_CHANNELS * (N_BRAINS - 1))
        intra_nodes.append(within)
        inter_nodes.append(outside)
        intra_means.append(within.mean(axis=-1))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        inter_means.append(x[..., a*N_CHANNELS:(a+1)*N_CHANNELS,
                             b*N_CHANNELS:(b+1)*N_CHANNELS].mean(axis=(-2, -1)))
    result = np.concatenate([np.concatenate(intra_nodes, axis=-1),
                             np.concatenate(inter_nodes, axis=-1),
                             np.stack(intra_means, axis=-1),
                             np.stack(inter_means, axis=-1)], axis=-1)
    if result.shape != (len(x), 5, FEATURE_DIM) or not np.isfinite(result).all():
        raise ValueError("Incorrect derived feature shape")
    return result.astype(np.float32)


def behavior_labels(patterns: list[str] | tuple[str, ...] | np.ndarray) -> np.ndarray:
    """1 iff at least two of three actual decisions are C; 0 otherwise."""
    values = [str(v) for v in patterns]
    if not values or any(len(p) != 3 or any(c not in "CD" for c in p) for p in values):
        raise ValueError("Choice patterns must be three C/D characters from ds007822")
    return np.asarray([int(p.count("C") >= 2) for p in values], dtype=np.int64)


def mask_view(x: np.ndarray, view: str) -> np.ndarray:
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view}")
    y = np.array(x, dtype=np.float32, copy=True)
    if y.ndim != 3 or y.shape[1:] != (5, FEATURE_DIM):
        raise ValueError("Bad feature shape")
    if view == "within":
        y[..., INTER] = 0
        y[..., INTER_SUM] = 0
    elif view == "inter":
        y[..., INTRA] = 0
        y[..., INTRA_SUM] = 0
    return y


@dataclass
class TrainOnlyStandardizer:
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "TrainOnlyStandardizer":
        if x_train.ndim != 3 or x_train.shape[1:] != (5, FEATURE_DIM) or len(x_train) < 2:
            raise ValueError("Invalid train-only feature input")
        self.mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Standardizer must be fit on TRAIN groups first")
        if x.ndim != 3 or x.shape[1:] != self.mean.shape:
            raise ValueError("Feature mismatch")
        return np.clip((x - self.mean) / self.scale, -8, 8).astype(np.float32)

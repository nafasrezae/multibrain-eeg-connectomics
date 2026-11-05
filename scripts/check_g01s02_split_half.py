from pathlib import Path
import mne
import numpy as np
from scipy.optimize import linear_sum_assignment

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import (
    SCALE_EXTRA,
    prepare_fitting_data,
    fit_extended_infomax,
    predict_iclabel,
)

root = Path("Prisoner's Dilemma EEG Dataset")
model = Path(
    "outputs/preprocessing_ica_picard/seed2026/G01/G01S02-ica.fif"
)

full_ica = mne.preprocessing.read_ica(model, verbose=False)
full_indices = (0, 1, 5)

d = load_triad(root, group="G01", task="pddecision")
f = load_triad(root, group="G01", task="pdfeedback")

assert tuple(d.channel_names) == tuple(f.channel_names) == tuple(full_ica.ch_names)
assert tuple(d.participant_ids) == tuple(f.participant_ids)

idx = tuple(d.participant_ids).index("G01S02")


def normalized_maps(ica):
    x = np.asarray(ica.get_components(), dtype=float).copy()
    x -= x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=0)

    if np.any(norms < 1e-15):
        raise ValueError("Zero-norm component map")

    return x / norms


reference = normalized_maps(full_ica)

for fold, select in (
    ("even", slice(None, None, 2)),
    ("odd", slice(1, None, 2)),
):
    decisions = d.eeg_volts[select, idx].copy() * SCALE_EXTRA
    feedbacks = f.eeg_volts[select, idx].copy() * SCALE_EXTRA

    fit_epochs, info = prepare_fitting_data(
        decisions,
        feedbacks,
        tuple(d.channel_names),
        d.sfreq_hz,
    )

    fitted, details = fit_extended_infomax(
        fit_epochs,
        seed=2026,
        max_iter=1000,
        ica_method="picard",
    )

    labels, _ = predict_iclabel(
        fit_epochs,
        fitted,
        threshold=0.80,
    )

    comparison = np.abs(
        reference.T @ normalized_maps(fitted)
    )

    old_idx, new_idx = linear_sum_assignment(-comparison)
    mapping = dict(zip(old_idx.tolist(), new_idx.tolist()))

    by_idx = {
        entry["component"]: entry
        for entry in labels["components"]
    }

    print(
        f"\n{fold}: "
        f"fit segments={info['fit_segments_included']}, "
        f"iterations={details['ica_iterations']}/{details['max_iter']}, "
        f"limit={details['hit_iteration_limit_needs_manual_stability_check']}"
    )

    for original in full_indices:
        new = mapping[original]
        cp = by_idx[new]["class_probabilities"]

        print(
            f"  Full IC{original:03d} -> {fold} IC{new:03d}: "
            f"|spatial r|={comparison[original, new]:.3f}, "
            f"P(eye)={cp['eye blink']:.3f}, "
            f"P(brain)={cp['brain']:.3f}, "
            f"label={by_idx[new]['predicted_label']}"
        )

print(
    "\nSplit-half diagnostic only. "
    "No ICA models or EEG derivatives saved."
)

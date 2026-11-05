import json
from pathlib import Path

import mne
import numpy as np
from scipy.optimize import linear_sum_assignment

GROUP = "G01"
ROOT = Path("outputs/preprocessing_ica_picard")

def load(person, seed):
    directory = ROOT / f"seed{seed}" / GROUP

    ica = mne.preprocessing.read_ica(
        directory / f"{person}-ica.fif",
        verbose=False,
    )

    report = json.loads(
        (directory / f"{person}_ICA_report.json").read_text()
    )

    if report["ica"]["method"] != "picard-extended-infomax":
        raise ValueError(f"{person}: expected Picard ICA")

    if report["ica"]["hit_iteration_limit_needs_manual_stability_check"]:
        raise ValueError(f"{person}: ICA reached iteration limit")

    return ica, report


for person in ("G01S01", "G01S02", "G01S03"):
    ica_a, report_a = load(person, 2026)
    ica_b, report_b = load(person, 2027)

    if ica_a.ch_names != ica_b.ch_names:
        raise ValueError(f"{person}: channel order mismatch")

    a = ica_a.get_components().astype(float)
    b = ica_b.get_components().astype(float)

    if a.shape != b.shape:
        raise ValueError(f"{person}: component shapes differ")

    # Center and normalize each spatial map.
    a -= a.mean(axis=0, keepdims=True)
    b -= b.mean(axis=0, keepdims=True)

    a /= np.linalg.norm(a, axis=0, keepdims=True)
    b /= np.linalg.norm(b, axis=0, keepdims=True)

    # Absolute correlation allows arbitrary ICA sign flips.
    similarity = np.abs(a.T @ b)

    # One-to-one matching: maximize total spatial similarity.
    rows, cols = linear_sum_assignment(-similarity)
    matches = dict(zip(rows.tolist(), cols.tolist()))

    candidates_a = set(
        report_a["iclabel"]["suggested_exclude_components"]
    )
    candidates_b = set(
        report_b["iclabel"]["suggested_exclude_components"]
    )

    comps_a = {
        c["component"]: c
        for c in report_a["iclabel"]["components"]
    }
    comps_b = {
        c["component"]: c
        for c in report_b["iclabel"]["components"]
    }

    print(f"\n{'=' * 65}")
    print(person)
    print("Components:", a.shape[1])
    print("Seed 2026 candidates:", sorted(candidates_a))
    print("Seed 2027 candidates:", sorted(candidates_b))
    print("Matched candidate components:")

    for i, j in sorted(matches.items()):
        if i not in candidates_a and j not in candidates_b:
            continue

        corr = similarity[i, j]
        pa = comps_a[i]["class_probabilities"]
        pb = comps_b[j]["class_probabilities"]

        print(
            f"  IC{i:03d} -> IC{j:03d}"
            f" | |spatial r|={corr:.3f}"
            f" | eye={pa['eye blink']:.3f}"
            f" -> {pb['eye blink']:.3f}"
            f" | candidate={i in candidates_a}"
            f" -> {j in candidates_b}"
        )

    print(
        "Median all-component spatial similarity:",
        f"{np.median([similarity[i, j] for i, j in matches.items()]):.3f}"
    )

print("\nDiagnostic comparison only. No components removed.")

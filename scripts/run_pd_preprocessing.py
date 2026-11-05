#!/usr/bin/env python3
"""Two-stage, REVIEW-GATED ds007822 ICA preprocessing.

FIT: label components, write visual review cards, save ICA models and draft
     review JSON files with approved=false. NO cleaned signal created.
APPLY: read explicit human-approved components and reconstruct both tasks,
       preserving every channel and trial; save versioned data derivatives.

Example:
  PYTHONPATH=src python3 scripts/run_pd_preprocessing.py --group G01 --stage fit
  # inspect IC maps and edit review files, set approved=true and exclude_components
  PYTHONPATH=src python3 scripts/run_pd_preprocessing.py --group G01 --stage apply
"""
from __future__ import annotations

import argparse
import json
import platform
import hashlib
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import (
    SCALE_EXTRA, clean_task, fit_extended_infomax, prepare_fitting_data,
    predict_iclabel, qc_descriptives, save_json, save_before_after_qa_figure,
)


TASKS = ("pddecision", "pdfeedback")


def _load_group(root: Path, group: str):
    both = {task: load_triad(root, group=group, task=task) for task in TASKS}
    d, f = both[TASKS[0]], both[TASKS[1]]
    if d.participant_ids != f.participant_ids or d.channel_names != f.channel_names:
        raise ValueError("Decision and feedback person/channel definitions differ")
    if not np.isclose(d.sfreq_hz, f.sfreq_hz):
        raise ValueError("Decision and feedback sampling frequencies differ")
    if d.trial_ids != f.trial_ids or d.choice_patterns != f.choice_patterns:
        raise ValueError("Decision and feedback trial/choice sequence mismatch")
    return both


def _save_ica_map(ica, directory: Path, person: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = ica.plot_components(show=False)
    if not isinstance(figures, list):
        figures = [figures]
    for index, fig in enumerate(figures, start=1):
        fig.savefig(directory / f"{person}_ICA_topographies_{index}.png", dpi=160)
        plt.close(fig)


def _versions() -> dict:
    import mne
    import scipy
    import mne_icalabel

    return {
        "python": platform.python_version(),
        "numpy": np.__version__, "mne": mne.__version__,
        "scipy": scipy.__version__, "mne_icalabel": getattr(mne_icalabel, "__version__", "unknown"),
    }


def fit_group(both: dict, group: str, directory: Path,
              threshold: float, seed: int, gross_ptp_uv: float, max_iter: int = 1000,
              ica_method: str = "infomax") -> None:
    if directory.is_dir() and any(directory.glob("*-ica.fif")):
        raise FileExistsError(
            f"Existing ICA models in {directory}; refusing to overwrite reviewed or partial work. "
            "Archive that directory deliberately before refitting."
        )
    directory.mkdir(parents=True, exist_ok=True)
    decision = both["pddecision"]
    feedback = both["pdfeedback"]
    names = decision.channel_names
    sfreq = decision.sfreq_hz

    for i, person in enumerate(decision.participant_ids):
        # Source adapter converts documented uV to V, then optional extra
        # author-style conversion reproduces the code's 1e-6 multiplication.
        d = decision.eeg_volts[:, i] * SCALE_EXTRA
        f = feedback.eeg_volts[:, i] * SCALE_EXTRA
        fit_epochs, fit_info = prepare_fitting_data(
            d, f, names, sfreq, gross_ptp_uv=gross_ptp_uv,
        )
        ica, ica_info = fit_extended_infomax(
            fit_epochs, seed=seed + i, max_iter=max_iter, ica_method=ica_method
        )
        labels, _ = predict_iclabel(fit_epochs, ica, threshold=threshold)
        model_path = directory / f"{person}-ica.fif"
        ica.save(model_path, overwrite=False, verbose=False)
        sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        _save_ica_map(ica, directory, person)
        report = {
            "status": "AWAITING_MANUAL_REVIEW_NO_CLEANING_APPLIED",
            "participant_id": person, "group": group,
            "channel_names": list(names), "sampling_rate_hz": float(sfreq),
            "ica_file_sha256": sha256,
            "input_decision_trial_count": int(len(d)),
            "input_feedback_trial_count": int(len(f)),
            "scale": "stored units * 1e-12 to volts (author-style reproduction; provisional)",
            "original_data_modified": False,
            "fit": fit_info, "ica": ica_info, "iclabel": labels,
            "versions": _versions(),
            "limitations": [
                "ICLabel montage uses a standard_1020 template, NOT measured coordinates",
                "Only epoched BIDS EEG available; true continuous ICA filtering is impossible from these files",
                "If ICA hit its iteration limit, additional stability/seed checks are required before approval",
                "ICA cannot guarantee removal of artifacts or independence from common stimuli",
                "Source calibration, exact epoch event zero and inter-device timing remain unverified",
            ],
        }
        save_json(directory / f"{person}_ICA_report.json", report)
        review_path = directory / f"{person}_review.json"
        if not review_path.exists():
            save_json(review_path, {
                "participant_id": person,
                "ica_file_sha256": sha256,
                "approved": False,
                "exclude_components": labels["suggested_exclude_components"],
                "reviewer_note": "Inspect component maps and probability report; do not approve automatically.",
            })
        print(f"  {person}: fitted {ica.n_components_} ICs, "
              f"suggested exclusions {labels['suggested_exclude_components']}")
        print("    Review:", review_path)

    print("SUCCESS: ICA + ICLabel review reports generated (NO CLEANED EEG YET).")
    print("Review all component maps and report JSON before approving any exclusion.")
    print("Review directory:", directory)


def _read_review(path: Path, person: str, component_count: int,
                 *, expected_sha256: str | None = None) -> tuple[list[int], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing human review: {path}")
    review = json.loads(path.read_text(encoding="utf-8"))
    if review.get("participant_id") != person or review.get("approved") is not True:
        raise ValueError(f"{path}: explicit approved=true by reviewer required")
    if expected_sha256 is not None and review.get("ica_file_sha256") != expected_sha256:
        raise ValueError(f"{path}: approved ICA model hash does not match the fitted file")
    exclude = review.get("exclude_components")
    if (not isinstance(exclude, list) or any(type(i) is not int or not 0 <= i < component_count for i in exclude)
            or len(set(exclude)) != len(exclude)):
        raise ValueError(f"{path}: invalid or duplicate ICA component indices")
    note = review.get("reviewer_note", "")
    if not isinstance(note, str) or not note.strip():
        raise ValueError(f"{path}: reviewer_note must document the decision")
    return sorted(exclude), note.strip()


def apply_group(both: dict, group: str, directory: Path, output_root: Path) -> None:
    import mne

    decision = both["pddecision"]
    cleaned = {}
    decisions = {}
    # Validate ALL human approvals before generating any output files.
    for person in decision.participant_ids:
        report_path = directory / f"{person}_ICA_report.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"No fit report for {person}; run --stage fit")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("channel_names") != list(decision.channel_names):
            raise ValueError(f"ICA channel order mismatch for {person}")
        model_path = directory / f"{person}-ica.fif"
        ica = mne.preprocessing.read_ica(model_path, verbose=False)
        if list(ica.ch_names) != list(decision.channel_names):
            raise ValueError(f"ICA file channel order mismatch for {person}")
        sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if report.get("ica_file_sha256") != sha256:
            raise ValueError(f"ICA model was changed after fitting: {model_path}")
        if report.get("ica", {}).get("hit_iteration_limit_needs_manual_stability_check", True):
            raise ValueError(
                f"{person}: ICA reached iteration limit. Refuse apply; refit and validate stability."
            )
        excluded, note = _read_review(
            directory / f"{person}_review.json", person, int(ica.n_components_),
            expected_sha256=sha256,
        )
        decisions[person] = (ica, excluded, note)

    for task in TASKS:
        triad = both[task]
        original = triad.eeg_volts * SCALE_EXTRA
        out = np.empty_like(original)
        per_person = {}
        for i, person in enumerate(triad.participant_ids):
            ica, excluded, note = decisions[person]
            out[:, i] = clean_task(
                original[:, i], triad.channel_names, triad.sfreq_hz, ica, excluded,
            )
            average_ref = original[:, i] - original[:, i].mean(axis=1, keepdims=True)
            per_person[person] = {
                "excluded_components": excluded,
                "reviewer_note": note,
                "before_reference_and_ica": qc_descriptives(original[:, i]),
                "after_average_reference_before_ica": qc_descriptives(average_ref),
                "after_average_reference_and_ica": qc_descriptives(out[:, i]),
            }
        if out.shape != original.shape or not np.isfinite(out).all():
            raise RuntimeError("Cleaned data shape or finiteness failed")
        cleaned[task] = (out, triad, per_person, original)

    target = output_root / group
    if target.exists() and any(target.glob("*.npz")):
        raise FileExistsError(f"Cleaned derivatives already exist: {target}. Refusing overwrite.")
    target.mkdir(parents=True, exist_ok=True)
    for task, (signal, triad, per_person, original) in cleaned.items():
        output = target / f"{group}_{task}_ica_reviewed.npz"
        np.savez_compressed(
            output, eeg_volts=signal, sfreq_hz=np.float64(triad.sfreq_hz),
            trial_ids=np.asarray(triad.trial_ids, dtype=np.int64),
            participant_ids=np.asarray(triad.participant_ids, dtype=str),
            channel_names=np.asarray(triad.channel_names, dtype=str),
            choice_patterns=np.asarray(triad.choice_patterns, dtype=str),
            time_axis_s=triad.times_s,
        )
        save_json(target / f"{group}_{task}_ica_reviewed_report.json", {
            "status": "REVIEWED_ICA_CLEANED_NOT_ARTIFACT_FREE",
            "group": group, "task": task,
            "shape": list(signal.shape), "trial_count": len(triad.trial_ids),
            "reference": "common average separately per participant",
            "scale": "author-style extra 1e-6, physical calibration NOT independently verified",
            "synchronization_independently_verified": False,
            "no_trial_rejection_or_channel_deletion_at_this_stage": True,
            "people": per_person,
        })
        for i, person in enumerate(triad.participant_ids):
            average_ref = original[:, i] - original[:, i].mean(axis=1, keepdims=True)
            save_before_after_qa_figure(
                original[:, i], average_ref, signal[:, i],
                triad.channel_names, triad.sfreq_hz,
                target / f"{person}_{task}_before_after_QA.png",
                title=f"{person} {task}",
            )
        print("  Saved:", output)
    print("SUCCESS: REVIEWED cleaned derivatives saved, raw BIDS data unchanged.")
    print("Q1-grade inference requires subsequent QC, timing/surrogate checks and sensitivity analyses.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--stage", choices=("fit", "apply"), required=True)
    parser.add_argument("--report-root", type=Path, default=Path("outputs/preprocessing_ica"))
    parser.add_argument("--clean-root", type=Path, default=Path("data/derivatives/pd_ica_cleaned"))
    parser.add_argument("--iclabel-threshold", type=float, default=0.80)
    parser.add_argument("--gross-ptp-uv", type=float, default=2000.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--ica-method", choices=("infomax", "picard"), default="infomax")
    args = parser.parse_args()
    if args.stage == "fit":
        try:
            from mne_icalabel.iclabel import iclabel_label_components
        except ImportError as exc:
            parser.error("Missing ICLabel: pip install mne-icalabel torch (or onnxruntime).")
    both = _load_group(args.dataset_root, args.group)
    report_directory = args.report_root / args.group
    if args.stage == "fit":
        fit_group(both, args.group, report_directory,
                  args.iclabel_threshold, args.seed, args.gross_ptp_uv, args.max_iter, args.ica_method)
    else:
        apply_group(both, args.group, report_directory, args.clean_root)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PROVISIONAL, UNREVIEWED ds007822 ICA reconstruction for exploratory analyses.

Uses an intentionally narrow, deterministic rule: reject IC000 ONLY if ICLabel
predicts 'eye blink' with P(eye)>=0.95, and IC000 is in the original candidate
list. All other ICs remain. This is not human approval or final cleaning.

Original models, BIDS EEG, *_review.json, and existing derivatives are read-only.
Each group's two task files are written together to a new, nonoverwriting folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import SCALE_EXTRA, clean_task
from multibrain_eeg_connectomics.preprocessing.provisional_contract import (
    TASKS, POLICY, STATUS, sha256_file,
)


def select_components(report: dict) -> tuple[list[int], float]:
    """A deliberately narrow automatic proposal; NEVER manual approval."""
    labels = report["iclabel"]
    components = labels["components"]
    if not isinstance(components, list) or len(components) != 18:
        raise ValueError("Expected exactly 18 fully reported ICA components")
    indices = [c.get("component") for c in components]
    if indices != list(range(18)):
        raise ValueError("ICA component indices missing/duplicated/out of order")
    candidate_set = labels["suggested_exclude_components"]
    if (not isinstance(candidate_set, list)
            or any(type(x) is not int or x not in range(18) for x in candidate_set)
            or len(set(candidate_set)) != len(candidate_set)):
        raise ValueError("Invalid ICLabel suggested_exclude_components")
    c0 = components[0]
    p_eye = c0.get("class_probabilities", {}).get("eye blink")
    if type(p_eye) not in (int, float) or not np.isfinite(p_eye) or not 0 <= p_eye <= 1:
        raise ValueError("Missing/invalid IC000 eye probability")
    predicted = c0.get("predicted_label")
    if predicted not in {"eye blink", "brain", "muscle artifact", "heart beat", "line noise", "channel noise", "other"}:
        raise ValueError("Invalid predicted class for IC000")
    exclude = [0] if predicted == "eye blink" and p_eye >= 0.95 and 0 in candidate_set else []
    return exclude, float(p_eye)


def validate_person(model_dir: Path, person: str, channels: tuple[str, ...], sfreq: float):
    """Fail closed on provenance and prior manual approval; read no artifacts."""
    import mne

    report_path = model_dir / f"{person}_ICA_report.json"
    review_path = model_dir / f"{person}_review.json"
    model_path = model_dir / f"{person}-ica.fif"
    for path in (report_path, review_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if report.get("participant_id") != person or review.get("participant_id") != person:
        raise ValueError(f"{person}: participant ID mismatch")
    if list(channels) != report.get("channel_names") or not np.isclose(float(report.get("sampling_rate_hz", -1)), sfreq):
        raise ValueError(f"{person}: channel order or sampling rate mismatch")
    report_ica = report.get("ica", {})
    if report_ica.get("method") != "picard-extended-infomax":
        raise ValueError(f"{person}: unexpected ICA method: {report_ica.get('method')}")
    if report_ica.get("hit_iteration_limit_needs_manual_stability_check") is not False:
        raise ValueError(f"{person}: ICA iteration-limit status not cleared")
    if int(report_ica.get("ica_iterations", -1)) >= int(report_ica.get("max_iter", 0)):
        raise ValueError(f"{person}: ICA hit iteration limit")
    if review.get("approved") is not False:
        raise ValueError(f"{person}: review status not explicitly false; don't use provisional script")
    sha = sha256_file(model_path)
    if sha != report.get("ica_file_sha256") or sha != review.get("ica_file_sha256"):
        raise ValueError(f"{person}: ICA file SHA256 mismatch")
    ica = mne.preprocessing.read_ica(model_path, verbose="ERROR")
    if list(ica.ch_names) != list(channels) or ica.n_components_ != 18:
        raise ValueError(f"{person}: incompatible ICA channel order/components")
    excluded, p_eye = select_components(report)
    return ica, excluded, {
        "participant_id": person,
        "model_sha256": sha,
        "report_sha256": sha256_file(report_path),
        "unapproved_review_sha256": sha256_file(review_path),
        "ic000_p_eye": p_eye,
        "excluded_components_provisional": excluded,
        "n_ica_components": int(ica.n_components_),
        "fit_iterations": int(report_ica["ica_iterations"]),
    }


def validate_task_pair(both: dict, group: str) -> None:
    d, f = both[TASKS[0]], both[TASKS[1]]
    if len(d.participant_ids) != 3 or d.participant_ids != f.participant_ids:
        raise ValueError(f"{group}: participant IDs invalid/misaligned")
    if d.channel_names != f.channel_names or len(d.channel_names) != 19:
        raise ValueError(f"{group}: expected matching 19 EEG channels")
    if d.trial_ids != f.trial_ids or d.choice_patterns != f.choice_patterns:
        raise ValueError(f"{group}: trial IDs or choices do not align")
    if not np.isclose(d.sfreq_hz, f.sfreq_hz):
        raise ValueError(f"{group}: sampling mismatch")
    for task, triad in both.items():
        a = triad.eeg_volts
        if a.ndim != 4 or a.shape[:3] != (len(triad.trial_ids), 3, 19) or len(triad.trial_ids) < 2:
            raise ValueError(f"{group}/{task}: unexpected EEG shape {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"{group}/{task}: nonfinite EEG input")
        if len(triad.times_s) != a.shape[-1]:
            raise ValueError(f"{group}/{task}: time axis length mismatch")


def make_task_derivative(triad, decisions: dict) -> tuple[np.ndarray, dict]:
    """Reconstruct all trials; verify source tensor not mutated by MNE."""
    source = np.array(triad.eeg_volts * SCALE_EXTRA, dtype=np.float64, copy=True)
    cleaned = np.empty_like(source)
    metrics = {}
    for person_idx, person in enumerate(triad.participant_ids):
        ica, excluded, _ = decisions[person]
        own_source = source[:, person_idx, :, :].copy()
        sentinel = own_source.copy()
        reconstructed = clean_task(
            own_source, tuple(triad.channel_names), float(triad.sfreq_hz), ica, excluded
        )
        if not np.array_equal(own_source, sentinel):
            raise RuntimeError(f"{person}: clean_task modified input array")
        if reconstructed.shape != own_source.shape or not np.isfinite(reconstructed).all():
            raise RuntimeError(f"{person}: invalid ICA reconstruction")
        avg_ref = sentinel - sentinel.mean(axis=1, keepdims=True)
        if not excluded and not np.allclose(reconstructed, avg_ref, rtol=1e-5, atol=1e-12):
            raise RuntimeError(f"{person}: empty ICA exclusion unexpectedly changed EEG")
        cleaned[:, person_idx] = reconstructed
        p2p_ref = np.ptp(avg_ref, axis=-1) * 1e6
        p2p_out = np.ptp(reconstructed, axis=-1) * 1e6
        metrics[person] = {
            "excluded_components": excluded,
            "provisional_median_ptp_uv_before_ica_after_average_reference": float(np.median(p2p_ref)),
            "provisional_median_ptp_uv_after_ica": float(np.median(p2p_out)),
            "median_sensor_ptp_ratio": float(np.median(p2p_out / np.maximum(p2p_ref, 1e-12))),
        }
    if cleaned.shape != source.shape or not np.isfinite(cleaned).all():
        raise RuntimeError("Unexpected cleaned EEG dimensions/values")
    return cleaned, metrics


def process_group(dataset_root: Path, model_root: Path, output_root: Path, group: str,
                  *, dry_run: bool = False) -> list[dict]:
    target = output_root / group
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {target}")
    both = {task: load_triad(dataset_root, group=group, task=task) for task in TASKS}
    validate_task_pair(both, group)
    reference = both[TASKS[0]]
    decisions = {}
    for person in reference.participant_ids:
        decisions[person] = validate_person(
            model_root / group, person, reference.channel_names, reference.sfreq_hz
        )
    rows = [decisions[person][2] for person in reference.participant_ids]
    if dry_run:
        print(f"DRY RUN {group}: " + "; ".join(
            f"{r['participant_id']}={r['excluded_components_provisional']}" for r in rows
        ))
        return rows

    output_root.mkdir(parents=True, exist_ok=True)
    # Per-group transaction: no visible half-written group on failure.
    with tempfile.TemporaryDirectory(prefix=f".{group}-staging-", dir=output_root) as dirname:
        stage = Path(dirname)
        task_details = {}
        for task, triad in both.items():
            eeg, metrics = make_task_derivative(triad, decisions)
            dest = stage / f"{group}_{task}_ica_provisional.npz"
            np.savez_compressed(
                dest,
                eeg_volts=eeg,
                sfreq_hz=np.float64(triad.sfreq_hz),
                trial_ids=np.asarray(triad.trial_ids, dtype=np.int64),
                participant_ids=np.asarray(triad.participant_ids, dtype=str),
                channel_names=np.asarray(triad.channel_names, dtype=str),
                choice_patterns=np.asarray(triad.choice_patterns, dtype=str),
                time_axis_s=np.asarray(triad.times_s, dtype=np.float64),
            )
            task_details[task] = {
                "input_source_files": list(triad.source_files),
                "source_sidecar_references": list(triad.sidecar_references),
                "source_trial_count": len(triad.trial_ids),
                "derivative_sha256": sha256_file(dest),
                "eeg_shape_trial_person_channel_sample": list(eeg.shape),
                "person_qc": metrics,
            }
        manifest = {
            "status": STATUS,
            "policy": POLICY,
            "policy_rule": "Exclude ONLY IC000 when predicted_label='eye blink', P(eye)>=0.95, and IC000 is suggested by ICLabel; all other ICs remain",
            "policy_is_human_approval": False,
            "models_are_not_modified": True,
            "original_data_are_not_modified": True,
            "all_source_trials_and_channels_preserved": True,
            "physical_calibration_verified": False,
            "author_reproduction_scale_extra_multiplier": SCALE_EXTRA,
            "sample_level_between_device_synchronization_verified": False,
            "event_time_zero_verified": False,
            "reference": "common-average reference per participant, all 19 channels",
            "group": group,
            "people": rows,
            "tasks": task_details,
            "notes": [
                "UNREVIEWED provisional reconstruction; not final artifact removal",
                "The ICLabel class may be wrong; the rule is a descriptive analysis branch",
                "Source EEG is already epoched/processed; filtering/rank/reference limitations remain",
                "Do not use cross-person PLV for inference until physical timing is independently verified",
            ],
        }
        (stage / f"{group}_provisional_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        stage.rename(target)  # same-filesystem atomic publish of both task derivatives
    print(f"SUCCESS {group}: 2 PROVISIONAL EEG derivatives; " + ", ".join(
        f"{r['participant_id']}:{r['excluded_components_provisional']}" for r in rows
    ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--output-root", type=Path, default=Path("data/derivatives/pd_ica_provisional") / POLICY)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--group", choices=[f"G{i:02d}" for i in range(1, 12)])
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/models and print planned ICs only")
    args = parser.parse_args()
    groups = [f"G{i:02d}" for i in range(1, 12)] if args.all else [args.group]
    if any((args.output_root / group).exists() for group in groups):
        parser.error("At least one output group exists; no overwrites permitted")
    all_rows = []
    for group in groups:
        all_rows += process_group(args.dataset_root, args.model_root, args.output_root,
                                  group, dry_run=args.dry_run)
    print(f"COMPLETED {len(groups)} group(s), {len(all_rows)} people; status={STATUS}")
    print("No approved review.json created/changed; no final-cleaning claims.")


if __name__ == "__main__":
    main()

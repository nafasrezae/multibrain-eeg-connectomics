#!/usr/bin/env python3
"""Non-destructive, review-only automated channel QA for ds007822 triads.

Usage:
  PYTHONPATH=src python3 scripts/assess_pd_eeg_quality.py --group G01 --mode before
  PYTHONPATH=src python3 scripts/assess_pd_eeg_quality.py --group G01 --mode preview \
      --model-root outputs/preprocessing_ica_picard/seed2026 \
      --output-root outputs/eeg_quality_assessment/picard_seed2026

'preview' reads fitted ICA models and ICLabel recommendations but performs
ICA cleaning *only in RAM*. It does NOT approve a component, apply to source
files, update review JSON, drop trials, or save cleaned EEG.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import SCALE_EXTRA, clean_task
from multibrain_eeg_connectomics.preprocessing.eeg_quality_assessment import (
    evaluate_person_task, plot_person_task,
)

TASKS = ("pddecision", "pdfeedback")


def load_matched_triads(dataset_root: Path, group: str) -> dict:
    both = {task: load_triad(dataset_root, group=group, task=task) for task in TASKS}
    a, b = both[TASKS[0]], both[TASKS[1]]
    if (a.participant_ids != b.participant_ids or a.channel_names != b.channel_names
            or a.trial_ids != b.trial_ids or a.choice_patterns != b.choice_patterns
            or not np.isclose(a.sfreq_hz, b.sfreq_hz)):
        raise ValueError("Decision and feedback person, channel, trial or sample-rate alignment mismatch")
    return both


def read_preview_map(path: Path | None, persons: tuple[str, ...]) -> dict[str, list[int]] | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != set(persons):
        raise ValueError("Preview map must be a JSON object listing exactly the three participant IDs")
    result = {}
    for person in persons:
        components = data[person]
        if not isinstance(components, list) or any(type(v) is not int or v < 0 for v in components):
            raise ValueError(f"{person}: preview components must be a list of nonnegative integers")
        if len(components) != len(set(components)):
            raise ValueError(f"{person}: duplicate component IDs in preview map")
        result[person] = sorted(components)
    return result


def load_models(model_root: Path, group: str, persons: tuple[str, ...],
                names: tuple[str, ...], sfreq: float,
                preview_map: dict[str, list[int]] | None) -> dict:
    """Validate all model/report pairs BEFORE any QA output is written."""
    import mne

    found = {}
    for person in persons:
        directory = model_root / group
        model_path = directory / f"{person}-ica.fif"
        report_path = directory / f"{person}_ICA_report.json"
        if not model_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(f"Missing ICA model/report for {person} in {directory}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if (report.get("ica_file_sha256") != checksum or
                report.get("participant_id") != person or report.get("group") != group):
            raise ValueError(f"{person}: model checksum/identity mismatch")
        if report.get("channel_names") != list(names):
            raise ValueError(f"{person}: channel order mismatch")
        if not np.isclose(report.get("sampling_rate_hz", np.nan), sfreq):
            raise ValueError(f"{person}: sample rate mismatch")
        ica_details = report.get("ica", {})
        if ica_details.get("hit_iteration_limit_needs_manual_stability_check", True):
            raise ValueError(f"{person}: ICA reached iteration limit; not safe to preview")
        ica = mne.preprocessing.read_ica(model_path, verbose=False)
        if tuple(ica.ch_names) != tuple(names):
            raise ValueError(f"{person}: stored ICA channel order mismatch")
        suggested = report.get("iclabel", {}).get("suggested_exclude_components")
        if not isinstance(suggested, list) or any(type(x) is not int for x in suggested):
            raise ValueError(f"{person}: invalid ICLabel suggestions")
        selected = suggested if preview_map is None else preview_map[person]
        if any(x < 0 or x >= int(ica.n_components_) for x in selected):
            raise ValueError(f"{person}: invalid ICA component index")
        if len(selected) != len(set(selected)):
            raise ValueError(f"{person}: duplicate component index")
        found[person] = {
            "ica": ica, "selected": sorted(selected), "suggested": suggested,
            "sha256": checksum, "ica_method": ica_details.get("method", "unknown"),
            "n_iter": int(ica_details.get("ica_iterations", -1)),
            "n_components": int(ica.n_components_),
            "model_path": str(model_path), "report_path": str(report_path),
        }
    return found


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty QA CSV")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(*, dataset_root: Path, group: str, mode: str, model_root: Path,
        output_root: Path, preview_map_path: Path | None = None,
        window_seconds: float = 3.0) -> Path:
    if mode not in {"before", "preview"}:
        raise ValueError("mode must be 'before' or 'preview'")
    if mode == "before" and preview_map_path is not None:
        raise ValueError("--preview-map can only be used with --mode preview")
    both = load_matched_triads(dataset_root, group)
    decision = both["pddecision"]
    persons = tuple(decision.participant_ids)
    names = tuple(decision.channel_names)
    mapping = read_preview_map(preview_map_path, persons)
    models = (load_models(model_root, group, persons, names, decision.sfreq_hz, mapping)
              if mode == "preview" else {})

    target = output_root / group / mode
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing QA report directory: {target}")

    all_channel_rows = []
    all_trial_rows = []
    analyses = []
    person_reports = []
    for person_index, person in enumerate(persons):
        model = models.get(person)
        meta = {
            "person": person,
            "mode": mode,
            "component_selection": "ICLabel suggested, NOT human approved" if model and mapping is None
                                   else ("explicit QA override, NOT human approved" if model else "no ICA"),
            "ica": ({key: val for key, val in model.items() if key != "ica"} if model else None),
        }
        for task in TASKS:
            triad = both[task]
            source = (triad.eeg_volts[:, person_index].copy() * SCALE_EXTRA)
            source_snapshot = source.copy()
            preview = (clean_task(source, names, triad.sfreq_hz,
                                  model["ica"], exclude=model["selected"])
                       if model else None)
            if not np.array_equal(source, source_snapshot):
                raise RuntimeError(f"{person} {task}: cleaning preview modified input EEG")
            if preview is not None and (preview.shape != source.shape or not np.isfinite(preview).all()):
                raise RuntimeError(f"{person} {task}: preview did not preserve data dimensions")
            report, rows, trial_rows = evaluate_person_task(
                source, preview_volts=preview, channel_names=names,
                trial_ids=triad.trial_ids, sfreq_hz=triad.sfreq_hz,
                participant_id=person, task=task, seconds=window_seconds,
                preview_components=model["selected"] if model else (),
            )
            all_channel_rows.extend(rows)
            all_trial_rows.extend(trial_rows)
            analyses.append((person, task, report, rows, source, preview, triad.sfreq_hz))
            meta[task] = {
                "channels_flagged_for_review": report["channel_flags_for_review_not_diagnoses"],
                "trials_with_any_channel_over_150uv_comparison": report[
                    "n_trials_with_comparison_ptp_gt_150uv_any_channel"],
            }
        person_reports.append(meta)

    # All model, input and analysis checks completed successfully before touching disk.
    target.mkdir(parents=True, exist_ok=False) if not target.exists() else None
    _save_csv(target / "channel_quality.csv", all_channel_rows)
    _save_csv(target / "trial_quality.csv", all_trial_rows)
    for person, task, report, rows, source, preview, sfreq in analyses:
        prefix = target / f"{person}_{task}"
        _save_json(Path(str(prefix) + "_quality.json"), report)
        plot_person_task(
            rows, source_volts=source, preview_volts=preview,
            channel_names=names, sfreq_hz=sfreq, seconds=window_seconds,
            title=f"{group} {person} {task}", output_prefix=prefix,
        )

    import mne
    import scipy
    import matplotlib

    summary = {
        "status": "REVIEW_ONLY_NO_CLEANED_EEG_OR_APPROVAL",
        "dataset": "ds007822", "group": group, "mode": mode,
        "n_people": len(persons), "people": list(persons),
        "n_tasks": len(TASKS), "tasks": list(TASKS),
        "n_channels_per_person": len(names), "channel_names": list(names),
        "n_channel_rows": len(all_channel_rows), "n_trial_rows": len(all_trial_rows),
        "window_seconds": float(window_seconds),
        "scale_convention": "loader's uV->V * extra 1e-6 (author-style reproduction, physical calibration unverified)",
        "channel_flags_are_review_prompts_not_bad_electrode_labels": True,
        "no_trial_person_or_channel_removed": True,
        "no_ica_components_approved_or_persistently_removed": True,
        "no_cleaned_eeg_saved": True,
        "device_sample_synchrony_independently_verified": False,
        "model_root": str(model_root) if models else None,
        "preview_map": str(preview_map_path) if mapping is not None else None,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "mne": mne.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "per_person": person_reports,
    }
    _save_json(target / "group_quality_summary.json", summary)
    print("SUCCESS: read-only, descriptive EEG QA completed.")
    print("Group:", group, "| mode:", mode, "| channel rows:", len(all_channel_rows),
          "| trial rows:", len(all_trial_rows))
    for person in person_reports:
        print("  " + person["person"] + " | " + " | ".join(
            f"{t} flagged channels: {person[t]['channels_flagged_for_review']}" for t in TASKS))
    print("No channel, person, trial, ICA approval, or cleaned EEG derivative modified.")
    print("Saved QA figures/CSV/JSON:", target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--mode", choices=("before", "preview"), default="before")
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--preview-map", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/eeg_quality_assessment"))
    parser.add_argument("--window-seconds", type=float, default=3.0)
    args = parser.parse_args()
    run(dataset_root=args.dataset_root, group=args.group, mode=args.mode,
        model_root=args.model_root, output_root=args.output_root,
        preview_map_path=args.preview_map, window_seconds=args.window_seconds)


if __name__ == "__main__":
    main()

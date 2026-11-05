#!/usr/bin/env python3
"""Read-only, fail-closed summary of ds007822 Picard + ICLabel fit reports.

This script audits ICA files/reports but never opens EEG epochs, writes review
approvals, excludes components, or creates cleaned EEG. Results are exploratory
quality-assurance records, NOT automated component-rejection decisions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

EXPECTED_GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
CLASSES = ("brain", "muscle artifact", "eye blink", "heart beat",
           "line noise", "channel noise", "other")


def _object(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def _finite_probability(value, *, context: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{context}: non-numeric probability")
    num = float(value)
    if not math.isfinite(num) or not 0 <= num <= 1:
        raise ValueError(f"{context}: invalid probability {value}")
    return num


def audit(root: Path, *, groups: tuple[str, ...] = EXPECTED_GROUPS) -> tuple[list[dict], list[dict], dict]:
    """Validate every expected ICA/report/review and return flat report rows."""
    if len(groups) != len(set(groups)) or not groups:
        raise ValueError("Groups must be nonempty and unique")

    participants: list[dict] = []
    components: list[dict] = []
    fit_counts = Counter()
    candidate_labels = Counter()
    for group in groups:
        for person_no in (1, 2, 3):
            person = f"{group}S0{person_no}"
            folder = root / group
            fit_path = folder / f"{person}_ICA_report.json"
            review_path = folder / f"{person}_review.json"
            model_path = folder / f"{person}-ica.fif"
            report = _object(fit_path)
            review = _object(review_path)
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
            if report.get("group") != group or report.get("participant_id") != person:
                raise ValueError(f"{person}: incorrect group/person in report")
            if review.get("participant_id") != person:
                raise ValueError(f"{person}: incorrect review owner")
            if review.get("approved") is not False:
                raise ValueError(f"{person}: review already approved; this audit expects only fit-stage data")
            with model_path.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            if report.get("ica_file_sha256") != sha or review.get("ica_file_sha256") != sha:
                raise ValueError(f"{person}: ICA SHA256 mismatch")
            if report.get("input_decision_trial_count") != 40 or report.get("input_feedback_trial_count") != 40:
                raise ValueError(f"{person}: expected 40 original trials per task")
            if len(report.get("channel_names", [])) != 19:
                raise ValueError(f"{person}: expected 19 channel names")
            ica = report.get("ica", {})
            if ica.get("method") != "picard-extended-infomax" or ica.get("mne_method") != "picard":
                raise ValueError(f"{person}: not expected Picard configuration")
            expected_params = {"ortho": False, "extended": True}
            if ica.get("fit_params") != expected_params:
                raise ValueError(f"{person}: unexpected Picard configuration")
            n_components = ica.get("number_of_ica_components")
            iteration = ica.get("ica_iterations")
            limit = ica.get("max_iter")
            if n_components != 18 or not isinstance(iteration, int) or not isinstance(limit, int):
                raise ValueError(f"{person}: invalid ICA component count or iterations")
            if not 1 <= iteration < limit or ica.get("hit_iteration_limit_needs_manual_stability_check") is not False:
                raise ValueError(f"{person}: convergence not cleared")
            fit = report.get("fit", {})
            n_total = fit.get("fit_segments_total")
            n_in = fit.get("fit_segments_included")
            n_rej = fit.get("fit_segments_rejected_gross_ptp")
            if not all(isinstance(v, int) for v in (n_total, n_in, n_rej)):
                raise ValueError(f"{person}: invalid fitting segment counts")
            if n_total != 80 or n_in < 20 or n_rej < 0 or n_in + n_rej != n_total:
                raise ValueError(f"{person}: inconsistent fitting segment counts")

            labels = report.get("iclabel", {})
            threshold = labels.get("threshold")
            if not isinstance(threshold, (float, int)) or abs(threshold - 0.8) > 1e-9:
                raise ValueError(f"{person}: unexpected ICLabel threshold")
            if labels.get("suggestions_automatically_applied") is not False:
                raise ValueError(f"{person}: exclusions were automatically applied")
            raw_entries = labels.get("components")
            if not isinstance(raw_entries, list) or len(raw_entries) != n_components:
                raise ValueError(f"{person}: unexpected ICLabel component rows")
            suggested = labels.get("suggested_exclude_components")
            if (not isinstance(suggested, list)
                or any(type(i) is not int or not 0 <= i < n_components for i in suggested)
                or len(set(suggested)) != len(suggested)):
                raise ValueError(f"{person}: invalid suggested component indices")
            if review.get("exclude_components") != suggested:
                raise ValueError(f"{person}: initial review suggestions differ from fit report")
            suggested_set = set(suggested)
            seen = set()
            person_component_rows = []
            for item in raw_entries:
                ic = item.get("component")
                if type(ic) is not int or ic not in range(n_components) or ic in seen:
                    raise ValueError(f"{person}: duplicate/invalid component index")
                seen.add(ic)
                probs = item.get("class_probabilities")
                if not isinstance(probs, dict) or set(probs) != set(CLASSES):
                    raise ValueError(f"{person} IC{ic}: missing probability classes")
                p = {cls: _finite_probability(probs[cls], context=f"{person} IC{ic} {cls}") for cls in CLASSES}
                if abs(sum(p.values()) - 1) > 0.02:
                    raise ValueError(f"{person} IC{ic}: probability values do not sum to one")
                predicted = max(CLASSES, key=lambda cls: p[cls])
                if item.get("predicted_label") != predicted:
                    raise ValueError(f"{person} IC{ic}: inconsistent predicted class")
                is_candidate = max(p["eye blink"], p["muscle artifact"]) >= 0.8
                if bool(item.get("suggested_exclusion")) != is_candidate or is_candidate != (ic in suggested_set):
                    raise ValueError(f"{person} IC{ic}: inconsistent suggested exclusion")
                row = {"group": group, "person": person, "component": ic,
                       "candidate_for_review": int(is_candidate),
                       "predicted_label": predicted,
                       "p_eye": p["eye blink"], "p_muscle": p["muscle artifact"],
                       "p_brain": p["brain"], "p_channel_noise": p["channel noise"],
                       "p_other": p["other"]}
                person_component_rows.append(row)
                if is_candidate:
                    candidate_labels[predicted] += 1
            components.extend(person_component_rows)
            fit_counts[group] += 1
            participants.append({
                "group": group, "person": person, "n_components": n_components,
                "iteration": iteration, "iteration_limit": limit,
                "fit_segments_used": n_in, "fit_segments_rejected": n_rej,
                "n_candidates": len(suggested),
                "n_eye_candidates": sum(c["candidate_for_review"] and c["predicted_label"] == "eye blink" for c in person_component_rows),
                "n_muscle_candidates": sum(c["candidate_for_review"] and c["predicted_label"] == "muscle artifact" for c in person_component_rows),
                "review_priority": "inspect_first" if len(suggested) >= 5 else "standard_review",
                "approved": False,
                "ica_model_sha256": sha,
            })
    overview = {
        "status": "FIT_STAGE_QA_ONLY_NO_COMPONENT_REMOVAL",
        "groups": list(groups),
        "n_groups": len(groups),
        "n_participants": len(participants),
        "n_components": len(components),
        "n_candidate_components": sum(row["candidate_for_review"] for row in components),
        "candidate_predicted_classes": dict(sorted(candidate_labels.items())),
        "n_participants_with_five_or_more_candidates": sum(p["n_candidates"] >= 5 for p in participants),
        "n_models_before_iteration_limit": sum(p["iteration"] < p["iteration_limit"] for p in participants),
        "methodological_limits": [
            "Component proposals are NOT approved exclusions.",
            "Convergence and ICLabel confidence do not validate artifact separation.",
            "Bad-channel decisions, physical calibration and EEG sample synchronization remain unverified.",
            "Do not select component exclusions to maximize PLV group differences.",
        ],
    }
    return participants, components, overview


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preprocessing_ica_picard/aggregate_fit"))
    args = parser.parse_args()
    participants, components, overview = audit(args.model_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _csv(args.output_dir / "participants.csv", participants)
    _csv(args.output_dir / "components.csv", components)
    _csv(args.output_dir / "review_candidates.csv", [r for r in components if r["candidate_for_review"]])
    (args.output_dir / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUCCESS: read-only Picard / ICLabel audit completed.")
    print(f"Groups: {overview['n_groups']} | participants: {overview['n_participants']}")
    print(f"Total components: {overview['n_components']} | review candidates: {overview['n_candidate_components']}")
    print("Candidate classes:", overview["candidate_predicted_classes"])
    print("Participants with 5+ candidates:")
    for person in participants:
        if person["n_candidates"] >= 5:
            print(f"  {person['person']}: {person['n_candidates']} candidate ICs | {person['iteration']} iterations")
    print("No EEG processed, no ICA component excluded, and no review approvals modified.")
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()

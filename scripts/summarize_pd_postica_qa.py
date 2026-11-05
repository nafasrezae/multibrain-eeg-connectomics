#!/usr/bin/env python3
"""Fail-closed, read-only summary of 11 triadic, unapproved ICA QA previews.

Input is QA from scripts/assess_pd_eeg_quality.py --mode preview, with
--preview-map omitted; compare to before-mode outputs and fit-stage ICA files.
This program does NOT select, reject, approve or apply ICA components.
Numerical thresholds define a HUMAN REVIEW QUEUE, not neural-signal damage.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

GROUPS = tuple(f"G{i:02d}" for i in range(1, 12))
TASKS = ("pddecision", "pdfeedback")
BANDS = ("theta", "alpha", "beta")


def _json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected JSON object")
    return obj


def _csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty CSV")
    return rows


def _float(row: dict, key: str, *, nonnegative: bool = True) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric {key} in {row!r}") from exc
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"Invalid numeric {key}: {value}")
    return value


def _int(row: dict, key: str, *, minimum: int = 0) -> int:
    try:
        value = int(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer {key} in {row!r}") from exc
    if value < minimum or str(value) != str(row[key]):
        raise ValueError(f"Invalid integer {key}: {value}")
    return value


def _summary(meta: dict, group: str, mode: str, people: list[str]) -> None:
    expected = {
        "status": "REVIEW_ONLY_NO_CLEANED_EEG_OR_APPROVAL",
        "dataset": "ds007822", "group": group, "mode": mode,
        "n_people": 3, "n_tasks": 2, "n_channels_per_person": 19,
        "n_channel_rows": 114, "n_trial_rows": 240,
        "no_trial_person_or_channel_removed": True,
        "no_ica_components_approved_or_persistently_removed": True,
        "no_cleaned_eeg_saved": True,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{group}/{mode}: unexpected {key}: {meta.get(key)!r}")
    if meta.get("people") != people or meta.get("tasks") != list(TASKS):
        raise ValueError(f"{group}/{mode}: participant/task ordering mismatch")
    names = meta.get("channel_names")
    if not isinstance(names, list) or len(names) != 19 or len(set(names)) != 19:
        raise ValueError(f"{group}/{mode}: unexpected channels")
    if not math.isclose(float(meta.get("window_seconds", -1)), 3.0, abs_tol=1e-9):
        raise ValueError(f"{group}/{mode}: expected matched 3-second windows")
    if mode == "preview" and meta.get("preview_map") is not None:
        raise ValueError(f"{group}: only unmodified ICLabel-suggested previews supported")
    if mode == "before" and meta.get("model_root") is not None:
        raise ValueError(f"{group}: before mode should have no ICA model")


def _index_channels(rows: list[dict], group: str, names: list[str], people: list[str]) -> dict:
    keys = [(r["person"], r["task"], r["channel"]) for r in rows]
    expected = {(p, t, ch) for p in people for t in TASKS for ch in names}
    if len(keys) != 114 or len(set(keys)) != 114 or set(keys) != expected:
        raise ValueError(f"{group}: duplicate/missing channel rows")
    return dict(zip(keys, rows))


def _trial_index(rows: list[dict], group: str, people: list[str]) -> dict:
    trial_ids: dict[tuple[str, str], set[int]] = {}
    for p in people:
        for task in TASKS:
            sub = [r for r in rows if r["person"] == p and r["task"] == task]
            ids = [_int(r, "trial_id", minimum=1) for r in sub]
            if len(ids) != 40 or len(set(ids)) != 40:
                raise ValueError(f"{group}/{p}/{task}: expected 40 distinct trial IDs")
            for row in sub:
                nc = _int(row, "n_channels_gt_150uv_comparison")
                if nc > 19:
                    raise ValueError(f"{group}/{p}/{task}: too many flagged channels")
            trial_ids[(p, task)] = set(ids)
    if len(rows) != 240 or len(set(map(tuple, ((r['person'], r['task'], r['trial_id']) for r in rows)))) != 240:
        raise ValueError(f"{group}: duplicate/missing trial rows")
    if len(set(map(frozenset, trial_ids.values()))) != 1:
        raise ValueError(f"{group}: trial IDs not aligned across people/tasks")
    return trial_ids


def _fits(model_root: Path, group: str, people: list[str], meta: dict) -> dict[str, dict]:
    if not isinstance(meta.get("model_root"), str) or Path(meta["model_root"]).resolve() != model_root.resolve():
        raise ValueError(f"{group}: QA model provenance does not match --model-root")
    pm = meta.get("per_person")
    if not isinstance(pm, list) or len(pm) != 3 or [x.get("person") for x in pm] != people:
        raise ValueError(f"{group}: missing QA ICA metadata")
    result = {}
    for person, item in zip(people, pm):
        model = model_root / group / f"{person}-ica.fif"
        fit = _json(model_root / group / f"{person}_ICA_report.json")
        review = _json(model_root / group / f"{person}_review.json")
        if not model.is_file():
            raise FileNotFoundError(model)
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if (fit.get("ica_file_sha256") != digest or review.get("ica_file_sha256") != digest
                or review.get("approved") is not False or review.get("participant_id") != person
                or fit.get("participant_id") != person or fit.get("group") != group):
            raise ValueError(f"{person}: ICA SHA/review/identity mismatch")
        details = fit.get("ica", {})
        if (details.get("method") != "picard-extended-infomax" or details.get("mne_method") != "picard"
                or details.get("hit_iteration_limit_needs_manual_stability_check") is not False):
            raise ValueError(f"{person}: unexpected ICA method or nonconvergence")
        suggestions = fit.get("iclabel", {}).get("suggested_exclude_components")
        if (not isinstance(suggestions, list) or any(type(x) is not int or not 0 <= x < 18 for x in suggestions)
                or len(suggestions) != len(set(suggestions)) or review.get("exclude_components") != suggestions):
            raise ValueError(f"{person}: invalid fit/review suggested IC list")
        qa_ica = item.get("ica")
        if (not isinstance(qa_ica, dict) or qa_ica.get("sha256") != digest
                or qa_ica.get("selected") != sorted(suggestions)
                or sorted(qa_ica.get("suggested", [])) != sorted(suggestions)
                or qa_ica.get("n_components") != 18):
            raise ValueError(f"{person}: QA preview used unexpected component set")
        if item.get("component_selection") != "ICLabel suggested, NOT human approved":
            raise ValueError(f"{person}: QA preview selection provenance changed")
        result[person] = {"n_candidates": len(suggestions), "candidate_ids": ";".join(map(str, suggestions))}
    return result


def analyze(preview_root: Path, before_root: Path, model_root: Path, *, groups: tuple[str, ...] = GROUPS):
    """Validate all expected reports before returning review-only output rows."""
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Expected nonempty unique groups")
    person_tasks = []
    person_rows = []
    group_tasks = []
    for group in groups:
        people = [f"{group}S0{i}" for i in range(1, 4)]
        preview = preview_root / group / "preview"
        before = before_root / group / "before"
        pmeta = _json(preview / "group_quality_summary.json")
        bmeta = _json(before / "group_quality_summary.json")
        _summary(pmeta, group, "preview", people)
        _summary(bmeta, group, "before", people)
        if pmeta.get("channel_names") != bmeta.get("channel_names"):
            raise ValueError(f"{group}: channel order differs between before and preview")
        if pmeta.get("scale_convention") != bmeta.get("scale_convention"):
            raise ValueError(f"{group}: amplitude scale convention mismatch")
        model_info = _fits(model_root, group, people, pmeta)
        channel_req = {"person", "task", "channel", "power_ratio_theta", "power_ratio_alpha", "power_ratio_beta",
                       "channel_health_flags_for_review", "ica_effect_flags_for_review",
                       "median_ptp_as_loaded_uv", "median_ptp_average_ref_uv"}
        for band in BANDS:
            channel_req.add(f"median_power_before_{band}_v2")
            channel_req.add(f"median_power_comparison_{band}_v2")
        pch = _index_channels(_csv(preview / "channel_quality.csv", channel_req), group,
                              pmeta["channel_names"], people)
        bch = _index_channels(_csv(before / "channel_quality.csv", channel_req), group,
                              bmeta["channel_names"], people)
        trial_req = {"person", "task", "trial_id", "n_channels_gt_150uv_comparison"}
        ptids = _trial_index(_csv(preview / "trial_quality.csv", trial_req), group, people)
        btids = _trial_index(_csv(before / "trial_quality.csv", trial_req), group, people)
        if ptids != btids:
            raise ValueError(f"{group}: before/preview trial IDs mismatch")
        for person in people:
            pt = []
            for task in TASKS:
                ratios = {band: [] for band in BANDS}
                band_flags = 0
                ocular = []
                for channel in pmeta["channel_names"]:
                    key = (person, task, channel)
                    pr, br = pch[key], bch[key]
                    for name in ("median_ptp_as_loaded_uv", "median_ptp_average_ref_uv"):
                        if not math.isclose(_float(pr, name), _float(br, name), rel_tol=1e-8, abs_tol=1e-10):
                            raise ValueError(f"{group}/{key}: before/preview source amplitude mismatch")
                    if br["ica_effect_flags_for_review"].strip():
                        raise ValueError(f"{group}/{key}: before mode unexpectedly contains ICA flags")
                    for band in BANDS:
                        bp = f"median_power_before_{band}_v2"
                        ap = f"median_power_comparison_{band}_v2"
                        p_before = _float(pr, bp)
                        b_before = _float(br, bp)
                        if not math.isclose(p_before, b_before, rel_tol=1e-7, abs_tol=0):
                            raise ValueError(f"{group}/{key}: before/preview spectral baseline mismatch")
                        comparison = _float(pr, ap)
                        ratio = _float(pr, f"power_ratio_{band}")
                        expected_ratio = comparison / max(p_before, sys.float_info.min)
                        if not math.isclose(ratio, expected_ratio, rel_tol=1e-6, abs_tol=1e-10):
                            raise ValueError(f"{group}/{key}/{band}: stored power ratio is inconsistent")
                        ratios[band].append(ratio)
                    if pr["ica_effect_flags_for_review"].strip():
                        band_flags += 1
                    if channel in ("Fp1", "Fp2", "F7", "F8"):
                        ocular.append(pr)
                med = {band: statistics.median(values) for band, values in ratios.items()}
                result = {
                    "group": group, "person": person, "task": task,
                    "candidate_ics": model_info[person]["candidate_ids"],
                    "n_candidate_ics": model_info[person]["n_candidates"],
                    "n_channels_with_ica_effect_warning": band_flags,
                    "n_channels_theta_ratio_lt_0_5": sum(x < 0.5 for x in ratios["theta"]),
                    "n_channels_alpha_ratio_lt_0_5": sum(x < 0.5 for x in ratios["alpha"]),
                    "n_channels_beta_ratio_lt_0_5": sum(x < 0.5 for x in ratios["beta"]),
                    "median_theta_power_ratio": med["theta"],
                    "median_alpha_power_ratio": med["alpha"],
                    "median_beta_power_ratio": med["beta"],
                    "n_eyes_channels": len(ocular),
                    "preview_only_not_approved": True,
                }
                person_tasks.append(result)
                pt.append(result)
            reasons = []
            for task_row in pt:
                if task_row["median_theta_power_ratio"] < 0.2:
                    reasons.append(f"{task_row['task']}:theta_median_below_0.2")
                if task_row["median_alpha_power_ratio"] < 0.5:
                    reasons.append(f"{task_row['task']}:alpha_median_below_0.5")
                if task_row["median_beta_power_ratio"] < 0.5 or task_row["median_beta_power_ratio"] > 2:
                    reasons.append(f"{task_row['task']}:beta_median_outside_0.5_to_2")
            if model_info[person]["n_candidates"] >= 5:
                reasons.append("five_or_more_candidate_ics")
            if reasons:
                level = "A_review_first"
            elif any(r["median_theta_power_ratio"] < 0.5 or r["median_alpha_power_ratio"] < 0.75
                     or r["median_beta_power_ratio"] < 0.75 or r["median_beta_power_ratio"] > 1.5
                     or r["n_channels_with_ica_effect_warning"] >= 10 for r in pt):
                level = "B_review_next"
            else:
                level = "C_routine_review"
            person_rows.append({
                "group": group, "person": person, "review_tier": level,
                "review_reasons_heuristic_only": ";".join(reasons),
                "n_candidate_ics": model_info[person]["n_candidates"],
                "candidate_ics": model_info[person]["candidate_ids"],
                "decision_median_theta_ratio": pt[0]["median_theta_power_ratio"],
                "feedback_median_theta_ratio": pt[1]["median_theta_power_ratio"],
                "decision_median_alpha_ratio": pt[0]["median_alpha_power_ratio"],
                "feedback_median_alpha_ratio": pt[1]["median_alpha_power_ratio"],
                "decision_median_beta_ratio": pt[0]["median_beta_power_ratio"],
                "feedback_median_beta_ratio": pt[1]["median_beta_power_ratio"],
                "decision_ica_warn_channels": pt[0]["n_channels_with_ica_effect_warning"],
                "feedback_ica_warn_channels": pt[1]["n_channels_with_ica_effect_warning"],
            })
        for task in TASKS:
            sub = [r for r in person_tasks if r["group"] == group and r["task"] == task]
            group_tasks.append({"group": group, "task": task,
                                **{f"median_of_three_persons_{band}_ratio": statistics.median(
                                    [r[f"median_{band}_power_ratio"] for r in sub]) for band in BANDS}})

    rank = {"A_review_first": 0, "B_review_next": 1, "C_routine_review": 2}
    person_rows.sort(key=lambda r: (rank[r["review_tier"]], -r["n_candidate_ics"], r["person"]))
    counter = Counter(r["review_tier"] for r in person_rows)
    overview = {
        "status": "DESCRIPTIVE_UNAPPROVED_ICA_PREVIEW_REVIEW_ONLY",
        "groups": list(groups), "n_groups": len(groups), "n_participants": len(person_rows),
        "n_person_task_rows": len(person_tasks), "n_group_task_rows": len(group_tasks),
        "n_channel_rows_validated": 114 * len(groups),
        "n_trial_rows_validated": 240 * len(groups),
        "n_ica_candidates_not_removed": sum(row["n_candidate_ics"] for row in person_rows),
        "review_tiers_heuristic_only": dict(sorted(counter.items())),
        "band_ratios_summary_over_person_tasks_descriptive_only": {
            band: {"median": statistics.median([r[f"median_{band}_power_ratio"] for r in person_tasks]),
                   "minimum": min(r[f"median_{band}_power_ratio"] for r in person_tasks),
                   "maximum": max(r[f"median_{band}_power_ratio"] for r in person_tasks)}
            for band in BANDS
        },
        "limitations": [
            "The 85 ICLabel suggestions are not human-approved component exclusions.",
            "Tiers A/B/C are deterministic review priorities, not diagnoses or pass/fail criteria.",
            "Band-power reduction/increase alone does not establish neural-signal damage or artifact removal.",
            "Spectra are Welch descriptive estimates on central 3-second epoch windows.",
            "Across-person summaries are descriptive: participants are nested within 11 independent triads.",
            "Original EEG absolute physical calibration and inter-device sample synchronization remain unverified.",
            "No ICA/EEG files, approved reviews, trials or channels were changed.",
        ],
    }
    return overview, person_rows, person_tasks, group_tasks


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-root", type=Path, default=Path("outputs/eeg_quality_assessment/picard_all_suggested"))
    parser.add_argument("--before-root", type=Path, default=Path("outputs/eeg_quality_assessment/before_ica"))
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eeg_quality_assessment/aggregate_postica_preview"))
    parser.add_argument("--groups", nargs="+", default=list(GROUPS))
    args = parser.parse_args()
    overview, persons, tasks, group_tasks = analyze(
        args.preview_root, args.before_root, args.model_root, groups=tuple(args.groups)
    )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "participant_review_queue.csv", persons)
    _write_csv(args.output_dir / "person_task_power_ratios.csv", tasks)
    _write_csv(args.output_dir / "group_task_power_ratios.csv", group_tasks)
    (args.output_dir / "overview.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("SUCCESS: all unapproved ICA previews audited; no EEG/models modified.")
    print("Groups:", overview["n_groups"], "| participants:", overview["n_participants"],
          "| person-task rows:", overview["n_person_task_rows"])
    print("ICLabel candidates (NOT removed):", overview["n_ica_candidates_not_removed"])
    print("Heuristic review priority:", overview["review_tiers_heuristic_only"])
    for band, stats in overview["band_ratios_summary_over_person_tasks_descriptive_only"].items():
        print(f"  {band}: median post/pre power ratio={stats['median']:.3f}, "
              f"range=[{stats['minimum']:.3f}, {stats['maximum']:.3f}]")
    print("Top review candidates:")
    for item in persons[:10]:
        print(f"  {item['person']}: {item['review_tier']} | "
              f"IC candidates={item['n_candidate_ics']} | "
              f"theta ratios={item['decision_median_theta_ratio']:.3f}/"
              f"{item['feedback_median_theta_ratio']:.3f}")
    print("No approvals, channel/trial/person exclusions or cleaned EEG derivatives created.")
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()

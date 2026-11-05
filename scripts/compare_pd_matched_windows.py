#!/usr/bin/env python3
"""Exploratory matched-trial, equal-duration PD EEG PLV sensitivity analysis.

Reuses the existing baseline's PLV, channel selection, quality screening,
and within-choice-pattern trial-shuffle control. Does not modify EEG data.

The two windows match in *duration*, but do not have independently
verified matching event-zero conventions. No causal/inferential conclusion.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import (
    TriadEpochs, load_triad,
)
from multibrain_eeg_connectomics.preprocessing.quality_control import screen_epochs
from run_plv_baseline import (
    AUTHOR_STYLE_EXTRA_SCALE,
    BANDS,
    FRONTAL_EXCLUDED,
    compute_baseline,
)


def prepare_matched_epochs(
    decision: TriadEpochs,
    feedback: TriadEpochs,
    *,
    window_seconds: float = 3.0,
    channel_set: str = "nonfrontal",
    qc_mode: str = "clean",
) -> tuple[TriadEpochs, TriadEpochs, dict]:
    """Centrally crop decision; use feedback from its stored start.

    Trials must pass screening in BOTH three-second windows if qc_mode=clean.
    There is no EEG artifact cleaning; this is data-informed screening only.
    """
    if decision.participant_ids != feedback.participant_ids:
        raise ValueError("Participant IDs differ between tasks")
    if decision.trial_ids != feedback.trial_ids:
        raise ValueError("Trial IDs differ between tasks")
    if decision.channel_names != feedback.channel_names:
        raise ValueError("EEG channel order differs between tasks")
    if decision.choice_patterns != feedback.choice_patterns or not np.array_equal(
        decision.choices, feedback.choices
    ):
        raise ValueError("Behavior labels differ between tasks")
    if not np.isclose(decision.sfreq_hz, feedback.sfreq_hz, rtol=0, atol=1e-10):
        raise ValueError("Sampling rates differ")
    if channel_set not in ("nonfrontal", "all"):
        raise ValueError("channel_set must be nonfrontal or all")
    if qc_mode not in ("clean", "all"):
        raise ValueError("qc_mode must be clean or all")
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")

    sfreq = float(decision.sfreq_hz)
    samples_f = window_seconds * sfreq
    samples = int(round(samples_f))
    if samples < 10 or not np.isclose(samples, samples_f, atol=1e-8, rtol=0):
        raise ValueError("Window must contain at least 10 integer samples")
    n_decision = decision.eeg_volts.shape[-1]
    n_feedback = feedback.eeg_volts.shape[-1]
    if samples > min(n_decision, n_feedback):
        raise ValueError("Window exceeds available EEG samples")
    if decision.eeg_volts.shape[:3] != feedback.eeg_volts.shape[:3]:
        raise ValueError("EEG trial/brain/channel dimensions differ")

    start_d = (n_decision - samples) // 2
    start_f = 0
    cropped_d = decision.eeg_volts[..., start_d:start_d + samples]
    cropped_f = feedback.eeg_volts[..., start_f:start_f + samples]

    names = tuple(str(name).strip().upper() for name in decision.channel_names)
    selected = np.array([
        i for i, name in enumerate(names)
        if channel_set == "all" or name not in FRONTAL_EXCLUDED
    ], dtype=int)
    if len(selected) < 2:
        raise ValueError("Too few selected channels")

    good_d = ~screen_epochs(
        cropped_d * AUTHOR_STYLE_EXTRA_SCALE
    ).flagged_mask[:, :, selected].any(axis=(1, 2))
    good_f = ~screen_epochs(
        cropped_f * AUTHOR_STYLE_EXTRA_SCALE
    ).flagged_mask[:, :, selected].any(axis=(1, 2))
    good_both = good_d & good_f if qc_mode == "clean" else np.ones_like(good_d)
    retained = np.flatnonzero(good_both)
    if len(retained) < 3:
        raise ValueError(f"Only {len(retained)} matched trials pass screening")

    def sliced(original: TriadEpochs, cropped: np.ndarray, start: int) -> TriadEpochs:
        return replace(
            original,
            eeg_volts=cropped[retained].copy(),
            times_s=original.times_s[start:start + samples].copy(),
            trial_ids=tuple(original.trial_ids[int(i)] for i in retained),
            choices=original.choices[retained].copy(),
            choice_patterns=tuple(original.choice_patterns[int(i)] for i in retained),
        )

    result_d = sliced(decision, cropped_d, start_d)
    result_f = sliced(feedback, cropped_f, start_f)
    audit = {
        "analysis": "EXPLORATORY_MATCHED_TRIAL_EQUAL_DURATION_ONLY",
        "participants": list(decision.participant_ids),
        "window_samples": samples,
        "window_duration_seconds": samples / sfreq,
        "decision_sample_slice_half_open": [start_d, start_d + samples],
        "feedback_sample_slice_half_open": [start_f, start_f + samples],
        "decision_stored_time_range_s": [
            float(result_d.times_s[0]), float(result_d.times_s[-1])
        ],
        "feedback_stored_time_range_s": [
            float(result_f.times_s[0]), float(result_f.times_s[-1])
        ],
        "channel_set": channel_set,
        "qc_mode": qc_mode,
        "decision_qc_pass_count": int(good_d.sum()),
        "feedback_qc_pass_count": int(good_f.sum()),
        "matched_trial_count": len(retained),
        "matched_trial_ids": [int(decision.trial_ids[i]) for i in retained],
        "predefined_trial_filtering": False,
        "event_zero_independently_verified": False,
        "sample_level_synchronization_independently_verified": False,
        "physical_amplitude_calibration_independently_verified": False,
        "important_limitation": (
            "Equal-duration windows do not establish equivalent temporal "
            "alignment to cognitive events. All channel/QC choices are exploratory."
        ),
    }
    return result_d, result_f, audit


def analyze_pair(
    decision: TriadEpochs,
    feedback: TriadEpochs,
    *,
    band: str = "alpha",
    channel_set: str = "nonfrontal",
    qc_mode: str = "clean",
    window_seconds: float = 3.0,
    shuffles: int = 20,
    seed: int = 2026,
) -> dict:
    if band not in BANDS:
        raise ValueError(f"Unknown frequency band: {band}")
    if shuffles < 0:
        raise ValueError("shuffles must be nonnegative")

    d, f, audit = prepare_matched_epochs(
        decision,
        feedback,
        window_seconds=window_seconds,
        channel_set=channel_set,
        qc_mode=qc_mode,
    )
    results = {}
    for task, triad in (("pddecision", d), ("pdfeedback", f)):
        # Both tasks have identical trial IDs and duration; qc_mode=all here
        # because the COMMON screening mask was already applied above.
        summary, full, supra, intra, inter, null = compute_baseline(
            triad,
            band_name=band,
            channel_set=channel_set,
            qc_mode="all",
            n_shuffles=shuffles,
            seed=seed,
        )
        if full.shape[0] != audit["matched_trial_count"]:
            raise RuntimeError("Baseline changed the agreed trial set")
        control = summary["partner_shuffle"]
        results[task] = {
            "observed_mean_intra_per_brain": summary["observed_mean_intra_by_brain"],
            "observed_mean_inter_per_pair": summary["observed_mean_inter_by_brain_pair"],
            "shuffle_eligible_trial_count": control["n_eligible_trials"],
            "shuffle_eligible_trial_ids": control["eligible_trial_ids"],
            "shuffle_count": control["permutations"],
            "matched_observed_mean_inter_per_pair": control["matched_observed_mean_inter"],
            "shuffle_null_mean_inter_per_pair": control["null_mean_inter"],
            "observed_minus_shuffle_per_pair": control["descriptive_observed_minus_null"],
            "plv_shape": list(full.shape),
            "supra_shape": list(supra.shape),
        }
    d_eligible = results["pddecision"]["shuffle_eligible_trial_ids"]
    f_eligible = results["pdfeedback"]["shuffle_eligible_trial_ids"]
    if d_eligible != f_eligible:
        raise RuntimeError("Control-eligible trial IDs differ between tasks")

    def mean_delta(task: str) -> float | None:
        values = results[task]["observed_minus_shuffle_per_pair"]
        return None if values is None else float(np.mean(values))

    d_delta = mean_delta("pddecision")
    f_delta = mean_delta("pdfeedback")
    return {
        "status": "DESCRIPTIVE_SENSITIVITY_ONLY_NOT_INFERENCE",
        "group": decision.participant_ids[0][:3],
        "band": band,
        "seed": seed,
        "audit": audit,
        "results": results,
        "mean_delta_across_three_pairs": {
            "pddecision": d_delta,
            "pdfeedback": f_delta,
            "feedback_minus_decision": (
                f_delta - d_delta if d_delta is not None and f_delta is not None
                else None
            ),
        },
        "limitations": [
            "Brain pairs and trials are nested, not independent replicates.",
            "Choice-matched shuffling has limited unique assignments.",
            "Windows are equal-length but not validated as event-time-equivalent.",
            "Post hoc channel/QC selection and extra 1e-6 factor are provisional.",
            "EEG source synchronization is not independently proven.",
            "This result does not establish neural coupling, causality or significance.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--group", default="G01")
    parser.add_argument("--band", choices=tuple(BANDS), default="alpha")
    parser.add_argument("--channel-set", choices=("nonfrontal", "all"), default="nonfrontal")
    parser.add_argument("--qc-mode", choices=("clean", "all"), default="clean")
    parser.add_argument("--window-seconds", type=float, default=3.0)
    parser.add_argument("--shuffles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/plv_exploratory/matched_windows"))
    args = parser.parse_args()

    d = load_triad(args.dataset_root, group=args.group, task="pddecision")
    f = load_triad(args.dataset_root, group=args.group, task="pdfeedback")
    report = analyze_pair(
        d, f, band=args.band, channel_set=args.channel_set,
        qc_mode=args.qc_mode, window_seconds=args.window_seconds,
        shuffles=args.shuffles, seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = (f"{args.group}_{args.band}_{args.channel_set}_{args.qc_mode}_"
                f"matched{args.window_seconds:g}s.json")
    path = args.output_dir / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit = report["audit"]
    print("SUCCESS: equal-duration, matched-trial PLV sensitivity analysis completed.")
    print("Group/band:", args.group, args.band)
    print("Window duration:", audit["window_duration_seconds"], "seconds")
    print("Decision sample slice:", audit["decision_sample_slice_half_open"])
    print("Feedback sample slice:", audit["feedback_sample_slice_half_open"])
    print("Matched trials:", audit["matched_trial_count"])
    print("Matched trial IDs:", audit["matched_trial_ids"])
    for task in ("pddecision", "pdfeedback"):
        item = report["results"][task]
        print("\n" + task)
        print("  Observed inter PLV:", np.round(item["observed_mean_inter_per_pair"], 5))
        print("  Null-eligible trials:", item["shuffle_eligible_trial_count"])
        print("  Observed-minus-null:", item["observed_minus_shuffle_per_pair"])
    print("\nFeedback minus decision (control-adjusted, descriptive):",
          report["mean_delta_across_three_pairs"]["feedback_minus_decision"])
    print("Sample-level synchronization verified: NO")
    print("Equal-length windows are NOT event-time-matched windows.")
    print("Saved:", path)


if __name__ == "__main__":
    main()

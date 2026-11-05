#!/usr/bin/env python3
"""Read-only G01S02 matched-trial, matched-window ICA exclusion comparison.

Previews five combinations including no rejection. Reports and figures are NOT
approval, calibrated voltage validation, or evidence of neural power loss.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mne
from scipy.signal import welch

from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import SCALE_EXTRA, clean_task

GROUP = "G01"
PERSON = "G01S02"
TASKS = ("pddecision", "pdfeedback")
CHANNELS = ("Fp1", "Fp2", "C3", "Pz", "O1")
# These are deliberately fixed, unapproved G01S02 diagnostic scenarios.
SCENARIOS = (
    ("baseline_avg_ref", ()),
    ("exclude_000", (0,)),
    ("exclude_000_001", (0, 1)),
    ("exclude_000_005", (0, 5)),
    ("exclude_000_001_005", (0, 1, 5)),
)
BANDS = (("theta", 4.0, 7.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def central_crop(x: np.ndarray, sfreq: float) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite [trials, channels, samples] EEG")
    n = int(round(3.0 * sfreq))
    if n < 2 or x.shape[-1] < n:
        raise ValueError("Epoch too short for matched 3-second crop")
    left = (x.shape[-1] - n) // 2
    return x[..., left:left+n].copy()


def choose_trials(avg_ref_decision: np.ndarray, sfreq: float, ch: int) -> dict[str, int]:
    """Select once from *baseline*; never re-select after each ICA removal."""
    crop = central_crop(avg_ref_decision, sfreq)
    ptp = np.ptp(crop[:, ch, :], axis=-1)
    if len(ptp) < 2:
        raise ValueError("Need at least two trials for diagnostic selection")
    order = np.argsort(ptp, kind="stable")
    return {"largest_baseline_fp1_ptp": int(order[-1]),
            "median_baseline_fp1_ptp": int(order[(len(order)-1)//2])}


def psd_and_power(x: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Mean single-epoch Welch PSD per channel, then integrated band power."""
    z = central_crop(x, sfreq)
    freq, pxx = welch(z, fs=sfreq, axis=-1, nperseg=min(z.shape[-1], int(2*sfreq)))
    mean_psd = pxx.mean(axis=0)  # [channel, freq], no artificial joining of epochs
    powers = {}
    for band, lo, hi in BANDS:
        mask = (freq >= lo) & (freq <= hi)
        if mask.sum() < 2:
            raise ValueError(f"Insufficient frequencies in {band}")
        powers[band] = np.trapezoid(mean_psd[:, mask], freq[mask], axis=-1)
    return freq, mean_psd, powers


def check_provenance(model_file: Path, report: dict, review: dict, ica,
                     decision, feedback, person: str) -> str:
    digest = _sha256(model_file)
    names = list(decision.channel_names)
    if (report.get("participant_id") != person or report.get("group") != GROUP or
        report.get("ica_file_sha256") != digest or review.get("ica_file_sha256") != digest or
        review.get("participant_id") != person or review.get("approved") is not False):
        raise ValueError("ICA/review identity, hash or unapproved status mismatch")
    if (report.get("channel_names") != names or list(ica.ch_names) != names or
        not np.isclose(report.get("sampling_rate_hz", -1), decision.sfreq_hz) or
        not np.isclose(feedback.sfreq_hz, decision.sfreq_hz)):
        raise ValueError("Channel order or sampling rate mismatch")
    if (report.get("input_decision_trial_count") != len(decision.trial_ids) or
        report.get("input_feedback_trial_count") != len(feedback.trial_ids) or
        tuple(decision.trial_ids) != tuple(feedback.trial_ids) or
        tuple(decision.participant_ids) != tuple(feedback.participant_ids) or
        tuple(decision.channel_names) != tuple(feedback.channel_names)):
        raise ValueError("Trial/person/channel alignment mismatch")
    info = report.get("ica", {})
    if (info.get("mne_method") != "picard" or
        info.get("hit_iteration_limit_needs_manual_stability_check") is not False or
        int(ica.n_components_) != 18):
        raise ValueError("Unexpected ICA method, rank, or stopping status")
    suggested = report.get("iclabel", {}).get("suggested_exclude_components")
    if sorted(suggested or []) != [0, 1, 5]:
        raise ValueError("G01S02 candidate IDs differ from the documented comparison")
    fit = report.get("fit", {})
    if (fit.get("fitting_window_samples") != int(round(3*decision.sfreq_hz)) or
        fit.get("fit_band_hz") != [1.0, 100.0]):
        raise ValueError("Fit provenance mismatch")
    return digest


def plot_eeg(conditions: dict, tasks: dict, chosen: dict, channel_names: tuple,
             *, trial_type: str, dest: Path) -> None:
    fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(15, 12), constrained_layout=True,
                             squeeze=False)
    for row, channel in enumerate(CHANNELS):
        ci = channel_names.index(channel)
        for col, task in enumerate(TASKS):
            idx = chosen[trial_type]
            sfreq = tasks[task].sfreq_hz
            t = np.arange(int(round(3*sfreq)))/sfreq
            for name, _ in SCENARIOS:
                z = central_crop(conditions[task][name], sfreq)[idx, ci]
                axes[row, col].plot(t, z*1e6, lw=0.85, label=name)
            trial_id = tasks[task].trial_ids[idx]
            axes[row, col].set(title=f"{channel} | {task} | matched trial ID {trial_id}",
                               xlabel="seconds in central 3-s segment",
                               ylabel="provisional µV (unverified scale)")
            axes[row, col].grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, ncol=2, loc="best")
    fig.suptitle(f"G01S02 | {trial_type} | UNAPPROVED in-memory ICA previews")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def plot_psd(psds: dict, channels: tuple[str, ...], dest: Path):
    fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(15, 12), constrained_layout=True,
                             squeeze=False)
    for row, channel in enumerate(CHANNELS):
        ci = channels.index(channel)
        for col, task in enumerate(TASKS):
            for scenario, _ in SCENARIOS:
                f, p = psds[task][scenario]
                db = 10*np.log10(np.maximum(p[ci]*1e12, 1e-30))
                axes[row, col].plot(f, db, lw=0.9, label=scenario)
            axes[row, col].set(xlim=(1, 45), title=f"{channel} | {task} | central 3s across trials",
                               xlabel="Hz", ylabel="PSD dB, provisional µV²/Hz")
            axes[row, col].grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("G01S02 | within-epoch Welch PSD | UNAPPROVED ICA previews")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def run(dataset_root: Path, model_root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic directory: {output}")
    triads = {task: load_triad(dataset_root, group=GROUP, task=task) for task in TASKS}
    d, f = triads[TASKS[0]], triads[TASKS[1]]
    if PERSON not in d.participant_ids:
        raise ValueError(f"{PERSON} not found in dataset")
    i = d.participant_ids.index(PERSON)
    model_file = model_root / GROUP / f"{PERSON}-ica.fif"
    report = json.loads((model_root/GROUP/f"{PERSON}_ICA_report.json").read_text(encoding="utf-8"))
    review = json.loads((model_root/GROUP/f"{PERSON}_review.json").read_text(encoding="utf-8"))
    ica = mne.preprocessing.read_ica(model_file, verbose="ERROR")
    digest = check_provenance(model_file, report, review, ica, d, f, PERSON)
    names = tuple(d.channel_names)
    for ch in CHANNELS:
        if ch not in names:
            raise ValueError(f"Missing requested channel: {ch}")
    src = {task: np.asarray(triad.eeg_volts[:, i], dtype=np.float64).copy()*SCALE_EXTRA
           for task, triad in triads.items()}
    reference = {task: x - x.mean(axis=1, keepdims=True) for task, x in src.items()}
    chosen = choose_trials(reference[TASKS[0]], d.sfreq_hz, names.index("Fp1"))
    conditions = {}
    psds = {}
    rows = []
    for task, triad in triads.items():
        conditions[task] = {}
        psds[task] = {}
        before = src[task].copy()
        for scenario, excluded in SCENARIOS:
            after = (reference[task].copy() if not excluded else
                     clean_task(src[task].copy(), names, triad.sfreq_hz, ica, list(excluded)))
            if after.shape != before.shape or not np.isfinite(after).all():
                raise ValueError(f"Invalid ICA preview: {task}, {scenario}")
            if not np.array_equal(src[task], before):
                raise RuntimeError("Source EEG unexpectedly changed")
            conditions[task][scenario] = after
            freq, pxx, powers = psd_and_power(after, triad.sfreq_hz)
            psds[task][scenario] = (freq, pxx)
            base_powers = psd_and_power(reference[task], triad.sfreq_hz)[2]
            for ch in CHANNELS:
                j = names.index(ch)
                for band, _, _ in BANDS:
                    ref_power = float(base_powers[band][j])
                    value = float(powers[band][j])
                    rows.append({
                        "person": PERSON, "task": task, "channel": ch,
                        "scenario": scenario, "excluded_components": ";".join(map(str, excluded)),
                        "band": band, "band_power_ratio_to_average_reference":
                        (value/ref_power if ref_power > np.finfo(float).tiny else float("nan")),
                        "interpretation": "descriptive_pre_approval_not_neural_signal_retention",
                    })
    # No files or artifacts are written until data, model, and comparisons validate.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="g01s02_ica_preview_", dir=output.parent) as td:
        staging = Path(td)
        plot_eeg(conditions, triads, chosen, names, trial_type="largest_baseline_fp1_ptp",
                 dest=staging/"time_largest_baseline_fp1_trial.png")
        plot_eeg(conditions, triads, chosen, names, trial_type="median_baseline_fp1_ptp",
                 dest=staging/"time_median_baseline_fp1_trial.png")
        plot_psd(psds, names, staging/"psd_matched_3s.png")
        with (staging/"band_power_ratios.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = {
            "status": "DIAGNOSTIC_ONLY_NO_APPROVAL_NO_EEG_DERIVATIVE",
            "person": PERSON, "model_file": str(model_file), "model_sha256": digest,
            "scenarios": {name: list(ids) for name, ids in SCENARIOS},
            "channels": list(CHANNELS), "tasks": list(TASKS),
            "trial_choice_rule": "Decision baseline avg-ref Fp1 peak-to-peak; same trial ID in both tasks",
            "chosen_trials": {key: {"index": idx, "trial_id": int(d.trial_ids[idx])}
                              for key, idx in chosen.items()},
            "PSD": "Welch within individual epochs on matched central 3s; mean per channel",
            "physical_voltage_scaling_verified": False,
            "models_or_reviews_modified": False,
            "EEG_saved": False,
            "band_ratios_are_not_neural_retention_estimates": True,
        }
        (staging/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        os.replace(staging, output)
    print(f"SUCCESS: matched-window comparisons, no EEG or approval changed: {output}")
    print("Model SHA256:", digest)
    print("Compared", len(SCENARIOS), "scenarios on", len(d.trial_ids), "matched trial IDs.")
    for k, v in chosen.items():
        print(f"  {k}: index {v}, trial ID {d.trial_ids[v]}")
    print("  Figures: time_largest_baseline_fp1_trial.png, time_median_baseline_fp1_trial.png, psd_matched_3s.png")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eeg_quality_assessment/G01S02_ica_scenario_comparison"))
    a = parser.parse_args()
    run(a.dataset_root, a.model_root, a.output_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only ICA component activation/PSD evidence for ds007822 review packets.

Recreates the exact 3-second *fit copy* (including its gross-transient
selection and epochwise filter), then evaluates existing saved ICA spatial
unmixing. Nothing is excluded or approved; EEG arrays are never written.

Output is ADDITIVE: separate HTML/PNG/CSV/JSON; prior dossiers are untouched.
ICA amplitudes are arbitrary source units, NOT calibrated microvolts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.signal import welch

from scripts.build_ica_review_dossiers import collect, relative_link
from multibrain_eeg_connectomics.datasets.openneuro_ds007822 import load_triad
from multibrain_eeg_connectomics.preprocessing.artifact_removal import (
    SCALE_EXTRA, central_crop, prepare_fitting_data,
)

TASKS = ("pddecision", "pdfeedback")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _check_fit_provenance(item: dict, report: dict, review: dict,
                          ica: object, *, channels: tuple[str, ...],
                          sfreq: float, n_decision: int, n_feedback: int) -> None:
    """Refuse mismatched model/data metadata before generating source figures."""
    person = item["priority"]["person"]
    sha = item["sha256"]
    info = report.get("ica", {})
    if (report.get("participant_id") != person or
        report.get("ica_file_sha256") != sha or
        review.get("participant_id") != person or
        review.get("ica_file_sha256") != sha or
        review.get("approved") is not False):
        raise ValueError(f"{person}: invalid ICA/review provenance")
    if (list(channels) != report.get("channel_names") or
        list(ica.ch_names) != list(channels) or
        not np.isclose(float(report.get("sampling_rate_hz", -1)), sfreq)):
        raise ValueError(f"{person}: channel order or sampling rate mismatch")
    if (report.get("input_decision_trial_count") != n_decision or
        report.get("input_feedback_trial_count") != n_feedback):
        raise ValueError(f"{person}: original trial count changed since ICA fit")
    if (info.get("mne_method") != "picard" or
        info.get("hit_iteration_limit_needs_manual_stability_check") is not False or
        int(ica.n_components_) != 18):
        raise ValueError(f"{person}: unexpected ICA method / fit status / component count")
    expected = sorted(int(x["component"]) for x in item["components"]
                      if int(x["candidate_for_review"]) == 1)
    if (sorted(report.get("iclabel", {}).get("suggested_exclude_components", [])) != expected or
        len(expected) != len(set(expected)) or
        any(x < 0 or x >= int(ica.n_components_) for x in expected)):
        raise ValueError(f"{person}: ICLabel candidate list mismatch")
    fit = report.get("fit", {})
    if (fit.get("fitting_window_samples") != int(round(3 * sfreq)) or
        fit.get("fit_band_hz") != [1.0, 100.0] or
        not np.isfinite(float(fit.get("gross_ptp_uv", float("nan"))))):
        raise ValueError(f"{person}: fit window/filter/gross rejection metadata mismatch")


def fit_keep_labels(decision: np.ndarray, feedback: np.ndarray, sfreq: float,
                    gross_ptp_uv: float) -> list[str]:
    """Duplicate only the selection rule to label exact included fit segments."""
    nsamp = int(round(sfreq * 3.0))
    combined = np.concatenate(
        [central_crop(decision, nsamp), central_crop(feedback, nsamp)], axis=0)
    ptp_uv = np.ptp(combined, axis=-1).max(axis=-1) * 1e6
    keep = ptp_uv <= gross_ptp_uv
    return [task for task, k in zip(
        [TASKS[0]] * len(decision) + [TASKS[1]] * len(feedback), keep)
        if k]


def component_features(values: np.ndarray, sfreq: float,
                       task_labels: list[str]) -> dict:
    """Single source component: task-tagged PTP + epochwise Welch spectrum."""
    z = np.asarray(values, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 100:
        raise ValueError("Component sources must have shape [fit segments, samples]")
    if not np.isfinite(z).all() or len(task_labels) != z.shape[0]:
        raise ValueError("Invalid component sources or fit segment/task labels")
    if any(label not in TASKS for label in task_labels):
        raise ValueError("Unknown fit-segment task label")
    if not 200 < sfreq <= 4096:
        raise ValueError("Invalid EEG sample rate")
    p2p = np.ptp(z, axis=-1)
    freq, per_epoch_psd = welch(
        z, fs=float(sfreq), axis=-1,
        nperseg=min(z.shape[1], int(round(2 * sfreq))),
    )
    positive = (freq >= 1) & (freq <= 60)
    if not positive.any():
        raise ValueError("No valid PSD frequencies")
    avg_psd = per_epoch_psd.mean(axis=0)
    total = float(np.trapezoid(avg_psd[positive], freq[positive]))
    if not np.isfinite(total) or total <= 0:
        # A constant or almost-constant component is itself a QA finding.
        low_fraction = high_fraction = 0.0
    else:
        def fraction(lo, hi):
            mask = (freq >= lo) & (freq <= hi)
            return float(np.trapezoid(avg_psd[mask], freq[mask]) / total)
        low_fraction = fraction(1, 4)
        high_fraction = fraction(20, 45)
    labels = np.array(task_labels)
    per_task = {
        task: {"n_segments": int((labels == task).sum()),
               "median_source_ptp_au": (float(np.median(p2p[labels == task]))
                                        if np.any(labels == task) else None)}
        for task in TASKS
    }
    return {
        "frequency_hz": freq, "epoch_psd": per_epoch_psd, "ptp": p2p,
        "max_ptp_segment": int(np.argmax(p2p)),
        "typical_segment": int(np.argmin(abs(p2p - np.median(p2p)))),
        "median_source_ptp_au": float(np.median(p2p)),
        "max_source_ptp_au": float(np.max(p2p)),
        "relative_psd_fraction_1_4hz": low_fraction,
        "relative_psd_fraction_20_45hz": high_fraction,
        "per_task": per_task,
    }


def plot_component(values: np.ndarray, sfreq: float, labels: list[str],
                   features: dict, *, person: str, component: int,
                   predicted: str, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.asarray(values, float)
    t = np.arange(z.shape[1]) / float(sfreq)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.1), constrained_layout=True)
    extreme = features["max_ptp_segment"]
    typical = features["typical_segment"]
    for ax, idx, suffix in (
        (axes[0, 0], extreme, "largest within-segment peak-to-peak"),
        (axes[0, 1], typical, "typical peak-to-peak"),
    ):
        ax.plot(t, z[idx], lw=0.8)
        ax.set(xlabel="Seconds within retained 3-s ICA fit segment",
               ylabel="ICA source amplitude (a.u.)",
               title=f"{suffix} | {labels[idx]} | fit segment {idx}")
        ax.grid(alpha=0.2)
    f = features["frequency_hz"]
    psd = features["epoch_psd"]
    # dB uses an arbitrary (1 a.u.^2/Hz) reference; not sensor power.
    logpsd = 10 * np.log10(np.maximum(psd, 1e-30))
    center = np.median(logpsd, axis=0)
    lo, hi = np.percentile(logpsd, [10, 90], axis=0)
    axes[1, 0].plot(f, center, lw=1.1, label="median across fit segments")
    axes[1, 0].fill_between(f, lo, hi, alpha=0.2, label="10th–90th percentiles")
    axes[1, 0].set(xlim=(1, 60), xlabel="Frequency (Hz)",
                   ylabel="Source PSD (dB, arbitrary reference)",
                   title="Welch PSD within individual fit segments")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.2)
    for task, color in zip(TASKS, ("tab:blue", "tab:orange")):
        ix = np.flatnonzero(np.asarray(labels) == task)
        if len(ix):
            axes[1, 1].scatter(ix, features["ptp"][ix], s=18, alpha=0.8,
                               label=f"{task} (n={len(ix)})", color=color)
    axes[1, 1].set(xlabel="Retained ICA fit segment index (not chronological time)",
                   ylabel="Source peak-to-peak (a.u.)",
                   title="Activation amplitude variability")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.2)
    fig.suptitle(f"{person} / IC{component:03d} / {predicted} / EVIDENCE ONLY — NO REJECTION")
    fig.savefig(destination, dpi=135)
    plt.close(fig)


def _person_html(item: dict, components: list[dict], page: Path,
                 model_root: Path, dossier_dir: Path | None) -> str:
    person = item["priority"]["person"]
    model_dir = model_root / item["priority"]["group"]
    topo = sorted(model_dir.glob(f"{person}_ICA_topographies_*.png"))
    topo_html = "".join(f'<img src="{relative_link(p, page)}" alt="ICA topography sheet" loading="lazy">'
                        for p in topo)
    dossier = dossier_dir / f"{person}.html" if dossier_dir is not None else None
    original_link = (f'<p><a href="{relative_link(dossier, page)}">Earlier review dossier</a></p>'
                     if dossier is not None and dossier.is_file() else "")
    rows = []
    for c in components:
        p = page.parent / "images" / f"{person}_IC{c['component']:03d}_activation_psd.png"
        rows.append(
            f'<section id="ic{c["component"]:03d}"><h2>IC{c["component"]:03d} — '
            f'{html.escape(c["predicted_label"])}</h2>'
            f'<p>P(eye)={c["p_eye"]:.3f}, P(muscle)={c["p_muscle"]:.3f}; '
            f'PSD fraction 1–4 Hz={c["relative_psd_fraction_1_4hz"]:.3f}; '
            f'20–45 Hz={c["relative_psd_fraction_20_45hz"]:.3f}.</p>'
            f'<img src="{relative_link(p, page)}" alt="IC source activation and PSD" loading="lazy"></section>'
        )
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{person} — ICA activation evidence</title><style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1100px;margin:35px auto;padding:0 16px;background:#f8fafc;color:#17202c}}a{{color:#2255a6}}.note{{padding:12px 16px;border-left:4px solid #64748b;background:white}}section{{background:white;padding:12px;margin:20px 0;border:1px solid #e3e8f0;border-radius:8px}}img{{width:100%;height:auto;max-height:750px;object-fit:contain}}h1,h2{{line-height:1.3}}</style></head>
<body><a href="index.html">← Back to overview</a><h1>{person} — ICA source diagnostics</h1>
<p class="note"><strong>DIAGNOSTIC ONLY.</strong> No IC was excluded or approved. All sources are computed on the original, independently filtered 3-s ICA fitting segments. ICA source amplitudes and their PSD values are in arbitrary units and not comparable across components/people. PSD fractions are descriptive, NOT classifier scores. Fit segments are not continuous and their 0 s position is NOT confirmed stimulus onset. Band-power changes alone do not diagnose neural signal removal. Absolute EEG calibration remains unverified.</p>
{original_link}<h2>Existing ICA spatial maps</h2>{topo_html}
{''.join(rows)}<p>Reviewer: inspect topography, temporal shape, PSD and the original sensor-channel traces before writing a decision to the separate worksheet. Do not edit the authoritative *_review.json on this basis alone.</p></body></html>'''


def build(dataset_root: Path, model_root: Path, qa_summary_dir: Path,
          ica_audit_dir: Path, preview_root: Path, dossier_dir: Path | None,
          output_dir: Path, *, tier: str = "A", person: str | None = None) -> dict:
    import mne

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing destination: {output_dir}")
    if tier not in ("A", "all"):
        raise ValueError("Only A or all supported")
    selected, _ = collect(qa_summary_dir, ica_audit_dir, model_root, preview_root, tier=tier)
    if person is not None:
        selected = [item for item in selected if item["priority"]["person"] == person]
        if not selected:
            raise ValueError(f"Person {person} not in requested {tier} tier")
    # Entire dossier/model audit has already run before a single file is written.
    by_group: dict[str, list[dict]] = {}
    for item in selected:
        by_group.setdefault(item["priority"]["group"], []).append(item)
    if not output_dir.parent.is_dir():
        output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ica_sources_tmp_", dir=output_dir.parent))
    try:
        (work / "images").mkdir()
        rows = []
        pages = []
        manifest_people = []
        for group, items in sorted(by_group.items()):
            decision = load_triad(dataset_root, group=group, task=TASKS[0])
            feedback = load_triad(dataset_root, group=group, task=TASKS[1])
            if (decision.participant_ids != feedback.participant_ids or
                decision.channel_names != feedback.channel_names or
                decision.trial_ids != feedback.trial_ids or
                decision.choice_patterns != feedback.choice_patterns or
                not np.isclose(decision.sfreq_hz, feedback.sfreq_hz)):
                raise ValueError(f"{group}: decision/feedback trials or channels differ")
            for item in items:
                person_id = item["priority"]["person"]
                if person_id not in decision.participant_ids:
                    raise ValueError(f"{person_id}: not present in loaded triad")
                i = decision.participant_ids.index(person_id)
                directory = model_root / group
                report = _read_json(directory / f"{person_id}_ICA_report.json")
                review = _read_json(directory / f"{person_id}_review.json")
                model_file = directory / f"{person_id}-ica.fif"
                sha_before = _sha256(model_file)
                if sha_before != item["sha256"]:
                    raise ValueError(f"{person_id}: model hash changed")
                ica = mne.preprocessing.read_ica(model_file, verbose=False)
                _check_fit_provenance(
                    item, report, review, ica, channels=decision.channel_names,
                    sfreq=decision.sfreq_hz, n_decision=len(decision.eeg_volts),
                    n_feedback=len(feedback.eeg_volts),
                )
                d = np.asarray(decision.eeg_volts[:, i], dtype=np.float64) * SCALE_EXTRA
                f = np.asarray(feedback.eeg_volts[:, i], dtype=np.float64) * SCALE_EXTRA
                gross = float(report["fit"]["gross_ptp_uv"])
                kept_labels = fit_keep_labels(d, f, decision.sfreq_hz, gross)
                fit_epochs, fit_info = prepare_fitting_data(
                    d.copy(), f.copy(), decision.channel_names, decision.sfreq_hz,
                    gross_ptp_uv=gross,
                )
                for k in ("fit_segments_total", "fit_segments_included", "fit_segments_rejected_gross_ptp"):
                    if fit_info[k] != report["fit"].get(k):
                        raise ValueError(f"{person_id}: current fit segment selection differs: {k}")
                if len(kept_labels) != len(fit_epochs):
                    raise ValueError(f"{person_id}: fit mask differs from prepared ICA segments")
                sources = np.asarray(ica.get_sources(fit_epochs).get_data(copy=True), dtype=float)
                if (sources.shape != (len(kept_labels), int(ica.n_components_), int(round(3 * decision.sfreq_hz)))
                    or not np.isfinite(sources).all()):
                    raise ValueError(f"{person_id}: invalid source activation dimensions/values")
                candidate_details = []
                for comp_row in item["components"]:
                    if int(comp_row["candidate_for_review"]) != 1:
                        continue
                    component = int(comp_row["component"])
                    metrics = component_features(sources[:, component, :], decision.sfreq_hz, kept_labels)
                    image_file = work / "images" / f"{person_id}_IC{component:03d}_activation_psd.png"
                    plot_component(sources[:, component, :], decision.sfreq_hz, kept_labels,
                                   metrics, person=person_id, component=component,
                                   predicted=comp_row["predicted_label"], destination=image_file)
                    row = {
                        "group": group, "person": person_id,
                        "review_tier": item["priority"]["review_tier"],
                        "component": component,
                        "predicted_label": comp_row["predicted_label"],
                        "p_eye": float(comp_row["p_eye"]),
                        "p_muscle": float(comp_row["p_muscle"]),
                        "p_brain": float(comp_row["p_brain"]),
                        "model_sha256": sha_before,
                        "fit_segments": len(kept_labels),
                        "fit_decision_segments": metrics["per_task"][TASKS[0]]["n_segments"],
                        "fit_feedback_segments": metrics["per_task"][TASKS[1]]["n_segments"],
                        "median_source_ptp_au": metrics["median_source_ptp_au"],
                        "max_source_ptp_au": metrics["max_source_ptp_au"],
                        "relative_psd_fraction_1_4hz": metrics["relative_psd_fraction_1_4hz"],
                        "relative_psd_fraction_20_45hz": metrics["relative_psd_fraction_20_45hz"],
                        "human_decision": "UNREVIEWED",
                    }
                    candidate_details.append(row)
                    rows.append(row)
                if _sha256(model_file) != sha_before:
                    raise ValueError(f"{person_id}: model modified during read-only evaluation")
                manifest_people.append({"person": person_id, "model_sha256": sha_before,
                                        "n_candidate_components": len(candidate_details)})
                page = work / f"{person_id}.html"
                # Generate links relative to final output directory (temporary location is different).
                virtual_page = output_dir / f"{person_id}.html"
                content = _person_html(item, candidate_details, virtual_page,
                                       model_root, dossier_dir)
                page.write_text(content, encoding="utf-8")
                pages.append(f'<li><a href="{quote(person_id + ".html")}">{person_id}</a> — '
                             f'{len(candidate_details)} candidate ICs</li>')
        if not rows:
            raise ValueError("No candidate components were present")
        csv_path = work / "component_activation_metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (work / "index.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>ICA source activation review</title>'
            '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:850px;margin:40px auto;padding:0 20px;background:#f8fafc;color:#17202c}a{color:#2255a6}li{padding:5px}</style>'
            f'<h1>ICA component activation evidence — {tier}</h1><p>{len(manifest_people)} people / {len(rows)} candidate components.</p>'
            '<p>No component rejection or approval performed. See temporal activations, within-epoch PSD, and fit-segment variability.</p>'
            '<p><a href="component_activation_metrics.csv">Component metrics CSV</a></p><ul>'
            + ''.join(pages) + '</ul>', encoding="utf-8")
        manifest = {
            "status": "READ_ONLY_UNAPPROVED_ICA_ACTIVATION_EVIDENCE",
            "n_people": len(manifest_people),
            "n_candidates": len(rows),
            "tier": tier, "person_filter": person,
            "models": manifest_people,
            "source_windows": "3-second ICA-fit segments, filtered independently, with gross fit rejection",
            "source_amplitude_unit": "arbitrary ICA units (NOT calibrated uV)",
            "source_calibration_verified": False,
            "recording_sample_synchrony_verified": False,
            "no_eeg_derivatives_or_approvals_created": True,
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        work.rename(output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=Path("Prisoner's Dilemma EEG Dataset"))
    ap.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    ap.add_argument("--qa-summary-dir", type=Path, default=Path("outputs/eeg_quality_assessment/aggregate_postica_preview"))
    ap.add_argument("--ica-audit-dir", type=Path, default=Path("outputs/preprocessing_ica_picard/aggregate_fit"))
    ap.add_argument("--preview-root", type=Path, default=Path("outputs/eeg_quality_assessment/picard_all_suggested"))
    ap.add_argument("--dossier-dir", type=Path, default=Path("outputs/eeg_quality_assessment/ica_review_dossiers_A"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/eeg_quality_assessment/ica_component_activation_A"))
    ap.add_argument("--tier", choices=("A", "all"), default="A")
    ap.add_argument("--person", help="Optional selected participant, e.g. G01S02")
    args = ap.parse_args()
    result = build(args.dataset_root, args.model_root, args.qa_summary_dir,
                   args.ica_audit_dir, args.preview_root, args.dossier_dir,
                   args.output_dir, tier=args.tier, person=args.person)
    print("SUCCESS: read-only ICA source evidence saved.")
    print(f"Participants: {result['n_people']} | IC candidates: {result['n_candidates']}")
    print("ICA source amplitudes are in arbitrary units; PSD is within-epoch.")
    print("No cleaned EEG, model changes, or approvals produced.")
    print("Open:", args.output_dir / "index.html")


if __name__ == "__main__":
    main()

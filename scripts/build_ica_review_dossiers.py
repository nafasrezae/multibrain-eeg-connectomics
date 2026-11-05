#!/usr/bin/env python3
"""Create static, read-only ICA human-review dossiers from audited files.

Inputs: aggregate Picard/ICLabel and unapproved post-ICA QA reports. This tool
never loads EEG, applies ICA, modifies models/review files or approves exclusions.
It does not make component-rejection decisions. Review worksheets are separate
from the authoritative, still-unapproved *_review.json model files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

TIERS = ("A_review_first", "B_review_next", "C_routine_review")
EXPECTED_TOTAL = 33
EXPECTED_COMPONENTS = 18
TASKS = ("pddecision", "pdfeedback")


def csv_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or ())
        if not required <= fields:
            raise ValueError(f"{path}: missing columns {sorted(required - fields)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty report")
    return rows


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def relative_link(source: Path, page: Path) -> str:
    relative = Path(os.path.relpath(source.resolve(), page.parent.resolve())).as_posix()
    return quote(relative, safe="/.-_")


def _fmt(v: str) -> str:
    return f"{float(v):.3f}"


def collect(qa_summary_dir: Path, ica_audit_dir: Path, model_root: Path,
            preview_root: Path, *, tier: str) -> tuple[list[dict], list[dict]]:
    """Validate the entire 33-person aggregate before selecting review tier."""
    if tier not in ("A", "all"):
        raise ValueError("tier must be A or all")
    queue = csv_rows(qa_summary_dir / "participant_review_queue.csv", {
        "group", "person", "review_tier", "n_candidate_ics", "candidate_ics",
        "decision_median_theta_ratio", "feedback_median_theta_ratio",
        "decision_median_alpha_ratio", "feedback_median_alpha_ratio",
        "decision_median_beta_ratio", "feedback_median_beta_ratio",
    })
    component_rows = csv_rows(ica_audit_dir / "components.csv", {
        "group", "person", "component", "candidate_for_review", "predicted_label",
        "p_eye", "p_muscle", "p_brain", "p_channel_noise", "p_other",
    })
    qa_overview = read_json(qa_summary_dir / "overview.json")
    fit_overview = read_json(ica_audit_dir / "overview.json")
    if (qa_overview.get("status") != "DESCRIPTIVE_UNAPPROVED_ICA_PREVIEW_REVIEW_ONLY" or
        fit_overview.get("status") != "FIT_STAGE_QA_ONLY_NO_COMPONENT_REMOVAL"):
        raise ValueError("Wrong report stage; only unapproved ICA previews supported")
    if (qa_overview.get("n_participants") != 33 or
        qa_overview.get("n_ica_candidates_not_removed") != 85 or
        fit_overview.get("n_participants") != 33 or
        fit_overview.get("n_components") != 594 or
        fit_overview.get("n_candidate_components") != 85):
        raise ValueError("Expected a validated 33-person, 594-IC, 85-candidate audit")
    expected_people = {f"G{g:02d}S0{s}" for g in range(1, 12) for s in range(1, 4)}
    people = [row["person"] for row in queue]
    if len(people) != EXPECTED_TOTAL or set(people) != expected_people:
        raise ValueError("Incomplete/duplicate participant priority queue")
    if len(component_rows) != 594:
        raise ValueError("Incomplete IC audit rows")
    by_person: dict[str, list[dict]] = {person: [] for person in expected_people}
    for row in component_rows:
        person = row["person"]
        if person not in by_person or row["group"] != person[:3]:
            raise ValueError(f"Unexpected ICA participant: {person}")
        by_person[person].append(row)
    if any(len({int(r["component"]) for r in rows}) != EXPECTED_COMPONENTS or
           len(rows) != EXPECTED_COMPONENTS for rows in by_person.values()):
        raise ValueError("Expected exactly 18 unique components per person")
    selected = []
    for row in queue:
        person = row["person"]
        group = row["group"]
        if group != person[:3] or row["review_tier"] not in TIERS:
            raise ValueError(f"Invalid person/tier: {person}")
        comps = sorted(by_person[person], key=lambda r: int(r["component"]))
        candidates = {int(x["component"]) for x in comps if int(x["candidate_for_review"]) == 1}
        written = set(int(x) for x in row["candidate_ics"].split(";") if x.strip())
        if candidates != written or len(candidates) != int(row["n_candidate_ics"]):
            raise ValueError(f"{person}: QA candidate mismatch with component report")
        directory = model_root / group
        model = directory / f"{person}-ica.fif"
        report = read_json(directory / f"{person}_ICA_report.json")
        review = read_json(directory / f"{person}_review.json")
        if not model.is_file():
            raise FileNotFoundError(model)
        sha = hashlib.sha256(model.read_bytes()).hexdigest()
        if (report.get("ica_file_sha256") != sha or review.get("ica_file_sha256") != sha or
            review.get("approved") is not False or review.get("participant_id") != person or
            report.get("participant_id") != person or
            sorted(report.get("iclabel", {}).get("suggested_exclude_components", [])) != sorted(candidates)):
            raise ValueError(f"{person}: unapproved model/report provenance mismatch")
        figs = sorted(directory.glob(f"{person}_ICA_topographies_*.png"))
        if not figs:
            raise FileNotFoundError(f"{person}: missing ICA topography images")
        qa_images = []
        for task in TASKS:
            for kind in ("channel_metrics", "psd"):
                image = preview_root / group / "preview" / f"{person}_{task}_{kind}.png"
                if not image.is_file():
                    raise FileNotFoundError(image)
                qa_images.append((task, kind, image))
        if tier == "all" or row["review_tier"] == TIERS[0]:
            selected.append({"priority": row, "components": comps, "model": model,
                             "topographies": figs, "qa_images": qa_images,
                             "sha256": sha})
    if not selected:
        raise ValueError("No participants selected for review")
    return selected, queue


def _html_page(item: dict, output_path: Path) -> str:
    priority = item["priority"]
    person = priority["person"]
    rows = []
    worksheet = []
    for c in item["components"]:
        if int(c["candidate_for_review"]) != 1:
            continue
        rows.append("<tr><td>IC%03d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            int(c["component"]), html.escape(c["predicted_label"]),
            _fmt(c["p_eye"]), _fmt(c["p_muscle"]), _fmt(c["p_brain"]), _fmt(c["p_channel_noise"])))
    images = []
    for image in item["topographies"]:
        images.append(f'<figure><img loading="lazy" src="{relative_link(image, output_path)}" '
                      f'alt="ICA topographies for {html.escape(person)}"><figcaption>ICA spatial maps</figcaption></figure>')
    for task, kind, image in item["qa_images"]:
        label = f"{task} / {kind.replace('_', ' ')}"
        images.append(f'<figure><img loading="lazy" src="{relative_link(image, output_path)}" '
                      f'alt="{html.escape(label)}"><figcaption>{html.escape(label)}</figcaption></figure>')
    ratios = "".join(f'<tr><td>{html.escape(band)}</td>'
                     f'<td>{_fmt(priority[f"decision_median_{band}_ratio"])}</td>'
                     f'<td>{_fmt(priority[f"feedback_median_{band}_ratio"])}</td></tr>'
                     for band in ("theta", "alpha", "beta"))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(person)} | ICA evidence packet</title>
<style>body{{font:16px/1.5 system-ui,-apple-system,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;background:#f8fafc;color:#17202c}} h1,h2{{line-height:1.2}} a{{color:#2155a0}} .note{{border-left:4px solid #607d8b;padding:10px 16px;background:#fff}}table{{border-collapse:collapse;width:100%;background:#fff}} td,th{{padding:8px;text-align:left;border-bottom:1px solid #d9e2ed}} figure{{margin:16px 0;background:#fff;border:1px solid #dde6ef;border-radius:10px;padding:10px}} img{{width:100%;height:auto;max-height:700px;object-fit:contain}} figcaption{{color:#506070;padding:7px}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px}} small{{color:#536176}}</style></head>
<body><p><a href="index.html">Back to review queue</a></p><h1>{html.escape(person)} — unapproved ICA evidence</h1>
<p>Review tier: <strong>{html.escape(priority['review_tier'])}</strong>; candidate ICs: <strong>{html.escape(priority['candidate_ics'])}</strong></p>
<p class="note"><strong>REVIEW ONLY:</strong> these are ICLabel proposals, not approved deletions. Changes in power are not evidence of neuronal signal loss or cleaning success. This page does not change any EEG, ICA model or approval. Examine each candidate's spatial map and activation time series before making a documented decision. Absolute amplitude calibration and cross-device timing remain unverified.</p>
<h2>Median band-power ratio: preview / before ICA</h2><table><thead><tr><th>Band</th><th>Decision</th><th>Feedback</th></tr></thead><tbody>{ratios}</tbody></table>
<h2>Suggested components — probabilities</h2><table><thead><tr><th>Component</th><th>ICLabel class</th><th>P(eye)</th><th>P(muscle)</th><th>P(brain)</th><th>P(channel noise)</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Diagnostic images</h2><div class="grid">{''.join(images)}</div>
<h2>Human review instructions</h2><p>Use the separate <code>candidate_review_worksheet.csv</code> to record component-specific <em>retain / exclude / uncertain</em> and supporting evidence. Do not edit any *_review.json or run <code>--stage apply</code> on the basis of these automated previews alone. If time-series or spectral evidence for a candidate is missing, record <em>uncertain</em> until examined.</p>
<small>Model SHA-256: {html.escape(item['sha256'])} · Generated by read-only review tool</small></body></html>'''


def build(qa_summary_dir: Path, ica_audit_dir: Path, model_root: Path,
          preview_root: Path, output_dir: Path, *, tier: str = "A") -> dict:
    selected, queue = collect(qa_summary_dir, ica_audit_dir, model_root, preview_root, tier=tier)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing review packet: {output_dir}")
    # All model/image existence and provenance checks completed before writing output.
    output_dir.mkdir(parents=True, exist_ok=True)
    worksheet = []
    index_rows = []
    for item in selected:
        person = item["priority"]["person"]
        page = output_dir / f"{person}.html"
        page.write_text(_html_page(item, page), encoding="utf-8")
        row = item["priority"]
        index_rows.append(f'<tr><td><a href="{person}.html">{person}</a></td><td>{html.escape(row["review_tier"])}</td><td>{row["n_candidate_ics"]}</td><td>{_fmt(row["decision_median_theta_ratio"])}</td><td>{_fmt(row["feedback_median_theta_ratio"])}</td></tr>')
        for c in item["components"]:
            if int(c["candidate_for_review"]) != 1:
                continue
            worksheet.append({
                "group": row["group"], "person": person,
                "review_tier": row["review_tier"],
                "component": int(c["component"]),
                "iclabel_class": c["predicted_label"],
                "p_eye": c["p_eye"], "p_muscle": c["p_muscle"],
                "p_brain": c["p_brain"],
                "model_sha256": item["sha256"],
                "human_decision_retain_exclude_uncertain": "",
                "spatial_map_notes": "", "activation_psd_notes": "",
                "reason_for_decision": "", "reviewer": "", "review_date": "",
            })
    worksheet_path = output_dir / "candidate_review_worksheet.csv"
    with worksheet_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(worksheet[0]))
        writer.writeheader()
        writer.writerows(worksheet)
    count_tiers = Counter(row["review_tier"] for row in queue)
    intro = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ICA review dossiers</title><style>body{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:35px auto;padding:0 18px;background:#f8fafc;color:#17202c}table{border-collapse:collapse;background:white;width:100%}td,th{padding:11px;text-align:left;border-bottom:1px solid #dde3ed}a{color:#2155a0} .note{padding:14px;background:white;border-left:4px solid #607d8b}</style></head><body>'
    main_html = (intro + '<h1>ICA / ICLabel — human review dossiers</h1>'
                 + f'<p>Selected people: {len(selected)}; candidates in worksheet: {len(worksheet)}. Global queue A/B/C: {count_tiers["A_review_first"]}/{count_tiers["B_review_next"]}/{count_tiers["C_routine_review"]}.</p>'
                 + '<p class="note"><strong>Not cleaning or approval.</strong> Human review must consider component activation and spectra, channel quality, and fit provenance. The existing model review JSON files remain unapproved.</p>'
                 + '<p><a href="candidate_review_worksheet.csv">Candidate review worksheet (CSV)</a></p>'
                 + '<table><thead><tr><th>Person</th><th>Tier</th><th>IC candidates</th><th>Decision Theta ratio</th><th>Feedback Theta ratio</th></tr></thead><tbody>'
                 + ''.join(index_rows) + '</tbody></table></body></html>')
    (output_dir / "index.html").write_text(main_html, encoding="utf-8")
    manifest = {"status": "HUMAN_REVIEW_DOSSIER_ONLY_NO_CLEANING_OR_APPROVAL",
                "source_model_root": str(model_root),
                "n_people": len(selected), "n_candidate_rows": len(worksheet),
                "tier_filter": tier,
                "global_review_tier_counts": dict(count_tiers),
                "no_eeg_or_models_modified": True,
                "no_review_approvals_modified": True}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-summary-dir", type=Path, default=Path("outputs/eeg_quality_assessment/aggregate_postica_preview"))
    parser.add_argument("--ica-audit-dir", type=Path, default=Path("outputs/preprocessing_ica_picard/aggregate_fit"))
    parser.add_argument("--model-root", type=Path, default=Path("outputs/preprocessing_ica_picard/seed2026"))
    parser.add_argument("--preview-root", type=Path, default=Path("outputs/eeg_quality_assessment/picard_all_suggested"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eeg_quality_assessment/ica_review_dossiers_A"))
    parser.add_argument("--tier", choices=("A", "all"), default="A")
    args = parser.parse_args()
    result = build(args.qa_summary_dir, args.ica_audit_dir, args.model_root,
                   args.preview_root, args.output_dir, tier=args.tier)
    print("SUCCESS: read-only ICA human-review dossiers created.")
    print("Participants:", result["n_people"], "| candidate rows:", result["n_candidate_rows"])
    print("No EEG, ICA models or human approvals changed.")
    print("Open:", args.output_dir / "index.html")
    print("Worksheet:", args.output_dir / "candidate_review_worksheet.csv")


if __name__ == "__main__":
    main()

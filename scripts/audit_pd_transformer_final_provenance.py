#!/usr/bin/env python3
"""Read-only end-to-end provenance audit of the 95.9% ds007822 Transformer.

Checks ORIGINAL BIDS event choices, provisional EEG and cropped EEG, five
per-trial PLV sources, train-only normalizers, held-out checkpoints and saved
predictions. Recomputes selected PLVs using the existing filter/Hilbert code.
NEVER claims that BIDS event onset equals choice-response time or that three
EEG devices are sample-synchronized. No modification or retraining of sources.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import run_pd_five_band_transformer as tr
from build_pd_five_band_multilayer import (
    BANDS, DEFAULT_MANIFEST, DEFAULT_NEW, DEFAULT_OLD, GROUPS, sha256_file,
)
from multibrain_eeg_connectomics.models.frequency_tokens import (
    TrainOnlyStandardizer, behavior_labels, mask_view, plv_to_tokens,
)
from multibrain_eeg_connectomics.models.single_layer_encoder import (
    FlattenedLinearBaseline, SingleLayerFrequencyTransformer,
)
from run_pd_provisional_matched3s_plv import matched_three_seconds
from run_pd_provisional_plv import read_group_task, calculate_plv
from run_pd_matched3s_delta_gamma import calculate_extra

DEFAULT_DATASET = Path("Prisoner's Dilemma EEG Dataset")
DEFAULT_OUTPUT = Path("outputs/group_bci_transformer") / (
    "v1_eye0_p95_provisional_matched3s_fiveband_majorityC_v1_final_provenance_audit_v1"
)
VERSION = "final_provenance_audit_v1"
TRIAL_FIELDS = ("group", "trial_id", "choice_pattern_from_raw_events", "label_majority_C",
                "decision_bids_onset_s", "feedback_bids_onset_s", "decision_crop_start_epoch_s",
                "decision_crop_end_epoch_s", "decision_start_sample", "decision_stop_sample_exclusive",
                "candidate_response_time_column_present", "pre_choice_window_proven")
PLV_FIELDS = ("group", "band", "recomputed_trial_ids", "recomputed_trial_count",
              "max_abs_plv_difference", "max_abs_token_difference", "matched_samples",
              "effective_phase_seconds", "checked_against_provisional_eeg")
REPLAY_FIELDS = ("heldout_group", "model", "view", "test_trials",
                 "max_abs_prediction_difference", "normalizer_mean_max_abs_difference",
                 "normalizer_scale_max_abs_difference", "all_correctly_aligned",
                 "correct", "tp", "tn", "fp", "fn")


def read_bids_events(path: Path, group: str, slot: str, task: str,
                     expected_ids: tuple[int, ...]) -> dict:
    """Independently derive C/D pattern from event codes; never from PLV metadata."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"trial", "choice", "onset", "group", "subject", "trial_type"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Raw BIDS event columns missing: {path}")
        rows = list(reader)
        fields = tuple(reader.fieldnames or ())
    if len(rows) != len(expected_ids):
        raise ValueError(f"Raw BIDS event count differs: {path}")
    try:
        ids = tuple(int(r["trial"]) for r in rows)
        choices = tuple(int(r["choice"]) for r in rows)
        onsets = np.array([float(r["onset"]) for r in rows], dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid BIDS event code/timestamp: {path}") from exc
    if (ids != expected_ids or len(set(ids)) != len(ids)
            or any(c not in (1, 2) for c in choices)
            or any(r["group"] != group or r["subject"] != slot for r in rows)
            or any(r["trial_type"] != ("decision" if task == "pddecision" else "feedback")
                   for r in rows)
            or not np.isfinite(onsets).all()
            or np.any(np.diff(onsets) < 0)):
        raise ValueError(f"Raw BIDS trial/identity/choice/onset inconsistency: {path}")
    # Exposing fields does NOT assert that any one of them is a verified response time.
    candidates = sorted(f for f in fields if f.lower() in {
        "response_time", "response_onset", "reaction_time", "reactiontime",
        "decision_time", "choice_onset", "choice_timestamp", "rt",
    })
    return {"choices": choices, "onsets": onsets, "fields": fields,
            "potential_response_columns": candidates, "path": str(path)}


def verify_bids_group(dataset_root: Path, group: str, sample: tr.GroupTrials,
                      source_root: Path) -> tuple[list[dict], dict]:
    """Compare all 6 raw decision/feedback event TSVs with saved trial labels."""
    source, provenance = read_group_task(source_root, group, "pddecision")
    other, _ = read_group_task(source_root, group, "pdfeedback")
    for key in ("trial_ids", "choice_patterns", "participant_ids", "channel_names"):
        if not np.array_equal(source[key], other[key]):
            raise ValueError(f"Decision/feedback EEG provenance differs: {group}/{key}")
    ids = tuple(map(int, source["trial_ids"]))
    if ids != sample.ids or tuple(map(str, source["choice_patterns"])) != sample.choices:
        raise ValueError(f"Model labels/order mismatch with independent EEG derivative: {group}")
    events = {}
    event_hashes = {}
    for task in ("pddecision", "pdfeedback"):
        for slot in ("S01", "S02", "S03"):
            person = f"{group}{slot}"
            path = (dataset_root / f"sub-{person}" / "eeg" /
                    f"sub-{person}_task-{task}_events.tsv")
            if not path.is_file():
                raise FileNotFoundError(f"Raw BIDS events are required: {path}")
            key = (task, slot)
            events[key] = read_bids_events(path, group, slot, task, ids)
            event_hashes[str(path)] = sha256_file(path)
    for task in ("pddecision", "pdfeedback"):
        reference = events[(task, "S01")]["onsets"]
        for slot in ("S02", "S03"):
            if not np.allclose(events[(task, slot)]["onsets"], reference, rtol=0, atol=1e-6):
                raise ValueError(f"BIDS event onset differs across three subjects: {group}/{task}")
    patterns = tuple("".join("C" if events[("pddecision", slot)]["choices"][i] == 1
                             else "D" for slot in ("S01", "S02", "S03"))
                     for i in range(len(ids)))
    feedback_patterns = tuple("".join("C" if events[("pdfeedback", slot)]["choices"][i] == 1
                                      else "D" for slot in ("S01", "S02", "S03"))
                              for i in range(len(ids)))
    if (patterns != sample.choices or feedback_patterns != sample.choices or
            not np.array_equal(behavior_labels(patterns), sample.labels)):
        raise ValueError(f"LABEL/CHOICE MISMATCH: raw BIDS events vs Transformer: {group}")
    cropped, crop = matched_three_seconds(source, "pddecision")
    times = np.asarray(cropped["time_axis_s"], dtype=float)
    if times.shape != (900,) or not np.isfinite(times).all():
        raise ValueError(f"EEG epoch clock corrupt: {group}")
    source_file_list = provenance["tasks"]["pddecision"].get("input_source_files", [])
    if len(source_file_list) != 3:
        raise ValueError(f"Expected three recorded raw EEG .set references: {group}")
    rows = []
    response_columns = sorted(set.union(*(set(v["potential_response_columns"]) for v in events.values())))
    for i, trial_id in enumerate(ids):
        rows.append({
            "group": group, "trial_id": trial_id,
            "choice_pattern_from_raw_events": patterns[i],
            "label_majority_C": int(sample.labels[i]),
            "decision_bids_onset_s": float(events[("pddecision", "S01")]["onsets"][i]),
            "feedback_bids_onset_s": float(events[("pdfeedback", "S01")]["onsets"][i]),
            "decision_crop_start_epoch_s": float(times[0]),
            "decision_crop_end_epoch_s": float(times[-1]),
            "decision_start_sample": crop["start_sample_inclusive"],
            "decision_stop_sample_exclusive": crop["end_sample_exclusive"],
            # A column *named* response_time is not enough to establish a shared clock.
            "candidate_response_time_column_present": bool(response_columns),
            "pre_choice_window_proven": False,
        })
    return rows, {
        "event_file_sha256": event_hashes,
        "epoch_time_axis_is_relative_not_validated_to_response": True,
        "source_raw_eeg_paths_from_derivative": source_file_list,
        "candidate_response_time_columns_not_independently_interpreted": response_columns,
        "decision_cropped_sample_range": [crop["start_sample_inclusive"], crop["end_sample_exclusive"]],
        "decision_epoch_relative_time_range": [float(times[0]), float(times[-1])],
        "event_onset_consistent_across_three_tsvs": True,
        "pre_choice_decoding_established": False,
        "sample_level_cross_device_synchrony_established": False,
    }


def pick_trials(n: int, count: int) -> np.ndarray:
    if count < 1 or count > n:
        raise ValueError("--recompute-trials must be between 1 and 40")
    # Spread checks through the trial sequence; the whole set can be checked with 40.
    ix = np.linspace(0, n - 1, count).round().astype(int)
    if len(set(ix)) != count:
        raise ValueError("Duplicate selected audit trials")
    return ix


def verify_plv_from_saved_eeg(source_root: Path, old_root: Path, extra_root: Path,
                              group: str, sample: tr.GroupTrials, count: int,
                              tolerance: float = 1e-6) -> list[dict]:
    """Recompute PLV after same crop, from independently saved EEG array."""
    src, _ = read_group_task(source_root, group, "pddecision")
    cropped, crop = matched_three_seconds(src, "pddecision")
    indices = pick_trials(len(sample.ids), count)
    reduced = dict(cropped)
    for key in ("eeg_volts", "trial_ids", "choice_patterns"):
        reduced[key] = np.asarray(cropped[key])[indices].copy()
    results = []
    recomputed_layers = []
    for bidx, band in enumerate(BANDS):
        root = extra_root if band in ("delta", "gamma") else old_root
        path = root / group / f"{group}_pddecision_{band}_nonfrontal_matched3s.npz"
        with np.load(path, allow_pickle=False) as z:
            old = np.asarray(z["supra"][indices], dtype=np.float64)
            if not np.array_equal(z["trial_ids"][indices], reduced["trial_ids"]):
                raise ValueError(f"Audited PLV trial IDs do not match EEG: {group}/{band}")
        calculated, metadata = (calculate_extra(reduced, band=band, channel_set="nonfrontal")
                                if band in ("delta", "gamma")
                                else calculate_plv(reduced, band=band, channel_set="nonfrontal"))
        new = np.asarray(calculated["supra"])
        if new.shape != old.shape:
            raise ValueError(f"Recomputed PLV dimension mismatch: {group}/{band}")
        difference = float(np.max(np.abs(new - old)))
        recomputed_layers.append(new)
        if not np.allclose(new, old, atol=tolerance, rtol=0):
            raise ValueError(f"EEG->PLV mismatch {group}/{band}: max_abs_diff={difference:.8g}")
        # Independently recompute the features for this band, including non-PLV summary bits.
        # Full [trial,5,48,48] stack is checked by tr.load_group's verified source loader.
        effective = int(900 - 2 * np.ceil(300 / metadata["band_hz"][0]))
        results.append({
            "group": group, "band": band,
            "recomputed_trial_ids": ",".join(map(str, np.asarray(reduced["trial_ids"]).tolist())),
            "recomputed_trial_count": count,
            "max_abs_plv_difference": difference,
            "max_abs_token_difference": "", # filled after all five bands recomputed
            "matched_samples": crop["selected_samples"],
            "effective_phase_seconds": effective / float(src["sfreq"]),
            "checked_against_provisional_eeg": True,
        })
    reconstructed_tokens = plv_to_tokens(np.stack(recomputed_layers, axis=1))
    reference_tokens = sample.features[indices]
    token_diff = np.max(np.abs(reconstructed_tokens - reference_tokens), axis=(0, 2))
    if not np.allclose(reconstructed_tokens, reference_tokens, atol=tolerance, rtol=0):
        raise ValueError(f"EEG->five-band-token mismatch {group}: max={float(np.max(token_diff))}")
    for row, diff in zip(results, token_diff):
        row["max_abs_token_difference"] = float(diff)
    return results


def replay_saved_predictions(*, original_root: Path,
                             samples: dict[str, tr.GroupTrials],
                             views: tuple[str, ...] = ("full", "inter", "within"),
                             models: tuple[str, ...] = ("transformer",),
                             heldout_groups: tuple[str, ...] | None = None,
                             tolerance: float = 2e-5) -> list[dict]:
    """Rebuild fitted train-only normalizers and replay TEST with stored weights."""
    import torch
    torch.set_num_threads(2)
    results = []
    for group in (heldout_groups if heldout_groups is not None else GROUPS):
        folder = original_root / f"heldout_{group}"
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        train, val, test = tr.fixed_group_split(group)
        if (meta.get("locked_test_group") != test or meta.get("validation_group") != val
                or tuple(meta.get("train_groups", ())) != train or
                meta.get("source_hashes") != {g: samples[g].hashes for g in GROUPS}):
            raise ValueError(f"Fold group isolation or source hashes invalid: {group}")
        with (folder / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
            predictions = list(csv.DictReader(f))
        # Every arm's trial labels must coincide exactly with independent BIDS choices.
        for row in predictions:
            i = samples[group].ids.index(int(row["trial_id"]))
            if (row["choice_pattern"] != samples[group].choices[i] or
                    int(row["true_majority_C"]) != int(samples[group].labels[i]) or
                    row["heldout_group"] != group or row["validation_group"] != val):
                raise ValueError(f"Prediction trial ID/label mismatch: {group}")
        for view in views:
            expected_train = np.concatenate([mask_view(samples[g].features, view) for g in train])
            standardizer = TrainOnlyStandardizer().fit(expected_train)
            npz = folder / f"normalizer_{view}.npz"
            with np.load(npz, allow_pickle=False) as z:
                stored_mean = z["mean"]
                stored_scale = z["scale"]
                if tuple(map(str, z["train_groups"])) != train:
                    raise ValueError(f"Normalizer trained on wrong groups: {group}/{view}")
            mean_diff = float(np.max(np.abs(stored_mean - standardizer.mean)))
            scale_diff = float(np.max(np.abs(stored_scale - standardizer.scale)))
            if not (np.allclose(stored_mean, standardizer.mean, atol=2e-6, rtol=1e-6)
                    and np.allclose(stored_scale, standardizer.scale, atol=2e-6, rtol=1e-6)):
                raise ValueError(f"Train-only normalization mismatch: {group}/{view}")
            standardized_test = standardizer.transform(mask_view(samples[group].features, view))
            for model_name in models:
                spec = meta["model_specs"][f"{model_name}_{view}"]
                if sha256_file(folder / spec["checkpoint"]) != spec["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint hash differs: {group}/{model_name}/{view}")
                state = torch.load(folder / spec["checkpoint"], map_location="cpu", weights_only=True)
                model = (SingleLayerFrequencyTransformer() if model_name == "transformer"
                         else FlattenedLinearBaseline())
                model.load_state_dict(state, strict=True)
                model.eval()
                with torch.no_grad():
                    computed = torch.softmax(model(torch.from_numpy(standardized_test).float()),
                                             dim=-1)[:, 1].numpy()
                rows = [r for r in predictions if r["model"] == model_name and r["view"] == view]
                if len(rows) != len(samples[group].ids) or len({int(r["trial_id"]) for r in rows}) != len(rows):
                    raise ValueError(f"Missing/duplicate prediction rows: {group}/{model_name}/{view}")
                stored = {int(r["trial_id"]): float(r["probability_majority_C"]) for r in rows}
                expected = np.asarray([stored[i] for i in samples[group].ids])
                error = float(np.max(np.abs(computed - expected)))
                if not np.isfinite(error) or error > tolerance:
                    raise ValueError(f"Checkpoint prediction REPLAY FAIL: {group}/{model_name}/{view}, error={error}")
                y = samples[group].labels.astype(int)
                pred = (computed >= .5).astype(int)
                tp = int(np.sum((y == 1) & (pred == 1)))
                tn = int(np.sum((y == 0) & (pred == 0)))
                fp = int(np.sum((y == 0) & (pred == 1)))
                fn = int(np.sum((y == 1) & (pred == 0)))
                results.append({"heldout_group": group, "model": model_name,
                                "view": view, "test_trials": len(rows),
                                "max_abs_prediction_difference": error,
                                "normalizer_mean_max_abs_difference": mean_diff,
                                "normalizer_scale_max_abs_difference": scale_diff,
                                "all_correctly_aligned": True,
                                "correct": tp+tn, "tp": tp, "tn": tn, "fp": fp, "fn": fn})
    return results


def write_report(*, folder: Path, trial_rows: list[dict], plv_rows: list[dict],
                 replay_rows: list[dict], summary: dict, source_hashes: dict) -> None:
    if folder.exists():
        raise FileExistsError(f"Refusing overwrite of audit: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".final-provenance-stage-", dir=folder.parent) as d:
        stage = Path(d)
        for name, columns, records in (
            ("trial_evidence.csv", TRIAL_FIELDS, trial_rows),
            ("recomputed_plv_evidence.csv", PLV_FIELDS, plv_rows),
            ("checkpoint_replay.csv", REPLAY_FIELDS, replay_rows),
        ):
            with (stage / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
                writer.writeheader()
                writer.writerows(records)
        summary = dict(summary, source_hashes=source_hashes)
        (stage / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "version": VERSION,
            "status": "PASS_TECHNICAL_PROVENANCE_BUT_PROSPECTIVE_NEURAL_CLAIM_UNVERIFIED",
            "files_sha256": {x.name: sha256_file(x) for x in stage.iterdir()},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)


def verify_report(folder: Path, source_hashes: dict, config: dict) -> None:
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "audit_summary.json").read_text(encoding="utf-8"))
    if (meta.get("version") != VERSION or summary.get("source_hashes") != source_hashes
            or summary.get("configuration") != config):
        raise ValueError(f"Existing audit config/source mismatch: {folder}")
    for filename, digest in meta["files_sha256"].items():
        if sha256_file(folder / filename) != digest:
            raise ValueError(f"Existing audit file tampered: {filename}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--old-root", type=Path, default=DEFAULT_OLD)
    p.add_argument("--extra-root", type=Path, default=DEFAULT_NEW)
    p.add_argument("--original-root", type=Path, default=tr.DEFAULT_OUTPUT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--task", choices=("pddecision",), default="pddecision")
    p.add_argument("--recompute-trials", type=int, default=2,
                   help="Number of EEG trials per group independently re-filtered for each band (1..40)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 1 <= args.recompute_trials <= 40:
        p.error("--recompute-trials must be 1..40")
    root = args.original_root / "pddecision"
    tr.summarize(root=root, require_complete=True)
    samples = {g: tr.load_group(group=g, task="pddecision",
                                old_root=args.old_root, extra_root=args.extra_root,
                                manifest_root=args.manifest_root) for g in GROUPS}
    config = {"task": "pddecision", "groups": list(GROUPS),
              "recompute_trials_per_group": args.recompute_trials,
              "views": ["full", "inter", "within"], "models": ["transformer"]}
    trial_rows, plv_rows, sources = [], [], {}
    for group in GROUPS:
        trials, group_sources = verify_bids_group(args.dataset_root, group, samples[group], args.manifest_root)
        trial_rows.extend(trials)
        sources[group] = group_sources
        plv_rows.extend(verify_plv_from_saved_eeg(args.manifest_root, args.old_root,
                                                  args.extra_root, group, samples[group],
                                                  args.recompute_trials))
        print(f"PASS {group}: raw event labels 40/40, EEG crop 300:1200, "
              f"recomputed {args.recompute_trials} trials x 5 bands")
    replay_rows = replay_saved_predictions(original_root=root, samples=samples)
    print(f"PASS: {len(replay_rows)} transformer checkpoint/view replay comparisons")
    pooled_replay = {}
    for view in ("full", "inter", "within"):
        selected = [r for r in replay_rows if r["model"] == "transformer" and r["view"] == view]
        if len(selected) != 11:
            raise ValueError(f"Missing independent held-out fold replay: {view}")
        tp, tn, fp, fn = (sum(int(r[k]) for r in selected) for k in ("tp", "tn", "fp", "fn"))
        pooled_replay[view] = {
            "trials": tp+tn+fp+fn, "correct": tp+tn,
            "accuracy": (tp+tn)/(tp+tn+fp+fn),
            "balanced_accuracy": .5*(tp/(tp+fn) + tn/(tn+fp)),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }
        print(f"  REPLAY transformer {view:6s}: {tp+tn}/{tp+tn+fp+fn} correct, "
              f"accuracy={pooled_replay[view]['accuracy']:.4f}, "
              f"pooled_BA={pooled_replay[view]['balanced_accuracy']:.4f}")
    hashes = {"raw_event_hashes": {g: sources[g]["event_file_sha256"] for g in GROUPS},
              "model_fold_manifests": {g: sha256_file(root / f"heldout_{g}" / "manifest.json") for g in GROUPS},
              "source_trial_network_hashes": {g: samples[g].hashes for g in GROUPS}}
    summary = {"version": VERSION, "configuration": config,
               "total_trials_with_raw_event_label_match": len(trial_rows),
               "number_of_plv_band_group_checks": len(plv_rows),
               "number_of_checkpoint_replays": len(replay_rows),
               "pooled_heldout_transformer_replay": pooled_replay,
               "max_abs_plv_difference": max(float(x["max_abs_plv_difference"]) for x in plv_rows),
               "max_abs_recomputed_token_difference": max(float(x["max_abs_token_difference"]) for x in plv_rows),
               "max_abs_checkpoint_probability_difference": max(float(x["max_abs_prediction_difference"]) for x in replay_rows),
               "check_results": {
                   "trial_ID_choice_label_from_original_BIDS": "PASS",
                   "all_five_PLV_networks_and_source_hashes": "PASS",
                   "independent_recalculation_of_selected_EEG_PLV": "PASS",
                   "all_replayed_Transformer_predictions": "PASS",
                   "train_only_normalization": "PASS",
                   "independent_choice_C_D_codebook_validation": "NOT_ESTABLISHED_BY_THIS_AUDIT",
                   "event_anchor_corresponds_to_response_clock": "NOT_ESTABLISHED",
                   "all_EEG_samples_precede_choice": "NOT_ESTABLISHED",
                   "cross_device_sample_synchronization": "NOT_ESTABLISHED",
                   "neural_origin_of_behavior_decoding": "NOT_ESTABLISHED",
               },
               "scientific_interpretation": (
                   "This verifies numerical reconstruction, exact BIDS event/Trial alignment and "
                   "saved checkpoint reproduction. It does NOT validate that decision EEG precedes "
                   "the behavioral response or that PLV measures neural cooperation. "
                   "The 1=C/2=D codebook is inherited from the dataset loader and needs independent documentation."
               )}
    destination = args.output_root / args.task / "aggregate"
    if args.dry_run:
        print("DRY RUN: all checks completed; no audit output written")
    elif destination.exists() and args.resume:
        verify_report(destination, hashes, config)
        print(f"SKIP: verified existing audit report: {destination}")
    else:
        write_report(folder=destination, trial_rows=trial_rows, plv_rows=plv_rows,
                     replay_rows=replay_rows, summary=summary, source_hashes=hashes)
        print(f"SUCCESS: technical provenance audit saved -> {destination}")
    print("RESULT: checked real event labels, EEG->PLV, and frozen-checkpoint replay")
    print("LIMITATION: EEG-before-choice timing, choice codebook, and between-device synchrony remain UNVERIFIED")


if __name__ == "__main__":
    main()

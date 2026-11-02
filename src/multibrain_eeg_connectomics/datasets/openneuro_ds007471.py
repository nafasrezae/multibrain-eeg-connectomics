"""Read-only, metadata-first adapter for OpenNeuro ds007471 (Joint Agency).

Original .vhdr/.vmrk/.eeg files are NEVER changed. BrainVision sidecars
containing corrected *file references only* are written under outputs/.
The raw binary remains in its original location and is opened lazily.

Important: channel identity is inferred from the actual ``_L``/``_R``
suffixes in the recording, NOT from assumed first/last 32 channel order.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PairPaths:
    pair_id: int
    vhdr: Path
    vmrk: Path
    eeg: Path


@dataclass
class PairRecording:
    pair_id: int
    raw: Any  # mne.io.BaseRaw; kept optional until an actual recording is opened
    left_picks: tuple[int, ...]
    right_picks: tuple[int, ...]
    electrode_names: tuple[str, ...]
    repaired_vhdr: Path


def discover_pairs(root: Path) -> tuple[list[PairPaths], dict[str, list[str]]]:
    """Identify complete triplets and missing files among immediate sub-* dirs."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    available: list[PairPaths] = []
    missing: dict[str, list[str]] = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not re.fullmatch(r"sub-\d+", folder.name):
            continue
        pair_id = int(folder.name[4:])
        stem = folder / "eeg" / f"{folder.name}_task-jointaction_eeg"
        paths = PairPaths(pair_id, stem.with_suffix(".vhdr"),
                          stem.with_suffix(".vmrk"), stem.with_suffix(".eeg"))
        absent = [p.name for p in (paths.vhdr, paths.vmrk, paths.eeg)
                  if not p.is_file() or p.stat().st_size == 0]
        if absent:
            missing[folder.name] = absent
        else:
            available.append(paths)
    return available, missing


def _replace_reference(content: bytes, key: str, reference: str) -> bytes:
    """Patch exactly one INI reference without re-encoding other header bytes."""
    if "\n" in reference or "\r" in reference:
        raise ValueError("Invalid newline in BrainVision reference.")
    try:
        value = reference.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Invalid BrainVision reference encoding.") from exc
    pattern = re.compile(
        rb"(?im)^([ \t]*" + key.encode("ascii") + rb"[ \t]*=[ \t]*)[^\r\n]*"
    )
    result, count = pattern.subn(lambda match: match.group(1) + value,
                                 content, count=1)
    if count != 1:
        raise ValueError(f"Missing {key}= in BrainVision sidecar.")
    return result


def prepare_referenced_sidecars(
    paths: PairPaths,
    *,
    output_root: Path,
) -> Path:
    """Make small corrected sidecar COPIES; keep original binary untouched.

    References are relative to the copies, so no 8 GB EEG file is duplicated.
    """
    outdir = Path(output_root).expanduser().resolve() / f"sub-{paths.pair_id:02d}"
    outdir.mkdir(parents=True, exist_ok=True)
    vhdr_copy = outdir / paths.vhdr.name
    vmrk_copy = outdir / paths.vmrk.name

    binary_reference = os.path.relpath(paths.eeg.resolve(), outdir)
    marker_reference = vmrk_copy.name

    fixed_header = _replace_reference(paths.vhdr.read_bytes(),
                                      "DataFile", binary_reference)
    fixed_header = _replace_reference(fixed_header,
                                      "MarkerFile", marker_reference)
    fixed_markers = _replace_reference(paths.vmrk.read_bytes(),
                                       "DataFile", binary_reference)

    # Refuse to overwrite unexpected files in the derived location.
    for destination, content in ((vhdr_copy, fixed_header),
                                 (vmrk_copy, fixed_markers)):
        if destination.exists():
            if destination.read_bytes() != content:
                raise FileExistsError(
                    f"Existing derived sidecar differs: {destination}. "
                    "Choose a different --sidecar-root."
                )
        else:
            destination.write_bytes(content)
    return vhdr_copy


def _is_eeg_electrode(label: str) -> bool:
    """Conservative exclusion of auxiliary/non-scalp signals by channel name."""
    return not label.upper().startswith(
        ("VEOG", "HEOG", "EOG", "REF", "ECG", "EKG", "EMG", "GND")
    )


def paired_channel_indices(
    channel_names: list[str],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """Match homologous L/R scalp electrodes, preserving actual raw order.

    No inference is made from index ranges. Unpaired or non-EEG channels
    are excluded rather than silently interpreted as cortex channels.
    """
    indices: dict[str, dict[str, int]] = {"L": {}, "R": {}}
    for idx, name in enumerate(channel_names):
        match = re.fullmatch(r"(.+)_([LR])", name.strip(), flags=re.I)
        if not match:
            continue
        base, side = match.group(1), match.group(2).upper()
        if not _is_eeg_electrode(base):
            continue
        canonical = base.upper()
        if canonical in indices[side]:
            raise ValueError(f"Duplicate {side} electrode: {base}")
        indices[side][canonical] = idx

    common = tuple(label for label in indices["L"] if label in indices["R"])
    if len(common) < 2:
        raise ValueError(
            "Fewer than two matched L/R scalp electrodes were identified; "
            "inspect the original header manually."
        )
    left = tuple(indices["L"][label] for label in common)
    right = tuple(indices["R"][label] for label in common)
    return left, right, common


def open_pair_metadata(
    paths: PairPaths,
    *,
    sidecar_root: Path,
) -> PairRecording:
    """Open BrainVision metadata/events without loading continuous EEG into RAM."""
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError(
            "MNE-Python is needed. In the project root run: "
            "python3 -m pip install -e ."
        ) from exc

    fixed_vhdr = prepare_referenced_sidecars(paths, output_root=sidecar_root)
    raw = mne.io.read_raw_brainvision(fixed_vhdr, preload=False, verbose="ERROR")

    if len(raw.ch_names) != 64:
        raise ValueError(
            f"Expected 64 recorded channels for pair {paths.pair_id}; "
            f"found {len(raw.ch_names)}."
        )

    left, right, common = paired_channel_indices(raw.ch_names)
    return PairRecording(
        pair_id=paths.pair_id,
        raw=raw,
        left_picks=left,
        right_picks=right,
        electrode_names=common,
        repaired_vhdr=fixed_vhdr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("v1.0.0"))
    parser.add_argument("--pair", type=int, default=1)
    parser.add_argument(
        "--sidecar-root", type=Path,
        default=Path("outputs/dataset_inventory/brainvision_sidecars"),
    )
    args = parser.parse_args()

    available, missing = discover_pairs(args.dataset_root)
    print("Complete pair recordings:", len(available))
    print("Complete pair IDs:", [p.pair_id for p in available])
    print("Missing/incomplete pair folders:", missing)

    matching = [paths for paths in available if paths.pair_id == args.pair]
    if not matching:
        raise SystemExit(f"Pair {args.pair} has no complete BrainVision triplet.")

    result = open_pair_metadata(matching[0], sidecar_root=args.sidecar_root)
    raw = result.raw
    print("\nSUCCESS: read-only BrainVision metadata opened.")
    print("Pair:", result.pair_id)
    print("Sampling frequency (Hz):", raw.info["sfreq"])
    print("Total original channels:", len(raw.ch_names))
    print("First 6 raw channel names:", raw.ch_names[:6])
    print("Last 6 raw channel names:", raw.ch_names[-6:])
    print("Matched scalp electrodes per brain:", len(result.electrode_names))
    print("Matched electrode labels:", result.electrode_names)
    print("Left raw indices (first 6):", result.left_picks[:6])
    print("Right raw indices (first 6):", result.right_picks[:6])
    print("Samples in recording:", raw.n_times)
    print("Annotation count:", len(raw.annotations))
    print("Annotation examples:", list(raw.annotations.description[:12]))
    print("Derived header copy:", result.repaired_vhdr)
    print("Original dataset changed: NO")
    print("Raw signal preloaded: NO")


if __name__ == "__main__":
    main()

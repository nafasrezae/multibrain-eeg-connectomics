#!/usr/bin/env python3
"""Read-only EEG dataset readiness audit.

Checks actual EEG payload availability, DataLad symlinks,
subject/pair directories and a representative BrainVision header.
No signal arrays are loaded.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOTS = {
    "ds007822": Path("Prisoner's Dilemma EEG Dataset"),
    "ds007471": Path("v1.0.0"),
}

EEG_SUFFIXES = {".set", ".fdt", ".vhdr", ".vmrk", ".eeg"}

OUTPUT = Path(
    "outputs/dataset_inventory/dataset_readiness.json"
)


def status(path: Path) -> str:
    if path.is_symlink():
        if path.is_file():
            return "symlink_content_available"
        return "symlink_target_missing"

    if path.is_file():
        return "regular_file_available"

    return "not_available"


def inspect_brainvision_header(path: Path) -> dict:
    """Read only the small .vhdr text file."""

    header = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    properties = {}
    channels = []

    for line in header.splitlines():
        line = line.strip()

        if "=" not in line or line.startswith(";"):
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        channel_match = re.fullmatch(r"Ch(\d+)", key)

        if channel_match:
            channels.append({
                "index": int(channel_match.group(1)),
                "name": value.split(",", 1)[0].strip(),
            })
        else:
            properties[key] = value

    sampling_interval = properties.get("SamplingInterval")
    sampling_rate = None

    if sampling_interval:
        try:
            interval = float(sampling_interval)
            if interval > 0:
                sampling_rate = 1_000_000.0 / interval
        except ValueError:
            pass

    companion_files = {}

    for key in ("DataFile", "MarkerFile"):
        filename = properties.get(key)

        if filename:
            candidate = path.parent / filename

            companion_files[key] = {
                "path": str(candidate),
                "status": status(candidate),
            }

    return {
        "header": str(path),
        "declared_channels": properties.get("NumberOfChannels"),
        "parsed_channel_count": len(channels),
        "sampling_rate_hz": sampling_rate,
        "data_orientation": properties.get("DataOrientation"),
        "binary_format": properties.get("BinaryFormat"),
        "first_channels": channels[:6],
        "last_channels": channels[-6:],
        "companion_files": companion_files,
    }


def inspect_dataset(dataset_id: str, root: Path) -> dict:
    if not root.is_dir():
        return {
            "dataset_id": dataset_id,
            "exists": False,
        }

    root = root.resolve()

    # Only immediate subject/pair directories are counted.
    subject_directories = sorted(
        path for path in root.iterdir()
        if path.is_dir() and path.name.startswith("sub-")
    )

    counts = Counter()
    examples = {}
    vhdr_candidates = []

    # Inspect EEG-directory entries, including broken symlinks.
    for path in sorted(root.glob("sub-*/eeg/*")):
        suffix = path.suffix.lower()

        if suffix not in EEG_SUFFIXES:
            continue

        state = status(path)
        counts[(suffix, state)] += 1

        key = f"{suffix}:{state}"

        examples.setdefault(key, [])
        if len(examples[key]) < 4:
            examples[key].append(
                str(path.relative_to(root))
            )

        if suffix == ".vhdr" and path.is_file():
            vhdr_candidates.append(path)

    description = {}

    description_path = root / "dataset_description.json"

    if description_path.is_file():
        description = json.loads(
            description_path.read_text(encoding="utf-8")
        )

    report = {
        "dataset_id": dataset_id,
        "root": str(root),
        "exists": True,
        "dataset_name": description.get("Name"),
        "bids_version": description.get("BIDSVersion"),
        "subject_or_pair_directory_count": len(
            subject_directories
        ),
        "directory_examples": [
            p.name for p in subject_directories[:8]
        ],
        "eeg_file_status_counts": {
            f"{suffix}:{state}": count
            for (suffix, state), count in sorted(counts.items())
        },
        "eeg_file_examples": examples,
        "brainvision_example": None,
    }

    if vhdr_candidates:
        report["brainvision_example"] = (
            inspect_brainvision_header(vhdr_candidates[0])
        )

    return report


def main() -> None:
    reports = [
        inspect_dataset(dataset_id, root)
        for dataset_id, root in ROOTS.items()
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(
            {"datasets": reports},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for report in reports:
        print()
        print("=" * 65)
        print("DATASET:", report["dataset_id"])
        print("=" * 65)

        if not report["exists"]:
            print("Directory not found.")
            continue

        print("Name:", report["dataset_name"])
        print(
            "Subject/pair directories:",
            report["subject_or_pair_directory_count"]
        )
        print(
            "Examples:",
            report["directory_examples"]
        )

        print()
        print("EEG file status:")

        for name, count in report[
            "eeg_file_status_counts"
        ].items():
            print(f"  {name}: {count}")

        print()
        print("File examples:")

        for category, paths in report[
            "eeg_file_examples"
        ].items():
            print(" ", category)
            for path in paths[:2]:
                print("    ", path)

        header = report["brainvision_example"]

        if header:
            print()
            print("Representative BrainVision header:")
            print("  Header:", header["header"])
            print(
                "  Declared channels:",
                header["declared_channels"]
            )
            print(
                "  Parsed channels:",
                header["parsed_channel_count"]
            )
            print(
                "  Sampling frequency:",
                header["sampling_rate_hz"]
            )
            print(
                "  First channels:",
                header["first_channels"]
            )
            print(
                "  Last channels:",
                header["last_channels"]
            )
            print(
                "  Companion files:",
                header["companion_files"]
            )

    print()
    print("SUCCESS: dataset readiness audit complete.")
    print("Report:", OUTPUT.resolve())


if __name__ == "__main__":
    main()

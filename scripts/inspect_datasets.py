#!/usr/bin/env python3
"""Read-only inventory of local EEG hyperscanning datasets."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

EEG_EXTENSIONS = {
    ".set",
    ".fdt",
    ".vhdr",
    ".vmrk",
    ".eeg",
    ".edf",
    ".bdf",
    ".cnt",
    ".fif",
    ".xdf",
    ".npy",
    ".npz",
    ".mat",
}

ARCHIVE_EXTENSIONS = {
    ".zip",
    ".tar",
    ".gz",
    ".7z",
}

SKIP_DIRECTORIES = {
    ".git",
    "__MACOSX",
    "__pycache__",
    ".venv",
}

METADATA_SUFFIXES = (
    "participants.tsv",
    "sessions.tsv",
    "events.tsv",
    "channels.tsv",
    "electrodes.tsv",
    "coordsystem.json",
    "scans.tsv",
    "_eeg.json",
    "dataset_description.json",
)


def inspect_directory(
    root: Path,
    max_examples: int,
) -> dict:

    result = {
        "directory": str(root.resolve()),
        "exists": root.is_dir(),
        "total_files": 0,
        "total_bytes": 0,
        "file_extensions": {},
        "eeg_files": {},
        "metadata_files": [],
        "archive_files": [],
        "subject_ids": [],
        "top_level_entries": [],
        "errors": [],
    }

    if not root.is_dir():
        return result

    result["top_level_entries"] = sorted(
        item.name
        for item in root.iterdir()
    )[:100]

    extensions = Counter()
    eeg_counts = Counter()
    eeg_examples = {}
    metadata_examples = []
    archive_examples = []
    subjects = set()

    def record_error(error):
        result["errors"].append(str(error))

    for current, directories, filenames in os.walk(
        root,
        followlinks=False,
        onerror=record_error,
    ):
        directories[:] = [
            name
            for name in directories
            if name not in SKIP_DIRECTORIES
            and not (Path(current) / name).is_symlink()
        ]

        for filename in filenames:
            path = Path(current) / filename

            if path.is_symlink():
                continue

            try:
                size = path.stat().st_size
            except OSError as error:
                record_error(error)
                continue

            relative = path.relative_to(root)
            relative_text = relative.as_posix()

            result["total_files"] += 1
            result["total_bytes"] += size

            extension = path.suffix.lower() or "[no extension]"
            extensions[extension] += 1

            for part in relative.parts:
                if part.startswith("sub-") and len(part) > 4:
                    subjects.add(part)

            if extension in EEG_EXTENSIONS:
                eeg_counts[extension] += 1

                examples = eeg_examples.setdefault(
                    extension, []
                )

                if len(examples) < max_examples:
                    examples.append(relative_text)

            if filename.lower().endswith(METADATA_SUFFIXES):
                if len(metadata_examples) < max_examples * 5:
                    metadata_examples.append(relative_text)

            if extension in ARCHIVE_EXTENSIONS:
                if len(archive_examples) < max_examples:
                    archive_examples.append(relative_text)

    result["file_extensions"] = dict(
        sorted(extensions.items())
    )

    result["eeg_files"] = {
        extension: {
            "count": count,
            "examples": eeg_examples.get(extension, []),
        }
        for extension, count in sorted(eeg_counts.items())
    }

    result["metadata_files"] = metadata_examples
    result["archive_files"] = archive_examples
    result["subject_ids"] = sorted(subjects)

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=[
            Path("Prisoner's Dilemma EEG Dataset"),
            Path("v1.0.0"),
        ],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/dataset_inventory/dataset_inventory.json"
        ),
    )

    parser.add_argument(
        "--max-examples",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if args.max_examples < 1:
        parser.error("--max-examples must be positive")

    inventories = [
        inspect_directory(root, args.max_examples)
        for root in args.roots
    ]

    report = {
        "schema_version": 1,
        "mode": "read_only_file_inventory",
        "datasets": inventories,
    }

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for item in inventories:
        print()
        print("=" * 65)
        print("DIRECTORY:", item["directory"])
        print("=" * 65)

        print("Exists:", item["exists"])
        print("Total files:", item["total_files"])
        print("Total size (GB):", round(
            item["total_bytes"] / (1024 ** 3), 3
        ))

        print("Top-level entries:")
        for name in item["top_level_entries"][:20]:
            print("  ", name)

        print("EEG file formats:")
        if not item["eeg_files"]:
            print("   No recognized EEG files found.")

        for extension, details in item["eeg_files"].items():
            print(
                f"  {extension}: {details['count']} files"
            )
            for example in details["examples"][:4]:
                print("    ", example)

        print("Subject directories found:",
              len(item["subject_ids"]))

        print("Metadata examples:")
        for path in item["metadata_files"][:12]:
            print("  ", path)

        print("Archive examples:")
        for path in item["archive_files"][:5]:
            print("  ", path)

        if item["errors"]:
            print("Filesystem errors:", item["errors"][:5])

    print()
    print("SUCCESS: read-only dataset inventory completed.")
    print("Report:", output.resolve())


if __name__ == "__main__":
    main()

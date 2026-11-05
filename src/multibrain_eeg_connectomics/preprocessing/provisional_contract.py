"""Shared on-disk contract for UNREVIEWED exploratory EEG/PLV derivatives."""
from __future__ import annotations

import hashlib
from pathlib import Path

TASKS = ("pddecision", "pdfeedback")
POLICY = "v1_eye0_p95_provisional"
STATUS = "PROVISIONAL_ICA_UNREVIEWED_EXPLORATORY_ONLY"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

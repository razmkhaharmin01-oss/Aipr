"""D-207.5: conservation interface (deferred to the GPU/Colab path).

Per D-207 the per-position evolutionary conservation (conditional entropy of
the ESM-2 wild-type distribution) requires torch, which the analysis sandbox
does not have.  The module therefore defines ONLY the interface: the runner
accepts a precomputed CSV (protein_id, seq_idx, conservation) produced by
the Colab notebook path; without that file the feature is honestly NaN with
conservation_source = "deferred_colab".  NO local proxy is fabricated.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

DEFERRED = "deferred_colab"
FILE_SOURCE = "file"


def load_conservation(path: Path) -> tuple[dict[tuple[str, int], float], str, int]:
    """Load the optional conservation CSV.

    Returns (values, source, n_rows).  A missing file yields
    ({}, DEFERRED, 0).  Rows with a non-finite or out-of-range value are
    rejected (ValueError) rather than silently dropped — a corrupted
    conservation file must fail loudly.
    """
    if not path.exists():
        return {}, DEFERRED, 0
    values: dict[tuple[str, int], float] = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            key = (row["protein_id"].strip(), int(row["seq_idx"]))
            val = float(row["conservation"])
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"conservation out of [0,1] for {key}: {val}")
            values[key] = val
    return values, FILE_SOURCE, len(values)

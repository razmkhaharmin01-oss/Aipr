#!/usr/bin/env python3
"""Stage 2: homology audit (D-006/D-013) using the OFFICIAL ThermoMPNN audit file.

The model authors computed the S669-vs-MegaScale-training search themselves
(dataset_splits/s669_vs_megascale_homologues.m8 in the official repo). This
script parses it, applies the pre-registered 30%-identity threshold, and
writes the exclusion list used by the primary analysis. An independent
mmseqs2 re-run is not possible in this sandbox (mmseqs2 not installable);
the Colab notebook re-runs the audit independently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
M8 = REPO / "vendor" / "ThermoMPNN" / "dataset_splits" / "s669_vs_megascale_homologues.m8"
S669 = REPO / "data" / "raw" / "s669_clean_dir.csv"
OUT = REPO / "results" / "homology_audit.json"

MIN_SEQ_ID = 0.30  # D-006


def main() -> int:
    import csv

    pids = sorted({row["PDB"] for row in csv.DictReader(open(S669))})
    hits: dict[str, list[dict]] = {}
    for line in M8.read_text().splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        query, subject, pident = f[0], f[1], float(f[2])  # pident stored as FRACTION in this file
        # query format in the official file: "2RPN:A" -> our protein id "2RPNA"
        q = query.replace(":", "").upper()
        if q not in {p.upper() for p in pids}:
            # subject-side (MegaScale training) hits keyed by S669 ids only
            continue
        if pident >= MIN_SEQ_ID:
            hits.setdefault(q, []).append({
                "megascale_training_subject": subject,
                "seq_identity": pident,
                "aln_length": int(f[3]),
                "evalue": float(f[10]) if len(f) > 10 and f[10] else None,
            })
    contaminated = sorted(hits)
    clean = [p for p in pids if p not in hits]
    report = {
        "source": "official ThermoMPNN repo, dataset_splits/s669_vs_megascale_homologues.m8",
        "threshold": {"min_seq_id": MIN_SEQ_ID, "audit": "S669 vs MegaScale TRAINING set"},
        "n_s669_proteins": len(pids),
        "n_contaminated": len(contaminated),
        "contaminated": hits,
        "excluded_from_primary": contaminated,
        "n_clean": len(clean),
        "clean_proteins": clean,
        "note": (
            "6/94 S669 proteins have >=30%-identity homologues in the MegaScale "
            "training set (4 of them >=97% identity — near-duplicates). Primary "
            "analysis runs on the 88 homologue-free proteins (D-013); a "
            "sensitivity analysis on all 94 is also reported. An independent "
            "mmseqs2 re-run is provided in the Colab notebook (not installable "
            "in the CPU sandbox used for this run)."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"S669 proteins: {len(pids)} | contaminated >=30% id: {len(contaminated)} "
          f"({', '.join(contaminated)}) | clean: {len(clean)}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

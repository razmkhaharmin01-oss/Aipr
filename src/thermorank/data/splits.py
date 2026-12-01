"""Protein-level splits and contamination guards (hard project rules).

D-009: a protein never appears in two evaluation groups — splits are made
on proteins, never on mutations.

D-006: a 30%-identity homology audit (mmseqs2) must pass before any claim
about "unseen proteins"; the audit runs automatically when sequences and
mmseqs2 are available (Colab/Kaggle) and is reported PENDING otherwise.
"""
from __future__ import annotations

import logging
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..config import RANDOM_SEED
from .records import MutationRecord

log = logging.getLogger("thermorank.splits")


def proteins_of(records) -> set[str]:
    """Unique protein ids present in records (dicts or MutationRecords)."""
    out: set[str] = set()
    for r in records:
        pid = r["protein_id"] if isinstance(r, dict) else r.protein_id
        if pid:
            out.add(pid)
    return out


def protein_level_split(
    records: list[MutationRecord],
    cal_frac: float = 0.3,
    seed: int = RANDOM_SEED,
    min_per_group: int = 2,
) -> tuple[list[MutationRecord], list[MutationRecord]]:
    """Split unique PROTEINS (not mutations) into calibration and test pools.

    Deterministic for a fixed seed. Raises ValueError when there are too
    few proteins to keep both groups non-trivial.
    """
    proteins = sorted(proteins_of(records))
    if len(proteins) < 2 * min_per_group:
        raise ValueError(f"protein_level_split needs >= {2 * min_per_group} proteins, got {len(proteins)}")
    rng = random.Random(seed)
    shuffled = proteins[:]
    rng.shuffle(shuffled)
    n_cal = max(min_per_group, int(round(len(shuffled) * cal_frac)))
    n_cal = min(n_cal, len(shuffled) - min_per_group)
    cal_ids = set(shuffled[:n_cal])
    test_ids = set(shuffled[n_cal:])
    cal = [r for r in records if r.protein_id in cal_ids]
    test = [r for r in records if r.protein_id in test_ids]
    log.info(
        "protein-level split: %d proteins -> cal %d proteins / %d mutations, "
        "test %d proteins / %d mutations (seed=%s, cal_frac=%.2f)",
        len(proteins), len(cal_ids), len(cal), len(test_ids), len(test), seed, cal_frac,
    )
    return cal, test


def assert_protein_disjoint(*groups, names: list[str] | None = None) -> None:
    """Raise ValueError if any protein appears in more than one group (D-009)."""
    sets = [proteins_of(g) for g in groups]
    names = names or [f"group_{i}" for i in range(len(groups))]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sorted(sets[i] & sets[j])
            if overlap:
                raise ValueError(f"protein leakage between {names[i]} and {names[j]}: {overlap}")


def homology_audit(
    groups: dict[str, list],
    sequences: dict[str, str] | None = None,
    min_seq_id: float = 0.30,
    coverage: float = 0.80,
) -> dict:
    """Audit contamination between named groups (D-006).

    1) exact protein-id overlap — always computed;
    2) 30%-identity sequence audit with mmseqs2 — computed only when
       sequences are provided AND mmseqs2 is installed; otherwise PENDING.

    Any PENDING audit must be completed (Colab/Kaggle) before making
    "unseen protein" claims in the final report.
    """
    group_ids = {name: proteins_of(recs) for name, recs in groups.items()}
    names = list(groups)
    overlaps: dict[str, list[str]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = sorted(group_ids[a] & group_ids[b])
            if ov:
                overlaps[f"{a}|{b}"] = ov
    report: dict = {
        "exact_id_overlaps": overlaps,
        "exact_id_audit": "OK" if not overlaps else "CONTAMINATION",
    }
    if sequences is None:
        report["identity_audit"] = "PENDING (no sequences provided)"
        return report
    mmseqs = shutil.which("mmseqs")
    if mmseqs is None:
        report["identity_audit"] = (
            "PENDING (mmseqs2 not installed in this environment; required by "
            "D-006 before final claims — run on Colab/Kaggle)"
        )
        return report
    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "all.fasta"
        with fasta.open("w") as fh:
            for pid, seq in sequences.items():
                fh.write(f">{pid}\n{seq}\n")
        subprocess.run(
            [mmseqs, "easy-cluster", str(fasta), str(Path(tmp) / "res"), str(Path(tmp) / "tmp"),
             "--min-seq-id", str(min_seq_id), "-c", str(coverage)],
            check=True, capture_output=True, text=True,
        )
        rep_of: dict[str, str] = {}
        with (Path(tmp) / "res_cluster.tsv").open() as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2:
                    rep_of[parts[1]] = parts[0]
        group_reps = {name: {rep_of.get(p, p) for p in group_ids[name]} for name in names}
        cross: dict[str, dict] = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = group_reps[a] & group_reps[b]
                if shared:
                    members = sorted(p for p in rep_of if rep_of[p] in shared)
                    cross[f"{a}|{b}"] = {"n_clusters": len(shared), "proteins": members}
        report["identity_audit"] = {
            "status": "OK" if not cross else "CONTAMINATION",
            "min_seq_id": min_seq_id,
            "coverage": coverage,
            "cross_group": cross or {},
        }
    return report

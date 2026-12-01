"""Protein-level splits + contamination guards (D-006/D-009)."""
import pytest

from thermorank.data.records import MutationRecord
from thermorank.data.splits import (assert_protein_disjoint, homology_audit,
                                    protein_level_split, proteins_of)


def _recs():
    out = []
    for p in range(8):
        for m in range(3):
            out.append(MutationRecord(f"P{p}", f"A{m+1}G", -1.0))
    return out


def test_split_is_protein_level_and_deterministic():
    recs = _recs()
    cal1, test1 = protein_level_split(recs, cal_frac=0.5, seed=42)
    cal2, test2 = protein_level_split(recs, cal_frac=0.5, seed=42)
    assert {r.key for r in cal1} == {r.key for r in cal2}
    assert_protein_disjoint(cal1, test1, names=["cal", "test"])
    assert not (proteins_of(cal1) & proteins_of(test1))


def test_split_too_few_proteins_raises():
    with pytest.raises(ValueError):
        protein_level_split(_recs()[:3], cal_frac=0.5)


def test_assert_protein_disjoint_raises_on_leakage():
    cal = [MutationRecord("P1", "A1G", -1.0)]
    test = [MutationRecord("P1", "A2G", -1.0), MutationRecord("P2", "A3G", -1.0)]
    with pytest.raises(ValueError, match="leakage"):
        assert_protein_disjoint(cal, test, names=["cal", "test"])


def test_homology_audit_exact_id_overlap():
    a = [MutationRecord("P1", "A1G", -1.0), MutationRecord("P2", "A2G", -1.0)]
    b = [MutationRecord("P2", "A3G", -1.0)]
    rep = homology_audit({"eval": a, "train": b})
    assert rep["exact_id_audit"] == "CONTAMINATION"
    assert rep["exact_id_overlaps"]["eval|train"] == ["P2"]


def test_homology_audit_mmseqs_pending_without_binary(monkeypatch):
    import shutil as _sh
    monkeypatch.setattr(_sh, "which", lambda name: None)
    a = [MutationRecord("P1", "A1G", -1.0)]
    b = [MutationRecord("P9", "A2G", -1.0)]
    rep = homology_audit({"eval": a, "train": b}, sequences={"P1": "MKT"})
    assert rep["exact_id_audit"] == "OK"
    assert "PENDING" in str(rep["identity_audit"])

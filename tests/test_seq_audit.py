"""V2 stage 2 tests: internal homology audit (D-201) + cluster split (D-202)."""
import pytest

from thermorank.data.seq_audit import (audit_split_crossings,
                                       build_homology_graph,
                                       cluster_aware_split,
                                       connected_components,
                                       extract_chain_sequence,
                                       is_homologous, make_aligner,
                                       pairwise_identity)


# --------------------------------------------------------------- helpers
def _atom(serial, name, res, chain, resseq, x, y, z, element, hetatm=False):
    rec = "HETATM" if hetatm else "ATOM  "
    return (f"{rec}{serial:5d} {name:>4s} {res:>3s} {chain:1s}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {element:>2s}")


TEST_PDB = "\n".join([
    "HEADER    TEST",
    _atom(1, " N  ", "GLY", "A", 1, 0.0, 0.0, 0.0, "N"),
    _atom(2, " CA ", "GLY", "A", 1, 1.0, 0.0, 0.0, "C"),
    _atom(3, " N  ", "ALA", "A", 2, 2.0, 0.0, 0.0, "N"),
    _atom(4, " CA ", "ALA", "A", 2, 3.0, 0.0, 0.0, "C"),
    _atom(5, " SD ", "MSE", "A", 3, 4.0, 0.0, 0.0, "S", hetatm=True),
    _atom(6, " CA ", "MSE", "A", 3, 5.0, 0.0, 0.0, "C", hetatm=True),
    _atom(7, " O  ", "HOH", "A", 4, 9.0, 9.0, 9.0, "O", hetatm=True),
    _atom(8, " OXT", "SO4", "A", 5, 8.0, 8.0, 8.0, "O", hetatm=True),
    _atom(9, " N  ", "LYS", "B", 1, 0.0, 1.0, 0.0, "N"),
]) + "\n"

SEQ1 = "MKTAYIAKQRQISFVKSHFSRQLEERLELIEGLKDHKLTGIAKLI"   # 45 aa
SEQ2 = "MKTAYIAKQRQISFVKSHFSRQLEERLELIEGLKDHKLTGCAKLI"   # 2 subs -> ~0.96
SEQ3 = "WWWWCCCSSSSHHHHQQQQWWWWCCCSSSSHHHHQQQQPPPPY"     # unrelated


# --------------------------------------------------------------- sequences
def test_extract_chain_sequence(tmp_path):
    p = tmp_path / "t.pdb"
    p.write_text(TEST_PDB)
    assert extract_chain_sequence(p, "A") == "GAM"   # MSE->M, HOH/SO4 skipped
    assert extract_chain_sequence(p, "B") == "K"


def test_extract_chain_sequence_missing_chain(tmp_path):
    p = tmp_path / "t.pdb"
    p.write_text(TEST_PDB)
    with pytest.raises(KeyError):
        extract_chain_sequence(p, "Z")


# --------------------------------------------------------------- alignment
def test_pairwise_identity_identical():
    aln = make_aligner()
    st = pairwise_identity(aln, SEQ1, SEQ1)
    assert st["identity"] == pytest.approx(1.0)
    assert st["coverage"] == pytest.approx(1.0)


def test_pairwise_identity_unrelated_not_homologous():
    aln = make_aligner()
    st = pairwise_identity(aln, SEQ1, SEQ3)
    assert not is_homologous(st)


def test_pairwise_identity_close_homologue():
    aln = make_aligner()
    st = pairwise_identity(aln, SEQ1, SEQ2)
    assert st["identity"] >= 0.9
    assert st["coverage"] == pytest.approx(1.0)
    assert is_homologous(st)


def test_pairwise_identity_empty_sequence():
    st = pairwise_identity(make_aligner(), "", SEQ1)
    assert st["identity"] == 0.0 and st["coverage"] == 0.0


# --------------------------------------------------------------- graph
def test_build_homology_graph_edges():
    seqs = {"A1": SEQ1, "B1": SEQ2, "C1": SEQ3}
    adj, pair_stats, n_pairs = build_homology_graph(seqs)
    assert n_pairs == 3
    assert adj["A1"] == {"B1"} and adj["B1"] == {"A1"}
    assert adj["C1"] == set()                      # low coverage -> no edge
    assert ("A1", "B1") in pair_stats              # edge also reported
    # near-miss reporting floor: identity >= 0.25 AND coverage >= 0.5;
    # SEQ1 vs SEQ3 is 33% identity over 21% coverage -> not stored
    for near in (("A1", "C1"), ("B1", "C1")):
        assert near not in pair_stats


# --------------------------------------------------------------- clusters
def test_connected_components():
    ids = ["A", "B", "C", "D", "E"]
    adj = {"A": {"B"}, "B": {"A"}, "C": {"D"}, "D": {"C"}, "E": set()}
    comps = connected_components(ids, adj)
    assert comps == [{"A", "B"}, {"C", "D"}, {"E"}]


def test_audit_split_crossings():
    adj = {"A": {"B"}, "B": {"A"}, "C": {"D"}, "D": {"C"}, "E": set()}
    rows = audit_split_crossings(cal_ids=["A", "C"], test_ids=["B", "D", "E"], adjacency=adj)
    assert rows == [{"cal": "A", "test": "B"}, {"cal": "C", "test": "D"}]


# ------------------------------------------------------- cluster split rule
def _world_singletons(n=30, muts=10):
    counts = {f"P{i:02d}": muts for i in range(n)}
    comps = [{f"P{i:02d}"} for i in range(n)]
    return counts, comps


def test_cluster_split_deterministic_and_balanced():
    counts, comps = _world_singletons(30, 10)
    cal1, test1, info1 = cluster_aware_split(counts, comps)
    cal2, test2, info2 = cluster_aware_split(counts, comps)
    assert cal1 == cal2 and test1 == test2          # deterministic (seed=42)
    assert not (cal1 & test2) and cal1 | test2 == set(counts)
    total = sum(counts.values())
    assert 0.30 <= info1["cal_mutation_share"] <= 0.55
    assert info1["cal_mutations"] >= round(0.30 * total)
    assert len(cal1) >= 8 and info1["cal_mutations"] >= 50


def test_cluster_split_never_breaks_components():
    # 40 proteins in 20 homologous pairs; whole pairs must stay together
    counts = {f"P{i:02d}": 12 for i in range(40)}
    comps = [{f"P{i:02d}", f"P{i+1:02d}"} for i in range(0, 40, 2)]
    cal, test, info = cluster_aware_split(counts, comps)
    assert info["cal_mutation_share"] >= 0.30
    for comp in comps:
        side = ("cal" if comp <= cal else "test")
        assert all((p in cal) == (side == "cal") for p in comp)


def test_cluster_split_giant_component_goes_to_test():
    counts = {f"P{i:02d}": 4 for i in range(25)}          # 25 x 4 = 100
    counts.update({f"G{i:02d}": 40 for i in range(5)})     # giant: 200 > 40% x 300
    comps = [{f"P{i:02d}"} for i in range(25)] + [{f"G{i:02d}" for i in range(5)}]
    cal, test, info = cluster_aware_split(counts, comps)
    assert all(f"G{i:02d}" in test for i in range(5))       # giant -> test, whole
    assert info["n_giant_components"] == 1
    assert info["cal_mutations"] >= round(0.30 * 300)


def test_cluster_split_refuses_when_granularity_too_coarse():
    # cal_frac=0.5 with 30/30/40-mutation components: any two exceed 55%
    counts = {f"A{i:02d}": 3 for i in range(10)}
    counts.update({f"B{i:02d}": 3 for i in range(10)})
    counts.update({f"C{i:02d}": 4 for i in range(10)})
    comps = [{f"A{i:02d}" for i in range(10)},
             {f"B{i:02d}" for i in range(10)},
             {f"C{i:02d}" for i in range(10)}]
    with pytest.raises(ValueError, match="granularity|lopsided"):
        cluster_aware_split(counts, comps, cal_frac=0.5)


def test_cluster_split_refuses_below_viability_floor():
    # only 6 proteins in cal reach the target -> below the 8-protein floor
    counts = {f"P{i:02d}": 10 for i in range(6)}
    comps = [{f"P{i:02d}"} for i in range(6)]
    with pytest.raises(ValueError, match="viability|fragile"):
        cluster_aware_split(counts, comps)


def test_cluster_split_rejects_bad_components():
    counts = {"A": 10, "B": 10}
    with pytest.raises(ValueError, match="exactly"):
        cluster_aware_split(counts, [{"A"}])       # B missing from components


# ------------------------------------------------------- integration
def test_graph_to_split_end_to_end():
    seqs = {"A1": SEQ1, "B1": SEQ2, "C1": SEQ3, "D1": SEQ3[:20] + SEQ1[:20]}
    adj, _, _ = build_homology_graph(seqs)
    comps = connected_components(sorted(seqs), adj)
    # A1~B1 homologous; C1 and D1 unrelated to everything (and to each other)
    assert {"A1", "B1"} in comps
    crossings = audit_split_crossings(["A1", "C1"], ["B1", "D1"], adj)
    assert crossings == [{"cal": "A1", "test": "B1"}]
    # toy world: viability floors explicitly relaxed for this unit test
    cal, test, info = cluster_aware_split(
        {p: 10 for p in seqs}, comps,
        min_cal_proteins=2, min_cal_mutations=10)
    # no homologous pair may cross after the cluster-aware split
    assert not audit_split_crossings(sorted(cal), sorted(test), adj)

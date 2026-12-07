"""Internal (all-vs-all) homology audit for S669 chains — V2 stage 2 (D-201/D-202).

mmseqs2 is not installable in the CPU sandbox (V1 finding, D-013/D-016), so
this module implements the pre-registered documented substitute: Smith-
Waterman local alignment over ALL pairs of the 88 homologue-free S669
proteins (D-013), with the same primary threshold convention as D-006
(identity >= 0.30 AND coverage >= 0.80). An independent mmseqs2 re-run is
delivered in the V2 Colab notebook (stage 7).

Sequence convention (D-201.1): observed standard residues of the TARGET
chain (S669 5-char protein ids are PDB4 + chain letter), in residue order,
from the official experimental RCSB PDB file. MSE is mapped to M; all other
non-standard residues, HETATM ligands and waters are skipped; unmodeled
(missing) residues are simply absent — the same convention as PDB-derived
FASTA fed to mmseqs2 pipelines.

Per-pair definitions (D-201.3):
    aligned_length = total aligned columns in the best local alignment
    identity       = matching columns / aligned_length
    coverage       = aligned_length / min(len(A), len(B))

Determinism: the audit path contains no randomness anywhere.
"""
from __future__ import annotations

import logging
import random

from ..config import AA3_TO_AA1

log = logging.getLogger("thermorank.data.seq_audit")

# Non-standard residue names mapped into the one-letter alphabet (D-201.1).
AA3_EXTRA: dict[str, str] = {"MSE": "M"}

# Primary homology threshold convention (D-006 / D-201.4).
MIN_SEQ_ID: float = 0.30
MIN_COVERAGE: float = 0.80
# Reporting-only secondary identity thresholds (D-202.5); coverage fixed.
SECONDARY_IDS: tuple[float, ...] = (0.40, 0.50, 0.90)

# Cluster-aware split rule constants (D-202).
CLUSTER_CAL_FRAC: float = 0.30
CLUSTER_GIANT_FRAC: float = 0.40
CLUSTER_HARD_MAX_FRAC: float = 0.55
CLUSTER_MIN_CAL_PROTEINS: int = 8
CLUSTER_MIN_CAL_MUTATIONS: int = 50
CLUSTER_SEED: int = 42


# --------------------------------------------------------------- sequences
def extract_chain_sequence(pdb_path, chain_id: str) -> str:
    """One-letter sequence of the standard residues observed in a PDB chain.

    MSE -> M; waters/ligands/other modified residues are skipped. Missing
    (unmodeled) residues are absent from the output (documented convention).
    """
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("s", str(pdb_path))
    model = structure[0]
    if chain_id not in model:
        raise KeyError(f"chain {chain_id!r} not found in {pdb_path}")
    out: list[str] = []
    for res in model[chain_id]:
        name = res.get_resname().upper()
        if name in AA3_EXTRA:
            out.append(AA3_EXTRA[name])
        elif res.id[0] == " " and name in AA3_TO_AA1:
            out.append(AA3_TO_AA1[name])
    return "".join(out)


# --------------------------------------------------------------- alignment
def make_aligner():
    """Local-aligner (Smith-Waterman, BLOSUM62, BLAST-style gap penalties)."""
    from Bio import Align
    from Bio.Align import substitution_matrices

    a = Align.PairwiseAligner()
    a.mode = "local"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score = -11.0
    a.extend_gap_score = -1.0
    return a


def pairwise_identity(aligner, seq_a: str, seq_b: str) -> dict:
    """Local-alignment identity/coverage statistics for two sequences.

    Returns {"identity", "coverage", "aligned_length", "matches"};
    empty alignments give all zeros (unrelated sequences). JSON-safe types.
    """
    zeros = {"identity": 0.0, "coverage": 0.0, "aligned_length": 0, "matches": 0}
    if not seq_a or not seq_b:
        return dict(zeros)
    alignments = aligner.align(seq_a, seq_b)
    if len(alignments) == 0:
        return dict(zeros)
    blocks = alignments[0].aligned  # (2, n_segments, 2) start/end pairs
    if blocks.shape[1] == 0:
        return dict(zeros)
    matches = 0
    aligned_len = 0
    for k in range(blocks.shape[1]):
        s, e = int(blocks[0, k, 0]), int(blocks[0, k, 1])
        t = int(blocks[1, k, 0])
        aligned_len += e - s
        matches += sum(1 for i in range(e - s) if seq_a[s + i] == seq_b[t + i])
    identity = matches / aligned_len if aligned_len else 0.0
    coverage = aligned_len / min(len(seq_a), len(seq_b))
    return {"identity": float(identity), "coverage": float(coverage),
            "aligned_len": int(aligned_len), "matches": int(matches)}


def is_homologous(stats: dict, min_id: float = MIN_SEQ_ID,
                  min_cov: float = MIN_COVERAGE) -> bool:
    """True when the pair passes the pre-registered primary threshold."""
    return (stats["identity"] >= min_id) and (stats["coverage"] >= min_cov)


def build_homology_graph(sequences: dict[str, str], aligner=None,
                        min_id: float = MIN_SEQ_ID,
                        min_cov: float = MIN_COVERAGE,
                        report_id_floor: float = 0.25,
                        report_cov_floor: float = 0.50):
    """All-vs-all audit over ``sequences`` (no prefilter — D-201.2).

    Returns ``(adjacency, pair_stats, n_pairs)`` where ``adjacency`` maps
    protein -> set of homologous proteins (edges at the primary threshold)
    and ``pair_stats`` keeps pairs with identity >= report_id_floor AND
    coverage >= report_cov_floor for transparent near-miss reporting
    (tiny unrelated local alignments are not stored).
    """
    aligner = aligner or make_aligner()
    ids = sorted(sequences)
    adjacency: dict[str, set[str]] = {p: set() for p in ids}
    pair_stats: dict[tuple[str, str], dict] = {}
    n_pairs = 0
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            n_pairs += 1
            st = pairwise_identity(aligner, sequences[a], sequences[b])
            if st["identity"] >= report_id_floor and st["coverage"] >= report_cov_floor:
                pair_stats[(a, b)] = st
            if is_homologous(st, min_id, min_cov):
                adjacency[a].add(b)
                adjacency[b].add(a)
    return adjacency, pair_stats, n_pairs


# --------------------------------------------------------------- clusters
def connected_components(ids, adjacency: dict[str, set[str]]) -> list[set[str]]:
    """Connected components of the homology graph (deterministic order)."""
    seen: set[str] = set()
    comps: list[set[str]] = []
    for start in sorted(ids):
        if start in seen:
            continue
        comp, stack = set(), [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            comp.add(node)
            for nxt in sorted(adjacency.get(node, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(comp)
    return comps


def audit_split_crossings(cal_ids, test_ids, adjacency) -> list[dict]:
    """Homologous pairs (edges) crossing the cal/test partition.

    Deterministic order: sorted by (cal protein, test protein).
    """
    cal, test = set(cal_ids), set(test_ids)
    out = []
    for a in sorted(cal):
        for b in sorted(test):
            if b in adjacency.get(a, ()):
                out.append({"cal": a, "test": b})
    return out


# ------------------------------------------------------- cluster split rule
def cluster_aware_split(protein_mutation_counts: dict[str, int],
                        components: list[set[str]],
                        cal_frac: float = CLUSTER_CAL_FRAC,
                        giant_frac: float = CLUSTER_GIANT_FRAC,
                        hard_max_frac: float = CLUSTER_HARD_MAX_FRAC,
                        min_cal_proteins: int = CLUSTER_MIN_CAL_PROTEINS,
                        min_cal_mutations: int = CLUSTER_MIN_CAL_MUTATIONS,
                        seed: int = CLUSTER_SEED):
    """Pre-registered D-202 cluster-aware split (whole components only).

    Mechanical rule, seed=42: (a) components holding more than
    ``giant_frac`` of all mutations go entirely to TEST (documented
    deviation); (b) remaining components are deterministically shuffled
    and greedily added to CAL until cal reaches ``cal_frac`` of all
    mutations; (c) the rest go to TEST. Components are never broken, so
    no homologous pair can cross partitions by construction.

    Raises ValueError (no silent fallback) when cluster granularity makes a
    usable cal impossible: cal mutation share > hard_max_frac, or below the
    minimum-protein/minimum-mutation viability floor.
    """
    total = sum(protein_mutation_counts.values())
    if total <= 0:
        raise ValueError("cluster_aware_split needs positive total mutations")
    target = int(round(cal_frac * total))

    comps = []
    for c in components:
        muts = sum(protein_mutation_counts.get(p, 0) for p in c)
        comps.append({"proteins": set(c), "muts": muts, "key": min(c)})
    if sum(c["muts"] for c in comps) != total:
        raise ValueError("components must partition all proteins exactly")

    cal_ids: set[str] = set()
    test_ids: set[str] = set()
    giants: list[list[str]] = []
    for comp in comps:
        if comp["muts"] > giant_frac * total:
            test_ids |= comp["proteins"]
            giants.append(sorted(comp["proteins"]))

    rest = [c for c in comps if c["muts"] <= giant_frac * total]
    order = list(range(len(rest)))
    random.Random(seed).shuffle(order)
    cal_muts = 0
    for idx in order:
        if cal_muts >= target:
            break
        cal_ids |= rest[idx]["proteins"]
        cal_muts += rest[idx]["muts"]
    for comp in rest:
        test_ids |= comp["proteins"] - cal_ids

    cal_share = cal_muts / total
    if cal_share > hard_max_frac:
        raise ValueError(
            f"cluster granularity makes a <= {hard_max_frac:.0%} cal impossible "
            f"(achieved {cal_share:.1%}); D-202 refuses rather than silently "
            "producing a lopsided split")
    if len(cal_ids) < min_cal_proteins or cal_muts < min_cal_mutations:
        raise ValueError(
            f"cal below viability floor (proteins {len(cal_ids)} < "
            f"{min_cal_proteins} or mutations {cal_muts} < {min_cal_mutations}); "
            "D-202 refuses rather than silently producing a fragile split")

    info = {
        "rule": "D-202 cluster-aware split (seed=%s, cal_frac=%.2f)" % (seed, cal_frac),
        "n_components": len(comps),
        "n_giant_components": len(giants),
        "giant_components": giants,
        "target_cal_mutations": target,
        "cal_mutations": cal_muts,
        "cal_mutation_share": round(cal_share, 4),
        "test_mutations": total - cal_muts,
        "cal_proteins": sorted(cal_ids),
        "test_proteins": sorted(test_ids),
    }
    return cal_ids, test_ids, info

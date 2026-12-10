"""D-205.3: the eight pre-registered structural features (WT structure only).

ALL features are raw geometric / table-lookup quantities measured on the
wild-type PDB chain (heavy atoms only; hydrogens stripped for consistency
across X-ray and NMR depositions). No side-chain rebuilding, no biological
interpretation embedded in any feature (labels like "buried hydrophobic
core" live in documentation only, never in feature values).

Scope (D-205.3): same-chain environment only. Inter-chain contacts, het
ligands and solvent are excluded from every count; isolated-chain SASA is
computed by passing the Biopython Chain entity to Shrake-Rupley.

Reference tables (verified against fetched sources; see DECISIONS D-205):
  * TIEN_MAX_ASA — theoretical MaxASA (A^2), Tien et al. 2013,
    PLoS ONE 8(11):e80635, theoretical column.
  * ZAMYATNIN_VOLUME — residue volumes (A^3), Zamyatnin 1972,
    Prog Biophys Mol Biol 24:107-123, Table II (as tabulated by IMGT).
  * HB_DONORS / HB_ACCEPTORS — side-chain H-bonding heavy-atom capacity;
    an explicit documented DESIGN choice (not a literature claim).
  * EXPECTED_HEAVY_ATOMS — expected heavy-atom count per residue
    (backbone N/CA/C/O + side chain) for the completeness diagnostic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from Bio.PDB import NeighborSearch, PDBParser, ShrakeRupley

from .mapping import parse_ss_records

# --- pre-registered constant tables (D-205.3) --------------------------------
TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

ZAMYATNIN_VOLUME: dict[str, float] = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# side-chain heavy atoms able to donate / accept an H-bond (design table)
HB_DONORS: dict[str, int] = {
    "A": 0, "R": 3, "N": 1, "D": 0, "C": 1, "Q": 1, "E": 0, "G": 0,
    "H": 1, "I": 0, "L": 0, "K": 1, "M": 0, "F": 0, "P": 0, "S": 1,
    "T": 1, "W": 1, "Y": 1, "V": 0,
}
HB_ACCEPTORS: dict[str, int] = {
    "A": 0, "R": 0, "N": 1, "D": 2, "C": 0, "Q": 1, "E": 2, "G": 0,
    "H": 2, "I": 0, "L": 0, "K": 0, "M": 0, "F": 0, "P": 0, "S": 1,
    "T": 1, "W": 0, "Y": 1, "V": 0,
}

# expected heavy atoms per residue: backbone (N, CA, C, O = 4) + side chain
EXPECTED_HEAVY_ATOMS: dict[str, int] = {
    "G": 4, "A": 5, "S": 6, "C": 6, "P": 7, "T": 7, "V": 7, "M": 8,
    "N": 8, "D": 8, "L": 8, "I": 8, "Q": 9, "E": 9, "K": 9, "H": 10,
    "F": 11, "R": 11, "Y": 12, "W": 14,
}

NEIGHBOR_CUTOFF_A = 8.0    # F3: distinct neighbour residues
PACKING_CUTOFF_A = 5.0     # F4: neighbouring heavy atoms
HBOND_CUTOFF_A = 3.5       # F7: N/O - N/O distance-only criterion
BACKBONE_ATOMS = {"N", "CA", "C", "O"}

FEATURE_VERSION = 1


# --- table-lookup features (independent of the structure) --------------------
def volume_delta(wt: str, mt: str) -> float:
    """F5: dvol = V(mt) - V(wt) in A^3 (Zamyatnin 1972, Table II)."""
    return ZAMYATNIN_VOLUME[mt] - ZAMYATNIN_VOLUME[wt]


def hbond_capacity_delta(wt: str, mt: str) -> int:
    """F8: change in side-chain donor+acceptor heavy-atom count (mt - wt)."""
    return (HB_DONORS[mt] + HB_ACCEPTORS[mt]) - (HB_DONORS[wt] + HB_ACCEPTORS[wt])


def clash_risk(rel_sasa: float, dvol: float) -> float:
    """F6 (heuristic): max(0, dvol) * (1 - rel_sasa).

    Volume increase in a buried environment — an explicitly documented
    heuristic WITHOUT side-chain rebuilding. Never call it a computed
    steric clash.
    """
    if not math.isfinite(rel_sasa):
        return math.nan
    return max(0.0, dvol) * (1.0 - rel_sasa)


def _is_heavy(atom) -> bool:
    return (atom.element or "").strip().upper() not in {"H", "D"}


@dataclass(frozen=True)
class ResidueFeatures:
    """The per-WT-residue measured quantities (shared by its mutations)."""

    abs_sasa: float          # A^2, Biopython Shrake-Rupley, isolated chain
    rel_sasa: float          # fraction of Tien theoretical MaxASA
    ss_class: str            # helix | sheet | other (author annotations)
    n_neighbors_8a: int
    n_atoms_5a: int
    hbond_wt: int
    n_heavy_atoms: int
    res_complete: bool


class ChainContext:
    """Heavy-atom environment of one PDB chain for feature measurement.

    Deterministic: pure parsing + fixed-cutoff geometric queries. Atoms with
    alternate locations are represented by Biopython's DisorderedAtom
    representatives (documented Biopython behaviour). Hydrogens/deuteriums
    are detached; non-standard HET residues (except MSE) are removed so
    SASA, packing and H-bond counts all share the SAME atom set: the
    standard (+ MSE) residues of the isolated target chain.
    """

    def __init__(self, pdb_path, chain_id: str):
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("ctx", str(pdb_path))
        model = structure[0]
        if chain_id not in model:
            raise ValueError(f"chain {chain_id!r} not in {pdb_path}")
        chain = model[chain_id]

        # 1. detach hydrogens/deuteriums and non-MSE hetero residues
        for res in list(chain):
            if res.id[0] != " " and res.resname.strip() != "MSE":
                chain.detach_child(res.id)
                continue
            for name in [a.get_id() for a in res]:
                if not _is_heavy(res[name]):
                    res.detach_child(name)
        self.residues = list(chain)  # standard + MSE, file order

        # 2. isolated-chain SASA (once per chain; residue.sasa in A^2)
        self.sasa_engine = ShrakeRupley()
        self.sasa_ok = True
        try:
            self.sasa_engine.compute(chain, level="R")
        except Exception:  # noqa: BLE001 — recorded, never patched
            self.sasa_ok = False

        # 3. neighbour search over the same heavy-atom set
        atoms = [a for r in self.residues for a in r.get_atoms()]
        self.ns = NeighborSearch(atoms)

        # 4. author SS annotations (filtered to this chain, (num, code) pairs)
        helix_trip, sheet_trip, self.ss_records_present = parse_ss_records(pdb_path)
        self._helix = {(n, c) for (ch, n, c) in helix_trip if ch == chain_id}
        self._sheet = {(n, c) for (ch, n, c) in sheet_trip if ch == chain_id}

        # 5. author-number lookup: (resnum, icode) -> residue
        self.by_author = {(r.id[1], r.id[2]): r for r in self.residues}

    # ------------------------------------------------------------------
    def residue_at(self, author_num: int, icode: str):
        """Biopython residue for an author number / insertion code."""
        return self.by_author.get((author_num, icode if icode else " "))

    def ss_of(self, author_num: int, icode: str) -> str:
        """Author-annotated SS class; helix wins over sheet on conflict.

        Matches the residue's (number, icode) against the expanded HELIX /
        SHEET ranges of THIS chain; an insertion-coded residue is also tried
        against the plain code of its base number.
        """
        code = icode if icode not in ("", " ") else ""
        candidates = {(author_num, code)} if code else {(author_num, "")}
        if candidates & self._helix:
            return "helix"
        if candidates & self._sheet:
            return "sheet"
        return "other"

    # ------------------------------------------------------------------
    def measure(self, residue, wt_letter: str) -> ResidueFeatures:
        """All per-residue geometric measurements (D-205.3)."""
        atoms = [a for a in residue.get_atoms() if _is_heavy(a)]
        # F1: relative SASA (abs SASA already attached by compute above)
        if self.sasa_ok and hasattr(residue, "sasa"):
            abs_sasa = float(residue.sasa)
            rel_sasa = abs_sasa / TIEN_MAX_ASA[wt_letter]
        else:
            abs_sasa = rel_sasa = math.nan

        # F3 / F4: per-atom queries unioned over the residue's heavy atoms
        near_res, near_atoms = set(), []
        for a in atoms:
            for r in self.ns.search(a.coord, NEIGHBOR_CUTOFF_A, level="R"):
                if r is not residue:
                    near_res.add(r.id)
            for at in self.ns.search(a.coord, PACKING_CUTOFF_A, level="A"):
                if at.get_parent() is not residue:
                    near_atoms.append(at)

        # F7: side-chain N/O within 3.5 A of other residues' N/O atoms
        sc_polar = [a for a in atoms
                    if (a.element or "").strip().upper() in {"N", "O"}
                    and a.get_id() not in BACKBONE_ATOMS]
        hb = 0
        for a in sc_polar:
            for at in self.ns.search(a.coord, HBOND_CUTOFF_A, level="A"):
                if at.get_parent() is not residue and \
                        (at.element or "").strip().upper() in {"N", "O"}:
                    hb += 1

        n_heavy = len(atoms)
        complete = n_heavy >= EXPECTED_HEAVY_ATOMS[wt_letter]
        return ResidueFeatures(
            abs_sasa=abs_sasa, rel_sasa=rel_sasa,
            ss_class=self.ss_of(residue.id[1], residue.id[2]),
            n_neighbors_8a=len(near_res), n_atoms_5a=len(near_atoms),
            hbond_wt=hb, n_heavy_atoms=n_heavy, res_complete=bool(complete),
        )

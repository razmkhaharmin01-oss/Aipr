"""D-207.2: HETATM ligand inventory, fixed-table classification, distances.

Pre-registered in DECISIONS.md D-207 (2026-12-12, before implementation).
Scope: contextual descriptors of the MUTATION SITE from the deposited WT
structure. This is NOT activity prediction; ligand proximity does not imply
functional relevance (explicit limitation, D-207).

Mechanical rules (all tables fixed and documented in D-207):
  * HETATM lines parsed at the official fixed columns (resName 18-20,
    chainID 22, resSeq 23-26, iCode 27, x/y/z 31-54, altLoc 17,
    element 77-78; element inferred from the atom name if the file omits it).
  * Waters and chain-modified amino acids are NOT ligands (polymer
    constituents); everything else in HETATM is a het group.
  * A group is a COFACTOR if its resName is in COFACTORS; a METAL if any of
    its atoms' element is in METAL_ELEMENTS; otherwise OTHER_HET.
  * BUFFER groups (crystallization/buffer agents + halide ions) are removed
    ONLY from the nobuf variant of the distance, never silently from d_lig.
  * Atoms: heavy only (H/D stripped); alternate locations use the blank or
    'A' representative; occupancy is NOT filtered (documented).
  * Distances are computed to HETATM atoms in ANY chain (no biological
    assembly reconstruction; crystallographic neighbours may appear).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# --- pre-registered fixed tables (D-207.2) -----------------------------------
WATERS = {"HOH", "DOD", "WAT"}

# chain-modified amino acids: part of the polymer, not ligands
MODIFIED_RESIDUES = {
    "MSE", "PTR", "SEP", "TPO", "CSO", "CME", "CSD", "KCX", "LLP",
    "MLY", "SEC", "PCA", "DAL", "CSX", "OCS",
}

# common enzyme cofactors (documented design table; not exhaustive)
COFACTORS = {
    "ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "NAD", "NADP", "NAI",
    "FAD", "FMN", "COA", "ACO", "PLP", "SAM", "SAH", "THP", "TPP",
    "PQQ", "BH4", "BIO", "HEM", "HEA",
}

# crystallization / buffer agents (removed only from the nobuf distance)
BUFFER_AGENTS = {
    "GOL", "EDO", "PEG", "PGE", "PE4", "PG4", "SO4", "PO4", "CIT",
    "ACY", "ACT", "MES", "TRS", "EPE", "HEPES", "MPD", "ETH", "IPA",
    "BME", "DMS", "IMD",
}

# halide ions: treated as buffer-like (excluded from nobuf only)
HALIDES = {"CL", "BR", "I", "F", "FL"}

# chemical-element classification of metals (periodic-table metals;
# metalloids excluded).  Single/multi-atom ions classified by atom element.
METAL_ELEMENTS = {
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR",
    "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "RB", "SR", "Y",
    "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
    "CS", "BA", "LA", "CE", "PR", "ND", "PM", "SM", "EU", "GD", "TB",
    "DY", "HO", "ER", "TM", "YB", "LU", "HF", "TA", "W", "RE", "OS",
    "IR", "PT", "AU", "HG", "TL", "PB", "BI", "FR", "RA", "AC", "TH",
    "PA", "U", "NP", "PU",
}

LIGAND_NEIGHBOR_CUTOFF_A = 8.0   # n_lig_groups_8a


@dataclass(frozen=True)
class HetAtom:
    resname: str
    chain: str
    resseq: int
    icode: str
    element: str
    xyz: tuple[float, float, float]
    group: int   # index into the group key list (see HetInventory)


@dataclass(frozen=True)
class GroupInfo:
    key: tuple[str, int, str, str]   # (chain, resseq, icode, resname)
    resname: str
    cls: str                        # cofactor | metal | other_het
    is_buffer: bool
    has_metal_atom: bool


def _element_of(name_field: str, element_field: str) -> str:
    """Element from cols 77-78; fall back to the standard atom-name rule."""
    el = element_field.strip().upper()
    if el:
        return el
    nm = name_field.strip()
    if not nm:
        return ""
    # standard inference: two-letter element if the name (minus digits)
    # begins with two letters; one-letter otherwise
    letters = nm.rstrip("0123456789")
    if len(letters) >= 2 and letters[:2].isalpha() and not nm[0].isdigit():
        return letters[:2].upper()
    return letters[:1].upper()


def classify_group(resname: str, has_metal_atom: bool) -> tuple[str, bool]:
    """(class, is_buffer) for a non-water, non-modres het group."""
    if resname in COFACTORS:
        cls = "cofactor"
    elif has_metal_atom:
        cls = "metal"
    else:
        cls = "other_het"
    is_buffer = resname in BUFFER_AGENTS or resname in HALIDES
    return cls, is_buffer


class HetInventory:
    """All HETATM ligand atoms of one deposited file (any chain).

    Deterministic: fixed-column parsing + the D-207 classification tables.
    Waters/modified residues are excluded at parse time; everything else
    keeps both buffer and non-buffer views (no silent dropping).
    """

    def __init__(self, pdb_path):
        self.atoms: list[HetAtom] = []
        self.groups: dict[tuple[str, int, str, str], GroupInfo] = {}
        group_index: dict[tuple[str, int, str, str], int] = {}
        metal_flags: dict[tuple[str, int, str, str], bool] = {}
        with open(pdb_path) as fh:
            for line in fh:
                if not line.startswith("HETATM"):
                    continue
                resname = line[17:20].strip().upper()
                if resname in WATERS or resname in MODIFIED_RESIDUES:
                    continue
                altloc = line[16]
                if altloc not in (" ", "A"):
                    continue  # documented: blank/'A' representative only
                element = _element_of(line[12:16], line[76:78])
                if element in {"H", "D", ""}:
                    continue  # heavy atoms only
                try:
                    xyz = (float(line[30:38]), float(line[38:46]),
                           float(line[46:54]))
                except ValueError:
                    continue
                chain = line[21]
                icode = line[26] if line[26] not in (" ", "") else ""
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                key = (chain, resseq, icode, resname)
                group_index.setdefault(key, len(group_index))
                metal_flags[key] = metal_flags.get(key, False) or \
                    element in METAL_ELEMENTS
                self.atoms.append(HetAtom(
                    resname=resname, chain=chain, resseq=resseq,
                    icode=icode, element=element, xyz=xyz,
                    group=group_index[key]))
        for key, idx in group_index.items():
            cls, is_buffer = classify_group(key[3], metal_flags[key])
            self.groups[key] = GroupInfo(key=key, resname=key[3], cls=cls,
                                         is_buffer=is_buffer,
                                         has_metal_atom=metal_flags[key])
        self.group_list = [None] * len(group_index)
        for key, idx in group_index.items():
            self.group_list[idx] = self.groups[key]

    # ------------------------------------------------------------------
    def _min_distance(self, residue_atoms, keep) -> tuple[float, object]:
        """Min heavy-atom distance + the nearest atom (or (nan, None))."""
        best, best_atom = math.inf, None
        for at in self.atoms:
            if not keep(at):
                continue
            for rxyz in residue_atoms:
                d = math.dist(at.xyz, rxyz)
                if d < best:
                    best, best_atom = d, at
        return (best, best_atom) if best_atom is not None else (math.nan, None)

    def ligand_distance(self, residue_atoms) -> tuple[float, str, str, bool]:
        """(d_lig_min, nearest_ligand, class, is_cofactor) over all ligands."""
        d, at = self._min_distance(residue_atoms, lambda a: True)
        if at is None:
            return math.nan, "", "none", False
        g = self.group_list[at.group]
        return d, g.resname, g.cls, g.cls == "cofactor"

    def ligand_distance_nobuf(self, residue_atoms) -> float:
        """d_lig_nobuf_min: buffer/halide groups removed (documented view)."""
        d, _ = self._min_distance(
            residue_atoms, lambda a: not self.group_list[a.group].is_buffer)
        return d

    def metal_distance(self, residue_atoms) -> tuple[float, str]:
        """(d_metal_min, nearest_metal_resname) over METAL-ELEMENT atoms."""
        d, at = self._min_distance(
            residue_atoms, lambda a: a.element in METAL_ELEMENTS)
        return (d, at.resname) if at is not None else (math.nan, "")

    def ligand_groups_within(self, residue_atoms,
                             cutoff: float = LIGAND_NEIGHBOR_CUTOFF_A) -> int:
        """Distinct non-water/non-modres ligand groups with any heavy atom
        within `cutoff` of the mutation site."""
        seen = set()
        for at in self.atoms:
            for rxyz in residue_atoms:
                if math.dist(at.xyz, rxyz) <= cutoff:
                    seen.add(at.group)
                    break
        return len(seen)

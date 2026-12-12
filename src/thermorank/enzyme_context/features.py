"""D-207.3: per-mutation enzyme-context features on the WT structure.

Composes the D-207 pre-registered components:
  * HetInventory (ligands.py)  — distances/classification to HETATM groups;
  * SITE records  (sites.py)   — depositor binding-site annotations;
  * ChainContext  (D-205)      — identical target-chain residue lookup.

Explicit scope statement (D-207): contextual DESCRIPTORS of the mutation
site.  This is NOT activity prediction, and ligand proximity does not imply
functional relevance.  Apo structures yield NaN (recorded, never imputed).
Distances reach HETATM atoms in ANY chain without biological-assembly
reconstruction (crystallographic neighbours may appear — documented).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from Bio.PDB import PDBParser

from ..structural_analysis import ChainContext
from .ligands import HetInventory
from .sites import parse_site_records

_FEATURE_VERSION = 1


@dataclass(frozen=True)
class EnzymeFeatures:
    d_lig_min_a: float               # A, nan if the file has no ligand
    d_lig_nobuf_min_a: float         # A, nan if no non-buffer ligand
    nearest_ligand: str              # "" when none
    nearest_ligand_class: str        # cofactor | metal | other_het | none
    nearest_ligand_is_cofactor: bool
    d_metal_min_a: float             # A, nan if no metal atom
    nearest_metal: str               # "" when none
    n_lig_groups_8a: int
    site_member: bool
    d_site_min_a: float              # A, nan if no SITE records/atoms


def _is_heavy(atom) -> bool:
    return (atom.element or "").strip().upper() not in {"H", "D"}


class EnzymeContext:
    """One deposited structure: ligands + SITE annotations + target chain.

    Deterministic: pure fixed-column parsing + fixed tables + Biopython
    lookups.  SITE entries that reference residues absent from the
    coordinate block are counted in `n_site_entries_unresolved` (never
    patched); `site_entries_present` reports whether the file has SITE
    records at all.
    """

    feature_version = _FEATURE_VERSION

    def __init__(self, pdb_path, chain_id: str):
        # target-chain residue lookup — the SAME machinery as D-205
        self.chain_ctx = ChainContext(pdb_path, chain_id)
        # ligand inventory (raw HETATM, any chain)
        self.het = HetInventory(pdb_path)
        # SITE annotations (chain-agnostic entries)
        self.site_entries, self.site_entries_present = \
            parse_site_records(pdb_path)
        self.n_site_entries_unresolved = 0
        self._site_residue_atoms: list[tuple[float, float, float]] = []
        if self.site_entries_present:
            structure = PDBParser(QUIET=True).get_structure("s", str(pdb_path))
            model = structure[0]
            by_key: dict[tuple[str, int, str], list] = {}
            for chain in model:
                for res in chain:
                    icode = res.id[2] if res.id[2] not in (" ", "") else ""
                    key = (res.resname.strip().upper(), res.id[1], icode)
                    by_key.setdefault(key, []).append(res)
            for key in self.site_entries:
                residues = by_key.get(key)
                if not residues:
                    self.n_site_entries_unresolved += 1
                    continue
                for res in residues:
                    for at in res.get_atoms():
                        if _is_heavy(at):
                            self._site_residue_atoms.append(
                                tuple(float(c) for c in at.coord))

    # ------------------------------------------------------------------
    def residue_at(self, author_num: int, icode: str):
        """Biopython residue for an author number / insertion code."""
        return self.chain_ctx.residue_at(author_num, icode)

    def measure(self, residue) -> EnzymeFeatures:
        """All D-207 enzyme-context measurements for one WT residue."""
        xyzs = [tuple(float(c) for c in a.coord)
                for a in residue.get_atoms() if _is_heavy(a)]
        d_lig, near, cls, is_cof = self.het.ligand_distance(xyzs)
        d_nobuf = self.het.ligand_distance_nobuf(xyzs)
        d_metal, near_metal = self.het.metal_distance(xyzs)
        n_groups = self.het.ligand_groups_within(xyzs)

        site_member = False
        d_site = math.nan
        icode = residue.id[2] if residue.id[2] not in (" ", "") else ""
        site_member = (residue.resname.strip().upper(), residue.id[1],
                       icode) in self.site_entries
        if self._site_residue_atoms:
            best = math.inf
            for lxyz in self._site_residue_atoms:
                for rxyz in xyzs:
                    d = math.dist(lxyz, rxyz)
                    if d < best:
                        best = d
            d_site = best

        return EnzymeFeatures(
            d_lig_min_a=d_lig, d_lig_nobuf_min_a=d_nobuf,
            nearest_ligand=near, nearest_ligand_class=cls,
            nearest_ligand_is_cofactor=bool(is_cof),
            d_metal_min_a=d_metal, nearest_metal=near_metal,
            n_lig_groups_8a=n_groups,
            site_member=site_member, d_site_min_a=d_site,
        )

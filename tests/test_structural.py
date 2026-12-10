"""Stage 4 (D-205) tests: structural features on SYNTHETIC structures.

Every test builds a small PDB from a string so expected values are known by
construction. The tests check measurement behaviour, NOT biological claims.
Column layouts for HELIX/SHEET records were pinned empirically against the
94 real S669 PDBs (see mapping.parse_ss_records).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from thermorank.structural_analysis import (
    ChainContext, build_chain_grid, clash_risk, hbond_capacity_delta,
    map_mutation, volume_delta)
from thermorank.structural_analysis.features import (
    EXPECTED_HEAVY_ATOMS, TIEN_MAX_ASA, ZAMYATNIN_VOLUME)


# ---------------------------------------------------------------- helpers
def _atom(serial, name, resname, chain, resnum, x, y, z, element=None):
    el = element or name[0]
    return (f"ATOM  {serial:5d} {name:>4s} {resname} {chain}{resnum:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")


def _hetatm(serial, name, resname, chain, resnum, x, y, z, element):
    return (f"HETATM{serial:5d} {name:>4s} {resname} {chain}{resnum:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}")


def _helix_record(ch, n0, n1, ser=1):
    # empirically pinned HELIX columns (see mapping.parse_ss_records):
    # initChainID=19, initSeqNum=[21:25], endChainID=31, endSeqNum=[33:37]
    return (f"HELIX  {ser:3d} H01 GLY {ch} {n0:4d}  GLY {ch} {n1:4d}"
            f"                                   1\n")


def _sheet_record(ch, n0, n1, ser=1):
    # empirically pinned SHEET columns:
    # initChainID=21, initSeqNum=[22:26], endChainID=32, endSeqNum=[33:37]
    return (f"SHEET  {ser:3d} S01 1 GLY {ch}{n0:4d}  GLY {ch}{n1:4d}"
            f"  0\n")


def _pdb(lines, extra=""):
    return "\n".join(lines) + "\n" + extra + "END\n"


def _compact_residue(serial, resname, chain, resnum, x, y, z, atoms):
    """Atoms within ~1.4 A of the given centre (physically tight residue)."""
    out = []
    for j, (at, dx, dy, dz) in enumerate(atoms):
        out.append(_atom(serial + j, at, resname, chain, resnum,
                         x + dx, y + dy, z + dz))
    return out, serial + len(atoms)


GLY = (("N", -0.5, 0.5, 0.0), ("CA", 0.0, 0.0, 0.0), ("C", 0.5, -0.5, 0.0),
       ("O", 0.9, -0.9, 0.0))
ALA = GLY + (("CB", 0.0, 0.0, 1.2),)
SER = GLY + (("CB", 0.0, 0.0, 1.2), ("OG", 0.0, 1.1, 1.2))


@pytest.fixture
def mini_helix(tmp_path: Path) -> Path:
    """ALA–SER–ALA at 4 A spacing: SER must count 2 neighbours <= 8 A."""
    lines, serial = [], 1
    for resname, z in (("ALA", 0.0), ("SER", 4.0), ("ALA", 8.0)):
        atom_def = {"ALA": ALA, "SER": SER}[resname]
        res_lines, serial = _compact_residue(serial, resname, "A",
                                            int(z // 4) + 1, 0.0, 0.0, z,
                                            atom_def)
        lines.extend(res_lines)
    p = tmp_path / "mini.pdb"
    p.write_text(_pdb(lines))
    return p


# ---------------------------------------------------------------- F5/F6/F8 tables
def test_volume_delta_sign_and_magnitude():
    assert volume_delta("G", "W") == pytest.approx(227.8 - 60.1)
    assert volume_delta("W", "G") == pytest.approx(-(227.8 - 60.1))
    assert volume_delta("I", "L") == 0.0  # isomers share a volume entry


def test_hbond_capacity_delta_examples():
    assert hbond_capacity_delta("S", "A") == -2   # loses OG donor+acceptor
    assert hbond_capacity_delta("G", "R") == 3    # gains guanidinium donors
    assert hbond_capacity_delta("I", "V") == 0


def test_clash_risk_heuristic():
    assert clash_risk(1.0, 100.0) == 0.0      # exposed: no clash risk
    assert clash_risk(0.0, 100.0) == 100.0     # buried: full dvol
    assert clash_risk(0.0, -50.0) == 0.0       # volume decrease never clashes
    assert math.isnan(clash_risk(math.nan, 10.0))


def test_tables_complete_for_20_aa():
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        assert aa in TIEN_MAX_ASA and aa in ZAMYATNIN_VOLUME
        assert aa in EXPECTED_HEAVY_ATOMS


# ---------------------------------------------------------------- mapping grid
def test_grid_dense_with_gaps(tmp_path: Path):
    """Residues 1,3 observed; 2 missing -> '-' at index 1."""
    lines, serial = [], 1
    for resnum in (1, 3):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                              0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "gap.pdb"
    p.write_text(_pdb(lines))
    grid = build_chain_grid(p, "A")
    assert grid.seq == ["G", "-", "G"]
    assert grid.resn_list == ["1", "3"]
    assert grid.resolve(0) == (1, "", "G")
    assert grid.resolve(1) is None
    assert grid.resolve(2) == (3, "", "G")


def test_map_mutation_official_index(tmp_path: Path):
    """Author numbering 10..12 -> resn_list index == gapped index."""
    lines, serial = [], 1
    for resnum in (10, 11, 12):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                             0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "off.pdb"
    p.write_text(_pdb(lines))
    grid = build_chain_grid(p, "A")
    idx, path = map_mutation(grid, "G", "11", "W")
    assert (idx, path) == (1, "official_index")


def test_map_mutation_gap_hack(tmp_path: Path):
    """Gap case: resn_list.index('3')==1 but gapped index 1 is '-'; the
    official gap contingency shifts to a position with matching WT."""
    lines, serial = [], 1
    # author numbers 1 (GLY), 3 (GLY), 4 (GLY): 2 is missing
    for resnum in (1, 3, 4):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                             0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "gap2.pdb"
    p.write_text(_pdb(lines))
    grid = build_chain_grid(p, "A")
    assert grid.seq == ["G", "-", "G", "G"]
    # author '4': resn_list index 2, gapped seq[2]=='G' -> official anyway
    idx, path = map_mutation(grid, "G", "4", "W")
    assert (idx, path) == (2, "official_index")
    # author '3': resn_list index 1, seq[1]=='-' -> gap hack tries 1+1=2 ('G')
    idx, path = map_mutation(grid, "G", "3", "W")
    assert (idx, path) == (2, "official_gap_hack")


def test_map_mutation_unresolved(tmp_path: Path):
    lines, _ = _compact_residue(1, "GLY", "A", 1, 0.0, 0.0, 0.0, GLY)
    p = tmp_path / "one.pdb"
    p.write_text(_pdb(lines))
    grid = build_chain_grid(p, "A")
    idx, path = map_mutation(grid, "W", "99", "G")
    assert idx is None and path == "unresolved"


# ---------------------------------------------------------------- ChainContext
def test_context_resolves_and_measures(mini_helix: Path):
    ctx = ChainContext(mini_helix, "A")
    res = ctx.residue_at(2, "")
    assert res is not None and res.resname == "SER"
    rf = ctx.measure(res, "S")
    assert rf.n_heavy_atoms == 6 and rf.res_complete
    assert rf.n_neighbors_8a == 2          # flanked by both ALAs
    assert rf.n_atoms_5a >= 1              # adjacent-ALA atoms are close
    assert 0.3 < rf.rel_sasa <= 1.5       # exposed tiny 3-residue chain
    assert rf.ss_class == "other"          # no HELIX/SHEET records present
    assert not ctx.ss_records_present


def test_sasa_exposure_ordering(tmp_path: Path):
    """A SER shielded by four GLY must be less exposed than the lone SER."""
    # shielded: SER 1 at origin; GLY 2..5 at 4.2 A on the axes
    lines, serial = [], 1
    ser_lines, serial = _compact_residue(serial, "SER", "A", 1, 0.0, 0.0, 0.0, SER)
    lines.extend(ser_lines)
    for k, (x, y, z) in enumerate([(4.2, 0, 0), (-4.2, 0, 0),
                                    (0, 4.2, 0), (0, -4.2, 0)], start=2):
        res_lines, serial = _compact_residue(serial, "GLY", "A", k, x, y, z, GLY)
        lines.extend(res_lines)
    shielded = tmp_path / "shielded.pdb"
    shielded.write_text(_pdb(lines))
    ctx = ChainContext(shielded, "A")
    rf = ctx.measure(ctx.residue_at(1, ""), "S")

    lone_lines = [ln for ln in lines if " GLY " not in ln]
    lone = tmp_path / "lone.pdb"
    lone.write_text(_pdb(lone_lines))
    ctx2 = ChainContext(lone, "A")
    rf2 = ctx2.measure(ctx2.residue_at(1, ""), "S")

    assert rf2.rel_sasa > rf.rel_sasa
    assert rf2.n_neighbors_8a == 0 and rf2.n_atoms_5a == 0
    assert rf.n_neighbors_8a == 4


def test_ss_from_helix_records(tmp_path: Path):
    lines, serial = [], 1
    for resnum in (1, 2, 3):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                             0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "ss.pdb"
    p.write_text(_pdb(lines, extra=_helix_record("A", 1, 3)))
    ctx = ChainContext(p, "A")
    assert ctx.ss_records_present
    assert ctx.ss_of(1, "") == "helix"
    assert ctx.ss_of(2, "") == "helix"
    assert ctx.ss_of(3, "") == "helix"


def test_ss_sheet_and_other(tmp_path: Path):
    lines, serial = [], 1
    for resnum in (1, 2, 3, 4):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                             0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "sheet.pdb"
    p.write_text(_pdb(lines, extra=_sheet_record("A", 2, 3)))
    ctx = ChainContext(p, "A")
    assert ctx.ss_of(2, "") == "sheet"
    assert ctx.ss_of(3, "") == "sheet"
    assert ctx.ss_of(1, "") == "other"   # outside the strand
    assert ctx.ss_of(4, "") == "other"


def test_ss_two_digit_ranges(tmp_path: Path):
    """Two-digit author numbers (the empirically pinned HELIX columns)."""
    lines, serial = [], 1
    for resnum in (10, 11, 12, 13):
        res_lines, serial = _compact_residue(serial, "GLY", "A", resnum,
                                             0.0, 0.0, resnum * 4.0, GLY)
        lines.extend(res_lines)
    p = tmp_path / "ss2.pdb"
    p.write_text(_pdb(lines, extra=_helix_record("A", 11, 12)))
    ctx = ChainContext(p, "A")
    assert ctx.ss_of(11, "") == "helix"
    assert ctx.ss_of(12, "") == "helix"
    assert ctx.ss_of(10, "") == "other"
    assert ctx.ss_of(13, "") == "other"


def test_chain_isolation(tmp_path: Path):
    """A residue in chain B must not appear as a neighbour of chain A."""
    lines, serial = [], 1
    for chain, resnum, x in (("A", 1, 0.0), ("B", 1, 1.5)):
        for at, dx, dy, dz in SER:
            lines.append(_atom(serial, at, "SER", chain, resnum,
                               x + dx, dy, dz))
            serial += 1
    p = tmp_path / "two.pdb"
    p.write_text(_pdb(lines))
    ctx_a = ChainContext(p, "A")
    rf = ctx_a.measure(ctx_a.residue_at(1, ""), "S")
    assert rf.n_neighbors_8a == 0  # chain B atoms excluded
    assert rf.n_atoms_5a == 0


def test_hbond_distance_criterion(tmp_path: Path):
    """SER side-chain OG ... THR O at a controlled distance; nothing else
    inside the 3.5 A cutoff."""

    def build(dist: float) -> Path:
        lines, serial = [], 1
        ser_lines, serial = _compact_residue(serial, "SER", "A", 1,
                                             0.0, 0.0, 0.0, SER)
        lines.extend(ser_lines)
        # SER OG sits at (0, 1.1, 1.2); THR O is placed exactly `dist`
        # from it along +x; remaining THR atoms are >= 4 A from OG.
        thr = (("N", dist + 1.0, 1.6, 1.2), ("CA", dist + 1.9, 1.1, 1.2),
               ("C", dist + 1.4, 0.2, 1.2), ("O", dist, 1.1, 1.2),
               ("CB", dist + 2.4, 1.1, 1.2), ("OG1", dist + 2.9, 1.9, 1.2))
        for at, x, y, z in thr:
            lines.append(_atom(serial, at, "THR", "A", 2, x, y, z))
            serial += 1
        p = tmp_path / f"hb{dist}.pdb"
        p.write_text(_pdb(lines))
        return p

    ctx_near = ChainContext(build(3.2), "A")
    rf_near = ctx_near.measure(ctx_near.residue_at(1, ""), "S")
    ctx_far = ChainContext(build(4.5), "A")
    rf_far = ctx_far.measure(ctx_far.residue_at(1, ""), "S")
    assert rf_near.hbond_wt == 1   # the single OG...O pair at 3.2 A
    assert rf_far.hbond_wt == 0     # 4.5 A > 3.5 A cutoff
    assert rf_near.n_heavy_atoms == rf_far.n_heavy_atoms == 6


def test_mse_is_standard(tmp_path: Path):
    """MSE (HETATM) is treated as MET; SE radius handled by SASA."""
    atoms = (("N", -0.5, 0.5, 0.0, "N"), ("CA", 0.0, 0.0, 0.0, "C"),
             ("C", 0.5, -0.5, 0.0, "C"), ("O", 0.9, -0.9, 0.0, "O"),
             ("CB", 0.0, 0.0, 1.2, "C"), ("CG", 0.0, 1.1, 1.2, "C"),
             ("SE", 0.0, 2.2, 1.2, "SE"), ("CE", 0.0, 3.3, 1.2, "C"))
    lines = [_hetatm(i + 1, at, "MSE", "A", 1, x, y, z, el)
             for i, (at, x, y, z, el) in enumerate(atoms)]
    p = tmp_path / "mse.pdb"
    p.write_text(_pdb(lines))
    grid = build_chain_grid(p, "A")
    assert grid.seq == ["M"]  # MSE rewritten to MET by the official rule
    ctx = ChainContext(p, "A")
    res = ctx.residue_at(1, "")
    assert res is not None and res.resname == "MSE"
    rf = ctx.measure(res, "M")
    assert rf.n_heavy_atoms == 8 and rf.res_complete
    assert math.isfinite(rf.rel_sasa)


def test_determinism(mini_helix: Path):
    """Two independent parses must yield identical measurements."""
    ctx_a = ChainContext(mini_helix, "A")
    rf_a = ctx_a.measure(ctx_a.residue_at(2, ""), "S")
    ctx_b = ChainContext(mini_helix, "A")
    rf_b = ctx_b.measure(ctx_b.residue_at(2, ""), "S")
    assert rf_a == rf_b  # frozen dataclass equality


def test_expected_heavy_atoms_are_plausible():
    assert EXPECTED_HEAVY_ATOMS["G"] == 4
    assert EXPECTED_HEAVY_ATOMS["W"] == 14
    assert all(4 <= v <= 14 for v in EXPECTED_HEAVY_ATOMS.values())

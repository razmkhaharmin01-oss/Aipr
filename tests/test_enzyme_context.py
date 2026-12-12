"""Synthetic-structure tests for D-207 (enzyme_context, V2 stage 5).

All PDB records are built at the official fixed columns; the SITE layout
is the one empirically pinned on real S669 depositions (group base col 19,
11-column stride — regression-pinned against the literal 1A7V lines).
"""
from __future__ import annotations

import math

import pytest

from thermorank.enzyme_context import (DEFERRED, FILE_SOURCE, EnzymeContext,
                                        HetInventory, load_conservation,
                                        parse_site_records)

# ------------------------------------------------------------------ builders
def atom(rec, serial, name, resn, chain, seq, x, y, z, elem, alt=" "):
    # official fixed columns: name 13-16, alt 17, resn 18-20, chain 22,
    # resSeq 23-26, iCode 27, x/y/z 31-54, element 77-78
    return (f"{rec:<6}{serial:5d} {name:>4}{alt}{resn:>3} {chain}{seq:4d} "
            f"   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2}")


def het(serial, name, resn, chain, seq, x, y, z, elem, alt=" "):
    return atom("HETATM", serial, name, resn, chain, seq, x, y, z, elem, alt)


def site_group(r, c, n, i=" "):
    return f"{r:>3} {c}{n:4d}{i}"          # 10 chars: cols 19-28 etc.


def site_line(sid, num, residues, seq=1):
    # empirically pinned prefix: seqNum 8-10, siteID 12-14, numRes 16-17,
    # blank 18, groups (10 chars + single-space separators) from col 19
    groups = [site_group(r, c, n) for (r, c, n) in residues]
    return (f"SITE   {seq:3d} {sid:<3} {num:2d} " + " ".join(groups)).rstrip()


def minimal_pdb(tmp_path, name="t.pdb", atoms=(), sites=()):
    ala = [atom("ATOM", 1, " N  ", "ALA", "A", 1, 0.0, 1.0, 0.0, "N"),
           atom("ATOM", 2, " CA ", "ALA", "A", 1, 0.0, 0.0, 0.0, "C"),
           atom("ATOM", 3, " C  ", "ALA", "A", 1, 1.0, 0.0, 0.0, "C"),
           atom("ATOM", 4, " O  ", "ALA", "A", 1, 1.0, 1.0, 0.0, "O"),
           atom("ATOM", 5, " CB ", "ALA", "A", 1, -1.0, 0.0, 0.0, "C")]
    p = tmp_path / name
    p.write_text("\n".join([*ala, *atoms, *sites]) + "\nEND\n")
    return p


# ------------------------------------------------------------------ SITE
REAL_1A7V_LINES = [
    "SITE     1 HEA  2 HIS A 117  HEC A 150",
    "SITE     1 AC1 14 ARG A   8  LYS A   9  LEU A  12  MET A  15",
]


class TestSiteParsing:
    def test_builder_matches_real_layout(self, tmp_path):
        # our builder must reproduce the literal 1A7V line byte-for-byte
        built = (f"SITE   {1:3d} {'HEA':<3} {2:2d} " +
                 " ".join([site_group("HIS", "A", 117),
                            site_group("HEC", "A", 150)]))
        assert built.rstrip() == REAL_1A7V_LINES[0]

    def test_real_layout_pinned(self, tmp_path):
        p = tmp_path / "r.pdb"
        p.write_text("\n".join(REAL_1A7V_LINES) + "\n")
        entries, present = parse_site_records(p)
        assert present
        assert entries == {("HIS", 117, ""), ("HEC", 150, ""),
                           ("ARG", 8, ""), ("LYS", 9, ""),
                           ("LEU", 12, ""), ("MET", 15, "")}

    def test_continuation_lines_union(self, tmp_path):
        p = tmp_path / "r.pdb"
        p.write_text(site_line("AC1", 6, [("ARG", "A", 8), ("LYS", "A", 9)])
                     + "\n" +
                     site_line("AC1", 6, [("LEU", "A", 12)]) + "\n")
        entries, present = parse_site_records(p)
        assert present
        assert entries == {("ARG", 8, ""), ("LYS", 9, ""), ("LEU", 12, "")}

    def test_absent(self, tmp_path):
        p = minimal_pdb(tmp_path, "no_site.pdb")
        entries, present = parse_site_records(p)
        assert not present and entries == set()

    def test_insertion_code(self, tmp_path):
        p = tmp_path / "r.pdb"
        line = f"SITE   {1:3d} {'AC1':<3} {1:2d} " + site_group("GLY", "A", 5, "A")
        p.write_text(line + "\n")
        entries, _ = parse_site_records(p)
        assert ("GLY", 5, "A") in entries


# ------------------------------------------------------------------ ligands
class TestLigandClassification:
    def test_water_excluded(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " O  ", "HOH", "A", 50, 3.0, 0.0, 0.0, "O")])
        inv = HetInventory(p)
        d, near, cls, _ = inv.ligand_distance([(0, 0, 0)])
        assert math.isnan(d) and near == "" and cls == "none"

    def test_modres_excluded(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " SE ", "MSE", "A", 40, 3.0, 0.0, 0.0, "SE")])
        inv = HetInventory(p)
        d, _, cls, _ = inv.ligand_distance([(0, 0, 0)])
        assert math.isnan(d) and cls == "none"

    def test_metal_distance_and_class(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " ZN ", "ZN", "A", 60, 6.0, 0.0, 0.0, "ZN")])
        inv = HetInventory(p)
        d, near, cls, _ = inv.ligand_distance([(0, 0, 0), (1.0, 0, 0)])
        assert d == pytest.approx(5.0)      # nearest residue atom C at x=1
        assert near == "ZN" and cls == "metal"
        dm, nm = inv.metal_distance([(0, 0, 0), (1.0, 0, 0)])
        assert dm == pytest.approx(5.0) and nm == "ZN"

    def test_cofactor_classification(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " PG ", "ATP", "A", 70, 4.0, 0.0, 0.0, "P")])
        inv = HetInventory(p)
        d, near, cls, is_cof = inv.ligand_distance([(0, 0, 0)])
        assert d == pytest.approx(4.0)
        assert near == "ATP" and cls == "cofactor" and is_cof

    def test_buffer_dual_view(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " C1 ", "GOL", "A", 80, 3.0, 0.0, 0.0, "C"),
            het(11, " PG ", "ATP", "A", 70, 7.0, 0.0, 0.0, "P")])
        inv = HetInventory(p)
        d_all, near, _, _ = inv.ligand_distance([(0, 0, 0)])
        d_nobuf = inv.ligand_distance_nobuf([(0, 0, 0)])
        assert near == "GOL" and d_all == pytest.approx(3.0)
        assert d_nobuf == pytest.approx(7.0)  # GOL removed from nobuf view

    def test_halide_nobuf_only(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, "CL  ", "CL", "A", 90, 2.5, 0.0, 0.0, "CL")])
        inv = HetInventory(p)
        d_all, _, cls, _ = inv.ligand_distance([(0, 0, 0)])
        d_nobuf = inv.ligand_distance_nobuf([(0, 0, 0)])
        assert cls == "other_het" and d_all == pytest.approx(2.5)
        assert math.isnan(d_nobuf)            # halide excluded, nothing else

    def test_no_ligand(self, tmp_path):
        p = minimal_pdb(tmp_path)
        inv = HetInventory(p)
        d, near, cls, is_cof = inv.ligand_distance([(0, 0, 0)])
        dm, nm = inv.metal_distance([(0, 0, 0)])
        assert math.isnan(d) and near == "" and cls == "none" and not is_cof
        assert math.isnan(dm) and nm == ""
        assert inv.ligand_groups_within([(0, 0, 0)]) == 0

    def test_altloc_b_excluded(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " C1 ", "GOL", "A", 80, 3.0, 0.0, 0.0, "C", alt="B")])
        inv = HetInventory(p)
        d, _, cls, _ = inv.ligand_distance([(0, 0, 0)])
        assert math.isnan(d) and cls == "none"

    def test_element_inference_from_name(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            # element columns blank (old-style file)
            het(10, " ZN ", "ZN", "A", 60, 5.0, 0.0, 0.0, "  "),
        ])
        inv = HetInventory(p)
        dm, nm = inv.metal_distance([(0, 0, 0)])
        assert dm == pytest.approx(5.0) and nm == "ZN"

    def test_groups_within_cutoff(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " C1 ", "GOL", "A", 80, 9.0, 0.0, 0.0, "C"),   # 8.0 from C
            het(11, " PG ", "ATP", "A", 70, 8.1, 0.0, 0.0, "P"),   # 7.1 from C
            het(12, " O  ", "SO4", "A", 90, 40.0, 0.0, 0.0, "O")])
        inv = HetInventory(p)
        assert inv.ligand_groups_within([(1.0, 0.0, 0.0)]) == 2  # GOL@8.0 in


# ------------------------------------------------------------------ features
class TestEnzymeFeatures:
    def ctx(self, tmp_path, atoms=(), sites=(), chain="A"):
        p = minimal_pdb(tmp_path, atoms=atoms, sites=sites)
        return EnzymeContext(p, chain), p

    def residue(self, ec):
        return ec.chain_ctx.residue_at(1, " ")

    def test_site_member_and_zero_distance(self, tmp_path):
        ec, _ = self.ctx(tmp_path, sites=[
            site_line("AC1", 1, [("ALA", "A", 1)])])
        f = ec.measure(self.residue(ec))
        assert f.site_member
        assert f.d_site_min_a == pytest.approx(0.0)

    def test_site_distance_to_other_residue(self, tmp_path):
        # site residue GLY 3 placed 4 A away; mutation is ALA 1
        gly = [atom("ATOM", 20, " N  ", "GLY", "A", 3, 5.0, 0.0, 0.0, "N"),
               atom("ATOM", 21, " CA ", "GLY", "A", 3, 5.0, 1.0, 0.0, "C")]
        ec, _ = self.ctx(tmp_path, atoms=gly, sites=[
            site_line("AC1", 1, [("GLY", "A", 3)])])
        f = ec.measure(self.residue(ec))
        assert not f.site_member
        assert f.d_site_min_a == pytest.approx(4.0)  # CA(0,0,0)-N(5,0,0)=5,
        # but residue O at (1,1,0): dist to N = sqrt(16+1)=4.123; to CA(5,1,0)
        # = 4.0 -> min is 4.0

    def test_site_member_chain_agnostic(self, tmp_path):
        # SITE names HIS 117 on chain B; mutated HIS 117 lives on chain A
        his_b = [atom("ATOM", 30, " N  ", "HIS", "B", 117, 9.0, 9.0, 9.0, "N")]
        ec, _ = self.ctx(tmp_path, atoms=his_b, sites=[
            site_line("AC1", 1, [("HIS", "B", 117)])])
        f = ec.measure(self.residue(ec))     # ALA 1 on chain A: no member
        assert not f.site_member
        # a HIS 117 on chain A would match: build it
        p2 = minimal_pdb(tmp_path, "t2.pdb", atoms=his_b + [
            atom("ATOM", 31, " N  ", "HIS", "A", 117, 0.5, 0.0, 0.0, "N"),
        ], sites=[site_line("AC1", 1, [("HIS", "B", 117)])])
        ec2 = EnzymeContext(p2, "A")
        f2 = ec2.measure(ec2.chain_ctx.residue_at(117, " "))
        assert f2.site_member

    def test_site_unresolved_counted(self, tmp_path):
        gly = [atom("ATOM", 20, " N  ", "GLY", "A", 3, 5.0, 0.0, 0.0, "N")]
        ec, _ = self.ctx(tmp_path, atoms=gly, sites=[
            site_line("AC1", 2, [("GLY", "A", 3), ("TRP", "A", 999)])])
        f = ec.measure(self.residue(ec))
        assert ec.n_site_entries_unresolved == 1
        assert f.d_site_min_a == pytest.approx(4.0)

    def test_no_site_records(self, tmp_path):
        ec, _ = self.ctx(tmp_path)
        assert not ec.site_entries_present
        f = ec.measure(self.residue(ec))
        assert not f.site_member and math.isnan(f.d_site_min_a)

    def test_determinism(self, tmp_path):
        p = minimal_pdb(tmp_path, atoms=[
            het(10, " ZN ", "ZN", "A", 60, 6.0, 0.0, 0.0, "ZN")],
            sites=[site_line("AC1", 1, [("ALA", "A", 1)])])
        f1 = EnzymeContext(p, "A").measure(EnzymeContext(p, "A").residue_at(1, " "))
        ec2 = EnzymeContext(p, "A")
        f2 = ec2.measure(ec2.residue_at(1, " "))
        assert f1 == f2


# ------------------------------------------------------------------ conservation
class TestConservation:
    def test_absent_file_deferred(self, tmp_path):
        values, source, n = load_conservation(tmp_path / "nope.csv")
        assert values == {} and source == DEFERRED and n == 0

    def test_valid_file(self, tmp_path):
        p = tmp_path / "cons.csv"
        p.write_text("protein_id,seq_idx,conservation\n1A0FA,10,0.8\n")
        values, source, n = load_conservation(p)
        assert source == FILE_SOURCE and n == 1
        assert values[("1A0FA", 10)] == 0.8

    def test_out_of_range_rejected(self, tmp_path):
        p = tmp_path / "cons.csv"
        p.write_text("protein_id,seq_idx,conservation\n1A0FA,10,1.5\n")
        with pytest.raises(ValueError):
            load_conservation(p)

"""D-205.2: replicate the OFFICIAL alt_parse_PDB coordinate system in pure text.

V1's ThermoMPNN adapter consumed ``alt_parse_PDB`` (Kuhlman-Lab/ThermoMPNN,
``protein_mpnn_utils.py``) which builds, per chain:

  * ``resn_list`` — RAW author residue-number strings (insertion codes kept,
    e.g. ``"101A"``), unique in FIRST-APPEARANCE order over ATOM records
    (HETATM MSE lines are rewritten to ATOM/MET first);
  * ``seq`` — a DENSE character grid over 0-based author numbers
    ``[min, max]`` where unobserved numbers become ``'-'`` (GAP) and every
    observed number contributes one character per insertion code (plain
    residue first, then icodes in sorted order).

The model's ``seq_idx`` is an index into that gapped grid. To compute
structural features on the SAME residue the model actually mutated, this
module rebuilds the identical grid from the PDB text (no torch / no vendor
import needed) and re-applies V1's ``map_mutations`` logic verbatim
(``thermorank.models.thermompnn.map_mutations``: official_index /
official_gap_hack / direct_walk).

Hard verification rule (D-205.2): the recomputed ``seq_idx`` must equal the
committed V1 cache value for every mutation — any mismatch is an error, never
silently "fixed". Verified independently against the ACTUAL vendored
alt_parse_PDB on all 94 S669 chains (seq and resn_list byte-identical; path
distribution 614 official_index + 55 official_gap_hack — which also revealed
that V1's PROGRESS-recorded 652/17 split was a documentation error, see
PROGRESS stage 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 3->1 letter map incl. MSE (same convention as D-201 seq_audit).
AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}


@dataclass
class ChainGrid:
    """The official gapped coordinate system for one PDB chain.

    Attributes
    ----------
    seq : list[str]
        Gapped sequence characters (one-letter codes, 'X' for non-standard
        ATOM residues, '-' for unobserved author numbers).
    grid : list[tuple[int, str, str] | None]
        For every index i of ``seq``: ``(author_number_1based, icode, letter)``
        or ``None`` for gap positions.
    resn_list : list[str]
        RAW author number strings (unique, first-appearance order) — identical
        semantics to the official parser.
    """

    seq: list[str] = field(default_factory=list)
    grid: list[tuple[int, str, str] | None] = field(default_factory=list)
    resn_list: list[str] = field(default_factory=list)

    def resolve(self, seq_idx: int) -> tuple[int, str, str] | None:
        """Map a gapped index to (author number, icode, letter) if observed."""
        if 0 <= seq_idx < len(self.grid):
            return self.grid[seq_idx]
        return None


def build_chain_grid(pdb_path, chain_id: str) -> ChainGrid:
    """Rebuild the official ``alt_parse_PDB`` seq/resn_list for one chain.

    Faithful text-level replication: MSE HETATM -> ATOM/MET rewrite, raw
    author numbers (insertion codes kept), dense 0-based author-number grid
    with '-' gaps, icodes sorted per base number.
    """
    # author_num(0-based) -> {icode: resname3}
    observed: dict[int, dict[str, str]] = {}
    resn_list: list[str] = []
    with open(pdb_path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", "ignore").rstrip()
            if line[:6] == "HETATM" and line[17:20] == "MSE":
                line = line.replace("HETATM", "ATOM  ").replace("MSE", "MET")
            if line[:4] != "ATOM":
                continue
            if line[21:22] != chain_id:
                continue
            resname = line[17:20]
            raw_resn = line[22:27].strip()
            if raw_resn not in resn_list:
                resn_list.append(raw_resn)
            if raw_resn[-1:].isalpha():
                icode, num_str = raw_resn[-1], raw_resn[:-1]
            else:
                icode, num_str = "", raw_resn
            num = int(num_str) - 1  # 0-based, as in the official parser
            observed.setdefault(num, {})
            if icode not in observed[num]:
                observed[num][icode] = resname
    if not observed:
        raise ValueError(f"no ATOM records for chain {chain_id!r} in {pdb_path}")

    lo, hi = min(observed), max(observed)
    seq: list[str] = []
    grid: list[tuple[int, str, str] | None] = []
    for num in range(lo, hi + 1):
        if num not in observed:
            seq.append("-")
            grid.append(None)
            continue
        for icode in sorted(observed[num]):
            letter = AA3_TO_AA1.get(observed[num][icode], "X")
            seq.append(letter)
            grid.append((num + 1, icode, letter))
    return ChainGrid(seq=seq, grid=grid, resn_list=resn_list)


def map_mutation(grid: ChainGrid, wt: str, pos: str, mt: str) -> tuple[int | None, str]:
    """V1 ``map_mutations`` logic, replicated verbatim for one mutation.

    ``pos`` is the RAW author-number string from the S669 CSV. Returns
    ``(seq_idx_or_None, map_path)``. The paths replicate the official
    ddgBenchDataset behaviour (see ``thermorank.models.thermompnn``).
    """
    seq, resn_list = grid.seq, grid.resn_list
    # primary: official resn_list.index(pos)
    idx, path = None, "unresolved"
    if pos in resn_list:
        i = resn_list.index(pos)
        if 0 <= i < len(seq) and seq[i] == wt:
            idx, path = i, "official_index"
    # official gap contingency (S669 variant: count ALL gaps)
    if idx is None and pos in resn_list:
        i = resn_list.index(pos)
        gaps = sum(1 for g in seq if g == "-")
        for i2 in (i + gaps, i + 1):
            if 0 <= i2 < len(seq) and seq[i2] == wt:
                idx, path = i2, "official_gap_hack"
                break
    # fallback: direct walk (resn_list entries onto non-gap positions)
    if idx is None:
        j = 0
        for i, ch in enumerate(seq):
            if ch != "-":
                if j < len(resn_list) and resn_list[j] == pos and ch == wt:
                    idx, path = i, "direct_walk"
                    break
                j += 1
    return idx, path


def parse_ss_records(pdb_path) -> tuple[set[tuple[str, int, str]], set[tuple[str, int, str]], bool]:
    """Author secondary-structure annotations (HELIX/SHEET) from the PDB file.

    Returns ``(helix_res, sheet_res, records_present)`` where each set holds
    ``(chain_id, author_number, icode)`` triples. NOTE: author annotations,
    not DSSP (D-205.3-F2 documented limitation). Column offsets were pinned
    EMPIRICALLY against the 94 real S669 PDB files (HELIX: chain=19,
    init=[21:25], end=[33:37]; SHEET: chain=21, init=[22:26], end=[33:37]).
    """
    helix: set[tuple[str, int, str]] = set()
    sheet: set[tuple[str, int, str]] = set()
    present = False
    with open(pdb_path, "r", errors="ignore") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "HELIX ":
                present = True
                ch = line[19]
                n0, c0 = line[21:25].strip(), line[25]
                n1, c1 = line[33:37].strip(), line[37]
                for num, code in _expand_range(n0, c0, n1, c1):
                    helix.add((ch, num, code))
            elif rec == "SHEET ":
                present = True
                ch = line[21]
                n0, c0 = line[22:26].strip(), line[26]
                n1, c1 = line[33:37].strip(), line[37]
                for num, code in _expand_range(n0, c0, n1, c1):
                    sheet.add((ch, num, code))
    return helix, sheet, present


def _expand_range(n0: str, c0: str, n1: str, c1: str):
    """Expand a HELIX/SHEET author-number range into individual residues."""
    try:
        start, end = int(n0), int(n1)
    except ValueError:
        return
    if start == end:
        yield start, (c0 if c0 != " " else "")
        return
    if start < end and end - start < 10_000:
        for num in range(start, end + 1):
            code = c0 if num == start and c0 != " " else (c1 if num == end and c1 != " " else "")
            yield num, code

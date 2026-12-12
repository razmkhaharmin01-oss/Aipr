"""D-207.4: PDB SITE-record parsing (binding-site annotations).

Columns EMPIRICALLY PINNED against real S669 depositions (e.g. 1A7V
`SITE     1 AC1 14 ARG A   8  LYS A   9  LEU A  12  MET A  15`):
  seqNum cols 8-10, siteID cols 12-14, numRes cols 16-18 (first line only);
  repeating groups with an 11-column stride starting at col 19:
  resName cols 19-21 / chainID col 23 / resSeq cols 24-27 / iCode col 28
  (0-indexed: base 18, offsets 0/4/5..8/9; groups 0-3 per line).

SITE records are DEPOSITOR annotations: heterogeneous, sometimes absent,
occasionally referencing residues missing from the coordinate block.  All
of these limitations are recorded, never patched.  Membership matching is
CHAIN-AGNOSTIC on (resName, resSeq, iCode): in homomers the equivalent
residue of a copy is the intended match (documented rationale; hetero-
oligomer false matches are possible and recorded as a limitation).
"""
from __future__ import annotations

# 0-indexed group layout (see module docstring)
_GROUP_BASE = 18          # first group resName starts at line[18:21]
_GROUP_STRIDE = 11
_GROUPS_PER_LINE = 4


def parse_site_records(pdb_path) -> tuple[set[tuple[str, int, str]], bool]:
    """Parse all SITE records.

    Returns (entries, present) where entries is a set of
    (resName3, resSeq, iCode) tuples (chain dropped by design) and
    present is False when the file has no SITE records at all.
    Unparseable/blank groups are skipped silently — SITE entries can name
    hetero groups or sugars with odd spacing; the parser is deliberately
    conservative (parse only what fits the pinned layout).
    """
    entries: set[tuple[str, int, str]] = set()
    present = False
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("SITE"):
                continue
            present = True
            line = line.rstrip("\n").ljust(80)   # tolerate short records
            for k in range(_GROUPS_PER_LINE):
                s = _GROUP_BASE + _GROUP_STRIDE * k
                if s + 9 > len(line):
                    break
                resname = line[s:s + 3].strip()
                if not resname:
                    continue
                try:
                    resseq = int(line[s + 5:s + 9])
                except ValueError:
                    continue
                icode = line[s + 9].strip()
                entries.add((resname.upper(), resseq, icode))
    return entries, present

"""Mutation record schema shared across loading, models and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import AA3_TO_AA1, AA_ALPHABET


class MutationParseError(ValueError):
    """Raised when a mutation string is not a valid single-point mutation."""


def mutation_from_3letter(text: str) -> str:
    """Convert ``Ala123Gly``-style mutation strings to one-letter ``A123G``.

    Case-insensitive. Raises :class:`MutationParseError` for non-standard
    residues or malformed positions.
    """
    t = text.strip().upper()
    digit_start = None
    for i, ch in enumerate(t):
        if ch.isdigit():
            digit_start = i
            break
    if digit_start is None or digit_start == 0:
        raise MutationParseError(f"no position digits in {text!r}")
    wt3, rest = t[:digit_start], t[digit_start:]
    j = 0
    while j < len(rest) and rest[j].isdigit():
        j += 1
    pos, mt3 = rest[:j], rest[j:]
    if len(wt3) != 3 or len(mt3) != 3:
        raise MutationParseError(f"not a 3-letter single-point mutation: {text!r}")
    try:
        return f"{AA3_TO_AA1[wt3]}{int(pos)}{AA3_TO_AA1[mt3]}"
    except KeyError as exc:
        raise MutationParseError(f"non-standard residue in {text!r}") from exc


@dataclass(frozen=True)
class MutationRecord:
    """A single-point mutation with optional measured ddG (kcal/mol).

    Convention (D-007): ddG is in kcal/mol and NEGATIVE means stabilizing.
    ``mutation`` uses one-letter PDB style ``A123G``: wild-type residue,
    1-based sequence position, mutant residue. Multi-point mutations are
    out of scope for the MVP (D-001) and are rejected at parse time.
    """

    protein_id: str
    mutation: str
    ddg: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.protein_id, str) or not self.protein_id.strip():
            raise ValueError("protein_id must be a non-empty string")
        m = self.mutation.strip()
        if len(m) < 3:
            raise MutationParseError(f"mutation too short: {self.mutation!r}")
        wt, mt, pos_s = m[0], m[-1], m[1:-1]
        if wt not in AA_ALPHABET or mt not in AA_ALPHABET:
            raise MutationParseError(f"non-standard residue in {self.mutation!r}")
        if not pos_s.isdigit():
            raise MutationParseError(f"position not numeric in {self.mutation!r}")
        pos = int(pos_s)
        if pos < 1:
            raise MutationParseError(f"position must be >= 1: {self.mutation!r}")
        if wt == mt:
            raise MutationParseError(f"wild-type equals mutant: {self.mutation!r}")
        object.__setattr__(self, "protein_id", self.protein_id.strip())
        object.__setattr__(self, "mutation", f"{wt}{pos}{mt}")

    @property
    def wt(self) -> str:
        return self.mutation[0]

    @property
    def pos(self) -> int:
        return int(self.mutation[1:-1])

    @property
    def mt(self) -> str:
        return self.mutation[-1]

    @property
    def key(self) -> tuple[str, str]:
        return (self.protein_id, self.mutation)

    def with_ddg(self, ddg: float) -> "MutationRecord":
        return MutationRecord(self.protein_id, self.mutation, float(ddg))

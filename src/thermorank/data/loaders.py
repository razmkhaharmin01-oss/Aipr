"""CSV loaders normalising every source to the internal schema.

Internal schema (single source of truth for the pipeline)::

    protein_id, mutation, ddg      [ddg in kcal/mol, NEGATIVE = stabilizing]

Hard project rule (D-007): the sign convention must be verified per source
with reference mutations BEFORE unblinding. ``flip_sign=True`` inverts
loaded values when a source uses the opposite convention; every flip is
logged loudly and must be recorded in reports/DECISIONS.md.

D-010 (provenance): records are deduplicated on (protein_id, mutation) and
duplicate counts are reported.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

from ..config import THETA_STAB_PRIMARY
from .records import MutationParseError, MutationRecord, mutation_from_3letter

log = logging.getLogger("thermorank.data")

S669_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "protein_id": ("protein_id", "pdb", "pdb_id", "pdbid", "protein"),
    "mutation": ("mutation", "mutation(s)", "mutation(s) cleaned", "mutation_cleaned", "mut"),
    "ddg": ("ddg", "ddg (kcal/mol)", "ddg_kcal_mol", "ddg_(kcal/mol)", "delta_delta_g", "ddg kcal/mol"),
}

TRUTH_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "protein_id": ("protein_id", "pdb", "pdb_id", "pdbid", "protein"),
    "mutation": ("mutation", "mutation(s)", "mutation(s) cleaned", "mut"),
    "ddg": ("ddg", "ddg (kcal/mol)", "ddg_kcal_mol", "delta_delta_g"),
}


def _resolve_columns(header: list[str], aliases: dict[str, tuple[str, ...]]) -> dict[str, int]:
    """Map schema fields to column indices, tolerating common header variants."""
    norm = {h.strip().lower(): i for i, h in enumerate(header)}
    out: dict[str, int] = {}
    for field, names in aliases.items():
        for name in names:
            if name.lower() in norm:
                out[field] = norm[name.lower()]
                break
        else:
            raise ValueError(f"column for {field!r} not found in header: {header}")
    return out


def _make_record(pid: str, mut: str, ddg: float | None) -> MutationRecord:
    """Parse a row into a MutationRecord, accepting 3-letter mutations."""
    mut = mut.strip()
    try:
        return MutationRecord(pid, mut, ddg)
    except MutationParseError:
        return MutationRecord(pid, mutation_from_3letter(mut), ddg)


def _summarise(records: list[MutationRecord], path, n_dup: int, n_bad: int) -> None:
    ddgs = [r.ddg for r in records if r.ddg is not None]
    if not ddgs:
        log.info("loaded %s: %d records (no ddG values)", path, len(records))
        return
    n_stab = sum(1 for d in ddgs if d <= THETA_STAB_PRIMARY)
    log.info(
        "loaded %s: %d records | %d proteins | ddG in [%.2f, %.2f] mean %.2f | "
        "stabilizing (ddG<=%.1f): %d (%.1f%%) | duplicates skipped: %d | bad rows: %d",
        path, len(records), len({r.protein_id for r in records}),
        min(ddgs), max(ddgs), sum(ddgs) / len(ddgs),
        THETA_STAB_PRIMARY, n_stab, 100.0 * n_stab / len(ddgs), n_dup, n_bad,
    )


def load_s669(path, flip_sign: bool = False) -> list[MutationRecord]:
    """Load the S669 blind-test CSV (Pancotti et al. 2022, Zenodo 7568094).

    Returns deduplicated :class:`MutationRecord` objects. ``flip_sign``
    inverts all ddG values (verify against reference mutations and record
    the flip in reports/DECISIONS.md, D-007).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"S669 file not found: {path}")
    if flip_sign:
        log.warning("SIGN FLIP applied to %s — verify with reference mutations and record in DECISIONS.md", path)
    records: list[MutationRecord] = []
    seen: set[tuple[str, str]] = set()
    n_dup = n_bad = 0
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty file: {path}") from exc
        cols = _resolve_columns(header, S669_COLUMN_ALIASES)
        for lineno, row in enumerate(reader, start=2):
            if not row or all(not c.strip() for c in row):
                continue
            try:
                pid = row[cols["protein_id"]].strip()
                mut = row[cols["mutation"]].strip()
                ddg = float(row[cols["ddg"]])
                if flip_sign:
                    ddg = -ddg
                rec = _make_record(pid, mut, ddg)
            except (ValueError, IndexError, MutationParseError) as exc:
                n_bad += 1
                log.warning("S669 %s line %d skipped: %s", path.name, lineno, exc)
                continue
            if rec.key in seen:
                n_dup += 1
                continue
            seen.add(rec.key)
            records.append(rec)
    _summarise(records, path, n_dup, n_bad)
    return records


def load_truth_csv(path, flip_sign: bool = False) -> dict[tuple[str, str], float]:
    """Load ground-truth CSV (protein_id, mutation, ddg) into a key->ddG map."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"truth file not found: {path}")
    if flip_sign:
        log.warning("SIGN FLIP applied to %s — record in DECISIONS.md (D-007)", path)
    out: dict[tuple[str, str], float] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"empty CSV: {path}")
        cols = _resolve_columns(reader.fieldnames, TRUTH_COLUMN_ALIASES)
        fieldnames = [reader.fieldnames[cols[f]] for f in ("protein_id", "mutation", "ddg")]
        for lineno, row in enumerate(reader, start=2):
            if not row.get(fieldnames[0]) or not row.get(fieldnames[1]):
                continue
            try:
                ddg = float(row[fieldnames[2]])
                if flip_sign:
                    ddg = -ddg
                rec = _make_record(row[fieldnames[0]].strip(), row[fieldnames[1]].strip(), ddg)
            except (ValueError, TypeError, MutationParseError) as exc:
                log.warning("truth %s line %d skipped: %s", path.name, lineno, exc)
                continue
            if rec.key in out and abs(out[rec.key] - (rec.ddg or 0.0)) > 1e-9:
                raise ValueError(f"conflicting ddG for {rec.key}: {out[rec.key]} vs {rec.ddg}")
            out[rec.key] = float(rec.ddg)
    log.info("loaded truth %s: %d mutations, %d proteins", path, len(out), len({k[0] for k in out}))
    return out


def load_predictions_csv(path) -> list[dict]:
    """Load a predictions CSV written by the inference notebooks.

    Required columns: ``protein_id``, ``mutation``, ``pred_mean``.
    Optional: ``pred_std`` (default 0.0), ``u_dis`` (default 0.0),
    ``esm_score`` (default None — unitless; LLR is never a ddG, D-003/D-005).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"predictions file not found: {path}")
    out: list[dict] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"empty CSV: {path}")
        norm = {h.strip().lower(): h for h in reader.fieldnames if h}
        for field in ("protein_id", "mutation", "pred_mean"):
            if field not in norm:
                raise ValueError(f"predictions CSV {path} missing column {field!r}")
        for lineno, row in enumerate(reader, start=2):
            if not row.get(norm["protein_id"]) or not row.get(norm["mutation"]):
                continue
            try:
                rec = _make_record(row[norm["protein_id"]].strip(), row[norm["mutation"]].strip(), None)
                pred_mean = float(row[norm["pred_mean"]])
                raw_std = row.get(norm.get("pred_std", ""))
                pred_std = float(raw_std) if raw_std not in (None, "") else 0.0
                raw_u = row.get(norm.get("u_dis", ""))
                u_dis = float(raw_u) if raw_u not in (None, "") else 0.0
                raw_esm = row.get(norm.get("esm_score", ""))
                esm_score = float(raw_esm) if raw_esm not in (None, "") else None
            except (ValueError, TypeError, MutationParseError) as exc:
                log.warning("predictions %s line %d skipped: %s", path.name, lineno, exc)
                continue
            out.append({
                "protein_id": rec.protein_id,
                "mutation": rec.mutation,
                "pred_mean": pred_mean,
                "pred_std": pred_std,
                "u_dis": u_dis,
                "esm_score": esm_score,
            })
    log.info("loaded predictions %s: %d mutations, %d proteins", path, len(out), len({d["protein_id"] for d in out}))
    return out

"""D-204: protein-level (group) split conformal prediction.

V1 (audit finding L4) computed its conformal quantile over CALIBRATION
MUTATIONS (exchangeability unit = mutation). The scientific claim, however,
concerns UNSEEN PROTEINS, so the exchangeability unit behind the guarantee
must be the PROTEIN; proteins with many mutations (up to 51 in S669) also
dominated V1's mutation-level calibration.

Per-protein scores (finite-sample correction reuses
:func:`thermorank.uq.conformal.split_conformal_quantile`, k = ceil((n+1)(1-a))):

  G-max (CERTIFIED, primary)  s_g = max_i(|resid_i| / s_i) over protein g's
      CAL mutations. Under protein-level exchangeability,
      P(all mutations of a new protein covered) >= 1 - alpha
      (per-protein SIMULTANEOUS coverage), which also implies per-mutation
      marginal coverage >= 1 - alpha. This is the only variant used for
      strategy C-G certificates.

  G-mean (DIAGNOSTIC only)     s_g = mean_i(|resid_i| / s_i). Covers the
      protein-AVERAGE normalized residual with prob >= 1 - alpha. It does
      NOT bound individual mutation residuals (a protein can have every
      single mutation uncovered while its average is fine), so it is never
      used for certificates — only reported as a protein-difficulty
      diagnostic. (Corrected after the first synthetic-coverage test
      empirically caught the invalid claim; amendment D-204a in DECISIONS.)

Honest coverage statement (D-204.5): guarantees hold under exchangeability
of per-protein scores between cal and test. The D-202 cluster-aware split
guarantees by construction that no homolog pair above identity 0.30 /
coverage 0.80 crosses cal/test; sub-threshold similarity that escaped the
audit can still violate the assumption and is declared in V2_LIMITATIONS.
No claim is made about within-test homolog independence — that affects
bootstrap variance, not conformal coverage.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from .conformal import conformal_interval, guaranteed_stabilizing, split_conformal_quantile

log = logging.getLogger("thermorank.uq.group_conformal")

HOW_CHOICES = ("mean", "max")


def protein_group_scores(residuals, scales, protein_ids, how: str = "max") -> dict[str, float]:
    """Per-protein conformal score (D-204.1): max|resid|/scale (G-max,
    certified) or mean (G-mean, diagnostic-only — see module docstring)."""
    if how not in HOW_CHOICES:
        raise ValueError(f"how must be one of {HOW_CHOICES}, got {how!r}")
    r = np.asarray(residuals, dtype=float)
    s = np.asarray(scales, dtype=float)
    if r.shape != s.shape or r.shape[0] != len(protein_ids):
        raise ValueError("residuals, scales and protein_ids must be aligned")
    if s.size and float(s.min()) <= 0:
        raise ValueError("all scales must be > 0 (floor at concepts.SCALE_FLOOR)")
    ratios = np.abs(r) / s
    groups: dict[str, list[float]] = defaultdict(list)
    for i, pid in enumerate(protein_ids):
        groups[pid].append(float(ratios[i]))
    agg = (lambda v: float(np.mean(v))) if how == "mean" else (lambda v: float(np.max(v)))
    return {pid: agg(v) for pid, v in groups.items()}


def group_conformal_quantile(residuals, scales, protein_ids, alpha: float,
                             how: str = "max") -> float:
    """Finite-sample conformal quantile over the n_cal PROTEIN scores."""
    scores = protein_group_scores(residuals, scales, protein_ids, how=how)
    return split_conformal_quantile(list(scores.values()), alpha)


def group_intervals(preds, scales, q: float):
    """Intervals pred_i +/- q*s_i for every mutation (vectorised)."""
    p = np.asarray(preds, dtype=float)
    s = np.asarray(scales, dtype=float)
    if p.shape != s.shape:
        raise ValueError(f"preds {p.shape} and scales {s.shape} must align")
    half = abs(float(q)) * s
    return p - half, p + half


def certify_stabilizing(upper_bound, theta: float) -> bool:
    """Strategy C-G certificate: the whole interval lies at or below theta."""
    return guaranteed_stabilizing(upper_bound, theta)


def empirical_coverage(residuals, scales, protein_ids, q: float,
                       how_expected: str = "mean") -> dict:
    """Empirical group-conformal coverage diagnostics on TEST (report only).

    Returns mutation-level marginal coverage, per-protein mean coverage,
    and the fraction of proteins with ALL mutations covered (the quantity
    G-max targets), plus mean interval width. NOTHING here feeds back into
    calibration (D-009 / D-204.4: no re-tuning on test).
    """
    r = np.asarray(residuals, dtype=float)
    s = np.asarray(scales, dtype=float)
    if r.shape != s.shape or r.shape[0] != len(protein_ids):
        raise ValueError("residuals, scales and protein_ids must be aligned")
    covered = np.abs(r) <= abs(float(q)) * s
    groups: dict[str, np.ndarray] = defaultdict(list)
    for i, pid in enumerate(protein_ids):
        groups[pid].append(bool(covered[i]))
    per_protein = {pid: float(np.mean(v)) for pid, v in groups.items()}
    return {
        "how_expected": how_expected,
        "mutation_coverage": float(np.mean(covered)),
        "per_protein_mean_coverage": float(np.mean(list(per_protein.values()))),
        "proteins_all_covered": float(np.mean([np.all(v) for v in groups.values()])),
        "mean_width": float(np.mean(2 * abs(float(q)) * s)),
        "n_mutations": int(r.size),
        "n_proteins": len(groups),
    }

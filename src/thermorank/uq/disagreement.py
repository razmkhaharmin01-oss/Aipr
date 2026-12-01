"""Cross-model disagreement as an EXPLICIT PROXY for uncertainty.

HARD RULE (D-005): disagreement between model families (ThermoMPNN vs ESM)
is a *proxy* for uncertainty. It must NEVER be described as calibrated
uncertainty. Calibrated statements come only from conformal prediction
(:mod:`thermorank.uq.conformal`), which is calibrated on calibration
proteins only (D-009).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import stats as sps


def zscore_per_protein(values, protein_ids) -> np.ndarray:
    """Per-protein z-scores so scores are comparable across proteins.

    Proteins with fewer than two mutations or zero variance get 0.0 (no
    within-protein information).
    """
    values = np.asarray(values, dtype=float)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(protein_ids):
        groups[pid].append(i)
    z = np.zeros(values.shape[0], dtype=float)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        v = values[idx]
        sd = float(np.std(v, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            continue
        z[idx] = (v - float(np.mean(v))) / sd
    return z


def align_esm_sign(cal_esm_scores, cal_ddgs, min_pairs: int = 8) -> float:
    """Resolve the ESM-score direction on CALIBRATION data only (D-009).

    Returns a multiplier ``factor`` so that ``factor * esm_score`` is
    oriented "higher = more stabilizing" (more negative ddG).

    Prior: +1 — in the zero-shot literature higher LLR tends to associate
    with higher fitness/stability. With at least ``min_pairs`` calibration
    pairs the empirical Spearman direction overrides the prior (the chosen
    factor is logged by the caller and recorded in DECISIONS.md).
    """
    esm = np.asarray(cal_esm_scores, dtype=float)
    ddg = np.asarray(cal_ddgs, dtype=float)
    ok = np.isfinite(esm) & np.isfinite(ddg)
    if int(ok.sum()) < min_pairs:
        return 1.0
    rho = float(sps.spearmanr(esm[ok], ddg[ok]).statistic)
    if not np.isfinite(rho):
        return 1.0
    # rho > 0: higher LLR goes with HIGHER (destabilizing) ddG -> flip.
    return -1.0 if rho > 0 else 1.0


def cross_model_disagreement(z_stab_tm, z_stab_esm) -> np.ndarray:
    """|z_TM - z_ESM| where BOTH inputs are oriented 'higher = stabilizing'.

    ThermoMPNN z-scores must be negated upstream (pred ddG is kcal/mol where
    LOWER = stabilizing, so z_stab_tm = -zscore(pred_mean)).
    """
    a = np.asarray(z_stab_tm, dtype=float)
    b = np.asarray(z_stab_esm, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return np.abs(a - b)

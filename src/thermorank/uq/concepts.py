"""D-203: four SEPARATED uncertainty concepts + a calibrated scale model.

V1 (audit finding L5 in V2_AUDIT.md) conflated four different things under
a single proxy ``u = sqrt(std^2 + (c*u_dis)^2)``:

  * MC-dropout std of ThermoMPNN predictions          (kcal/mol scale)
  * cross-model disagreement |z_TM - z_ESM|           (dimensionless, per-protein z)
  * an implicit ``+1.0 kcal/mol`` base scale           (never calibrated)
  * the final ranking uncertainty                     (the thing actually used)

This module separates them explicitly (all four become separate output
columns in stage 6):

  1. ``model_uncertainty``      -- MC-dropout std (kcal/mol); an epistemic-style
                                    spread of the point predictor.
  2. ``model_disagreement``     -- |z_stab_tm - z_stab_esm| (dimensionless).
                                    PROXY ONLY (D-005): never called calibrated.
                                    No manual unit conversion happens here.
  3. ``calibration_error``      -- constant calibrated error scale: the median
                                    |residual| over CAL mutations (kcal/mol);
                                    "typical error magnitude", unpersonalized.
  4. ``prediction_uncertainty`` -- final per-mutation conformal scale ``s_i``,
                                    learned from (1)+(2) on CAL ONLY.

Scale-model recipe (pre-registered D-203.4):
  * combined score     s_tilde_i = w_std*std_i + w_dis*dis_i
    with (w_std, w_dis) from the fixed grid {(1,0), (0,1), (1,1), (1,0.5), (0.5,1)}
  * weight choice      by 5-fold GROUP-AWARE cross-validation (folds are sets
                       of proteins; deterministic round-robin over sorted
                       protein ids) minimizing within-cal RMSE
  * mapping            isotonic (pool-adjacent-violators, pure numpy) from
                       s_tilde to |err| fitted on all CAL
  * acceptance rule   the personalized model is used ONLY if its CV RMSE
                       beats the constant model (median |err|) by at least
                       ``CV_MIN_IMPROVEMENT`` (5% relative); otherwise every
                       s_i = calibration_error (honest fallback, reported as
                       a negative result)
  * floor              every s_i >= SCALE_FLOOR (0.1 kcal/mol) so no mutation
                       receives an unreasonably tight "guarantee".

Hard rule D-009 is inherited: everything above is fitted on CAL mutations
only; TEST is evaluated once in stage 6.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

log = logging.getLogger("thermorank.uq.concepts")

# --- pre-registered constants (D-203.4) --------------------------------------
SCALE_FLOOR: float = 0.1          # kcal/mol; minimum conformal scale
CV_FOLDS: int = 5                 # group-aware folds (proteins, not mutations)
CV_MIN_IMPROVEMENT: float = 0.05  # personalized must beat constant by >= 5% rel.
WEIGHT_GRID: tuple[tuple[float, float], ...] = (
    (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.5), (0.5, 1.0),
)


# --- concept 1+2: raw separated ingredients (no unit mixing) -----------------
def model_uncertainty(pred_std) -> np.ndarray:
    """Concept 1: MC-dropout std, kcal/mol. Identity — kept for explicitness."""
    return np.maximum(np.asarray(pred_std, dtype=float), 0.0)


def model_disagreement(z_stab_tm, z_stab_esm) -> np.ndarray:
    """Concept 2: |z_TM - z_ESM| in z-units (dimensionless; proxy, D-005).

    Both inputs must already be oriented "higher = more stabilizing"
    (z_stab_tm = -zscore(pred_mean); see :func:`thermorank.uq.disagreement`).
    """
    a = np.asarray(z_stab_tm, dtype=float)
    b = np.asarray(z_stab_esm, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return np.abs(a - b)


# --- pool-adjacent-violators isotonic regression (pure numpy) -----------------
def pool_adjacent_violators(x, y):
    """Least-squares isotonic (non-decreasing) fit of y on x.

    Returns ``(xs, yhat)`` sorted by x with ``yhat`` non-decreasing; use
    :func:`isotonic_predict` for out-of-sample prediction.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("x and y must be aligned and non-empty")
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    # stack of pooled blocks: (level_sum, weight, start_index); every original
    # point has weight 1, so a block's weight equals its point count.
    blocks: list[tuple[float, float, int]] = []
    for i, v in enumerate(ys):
        s, w, start = float(v), 1.0, i
        while blocks and blocks[-1][0] / blocks[-1][1] >= s / w:
            bs, bw, bstart = blocks.pop()
            s, w, start = s + bs, w + bw, bstart
        blocks.append((s, w, start))
    yhat = np.empty_like(ys)
    for s, w, start in blocks:
        yhat[start:start + int(w)] = s / w
    return xs, yhat


def isotonic_predict(fit, x_new) -> np.ndarray:
    """Step-function prediction from a PAV fit ``(xs, yhat)``.

    For each query point, returns the level of the rightmost training x
    at or below it (first level below the minimum, last level above the
    maximum) — the standard step interpolation for isotonic regression.
    """
    xs, yhat = fit
    x_new = np.atleast_1d(np.asarray(x_new, dtype=float))
    idx = np.searchsorted(xs, x_new, side="right") - 1
    idx = np.clip(idx, 0, len(xs) - 1)
    return yhat[idx]


# --- scale models --------------------------------------------------------------
class ConstantScaleModel:
    """``s_i = median |err|`` over the fitted mutations (calibration error)."""

    kind = "constant"

    def __init__(self, scale: float):
        self.scale = float(max(scale, SCALE_FLOOR))

    @classmethod
    def fit(cls, abs_resid) -> "ConstantScaleModel":
        r = np.asarray(abs_resid, dtype=float)
        if r.size == 0:
            raise ValueError("need at least one calibration residual")
        return cls(float(np.median(r)))

    def predict(self, std=None, dis=None, n=None) -> np.ndarray:
        k = len(std) if std is not None else (len(dis) if dis is not None else int(n))
        return np.full(k, self.scale, dtype=float)


class IsotonicScaleModel:
    """``s_i = PAV(s_tilde_i)`` with weights chosen by group-aware CV (D-203).

    ``s_tilde = w_std * model_uncertainty + w_dis * model_disagreement``
    (the ONLY place where units are combined — the weights are learned on
    cal, replacing V1's hard-coded coefficient).
    """

    kind = "isotonic"

    def __init__(self, weights, fit, cv_rmse: float):
        self.weights = tuple(weights)
        self.fit = fit
        self.cv_rmse = float(cv_rmse)

    @classmethod
    def fit_with_weights(cls, w_std, w_dis, std, dis, abs_resid):
        score = w_std * np.asarray(std, dtype=float) + w_dis * np.asarray(dis, dtype=float)
        return cls((w_std, w_dis), pool_adjacent_violators(score, abs_resid), float("nan"))

    def score(self, std, dis) -> np.ndarray:
        std = np.asarray(std, dtype=float)
        dis = np.asarray(dis, dtype=float)
        return self.weights[0] * std + self.weights[1] * dis

    def predict(self, std, dis) -> np.ndarray:
        return np.maximum(isotonic_predict(self.fit, self.score(std, dis)), SCALE_FLOOR)


# --- group-aware CV + pre-registered model selection --------------------------
def _protein_folds(protein_ids, n_folds: int = CV_FOLDS) -> np.ndarray:
    """Deterministic round-robin fold assignment over SORTED unique proteins."""
    uniq = sorted(set(protein_ids))
    fold_of = {p: i % n_folds for i, p in enumerate(uniq)}
    return np.array([fold_of[p] for p in protein_ids], dtype=int)


def _rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def select_scale_model(std, dis, abs_resid, protein_ids):
    """Fit the pre-registered D-203 scale-model selection on CAL mutations.

    Returns a dict with:
      ``model``        — ConstantScaleModel or IsotonicScaleModel (fitted on
                         ALL cal data with the chosen type)
      ``personalized``— bool: did personalization pass the 5% CV rule?
      ``cv_rmse_constant`` / ``cv_rmse_best`` / ``best_weights``
      ``folds``        — number of group-aware folds actually used
    """
    std = np.asarray(std, dtype=float)
    dis = np.asarray(dis, dtype=float)
    abs_resid = np.asarray(abs_resid, dtype=float)
    n = std.shape[0]
    if not (dis.shape[0] == abs_resid.shape[0] == n):
        raise ValueError("std/dis/abs_resid must be aligned")
    if len(protein_ids) != n:
        raise ValueError(f"protein_ids ({len(protein_ids)}) must align with "
                         f"std/dis/abs_resid ({n})")
    if n == 0:
        raise ValueError("need at least one calibration mutation")
    folds = _protein_folds(protein_ids)
    n_folds = int(folds.max()) + 1

    # constant-model CV RMSE (median fit on train folds, RMSE on held-out)
    errs_const = []
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        if te.sum() == 0 or tr.sum() == 0:
            continue
        errs_const.append(_rmse(abs_resid[te], np.median(abs_resid[tr])))
    cv_const = float(np.mean(errs_const)) if errs_const else float("nan")

    # isotonic CV RMSE per weight pair
    best = (math.inf, None)
    for w in WEIGHT_GRID:
        errs = []
        for k in range(n_folds):
            tr, te = folds != k, folds == k
            if te.sum() == 0 or tr.sum() == 0:
                continue
            m = IsotonicScaleModel.fit_with_weights(w[0], w[1], std[tr], dis[tr],
                                                     abs_resid[tr])
            errs.append(_rmse(abs_resid[te], m.predict(std[te], dis[te])))
        if not errs:
            continue
        rm = float(np.mean(errs))
        if rm < best[0]:
            best = (rm, w)
    cv_best, best_w = best if best[1] is not None else (math.inf, (1.0, 0.0))

    personalized = bool(
        np.isfinite(cv_best) and np.isfinite(cv_const)
        and cv_best <= (1.0 - CV_MIN_IMPROVEMENT) * cv_const
    )
    if personalized:
        model = IsotonicScaleModel.fit_with_weights(best_w[0], best_w[1],
                                                    std, dis, abs_resid)
        model.cv_rmse = cv_best
        choice = "personalized"
    else:
        model = ConstantScaleModel.fit(abs_resid)
        choice = "constant_fallback"
    log.info("scale model: %s | cv_rmse constant=%.4f best=%.4f weights=%s",
             choice, cv_const, cv_best, best_w)
    return {
        "model": model,
        "personalized": personalized,
        "choice": choice,
        "cv_rmse_constant": cv_const,
        "cv_rmse_best": cv_best,
        "best_weights": list(best_w),
        "folds": n_folds,
    }


# --- the bundle ----------------------------------------------------------------
@dataclass(frozen=True)
class UncertaintyBundle:
    """The four separated concepts for one mutation (stage-6 output columns)."""
    model_uncertainty: float       # kcal/mol  (MC-dropout std)
    model_disagreement: float      # dimensionless |z_TM - z_ESM|
    calibration_error: float       # kcal/mol  (constant cal scale, concept 3)
    prediction_uncertainty: float  # kcal/mol (final conformal scale s_i)


def build_uncertainty_bundles(std, dis, scale_model, calibration_error) -> list[UncertaintyBundle]:
    """Combine concepts 1+2 with a fitted scale model into output bundles."""
    std = np.asarray(std, dtype=float)
    dis = np.asarray(dis, dtype=float)
    s = scale_model.predict(std, dis)
    ce = np.full(s.shape[0], float(max(calibration_error, SCALE_FLOOR)))
    return [
        UncertaintyBundle(float(a), float(b), float(c), float(d))
        for a, b, c, d in zip(std, dis, ce, s)
    ]


# --- diagnostics (reported in stage 6; nothing here uses TEST for fitting) -----
def uncertainty_error_association(u_values, abs_err, protein_ids=None):
    """D-203.5 diagnostics for ONE uncertainty concept.

    Returns overall Spearman(u, |err|), the mean WITHIN-protein Spearman
    (proteins with >= 3 mutations), and mean |err| per quintile of u.
    """
    u = np.asarray(u_values, dtype=float)
    e = np.asarray(abs_err, dtype=float)
    if u.shape != e.shape or u.size < 3:
        raise ValueError("need >= 3 aligned u/|err| pairs")
    out: dict = {}
    rho = sps.spearmanr(u, e)
    out["spearman_all"] = float(rho.statistic) if np.isfinite(rho.statistic) else 0.0
    if protein_ids is not None:
        groups: dict[str, list[int]] = {}
        for i, p in enumerate(protein_ids):
            groups.setdefault(p, []).append(i)
        within = []
        for idx in groups.values():
            if len(idx) >= 3:
                r = sps.spearmanr(u[idx], e[idx]).statistic
                if np.isfinite(r):
                    within.append(float(r))
        out["spearman_within_mean"] = float(np.mean(within)) if within else None
        out["n_proteins_within"] = len(within)
    order = np.argsort(u, kind="stable")
    q = int(np.floor(u.size / 5))
    quint = []
    for k in range(5):
        part = order[k * q:] if k == 4 else order[k * q:(k + 1) * q]
        quint.append(float(np.mean(e[part])))
    out["abs_err_by_quintile"] = quint
    return out

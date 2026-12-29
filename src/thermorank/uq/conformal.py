"""Split (inductive) conformal prediction — the only CALIBRATED uncertainty.

Calibration uses residuals on CALIBRATION proteins only (hard rule D-009).
Standard finite-sample correction: the quantile is the ceil((n+1)(1-alpha))-th
smallest calibration score; when that order statistic exceeds n, the target
coverage cannot be guaranteed and the infinite quantile is returned (logged).
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger("thermorank.uq.conformal")


def split_conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample-correct conformal quantile of nonnegative scores."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    if n == 0:
        raise ValueError("need at least one calibration score")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        log.warning(
            "conformal: order statistic %d exceeds n=%d — %.0f%% coverage not "
            "guaranteed at this calibration size; returning infinite quantile",
            k, n, 100 * (1 - alpha),
        )
        return float("inf")
    return float(s[k - 1])


def conformal_interval(pred: float, q: float, scale: float = 1.0) -> tuple[float, float]:
    """Prediction interval [pred - q*scale, pred + q*scale]."""
    half = abs(q) * max(float(scale), 0.0)
    return float(pred) - half, float(pred) + half


def normalized_conformal_quantile(residuals, scales, alpha: float) -> float:
    """Conformal quantile of |residual| / scale scores (heterogeneous widths)."""
    r = np.asarray(residuals, dtype=float)
    s = np.asarray(scales, dtype=float)
    if r.shape != s.shape:
        raise ValueError(f"residuals {r.shape} and scales {s.shape} must align")
    ratios = np.abs(r) / np.maximum(s, 1e-8)
    return split_conformal_quantile(ratios, alpha)


def guaranteed_stabilizing(upper_bound: float, theta: float) -> bool:
    """True when the whole conformal interval lies at or below theta.

    A mutation passing this test is 'guaranteed stabilizing' at the conformal
    coverage level; everything else is abstained by strategy C.
    """
    return float(upper_bound) <= float(theta)

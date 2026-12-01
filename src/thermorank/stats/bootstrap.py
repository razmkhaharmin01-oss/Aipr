"""Protein-level (cluster) bootstrap with BCa intervals (D-007).

HARD RULES:
- The bootstrap unit is the PROTEIN, never the mutation.
- Within each replicate the strategy RE-RANKS the resampled candidate pool
  exactly as a scientist would on that pool, then metrics are recomputed —
  a fixed global ranking is never treated as immutable truth.
- Statistic functions may return a dict of named metrics; intervals are
  computed per name. NaN/None values (e.g. empty selective sets) are dropped
  per name and reported as n_valid/n_fail.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict

import numpy as np
from scipy import stats as sps

from ..config import BOOTSTRAP_LEVEL, N_BOOTSTRAP, RANDOM_SEED

log = logging.getLogger("thermorank.stats")


def _protein_id(r):
    return r["protein_id"] if isinstance(r, dict) else r.protein_id


def _group_by_protein(records) -> dict[str, list]:
    groups: dict[str, list] = defaultdict(list)
    for r in records:
        groups[_protein_id(r)].append(r)
    return dict(groups)


def bca_interval(point, replicates, jackknife_stats, level: float = BOOTSTRAP_LEVEL):
    """Bias-corrected and accelerated (BCa) interval.

    Replicates are bootstrap statistics; jackknife_stats are leave-one-
    PROTEIN-out statistics. Degenerate cases fall back to percentile or a
    point interval.
    """
    rep = np.asarray(replicates, dtype=float)
    jk = np.asarray(jackknife_stats, dtype=float)
    if rep.size == 0:
        return float("nan"), float("nan")
    if np.allclose(rep, rep[0]):
        return float(rep[0]), float(rep[0])
    alpha = 1.0 - level
    zlo, zhi = sps.norm.ppf(alpha / 2.0), sps.norm.ppf(1.0 - alpha / 2.0)
    # bias-correction
    frac_below = float(np.mean(rep < point))
    frac_below = min(max(frac_below, 1e-6), 1 - 1e-6)
    z0 = sps.norm.ppf(frac_below)
    # acceleration from the jackknife
    a = 0.0
    if jk.size >= 3 and np.all(np.isfinite(jk)):
        jbar = jk.mean()
        d = jbar - jk
        den = float(np.sum(d ** 2))
        if den > 0:
            a = float(np.sum(d ** 3)) / (6.0 * den ** 1.5)
    def _adj(z):
        denom = 1.0 - a * z
        if denom <= 0:
            return None
        return sps.norm.cdf(z0 + (z + z0) / denom)
    p_lo, p_hi = _adj(zlo), _adj(zhi)
    if p_lo is None or p_hi is None or not (p_lo < p_hi) or not np.isfinite(p_lo) or not np.isfinite(p_hi):
        p_lo, p_hi = alpha / 2.0, 1.0 - alpha / 2.0
    p_lo, p_hi = min(max(p_lo, 0.0), 1.0), min(max(p_hi, 0.0), 1.0)
    lo = float(np.quantile(rep, p_lo))
    hi = float(np.quantile(rep, p_hi))
    # Discrete statistics (e.g. Precision@K) can push the BCa-adjusted
    # percentiles into degenerate regions where the interval excludes its own
    # point estimate. Widening to bracket the point is the conservative fix —
    # it can only make the interval longer, never shorter.
    lo, hi = min(lo, point), max(hi, point)
    return lo, hi


def protein_bootstrap(records, statistic, n_boot: int = N_BOOTSTRAP,
                      seed: int = RANDOM_SEED, level: float = BOOTSTRAP_LEVEL) -> dict:
    """Protein-level cluster bootstrap with BCa intervals.

    ``statistic(list_of_records) -> dict[str, float]``. Returns a dict of
    per-metric point estimates with BCa ``lo``/``hi`` and ``n_valid``.
    """
    groups = _group_by_protein(records)
    proteins = sorted(groups)
    if len(proteins) < 3:
        raise ValueError(f"protein bootstrap needs >= 3 proteins, got {len(proteins)}")
    point = statistic(records)
    keys = sorted(k for k in point
                  if point[k] is not None and math.isfinite(float(point[k])))
    rng = np.random.default_rng(seed)
    reps: dict[str, list[float]] = defaultdict(list)
    n_fail: dict[str, int] = defaultdict(int)
    for _ in range(n_boot):
        idx = rng.integers(0, len(proteins), size=len(proteins))
        pool = [r for i in idx for r in groups[proteins[i]]]
        vals = statistic(pool)
        for k in keys:
            v = vals.get(k, float("nan"))
            v = float(v) if v is not None else float("nan")
            if math.isfinite(v):
                reps[k].append(v)
            else:
                n_fail[k] += 1
    jack: dict[str, list[float]] = defaultdict(list)
    for p in proteins:
        rest = [r for q in proteins if q != p for r in groups[q]]
        vals = statistic(rest)
        for k in keys:
            v = vals.get(k, float("nan"))
            v = float(v) if v is not None else float("nan")
            if math.isfinite(v):
                jack[k].append(v)
    out = {"point": {k: float(point[k]) for k in keys}, "level": level,
           "n_boot": n_boot, "method": "protein-level cluster BCa",
           "lo": {}, "hi": {}, "n_valid": {}, "n_fail": dict(n_fail)}
    for k in keys:
        lo, hi = bca_interval(float(point[k]), np.asarray(reps[k]), np.asarray(jack[k]), level)
        out["lo"][k] = lo
        out["hi"][k] = hi
        out["n_valid"][k] = int(len(reps[k]))
    return out


def paired_bootstrap_delta(records, statistic, pairs, n_boot: int = N_BOOTSTRAP,
                           seed: int = RANDOM_SEED, level: float = BOOTSTRAP_LEVEL) -> dict:
    """Paired bootstrap CI + two-sided p for deltas over IDENTICAL resamples.

    ``pairs``: list of (x_name, y_name); delta = statistic[x] - statistic[y]
    computed within every resample (paired by construction). The
    pre-registered significance criterion (D-007) is a 95% CI of the delta
    that excludes 0; the bootstrap p-value is reported alongside.
    """
    groups = _group_by_protein(records)
    proteins = sorted(groups)
    if len(proteins) < 3:
        raise ValueError(f"paired bootstrap needs >= 3 proteins, got {len(proteins)}")
    point_all = statistic(records)
    rng = np.random.default_rng(seed)
    deltas: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.integers(0, len(proteins), size=len(proteins))
        pool = [r for i in idx for r in groups[proteins[i]]]
        vals = statistic(pool)
        for x, y in pairs:
            vx, vy = vals.get(x, float("nan")), vals.get(y, float("nan"))
            vx = float(vx) if vx is not None else float("nan")
            vy = float(vy) if vy is not None else float("nan")
            if math.isfinite(vx) and math.isfinite(vy):
                deltas[(x, y)].append(vx - vy)
    out: dict[tuple[str, str], dict] = {}
    for pair in pairs:
        x, y = pair
        arr = np.asarray(deltas[pair], dtype=float)
        px = point_all.get(x)
        py = point_all.get(y)
        px = float(px) if px is not None else float("nan")
        py = float(py) if py is not None else float("nan")
        entry = {"delta_x": x, "delta_y": y, "n_valid": int(arr.size)}
        if not math.isfinite(px) or not math.isfinite(py):
            entry.update({"point": float("nan"), "lo": float("nan"), "hi": float("nan"),
                         "p_two_sided": float("nan"), "ci_excludes_zero": None})
            out[pair] = entry
            continue
        entry["point"] = px - py
        if arr.size == 0:
            entry.update({"lo": float("nan"), "hi": float("nan"),
                         "p_two_sided": float("nan"), "ci_excludes_zero": None})
            out[pair] = entry
            continue
        alpha = 1.0 - level
        lo = float(np.quantile(arr, alpha / 2.0))
        hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        p = 2.0 * min(p_le, p_ge)
        p = max(min(p, 1.0), 1.0 / max(arr.size, 1))  # finite-sample floor
        entry.update({"lo": lo, "hi": hi, "p_two_sided": p,
                      "ci_excludes_zero": (lo > 0.0) or (hi < 0.0)})
        out[pair] = entry
    return out

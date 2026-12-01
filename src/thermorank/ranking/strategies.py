"""Decision strategies A (naive), B (uncertainty-aware), C (selective abstention).

All strategies operate on "items": dicts with at least
``protein_id``, ``mutation``, ``pred_mean`` (kcal/mol; lower = more
stabilizing) and optionally ``u`` (non-negative proxy uncertainty on the
kcal/mol scale).

Strategy A: rank by predicted ddG ascending — the naive baseline.
Strategy B: rank by the lower confidence bound ``mean + z*u`` — items with
    larger PROXY uncertainty are pushed DOWN (D-005: ``u`` is a proxy,
    never called calibrated).
Strategy C: conformal selective ranking — only mutations whose conformal
    prediction interval lies entirely at or below theta ('guaranteed
    stabilizing' at the calibrated coverage) are ranked; the rest are
    ABSTAINED and returned separately.
"""
from __future__ import annotations

from ..config import UQ_SCALE_BASE, Z_LCB
from ..uq.conformal import conformal_interval, guaranteed_stabilizing


def _sorted(items, key):
    """Deterministic sort: score first, then (protein_id, mutation) for ties."""
    return sorted(items, key=lambda d: (key(d), d["protein_id"], d["mutation"]))


def strategy_a(items):
    """Naive ranking: predicted ddG ascending (most stabilizing first)."""
    return _sorted(items, lambda d: float(d["pred_mean"]))


def strategy_b(items, z: float = Z_LCB):
    """LCB ranking: mean + z*u (larger proxy uncertainty pushes an item down)."""
    return _sorted(items, lambda d: float(d["pred_mean"]) + z * float(d.get("u", 0.0)))


def strategy_c(items, q: float, theta: float, u_key: str = "u",
               scale_base: float = UQ_SCALE_BASE):
    """Conformal selective ranking (guarantee-first; abstain on the rest).

    Returns ``(ranked, abstained)``: ``ranked`` holds items whose conformal
    upper bound ``pred + q * (base + u)`` is <= theta ('guaranteed
    stabilizing' at the calibrated coverage level), ordered by pred_mean
    ascending; ``abstained`` holds the remainder with an ``abstain_reason``.
    """
    kept, abstained = [], []
    for d in items:
        scale = scale_base + max(float(d.get(u_key, 0.0)), 0.0)
        _, hi = conformal_interval(float(d["pred_mean"]), q, scale)
        if guaranteed_stabilizing(hi, theta):
            kept.append(d)
        else:
            r = dict(d)
            r["abstain_reason"] = (
                "interval_not_stabilizing" if float(d["pred_mean"]) > theta
                else "interval_straddles_theta"
            )
            abstained.append(r)
    return _sorted(kept, lambda d: float(d["pred_mean"])), abstained


def top_k(ranked, k):
    """First k entries of a ranking (all of them when k is None)."""
    if k is None:
        return list(ranked)
    return list(ranked[: max(0, int(k))])

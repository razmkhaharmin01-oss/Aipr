"""Pre-registered decision-centric metrics (D-007)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats as sps


def labels_from_ddg(ddgs, theta: float) -> np.ndarray:
    """1.0 when ddG <= theta (stabilizing), else 0.0."""
    return (np.asarray(ddgs, dtype=float) <= float(theta)).astype(float)


def labels_dict(items, theta: float) -> dict[tuple[str, str], float]:
    """key -> 0/1 label from items carrying a 'ddg' ground-truth field."""
    return {(it["protein_id"], it["mutation"]): float(float(it["ddg"]) <= theta)
            for it in items}


def pool_prevalence(labels) -> float:
    """Fraction of stabilizing mutations in the pool (random-selection baseline)."""
    if isinstance(labels, dict):
        arr = np.asarray(list(labels.values()), dtype=float)
    else:
        arr = np.asarray(labels, dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def precision_at_k(labels, ranked_keys, k: int) -> float:
    """Fraction of the top-k ranked items that are true stabilizers."""
    ranked_keys = list(ranked_keys)
    k = min(int(k), len(ranked_keys))
    if k <= 0:
        return float("nan")
    return float(np.mean([labels[key] for key in ranked_keys[:k]]))


def recall_at_k(labels, ranked_keys, k: int) -> float:
    """Hits within the top-k divided by the total number of stabilizers."""
    ranked_keys = list(ranked_keys)
    k = min(int(k), len(ranked_keys))
    if k <= 0:
        return float("nan")
    hits = float(sum(labels[key] for key in ranked_keys[:k]))
    n_pos = float(sum(labels.values()))
    return hits / n_pos if n_pos > 0 else float("nan")


def enrichment_at_k(labels, ranked_keys, k: int) -> float:
    """precision@k / pool prevalence — 1.0 equals random selection."""
    p = precision_at_k(labels, ranked_keys, k)
    base = pool_prevalence(labels)
    if not math.isfinite(p) or not math.isfinite(base) or base <= 0:
        return float("nan")
    return p / base


def per_protein_topk_keys(ranked_items, frac: float) -> list[tuple[str, str]]:
    """Relative budget K (D-007): top ceil(frac * n) items of EACH protein.

    ``ranked_items`` must already be ordered by the strategy under test, so
    per-protein slices are that strategy's own best-per-protein candidates.
    Returns keys (protein_id, mutation).
    """
    by_prot: dict[str, list[dict]] = defaultdict(list)
    for it in ranked_items:
        by_prot[it["protein_id"]].append(it)
    selected: list[tuple[str, str]] = []
    for pid in sorted(by_prot):
        group = by_prot[pid]
        k = math.ceil(float(frac) * len(group))
        selected.extend((it["protein_id"], it["mutation"]) for it in group[:k])
    return selected


def selective_summary(labels, selected_keys, abstained_keys) -> dict:
    """Coverage + selective precision for strategy C (D-007: compare at equal coverage)."""
    n_all = len(selected_keys) + len(abstained_keys)
    if n_all == 0:
        return {"coverage": float("nan"), "selective_precision": float("nan"),
                "n_selected": 0, "n_abstained": 0}
    coverage = len(selected_keys) / n_all
    if not selected_keys:
        return {"coverage": coverage, "selective_precision": float("nan"),
                "n_selected": 0, "n_abstained": len(abstained_keys)}
    sp = float(np.mean([labels[k] for k in selected_keys]))
    return {"coverage": coverage, "selective_precision": sp,
            "n_selected": len(selected_keys), "n_abstained": len(abstained_keys)}


def risk_coverage_curve(labels, ordered_keys):
    """Risk (1 - precision) as a function of coverage for an ordered list."""
    n = len(ordered_keys)
    if n == 0:
        return np.array([]), np.array([])
    hits = np.cumsum([labels[k] for k in ordered_keys])
    risk = 1.0 - hits / np.arange(1, n + 1)
    coverage = np.arange(1, n + 1) / n
    return coverage, risk


def benjamini_hochberg(pvals) -> np.ndarray:
    """BH-FDR adjusted p-values (D-007: multiple-comparison correction)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def auroc(labels, scores) -> float:
    """AUROC via the Mann-Whitney U statistic; higher score = more 'positive'."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def auprc(labels, scores) -> float:
    """Step-wise average precision (AUPRC); higher score = more 'positive'."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    n_pos = float(y.sum())
    if n_pos == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y = y[order]
    cum_tp = np.cumsum(y)
    prec = cum_tp / np.arange(1, y.size + 1)
    rec = cum_tp / n_pos
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))

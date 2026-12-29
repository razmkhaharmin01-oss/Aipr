"""Pre-registered ONE-SHOT decision-centric analysis (stages 4-5).

Implements exactly the registered protocol (DECISIONS.md):
- D-012: truth loaded with flip_sign=True (negative = stabilizing)
- D-013: primary analysis on the 88 homologue-free proteins; legacy full-94
  sensitivity key actually evaluates test plus excluded proteins
- D-017: protein-level cal/test split (seed=42, cal_frac=0.30) inside the clean set
- D-009: calibration (ESM orientation + normalized conformal quantile) on CAL only;
  strategies evaluated ONCE on TEST
- D-007: metrics — P@K (abs {5,10,20} + rel {1,5,10,20}%), enrichment, recall,
  AUROC/AUPRC, Spearman/Pearson/MAE/RMSE, risk-coverage AURC, selective summary,
  conformal coverage/width; protein-level BCa bootstrap (10,000) + paired deltas
- D-018: ESM arm evaluated with strategies A/B only
- D-019: per-protein paired Wilcoxon (hits in top-min(K, n_p)) + BH-FDR
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sps

from .config import (BOOTSTRAP_LEVEL, CONFORMAL_ALPHA, K_ABSOLUTE, K_RELATIVE,
                     N_BOOTSTRAP, RANDOM_SEED, THETA_STAB_PRIMARY, THETAS,
                     UQ_SCALE_BASE, U_DISAGREEMENT_COEFF, Z_LCB)
from .data.loaders import load_s669
from .data.splits import protein_level_split
from .ranking.metrics import (auprc, auroc, benjamini_hochberg, enrichment_at_k,
                              labels_dict, per_protein_topk_keys, pool_prevalence,
                              precision_at_k, recall_at_k, risk_coverage_curve,
                              selective_summary)
from .ranking.strategies import strategy_a, strategy_b, strategy_c
from .stats.bootstrap import paired_bootstrap_delta, protein_bootstrap
from .uq.conformal import normalized_conformal_quantile
from .uq.disagreement import (align_esm_sign, cross_model_disagreement,
                              zscore_per_protein)

PAIRS_TM = [(f"P@{K}_B", f"P@{K}_A") for K in K_ABSOLUTE] + [
    ("relP@5%_B", "relP@5%_A"), ("selP_C", "P@10_A")]
PAIRS_ESM = [(f"P@{K}_B", f"P@{K}_A") for K in K_ABSOLUTE] + [
    ("relP@5%_B", "relP@5%_A")]


# --------------------------------------------------------------------- I/O
def load_tm_cache(path) -> dict:
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["protein_id"], r["mutation"])] = (float(r["pred_mean"]), float(r["pred_std"]))
    return out


def load_esm_cache(path) -> dict:
    out: dict = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        out[(r["protein_id"], r["mutation"])][r["model_name"]] = float(r["llr"])
    return dict(out)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ----------------------------------------------------------------- features
def build_items(records, tm, esm):
    """Join truth + both arms; per-protein standardized features (no truth used)."""
    keys = [r.key for r in records]
    models = sorted({m for v in esm.values() for m in v})
    pids = [k[0] for k in keys]
    z_mat = []
    if not models:
        raise ValueError("no ESM models found")
    for m in models:
        vals = np.array([esm.get(k, {}).get(m, np.nan) for k in keys], dtype=float)
        if not np.all(np.isfinite(vals)):
            missing = [keys[i] for i in np.flatnonzero(~np.isfinite(vals))[:5]]
            raise ValueError(f"missing or non-finite ESM predictions for model {m!r}: {missing}")
        z = zscore_per_protein(vals, pids)
        z_mat.append(z)
    z_mat = np.vstack(z_mat)
    esm_z_mean = z_mat.mean(axis=0)
    esm_z_std = z_mat.std(axis=0, ddof=1) if len(models) > 1 else np.zeros(len(keys))
    pred = np.array([tm.get(k, (np.nan, 0.0))[0] for k in keys], dtype=float)
    std = np.array([tm.get(k, (np.nan, 0.0))[1] for k in keys], dtype=float)
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(std)):
        raise ValueError("missing or non-finite ThermoMPNN predictions")
    z_tm = zscore_per_protein(pred, pids)
    items = []
    for i, r in enumerate(records):
        items.append({
            "protein_id": r.protein_id, "mutation": r.mutation, "ddg": float(r.ddg),
            "pred_mean": float(pred[i]), "pred_std": float(std[i]),
            "esm_z_mean": float(esm_z_mean[i]), "esm_z_std": float(esm_z_std[i]),
            "z_stab_tm": float(-z_tm[i]),  # oriented: higher = more stabilizing
            "u_dis": 0.0, "u": 0.0, "z_stab_esm": 0.0,
        })
    return items, models


def calibrate(cal_items, all_items, alpha=CONFORMAL_ALPHA):
    """Calibrate on CAL proteins only (D-009); fill UQ fields on ALL items.

    - factor orients esm_z_mean so higher = more stabilizing (cal Spearman only)
    - u_dis = |z_stab_tm - z_stab_esm| per protein (no truth used)
    - u = sqrt(pred_std^2 + (U_DISAGREEMENT_COEFF * u_dis)^2)
    - q = normalized conformal quantile of |pred - ddg| over scale (1 + u) on CAL
    """
    factor = align_esm_sign([it["esm_z_mean"] for it in cal_items],
                             [it["ddg"] for it in cal_items])
    for it in all_items:
        it["z_stab_esm"] = factor * it["esm_z_mean"]
    by_prot = defaultdict(list)
    for it in all_items:
        by_prot[it["protein_id"]].append(it)
    for group in by_prot.values():
        a = np.array([it["z_stab_tm"] for it in group])
        b = np.array([it["z_stab_esm"] for it in group])
        udis = cross_model_disagreement(a, b)
        for it, ud in zip(group, udis):
            it["u_dis"] = float(ud)
            it["u"] = float(math.sqrt(it["pred_std"] ** 2 + (U_DISAGREEMENT_COEFF * ud) ** 2))
    resid = np.abs(np.array([it["pred_mean"] - it["ddg"] for it in cal_items]))
    scale = np.array([UQ_SCALE_BASE + it["u"] for it in cal_items])
    q = normalized_conformal_quantile(resid, scale, alpha)
    return {"esm_sign_factor": int(factor), "conformal_q": float(q), "alpha": alpha}


def esm_view(items):
    """ESM arm pseudo-items: score = -z_stab_esm (lower = more stabilizing),
    u = ensemble z-std. Rank-compatible only (D-003/D-018)."""
    return [{"protein_id": it["protein_id"], "mutation": it["mutation"],
             "pred_mean": -it["z_stab_esm"], "u": it["esm_z_std"],
             "ddg": it["ddg"]} for it in items]


# ---------------------------------------------------------------- evaluation
def evaluate(items, theta=THETA_STAB_PRIMARY, q=None, arm="tm"):
    """Point-estimate metrics for one arm (strategies A/B; +C when q given)."""
    labels = labels_dict(items, theta)
    keys = [(it["protein_id"], it["mutation"]) for it in items]
    y = [labels[k] for k in keys]
    out = {"n_items": len(items), "n_proteins": len({it["protein_id"] for it in items}),
           "prevalence": pool_prevalence(labels)}

    ranked = {"A": strategy_a(items), "B": strategy_b(items)}
    if q is not None:
        rc, abst = strategy_c(items, q, theta)
        ranked["C"] = rc
        out["C_abstained_n"] = len(abst)
    for name, r in ranked.items():
        rk = [(it["protein_id"], it["mutation"]) for it in r]
        for K in K_ABSOLUTE:
            out[f"P@{K}_{name}"] = precision_at_k(labels, rk, K)
            out[f"recall@{K}_{name}"] = recall_at_k(labels, rk, K)
            out[f"enrich@{K}_{name}"] = enrichment_at_k(labels, rk, K)
        for frac in K_RELATIVE:
            sel = per_protein_topk_keys(r, frac)
            pct = int(frac * 100)
            if sel:
                p = float(np.mean([labels[k] for k in sel]))
                out[f"relP@{pct}%_{name}"] = p
                out[f"relEnrich@{pct}%_{name}"] = p / out["prevalence"] if out["prevalence"] > 0 else None
        cov, risk = risk_coverage_curve(labels, rk)
        out[f"aurc_{name}"] = float(np.trapezoid(risk, cov)) if len(cov) > 1 else None
    if "C" in ranked:
        sel_keys = [(it["protein_id"], it["mutation"]) for it in ranked["C"]]
        abst_keys = [(it["protein_id"], it["mutation"]) for it in
                     strategy_c(items, q, theta)[1]]
        out["C_selective"] = selective_summary(labels, sel_keys, abst_keys)
        out["C_selective"]["target_coverage"] = 1 - CONFORMAL_ALPHA

    score_hi = [-it["pred_mean"] for it in items]
    out["auroc"] = auroc(y, score_hi)
    out["auprc"] = auprc(y, score_hi)

    if arm == "tm":
        pred = [it["pred_mean"] for it in items]
        ddg = [it["ddg"] for it in items]
        out["spearman_pooled"] = float(sps.spearmanr(pred, ddg).statistic)
        out["pearson_pooled"] = float(sps.pearsonr(pred, ddg).statistic)
        out["mae"] = float(np.mean([abs(p - d) for p, d in zip(pred, ddg)]))
        out["rmse"] = float(np.sqrt(np.mean([(p - d) ** 2 for p, d in zip(pred, ddg)])))
        by_prot = defaultdict(list)
        for it in items:
            by_prot[it["protein_id"]].append(it)
        rhos = [sps.spearmanr([i["pred_mean"] for i in g], [i["ddg"] for i in g]).statistic
                for g in by_prot.values() if len(g) >= 3]
        out["spearman_per_protein_mean"] = float(np.nanmean(rhos)) if rhos else None
        out["n_proteins_ge3mut"] = len(rhos)
        # uncertainty quality
        u_arr = [it["u"] for it in items]
        abs_err = [abs(it["pred_mean"] - it["ddg"]) for it in items]
        out["spearman_u_vs_abs_err"] = float(sps.spearmanr(u_arr, abs_err).statistic)
        qs = np.quantile(u_arr, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins = np.digitize(u_arr, qs[1:-1])
        out["u_bin_mean_abs_err"] = [round(float(np.mean(np.array(abs_err)[bins == b])), 3)
                                     for b in range(5)]
        if q is not None:
            inside = [abs(p - d) <= q * (UQ_SCALE_BASE + it["u"])
                      for p, d, it in zip(pred, ddg, items)]
            out["conformal_coverage"] = float(np.mean(inside))
            out["conformal_target"] = 1 - CONFORMAL_ALPHA
            out["conformal_mean_width"] = float(
                np.mean([2 * q * (UQ_SCALE_BASE + it["u"]) for it in items]))
    return out


# ---------------------------------------------------------------- bootstrap
def make_statistic(items, theta=THETA_STAB_PRIMARY, z=Z_LCB, q=None):
    """Fast protein-block statistic for the protein-level BCa bootstrap.

    Within-protein rankings are invariant under protein-level resampling, so
    per-protein (score, label) blocks and per-protein relative-K selections are
    precomputed once; every replicate expands blocks by protein multiplicity
    and re-ranks the pooled pool exactly as a scientist would on that pool.
    """
    by_prot = defaultdict(list)
    for it in items:
        by_prot[it["protein_id"]].append(it)
    prots = sorted(by_prot)
    blocks = {}
    for p, prots_items in by_prot.items():
        group = strategy_a(prots_items)  # deterministic block order
        pred = np.array([it["pred_mean"] for it in group])
        u = np.array([it["u"] for it in group])
        y = np.array([float(it["ddg"] <= theta) for it in group])
        b = {"n": y.size, "pos": float(y.sum()),
             "A": {"score": pred, "y": y, "rel": {}},
             "B": {"score": pred + z * u, "y": y, "rel": {}}}
        for s in ("A", "B"):
            sc = b[s]["score"]
            for frac in K_RELATIVE:
                k_p = math.ceil(frac * y.size)
                ordp = np.argsort(sc, kind="stable")[:k_p]
                b[s]["rel"][frac] = (float(y[ordp].sum()), k_p)
        if q is not None:
            keep = pred + q * (UQ_SCALE_BASE + u) <= theta
            bc = {"score": pred[keep], "y": y[keep], "rel": {}}
            for frac in K_RELATIVE:
                k_p = math.ceil(frac * keep.sum())
                if k_p:
                    ordp = np.argsort(bc["score"], kind="stable")[:k_p]
                    bc["rel"][frac] = (float(bc["y"][ordp].sum()), k_p)
                else:
                    bc["rel"][frac] = (0.0, 0)
            b["C"] = bc
        blocks[p] = b

    def statistic(pool):
        # protein multiplicity in the resampled pool: the pool is a FLAT list of
        # item dicts, so items-of-p / items-per-protein = how many times protein
        # p was drawn (protein-level bootstrap keeps whole proteins together).
        cnt = Counter(r["protein_id"] for r in pool)
        # floor division: a partially-present protein (never produced by the
        # protein-level bootstrap) counts as absent, never misaligned
        mult = {p: (cnt[p] // blocks[p]["n"] if blocks[p]["n"] else 0) for p in cnt}
        n_tot = sum(mult[p] * blocks[p]["n"] for p in cnt)
        if n_tot == 0:
            return {}
        prev = sum(mult[p] * blocks[p]["pos"] for p in cnt) / n_tot
        out = {"prevalence": prev}
        strat = ["A", "B"] + (["C"] if q is not None else [])
        for s in strat:
            parts_score, parts_y = [], []
            for p in cnt:
                sc_arr = blocks[p][s]["score"]
                if sc_arr.size and mult[p] > 0:
                    parts_score.append(np.tile(sc_arr, mult[p]))
                    parts_y.append(np.tile(blocks[p][s]["y"], mult[p]))
            if not parts_score:
                # e.g. strategy C abstains on the whole pool at this conformal
                # level: a legitimate (reportable) outcome, never a crash
                for K in K_ABSOLUTE:
                    out[f"P@{K}_{s}"] = None
                    out[f"enrich@{K}_{s}"] = None
                for frac in K_RELATIVE:
                    out[f"relP@{int(frac * 100)}%_{s}"] = None
                    out[f"relEnrich@{int(frac * 100)}%_{s}"] = None
                if s == "C":
                    out["selP_C"] = None
                    out["cov_C"] = 0.0
                continue
            score = np.concatenate(parts_score)
            yy = np.concatenate(parts_y)
            n = score.size
            order = np.argsort(score, kind="stable")
            cum = np.cumsum(yy[order])
            for K in K_ABSOLUTE:
                pk = float(cum[min(K, n) - 1] / min(K, n))
                out[f"P@{K}_{s}"] = pk
                if prev > 0:
                    out[f"enrich@{K}_{s}"] = pk / prev
            for frac in K_RELATIVE:
                hits = sum(mult[p] * blocks[p][s]["rel"][frac][0] for p in cnt)
                sel = sum(mult[p] * blocks[p][s]["rel"][frac][1] for p in cnt)
                pct = int(frac * 100)
                if sel:
                    v = hits / sel
                    out[f"relP@{pct}%_{s}"] = v
                    if prev > 0:
                        out[f"relEnrich@{pct}%_{s}"] = v / prev
                else:
                    out[f"relP@{pct}%_{s}"] = None
                    out[f"relEnrich@{pct}%_{s}"] = None
            if s == "C":
                out["selP_C"] = float(cum[-1] / n) if n else None
                out["cov_C"] = n / n_tot
        return out

    return statistic


def per_protein_hits(items, score_of, k=10):
    """hits_p(s) = true stabilizers within the top-min(k, n_p) of protein p (D-019)."""
    by_prot = defaultdict(list)
    for it in items:
        by_prot[it["protein_id"]].append(it)
    out = {}
    for p, g in by_prot.items():
        g = sorted(g, key=lambda d: (score_of(d), d["mutation"]))
        kk = min(k, len(g))
        out[p] = sum(1 for it in g[:kk] if it["ddg"] <= THETA_STAB_PRIMARY)
    return out


def paired_wilcoxon(items_tm, items_esm, k=10):
    """Per-protein paired tests (D-019) with BH-FDR."""
    hits = {}
    hits["A"] = per_protein_hits(items_tm, lambda d: d["pred_mean"], k)
    hits["B"] = per_protein_hits(items_tm, lambda d: d["pred_mean"] + Z_LCB * d["u"], k)
    hits["A_esm"] = per_protein_hits(items_esm, lambda d: d["pred_mean"], k)
    hits["B_esm"] = per_protein_hits(items_esm, lambda d: d["pred_mean"] + Z_LCB * d["u"], k)
    tests = {}
    for name, (x, y) in {"B_vs_A": ("B", "A"), "B_vs_A_esm": ("B_esm", "A_esm")}.items():
        prots = sorted(set(hits[x]) & set(hits[y]))
        dx = np.array([hits[x][p] for p in prots], dtype=float)
        dy = np.array([hits[y][p] for p in prots], dtype=float)
        diff = dx - dy
        if np.allclose(diff, 0):
            tests[name] = {"n": len(prots), "p": None, "stat": None,
                           "mean_diff": 0.0, "note": "all differences zero"}
            continue
        res = sps.wilcoxon(dx, dy, alternative="two-sided", zero_method="wilcox")
        tests[name] = {"n": len(prots), "p": float(res.pvalue),
                       "stat": float(res.statistic), "mean_diff": float(diff.mean())}
    ps = [t.get("p") for t in tests.values() if t.get("p") is not None]
    if ps:
        adj = benjamini_hochberg(ps)
        i = 0
        for t in tests.values():
            if t.get("p") is not None:
                t["p_bh"] = float(adj[i])
                i += 1
    return tests


# ------------------------------------------------------------------ figures
def _fig_ddg_distribution(items, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ddg = [it["ddg"] for it in items]
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.hist(ddg, bins=40, color="#4477aa", edgecolor="white")
    for t, c in zip(THETAS, ("#66c2a5", "#fc8d62", "#8da0cb")):
        ax.axvline(t, color=c, ls="--", lw=1.2, label=f"theta = {t}")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("experimental ddG (kcal/mol; negative = stabilizing)")
    ax.set_ylabel("mutations")
    n_stab = sum(1 for d in ddg if d <= THETA_STAB_PRIMARY)
    ax.set_title(f"S669 ddG distribution (n={len(ddg)}, stabilizing@-0.5: {n_stab})")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_pred_vs_ddg(items, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.4), constrained_layout=True)
    pred = [it["pred_mean"] for it in items]
    ddg = [it["ddg"] for it in items]
    u = [it["u"] for it in items]
    sc = ax.scatter(pred, ddg, c=u, cmap="viridis", s=14, alpha=0.8)
    lims = [min(min(pred), min(ddg)) - 0.5, max(max(pred), max(ddg)) + 0.5]
    ax.plot(lims, lims, "k--", lw=0.8)
    ax.axhline(THETA_STAB_PRIMARY, color="#66c2a5", ls=":", lw=1)
    ax.axvline(THETA_STAB_PRIMARY, color="#66c2a5", ls=":", lw=1)
    ax.set_xlabel("ThermoMPNN predicted ddG (kcal/mol)")
    ax.set_ylabel("experimental ddG (kcal/mol)")
    ax.set_title("test proteins: prediction vs truth (color = u)")
    fig.colorbar(sc, ax=ax, label="combined uncertainty u (proxy)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_precision_at_k(boot_tm, boot_esm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for arm, boot in (("ThermoMPNN", boot_tm), ("ESM-2 ensemble", boot_esm)):
        for s in ("A", "B", "C"):
            for K in K_ABSOLUTE:
                key = f"P@{K}_{s}"
                if (boot and key in boot.get("point", {})
                        and boot["point"][key] is not None):
                    rows.append((arm, s, K, boot["point"][key],
                                 boot["lo"][key], boot["hi"][key]))
    if not rows:
        return
    arms = sorted({r[0] for r in rows})
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 3.8),
                             constrained_layout=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        sub = [r for r in rows if r[0] == arm]
        xs = np.arange(len(K_ABSOLUTE))
        w = 0.26
        for i, s in enumerate(("A", "B", "C")):
            vals = [r for r in sub if r[1] == s]
            if not vals:
                continue
            y = [v[3] for v in vals]
            lo = [v[3] - v[4] for v in vals]
            hi = [v[5] - v[3] for v in vals]
            ax.bar(xs + (i - 1) * w, y, w, label=f"strategy {s}",
                   color={"A": "#4477aa", "B": "#ee6677", "C": "#228833"}[s])
            ax.errorbar(xs + (i - 1) * w, y, yerr=[lo, hi], fmt="none", ecolor="k", lw=1, capsize=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"K={k}" for k in K_ABSOLUTE])
        ax.set_ylabel("Precision@K (95% protein-level BCa CI)")
        ax.set_title(arm)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_risk_coverage(boot_tm, items, q, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = labels_dict(items, THETA_STAB_PRIMARY)
    fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
    for name, color in (("A", "#4477aa"), ("B", "#ee6677")):
        r = strategy_a(items) if name == "A" else strategy_b(items)
        rk = [(it["protein_id"], it["mutation"]) for it in r]
        cov, risk = risk_coverage_curve(labels, rk)
        ax.plot(cov, risk, label=f"strategy {name}", color=color, lw=1.5)
    if q is not None:
        rc, _ = strategy_c(items, q, THETA_STAB_PRIMARY)
        rk = [(it["protein_id"], it["mutation"]) for it in rc]
        if rk:
            cov, risk = risk_coverage_curve(labels, rk)
            ax.plot(cov, risk, label="strategy C (claimed set)", color="#228833", lw=1.5)
    prev = pool_prevalence(labels)
    ax.axhline(1 - prev, color="gray", ls="--", lw=1, label=f"random (1 - prevalence = {1-prev:.2f})")
    ax.set_xlabel("coverage (fraction of pool ranked)")
    ax.set_ylabel("selective risk (1 - precision)")
    ax.set_title("Risk-coverage on test proteins (ThermoMPNN arm)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_uncertainty(items, q, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = np.array([it["u"] for it in items])
    err = np.array([abs(it["pred_mean"] - it["ddg"]) for it in items])
    rho = sps.spearmanr(u, err).statistic
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    axes[0].scatter(u, err, s=12, alpha=0.7, color="#4477aa")
    axes[0].set_xlabel("combined uncertainty u (proxy)")
    axes[0].set_ylabel("|prediction error| (kcal/mol)")
    axes[0].set_title(f"u vs |error| (Spearman rho = {rho:.2f})")
    qs = np.quantile(u, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    bins = np.digitize(u, qs[1:-1])
    means = [err[bins == b].mean() for b in range(5)]
    axes[1].bar(np.arange(5) + 1, means, color="#ee6677")
    axes[1].set_xlabel("u quintile bin")
    axes[1].set_ylabel("mean |error| (kcal/mol)")
    inside = np.array([abs(it["pred_mean"] - it["ddg"]) <= q * (UQ_SCALE_BASE + it["u"]) for it in items])
    axes[1].set_title(f"error by u-bin; conformal coverage = {inside.mean():.2f} (target 0.90)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- run
def run(truth_csv, tm_csv, esm_csv, audit_json, out_dir, fig_dir,
        n_boot=N_BOOTSTRAP, seed=RANDOM_SEED, theta=THETA_STAB_PRIMARY):
    """Execute the full pre-registered ONE-SHOT analysis; returns the results dict."""
    out_dir = Path(out_dir)
    fig_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    records_all = load_s669(truth_csv, flip_sign=True)
    audit = json.loads(Path(audit_json).read_text())
    excluded = set(audit["excluded_from_primary"])
    tm = load_tm_cache(tm_csv)
    esm = load_esm_cache(esm_csv)
    records = [r for r in records_all
               if r.key in tm and r.key in esm and len(esm[r.key]) >= 3]
    records_clean = [r for r in records if r.protein_id not in excluded]
    cal, test = protein_level_split(records_clean, cal_frac=0.30, seed=seed)

    items_all, models = build_items(records, tm, esm)
    by_key = {(it["protein_id"], it["mutation"]): it for it in items_all}
    cal_items = [by_key[r.key] for r in cal]
    test_items = [by_key[r.key] for r in test]
    cal_info = calibrate(cal_items, items_all)
    q = cal_info["conformal_q"]

    # ---- ONE-SHOT evaluation on test (D-009) ----
    ev_tm = evaluate(test_items, theta, q=q, arm="tm")
    ev_esm = evaluate(esm_view(test_items), theta, q=None, arm="esm")

    # ---- protein-level BCa bootstrap (re-ranking inside every replicate) ----
    stat_tm = make_statistic(test_items, theta, q=q)
    boot_tm = protein_bootstrap(test_items, stat_tm, n_boot=n_boot)
    pairs_tm_res = paired_bootstrap_delta(test_items, stat_tm, PAIRS_TM, n_boot=n_boot)

    stat_esm = make_statistic(esm_view(test_items), theta, q=None)
    boot_esm = protein_bootstrap(esm_view(test_items), stat_esm, n_boot=n_boot)
    pairs_esm_res = paired_bootstrap_delta(esm_view(test_items), stat_esm, PAIRS_ESM,
                                           n_boot=n_boot)

    wilcox = paired_wilcoxon(test_items, esm_view(test_items), k=10)

    # ---- sensitivity: threshold ----
    sens_theta = {}
    for t in THETAS:
        if t == theta:
            continue
        sens_theta[str(t)] = evaluate(test_items, t, q=q, arm="tm")

    # ---- sensitivity: test plus excluded proteins (legacy full94 key) ----
    excluded_items = [by_key[r.key] for r in records if r.protein_id in excluded]
    sens_full = evaluate(test_items + excluded_items, theta, q=q, arm="tm")
    sens_full["evaluation_scope"] = "test_plus_excluded_not_full_94"

    # ---- outputs ----
    results = {
        "config": {
            "theta_primary": theta, "thetas_sensitivity": list(THETAS),
            "K_absolute": list(K_ABSOLUTE), "K_relative": list(K_RELATIVE),
            "z_lcb": Z_LCB, "conformal_alpha": CONFORMAL_ALPHA,
            "uq_scale_base": UQ_SCALE_BASE, "u_disagreement_coeff": U_DISAGREEMENT_COEFF,
            "n_bootstrap": n_boot, "bootstrap_level": BOOTSTRAP_LEVEL,
            "random_seed": seed, "esm_models_local": models,
            "n_records_joined": len(records), "n_records_total": len(records_all),
            "n_cal_proteins": len({r.protein_id for r in cal}),
            "n_test_proteins": len({r.protein_id for r in test}),
            "n_cal_mutations": len(cal), "n_test_mutations": len(test),
        },
        "calibration": cal_info,
        "tm": {"point": ev_tm, "bootstrap_bca": boot_tm, "paired_delta": {f"{x}-{y}": v for (x, y), v in pairs_tm_res.items()}},
        "esm": {"point": ev_esm, "bootstrap_bca": boot_esm, "paired_delta": {f"{x}-{y}": v for (x, y), v in pairs_esm_res.items()}},
        "wilcoxon_paired": wilcox,
        "sensitivity_theta": sens_theta,
        "sensitivity_full94": sens_full,
    }
    (out_dir / "metrics_primary.json").write_text(json.dumps(_jsonify(results), indent=2))

    # tidy CSV of bootstrap quantities
    with (out_dir / "metrics_table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "key", "point", "ci_lo", "ci_hi", "n_valid"])
        for arm, boot in (("tm", boot_tm), ("esm", boot_esm)):
            for k in boot["point"]:
                w.writerow([arm, k, boot["point"][k], boot["lo"][k], boot["hi"][k],
                            boot["n_valid"][k]])

    # per-item test predictions with ranks
    labels = labels_dict(test_items, theta)
    rank_a = {(r["protein_id"], r["mutation"]): i for i, r in enumerate(strategy_a(test_items), 1)}
    rank_b = {(r["protein_id"], r["mutation"]): i for i, r in enumerate(strategy_b(test_items), 1)}
    rc, _ = strategy_c(test_items, q, theta)
    rank_c = {(r["protein_id"], r["mutation"]): i for i, r in enumerate(rc, 1)}
    with (out_dir / "test_predictions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protein_id", "mutation", "ddg", "stabilizing", "pred_mean",
                    "pred_std", "u_dis", "u", "esm_z", "esm_z_std",
                    "conformal_upper", "rank_A", "rank_B", "rank_C", "claimed_C"])
        for it in sorted(test_items, key=lambda d: (d["protein_id"], d["mutation"])):
            k = (it["protein_id"], it["mutation"])
            w.writerow([it["protein_id"], it["mutation"], it["ddg"], int(labels[k]),
                        it["pred_mean"], it["pred_std"], round(it["u_dis"], 4),
                        round(it["u"], 4), round(it["z_stab_esm"], 4),
                        round(it["esm_z_std"], 4),
                        round(it["pred_mean"] + q * (UQ_SCALE_BASE + it["u"]), 4),
                        rank_a.get(k, ""), rank_b.get(k, ""),
                        rank_c.get(k, ""), k in rank_c])

    # figures
    _fig_ddg_distribution(items_all, fig_dir / "fig1_ddg_distribution.png")
    _fig_pred_vs_ddg(test_items, fig_dir / "fig2_pred_vs_ddg.png")
    _fig_precision_at_k(boot_tm, boot_esm, fig_dir / "fig3_precision_at_k.png")
    _fig_risk_coverage(boot_tm, test_items, q, fig_dir / "fig4_risk_coverage.png")
    _fig_uncertainty(test_items, q, fig_dir / "fig5_uncertainty_quality.png")

    return results

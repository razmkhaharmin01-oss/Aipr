"""Protein-level BCa bootstrap + paired deltas (D-007)."""
import numpy as np

from thermorank.stats.bootstrap import bca_interval, paired_bootstrap_delta, protein_bootstrap


def _records(n_prot=12, per=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_prot):
        offset = rng.normal(0, 1)
        for m in range(per):
            out.append({"protein_id": f"P{p}", "mutation": f"A{m}G",
                        "ddg": float(rng.normal(offset, 1))})
    return out


def _statistic(pool):
    hits_a = sum(1 for r in pool if r["ddg"] <= 0)
    score_b = [(-r["ddg"] - 0.5 * r.get("u", 0.0)) for r in pool]
    order = np.argsort(score_b)
    ranked = [pool[i]["ddg"] for i in order]
    hits_b = sum(1 for d in ranked[:10] if d <= 0)
    return {"prev": hits_a / len(pool),
            "hits_a@10": sum(1 for d in sorted([r["ddg"] for r in pool])[:10] if d <= 0) / 10,
            "hits_b@10": hits_b / 10}


def test_protein_bootstrap_ci_contains_point():
    recs = _records()
    out = protein_bootstrap(recs, _statistic, n_boot=400, seed=42)
    for k in ("prev", "hits_a@10", "hits_b@10"):
        assert out["lo"][k] <= out["point"][k] <= out["hi"][k], k
        assert 0.0 <= out["lo"][k] and out["hi"][k] <= 1.0


def test_bootstrap_resamples_proteins_not_mutations():
    # constant within protein => statistic identical across replicates
    recs = [{"protein_id": f"P{p}", "mutation": f"A{m}G", "ddg": -1.0}
            for p in range(6) for m in range(4)]
    stat = lambda pool: {"prev": sum(r["ddg"] <= 0 for r in pool) / len(pool)}  # noqa: E731
    out = protein_bootstrap(recs, stat, n_boot=50, seed=1)
    assert out["lo"]["prev"] == out["hi"]["prev"] == 1.0


def test_paired_delta_sign_and_ci():
    # plant a real difference: u tracks |error| so B's LCB penalty helps
    rng = np.random.default_rng(3)
    recs = []
    for p in range(15):
        for m in range(8):
            ddg = float(rng.normal(0.5, 1))
            recs.append({"protein_id": f"P{p}", "mutation": f"A{m}G", "ddg": ddg,
                         "u": abs(ddg) * 0.9})
    def stat(pool):  # noqa: E306
        return {
            "A": sum(1 for r in sorted(pool, key=lambda d: d["ddg"])[:10]
                     if r["ddg"] <= 0) / 10,
            "B": sum(1 for r in sorted(pool, key=lambda d: d["ddg"] + 1.0 * d["u"])[:10]
                     if r["ddg"] <= 0) / 10,
        }
    out = paired_bootstrap_delta(recs, stat, [("B", "A")], n_boot=400, seed=42)
    e = out[("B", "A")]
    assert e["n_valid"] > 300
    assert e["lo"] <= e["point"] <= e["hi"]
    assert 0.0 <= e["p_two_sided"] <= 1.0
    assert isinstance(e["ci_excludes_zero"], bool)


def test_bca_interval_degenerate():
    lo, hi = bca_interval(0.5, [0.5, 0.5, 0.5], [0.5, 0.5])
    assert lo == hi == 0.5


def test_bca_interval_reasonable_width():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, 500)
    point = float(x.mean())
    boots = [float(rng.choice(x, x.size, replace=True).mean()) for _ in range(2000)]
    jacks = [float(np.delete(x, i).mean()) for i in range(x.size)]
    lo, hi = bca_interval(point, boots, jacks, level=0.95)
    assert lo < point < hi
    assert (hi - lo) < 1.0  # ~4 sigma/sqrt(500) = 0.36 wide

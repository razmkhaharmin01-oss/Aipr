"""D-204 tests: protein-level (group) split conformal prediction.

Covers: per-protein score aggregation (G-mean / G-max), the finite-sample
quantile over PROTEINS, zero-scale refusal, interval construction, the
C-G certificate, honest coverage reporting, and the exchangeable synthetic
guarantees (G-max: per-mutation AND per-protein coverage >= 1-alpha;
G-mean: protein-AVERAGE coverage only, per the D-204a correction).
"""
import numpy as np
import pytest

from thermorank.uq.conformal import split_conformal_quantile
from thermorank.uq.group_conformal import (certify_stabilizing,
                                           empirical_coverage,
                                           group_conformal_quantile,
                                           group_intervals,
                                           protein_group_scores)


def _synthetic_cal_test(rng, n_cal_prot=40, n_test_prot=200,
                        per_prot=(2, 8)):
    """Exchangeable proteins with per-protein noise scales -> cal + test."""
    def draw(n_prot):
        pids, resid, scale, pred, truth = [], [], [], [], []
        for g in range(n_prot):
            k = int(rng.integers(per_prot[0], per_prot[1] + 1))
            s = rng.uniform(0.5, 2.0)
            for _ in range(k):
                pids.append(f"P{g:04d}")
                scale.append(float(s))
                resid.append(float(rng.normal(0, s)))
                pred.append(float(rng.normal(0, 1)))
                truth.append(0.0)
        return np.array(resid), np.array(scale), pids, np.array(pred)
    return draw(n_cal_prot), draw(n_test_prot)


# --- per-protein scores -------------------------------------------------------
def test_protein_scores_mean_and_max():
    r = [1.0, 3.0, 0.0]     # protein A: ratios 1, 3 -> mean 2, max 3
    s = [1.0, 1.0, 1.0]
    pids = ["A", "A", "B"]
    mean = protein_group_scores(r, s, pids, how="mean")
    mx = protein_group_scores(r, s, pids, how="max")
    assert mean["A"] == pytest.approx(2.0)
    assert mean["B"] == pytest.approx(0.0)
    assert mx["A"] == pytest.approx(3.0)
    assert mx["B"] == pytest.approx(0.0)


def test_protein_scores_use_per_mutation_scale():
    # ratios are |resid|/scale per mutation, then aggregated per protein
    # |2|/2 = 1.0 and |3|/1 = 3.0 -> mean 2.0, max 3.0
    mean = protein_group_scores([2.0, 3.0], [2.0, 1.0], ["A", "A"], how="mean")
    mx = protein_group_scores([2.0, 3.0], [2.0, 1.0], ["A", "A"], how="max")
    assert mean["A"] == pytest.approx(2.0)
    assert mx["A"] == pytest.approx(3.0)


def test_protein_scores_reject_bad_inputs():
    with pytest.raises(ValueError):
        protein_group_scores([1.0], [1.0], ["A"], how="median")
    with pytest.raises(ValueError):
        protein_group_scores([1.0, 1.0], [1.0], ["A", "A"])  # misaligned
    with pytest.raises(ValueError):
        protein_group_scores([1.0], [0.0], ["A"])  # zero scale refused


# --- group quantile ---------------------------------------------------------------
def test_group_quantile_counts_proteins_not_mutations():
    # 30 proteins x 4 mutations each = 120 cal mutations, but n = 30 proteins
    pids = [f"P{g:02d}" for g in range(30) for _ in range(4)]
    r = np.arange(120, dtype=float)
    s = np.ones(120)
    q = group_conformal_quantile(r, s, pids, alpha=0.10, how="max")
    # finite-sample over 30 proteins: k = ceil(31*0.9) = 28 -> 28th smallest
    # protein G-max score; protein g's max of {4g,...,4g+3} = 4g+3, so the
    # 28th smallest (g=27) = 4*27+3 = 111
    assert q == pytest.approx(111.0)
    # sanity: the mutation-level quantile differs (V1 behaviour)
    mut_q = split_conformal_quantile(r, alpha=0.10)
    assert mut_q == pytest.approx(108.0)
    assert q != pytest.approx(mut_q)


def test_group_quantile_gmax_ge_gmean():
    rng = np.random.default_rng(0)
    (r, s, pids, _), _ = _synthetic_cal_test(rng)
    q_mean = group_conformal_quantile(r, s, pids, 0.10, how="mean")
    q_max = group_conformal_quantile(r, s, pids, 0.10, how="max")
    assert q_max >= q_mean


# --- intervals + certificate -----------------------------------------------------
def test_group_intervals_vectorised():
    lo, hi = group_intervals([-1.0, 0.5], [2.0, 1.0], 1.5)
    assert np.allclose(lo, [-4.0, -1.0])
    assert np.allclose(hi, [2.0, 2.0])


def test_certify_stabilizing_matches_theta_rule():
    assert certify_stabilizing(-0.7, theta=-0.5) is True
    assert certify_stabilizing(-0.5, theta=-0.5) is True   # boundary inclusive
    assert certify_stabilizing(-0.4, theta=-0.5) is False


def test_certify_matches_group_intervals_pipeline():
    lo, hi = group_intervals([-1.0, -0.2], [0.4, 0.4], 1.0)
    certs = [certify_stabilizing(h, -0.5) for h in hi]
    assert certs == [True, False]
    assert certs == [bool(h <= -0.5) for h in hi]  # certificate == interval rule
    assert lo[0] == -1.4 and hi[0] == -0.6


# --- honest coverage reporting ------------------------------------------------------
def test_empirical_coverage_fields():
    r = [0.5, -0.5, 2.0]      # scales 1, q 1 -> covered, covered, NOT
    s = [1.0, 1.0, 1.0]
    pids = ["A", "A", "B"]
    cov = empirical_coverage(r, s, pids, q=1.0)
    assert cov["mutation_coverage"] == pytest.approx(2 / 3)
    assert cov["per_protein_mean_coverage"] == pytest.approx((1.0 + 0.0) / 2)
    assert cov["proteins_all_covered"] == pytest.approx(0.5)
    assert cov["mean_width"] == pytest.approx(2.0)
    assert cov["n_proteins"] == 2 and cov["n_mutations"] == 3


# --- the exchangeable guarantee (synthetic; D-204a corrected theory) -----------------
def test_gmean_covers_protein_average_not_each_mutation():
    """G-mean's honest claim: protein-AVERAGE normalized residual covered.

    D-204a: the G-mean quantile must cover the per-protein MEAN ratio at the
    target level, while per-mutation marginal coverage can be far below
    target — this test pins BOTH facts so the diagnostic can never be
    mistaken for a certificate again.
    """
    rng = np.random.default_rng(42)
    (rc, sc, pc, _), (rt, st, pt, _) = _synthetic_cal_test(rng)
    q = group_conformal_quantile(rc, sc, pc, alpha=0.10, how="mean")
    # protein-average ratio coverage (the actual guarantee) >= ~1-alpha
    scores = protein_group_scores(rt, st, pt, how="mean")
    covered_proteins = float(np.mean([v <= q for v in scores.values()]))
    assert covered_proteins >= 0.80, covered_proteins
    # ... while mutation-marginal coverage is demonstrably NOT guaranteed
    cov = empirical_coverage(rt, st, pt, q)
    assert cov["mutation_coverage"] < 0.90  # documented failure mode, not a bug


def test_gmax_marginal_coverage_reaches_target():
    """G-max (the certified variant) gives per-mutation coverage >= ~1-alpha."""
    rng = np.random.default_rng(42)
    (rc, sc, pc, _), (rt, st, pt, _) = _synthetic_cal_test(rng)
    q = group_conformal_quantile(rc, sc, pc, alpha=0.10, how="max")
    cov = empirical_coverage(rt, st, pt, q)
    # per-mutation marginal coverage >= simultaneous protein coverage >= 1-alpha
    assert cov["mutation_coverage"] >= 0.90, cov["mutation_coverage"]
    assert cov["proteins_all_covered"] >= 0.80, cov["proteins_all_covered"]


def test_gmax_covers_whole_proteins_more_often_than_gmean():
    rng = np.random.default_rng(43)
    (rc, sc, pc, _), (rt, st, pt, _) = _synthetic_cal_test(rng)
    q_mean = group_conformal_quantile(rc, sc, pc, alpha=0.10, how="mean")
    q_max = group_conformal_quantile(rc, sc, pc, alpha=0.10, how="max")
    c_mean = empirical_coverage(rt, st, pt, q_mean)
    c_max = empirical_coverage(rt, st, pt, q_max)
    # G-max is the conservative variant: wider intervals, more all-covered proteins
    assert c_max["mean_width"] >= c_mean["mean_width"]
    assert c_max["proteins_all_covered"] >= c_mean["proteins_all_covered"]


def test_group_conformal_robust_to_unbalanced_mutation_counts():
    # one giant protein (51 mutations) must not dominate the protein-level
    # quantile the way it dominated V1's mutation-level calibration
    rng = np.random.default_rng(44)
    pids = (["GIANT"] * 51
            + [f"S{g:02d}" for g in range(30) for _ in range(2)])
    r = np.r_[rng.normal(0, 5.0, 51), rng.normal(0, 0.5, 60)]  # giant is noisy
    s = np.ones(111)
    q = group_conformal_quantile(r, s, pids, alpha=0.10, how="mean")
    # protein-level: the giant contributes exactly ONE score; with 31
    # proteins k = ceil(32*0.9) = 29 < 31, so q is a SMALL-protein score and
    # stays far below the giant's noisy mean (V1 would have been dominated)
    scores = protein_group_scores(r, s, pids, how="mean")
    assert len(scores) == 31
    assert q < float(np.mean(np.abs(r[:51]))) / 2
    assert q < np.sort(list(scores.values()))[-2]  # not the giant's score

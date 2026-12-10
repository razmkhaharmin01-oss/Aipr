"""Split (inductive) conformal prediction: finite-sample quantile + coverage."""
import numpy as np
import pytest

from thermorank.uq.conformal import (conformal_interval, guaranteed_stabilizing,
                                     normalized_conformal_quantile,
                                     split_conformal_quantile)


def test_finite_sample_quantile_formula():
    scores = list(range(1, 100))  # n=99
    q = split_conformal_quantile(scores, alpha=0.1)
    # k = ceil((n+1)(1-alpha)) = ceil(100*0.9) = 90 -> 90th smallest
    assert q == 90


def test_quantile_falls_back_to_max_when_not_achievable():
    q = split_conformal_quantile([1.0, 2.0], alpha=0.1)  # ceil(3*0.9)=3 > 2
    assert q == 2.0


def test_normalized_conformal_coverage_on_synthetic():
    rng = np.random.default_rng(0)
    n = 4000
    sigma = rng.uniform(0.2, 2.0, n)
    y = rng.normal(0, sigma)
    yhat = rng.normal(0, sigma)
    q = normalized_conformal_quantile(np.abs(y - yhat), 1 + sigma, alpha=0.1)
    n2 = 8000
    s2 = rng.uniform(0.2, 2.0, n2)
    y2 = rng.normal(0, s2)
    yh2 = rng.normal(0, s2)
    cov = np.mean(np.abs(y2 - yh2) <= q * (1 + s2))
    assert 0.85 <= cov <= 0.95, cov  # ~0.90 by construction


def test_conformal_interval_and_guaranteed_stabilizing():
    lo, hi = conformal_interval(-1.0, 0.5, scale=2.0)
    assert (lo, hi) == (-2.0, 0.0)
    assert guaranteed_stabilizing(hi, theta=-0.5) is False
    assert guaranteed_stabilizing(conformal_interval(-1.0, 0.2, 2.0)[1], -0.5) is True


def test_empty_scores_raise():
    with pytest.raises(ValueError):
        split_conformal_quantile([], alpha=0.1)

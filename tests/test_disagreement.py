"""Cross-model disagreement proxy: z-scores, sign alignment, disagreement."""
import numpy as np

from thermorank.uq.disagreement import (align_esm_sign, cross_model_disagreement,
                                         zscore_per_protein)


def test_zscore_per_protein():
    vals = np.array([1.0, 2.0, 3.0, 10.0, 20.0])
    pids = ["p1", "p1", "p1", "p2", "p2"]
    z = zscore_per_protein(vals, pids)
    # p1: mean 2, std(ddof=1)=1 -> z = [-1, 0, 1]
    # p2: mean 15, std(ddof=1)=sqrt(50) -> z = [-0.7071, 0.7071]
    assert np.allclose(z, [-1, 0, 1, -0.7071068, 0.7071068])


def test_zscore_singleton_protein_gets_zero():
    z = zscore_per_protein(np.array([5.0]), ["p1"])
    assert z[0] == 0.0


def test_zscore_zero_variance_gets_zero():
    z = zscore_per_protein(np.array([2.0, 2.0, 2.0]), ["p", "p", "p"])
    assert np.allclose(z, 0.0)


def test_align_esm_sign_direction():
    # higher esm <-> lower (more stabilizing) ddg -> negative spearman -> +1
    # (needs >= min_pairs=8 pairs, else the prior +1 is returned)
    esm = np.arange(1.0, 11.0)
    ddg = np.linspace(2.0, -2.0, 10)  # strictly decreasing
    assert align_esm_sign(esm, ddg) == 1.0
    # higher esm <-> higher ddg (destabilizing) -> flip
    assert align_esm_sign(esm, -ddg) == -1.0
    # too few pairs -> prior +1
    assert align_esm_sign([1.0], [1.0]) == 1.0


def test_cross_model_disagreement():
    a = np.array([1.0, 0.0, -1.0])
    b = np.array([0.0, 0.0, 0.0])
    d = cross_model_disagreement(a, b)
    assert np.allclose(d, [1.0, 0.0, 1.0])
    with np.testing.assert_raises(ValueError):
        cross_model_disagreement(a, b[:2])

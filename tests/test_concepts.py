"""D-203 tests: four separated uncertainty concepts + calibrated scale model.

Covers: PAV isotonic regression correctness, unit separation, group-aware
cross-validation, the pre-registered personalization acceptance rule
(including the honest constant fallback when there is no signal), scale
flooring, and the uncertainty-error association diagnostics.
"""
import numpy as np
import pytest

from thermorank.uq.concepts import (CV_MIN_IMPROVEMENT, SCALE_FLOOR,
                                    ConstantScaleModel, IsotonicScaleModel,
                                    UncertaintyBundle,
                                    build_uncertainty_bundles,
                                    isotonic_predict, model_disagreement,
                                    model_uncertainty,
                                    pool_adjacent_violators,
                                    select_scale_model,
                                    uncertainty_error_association)


# --- PAV isotonic regression ---------------------------------------------------
def test_pav_monotone_data_is_unchanged():
    x = [1.0, 2.0, 3.0, 4.0]
    y = [1.0, 2.0, 3.0, 4.0]
    xs, yhat = pool_adjacent_violators(x, y)
    assert np.allclose(yhat, [1, 2, 3, 4])


def test_pav_pools_decreasing_runs():
    # classic example: y = [3, 2, 1] must pool to one block of level 2
    _, yhat = pool_adjacent_violators([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert np.allclose(yhat, [2.0, 2.0, 2.0])


def test_pav_partial_pooling():
    # [4, 1, 3, 2] -> [2.5, 2.5, 2.5, 2.5]; with x sorted the fit is
    # monotone and equals the best non-decreasing L2 approximation
    _, yhat = pool_adjacent_violators([1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 3.0, 2.0])
    assert np.all(np.diff(yhat) >= -1e-12)          # monotone
    assert abs(float(np.mean(yhat)) - 2.5) < 1e-12  # mean preserved


def test_isotonic_predict_step_interpolation():
    fit = pool_adjacent_violators([1.0, 2.0, 3.0], [1.0, 2.0, 2.0])
    # below min -> first level; between 1 and 2 -> level of x=1; above -> last
    got = isotonic_predict(fit, [0.0, 1.5, 2.5, 9.0])
    assert np.allclose(got, [1.0, 1.0, 2.0, 2.0])


# --- concepts 1 and 2: no unit mixing -------------------------------------------
def test_model_uncertainty_clips_negatives():
    got = model_uncertainty([0.3, -0.1, 0.0])
    assert np.allclose(got, [0.3, 0.0, 0.0])


def test_model_disagreement_shape_and_value():
    got = model_disagreement([1.0, -0.5], [0.25, -0.5])
    assert np.allclose(got, [0.75, 0.0])
    with pytest.raises(ValueError):
        model_disagreement([1.0, 2.0], [1.0])


# --- scale models -----------------------------------------------------------------
def test_constant_scale_model_median_and_floor():
    m = ConstantScaleModel.fit([1.0, 2.0, 3.0, 4.0])
    assert m.scale == pytest.approx(2.5)
    assert np.allclose(m.predict(n=3), [2.5, 2.5, 2.5])
    tiny = ConstantScaleModel.fit([0.01])
    assert tiny.scale == pytest.approx(SCALE_FLOOR)  # floored


def test_isotonic_scale_model_predicts_floored_and_monotone():
    rng = np.random.default_rng(0)
    std = rng.uniform(0, 2, 200)
    dis = rng.uniform(0, 3, 200)
    resid = np.clip(0.5 + 0.8 * std, 0, None) + rng.normal(0, 0.05, 200)
    m = IsotonicScaleModel.fit_with_weights(1.0, 0.0, std, dis, resid)
    s = m.predict(std, dis)
    assert np.all(s >= SCALE_FLOOR)
    order = np.argsort(m.score(std, dis))
    assert np.all(np.diff(s[order]) >= -1e-9)  # isotone in the score


# --- pre-registered model selection ------------------------------------------------
def test_select_scale_model_personalizes_when_signal_exists():
    rng = np.random.default_rng(1)
    n = 200
    std = rng.uniform(0.05, 2.0, n)
    dis = rng.uniform(0.0, 1.0, n)
    # strong signal: error grows ~linearly with std, noise tiny
    abs_resid = 0.4 + 1.2 * std + rng.normal(0, 0.02, n)
    pids = [f"P{i % 10:02d}" for i in range(n)]  # 10 proteins, mixed folds
    out = select_scale_model(std, dis, abs_resid, pids)
    assert out["personalized"] is True
    assert out["model"].kind == "isotonic"
    assert out["cv_rmse_best"] < out["cv_rmse_constant"]
    # predictions must track the true scale, not the constant
    s = out["model"].predict(std, dis)
    assert float(np.corrcoef(s, abs_resid)[0, 1]) > 0.9


def test_select_scale_model_falls_back_to_constant_without_signal():
    rng = np.random.default_rng(2)
    n = 300
    std = rng.uniform(0.05, 2.0, n)
    dis = rng.uniform(0.0, 1.0, n)
    # NO signal: |err| independent of both concepts
    abs_resid = 1.0 + rng.normal(0, 0.3, n)
    pids = [f"P{i % 12:02d}" for i in range(n)]
    out = select_scale_model(std, dis, abs_resid, pids)
    assert out["personalized"] is False
    assert out["choice"] == "constant_fallback"
    assert out["model"].kind == "constant"
    assert out["model"].scale == pytest.approx(float(np.median(abs_resid)), rel=0.1)


def test_select_scale_model_improves_by_pre_registered_margin():
    # the acceptance rule requires >= CV_MIN_IMPROVEMENT relative gain
    rng = np.random.default_rng(3)
    n = 250
    std = rng.uniform(0.05, 2.0, n)
    dis = rng.uniform(0.0, 1.0, n)
    # WEAK signal: correlation exists but the gain is tiny -> must fall back
    abs_resid = 1.0 + 0.05 * std + rng.normal(0, 0.5, n)
    pids = [f"P{i % 10:02d}" for i in range(n)]
    out = select_scale_model(std, dis, abs_resid, pids)
    # whichever way it lands, the rule must be honoured exactly:
    if out["personalized"]:
        assert out["cv_rmse_best"] <= (1.0 - CV_MIN_IMPROVEMENT) * out["cv_rmse_constant"]
    else:
        assert out["cv_rmse_best"] > (1.0 - CV_MIN_IMPROVEMENT) * out["cv_rmse_constant"]


def test_select_scale_model_validates_inputs():
    with pytest.raises(ValueError):
        select_scale_model([1.0], [1.0], [1.0], [])   # ids misaligned
    with pytest.raises(ValueError):
        select_scale_model([], [], [], [])            # nothing to fit on


# --- bundles -----------------------------------------------------------------------
def test_bundle_fields_and_floor():
    cal = ConstantScaleModel.fit([1.0, 2.0, 3.0])
    bundles = build_uncertainty_bundles([0.5, 0.1], [0.2, 0.0], cal, cal.scale)
    assert all(isinstance(b, UncertaintyBundle) for b in bundles)
    assert bundles[0].model_uncertainty == pytest.approx(0.5)
    assert bundles[1].model_disagreement == pytest.approx(0.0)
    assert bundles[0].calibration_error == pytest.approx(cal.scale)
    assert bundles[0].prediction_uncertainty == pytest.approx(cal.scale)


# --- association diagnostics ----------------------------------------------------------
def test_association_detects_known_correlation():
    rng = np.random.default_rng(4)
    n = 300
    u = rng.uniform(0, 1, n)
    e = u + rng.normal(0, 0.15, n)
    pids = [f"P{i % 15:02d}" for i in range(n)]
    d = uncertainty_error_association(u, e, pids)
    assert d["spearman_all"] > 0.8
    assert d["spearman_within_mean"] is not None
    assert d["abs_err_by_quintile"][0] < d["abs_err_by_quintile"][4]
    assert d["n_proteins_within"] == 15


def test_association_quintiles_monotone_for_monotone_data():
    rng = np.random.default_rng(5)
    u = rng.uniform(0, 10, 250)
    e = 2.0 * u
    d = uncertainty_error_association(u, e)
    q = d["abs_err_by_quintile"]
    assert all(q[i] < q[i + 1] for i in range(4))


def test_association_rejects_tiny_input():
    with pytest.raises(ValueError):
        uncertainty_error_association([1.0, 2.0], [0.1, 0.2])

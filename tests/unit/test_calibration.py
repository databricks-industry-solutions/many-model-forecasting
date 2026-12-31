"""Unit tests for the calibration math in mmf_sa.intervals.

Tests cover:
- Finite-sample conformal ranks and infinite-bound flags
- Group merging, shrinkage limits, horizon pooling, clipping and uncrossing
- Rejection of unknown CQR settings
- Golden tests of the calibration (numpy_fit, and calibrate_model_spark) against the reference experiment notebook
  that chose the defaults,
  on a 30-series M5 sample:
  features and classes, residual conformal (marginal, group, series shrinkage),
  native bands and every CQR variant MMF accepts. The fixture is built by
  tests/unit/data/make_calibration_golden.py.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from mmf_sa.exceptions import ConfigurationError
from mmf_sa.intervals import conformal
from mmf_sa.intervals.calibration_config import resolve_clip_lower, resolve_prediction_intervals_conf
from mmf_sa.intervals.conformal import (
    conformal_rank, cqr_bounds, finalize_bounds, interval_metrics, residual_bounds, scaled_absolute_error,
    step_ratio, wis_from_metrics,
)

from mmf_sa.intervals import spark as cs

from .calibration_reference import numpy_fit, spark_fit

GOLDEN = pathlib.Path(__file__).parent / "data" / "calibration_golden.npz"
TOL = 1e-9


def _pi(method="conformal", **coverage):
    """
    A resolved block with min_scores_per_group 1 (no group is merged) and the given coverage settings, without the
    backtest scale floor: these tests check the fit at the history scale (the notebook's), the floor is tested in
    test_numerical_edge_cases.py.
    """
    return resolve_prediction_intervals_conf(
        {"method": method, "coverage": {"min_scores_per_group": 1, "backtest_scale_floor": 0.0, **coverage}})


def _fit(scores, level, labels=None, **coverage):
    """numpy_fit on residual scores (y = scores, yhat = 0, sigma = 1): q_lo, q_hi and infinite."""
    return numpy_fit(scores, np.zeros_like(scores), np.ones(len(scores)), _pi(**coverage), level, labels=labels)


# --- Ranks and small helpers -----------------------------------------------------------


@pytest.mark.parametrize("n, q, upper, expected", [
    (9, 0.9, True, (9, False)),      # ceil(10 * 0.9) = 9
    (8, 0.9, True, (8, True)),       # ceil(9 * 0.9) = 9 > 8: infinite bound
    (19, 0.95, True, (19, False)),
    (100, 0.95, True, (96, False)),  # ceil(101 * 0.95) = 96
    (100, 0.05, False, (5, False)),  # floor(101 * 0.05) = 5
    (10, 0.05, False, (1, True)),    # floor(11 * 0.05) = 0 < 1
    (10, 0.8, True, (9, False)),     # ceil(8.8) = 9, with the float rounding guard
])
def test_conformal_rank(n, q, upper, expected):
    assert conformal_rank(n, q, upper) == expected


def test_step_ratio_floors_its_denominator_and_clips_at_zero():
    # A pooled tail near zero: the denominator is floored at 0.1 x the spread (4), keeping its sign.
    np.testing.assert_allclose(step_ratio(np.array([[-1.0, -2.0]]), np.array([-1e-6]), np.array([4.0]), -1.0),
                               [[2.5, 5.0]])
    # A step whose tail has the other sign than the pooled tail: the ratio is clipped at 0, not inverted.
    np.testing.assert_allclose(step_ratio(np.array([[1.0, -1.0, 2.0]]), np.array([1.0]), np.array([2.0]), 1.0),
                               [[1.0, 0.0, 2.0]])
    # A pooled tail of exactly 0 takes the default sign of its side.
    np.testing.assert_allclose(step_ratio(np.array([[-1.0]]), np.array([0.0]), np.array([2.0]), -1.0), [[5.0]])


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    return rng.standard_normal((40, 6, 5))


def test_series_shrinkage_limits(scores):
    labels = np.array(["g1"] * 20 + ["g2"] * 20, dtype=object)
    g_lo, g_hi, _ = _fit(scores, 80, labels, target="group", group_col="auto")
    # kappa -> infinity: lambda -> 0, the series target falls back to its group.
    s_lo, s_hi, _ = _fit(scores, 80, labels, target="series", group_col="auto", shrinkage_kappa=1e12)
    np.testing.assert_allclose(s_lo, g_lo, atol=1e-9)
    np.testing.assert_allclose(s_hi, g_hi, atol=1e-9)
    # Without horizon pooling, the per-series quantiles come from the W windows of each step.
    p_lo, p_hi, inf = _fit(scores, 80, labels, target="series", group_col="auto", pool_horizon=False)
    assert p_lo.shape == p_hi.shape == (40, 5)
    assert (p_lo <= p_hi).all()
    # 6 windows are not enough for a finite 80% per-series rank, but each group's tail (120 scores per step) is
    # finite: no series is flagged.
    assert not inf.any()


def test_marginal_equals_group_with_one_label(scores):
    m = _fit(scores, 95, target="marginal")
    g = _fit(scores, 95, np.array(["x"] * 40, dtype=object), target="group", group_col="auto")
    for a, b in zip(m, g):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("key, value", [("cqr_score", "abs"), ("cqr_pool", "store"), ("cqr_tail_split", "upper")])
def test_cqr_rejects_unknown_options(key, value):
    with pytest.raises(ConfigurationError, match=key):
        resolve_prediction_intervals_conf({key: value})


def test_enabled_is_not_a_calibration_setting():
    """calibrate_intervals always calibrates: enabled is a key of run_forecast's block only."""
    assert "enabled" not in resolve_prediction_intervals_conf({})
    with pytest.raises(ConfigurationError, match="Unknown key.*enabled"):
        resolve_prediction_intervals_conf({"enabled": True})


def test_resolve_clip_lower():
    assert resolve_clip_lower("auto", 0.0) == 0.0
    assert resolve_clip_lower("auto", -1.0) is None
    assert resolve_clip_lower("none", 5.0) is None
    assert resolve_clip_lower(2, -1.0) == 2.0


def test_finalize_bounds_clips_then_uncrosses():
    lo = np.array([[[-1.0, 0.5, 2.0]]])
    hi = np.array([[[-0.5, 1.0, 1.0]]])
    flo, fhi = finalize_bounds(lo, hi, 0.0)
    np.testing.assert_array_equal(flo, [[[0.0, 0.5, 2.0]]])
    np.testing.assert_array_equal(fhi, [[[0.0, 1.0, 2.0]]])
    nlo, nhi = finalize_bounds(lo, hi, None)
    np.testing.assert_array_equal(nlo, lo)
    np.testing.assert_array_equal(nhi, [[[-0.5, 1.0, 2.0]]])


def test_interval_metrics():
    y = np.array([[[0.0, 5.0, 10.0, 3.0]]])
    lo = np.full_like(y, 1.0)
    hi = np.full_like(y, 4.0)
    m = interval_metrics(y, lo, hi, np.array([2.0]), 80)
    assert m["coverage"][0] == pytest.approx(0.25)
    assert m["width"][0] == pytest.approx(1.5)
    # interval score: width 3 + penalties 2/0.2 * (1 + 1 + 6) = 83, over 4 points, / sigma 2
    assert m["msis"][0] == pytest.approx((4 * 3 + 10 * (1 + 1 + 6)) / 4 / 2)
    # One point below lo (0), two above hi (5 and 10), one covered (3).
    assert m["miss_lo"][0] == pytest.approx(0.25)
    assert m["miss_hi"][0] == pytest.approx(0.5)
    assert m["coverage"][0] + m["miss_lo"][0] + m["miss_hi"][0] == pytest.approx(1.0)


def test_wis_hand_example():
    # Two levels, one series, one window of four points; sigma 2; point forecast 2 everywhere.
    y = np.array([[[0.0, 5.0, 10.0, 3.0]]])
    yhat = np.full_like(y, 2.0)
    sigma = np.array([2.0])
    ae = scaled_absolute_error(y, yhat, sigma)
    # mean |y - yhat| = (2 + 3 + 8 + 1) / 4 = 3.5, over sigma 2.
    np.testing.assert_allclose(ae, [[1.75]])
    m80 = interval_metrics(y, np.full_like(y, 1.0), np.full_like(y, 4.0), sigma, 80)
    m95 = interval_metrics(y, np.zeros_like(y), np.full_like(y, 6.0), sigma, 95)
    # 80%: scores 13, 13, 63, 3 -> mean 23, over 2. 95%: scores 6, 6, 166, 6 -> mean 46, over 2.
    assert m80["msis"][0] == pytest.approx(11.5)
    assert m95["msis"][0] == pytest.approx(23.0)
    # (0.5 * 1.75 + 0.2 / 2 * 11.5 + 0.05 / 2 * 23) / (2 + 0.5) = 2.6 / 2.5
    wis = wis_from_metrics(ae[:, 0], {80: m80["msis"], 95: m95["msis"]}, [80, 95])
    assert wis[0] == pytest.approx(1.04)


def test_wis_with_one_level_mixes_scaled_ae_and_msis():
    ae, msis = np.array([0.5, 2.0]), np.array([3.0, 1.0])
    # alpha = 0.2 at 80%: wis = (0.5 * ae + alpha / 2 * msis) / 1.5
    np.testing.assert_allclose(wis_from_metrics(ae, {80: msis}, [80]), (0.5 * ae + 0.1 * msis) / 1.5)


# --- Golden tests against the experiment notebook --------------------------------------


@pytest.fixture(scope="module")
def golden():
    data = np.load(GOLDEN)
    g = {k: data[k] for k in data.files}
    rows = json.loads(str(g.pop("expected")))
    g["expected"] = {(r["method"], r["model"], r["W"], r["level"]): r for r in rows}
    return g


def _check(golden, key, y, lo, hi):
    expected = golden["expected"][key]
    m = interval_metrics(y, lo, hi, golden["sigma"], key[3])
    assert m["coverage"].mean() == pytest.approx(expected["coverage"], abs=TOL), key
    assert m["msis"].mean() == pytest.approx(expected["msis"], abs=TOL), key
    assert m["width"].mean() == pytest.approx(expected["scaled_width"], abs=TOL), key


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    return spark_session


def test_golden_features(golden, spark):
    """spark.series_features and spark.classify on the notebook's histories (365 days before the first window)."""
    ids = np.array([f"s{i:05d}" for i in range(len(golden["hist_y"]))], dtype=object)
    start = pd.Timestamp("2024-01-01")
    days = golden["hist_y"].shape[1]
    train = spark.createDataFrame(pd.DataFrame({
        "uid": np.repeat(ids, days), "ds": np.tile(pd.date_range(start, periods=days), len(ids)),
        "y": golden["hist_y"].ravel().astype(float)}), "uid string, ds timestamp, y double")
    first = spark.createDataFrame(pd.DataFrame({"uid": ids, "_first_window": start + pd.Timedelta(days=days)}))
    feats = cs.series_features(train, first, "uid", "ds", "y", 7, days)  # scale_floor 0: the notebook's scale
    classes = cs.classify(feats, "uid").toPandas().set_index("uid").loc[ids]
    np.testing.assert_allclose(classes["sigma"], golden["sigma"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(classes["sb_class"], golden["sb"])
    np.testing.assert_array_equal(classes["abc_class"], golden["abc"])
    np.testing.assert_array_equal(classes["xyz_class"], golden["xyz"])
    np.testing.assert_array_equal(classes["abc_xyz"], golden["abc_xyz"])


def _notebook_step_ratio(g, pooled, spread, default_sign):
    """The notebook's step profile: g / pooled, with |pooled| > 1e-9 as the only guard (no floor, no clip)."""
    ok = np.abs(pooled) > 1e-9
    return np.where(ok[:, None], g / np.where(ok, pooled, 1.0)[:, None], 1.0)


@pytest.mark.parametrize("model", ["CrostonSBA", "AutoETS"])
@pytest.mark.parametrize("W", [3, 12])
@pytest.mark.parametrize("level", [80, 95])
def test_golden_residual_conformal(golden, model, W, level, monkeypatch):
    # MMF floors and clips the step profile (conformal.step_ratio); in the small ABC x XYZ and Syntetos-Boylan groups
    # of this sample that changes a few series (coverage +0.1 to +0.2 points, MSIS -0.8% at most). The notebook's
    # form is put back here, so that the rest of the fit is checked against the notebook.
    monkeypatch.setattr(conformal, "step_ratio", _notebook_step_ratio)
    sigma = golden["sigma"]
    yhat_cal = np.nan_to_num(np.maximum(golden[f"{model}_cal"], 0.0))[:, -W:, :]
    yhat_test = np.nan_to_num(np.maximum(golden[f"{model}_test"], 0.0))
    y_cal = golden["Y_cal"][:, -W:, :]

    methods = {"marginal": ("marginal", None, None)}
    for col in ("sb", "abc", "abc_xyz"):
        methods[f"group:{col}"] = ("group", golden[col], None)
    for kappa in (5, 10, 20, 40):
        methods[f"series_shrink_nW:abc_xyz:k{kappa}"] = ("series", golden["abc_xyz"], kappa)
        sb_name = "series_shrink_nW" if kappa == 20 else f"series_shrink_nW:sb:k{kappa}"
        methods[sb_name] = ("series", golden["sb"], kappa)

    for name, (target, labels, kappa) in methods.items():
        pi = _pi(target=target, group_col=None if labels is None else "auto", shrinkage_kappa=kappa or 10)
        q_lo, q_hi, _ = numpy_fit(y_cal, yhat_cal, sigma, pi, level, labels=labels)
        lo, hi = residual_bounds(yhat_test, sigma, q_lo, q_hi)
        # The notebook clipped lo at 0 without uncrossing residual bounds.
        _check(golden, (name, model, W, level), golden["Y_test"], np.maximum(lo, 0.0), hi)


def _native(golden, side, level, part, fallback):
    cube = golden[f"AutoETS_{side}_{level}_{part}"]
    return np.where(np.isfinite(cube), cube, fallback)


@pytest.mark.parametrize("level", [80, 95])
def test_golden_native_band(golden, level):
    yhat_test = np.maximum(golden["AutoETS_test"], 0.0)
    lo = _native(golden, "lo", level, "test", yhat_test)
    hi = _native(golden, "hi", level, "test", yhat_test)
    _check(golden, ("baseline:native", "AutoETS", 0, level), golden["Y_test"], np.maximum(lo, 0.0), hi)


CQR_VARIANTS = {
    "cqr_sym": ("symmetric", "adaptive"),
    "cqr_asym": ("asymmetric", "equal"),
    "cqr_asym_1t": ("asymmetric", "adaptive"),
    "cqr_scaled": ("scaled", "adaptive"),
}
CQR_POOLS = {"marginal": ("marginal", None), "abc_xyz": ("group", None), "series_abc_xyz_k10": ("series", 10)}
# calibration_config rejects the scaled score with a per-series pool (near-zero native half-widths blow it up).
CQR_REJECTED = {"cqr_scaled:series_abc_xyz_k10"}


@pytest.mark.parametrize("W", [3, 12])
@pytest.mark.parametrize("level", [80, 95])
def test_golden_cqr(golden, W, level):
    sigma = golden["sigma"]
    yhat_cal = np.nan_to_num(np.maximum(golden["AutoETS_cal"], 0.0))
    yhat_test = np.maximum(golden["AutoETS_test"], 0.0)
    # Bands are clipped at 0 in calibration (clip_lower) and test alike, as the forecast bands will be.
    native = {lv: tuple(_native(golden, side, lv, "cal", yhat_cal)[:, -W:, :] for side in ("lo", "hi"))
              for lv in (80, 95)}
    lo_t = np.maximum(_native(golden, "lo", level, "test", yhat_test), 0.0)
    hi_t = _native(golden, "hi", level, "test", yhat_test)
    labels = golden["abc_xyz"].astype(object)

    for variant, (score, tail_split) in CQR_VARIANTS.items():
        for pool_name, (pool, kappa) in CQR_POOLS.items():
            if f"{variant}:{pool_name}" in CQR_REJECTED:
                continue
            pi = resolve_prediction_intervals_conf({
                "method": "cqr", "cqr_score": score, "cqr_tail_split": tail_split, "cqr_pool": pool,
                "coverage": {"min_scores_per_group": 1, "shrinkage_kappa": kappa or 10, "backtest_scale_floor": 0.0,
                             "group_col": None if pool == "marginal" else "auto"}})
            q_lo, q_hi, _ = numpy_fit(golden["Y_cal"][:, -W:, :], yhat_cal[:, -W:, :], sigma, pi, level, labels=labels,
                                      band=native[level], clip_lower=0.0)
            lo, hi = cqr_bounds(yhat_test, lo_t, hi_t, sigma, q_lo, q_hi, score)
            lo, hi = finalize_bounds(lo, hi, 0.0)
            _check(golden, (f"{variant}:{pool_name}", "AutoETS", W, level), golden["Y_test"], lo, hi)


def _residual_methods(golden):
    methods = {"marginal": ("marginal", None, None)}
    for col in ("sb", "abc", "abc_xyz"):
        methods[f"group:{col}"] = ("group", golden[col].astype(object), None)
    for kappa in (5, 10, 20, 40):
        methods[f"series_shrink_nW:abc_xyz:k{kappa}"] = ("series", golden["abc_xyz"].astype(object), kappa)
        methods["series_shrink_nW" if kappa == 20 else f"series_shrink_nW:sb:k{kappa}"] = (
            "series", golden["sb"].astype(object), kappa)
    return methods


def _cqr_pi(score, tail_split, pool, kappa):
    return resolve_prediction_intervals_conf({
        "method": "cqr", "cqr_score": score, "cqr_tail_split": tail_split, "cqr_pool": pool,
        "coverage": {"min_scores_per_group": 1, "shrinkage_kappa": kappa or 10, "backtest_scale_floor": 0.0,
                     "group_col": None if pool == "marginal" else "auto"}})


@pytest.mark.parametrize("W", [3, 12])
def test_spark_golden_residual_conformal(golden, spark, W, monkeypatch):
    """
    calibrate_model_spark on the notebook's backtests (CrostonSBA): its corrections equal numpy_fit's for every
    residual variant, and its held-out metrics equal the notebook's wherever MMF's step-profile guard changes nothing
    (the guard only touches some series of the small groups; numpy_fit with the notebook's profile finds them).
    """
    sigma = golden["sigma"]
    yhat_cal = np.nan_to_num(np.maximum(golden["CrostonSBA_cal"], 0.0))[:, -W:, :]
    yhat_test = np.nan_to_num(np.maximum(golden["CrostonSBA_test"], 0.0))
    y_cal = golden["Y_cal"][:, -W:, :]
    exact = 0
    for name, (target, labels, kappa) in _residual_methods(golden).items():
        pi = _pi(target=target, group_col=None if labels is None else "auto", shrinkage_kappa=kappa or 10)
        got, _ = spark_fit(spark, y_cal, yhat_cal, sigma, pi, labels=labels)
        for level in (80, 95):
            q_lo, q_hi, _ = numpy_fit(y_cal, yhat_cal, sigma, pi, level, labels=labels)
            np.testing.assert_allclose(got[level]["q_lo"], q_lo, rtol=0, atol=1e-12, err_msg=name)
            np.testing.assert_allclose(got[level]["q_hi"], q_hi, rtol=0, atol=1e-12, err_msg=name)
            with monkeypatch.context() as m:
                m.setattr(conformal, "step_ratio", _notebook_step_ratio)
                n_lo, n_hi, _ = numpy_fit(y_cal, yhat_cal, sigma, pi, level, labels=labels)
            if np.array_equal(n_lo, q_lo) and np.array_equal(n_hi, q_hi):
                lo, hi = residual_bounds(yhat_test, sigma, got[level]["q_lo"], got[level]["q_hi"])
                _check(golden, (name, "CrostonSBA", W, level), golden["Y_test"], np.maximum(lo, 0.0), hi)
                exact += 1
    assert exact >= 8  # marginal and the three groups at both levels, at least


@pytest.mark.parametrize("W", [3, 12])
def test_spark_golden_cqr(golden, spark, W):
    """calibrate_model_spark on the notebook's AutoETS backtests and bands: every CQR variant MMF accepts gives the
    notebook's held-out metrics (the step-profile guard does not apply to CQR)."""
    sigma = golden["sigma"]
    yhat_cal = np.nan_to_num(np.maximum(golden["AutoETS_cal"], 0.0))[:, -W:, :]
    yhat_test = np.maximum(golden["AutoETS_test"], 0.0)
    native = {lv: tuple(_native(golden, side, lv, "cal", np.nan_to_num(np.maximum(golden["AutoETS_cal"], 0.0)))
                        [:, -W:, :] for side in ("lo", "hi")) for lv in (80, 95)}
    labels = golden["abc_xyz"].astype(object)
    for variant, (score, tail_split) in CQR_VARIANTS.items():
        for pool_name, (pool, kappa) in CQR_POOLS.items():
            if f"{variant}:{pool_name}" in CQR_REJECTED:
                continue
            pi = _cqr_pi(score, tail_split, pool, kappa)
            got, _ = spark_fit(spark, golden["Y_cal"][:, -W:, :], yhat_cal, sigma, pi, labels=labels, native=native,
                               clip_lower=0.0)
            for level in (80, 95):
                assert got[level]["method"] == "cqr"
                lo_t = np.maximum(_native(golden, "lo", level, "test", yhat_test), 0.0)
                hi_t = _native(golden, "hi", level, "test", yhat_test)
                lo, hi = finalize_bounds(*cqr_bounds(yhat_test, lo_t, hi_t, sigma, got[level]["q_lo"],
                                                     got[level]["q_hi"], score), 0.0)
                _check(golden, (f"{variant}:{pool_name}", "AutoETS", W, level), golden["Y_test"], lo, hi)


def test_golden_covers_all_expected_rows(golden):
    """Every notebook row of the methods MMF implements is checked by a golden test above."""
    residual = {"marginal", "group:sb", "group:abc", "group:abc_xyz", "series_shrink_nW"}
    residual |= {f"series_shrink_nW:{g}:k{k}" for g in ("sb", "abc_xyz") for k in (5, 10, 20, 40)} - {
        "series_shrink_nW:sb:k20"}
    cqr = {f"{v}:{p}" for v in CQR_VARIANTS for p in CQR_POOLS} - CQR_REJECTED
    methods = {k[0] for k in golden["expected"]}
    assert residual | cqr | {"baseline:native"} <= methods
    # Not implemented in MMF: business-column groupings, the W*H shrinkage variant, product baselines, and the
    # combination calibration_config rejects.
    assert methods - residual - cqr - {"baseline:native"} == {
        "group:err_tier", "group:category", "group:store", "group:sb_x_category", "series_shrink_nWH",
        "baseline:nixtla_series_step", "baseline:autogluon_series_pooled"} | CQR_REJECTED

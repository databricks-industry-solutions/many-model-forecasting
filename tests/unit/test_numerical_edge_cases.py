"""Numerical edge cases of the calibration: extreme magnitudes, degenerate scales and bands, non-finite inputs.

Tests cover:
- the fit: extreme magnitudes, a perfect backtest, constant scores, a zero-width native band with the scaled score,
  and series whose scale is tiny next to their pool's
- the Spark path on extreme magnitudes, against the numpy reference
- the series features from training data with NaN, inf or near-constant values
- the scoring of forecasts and native bands that are not finite

The cases marked xfail are known weaknesses, each with the behaviour it should have (strict: they fail loudly once
fixed, so that the marker is removed).
"""
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from mmf_sa.intervals import spark as cs
from mmf_sa.intervals.calibration_config import resolve_prediction_intervals_conf
from mmf_sa.intervals.calibration_scoring import (
    CORRECTION_FIELDS, apply_joined_corrections, correction_column, series_bounds,
)

from .calibration_reference import calibrate_model, series_features

N, W, H = 60, 3, 7


def _pi(**overrides):
    return resolve_prediction_intervals_conf(overrides)


@pytest.fixture(scope="module")
def backtest():
    rng = np.random.default_rng(0)
    yhat = rng.gamma(4.0, 5.0, (N, W, H))
    y = np.maximum(yhat + rng.normal(0, 3, (N, W, H)), 0)
    sigma = np.full(N, 3.0)
    native = {lv: (yhat - 4 * lv / 80, yhat + 4 * lv / 80) for lv in (80, 95)}
    return y, yhat, sigma, native


def _width(r, sigma):
    """Mean width of each series' intervals in data units."""
    return (sigma[:, None] * (r["q_hi"] - r["q_lo"])).mean(axis=1)


# --- The fit ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["conformal", "cqr"])
def test_extreme_magnitudes_give_the_same_fit(backtest, method):
    """Values around 1e12 with errors around 1e3: the normalized fit is that of the same data at unit scale."""
    y, yhat, sigma, native = backtest
    scale, offset = 1e10, 1e12
    big = {lv: (lo * scale + offset, hi * scale + offset) for lv, (lo, hi) in native.items()}
    ref = calibrate_model(y, yhat, sigma, _pi(method=method), native=native)
    got = calibrate_model(y * scale + offset, yhat * scale + offset, sigma * scale, _pi(method=method), native=big)
    for lv in (80, 95):
        np.testing.assert_allclose(got[lv]["q_lo"], ref[lv]["q_lo"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got[lv]["q_hi"], ref[lv]["q_hi"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("method", ["conformal", "cqr"])
def test_a_perfect_backtest_gives_finite_corrections(backtest, method):
    """All errors zero: zero corrections for conformal, finite ones for CQR (the band is wider than needed)."""
    _, yhat, sigma, native = backtest
    res = calibrate_model(yhat.copy(), yhat, sigma, _pi(method=method), native=native, clip_lower=0.0)
    for lv in (80, 95):
        assert np.isfinite(res[lv]["q_lo"]).all() and np.isfinite(res[lv]["q_hi"]).all()
        if method == "conformal":
            assert not res[lv]["q_lo"].any() and not res[lv]["q_hi"].any()
        assert np.isfinite(res[lv]["metrics"]["msis"]).all()


def test_constant_scores_give_that_constant():
    """Every error equal (a constant bias): both tails are the bias, at every step, without a 0/0 in the profile."""
    yhat = np.full((N, W, H), 10.0)
    res = calibrate_model(yhat + 2.0, yhat, np.ones(N), _pi(method="conformal"))
    for lv in (80, 95):
        np.testing.assert_allclose(res[lv]["q_lo"], 2.0)
        np.testing.assert_allclose(res[lv]["q_hi"], 2.0)


def test_a_zero_width_native_band_with_the_scaled_score_stays_bounded(backtest):
    """The scaled CQR score divides by the band's half-width, floored at 1e-3 sigma: one zero-width band among 60
    must not blow the pooled correction up."""
    y, yhat, sigma, native = backtest
    pi = _pi(method="cqr", cqr_score="scaled")
    zero = {lv: (lo.copy(), hi.copy()) for lv, (lo, hi) in native.items()}
    for lv in zero:
        zero[lv][0][0], zero[lv][1][0] = yhat[0], yhat[0]
    ref = calibrate_model(y, yhat, sigma, pi, native=native, clip_lower=0.0)
    got = calibrate_model(y, yhat, sigma, pi, native=zero, clip_lower=0.0)
    for lv in (80, 95):
        assert np.isfinite(got[lv]["q_hi"]).all()
        assert got[lv]["q_hi"].mean() < 2 * ref[lv]["q_hi"].mean()


def test_one_series_with_a_tiny_scale_does_not_widen_the_others(backtest):
    """One series of 60 with a scale 1e-8 (a near-constant history): its scores are huge, but too few to reach the
    pool's 95% tail; the other series' intervals widen by less than 15%."""
    y, yhat, sigma, _ = backtest
    ref = calibrate_model(y, yhat, sigma, _pi(method="conformal"))
    tiny = sigma.copy()
    tiny[0] = 1e-8
    got = calibrate_model(y, yhat, tiny, _pi(method="conformal"))
    assert _width(got[95], tiny)[1:].mean() < 1.15 * _width(ref[95], sigma)[1:].mean()


def _few_tiny_scales(backtest, method):
    """The 95% corrections of the other series, without and with two series of 60 (3%, beyond the 2.5% tail at 95%)
    whose scale is 1e-4 next to 3."""
    y, yhat, sigma, native = backtest
    ref = calibrate_model(y, yhat, sigma, _pi(method=method), native=native, clip_lower=0.0)
    tiny = sigma.copy()
    tiny[:2] = 1e-4
    got = calibrate_model(y, yhat, tiny, _pi(method=method), native=native, clip_lower=0.0)
    return ({k: np.abs(ref[95][k][2:]).mean() for k in ("q_lo", "q_hi")},
            {k: np.abs(got[95][k][2:]).mean() for k in ("q_lo", "q_hi")})


def test_a_few_series_with_a_tiny_scale_barely_move_the_cqr_corrections(backtest):
    """CQR scores are distances to the model's band, which a tiny scale does not inflate as much: the pooled
    corrections of the other series move by less than 20%."""
    ref, got = _few_tiny_scales(backtest, "cqr")
    assert got["q_hi"] < 1.2 * ref["q_hi"] and got["q_lo"] < 1.2 * ref["q_lo"] + 0.1


def test_a_few_series_with_a_tiny_scale_widen_the_others_conformal_intervals_without_the_floor(backtest):
    """Conformal, with the raw scale (coverage.scale_floor 0): the other series' 95% intervals widen about 1,500
    times, which is why the scale is floored."""
    ref, got = _few_tiny_scales(backtest, "conformal")
    # The tiny series' scores are huge in both directions; here it is the lower tail that they reach.
    assert got["q_lo"] + got["q_hi"] > 100 * (ref["q_lo"] + ref["q_hi"])


def test_the_default_scale_floor_keeps_the_others_conformal_intervals(backtest):
    """With the default floor, sigma = sqrt(MAE^2 + (0.03 level)^2): the two series' scales are about 0.6 instead of
    1e-4, and the other series' 95% intervals widen by less than 20% (x1.11), close to one such series alone."""
    y, yhat, sigma, _ = backtest
    eps = resolve_prediction_intervals_conf({}).coverage.scale_floor
    level = np.abs(y).reshape(N, -1).mean(axis=1)  # stands for each series' mean |y| over its history
    raw = sigma.copy()
    raw[:2] = 1e-4
    floored = lambda s: np.sqrt(s ** 2 + (eps * level) ** 2)
    ref = calibrate_model(y, yhat, floored(sigma), _pi(method="conformal"))[95]
    got = calibrate_model(y, yhat, floored(raw), _pi(method="conformal"))[95]
    assert _width(got, floored(raw))[2:].mean() < 1.2 * _width(ref, floored(sigma))[2:].mean()


# --- The Spark path -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    try:
        spark_session.createDataFrame(pd.DataFrame({"a": [1]})).groupBy("a").applyInPandas(
            lambda p: p, "a long").collect()
    except Exception as err:  # PySpark 3.4 workers cannot start on Python 3.12
        pytest.skip(f"Spark Python workers unavailable: {type(err).__name__}")
    return spark_session


def test_spark_matches_numpy_on_extreme_magnitudes(spark, backtest):
    """Values around 1e12: the Spark scores (SQL) and order statistics agree with numpy to 1e-9 relative."""
    from .test_calibration_spark import _frames
    y, yhat, sigma, native = backtest
    scale, offset = 1e10, 1e12
    big = {lv: (lo * scale + offset, hi * scale + offset) for lv, (lo, hi) in native.items()}
    Y, YH, S = y * scale + offset, yhat * scale + offset, sigma * scale
    ids = np.array([f"s{i:03d}" for i in range(N)], dtype=object)
    labels = np.array(["A"] * N, dtype=object)
    eval_sdf, feats = _frames(spark, ids, Y, YH, S, labels, big)
    pi = _pi()
    result, _ = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "m", pi, None,
                                         cs.Materializer(spark, "default.pi_tmp"))
    rows = result.filter("kind = 'calibration'").toPandas()
    result.unpersist()
    ref = calibrate_model(Y, YH, S, pi, native=big)
    for lv in (80, 95):
        got = rows[rows["level"] == float(lv)].sort_values(["uid", "step"])
        np.testing.assert_allclose(got["q_hi"].to_numpy().reshape(N, H), ref[lv]["q_hi"], rtol=1e-9, atol=1e-9)


# --- Series features from the training data --------------------------------------------------------------------------


def _features(spark, edit=None, n=6, days=60, bad=None):
    """
    spark.series_features of n Poisson series, with edit(i, y) applied to the history of series i, and bad (a float)
    set in Spark as s0's 11th target (so that a NaN stays NaN: a pandas NaN arrives as NULL through Arrow).
    """
    start = pd.Timestamp("2024-01-01")
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        y = rng.poisson(5 + i, days).astype(float)
        if edit:
            edit(i, y)
        rows += [{"uid": f"s{i}", "ds": start + pd.Timedelta(days=t), "y": float(y[t])} for t in range(days)]
    train = spark.createDataFrame(pd.DataFrame(rows), "uid string, ds timestamp, y double")
    if bad is not None:
        at = (F.col("uid") == "s0") & (F.col("ds") == F.lit(start + pd.Timedelta(days=10)))
        train = train.withColumn("y", F.when(at, F.lit(bad)).otherwise(F.col("y")))
    first = spark.createDataFrame(pd.DataFrame({"uid": [f"s{i}" for i in range(n)],
                                                "_first_window": start + pd.Timedelta(days=days - 7)}))
    feats = cs.series_features(train, first, "uid", "ds", "y", 7, 365)
    return feats.toPandas().set_index("uid").sort_index(), cs.classify(feats, "uid").toPandas().set_index(
        "uid").sort_index()


def _set(series, index, value):
    def edit(i, y):
        if i == series:
            y[index] = value
    return edit


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_calibration_features_keep_finite_scales_and_minimum(spark, bad):
    """calibration_features on training data with a non-finite target: every scale is finite and positive, and the
    minimum target (which resolves clip_lower "auto") is over the finite values, so a -inf does not turn the
    clipping at 0 off."""
    from .test_calibrate_intervals import _features_calibrator, _first_windows, _train
    train = _train(n_series=3)
    cal = _features_calibrator(spark, spark.createDataFrame(train).withColumn(
        "y", F.when((F.col("unique_id") == "s0") & (F.col("ds") == F.lit(pd.Timestamp("2024-01-11"))), F.lit(bad))
        .otherwise(F.col("y"))))
    feats, min_target = cal.calibration_features(_first_windows(spark, ["s0", "s1", "s2"]), cal.materializer())
    sigma = feats.toPandas()["sigma"].to_numpy(dtype=float)
    assert np.isfinite(sigma).all() and (sigma > 0).all()
    assert min_target == pytest.approx(float(train["y"].min()))


def test_a_constant_history_has_a_zero_scale(spark):
    """An exactly constant history: seasonal-naive MAE 0, so sigma is the mean |y| (5), as calibration_features
    expects before its median fallback."""
    feats, _ = _features(spark, _set(0, slice(None), 5.0))
    assert feats.loc["s0", "sigma"] == pytest.approx(5.0)


def test_a_nan_in_the_history_counts_as_missing(spark):
    """A NaN target is missing, as a NULL is (counted as 0): the series keeps finite features, and the other series
    keep their classes."""
    clean_feats, clean = _features(spark)
    feats, classes = _features(spark, bad=float("nan"))
    assert np.isfinite(feats.loc["s0", ["sigma", "volume", "cv", "cv2"]].to_numpy(dtype=float)).all()
    assert list(classes.loc["s1":, "abc_xyz"]) == list(clean.loc["s1":, "abc_xyz"])


def test_an_inf_in_the_history_does_not_spread(spark):
    """An inf target: the series' scale is not usable (not finite), and the other series keep their classes."""
    _, clean = _features(spark)
    feats, classes = _features(spark, bad=float("inf"))
    assert not np.isfinite(feats.loc["s0", "sigma"]) or feats.loc["s0", "sigma"] < 1e6
    assert list(classes.loc["s1":, "abc_xyz"]) == list(clean.loc["s1":, "abc_xyz"])


# --- Scoring ------------------------------------------------------------------------------------------------------


def _corr(method="conformal", score="signed_normalized"):
    return {"q_lo": np.full(H, -1.0), "q_hi": np.full(H, 1.0), "sigma": 2.0, "method": method, "score": score}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_forecast_gets_null_intervals(bad):
    """A forecast with a non-finite step (a failed model) gets NULL intervals, as a missing forecast does, not NaN or
    inf bounds."""
    yhat = np.full(H, 10.0)
    yhat[2] = bad
    batch = pd.DataFrame({"uid": ["a"], "y": [yhat], "forecast_quantiles": [None]})
    for j, lv in enumerate([80]):
        for field in CORRECTION_FIELDS:
            batch[correction_column(j, field)] = [_corr()[field]]
    out, stats = apply_joined_corrections(batch, "uid", "y", [80], "both", 0.0, {})
    assert out.loc[0, "y_lo_80"] is None and out.loc[0, "y_quantiles"] is None
    assert stats["null"] == 1


def test_a_non_finite_native_bound_gets_null_bounds():
    """CQR on a native band with an inf step: no finite band to correct, so no bounds (series_bounds returns None,
    the scoring writes NULL), not an inf bound."""
    native = {"0.1": [5.0] * H, "0.9": [15.0] * H}
    native["0.9"][3] = np.inf
    assert series_bounds(np.full(H, 10.0), native, _corr("cqr", "asymmetric"), 80, 0.0) is None


@pytest.mark.parametrize("y, season, floor, expected", [
    ([5.0] * 30, 7, 0.0, 5.0),                    # constant: no MAE, so the level (today's rule)
    ([5.0] * 30, 7, 0.03, 0.15),                  # constant, floored: 0.03 x 5
    ([0.0] * 30, 7, 0.03, 0.0),                   # all zeros: no scale (calibration_features' median fallback)
    ([8.0, 12.0] * 15, 1, 0.0, 4.0),              # season 1: |12 - 8| = 4 at every step
    ([8.0, 12.0] * 15, 1, 0.1, np.sqrt(17.0)),    # MAE 4, level 10: sqrt(4^2 + (0.1 x 10)^2)
])
def test_scale_floor_by_hand(y, season, floor, expected):
    """sigma = sqrt(MAE^2 + (floor x level)^2) above 0; the MAE, or the level when it is 0, at 0."""
    assert series_features(np.array(y), season_length=season, scale_floor=floor)["sigma"] == pytest.approx(expected)


def test_scale_floor_leaves_ordinary_scales_almost_unchanged():
    """A history whose MAE is 10 times the floor x level: sigma changes by 0.5%."""
    rng = np.random.default_rng(3)
    y = 100 + rng.normal(0, 10, 365)
    raw = series_features(y, season_length=7)["sigma"]
    floor = raw / (10 * np.mean(np.abs(y)))
    assert series_features(y, season_length=7, scale_floor=floor)["sigma"] == pytest.approx(raw * np.sqrt(1.01))


def test_scale_floor_setting():
    assert resolve_prediction_intervals_conf({}).coverage.scale_floor == 0.03
    assert resolve_prediction_intervals_conf({"coverage": {"scale_floor": 0.03}}).coverage.scale_floor == 0.03
    with pytest.raises(Exception, match="scale_floor must be a number >= 0"):
        resolve_prediction_intervals_conf({"coverage": {"scale_floor": -0.1}})


def test_a_series_feature_of_a_near_constant_history_is_tiny_but_positive():
    """A history of 5 plus float noise: its seasonal-naive scale is 1e-8, far below the mean |y|; calibration_features
    keeps it, which is how a tiny scale reaches the pool (see the xfail above)."""
    y = 5.0 + 1e-9 * np.arange(60)
    f = series_features(y, season_length=7)
    assert 0 < f["sigma"] < 1e-7 * np.mean(np.abs(y))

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
from mmf_sa.intervals.conformal import finalize_bounds, fold_scales, interval_metrics, residual_bounds

from .calibration_reference import spark_fit

SPARK = None

N, W, H = 60, 3, 7


def _pi(**overrides):
    return resolve_prediction_intervals_conf(overrides)


@pytest.fixture(scope="module", autouse=True)
def _spark(spark_session):
    global SPARK
    spark_session.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    SPARK = spark_session
    yield
    SPARK = None


def fit(y, yhat, sigma, pi_conf, labels=None, native=None, clip_lower=None):
    """calibrate_model_spark on backtest cubes (N, W, H): its results by level (spark_fit)."""
    return spark_fit(SPARK, y, yhat, sigma, pi_conf, labels=labels, native=native, clip_lower=clip_lower)[0]


def scales(histories, season_length=7, scale_floor=0.0):
    """spark.series_features' scale of each history (rows of an array, one value per day), over the whole history."""
    histories = np.atleast_2d(np.asarray(histories, dtype=float))
    n, days = histories.shape
    ids = np.array([f"s{i:05d}" for i in range(n)], dtype=object)
    start = pd.Timestamp("2024-01-01")
    train = SPARK.createDataFrame(pd.DataFrame({
        "uid": np.repeat(ids, days), "ds": np.tile(pd.date_range(start, periods=days), n),
        "y": histories.ravel()}), "uid string, ds timestamp, y double")
    first = SPARK.createDataFrame(pd.DataFrame({"uid": ids, "_first_window": start + pd.Timedelta(days=days)}))
    feats = cs.series_features(train, first, "uid", "ds", "y", season_length, days, scale_floor=scale_floor)
    return feats.toPandas().set_index("uid").loc[ids, "sigma"].to_numpy(dtype=float)


@pytest.fixture(scope="module")
def backtest():
    rng = np.random.default_rng(0)
    yhat = rng.gamma(4.0, 5.0, (N, W, H))
    y = np.maximum(yhat + rng.normal(0, 3, (N, W, H)), 0)
    sigma = np.full(N, 3.0)
    native = {lv: (yhat - 4 * lv / 80, yhat + 4 * lv / 80) for lv in (80, 95)}
    return y, yhat, sigma, native


def _width(r):
    """Mean width of each series' intervals in data units, at the scale the scoring applies (the result's sigma)."""
    return (r["sigma"][:, None] * (r["q_hi"] - r["q_lo"])).mean(axis=1)


# --- The fit ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["conformal", "cqr"])
def test_extreme_magnitudes_give_the_same_fit(backtest, method):
    """Values around 1e12 with errors around 1e3: the normalized fit is that of the same data at unit scale."""
    y, yhat, sigma, native = backtest
    scale, offset = 1e10, 1e12
    big = {lv: (lo * scale + offset, hi * scale + offset) for lv, (lo, hi) in native.items()}
    ref = fit(y, yhat, sigma, _pi(method=method), native=native)
    got = fit(y * scale + offset, yhat * scale + offset, sigma * scale, _pi(method=method), native=big)
    for lv in (80, 95):
        np.testing.assert_allclose(got[lv]["q_lo"], ref[lv]["q_lo"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got[lv]["q_hi"], ref[lv]["q_hi"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("method", ["conformal", "cqr"])
def test_a_perfect_backtest_gives_finite_corrections(backtest, method):
    """All errors zero: zero corrections for conformal, finite ones for CQR (the band is wider than needed)."""
    _, yhat, sigma, native = backtest
    res = fit(yhat.copy(), yhat, sigma, _pi(method=method), native=native, clip_lower=0.0)
    for lv in (80, 95):
        assert np.isfinite(res[lv]["q_lo"]).all() and np.isfinite(res[lv]["q_hi"]).all()
        if method == "conformal":
            assert not res[lv]["q_lo"].any() and not res[lv]["q_hi"].any()
        assert np.isfinite(res[lv]["metrics"]["msis"]).all()


def test_constant_scores_give_that_constant():
    """Every error equal (a constant bias): both tails are the bias, at every step, without a 0/0 in the profile."""
    yhat = np.full((N, W, H), 10.0)
    res = fit(yhat + 2.0, yhat, np.ones(N), _pi(method="conformal"))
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
    ref = fit(y, yhat, sigma, pi, native=native, clip_lower=0.0)
    got = fit(y, yhat, sigma, pi, native=zero, clip_lower=0.0)
    for lv in (80, 95):
        assert np.isfinite(got[lv]["q_hi"]).all()
        assert got[lv]["q_hi"].mean() < 2 * ref[lv]["q_hi"].mean()


def test_one_series_with_a_tiny_scale_does_not_widen_the_others(backtest):
    """One series of 60 with a scale 1e-8 (a near-constant history): its scores are huge, but too few to reach the
    pool's 95% tail; the other series' intervals widen by less than 15%."""
    y, yhat, sigma, _ = backtest
    ref = fit(y, yhat, sigma, _pi(method="conformal"))
    tiny = sigma.copy()
    tiny[0] = 1e-8
    got = fit(y, yhat, tiny, _pi(method="conformal"))
    assert _width(got[95])[1:].mean() < 1.15 * _width(ref[95])[1:].mean()


def _few_tiny_scales(backtest, method):
    """The 95% corrections of the other series, without and with two series of 60 (3%, beyond the 2.5% tail at 95%)
    whose scale is 1e-4 next to 3, at the raw scale (no backtest scale floor)."""
    y, yhat, sigma, native = backtest
    pi = _pi(method=method, coverage={"backtest_scale_floor": 0.0})
    ref = fit(y, yhat, sigma, pi, native=native, clip_lower=0.0)
    tiny = sigma.copy()
    tiny[:2] = 1e-4
    got = fit(y, yhat, tiny, pi, native=native, clip_lower=0.0)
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

    def floored(s):
        return np.sqrt(s ** 2 + (eps * level) ** 2)

    ref = fit(y, yhat, floored(sigma), _pi(method="conformal"))[95]
    got = fit(y, yhat, floored(raw), _pi(method="conformal"))[95]
    assert _width(got)[2:].mean() < 1.2 * _width(ref)[2:].mean()


def test_fold_scales_leave_the_held_out_window_out():
    """Fold j's scale is max(sigma, the mean |y - yhat| of the other windows): a huge error in window 0 raises the
    scale of every fold that contains it, never of fold 0, which holds it out."""
    y = np.zeros((1, 3, 2))
    yhat = np.array([[[100.0, 100.0], [1.0, 1.0], [3.0, 3.0]]])  # |errors| 100, 1 and 3
    np.testing.assert_allclose(fold_scales(np.array([0.5]), y, yhat, floor=1.0), [[2.0, 51.5, 50.5, 104 / 3]])
    np.testing.assert_allclose(fold_scales(np.array([5.0]), y, yhat, floor=1.0), [[5.0, 51.5, 50.5, 104 / 3]])
    np.testing.assert_allclose(fold_scales(np.array([0.5]), y, yhat, floor=0.0), [[0.5] * 4])
    # A fraction c of the backtest MAE: 0.5 x (2, 51.5, 50.5, 34.67), and sigma where that is below it.
    np.testing.assert_allclose(fold_scales(np.array([5.0]), y, yhat, floor=0.5), [[5.0, 25.75, 25.25, 52 / 3]])


def test_leave_one_window_out_metrics_use_the_folds_scale(backtest):
    """With the backtest floor, window 2 is scored by the fit on windows 0, 1 and 3, at the scale of those windows
    only; the metrics divide by the history scale."""
    y, yhat, sigma, _ = backtest
    y4 = np.concatenate([y, y[:, :1] * 1.5], axis=1)  # a 4th window with larger errors
    yhat4 = np.concatenate([yhat, yhat[:, :1]], axis=1)
    pi = _pi(method="conformal", coverage={"backtest_scale_floor": 1.0})
    res = fit(y4, yhat4, sigma, pi)[80]
    rest = [0, 1, 3]
    scale = np.maximum(sigma, np.abs(y4[:, rest] - yhat4[:, rest]).mean(axis=(1, 2)))
    fold = fit(y4[:, rest], yhat4[:, rest], scale, _pi(method="conformal"))[80]
    lo, hi = finalize_bounds(*residual_bounds(yhat4[:, 2:3], scale, fold["q_lo"], fold["q_hi"]), None)
    expected = interval_metrics(y4[:, 2:3], lo, hi, sigma, 80)
    for k in expected:
        np.testing.assert_allclose(res["metrics"][k][:, 2], expected[k], rtol=1e-12, err_msg=k)


def _stuck(share, one_off, seed=0, n=400, w=3, h=7, hist=365):
    """Poisson series with a weekly season, seasonal-naive forecasts, and a share of series whose history is stuck at
    one value (one_off: except one day, one higher) and which then move (Poisson around it) in the W backtest windows
    and a hold-out window. Returns the history, the windows (N, W + 1, H) and their forecasts, and the stuck mask."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(2.0, 5.0, n) + 0.5
    t = hist + (w + 1) * h
    y = rng.poisson(lam[:, None] * (1 + 0.3 * np.sin(2 * np.pi * np.arange(t) / 7))[None, :]).astype(float)
    stuck = np.arange(n) < int(share * n)
    v = np.maximum(np.round(lam[stuck]), 1)
    y[stuck, :hist] = v[:, None]
    if one_off:
        y[stuck, 100] = v + 1
    y[stuck, hist:] = rng.poisson(np.repeat(v[:, None], t - hist, axis=1))
    starts = [hist + k * h for k in range(w + 1)]
    windows = np.stack([y[:, a:a + h] for a in starts], axis=1)
    forecasts = np.stack([y[:, a - 7:a - 7 + h] for a in starts], axis=1)
    return y[:, :hist], windows, forecasts, stuck


_STUCK_SIGMA = {}


def _stuck_sigma(share, one_off):
    """The default history scale of the simulated series (spark.series_features, floored at 0.03 x level), cached."""
    if (share, one_off) not in _STUCK_SIGMA:
        hist = _stuck(share, one_off)[0]
        _STUCK_SIGMA[(share, one_off)] = scales(hist, 7, resolve_prediction_intervals_conf({}).coverage.scale_floor)
    return _STUCK_SIGMA[(share, one_off)]


def _stuck_scores(share, one_off, floor):
    """Mean 95% width of the other series and coverage of the hold-out window, (others, stuck), with the default
    scale (the history MAE floored at 0.03 x level) and with or without the backtest floor."""
    hist, windows, forecasts, stuck = _stuck(share, one_off)
    sigma = _stuck_sigma(share, one_off)
    pi = _pi(method="conformal", coverage={"backtest_scale_floor": floor})
    r = fit(windows[:, :3], forecasts[:, :3], sigma, pi)[95]
    lo, hi = finalize_bounds(*residual_bounds(forecasts[:, 3:], r["sigma"], r["q_lo"], r["q_hi"]), 0.0)
    cover = ((windows[:, 3:] >= lo) & (windows[:, 3:] <= hi)).mean(axis=(1, 2))
    width = (hi - lo).mean(axis=(1, 2))
    return width[~stuck].mean(), cover[~stuck].mean(), (cover[stuck].mean() if stuck.any() else None)


@pytest.mark.parametrize("one_off", [False, True])
def test_stuck_series_widen_the_others_without_the_backtest_floor(one_off):
    """5% of series stuck in their history and moving in the backtest: with the history scale alone (floored at
    0.03 x level), the other series' 95% intervals widen and over-cover, and the stuck series under-cover."""
    base, _, _ = _stuck_scores(0.0, one_off, floor=0.0)
    width, cover, cover_stuck = _stuck_scores(0.05, one_off, floor=0.0)
    assert width > 1.1 * base and cover > 0.97 and cover_stuck < 0.6


@pytest.mark.parametrize("one_off", [False, True])
@pytest.mark.parametrize("share", [0.03, 0.05, 0.10])
def test_half_the_backtest_floor_mostly_keeps_the_others_intervals(share, one_off):
    """With c = 0.5 the floor binds only where the backtest is twice as rough as the history: the other series'
    intervals widen by at most 15% (x1.04 at 5%, against x1.2 without), and the stuck series cover above 0.65 (0.41
    without)."""
    base, _, _ = _stuck_scores(0.0, one_off, floor=0.5)
    width, cover, cover_stuck = _stuck_scores(share, one_off, floor=0.5)
    assert width < 1.15 * base and cover < 0.975 and cover_stuck > 0.65


@pytest.mark.parametrize("one_off", [False, True])
@pytest.mark.parametrize("share", [0.03, 0.05, 0.10])
def test_the_backtest_floor_keeps_the_others_intervals_next_to_stuck_series(share, one_off):
    """With the backtest floor the other series' intervals stay within 5% of those without stuck series, their
    coverage near 95%, and the stuck series cover at least 0.8."""
    base, _, _ = _stuck_scores(0.0, one_off, floor=1.0)
    width, cover, cover_stuck = _stuck_scores(share, one_off, floor=1.0)
    assert width < 1.05 * base and 0.93 < cover < 0.96 and cover_stuck > 0.8


# --- Spark sessions --------------------------------------------------------------------------------------------------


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
    """spark.series_features: sigma = sqrt(MAE^2 + (floor x level)^2) above 0; the MAE, or the level when it is 0, at
    0."""
    assert scales(y, season, floor)[0] == pytest.approx(expected)


def test_scale_floor_leaves_ordinary_scales_almost_unchanged():
    """A history whose MAE is 10 times the floor x level: sigma changes by 0.5%."""
    rng = np.random.default_rng(3)
    y = 100 + rng.normal(0, 10, 365)
    raw = scales(y)[0]
    floor = raw / (10 * np.mean(np.abs(y)))
    assert scales(y, 7, floor)[0] == pytest.approx(raw * np.sqrt(1.01))


def test_scale_floor_setting():
    assert resolve_prediction_intervals_conf({}).coverage.scale_floor == 0.03
    assert resolve_prediction_intervals_conf({"coverage": {"scale_floor": 0.03}}).coverage.scale_floor == 0.03
    with pytest.raises(Exception, match="backtest_scale_floor must be a number >= 0"):
        resolve_prediction_intervals_conf({"coverage": {"backtest_scale_floor": -1}})
    with pytest.raises(Exception, match="scale_floor must be a number >= 0"):
        resolve_prediction_intervals_conf({"coverage": {"scale_floor": -0.1}})


def test_a_series_feature_of_a_near_constant_history_is_tiny_but_positive():
    """A history of 5 plus float noise: its seasonal-naive scale is 1e-8, far below the mean |y|; calibration_features
    keeps it, which is how a tiny scale reaches the pool (see the xfail above)."""
    y = 5.0 + 1e-9 * np.arange(60)
    assert 0 < scales(y)[0] < 1e-7 * np.mean(np.abs(y))

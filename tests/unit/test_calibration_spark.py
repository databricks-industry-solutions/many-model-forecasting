"""The distributed calibration (mmf_sa.intervals.spark), the path calibrate_intervals runs.

Tests cover:
- calibrate_model_spark against numpy_fit (the production scores, plan and fit on a sort and a rank of each pool,
  calibration_reference), calibrated on all windows, for every method / pool / score: CQR asymmetric (adaptive and
  equal split), symmetric, scaled; residual conformal marginal, group, series (pooled horizon or not), signed score;
  native; per-model methods (method_by_model), with and without native bands; ties, few windows and infinite ranks,
  many windows, merged small groups, the backtest scale floor; the golden fixture with the default settings
- the leave-one-window-out metrics: window j scored with the calibration of the other windows
- invariance: the same result over 1 or 5 series buckets (series_scale included), and a dropped series leaves the
  others as if it were not in the data
- the order statistics against numpy_pool_statistics, the merged pools, the classes and series features by hand
- group labels for coverage.group_col
- backtest alignment (long_backtest): windows, dropped series, native bands and their fallbacks
- the calibration_output and metric rows: columns, merged pools, counts

These tests need Spark Python workers (PySpark >= 3.5 on Python <= 3.11 locally); they are skipped otherwise.
"""
import pathlib

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from mmf_sa.intervals.calibration_config import resolve_prediction_intervals_conf
from mmf_sa.intervals.config import interval_levels, level_quantiles
from mmf_sa.intervals.conformal import (
    OTHER_GROUP, finalize_bounds, fit_plan, fold_scales, interval_metrics, scaled_absolute_error, window_bounds,
    wis_from_metrics,
)
from mmf_sa.intervals.quantiles import quantile_key
from mmf_sa.intervals import spark as cs

from .calibration_reference import numpy_fit, spark_fit, spark_frames

GOLDEN = pathlib.Path(__file__).parent / "data" / "calibration_golden.npz"
TOL = 1e-12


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


def _pi(**overrides):
    base = {"coverage": {"min_scores_per_group": 1}}
    for k, v in overrides.items():
        if k == "coverage":
            base["coverage"].update(v)
        else:
            base[k] = v
    return resolve_prediction_intervals_conf(base)


def _data(n=24, w=4, h=5, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    yhat = rng.gamma(2.0, 2.0, (n, w, h))
    y = np.maximum(yhat + rng.normal(0, 2, (n, w, h)), 0)
    if ties:
        y = np.round(y)
        yhat = np.round(yhat * 2) / 2
    sigma = rng.uniform(0.5, 2.0, n)
    labels = np.array(["A"] * (n // 2) + ["B"] * (n // 2 - 2) + ["C"] * 2, dtype=object)
    native = {lv: (yhat - 2.5 * lv / 80, yhat + 2.5 * lv / 80) for lv in (80, 95)}
    ids = np.array([f"s{i:03d}" for i in range(n)], dtype=object)
    return ids, y, yhat, sigma, labels, native


def _check(spark, y, yhat, sigma, labels, native, overrides, clip_lower=0.0, model="m", pools=None):
    """
    calibrate_model_spark against numpy_fit, calibrated on all windows: the same corrections (to 1e-12), infinite
    flags, method and target, and the scale the scoring applies (fold_scales over every window, at the plan's floor).
    numpy_fit runs at that scale without the backtest floor, and on the merged pools (pools, when small groups merge)
    without merging.
    Returns spark_fit's results and summary.
    """
    pi = _pi(**overrides)
    res, info = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=clip_lower, model=model)
    plain = _pi(**{**overrides, "coverage": {**overrides.get("coverage", {}), "backtest_scale_floor": 0.0,
                                             "min_scores_per_group": 1}})
    plan = fit_plan(pi, native is not None, model)
    scale = fold_scales(sigma, y, yhat, plan["backtest_scale_floor"])[:, -1]
    groups = (labels if pools is None else pools) if pi.coverage.group_col else None
    assert set(res) == set(interval_levels(pi))
    for lv, r in res.items():
        band = None if native is None else native[lv]
        q_lo, q_hi, infinite = numpy_fit(y, yhat, scale, plain, lv, labels=groups, band=band, clip_lower=clip_lower,
                                         model=model)
        assert (r["method"], r["target"]) == (plan["kind"], plan["target"])
        np.testing.assert_allclose(r["sigma"], scale, rtol=1e-12)
        np.testing.assert_allclose(r["q_lo"], q_lo, rtol=0, atol=TOL)
        np.testing.assert_allclose(r["q_hi"], q_hi, rtol=0, atol=TOL)
        np.testing.assert_array_equal(r["infinite"], infinite)
        if y.shape[1] >= 2:
            assert set(r["metrics"]) == {"coverage", "miss_lo", "miss_hi", "msis", "width"}
    return res, info


# The settings of the calibration before marginal pooling became the default: ABC x XYZ groups, tail quantiles shrunk.
ABC_XYZ = {"group_col": "auto"}
FORMER = {"cqr_pool": "group", "coverage": {"target": "series", "group_col": "auto"}}
NO_FLOOR = {"backtest_scale_floor": 0.0}


@pytest.mark.parametrize("overrides", [
    {},                                                                    # CQR asymmetric adaptive, marginal pool
    {"coverage": NO_FLOOR},
    {"cqr_pool": "group", "coverage": ABC_XYZ},
    {"cqr_tail_split": "equal"},
    {"cqr_pool": "series"},
    {"cqr_score": "symmetric"},
    {"cqr_score": "scaled"},
    {"cqr_score": "scaled", "coverage": NO_FLOOR},
    {"cqr_score": "scaled", "cqr_pool": "group", "coverage": ABC_XYZ},
    {"method": "native"},
    {"method": "conformal"},                                               # series target, one pool
    {"method": "conformal", "coverage": NO_FLOOR},
    {"method": "conformal", "coverage": ABC_XYZ},                          # series target per group
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}},  # former default, pooled horizon
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto", "pool_horizon": False}},
    {"method": "conformal", "coverage": {"target": "group", "group_col": "auto"}},
    {"method": "conformal", "coverage": {"target": "group", "group_col": "auto", "backtest_scale_floor": 1.0}},
    {"method": "conformal", "coverage": {"target": "marginal"}},
    {"method": "conformal", "score": "signed"},
    FORMER,
    {"quantiles": [0.05, 0.5, 0.95]},
    {"coverage": {"backtest_scale_floor": 1.0}},
    {"method": "conformal", "coverage": {"backtest_scale_floor": 1.0}},
])
def test_spark_matches_numpy(spark, overrides):
    _, y, yhat, sigma, labels, native = _data()
    if _pi(**overrides).quantiles:
        native = {90: (yhat - 3.0, yhat + 3.0)}
    _check(spark, y, yhat, sigma, labels, native, overrides)


@pytest.mark.parametrize("overrides", [
    {"coverage": {"group_col": "auto", "min_scores_per_group": 30}, "cqr_pool": "group"},
    {"method": "conformal", "coverage": {"target": "group", "group_col": "auto", "min_scores_per_group": 30}},
])
def test_spark_matches_numpy_with_merged_groups(spark, overrides):
    """30 scores per pool and step: C (2 series x 4 windows, 3 in the folds) merges into __other__, A and B stay."""
    _, y, yhat, sigma, labels, native = _data()
    _check(spark, y, yhat, sigma, labels, native, overrides, pools=np.where(labels == "C", OTHER_GROUP, labels))


def test_spark_matches_numpy_without_native_bands(spark):
    _, y, yhat, sigma, labels, _ = _data(seed=1)
    res, _ = _check(spark, y, yhat, sigma, labels, None, {})  # falls back to conformal
    assert res[80]["method"] == "conformal" and not res[80]["native_metrics"]


@pytest.mark.parametrize("model, method", [("Chronos2", "cqr"), ("StatsForecastAutoETS", "native"),
                                           ("StatsForecastAutoArima", "conformal")])
def test_spark_matches_numpy_with_method_by_model(spark, model, method):
    _, y, yhat, sigma, labels, native = _data(seed=9)
    overrides = {"method": "conformal", "method_by_model": {"Chronos2": "cqr", "StatsForecastAutoETS": "native"}}
    assert _check(spark, y, yhat, sigma, labels, native, overrides, model=model)[1]["method"] == method


def test_spark_method_by_model_without_native_bands_falls_back(spark):
    _, y, yhat, sigma, labels, _ = _data(seed=10)
    overrides = {"method": "conformal", "method_by_model": {"Chronos2": "cqr"}}
    assert _check(spark, y, yhat, sigma, labels, None, overrides, model="Chronos2")[1]["method"] == "conformal"


def test_spark_matches_numpy_with_ties_and_no_clipping(spark):
    _, y, yhat, sigma, labels, native = _data(seed=2, ties=True)
    _check(spark, y, yhat, sigma, labels, native, {}, clip_lower=None)
    _check(spark, y, yhat, sigma, labels, native, {"method": "conformal"}, clip_lower=None)


def test_spark_matches_numpy_with_few_windows_and_infinite_ranks(spark):
    _, y, yhat, sigma, labels, native = _data(n=6, w=2, h=3, seed=3)
    res, _ = _check(spark, y, yhat, sigma, labels, native, {"cqr_pool": "series"})
    assert res[95]["infinite"].all()
    _check(spark, y, yhat, sigma, labels, native, {"method": "conformal", "coverage": {"backtest_scale_floor": 1.0}})
    _check(spark, y, yhat, sigma, labels, native, {"method": "conformal"})
    _check(spark, y, yhat, sigma, labels, native, {"method": "conformal", "coverage": ABC_XYZ})


@pytest.mark.parametrize("overrides", [
    {"method": "conformal"},
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}},
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}, "levels": [80]},
])
def test_spark_matches_numpy_with_many_windows(spark, overrides):
    # 20 windows: auto pools the horizon for 95% (39 windows needed) but not for 80% alone (9).
    _, y, yhat, sigma, labels, _ = _data(n=12, w=20, h=3, seed=9)
    _check(spark, y, yhat, sigma, labels, None, overrides)


def test_spark_single_window_adaptive_cqr(spark):
    _, y, yhat, sigma, labels, native = _data(n=12, w=1, h=4, seed=6)
    res, _ = _check(spark, y, yhat, sigma, labels, native, {})
    assert res[80]["metrics"] == {}
    _check(spark, y, yhat, sigma, labels, native, {"coverage": {"backtest_scale_floor": 1.0}})


def test_spark_golden_default_settings(spark):
    """The golden fixture's AutoETS backtests (30 series, 12 windows, 28 steps), with the default settings and the
    former ones."""
    g = np.load(GOLDEN)
    sigma, labels = g["sigma"], g["abc_xyz"].astype(object)
    yhat = np.nan_to_num(np.maximum(g["AutoETS_cal"], 0.0))
    native = {}
    for lv in (80, 95):
        lo, hi = g[f"AutoETS_lo_{lv}_cal"], g[f"AutoETS_hi_{lv}_cal"]
        native[lv] = (np.where(np.isfinite(lo), lo, yhat), np.where(np.isfinite(hi), hi, yhat))
    _check(spark, g["Y_cal"], yhat, sigma, labels, native, {})
    _check(spark, g["Y_cal"], yhat, sigma, labels, native, FORMER)


@pytest.mark.parametrize("overrides", [{}, {"method": "conformal"}, {"cqr_score": "scaled"}, {"method": "native"},
                                       {**FORMER, "coverage": {**FORMER["coverage"], "backtest_scale_floor": 1.0}}])
def test_spark_leave_one_window_out_metrics(spark, overrides):
    """
    Window j's metrics score it with the calibration of the other windows (a calibration of those windows alone), at
    that calibration's scale; every metric divides by the history scale sigma. The native metrics score the model's
    own band, the level-free ones the point forecast (scaled_ae) and the levels together (wis, native_wis).
    """
    _, y, yhat, sigma, labels, native = _data(n=12, w=3, h=3, seed=12)
    pi = _pi(**overrides)
    plan = fit_plan(pi, True, "m")
    res, _ = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=0.0)
    clipped = {lv: (np.maximum(lo, 0.0), hi) for lv, (lo, hi) in native.items()}
    for j in range(y.shape[1]):
        rest = [k for k in range(y.shape[1]) if k != j]
        fold, _ = spark_fit(spark, y[:, rest], yhat[:, rest], sigma, pi, labels=labels, clip_lower=0.0,
                            native={lv: (lo[:, rest], hi[:, rest]) for lv, (lo, hi) in native.items()})
        for lv, (lo, hi) in clipped.items():
            band = (lo[:, j:j + 1], hi[:, j:j + 1])
            f = fold[lv]
            bounds = finalize_bounds(*window_bounds(plan, yhat[:, j:j + 1], band, f["sigma"], f["q_lo"], f["q_hi"]),
                                     0.0)
            for got, expected in ((res[lv]["metrics"], interval_metrics(y[:, j:j + 1], *bounds, sigma, lv)),
                                  (res[lv]["native_metrics"],
                                   interval_metrics(y[:, j:j + 1], *finalize_bounds(*band, 0.0), sigma, lv))):
                for k, value in expected.items():
                    np.testing.assert_allclose(got[k][:, j], value, rtol=0, atol=TOL, err_msg=f"{lv} {k} {j}")
    lf = res[80]["level_free"]
    ae = scaled_absolute_error(y, yhat, sigma)
    np.testing.assert_allclose(lf["scaled_ae"], ae, rtol=0, atol=TOL)
    for name, key in (("wis", "metrics"), ("native_wis", "native_metrics")):
        np.testing.assert_allclose(lf[name], wis_from_metrics(ae, {lv: res[lv][key]["msis"] for lv in (80, 95)},
                                                              [80, 95]), rtol=0, atol=TOL)


def _same(a, b):
    assert set(a) == set(b)
    for lv in a:
        for k in ("q_lo", "q_hi", "sigma"):
            np.testing.assert_allclose(a[lv][k], b[lv][k], rtol=0, atol=TOL, err_msg=f"{lv} {k}")
        np.testing.assert_array_equal(a[lv]["infinite"], b[lv]["infinite"])
        for group in ("metrics", "native_metrics", "level_free"):
            assert set(a[lv][group]) == set(b[lv][group])
            for k in a[lv][group]:
                np.testing.assert_allclose(a[lv][group][k], b[lv][group][k], rtol=0, atol=TOL, err_msg=f"{lv} {k}")


@pytest.mark.parametrize("overrides", [
    {}, {"method": "conformal"}, {"cqr_pool": "series"}, FORMER,
    {"method": "conformal", "coverage": {"target": "series_scale"}},
    {"method": "conformal", "coverage": {"target": "series_scale", "group_col": "auto"}},  # small pools: steps pooled
    {"method": "conformal", "coverage": {"target": "series_scale", "group_col": "auto", "min_scores_per_group": 30}},
])
def test_spark_is_the_same_across_many_buckets(spark, monkeypatch, overrides):
    """The series are scored in buckets of SERIES_PER_BUCKET: 24 series in 1 bucket or in 5 give the same result."""
    _, y, yhat, sigma, labels, native = _data(seed=7)
    pi = _pi(**overrides)
    one, _ = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=0.0)
    monkeypatch.setattr(cs, "SERIES_PER_BUCKET", 5)
    many, _ = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=0.0)
    _same(one, many)


def test_spark_drops_incomplete_series(spark):
    ids, y, yhat, sigma, labels, native = _data(seed=4)
    bad = [{"uid": "zz", "backtest_window_start_date": pd.Timestamp("2024-01-01"), "forecast": [1.0] * 5,
            "actual": [1.0] * 5, "forecast_quantiles": None}]
    eval_sdf, feats = spark_frames(spark, ids, y, yhat, sigma, labels, native, bad)
    feats = feats.unionByName(spark.createDataFrame(pd.DataFrame(
        {"uid": ["zz"], "sigma": [1.0], "abc_xyz": ["A"], "abc_class": "A", "xyz_class": "X", "sb_class": "smooth"})))
    result, summary = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "m", _pi(), 0.0,
                                               cs.Materializer(spark, "default.pi_tmp"))
    assert summary["dropped"] == 1
    assert "zz" not in set(result.select("uid").distinct().toPandas()["uid"])
    result.unpersist()


_BAD_BANDS = {
    "no map": lambda q: F.lit(None).cast("map<string,array<double>>"),
    "a missing quantile": lambda q: F.map_filter(q, lambda k, v: k != "0.975"),
    "a short array": lambda q: F.transform_values(q, lambda k, v: F.when(k == "0.9", F.slice(v, 1, 4)).otherwise(v)),
    "a non-finite value": lambda q: F.transform_values(q, lambda k, v: F.when(
        k == "0.1", F.concat(F.array(F.lit(float("nan"))), F.slice(v, 2, 4))).otherwise(v)),
}


@pytest.mark.parametrize("bad", list(_BAD_BANDS))
def test_spark_drops_series_with_a_window_without_a_native_band(spark, bad):
    """
    A CQR window whose native band is missing or malformed (no map, a missing quantile, an array of the wrong length,
    a non-finite value) is no zero-width band: its series leaves the calibration, as scoring would give it no bounds,
    and the other series are calibrated as if it were not in the data.
    """
    ids, y, yhat, sigma, labels, native = _data(seed=5)
    eval_sdf, feats = spark_frames(spark, ids, y, yhat, sigma, labels, native)
    first = (F.col("uid") == ids[0]) & (F.col("backtest_window_start_date") == F.lit("2024-01-01").cast("timestamp"))
    eval_sdf = eval_sdf.withColumn("forecast_quantiles", F.when(first, _BAD_BANDS[bad](F.col("forecast_quantiles")))
                                   .otherwise(F.col("forecast_quantiles")))
    result, summary = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "m", _pi(), 0.0,
                                               cs.Materializer(spark, "default.pi_tmp"))
    assert summary["dropped"] == 1
    out = result.toPandas()
    result.unpersist()
    assert ids[0] not in set(out["uid"])
    rest = slice(1, None)
    ref, _ = spark_fit(spark, y[rest], yhat[rest], sigma[rest], _pi(), clip_lower=0.0,
                       native={lv: (lo[rest], hi[rest]) for lv, (lo, hi) in native.items()})
    rows = out[out["kind"] == "calibration"]
    for lv, r in ref.items():
        got = rows[rows["level"] == float(lv)].sort_values(["uid", "step"])
        np.testing.assert_allclose(got["q_lo"].to_numpy().reshape(len(ids) - 1, -1), r["q_lo"], rtol=0, atol=TOL)
        np.testing.assert_allclose(got["q_hi"].to_numpy().reshape(len(ids) - 1, -1), r["q_hi"], rtol=0, atol=TOL)


@pytest.mark.parametrize("overrides, method, target, weight", [
    (FORMER, "cqr", "group", None),
    ({"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}}, "conformal", "series", 4 / 14),
])
def test_spark_output_rows(spark, overrides, method, target, weight):
    """The calibration_output and metric rows: columns, pools, counts, and level-free metrics written once."""
    ids, y, yhat, sigma, labels, native = _data()
    n, w, h = y.shape
    # 30 scores per pool and step: C (2 series x 4 windows) is merged into __other__, A and B keep their pool.
    pi = _pi(**{**overrides, "coverage": {**overrides["coverage"], "min_scores_per_group": 30,
                                          "backtest_scale_floor": 0.0}})  # sigma is then the input scale
    eval_sdf, feats = spark_frames(spark, ids, y, yhat, sigma, labels, native)
    result, _ = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "AutoETS", pi, 0.0,
                                         cs.Materializer(spark, "default.pi_tmp"))
    out = result.toPandas()
    result.unpersist()
    rows = out[out["kind"] == "calibration"]
    assert len(rows) == n * h * 2
    assert set(rows["model"]) == {"AutoETS"} and set(rows["method"]) == {method}
    assert set(rows["coverage_target"]) == {target}
    assert set(rows["level"]) == {80.0, 95.0} and set(rows["step"]) == set(range(1, h + 1))
    expected_pool = np.where(labels == "C", "__other__", labels)
    pools = rows.drop_duplicates("uid").set_index("uid")["pool_key"]
    np.testing.assert_array_equal(pools.loc[ids].to_numpy(), expected_pool)
    assert set(rows["n_windows"]) == {w} and set(rows["clip_lower"]) == {0.0}
    if weight is None:
        assert rows["shrinkage_weight"].isna().all()
    else:
        np.testing.assert_allclose(rows["shrinkage_weight"], weight)
    np.testing.assert_allclose(rows.drop_duplicates("uid").set_index("uid")["sigma"].loc[ids], sigma)
    assert (set(rows["abc_class"]), set(rows["xyz_class"]), set(rows["sb_class"])) == ({"A"}, {"X"}, {"smooth"})
    assert set(rows["infinite_bound"]) <= {True, False}
    metrics = out[out["kind"] == "metric"]
    names = {f"{p}{m}_{lv}" for p in ("", "native_") for m in ("coverage", "miss_lo", "miss_hi", "msis", "width")
             for lv in (80, 95)}
    assert set(metrics["metric_name"]) == names | {"scaled_ae", "wis", "native_wis"}
    assert set(metrics["model"]) == {"AutoETS"}
    # Level-free metrics are written once per series and window, not once per level.
    assert metrics.groupby("metric_name").size().eq(n * w).all()


def test_spark_group_labels(spark):
    """The group label of each series for coverage.group_col: none, ABC x XYZ, or user columns joined with "|"."""
    feats = spark.createDataFrame(pd.DataFrame({
        "uid": ["a", "b", "c"], "abc_xyz": ["AX", "BY", "CZ"], "store": ["s1", "s2", None],
        "sb_class": ["smooth", "intermittent", "lumpy"]}))

    def labels(**coverage):
        label = cs.label_column(_pi(coverage=coverage))
        if label is None:
            return None
        return [r["_label"] for r in feats.select("uid", label.alias("_label")).orderBy("uid").collect()]

    assert labels() is None  # no groups by default
    assert labels(group_col="auto") == ["AX", "BY", "CZ"]
    assert labels(group_col="store") == ["s1", "s2", "None"]  # a missing value is a group of its own
    assert labels(group_col=["store", "sb_class"]) == ["s1|smooth", "s2|intermittent", "None|lumpy"]


def _eval_sdf(spark, edit=None):
    """Backtest rows of series a and b (3 windows) and c (2), h = 2, with native 80% quantiles only."""
    dates = pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15"])
    k_lo, k_hi = (quantile_key(q) for q in level_quantiles(80))
    rows = []
    for sid, n_windows in (("a", 3), ("b", 3), ("c", 2)):
        for d in dates[-n_windows:]:
            f = [1.0 + (sid == "b"), 2.0 + (sid == "b")]
            rows.append({"uid": sid, "backtest_window_start_date": d, "forecast": f, "actual": [x + 0.5 for x in f],
                         "forecast_quantiles": {k_lo: [x - 1 for x in f], k_hi: [x + 1 for x in f]}})
    if edit:
        edit(rows)
    schema = ("uid string, backtest_window_start_date timestamp, forecast array<double>, actual array<double>, "
              "forecast_quantiles map<string,array<double>>")
    return spark.createDataFrame(pd.DataFrame(rows), schema)


def _long(spark, edit=None, levels=(80, 95), has_quantiles=True, require_native=False):
    long, w, h, dropped, kept = cs.long_backtest(_eval_sdf(spark, edit), "uid", levels, has_quantiles, require_native)
    return long.toPandas().sort_values(["uid", "window", "step"]), w, h, dropped, kept


def test_spark_long_backtest_aligns_windows_and_reads_native_bands(spark):
    def edit(rows):
        rows[1]["forecast_quantiles"][quantile_key(0.9)] = [3.0, float("nan")]  # a, window 1: a non-finite bound
    out, w, h, dropped, kept = _long(spark, edit)
    assert (w, h, dropped, kept) == (3, 2, 1, 2)  # "c" has 2 windows instead of 3
    assert set(out["uid"]) == {"a", "b"} and set(out["window"]) == {0, 1, 2} and set(out["step"]) == {1, 2}
    a0 = out[(out["uid"] == "a") & (out["window"] == 0)]
    np.testing.assert_array_equal(a0["window_date"], pd.to_datetime(["2024-01-01"] * 2))  # window 0 is the oldest
    np.testing.assert_array_equal(a0["y"], [1.5, 2.5])
    np.testing.assert_array_equal(a0["lo_0"], [0.0, 1.0])
    a1 = out[(out["uid"] == "a") & (out["window"] == 1)]
    np.testing.assert_array_equal(a1["hi_0"], [3.0, 2.0])  # the non-finite bound falls back to the forecast
    np.testing.assert_array_equal(out["lo_1"], out["yhat"])  # missing 95% keys fall back to the point forecast


def test_spark_long_backtest_without_quantiles(spark):
    out, *_ = _long(spark, has_quantiles=False, levels=(80,))
    assert not [c for c in out.columns if c.startswith(("lo_", "hi_"))]


def test_spark_long_backtest_drops_a_series_without_native_quantiles_when_required(spark):
    def edit(rows):
        rows[0]["forecast_quantiles"] = None  # first window of "a"
    out, _, _, dropped, _ = _long(spark, edit, levels=(80,), require_native=True)
    assert set(out["uid"]) == {"b"} and dropped == 2  # "a" and "c"
    out, *_ = _long(spark, edit, levels=(80,))  # without require_native: the forecast stands in
    assert set(out["uid"]) == {"a", "b"}
    a0 = out[(out["uid"] == "a") & (out["window"] == 0)]
    np.testing.assert_array_equal(a0["lo_0"], a0["yhat"])


def test_spark_long_backtest_drops_non_finite_and_short_arrays(spark):
    def edit(rows):
        rows[0]["actual"] = [float("nan"), 1.0]  # a
        rows[3]["forecast"] = [1.0]  # b
    out, _, _, dropped, kept = _long(spark, edit)
    assert len(out) == 0 and (dropped, kept) == (3, 0)


def test_spark_merged_pools_by_hand(spark):
    """Groups with fewer than min_scores_per_group scores per step (series x windows) merge into __other__, separately
    for the calibration (W windows) and the leave-one-window-out folds (W - 1)."""
    from mmf_sa.intervals.conformal import OTHER_GROUP, fit_plan
    labels = spark.createDataFrame(pd.DataFrame({"uid": [f"s{i}" for i in range(8)],
                                                 "_label": ["A"] * 5 + ["B"] * 2 + ["C"]}))
    plan = fit_plan(_pi(method="conformal", coverage={"target": "group", "group_col": "auto",
                                                      "min_scores_per_group": 6}), False)
    pools = cs.merged_pools(spark, labels.select("uid", "_label").distinct(), plan, 3, True).toPandas()
    pools = pools.set_index("_label")
    # 3 windows: A 15 and B 6 scores per step stay, C 3 merges; 2 windows: B 4 merges too.
    assert pools.loc["A", "pool_full"] == "A" and pools.loc["B", "pool_full"] == "B"
    assert pools.loc["C", "pool_full"] == OTHER_GROUP
    assert pools.loc["A", "pool_lowo"] == "A" and pools.loc["B", "pool_lowo"] == OTHER_GROUP


def _no_exact_ranking(monkeypatch):
    """Every group bracketed (EXACT_GROUP_MAX 0), and a failure if any of them falls back to row_number."""
    monkeypatch.setattr(cs, "EXACT_GROUP_MAX", 0)

    def exact(*args):
        raise AssertionError("a bracket missed its rank")

    monkeypatch.setattr(cs, "_exact_statistics", exact)


@pytest.mark.parametrize("bracketed", [False, True])
def test_spark_pool_statistics_match_a_sort_and_rank(spark, monkeypatch, bracketed):
    """
    spark.pool_statistics, the exact order statistics of every fold, pool and step, against numpy_pool_statistics (a
    sort and a conformal rank on small arrays): rounded scores (ties), two pools, steps pooled or not, both tails, at
    ranks that are finite and beyond the scores (infinite). Ranked with row_number, or bracketed by percentile_approx
    first, as groups larger than EXACT_GROUP_MAX are.
    """
    from .calibration_reference import numpy_pool_statistics
    if bracketed:
        _no_exact_ranking(monkeypatch)
    rng = np.random.default_rng(11)
    n, w, h = 13, 4, 3
    e = np.round(rng.normal(0, 1, (n, w, h)), 1)
    pools = np.array(["A"] * 5 + ["B"] * 8, dtype=object)
    requests = [("e", 0.1, False, False), ("e", 0.9, True, False), ("e", 0.025, False, True),
                ("e", 0.975, True, True), ("e", 0.999, True, False)]
    rows = [{"fold": fold, "pool": pools[i], "step": k + 1, "e": float(e[i, j, k])}
            for fold in range(w + 1) for i in range(n) for j in range(w) if j != fold for k in range(h)]
    scored = spark.createDataFrame(pd.DataFrame(rows), "fold int, pool string, step int, e double")
    got = cs.pool_statistics(spark, scored, {fold: requests for fold in range(w + 1)})
    for fold in range(w + 1):
        idx = np.arange(w) if fold == w else np.delete(np.arange(w), fold)
        expected = numpy_pool_statistics({"e": e[:, idx]}, pools, requests)
        assert got[fold] == expected, fold
    assert any(inf for value, inf in got[w].values()) and not all(inf for value, inf in got[w].values())


def test_spark_bracketed_statistics_are_exact_on_many_tied_scores(spark, monkeypatch):
    """
    40,000 to 60,000 scores per fold, 60% of them 0 and the rest rounded to 0.01 (as on intermittent series), with
    percentile_approx at accuracy 1,000 (a rank error of up to 60, brackets of about 180 ranks): every bracket holds its
    rank, and the statistics equal a sort and a rank, both tails, steps pooled or not, at levels from 0.001 to 0.999.
    """
    from .calibration_reference import numpy_pool_statistics
    _no_exact_ranking(monkeypatch)
    monkeypatch.setattr(cs, "APPROX_ACCURACY", 1000)
    monkeypatch.setattr(cs, "BRACKET", 3.0 / 1000)
    rng = np.random.default_rng(12)
    n, w, h = 4_000, 3, 5
    e = np.where(rng.random((n, w, h)) < 0.6, 0.0, np.round(rng.standard_t(3, (n, w, h)), 2))
    pools = np.full(n, "__all__", dtype=object)
    requests = [("e", 0.05, False, False), ("e", 0.95, True, False), ("e", 0.5, True, True),
                ("e", 0.001, False, True), ("e", 0.999, True, True)]
    cols = {"fold": [], "step": [], "e": []}
    for f in range(w + 1):
        idx = np.arange(w) if f == w else np.delete(np.arange(w), f)
        sub = e[:, idx]
        cols["fold"].append(np.full(sub.size, f))
        cols["step"].append(np.tile(np.arange(1, h + 1), sub.size // h))
        cols["e"].append(sub.ravel())
    pdf = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()}).assign(pool="__all__")
    scored = spark.createDataFrame(pdf[["fold", "pool", "step", "e"]], "fold int, pool string, step int, e double")
    got = cs.pool_statistics(spark, scored, {f: requests for f in range(w + 1)})
    for f in range(w + 1):
        idx = np.arange(w) if f == w else np.delete(np.arange(w), f)
        assert got[f] == numpy_pool_statistics({"e": e[:, idx]}, pools, requests), f


def test_spark_a_missed_bracket_is_ranked_exactly(spark, monkeypatch, caplog):
    """A rank outside its bracket (here every bracket is [min, min]) falls back to row_number, with a warning."""
    from .calibration_reference import numpy_pool_statistics
    monkeypatch.setattr(cs, "EXACT_GROUP_MAX", 0)
    monkeypatch.setattr(cs, "_bracket_levels", lambda k, n: (0.0, 0.0))
    rng = np.random.default_rng(13)
    e = rng.normal(0, 1, (40, 2, 3))
    requests = [("e", 0.9, True, False), ("e", 0.1, False, True)]
    rows = [{"fold": 2, "pool": "__all__", "step": k + 1, "e": float(e[i, j, k])}
            for i in range(40) for j in range(2) for k in range(3)]
    scored = spark.createDataFrame(pd.DataFrame(rows), "fold int, pool string, step int, e double")
    with caplog.at_level("WARNING"):
        got = cs.pool_statistics(spark, scored, {2: requests})
    assert got[2] == numpy_pool_statistics({"e": e}, np.full(40, "__all__", dtype=object), requests)
    assert "fell outside their percentile_approx bracket" in caplog.text


@pytest.mark.parametrize("overrides", [{}, {"method": "conformal"}, FORMER,
                                       {"method": "conformal", "coverage": {"target": "series_scale"}}])
def test_spark_bracketed_statistics_give_the_same_calibration(spark, monkeypatch, overrides):
    """A whole calibration with every pool group bracketed (as large pools are) equals the one ranked with
    row_number."""
    _, y, yhat, sigma, labels, native = _data(seed=14)
    pi = _pi(**overrides)
    exact, _ = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=0.0)
    _no_exact_ranking(monkeypatch)
    bracketed, _ = spark_fit(spark, y, yhat, sigma, pi, labels=labels, native=native, clip_lower=0.0)
    _same(exact, bracketed)


def test_spark_classes_by_hand(spark):
    """
    Five series. ABC: shares of volume, largest first, ties by series id: a 45%, b 80% (A, up to 80%), c 90%, d 95% (B,
    up to 95%), e 100% (C); d and e have the same volume. XYZ: ranks by CV, ties by id: e 1, b 2 (X), c 3 (Y), a 4, d 5
    (Z), with thresholds 1 + (n - 1) / 3 and 1 + 2 (n - 1) / 3. Syntetos-Boylan: ADI 1.32 and CV2 0.49, both strict.
    """
    feats = pd.DataFrame({
        "uid": ["a", "b", "c", "d", "e"], "sigma": 1.0,
        "volume": [45.0, 35.0, 10.0, 5.0, 5.0],
        "cv": [0.5, 0.3, 0.3, np.inf, 0.1],
        "adi": [1.0, 1.0, 2.0, 2.0, 1.32],
        "cv2": [0.1, 0.6, 0.1, 0.6, 0.49],
    })
    got = cs.classify(spark.createDataFrame(feats), "uid").toPandas().set_index("uid").loc[list(feats["uid"])]
    assert list(got["sb_class"]) == ["smooth", "erratic", "intermittent", "lumpy", "lumpy"]
    assert list(got["abc_class"]) == ["A", "A", "B", "B", "C"]
    assert list(got["xyz_class"]) == ["Z", "X", "Y", "Z", "X"]
    assert list(got["abc_xyz"]) == ["AZ", "AX", "BY", "BZ", "CX"]


def test_spark_classes_without_ranking(spark):
    """abc_xyz=False: the Syntetos-Boylan class only, ABC and XYZ NULL."""
    feats = pd.DataFrame({"uid": ["a", "b"], "sigma": 1.0, "volume": [5.0, 1.0], "cv": [0.1, 0.2], "adi": [1.0, 2.0],
                          "cv2": [0.1, 0.6]})
    got = cs.classify(spark.createDataFrame(feats), "uid", abc_xyz=False).toPandas().set_index("uid").loc[["a", "b"]]
    assert list(got["sb_class"]) == ["smooth", "lumpy"]
    assert got[["abc_class", "xyz_class", "abc_xyz"]].isna().all().all()


def test_spark_classes_of_two_series_without_volume(spark):
    """Fewer than 3 series are all X; with no volume at all, the ABC class is "nan"."""
    feats = pd.DataFrame({"uid": ["a", "b"], "sigma": 1.0, "volume": 0.0, "cv": np.inf, "adi": 10.0, "cv2": 0.0})
    got = cs.classify(spark.createDataFrame(feats), "uid").toPandas().set_index("uid").loc[["a", "b"]]
    assert list(got["abc_xyz"]) == ["nanX", "nanX"]


def test_spark_adaptive_cqr_ranks_each_request_once(spark, monkeypatch):
    """The adaptive split ranks its lower tail in the lower pass only: no (fold, statistic) is requested twice."""
    requested = []
    real = cs.pool_statistics

    def spy(spark_session, scored, requests, counts=None):
        requested.extend((f, r) for f, reqs in requests.items() for r in reqs)
        return real(spark_session, scored, requests, counts)

    monkeypatch.setattr(cs, "pool_statistics", spy)
    ids, y, yhat, sigma, labels, native = _data(n=12, w=4, h=3, seed=6)
    _check(spark, y, yhat, sigma, labels, native, {})
    assert requested and len(requested) == len(set(requested))


@pytest.mark.parametrize("overrides, calls", [({}, 2), ({"method": "conformal"}, 1)])
def test_spark_counts_the_score_groups_once_per_scored_frame(spark, monkeypatch, overrides, calls):
    """The group sizes do not depend on the score: one count per scored frame, shared by the steps-pooled requests and
    by both passes of the adaptive CQR split (one frame per level), and one for the conformal scores of all levels."""
    counted = []
    real = cs.group_counts

    def spy(scored):
        counted.append(1)
        return real(scored)

    monkeypatch.setattr(cs, "group_counts", spy)
    _, y, yhat, sigma, labels, native = _data(n=12, w=4, h=3, seed=6)
    _check(spark, y, yhat, sigma, labels, native, overrides)
    assert len(counted) == calls


def test_spark_dataframes_with_the_same_plan_are_not_separate_scoring_data(spark):
    from omegaconf import OmegaConf
    from mmf_sa import Forecaster
    spark.createDataFrame(pd.DataFrame({"a": [1]})).write.mode("overwrite").saveAsTable("default.pi_same_source")
    df = spark.table("default.pi_same_source")
    conf = OmegaConf.create({"freq": "D", "backtest_length": 7, "active_models": []})
    same = Forecaster(conf=conf, data_conf={"train_data": df, "scoring_data": spark.table("default.pi_same_source")},
                      spark=spark, experiment_id="e")
    assert not same.has_separate_scoring_data()
    other = Forecaster(conf=conf, data_conf={"train_data": df, "scoring_data": df.filter("a > 0")}, spark=spark,
                       experiment_id="e")
    assert other.has_separate_scoring_data()


@pytest.mark.parametrize("scale_floor", [0.0, 0.05])
def test_spark_series_features_by_hand(spark, scale_floor):
    """
    spark.series_features over the last 30 days before each series' first window, with a season of 7: sigma is the
    seasonal-naive MAE (sqrt(MAE^2 + (floor x level)^2) with a floor; the level when the MAE is 0 without one), level
    the mean |y|, cv = std / mean (population), adi = days / non-zero days, cv2 = (std / mean)^2 of the non-zero days.
    A missing value counts as 0; days on or after the first window and group values after the first non-null are not
    read.
    """
    start = pd.Timestamp("2024-01-01")
    histories = {
        "ramp": [1.0 * t for t in range(1, 11)],                        # MAE 7, level 5.5
        "zeros": [0.0, 4.0, np.nan, 0.0, 2.0, 0.0, 0.0, 6.0, 0.0, 0.0],  # |6 - 0|, |0 - 4|, |0 - 0|: MAE 10/3
        "flat": [3.0] * 10,                                              # MAE 0
        "short": [2.0, 4.0],                                             # no seasonal difference: MAE 0
        "none": [0.0] * 10,
        "long": [100.0] * 10 + [1.0] * 30,                               # only the last 30 days: MAE 0, level 1
    }
    rows, firsts = [], []
    for sid, y in histories.items():
        first = start + pd.Timedelta(days=len(y))
        for t, v in enumerate(list(y) + [1e6] * 3):  # 3 days from the first window on
            rows.append({"uid": sid, "ds": start + pd.Timedelta(days=t), "y": v,
                         "store": None if t < 2 else f"st_{sid}_{t}"})
        firsts.append({"uid": sid, "_first_window": first})
    # A series whose history starts at its first window: no history.
    rows.append({"uid": "late", "ds": start + pd.Timedelta(days=50), "y": 3.0, "store": "st9"})
    firsts.append({"uid": "late", "_first_window": start + pd.Timedelta(days=50)})
    train = spark.createDataFrame(pd.DataFrame(rows), "uid string, ds timestamp, y double, store string")
    windows = spark.createDataFrame(pd.DataFrame(firsts), "uid string, _first_window timestamp")
    got = cs.series_features(train, windows, "uid", "ds", "y", 7, 30, ["store"],
                             scale_floor=scale_floor).toPandas().set_index("uid")

    def sigma(mae, level):
        return np.hypot(mae, scale_floor * level) if scale_floor > 0 else (mae if mae > 0 else level)

    expected = {  # sigma, level, volume, cv, adi, cv2
        "ramp": (sigma(7.0, 5.5), 5.5, 55.0, np.sqrt(8.25) / 5.5, 1.0, 8.25 / 5.5 ** 2),
        "zeros": (sigma(10 / 3, 1.2), 1.2, 12.0, np.sqrt(5.6 - 1.44) / 1.2, 10 / 3, (8 / 3) / 16),
        "flat": (sigma(0.0, 3.0), 3.0, 30.0, 0.0, 1.0, 0.0),
        "short": (sigma(0.0, 3.0), 3.0, 6.0, 1 / 3, 1.0, 1 / 9),
        "none": (0.0, 0.0, 0.0, np.inf, 10.0, 0.0),
        "long": (sigma(0.0, 1.0), 1.0, 30.0, 0.0, 1.0, 0.0),
        "late": (0.0, 0.0, 0.0, np.inf, 0.0, 0.0),
    }
    assert set(got.index) == set(expected)
    for sid, values in expected.items():
        for k, e in zip(("sigma", "level", "volume", "cv", "adi", "cv2"), values):
            assert got.loc[sid, k] == pytest.approx(e, rel=1e-12, abs=1e-12), (sid, k)
    assert got.loc["ramp", "store"] == "st_ramp_2" and got.loc["late", "store"] == "st9"

"""Equality of the distributed calibration (mmf_sa.intervals.spark) with the numpy reference.

Tests cover, against calibration_reference.calibrate_model on the same data:
- every method / pool / score: CQR asymmetric (adaptive and equal split), symmetric, scaled; residual
  conformal marginal, group, series (pooled horizon or not), signed score; native
- per-model methods (method_by_model), with and without native bands
- small groups merged into __other__, infinite ranks, ties, dropped series, missing native quantiles
- the M5 golden fixture with the default settings
- Spark classification against calibration_reference.classify_series, with ties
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
from mmf_sa.intervals.config import level_quantiles
from mmf_sa.intervals.quantiles import quantile_key
from mmf_sa.intervals.calibration_scoring import _metric_name, correction_column
from mmf_sa.intervals import spark as cs

from .calibration_reference import calibrate_model, classify_series, series_features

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


def _frames(spark, ids, y, yhat, sigma, labels, native, extra_rows=()):
    n, w, h = y.shape
    dates = pd.date_range("2024-01-01", periods=w, freq="7D")
    rows = []
    for i, sid in enumerate(ids):
        for j in range(w):
            q = None
            if native is not None:
                q = {}
                for lv, (lo, hi) in native.items():
                    k_lo, k_hi = (quantile_key(x) for x in level_quantiles(lv))
                    q[k_lo], q[k_hi] = [float(x) for x in lo[i, j]], [float(x) for x in hi[i, j]]
            rows.append({"uid": sid, "backtest_window_start_date": dates[j], "forecast": [float(x) for x in yhat[i, j]],
                         "actual": [float(x) for x in y[i, j]], "forecast_quantiles": q})
    rows += list(extra_rows)
    schema = ("uid string, backtest_window_start_date timestamp, forecast array<double>, actual array<double>, "
              "forecast_quantiles map<string,array<double>>")
    eval_sdf = spark.createDataFrame(pd.DataFrame(rows), schema)
    feats = pd.DataFrame({"uid": ids, "sigma": sigma, "abc_xyz": labels, "abc_class": "A", "xyz_class": "X",
                          "sb_class": "smooth"})
    return eval_sdf, spark.createDataFrame(feats)


def _compare(spark, ids, y, yhat, sigma, labels, native, pi, clip_lower=0.0, extra_rows=(), model="m"):
    eval_sdf, feats = _frames(spark, ids, y, yhat, sigma, labels, native, extra_rows)
    result, summary = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", model, pi, clip_lower,
                                               cs.Materializer(spark, "default.pi_tmp"))
    out = result.toPandas()
    result.unpersist()
    ref = calibrate_model(y, yhat, sigma, pi, labels=labels if pi.coverage.group_col else None,
                              native=native, clip_lower=clip_lower, model=model)
    rows = out[out["kind"] == "calibration"]
    metrics = out[out["kind"] == "metric"]
    assert set(out["model"]) == {model}
    for lv, r in ref.items():
        got = rows[rows["level"] == float(lv)].sort_values(["uid", "step"])
        assert len(got) == len(ids) * y.shape[2]
        np.testing.assert_allclose(got.groupby("uid")["sigma"].first().to_numpy(), r["sigma"], rtol=1e-12)
        np.testing.assert_allclose(got["q_lo"].to_numpy().reshape(len(ids), -1), r["q_lo"], rtol=0, atol=TOL)
        np.testing.assert_allclose(got["q_hi"].to_numpy().reshape(len(ids), -1), r["q_hi"], rtol=0, atol=TOL)
        np.testing.assert_array_equal(got.groupby("uid")["infinite_bound"].first().to_numpy(), r["infinite"])
        assert set(got["method"]) == {r["method"]} and set(got["coverage_target"]) == {r["target"]}
        for native_metric, values in ((False, r["metrics"]), (True, r["native_metrics"])):
            for name, arr in values.items():
                m = metrics[metrics["metric_name"] == _metric_name(name, lv, native_metric)]
                m = m.sort_values(["uid", "window_date"])
                np.testing.assert_allclose(m["metric_value"].to_numpy().reshape(len(ids), -1), arr,
                                           rtol=0, atol=TOL)
    # Level-free metrics (scaled_ae, wis, native_wis) are the same for every level: written once, checked once.
    for name, arr in next(iter(ref.values()))["level_free"].items():
        m = metrics[metrics["metric_name"] == name].sort_values(["uid", "window_date"])
        np.testing.assert_allclose(m["metric_value"].to_numpy().reshape(len(ids), -1), arr, rtol=0, atol=TOL)
    return summary


# The settings of the calibration before marginal pooling became the default: ABC x XYZ groups, tail quantiles shrunk.
ABC_XYZ = {"group_col": "auto"}
FORMER = {"cqr_pool": "group", "coverage": {"target": "series", "group_col": "auto"}}


@pytest.mark.parametrize("overrides", [
    {},                                                                    # CQR asymmetric adaptive, marginal pool
    {"cqr_pool": "group", "coverage": ABC_XYZ},
    {"cqr_tail_split": "equal"},
    {"cqr_pool": "series"},
    {"cqr_score": "symmetric"},
    {"cqr_score": "scaled"},
    {"cqr_score": "scaled", "cqr_pool": "group", "coverage": ABC_XYZ},
    {"method": "native"},
    {"method": "conformal"},                                               # series target, one pool
    {"method": "conformal", "coverage": ABC_XYZ},                          # series target per group
    {"method": "conformal", "coverage": {"target": "series_scale"}},       # series_scale, one pool
    {"method": "conformal", "coverage": {"target": "series_scale", "group_col": "auto"}},  # small pools: steps pooled
    {"method": "conformal", "coverage": {"target": "series_scale", "group_col": "auto", "min_scores_per_group": 30}},
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}},  # former default, pooled horizon
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto", "pool_horizon": False}},
    {"method": "conformal", "coverage": {"target": "group", "group_col": "auto"}},
    {"method": "conformal", "coverage": {"target": "marginal"}},
    {"method": "conformal", "score": "signed"},
    {"coverage": {"group_col": "auto", "min_scores_per_group": 30}, "cqr_pool": "group"},
    FORMER,
    {"quantiles": [0.05, 0.5, 0.95]},
    {"coverage": {"backtest_scale_floor": 1.0}},                                       # CQR, scale floored
    {"method": "conformal", "coverage": {"backtest_scale_floor": 1.0}},
    {"method": "conformal", "coverage": {"target": "series_scale", "backtest_scale_floor": 1.0}},
    {"method": "conformal", "coverage": {"target": "group", "group_col": "auto", "backtest_scale_floor": 1.0}},
    {"cqr_score": "scaled", "coverage": {"backtest_scale_floor": 1.0}},
    {"coverage": {"backtest_scale_floor": 0.5}},
    {"method": "conformal", "coverage": {"backtest_scale_floor": 0.5}},
])
def test_spark_matches_numpy(spark, overrides):
    ids, y, yhat, sigma, labels, native = _data()
    pi = _pi(**overrides)
    if pi.quantiles:
        native = {90: (yhat - 3.0, yhat + 3.0)}
    _compare(spark, ids, y, yhat, sigma, labels, native, pi)


def test_spark_matches_numpy_without_native_bands(spark):
    ids, y, yhat, sigma, labels, _ = _data(seed=1)
    _compare(spark, ids, y, yhat, sigma, labels, None, _pi())  # falls back to conformal


@pytest.mark.parametrize("model, method", [("Chronos2", "cqr"), ("StatsForecastAutoETS", "native"),
                                           ("StatsForecastAutoArima", "conformal")])
def test_spark_matches_numpy_with_method_by_model(spark, model, method):
    ids, y, yhat, sigma, labels, native = _data(seed=9)
    pi = _pi(method="conformal", method_by_model={"Chronos2": "cqr", "StatsForecastAutoETS": "native"})
    assert _compare(spark, ids, y, yhat, sigma, labels, native, pi, model=model)["method"] == method


def test_spark_method_by_model_without_native_bands_falls_back(spark):
    ids, y, yhat, sigma, labels, _ = _data(seed=10)
    pi = _pi(method="conformal", method_by_model={"Chronos2": "cqr"})
    assert _compare(spark, ids, y, yhat, sigma, labels, None, pi, model="Chronos2")["method"] == "conformal"


def test_spark_matches_numpy_with_ties_and_no_clipping(spark):
    ids, y, yhat, sigma, labels, native = _data(seed=2, ties=True)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(), clip_lower=None)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(method="conformal"), clip_lower=None)


def test_spark_matches_numpy_with_few_windows_and_infinite_ranks(spark):
    ids, y, yhat, sigma, labels, native = _data(n=6, w=2, h=3, seed=3)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(cqr_pool="series"))
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(method="conformal",
                                                              coverage={"backtest_scale_floor": 1.0}))
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(method="conformal"))
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(method="conformal", coverage=ABC_XYZ))


def test_spark_drops_incomplete_series(spark):
    ids, y, yhat, sigma, labels, native = _data(seed=4)
    bad = [{"uid": "zz", "backtest_window_start_date": pd.Timestamp("2024-01-01"), "forecast": [1.0] * 5,
            "actual": [1.0] * 5, "forecast_quantiles": None}]
    eval_sdf, feats = _frames(spark, ids, y, yhat, sigma, labels, native, bad)
    feats = feats.unionByName(spark.createDataFrame(pd.DataFrame(
        {"uid": ["zz"], "sigma": [1.0], "abc_xyz": ["A"], "abc_class": "A", "xyz_class": "X", "sb_class": "smooth"})))
    result, summary = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "m", _pi(), 0.0,
                                               cs.Materializer(spark, "default.pi_tmp"))
    assert summary["dropped"] == 1
    assert "zz" not in set(result.select("uid").distinct().toPandas()["uid"])
    result.unpersist()


def test_spark_drops_series_with_a_window_without_native_quantiles(spark):
    """A CQR window without native quantiles is no zero-width band: its series leaves the calibration."""
    ids, y, yhat, sigma, labels, native = _data(seed=5)
    eval_sdf, feats = _frames(spark, ids, y, yhat, sigma, labels, native)
    first = (F.col("uid") == ids[0]) & (F.col("backtest_window_start_date") == F.lit("2024-01-01").cast("timestamp"))
    eval_sdf = eval_sdf.withColumn("forecast_quantiles", F.when(first, F.lit(None).cast(
        "map<string,array<double>>")).otherwise(F.col("forecast_quantiles")))
    result, summary = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", "m", _pi(), 0.0,
                                               cs.Materializer(spark, "default.pi_tmp"))
    assert summary["dropped"] == 1
    out = result.toPandas()
    result.unpersist()
    assert ids[0] not in set(out["uid"])
    # The other series are calibrated as if the dropped one were not in the data.
    rest = slice(1, None)
    ref = calibrate_model(y[rest], yhat[rest], sigma[rest], _pi(),
                          native={lv: (lo[rest], hi[rest]) for lv, (lo, hi) in native.items()}, clip_lower=0.0)
    rows = out[out["kind"] == "calibration"]
    for lv, r in ref.items():
        got = rows[rows["level"] == float(lv)].sort_values(["uid", "step"])
        np.testing.assert_allclose(got["q_lo"].to_numpy().reshape(len(ids) - 1, -1), r["q_lo"], rtol=0, atol=TOL)
        np.testing.assert_allclose(got["q_hi"].to_numpy().reshape(len(ids) - 1, -1), r["q_hi"], rtol=0, atol=TOL)


def test_spark_golden_default_settings(spark):
    g = np.load(GOLDEN)
    sigma, labels = g["sigma"], g["abc_xyz"].astype(object)
    yhat = np.nan_to_num(np.maximum(g["AutoETS_cal"], 0.0))
    native = {}
    for lv in (80, 95):
        lo, hi = g[f"AutoETS_lo_{lv}_cal"], g[f"AutoETS_hi_{lv}_cal"]
        native[lv] = (np.where(np.isfinite(lo), lo, yhat), np.where(np.isfinite(hi), hi, yhat))
    ids = np.array([f"s{i:03d}" for i in range(len(sigma))], dtype=object)
    _compare(spark, ids, g["Y_cal"], yhat, sigma, labels, native, _pi())
    _compare(spark, ids, g["Y_cal"], yhat, sigma, labels, native, _pi(**FORMER))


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
    eval_sdf, feats = _frames(spark, ids, y, yhat, sigma, labels, native)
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


def test_spark_pool_statistics_match_a_sort_and_rank(spark):
    """
    spark.pool_statistics, the exact order statistics of every fold, pool and step, against numpy_pool_statistics (a
    sort and a conformal rank on small arrays): rounded scores (ties), two pools, steps pooled or not, both tails, at
    ranks that are finite and beyond the scores (infinite).
    """
    from .calibration_reference import numpy_pool_statistics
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


def test_spark_classes_match_pandas(spark):
    rng = np.random.default_rng(5)
    n = 41
    feats = pd.DataFrame({
        "uid": [f"s{i:03d}" for i in range(n)],
        "sigma": 1.0,
        "volume": np.round(rng.gamma(1.0, 10.0, n)),            # ties in volume
        "cv": np.round(rng.uniform(0.1, 2.0, n), 1),            # ties in cv
        "adi": rng.uniform(1.0, 2.0, n),
        "cv2": rng.uniform(0.0, 1.0, n),
    })
    feats.loc[3, "cv"] = np.inf
    expected = classify_series(feats.set_index("uid"))
    got = cs.classify(spark.createDataFrame(feats), "uid").toPandas().set_index("uid").loc[expected.index]
    for c in ("sb_class", "abc_class", "xyz_class", "abc_xyz"):
        np.testing.assert_array_equal(got[c].to_numpy(), expected[c].to_numpy(), err_msg=c)


@pytest.mark.parametrize("overrides", [
    {"method": "conformal"},
    {"method": "conformal", "coverage": {"target": "series_scale"}},
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}},
    {"method": "conformal", "coverage": {"target": "series", "group_col": "auto"}, "levels": [80]},
])
def test_spark_matches_numpy_with_many_windows(spark, overrides):
    # 20 windows: auto pools the horizon for 95% (39 windows needed) but not for 80% alone (9).
    ids, y, yhat, sigma, labels, native = _data(n=12, w=20, h=3, seed=9)
    _compare(spark, ids, y, yhat, sigma, labels, None, _pi(**overrides))


def test_spark_single_window_adaptive_cqr(spark):
    ids, y, yhat, sigma, labels, native = _data(n=12, w=1, h=4, seed=6)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi())
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(coverage={"backtest_scale_floor": 1.0}))


def test_spark_adaptive_cqr_ranks_each_request_once(spark, monkeypatch):
    """The adaptive split ranks its lower tail in the lower pass only: no (fold, statistic) is requested twice."""
    requested = []
    real = cs.pool_statistics

    def spy(spark_session, scored, requests):
        requested.extend((f, r) for f, reqs in requests.items() for r in reqs)
        return real(spark_session, scored, requests)

    monkeypatch.setattr(cs, "pool_statistics", spy)
    ids, y, yhat, sigma, labels, native = _data(n=12, w=4, h=3, seed=6)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi())
    assert requested and len(requested) == len(set(requested))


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


@pytest.mark.parametrize("overrides", [{}, {"method": "conformal"}, {"cqr_pool": "series"}, FORMER,
                                       {"method": "conformal", "coverage": {"target": "series_scale"}}])
def test_spark_matches_numpy_across_many_buckets(spark, monkeypatch, overrides):
    monkeypatch.setattr(cs, "SERIES_PER_BUCKET", 5)  # 24 series -> 5 buckets
    ids, y, yhat, sigma, labels, native = _data(seed=7)
    _compare(spark, ids, y, yhat, sigma, labels, native, _pi(**overrides))


@pytest.mark.parametrize("scale_floor", [0.0, 0.05])
def test_spark_series_features_match_numpy(spark, scale_floor):
    rng = np.random.default_rng(8)
    rows, firsts, expected = [], [], {}
    start = pd.Timestamp("2024-01-01")
    for i, (n_days, zero_share) in enumerate([(60, 0.0), (60, 0.7), (40, 0.95), (5, 0.0), (60, 1.0), (30, 0.3)]):
        sid = f"s{i}"
        y = np.where(rng.random(n_days) < zero_share, 0.0, rng.poisson(4, n_days).astype(float))
        if i == 1:
            y[3] = np.nan  # a missing value counts as 0
        first = start + pd.Timedelta(days=n_days - 7)
        for t in range(n_days):
            rows.append({"uid": sid, "ds": start + pd.Timedelta(days=t), "y": y[t],
                         "store": None if t < 2 else f"st{i % 2}"})
        firsts.append({"uid": sid, "_first_window": first})
        hist = np.nan_to_num(y[: max(n_days - 7, 0)])[-30:]
        expected[sid] = series_features(hist, season_length=7, scale_floor=scale_floor)
    # A series whose history starts at its first window: no history, sigma 0.
    rows.append({"uid": "late", "ds": start + pd.Timedelta(days=50), "y": 3.0, "store": "st9"})
    firsts.append({"uid": "late", "_first_window": start + pd.Timedelta(days=50)})
    expected["late"] = series_features(np.array([]), season_length=7, scale_floor=scale_floor)
    train = spark.createDataFrame(pd.DataFrame(rows), "uid string, ds timestamp, y double, store string")
    windows = spark.createDataFrame(pd.DataFrame(firsts), "uid string, _first_window timestamp")
    got = cs.series_features(train, windows, "uid", "ds", "y", 7, 30, ["store"],
                             scale_floor=scale_floor).toPandas().set_index("uid")
    assert set(got.index) == set(expected)
    for sid, e in expected.items():
        for k in ("sigma", "level", "volume", "cv", "adi", "cv2"):
            assert got.loc[sid, k] == pytest.approx(e[k], rel=1e-12, abs=1e-12), (sid, k)
    assert got.loc["s0", "store"] == "st0" and got.loc["late", "store"] == "st9"

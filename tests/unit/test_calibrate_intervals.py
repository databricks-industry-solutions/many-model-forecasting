"""calibrate_intervals on the tables of a local Spark run_forecast with native intervals (prediction intervals).

Tests cover, with StatsForecastAutoETS (native 80% and 95% bands), StatsForecastCrostonSBA (no native intervals) and
a copy of AutoETS without its 95% quantiles, as run_forecast writes them for a model whose native range is 10-90%:
- the method of each model and level: CQR where the backtest has the native band, conformal otherwise
- calibration_output, interval metrics (with wis over all levels) and scoring_output_intervals, with the run's ids
- calibrated scoring intervals filled for every level, clipped and nested
- the tables of run_forecast are not modified, and a re-run appends with a new calibration_date
- models and run_ids select what is calibrated

These tests need Spark Python workers (PySpark >= 3.5 on Python <= 3.11 locally); they are skipped otherwise.
"""
import uuid
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from pyspark.sql import functions as F

from mmf_sa import calibrate_intervals, run_forecast
from mmf_sa.exceptions import ConfigurationError
from mmf_sa.intervals import spark as calibration_spark
from mmf_sa.intervals.calibration_config import resolve_prediction_intervals_conf
from mmf_sa.intervals.calibrator import IntervalCalibrator

H = 7
NATIVE, NO_NATIVE, NARROW = "StatsForecastAutoETS", "StatsForecastCrostonSBA", "NarrowNative"
PREFIX = "default.pi_cal"


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    try:
        spark_session.createDataFrame(pd.DataFrame({"a": [1]})).groupBy("a").applyInPandas(
            lambda p: p, "a long").collect()
    except Exception as err:  # PySpark 3.4 workers cannot start on Python 3.12
        pytest.skip(f"Spark Python workers unavailable: {type(err).__name__}")
    return spark_session


def _train(n_series=10, n_days=98, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    frames = []
    for i in range(n_series):
        y = np.maximum(5 + i + 2 * np.sin(np.arange(n_days) * 2 * np.pi / 7) + rng.normal(0, 1, n_days), 0)
        frames.append(pd.DataFrame({"unique_id": f"s{i}", "ds": dates, "y": y}))
    return pd.concat(frames, ignore_index=True)


def _without_95(sdf, map_col):
    """A model's rows renamed NARROW, without the 95% quantiles (as for a model whose native range is 10-90%)."""
    return (sdf.withColumn("model", F.lit(NARROW))
            .withColumn(map_col, F.expr(f"map_filter({map_col}, (k, v) -> k NOT IN ('0.025', '0.975'))")))


@pytest.fixture(scope="module")
def forecast(spark, tmp_path_factory):
    path = tmp_path_factory.mktemp("pi_cal")
    mlflow.set_tracking_uri(f"sqlite:///{path}/mlruns.db")
    spark.createDataFrame(_train()).createOrReplaceTempView("pi_cal_train")
    run_id = run_forecast(
        spark=spark, train_data="pi_cal_train", scoring_data="pi_cal_train", scoring_output=f"{PREFIX}_scoring_output",
        evaluation_output=f"{PREFIX}_evaluation_output", group_id="unique_id", date_col="ds", target="y", freq="D",
        prediction_length=H, backtest_length=21, stride=7, train_predict_ratio=1, active_models=[NATIVE, NO_NATIVE],
        experiment_path=f"{path}/exp", use_case_name="pi_cal",
        prediction_intervals={"enabled": True, "output_format": "quantile_map"},
    )
    for table, map_col in (("evaluation_output", "forecast_quantiles"), ("scoring_output", "y_quantiles")):
        rows = spark.table(f"{PREFIX}_{table}").filter(F.col("model") == NATIVE)
        _without_95(rows, map_col).write.mode("append").saveAsTable(f"{PREFIX}_{table}")
    return run_id


def _snapshot(spark):
    return {t: (spark.table(f"{PREFIX}_{t}").count(), spark.table(f"{PREFIX}_{t}").columns)
            for t in ("evaluation_output", "scoring_output")}


@pytest.fixture(scope="module")
def calibrated(spark, forecast):
    before = _snapshot(spark)
    out = calibrate_intervals(spark, train_data="pi_cal_train", evaluation_output=f"{PREFIX}_evaluation_output",
                              scoring_output=f"{PREFIX}_scoring_output", freq="D", settings={"output_format": "both"})
    return out, before


def test_methods_per_model_and_level(calibrated):
    out, _ = calibrated
    methods = {m: s["methods"] for m, s in out["models"].items()}
    cqr, conformal = "cqr/asymmetric/marginal", "conformal/signed_normalized/series"
    assert methods[NATIVE] == {"80": cqr, "95": cqr}
    assert methods[NO_NATIVE] == {"80": conformal, "95": conformal}
    assert methods[NARROW] == {"80": cqr, "95": conformal}
    assert out["tables"] == {"calibration": f"{PREFIX}_evaluation_output_calibration",
                             "interval_metrics": f"{PREFIX}_evaluation_output_interval_metrics",
                             "scoring_intervals": f"{PREFIX}_scoring_output_intervals"}


def test_calibration_and_metrics_carry_the_forecast_run(spark, forecast, calibrated):
    out, _ = calibrated
    cal = spark.table(out["tables"]["calibration"]).toPandas()
    assert set(cal["run_id"]) == {forecast} and cal["calibration_date"].notna().all()
    narrow = cal[cal["model"] == NARROW].groupby("level")["method"].first().to_dict()
    assert narrow == {80.0: "cqr", 95.0: "conformal"}
    metrics = spark.table(out["tables"]["interval_metrics"]).toPandas()
    names = metrics.groupby("model")["metric_name"].unique().map(set)
    assert {"wis", "scaled_ae", "coverage_80", "coverage_95"} <= names[NARROW]
    assert "native_wis" in names[NATIVE] and "native_wis" not in names[NARROW]
    assert not metrics.duplicated(["unique_id", "backtest_window_start_date", "model", "metric_name"]).any()


def test_scoring_intervals_are_filled_clipped_and_nested(spark, calibrated):
    out, _ = calibrated
    score = spark.table(out["tables"]["scoring_intervals"]).toPandas()
    assert score.groupby("model").size().to_dict() == {NARROW: 10, NO_NATIVE: 10, NATIVE: 10}
    for _, r in score.iterrows():
        lo80, hi80, lo95, hi95 = (np.asarray(r[c]) for c in ("y_lo_80", "y_hi_80", "y_lo_95", "y_hi_95"))
        assert all(len(a) == H for a in (lo80, hi80, lo95, hi95)), r["model"]
        assert (lo95 >= 0).all() and (lo95 <= lo80 + 1e-9).all() and (lo80 <= hi80).all() and (hi80 <= hi95 + 1e-9).all()
        np.testing.assert_allclose(dict(r["y_quantiles"])["0.975"], hi95)


def test_the_tables_of_run_forecast_are_not_modified(spark, calibrated):
    _, before = calibrated
    assert _snapshot(spark) == before


def test_a_rerun_appends_with_a_new_calibration_date_and_models_select(spark, calibrated):
    out, _ = calibrated
    again = calibrate_intervals(spark, train_data="pi_cal_train", evaluation_output=f"{PREFIX}_evaluation_output",
                                scoring_output=f"{PREFIX}_scoring_output", freq="D", models=[NO_NATIVE],
                                settings={"method": "conformal"})
    assert list(again["models"]) == [NO_NATIVE]
    score = spark.table(out["tables"]["scoring_intervals"]).filter(F.col("model") == NO_NATIVE)
    assert score.select("calibration_date").distinct().count() == 2 and score.count() == 20


def test_run_ids_that_do_not_exist_calibrate_nothing(spark, calibrated, caplog):
    with caplog.at_level("WARNING"):
        out = calibrate_intervals(spark, train_data="pi_cal_train", evaluation_output=f"{PREFIX}_evaluation_output",
                                  scoring_output=f"{PREFIX}_scoring_output", freq="D", run_ids={NATIVE: "nope"},
                                  models=[NATIVE])
    assert out["models"] == {} and "No backtest rows" in caplog.text


def test_the_pooling_settings_are_checked_before_any_work(spark):
    kwargs = dict(train_data="pi_cal_train", evaluation_output=f"{PREFIX}_evaluation_output",
                  scoring_output=f"{PREFIX}_scoring_output")
    with pytest.raises(ConfigurationError, match="pool='group' needs group_col"):
        calibrate_intervals(spark, freq="D", settings={"pool": "group"}, **kwargs)
    with pytest.raises(ConfigurationError, match="pool='group' needs group_col"):
        calibrate_intervals(spark, freq="D", settings={"group_col": "auto"}, **kwargs)
    with pytest.raises(ConfigurationError, match="pool must be"):
        calibrate_intervals(spark, freq="D", settings={"pool": "series"}, **kwargs)


def test_pool_group_pools_per_abc_xyz_class(spark, forecast):
    out = calibrate_intervals(spark, train_data="pi_cal_train", evaluation_output=f"{PREFIX}_evaluation_output",
                              scoring_output=f"{PREFIX}_scoring_output", output_prefix="default.pi_cal_grouped",
                              models=[NATIVE, NO_NATIVE], freq="D", settings={"pool": "group", "group_col": "auto"})
    assert out["models"][NATIVE]["methods"]["80"] == "cqr/asymmetric/group"
    assert out["models"][NO_NATIVE]["methods"]["80"] == "conformal/signed_normalized/series"
    pools = spark.table("default.pi_cal_grouped_evaluation_output_calibration").select("pool_key").distinct().count()
    assert pools >= 1


def _calibrator(spark, levels=(80,)):
    pi = resolve_prediction_intervals_conf({"levels": list(levels)})
    return IntervalCalibrator(spark, OmegaConf.create({"target": "y", "prediction_intervals": pi}),
                              train_data=pd.DataFrame())


def _features_calibrator(spark, train, **coverage):
    pi = resolve_prediction_intervals_conf({"coverage": coverage})
    settings = OmegaConf.create({"group_id": "unique_id", "date_col": "ds", "target": "y", "freq": "D",
                                 "output_prefix": "default.pi_features", "prediction_intervals": pi})
    return IntervalCalibrator(spark, settings, train_data=train)


def _first_windows(spark, ids, start="2024-03-01"):
    return spark.createDataFrame(pd.DataFrame({"unique_id": list(ids),
                                               "backtest_window_start_date": pd.Timestamp(start)}))


def test_a_missing_group_column_is_reported(spark):
    cal = _features_calibrator(spark, _train(n_series=2), group_col=["region"])
    with pytest.raises(ConfigurationError, match=r"\['region'\] not found in train_data"):
        cal.calibration_features(_first_windows(spark, ["s0", "s1"]), cal.materializer())


def _sigma(spark, train, ids):
    cal = _features_calibrator(spark, train)
    feats, _ = cal.calibration_features(_first_windows(spark, ids), cal.materializer())
    return feats.toPandas().set_index("unique_id")["sigma"]


def test_series_without_a_positive_scale_use_the_median_scale(spark, caplog):
    train = _train(n_series=4)
    train.loc[train["unique_id"] == "s3", "y"] = 0.0  # an all-zero history: no seasonal-naive scale
    with caplog.at_level("WARNING"):
        sigma = _sigma(spark, train, ["s0", "s1", "s2", "s3"])
    assert (sigma[["s0", "s1", "s2"]] > 0).all()
    assert sigma["s3"] == pytest.approx(np.median(sigma[["s0", "s1", "s2"]]), abs=1e-12)
    assert "1 series have no positive seasonal-naive scale" in caplog.text


@pytest.mark.parametrize("group_col, ranked", [(None, False), ("auto", True), ("sb_class", False),
                                               (["store", "xyz_class"], True)])
def test_abc_and_xyz_classes_only_when_a_pool_uses_them(spark, group_col, ranked):
    """ABC and XYZ rank every series in one task: without a pool that uses them they are NULL. The Syntetos-Boylan
    class is always computed."""
    train = _train(n_series=4).assign(store="st")
    cal = _features_calibrator(spark, train, group_col=group_col)
    feats = cal.calibration_features(_first_windows(spark, ["s0", "s1", "s2", "s3"]), cal.materializer())[0].toPandas()
    assert feats["sb_class"].notna().all()
    for c in ("abc_class", "xyz_class", "abc_xyz"):
        assert feats[c].notna().all() if ranked else feats[c].isna().all(), c


def test_a_scale_of_one_when_no_series_has_a_positive_scale(spark):
    train = _train(n_series=2).assign(y=0.0)
    np.testing.assert_array_equal(_sigma(spark, train, ["s0", "s1"]).to_numpy(), [1.0, 1.0])


def test_series_without_calibration_rows_get_intervals_at_their_own_scale(spark):
    """
    The fallback correction (the model's median q, in units of the calibrated scale) uses each series' own scale,
    floored as the calibrated ones are (backtest_scale_floor 0.5 x its backtest MAE):
    - "big" (backtest rows, dropped from the calibration): sigma 100 in the features, backtest MAE 40: 100;
    - "rough" (likewise): sigma 10, backtest MAE 60 over its finite steps (one is NaN): 0.5 x 60 = 30;
    - "new" (no backtest rows): its scale computed from train_data, not floored;
    - "nohist" (no training rows): the median sigma of the calibrated series.
    """
    uid = uuid.uuid4().hex[:8]
    sc_view, ev_view, prefix = f"pi_fb_sc_{uid}", f"pi_fb_ev_{uid}", f"default.pi_fb_{uid}"
    calibrated = ["s0", "s1", "s2", "s3"]
    run = {"run_id": "r", "run_date": datetime(2024, 4, 1), "metric_name": "rmse"}
    ds = datetime(2024, 4, 8)
    sc = [(sid, ds, [10.0, 10.0, 10.0], "M", "r", run["run_date"])
          for sid in calibrated + ["big", "rough", "new", "nohist"]]
    spark.createDataFrame(sc, "unique_id string, ds timestamp, y array<double>, model string, run_id string, "
                              "run_date timestamp").createOrReplaceTempView(sc_view)
    ev = [(sid, "M", "r", run["run_date"], "rmse", datetime(2024, 3, d), f, a)
          for sid, f, a in (("big", [10.0, 10.0, 10.0], [50.0, 50.0, 50.0]),
                            ("rough", [10.0, 10.0, 10.0], [70.0, float("nan"), -50.0])) for d in (1, 8)]
    spark.createDataFrame(ev, "unique_id string, model string, run_id string, run_date timestamp, metric_name string, "
                              "backtest_window_start_date timestamp, forecast array<double>, actual array<double>") \
        .createOrReplaceTempView(ev_view)
    cal = spark.createDataFrame(pd.DataFrame([
        {"unique_id": sid, "level": 80.0, "step": step, "q_lo": -1.0, "q_hi": 1.0, "sigma": 1.0, "method": "conformal",
         "score": "signed_normalized", "clip_lower": None} for sid in calibrated for step in (1, 2, 3)]),
        "unique_id string, level double, step int, q_lo double, q_hi double, sigma double, method string, "
        "score string, clip_lower double")
    features = spark.createDataFrame(pd.DataFrame({"unique_id": calibrated + ["big", "rough"],
                                                   "sigma": [1.0] * 4 + [100.0, 10.0]}))
    train = _train(n_series=1).assign(unique_id="new")
    train["y"] = train["y"] * 100
    pi = resolve_prediction_intervals_conf({"levels": [80], "output_format": "lo_hi"})
    settings = OmegaConf.create({"group_id": "unique_id", "date_col": "ds", "target": "y", "freq": "D",
                                 "scoring_output": sc_view, "evaluation_output": ev_view, "output_prefix": prefix,
                                 "prediction_intervals": pi})
    try:
        calibrator = IntervalCalibrator(spark, settings, train_data=train)
        rows, _ = calibrator.scoring_intervals("M", run, cal, features, calibrator.materializer())
        out = rows.toPandas().set_index("unique_id")
        assert len(out) == 8
        # Its seasonal-naive MAE over its history (98 days, within the 365 read), floored at 0.03 x its level.
        hist = train["y"].to_numpy()
        new_sigma = np.hypot(np.abs(hist[7:] - hist[:-7]).mean(), pi.coverage.scale_floor * np.abs(hist).mean())
        assert new_sigma > 50  # about 100 times the scale of the calibrated series
        for sid, sigma in [("s0", 1.0), ("big", 100.0), ("rough", 30.0), ("new", new_sigma), ("nohist", 1.0)]:
            np.testing.assert_allclose(out.loc[sid, "y_lo_80"], [10.0 - sigma] * 3, rtol=1e-12, err_msg=sid)
            np.testing.assert_allclose(out.loc[sid, "y_hi_80"], [10.0 + sigma] * 3, rtol=1e-12, err_msg=sid)
    finally:
        spark.catalog.dropTempView(sc_view)
        spark.catalog.dropTempView(ev_view)


def _volume_warnings(spark, caplog, transform, **coverage):
    """The 'made for volumes' warnings of calibration_features on _train with its target transformed."""
    train = _train(n_series=3)
    train["y"] = transform(train["y"].to_numpy())
    cal = _features_calibrator(spark, train, **coverage)
    with caplog.at_level("WARNING"):
        cal.calibration_features(_first_windows(spark, ["s0", "s1", "s2"]), cal.materializer())
    return [r.getMessage() for r in caplog.records if "made for volumes" in r.getMessage()]


def test_abc_xyz_on_a_target_with_negative_values_warns(spark, caplog):
    """A price-like target (negative values) with group_col "auto": one warning; the result is unchanged."""
    warnings = _volume_warnings(spark, caplog, lambda y: y - 8.0, group_col="auto")
    assert len(warnings) == 1 and "negative values" in warnings[0] and "pool='marginal'" in warnings[0]


def test_abc_xyz_on_a_rate_warns(spark, caplog):
    """A rate-like target (every value in [0, 1], not integers) with group_col "auto": one warning."""
    warnings = _volume_warnings(spark, caplog, lambda y: y / (y.max() + 1.0), group_col="auto")
    assert len(warnings) == 1 and "[0, 1]" in warnings[0]


@pytest.mark.parametrize("transform", [lambda y: y, lambda y: (y > 7).astype(float)], ids=["volume", "counts_0_1"])
def test_abc_xyz_on_a_volume_does_not_warn(spark, caplog, transform):
    """Volumes, including very sparse counts that are only 0 or 1, do not warn."""
    assert _volume_warnings(spark, caplog, transform, group_col="auto") == []


def test_one_pool_does_not_warn_on_a_price(spark, caplog):
    """The warning is about ABC x XYZ pools only: the default (one pool) never warns."""
    assert _volume_warnings(spark, caplog, lambda y: y - 8.0) == []


def test_native_map_falls_back_to_the_bounds_row_by_row(spark_session):
    """An all-NULL y_quantiles column (pre-created, or left by an earlier quantile_map run) must not hide the bounds."""
    schema = "uid string, y_quantiles map<string,array<double>>, y_lo_80 array<double>, y_hi_80 array<double>"
    sdf = spark_session.createDataFrame([
        ("map", {"0.1": [0.5], "0.9": [4.0]}, [1.0], [3.0]),
        ("nulls", None, [1.0], [3.0]),
        ("nothing", None, None, None),
    ], schema)
    native = _calibrator(spark_session).native_scoring_map(sdf)
    got = {r["uid"]: {k: v for k, v in (r["native"] or {}).items() if v is not None}
           for r in sdf.select("uid", native.alias("native")).collect()}
    assert got == {"map": {"0.1": [0.5], "0.9": [4.0]}, "nulls": {"0.1": [1.0], "0.9": [3.0]}, "nothing": {}}


def _model_output(spark, model):
    """One calibration row and one metric row of a model, as calibrate_model_spark returns them."""
    schema = calibration_spark.output_schema("uid")
    cal = {"kind": "calibration", "model": model, "method": "conformal", "score": "signed", "coverage_target": "series",
           "uid": "s0", "pool_key": "__all__", "step": 1, "level": 80.0, "q_lo": -1.0, "q_hi": 1.0, "n_windows": 2,
           "shrinkage_weight": 0.5, "infinite_bound": False, "clip_lower": 0.0, "sigma": 1.0, "abc_class": "A",
           "xyz_class": "X", "sb_class": "smooth"}
    metric = {"kind": "metric", "model": model, "uid": "s0", "window_date": datetime(2024, 1, 1),
              "metric_name": "scaled_ae", "metric_value": 0.5}
    return spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in (cal, metric)], schema)


def _with_intervals(sdf):
    """Scoring rows with a quantile map at 80 and 95% (the default levels), unless they have one."""
    if "y_quantiles" in sdf.columns:
        return sdf
    full = F.create_map(*[x for k in ("0.025", "0.1", "0.9", "0.975") for x in (F.lit(k), F.array(F.lit(1.0)))])
    return sdf.withColumn("y_quantiles", full)


def _two_models(spark_session, monkeypatch, scoring=None, windows=None):
    """
    A calibrator of two models A and B whose calibration is stubbed (calibrate_model_spark returns one calibration row
    and one metric row each), as are their scoring rows (scoring(self, model), by default one row per model: their
    inputs are a full run_forecast). windows: backtest windows per model (default 3). The three output tables are
    real.
    """
    prefix = f"default.pi_bug3_{uuid.uuid4().hex[:8]}"
    runs = {"A": {"run_id": "run-a", "run_date": datetime(2024, 1, 2), "metric_name": "rmse"},
            "B": {"run_id": "run-b", "run_date": datetime(2024, 1, 2), "metric_name": "rmse"}}
    backtest = spark_session.createDataFrame([("s0", datetime(2024, 1, 1))],
                                             "uid string, backtest_window_start_date timestamp")
    monkeypatch.setattr(IntervalCalibrator, "latest_runs", lambda self: runs)
    monkeypatch.setattr(IntervalCalibrator, "backtest_rows", lambda self, model, run: backtest)
    monkeypatch.setattr(IntervalCalibrator, "calibration_features", lambda self, first_window, materializer: (
        backtest, 0.0))
    monkeypatch.setattr(calibration_spark, "calibrate_model_spark", lambda spark, rows, features, gid, model, pi,
                        clip_lower, materializer: (_model_output(spark, model), {
                            "method": "conformal", "w": (windows or {}).get(model, 3)}))
    if scoring is None:
        def scoring(self, model):
            return self.spark.createDataFrame([("s0", model)], "uid string, model string")
    monkeypatch.setattr(IntervalCalibrator, "scoring_intervals",
                        lambda self, model, run, cal, features, materializer: (_with_intervals(scoring(self, model)),
                                                                               None))
    conf = OmegaConf.create({
        "evaluation_output": "unused", "scoring_output": "unused", "train_data": None, "output_prefix": prefix,
        "group_id": "uid", "date_col": "ds", "target": "y", "freq": "D", "models": None, "run_ids": None,
        "prediction_intervals": resolve_prediction_intervals_conf({}),
    })
    return IntervalCalibrator(spark_session, conf, train_data=pd.DataFrame())


def _rows_by_model(spark_session, out):
    tables = {name: out["tables"][key] for name, key in (("calibration", "calibration"),
                                                          ("metrics", "interval_metrics"),
                                                          ("scoring", "scoring_intervals"))}
    return {name: sorted(r["model"] for r in spark_session.table(t).select("model").distinct().collect())
            for name, t in tables.items()}


def test_a_model_whose_write_fails_does_not_stop_the_others(spark_session, monkeypatch, caplog):
    """A failing write of one model is logged and recorded in its summary; the other model is still written."""
    calibrator = _two_models(spark_session, monkeypatch)
    real_write = IntervalCalibrator.write_interval_metrics

    def failing_write(self, rows, run):
        if run["run_id"] == "run-a":
            raise OSError("metrics table is locked")
        return real_write(self, rows, run)

    monkeypatch.setattr(IntervalCalibrator, "write_interval_metrics", failing_write)
    with caplog.at_level("ERROR"):
        out = calibrator.run()

    assert "metrics table is locked" in out["models"]["A"]["error"]
    assert "error" not in out["models"]["B"] and out["models"]["B"]["run_id"] == "run-b"
    assert "Calibration of A failed" in caplog.text
    written = spark_session.table(out["tables"]["interval_metrics"]).select("run_id").distinct().collect()
    assert [r["run_id"] for r in written] == ["run-b"]
    assert spark_session.table(out["tables"]["calibration"]).filter(F.col("model") == "B").count() == 1


def test_a_model_whose_scoring_fails_writes_none_of_its_tables(spark_session, monkeypatch, caplog):
    """
    The scoring rows of A fail when they are computed (in a Python worker, as a real failure would): A's calibration
    and metric rows are not written either, so that no calibration_date has calibration rows without scoring
    intervals. B is written in full.
    """
    def fail(batches):
        for _ in batches:
            raise RuntimeError("scoring_output is unreadable")
        yield from ()

    def scoring(self, model):
        rows = self.spark.createDataFrame([("s0", model)], "uid string, model string")
        return rows.mapInPandas(fail, rows.schema) if model == "A" else rows

    with caplog.at_level("ERROR"):
        out = _two_models(spark_session, monkeypatch, scoring).run()
    assert "scoring_output is unreadable" in out["models"]["A"]["error"]
    assert "error" not in out["models"]["B"] and out["models"]["B"]["scoring_rows"] == 1
    assert _rows_by_model(spark_session, out) == {"calibration": ["B"], "metrics": ["B"], "scoring": ["B"]}


def _intervals(spark, model, maps):
    """Scoring rows of a model, one per quantile map."""
    return spark.createDataFrame([(f"s{i}", model, m) for i, m in enumerate(maps)],
                                 "uid string, model string, y_quantiles map<string,array<double>>")


def test_a_model_whose_intervals_are_all_null_is_an_error(spark_session, monkeypatch, caplog):
    """
    Every scoring row of A got NULL intervals (as a CQR model scored without native quantiles): A is an error in the
    summary and none of its rows are written; B is written in full.
    """
    def scoring(self, model):
        return _intervals(self.spark, model, [None, None] if model == "A" else [
            {"0.025": [1.0], "0.1": [1.0], "0.9": [2.0], "0.975": [3.0]}])

    with caplog.at_level("ERROR"):
        out = _two_models(spark_session, monkeypatch, scoring).run()
    a = out["models"]["A"]
    assert "every one of its 2 scoring rows got NULL intervals" in a["error"] and a["null_interval_rows"] == 2
    assert "error" not in out["models"]["B"] and out["models"]["B"]["null_interval_rows"] == 0
    assert _rows_by_model(spark_session, out) == {"calibration": ["B"], "metrics": ["B"], "scoring": ["B"]}


def test_null_intervals_of_some_rows_are_counted_and_logged(spark_session, monkeypatch, caplog):
    """One row NULL at every level and one at 95% only (a model whose native range is 10-90%): counted, logged, and
    the model is written."""
    full = {"0.025": [1.0], "0.1": [1.0], "0.9": [2.0], "0.975": [3.0]}

    def scoring(self, model):
        return _intervals(self.spark, model, [full, None, {"0.1": [1.0], "0.9": [2.0]}] if model == "A" else [full])

    with caplog.at_level("WARNING"):
        out = _two_models(spark_session, monkeypatch, scoring).run()
    a = out["models"]["A"]
    assert "error" not in a and a["null_interval_rows"] == 1 and a["scoring_rows"] == 3
    assert "A: 1 of 3 scoring rows got NULL intervals at every level, and 1 at some levels only" in caplog.text
    assert _rows_by_model(spark_session, out)["scoring"] == ["A", "B"]


def test_a_model_without_forecasts_in_scoring_output_is_an_error(spark_session, monkeypatch, caplog):
    """
    A's backtest is calibrated, but scoring_output has no forecasts of its run (its scoring failed in run_forecast):
    A is an error in the summary, so that a notebook's check of the errors fails, and none of its rows are written.
    """
    def scoring(self, model):
        rows = self.spark.createDataFrame([("s0", model)], "uid string, model string")
        return rows.filter(F.col("model") != "A")

    with caplog.at_level("ERROR"):
        out = _two_models(spark_session, monkeypatch, scoring).run()
    a = out["models"]["A"]
    assert a["scoring_rows"] == 0 and "no forecasts of run run-a" in a["error"]
    assert "its scoring failed or did not run" in caplog.text
    assert "error" not in out["models"]["B"] and out["models"]["B"]["scoring_rows"] == 1
    assert _rows_by_model(spark_session, out) == {"calibration": ["B"], "metrics": ["B"], "scoring": ["B"]}


def test_latest_runs_takes_the_metric_of_the_latest_append_of_a_run(spark_session):
    """
    run-a was first written with mape, then re-run under the same run_id with rmse only: its metric_name must be rmse,
    from its latest append. min(metric_name) over the whole run gave mape, which matches no row at the latest run_date,
    so the model had no series to calibrate. run-b, older, is not chosen; run_ids picks it.
    """
    view = f"pi_runs_{uuid.uuid4().hex[:8]}"
    rows = [("A", "run-a", datetime(2024, 1, 1), "mape"), ("A", "run-a", datetime(2024, 2, 1), "rmse"),
            ("A", "run-b", datetime(2023, 12, 1), "rmse"), ("B", "run-c", datetime(2024, 1, 5), "smape"),
            ("B", "run-c", datetime(2024, 1, 5), "rmse")]
    spark_session.createDataFrame(rows, "model string, run_id string, run_date timestamp, metric_name string") \
        .createOrReplaceTempView(view)

    def runs(run_ids=None):
        pi = resolve_prediction_intervals_conf({})
        conf = OmegaConf.create({"evaluation_output": view, "models": None, "run_ids": run_ids,
                                 "prediction_intervals": pi})
        return IntervalCalibrator(spark_session, conf, train_data=pd.DataFrame()).latest_runs()

    try:
        got = runs()
        assert got["A"] == {"run_id": "run-a", "run_date": datetime(2024, 2, 1), "metric_name": "rmse"}
        assert got["B"]["metric_name"] == "rmse"  # one append with two metrics: the first by name
        assert runs({"A": "run-b"})["A"] == {"run_id": "run-b", "run_date": datetime(2023, 12, 1), "metric_name": "rmse"}
    finally:
        spark_session.catalog.dropTempView(view)


def test_a_single_backtest_window_warns_that_no_interval_metrics_are_written(spark_session, monkeypatch, caplog):
    with caplog.at_level("WARNING"):
        out = _two_models(spark_session, monkeypatch, windows={"A": 1}).run()
    assert (out["models"]["A"]["windows"], out["models"]["B"]["windows"]) == (1, 3)
    warnings = [r.getMessage() for r in caplog.records if "leave-one-window-out metrics" in r.getMessage()]
    assert len(warnings) == 1 and warnings[0].startswith("A: 1 backtest window")

@pytest.fixture
def configured(monkeypatch):
    """calibrate_intervals up to the calibration: returns the resolved prediction_intervals block, no Spark work."""
    seen = {}

    def run(self):
        seen["pi"] = self.settings.prediction_intervals
        return {}

    monkeypatch.setattr(IntervalCalibrator, "run", run)

    def resolve(**kwargs):
        calibrate_intervals(None, train_data=None, evaluation_output=f"{PREFIX}_evaluation_output",
                            scoring_output=f"{PREFIX}_scoring_output", **{"freq": "D", **kwargs})
        return seen["pi"]

    return resolve


def test_settings_are_the_prediction_intervals_block(configured):
    pi = configured(settings={"method": "cqr", "output_format": "lo_hi", "method_by_model": {NO_NATIVE: "conformal"},
                              "cqr_pool": "series", "coverage": {"shrinkage_kappa": 20}})
    assert (pi.method, pi.output_format, pi.cqr_pool) == ("cqr", "lo_hi", "series")
    assert pi.method_by_model[NO_NATIVE] == "conformal"
    assert pi.coverage.shrinkage_kappa == 20 and "enabled" not in pi


def test_levels_and_quantiles_in_settings(configured):
    assert configured(settings={"levels": [90]}).levels == [90]
    pi = configured(settings={"quantiles": [0.1, 0.5, 0.9]})
    assert pi.levels is None and pi.quantiles == [0.1, 0.5, 0.9]


def test_pool_and_group_col_are_mapped_to_the_block(configured):
    pi = configured(settings={"pool": "group", "group_col": "auto"})
    assert pi.cqr_pool == "group" and pi.coverage.group_col == "auto"
    assert configured(settings={"pool": "marginal"}).cqr_pool == "marginal"


def test_the_calibrator_does_not_change_the_settings_it_is_given(configured):
    settings = {"pool": "group", "group_col": "auto", "coverage": {"shrinkage_kappa": 5}}
    configured(settings=settings)
    assert settings == {"pool": "group", "group_col": "auto", "coverage": {"shrinkage_kappa": 5}}


def test_use_case_calibrates_only_the_rows_of_that_use_case(spark_session, monkeypatch):
    """Two use cases in one evaluation_output and scoring_output: use_case picks the rows (and the run) of one."""
    uid = uuid.uuid4().hex[:8]
    ev_view, sc_view = f"pi_uc_ev_{uid}", f"pi_uc_sc_{uid}"
    ev_schema = ("model string, run_id string, run_date timestamp, metric_name string, unique_id string, "
                 "backtest_window_start_date timestamp, forecast array<double>, actual array<double>, use_case string")
    ds = datetime(2024, 1, 1)
    ev = [("M", "run-a", datetime(2024, 1, 2), "rmse", f"s{i}", ds, [1.0], [1.0], "A") for i in range(2)]
    ev += [("M", "run-b", datetime(2024, 2, 2), "rmse", f"s{i}", ds, [1.0], [1.0], "B") for i in range(3)]
    sc_schema = "unique_id string, ds timestamp, y double, model string, run_id string, run_date timestamp, use_case string"
    sc = [("s0", ds, 1.0, "M", "run-a", datetime(2024, 1, 2), "A") for _ in range(2)]
    sc += [("s0", ds, 1.0, "M", "run-b", datetime(2024, 2, 2), "B") for _ in range(3)]
    spark_session.createDataFrame(ev, ev_schema).createOrReplaceTempView(ev_view)
    spark_session.createDataFrame(sc, sc_schema).createOrReplaceTempView(sc_view)
    seen = []

    def record(self, model, run, backtest, features, clip_lower, materializer):
        seen.append((model, run["run_id"], backtest.count()))
        return {"run_id": run["run_id"], "methods": {}}

    monkeypatch.setattr(IntervalCalibrator, "calibration_features", lambda self, first_window, materializer: (None, 0.0))
    monkeypatch.setattr(IntervalCalibrator, "calibrate_one", record)
    kwargs = dict(train_data=pd.DataFrame(), evaluation_output=ev_view, scoring_output=sc_view,
                  output_prefix=f"default.pi_uc_{uid}")
    try:
        calibrate_intervals(spark_session, freq="D", use_case="A", **kwargs)
        assert seen == [("M", "run-a", 2)]
        seen.clear()
        # No use_case: the latest run of the table, of either use case.
        calibrate_intervals(spark_session, freq="D", **kwargs)
        assert seen == [("M", "run-b", 3)]

        conf = OmegaConf.create({"evaluation_output": ev_view, "scoring_output": sc_view, "group_id": "unique_id",
                                 "date_col": "ds", "target": "y", "use_case": "A",
                                 "prediction_intervals": resolve_prediction_intervals_conf({})})
        run_a = {"run_id": "run-a", "run_date": datetime(2024, 1, 2)}
        assert IntervalCalibrator(spark_session, conf, train_data=pd.DataFrame()).scoring_rows("M", run_a).count() == 2
        conf.use_case = "B"
        assert IntervalCalibrator(spark_session, conf, train_data=pd.DataFrame()).scoring_rows("M", run_a).count() == 0
    finally:
        spark_session.catalog.dropTempView(ev_view)
        spark_session.catalog.dropTempView(sc_view)


def test_unsupported_freq_raises_before_any_work(configured):
    with pytest.raises(ConfigurationError, match="freq must be one of H, D, W, M"):
        configured(freq="Q")


def test_errors_name_the_settings_argument(configured):
    """Users pass the calibration block as settings=, so the error messages name it settings."""
    with pytest.raises(ConfigurationError, match=r"^settings\.coverage\.target must be one of"):
        configured(settings={"coverage": {"target": "store"}})
    with pytest.raises(ConfigurationError, match=r"^Unknown key\(s\) in settings: levls"):
        configured(settings={"levls": [80]})


def test_freq_is_required():
    """freq sets the season length of each series' scale: there is no default to fall back on silently."""
    with pytest.raises(TypeError, match="freq"):
        calibrate_intervals(None, train_data=None, evaluation_output=f"{PREFIX}_evaluation_output",
                            scoring_output=f"{PREFIX}_scoring_output")


def test_calibration_options_are_settings_not_keyword_arguments(configured):
    """Calibration settings are not keyword arguments: the former ones (levels=, pool=, ...) are rejected."""
    with pytest.raises(TypeError):
        configured(levels=[80])


def test_fallback_corrections_by_hand(spark_session):
    """
    The fallback corrections of series without calibration, on 4 series (even medians: the mean of the middle two)
    and two levels: per level and step, the median q_lo and q_hi over the series; per level, the median sigma and the
    most frequent method and score. Ties at 80 (2 cqr, 2 conformal; 2 signed, 2 signed_normalized) go to the smallest
    value; at 95 the mode is the majority (3 cqr), not the first series' method.
    """
    rng = np.random.default_rng(5)
    methods = {80.0: ["cqr", "conformal", "cqr", "conformal"], 95.0: ["cqr", "cqr", "conformal", "cqr"]}
    scores = {80.0: ["signed", "signed_normalized", "signed_normalized", "signed"], 95.0: ["signed"] * 4}
    rows = []
    for i in range(4):
        sigma = float(rng.uniform(0.5, 3.0))
        for level in (80.0, 95.0):
            for step in (1, 2, 3):
                rows.append({"uid": f"s{i}", "level": level, "step": step, "sigma": sigma,
                             "q_lo": float(-rng.uniform(0.5, 2.0)), "q_hi": float(rng.uniform(0.5, 2.0)),
                             "method": methods[level][i], "score": scores[level][i]})
    pdf = pd.DataFrame(rows)
    got = _calibrator(spark_session).fallback_corrections(spark_session.createDataFrame(pdf))
    assert set(got) == {80.0, 95.0}
    for lv in (80.0, 95.0):
        at = pdf[pdf["level"] == lv]
        for side in ("q_lo", "q_hi"):
            middle = [np.sort(at.loc[at["step"] == step, side].to_numpy())[1:3].mean() for step in (1, 2, 3)]
            np.testing.assert_allclose(got[lv][side], middle, rtol=0, atol=1e-12)
        assert got[lv]["sigma"] == pytest.approx(np.sort(at.drop_duplicates("uid")["sigma"])[1:3].mean(), abs=1e-12)
    assert (got[80.0]["method"], got[80.0]["score"]) == ("conformal", "signed")
    assert (got[95.0]["method"], got[95.0]["score"]) == ("cqr", "signed")


def _split_output(spark, model, level, native):
    """The metric rows of one level's calibration block: scaled_ae, msis and, with native, native_msis."""
    schema = calibration_spark.output_schema("uid")
    values = {80: (2.0, 3.0), 95: (4.0, 5.0)}[int(level)]
    rows = [("scaled_ae", 0.5), (f"msis_{level:g}", values[0])] + ([(f"native_msis_{level:g}", values[1])]
                                                                  if native else [])
    cal = {"kind": "calibration", "model": model, "method": "conformal", "score": "signed", "coverage_target": "series",
           "uid": "s0", "pool_key": "__all__", "step": 1, "level": float(level), "q_lo": -1.0, "q_hi": 1.0,
           "n_windows": 2, "shrinkage_weight": 0.5, "infinite_bound": False, "clip_lower": 0.0, "sigma": 1.0}
    metrics = [{"kind": "metric", "model": model, "uid": "s0", "window_date": datetime(2024, 1, 1), "metric_name": m,
                "metric_value": v} for m, v in rows]
    return spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in [cal] + metrics], schema)


@pytest.mark.parametrize("native_levels", [(80, 95), (80,)])
def test_a_split_model_keeps_native_wis_when_every_level_has_a_native_msis(spark_session, monkeypatch, caplog,
                                                                         native_levels):
    """
    A's levels are calibrated in two blocks (80 and 95): wis is rebuilt over both levels from scaled_ae and the msis
    rows, and native_wis from the native_msis rows when every level has one. Otherwise it is left out, logged.
    wis = (0.5 x 0.5 + 0.1 x 2 + 0.025 x 4) / 2.5 = 0.22; native_wis = (0.25 + 0.1 x 3 + 0.025 x 5) / 2.5 = 0.27.
    """
    calibrator = _two_models(spark_session, monkeypatch)
    monkeypatch.setattr(IntervalCalibrator, "level_blocks", lambda self, model, backtest: [
        (OmegaConf.merge(self.pi, {"levels": [lv]}), backtest) for lv in (80, 95)])
    monkeypatch.setattr(calibration_spark, "calibrate_model_spark", lambda spark, rows, features, gid, model, pi,
                        clip_lower, materializer: (_split_output(spark, model, pi.levels[0],
                                                                 pi.levels[0] in native_levels),
                                               {"method": "conformal", "w": 3}))
    with caplog.at_level("INFO"):
        out = calibrator.run()
    metrics = spark_session.table(out["tables"]["interval_metrics"]).filter(F.col("model") == "A").toPandas()
    values = metrics.set_index("metric_name")["metric_value"]
    assert values["wis"] == pytest.approx(0.22)
    if len(native_levels) == 2:
        assert values["native_wis"] == pytest.approx(0.27)
    else:
        assert "native_wis" not in values.index
        assert "A: no native_wis, as its native bands do not cover levels [95]" in caplog.text


def test_combined_native_wis_needs_every_level(spark_session):
    """native_wis from native_msis rows: a series without one of the levels gets no row."""
    pi = resolve_prediction_intervals_conf({"levels": [80, 95]})
    cal = IntervalCalibrator(spark_session, OmegaConf.create({"group_id": "uid", "prediction_intervals": pi}),
                             train_data=pd.DataFrame())
    date = datetime(2024, 1, 1)
    rows = [("a", date, "m", "scaled_ae", 0.5), ("a", date, "m", "native_msis_80", 3.0),
            ("a", date, "m", "native_msis_95", 5.0), ("b", date, "m", "scaled_ae", 0.5),
            ("b", date, "m", "native_msis_80", 3.0)]
    sdf = spark_session.createDataFrame(rows, "uid string, window_date timestamp, model string, metric_name string, "
                                              "metric_value double")
    got = cal.combined_wis(sdf, native=True).toPandas()
    assert list(got["uid"]) == ["a"] and list(got["metric_name"]) == ["native_wis"]
    assert got["metric_value"].iloc[0] == pytest.approx(0.27)


def test_combined_wis_over_several_passes_is_wis_from_metrics(spark_session):
    """wis of several calibration passes (Spark) is the numpy wis_from_metrics on the same metrics."""
    from mmf_sa.intervals.conformal import wis_from_metrics
    levels, n = [80, 95], 4
    rng = np.random.default_rng(6)
    scaled = rng.uniform(0, 1, n)
    msis = {lv: rng.uniform(0, 3, n) for lv in levels}
    date = datetime(2024, 1, 1)
    rows = [(f"s{i}", date, "model", "scaled_ae", float(scaled[i])) for i in range(n)]
    rows += [(f"s{i}", date, "model", f"msis_{lv}", float(msis[lv][i])) for i in range(n) for lv in levels]
    sdf = spark_session.createDataFrame(rows, "uid string, window_date timestamp, model string, metric_name string, "
                                              "metric_value double")
    pi = resolve_prediction_intervals_conf({"levels": levels})
    cal = IntervalCalibrator(spark_session, OmegaConf.create({"group_id": "uid", "prediction_intervals": pi}),
                             train_data=pd.DataFrame())
    got = cal.combined_wis(sdf).toPandas().sort_values("uid")
    want = wis_from_metrics(scaled.reshape(n, 1), {lv: msis[lv].reshape(n, 1) for lv in levels}, levels).ravel()
    assert got["metric_name"].eq("wis").all()
    np.testing.assert_allclose(got["metric_value"].to_numpy(), want, rtol=0, atol=1e-12)

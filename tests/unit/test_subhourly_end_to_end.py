"""End-to-end run_forecast at the sub-hourly frequencies, on a local Spark session.

Small synthetic panels with a daily (15min, 5min) or hourly (1min) season:
- 15min: 3 series x 14 days, prediction_length=8, backtest_length=96, stride=8
- 5min:  3 series x 7 days,  prediction_length=12, backtest_length=288, stride=12
- 1min:  3 series x 2 days,  prediction_length=15, backtest_length=120, stride=15

Each runs the statsforecast baselines and AutoETS (AutoTheta too at 15min), then checks that evaluation_output and
scoring_output hold every series and model, with backtest windows and forecast dates spaced at the frequency. The
15min run is also calibrated with calibrate_intervals, with freq given as the alias "15T".

Dates avoid daylight-saving changes: the local test session converts timestamps in the machine's time zone, where
Databricks runs in UTC (see the README).
"""
import os

import mlflow
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from mmf_sa import calibrate_intervals, run_forecast

BASELINES = ["StatsForecastBaselineNaive", "StatsForecastBaselineSeasonalNaive", "StatsForecastBaselineWindowAverage"]

CASES = {
    # freq: (days of history, season in steps, prediction_length, backtest_length, stride, extra models)
    "15min": (14, 96, 8, 96, 8, ["StatsForecastAutoETS", "StatsForecastAutoTheta"]),
    "5min": (7, 288, 12, 288, 12, ["StatsForecastAutoETS"]),
    "1min": (2, 60, 15, 120, 15, ["StatsForecastAutoETS"]),
}


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    try:
        spark_session.createDataFrame(pd.DataFrame({"a": [1]})).groupBy("a").applyInPandas(
            lambda p: p, "a long").collect()
    except Exception as err:  # PySpark 3.4 workers cannot start on Python 3.12
        pytest.skip(f"Spark Python workers unavailable: {type(err).__name__}")
    return spark_session


@pytest.fixture(scope="module")
def tmp(tmp_path_factory, spark, request):
    path = tmp_path_factory.mktemp("subhourly_e2e")
    # An earlier test can leave the working directory deleted (fixtures.temp_dir removes the directory it changed
    # into), and some imports (transformers, through torchmetrics) resolve relative paths against it.
    os.chdir(path)
    mlflow.set_tracking_uri(f"sqlite:///{path}/mlruns.db")
    yield path
    os.chdir(request.config.rootpath)


def _panel(freq, days, season, n_series=3, seed=0):
    step = pd.Timedelta(freq)
    n = int(pd.Timedelta(days=days) / step)
    dates = pd.date_range("2025-01-06 00:00", periods=n, freq=freq)
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pd.concat([
        pd.DataFrame({
            "unique_id": f"s{i}", "ds": dates,
            "y": 50 + 10 * i + 8 * np.sin(2 * np.pi * t / season) + rng.normal(0, 1, n),
        }) for i in range(n_series)
    ], ignore_index=True)


def _run(spark, tmp, freq):
    days, season, h, backtest_length, stride, extra = CASES[freq]
    prefix = f"sub_{freq}"
    train = _panel(freq, days, season)
    spark.createDataFrame(train).createOrReplaceTempView(f"{prefix}_train")
    kwargs = dict(
        train_data=f"{prefix}_train", scoring_data=f"{prefix}_train", scoring_output=f"default.{prefix}_scoring",
        evaluation_output=f"default.{prefix}_eval", group_id="unique_id", date_col="ds", target="y", freq=freq,
        prediction_length=h, backtest_length=backtest_length, stride=stride, train_predict_ratio=1,
        data_quality_check=True, active_models=BASELINES + extra, experiment_path=f"{tmp}/{prefix}",
        use_case_name=prefix,
    )
    run_id = run_forecast(spark=spark, **kwargs)
    return train, kwargs, run_id


class _Runs(dict):
    """The run of each frequency, made on first use, so that one frequency's failure does not hide the others."""

    def __init__(self, spark, tmp):
        super().__init__()
        self.spark, self.tmp = spark, tmp

    def __missing__(self, freq):
        self[freq] = _run(self.spark, self.tmp, freq)
        return self[freq]


@pytest.fixture(scope="module")
def runs(spark, tmp):
    return _Runs(spark, tmp)


EVAL_COLS = ["model", "unique_id", "backtest_window_start_date", "forecast", "actual", "metric_value"]
SCORE_COLS = ["model", "unique_id", "ds", "y"]


def _rows(spark, table, run_id, cols):
    """The rows of one run, without model_pickle: a fitted model per series and window is large at these lengths."""
    return spark.table(table).filter(F.col("run_id") == run_id).select(*cols).toPandas()


@pytest.mark.parametrize("freq", list(CASES))
def test_evaluation_windows_are_spaced_at_the_frequency(spark, runs, freq):
    train, kwargs, run_id = runs[freq]
    _, _, h, backtest_length, stride, extra = CASES[freq]
    step = pd.Timedelta(freq)
    ev = _rows(spark, kwargs["evaluation_output"], run_id, EVAL_COLS)
    assert set(ev["model"]) == set(BASELINES + extra)
    n_windows = (backtest_length - h) // stride + 1
    for model, rows in ev.groupby("model"):
        assert rows["unique_id"].nunique() == 3, model
        for _, series in rows.groupby("unique_id"):
            starts = pd.to_datetime(series["backtest_window_start_date"]).drop_duplicates().sort_values()
            assert len(starts) == n_windows, model
            assert (starts.diff().dropna() == stride * step).all(), model
            assert (starts == starts.dt.floor(freq)).all(), model
            # The first window starts backtest_length steps before the end of the history, after its last step.
            assert starts.iloc[0] == train["ds"].max() - (backtest_length - 1) * step, model
        assert all(len(f) == h for f in rows["forecast"]), model
        assert all(len(a) == h for a in rows["actual"]), model
        assert np.isfinite(rows["metric_value"].astype(float)).all(), model


@pytest.mark.parametrize("freq", list(CASES))
def test_forecast_dates_are_spaced_at_the_frequency(spark, runs, freq):
    train, kwargs, run_id = runs[freq]
    _, _, h, _, _, extra = CASES[freq]
    step = pd.Timedelta(freq)
    score = _rows(spark, kwargs["scoring_output"], run_id, SCORE_COLS)
    assert set(score["model"]) == set(BASELINES + extra) and len(score) == 3 * len(BASELINES + extra)
    expected = pd.date_range(train["ds"].max() + step, periods=h, freq=freq)
    for _, row in score.iterrows():
        dates = pd.DatetimeIndex(row["ds"])
        assert dates.equals(expected), (row["model"], dates)
        assert len(row["y"]) == h and np.isfinite(np.asarray(row["y"], dtype=float)).all()


def test_seasonal_naive_repeats_the_last_day_at_15min(spark, runs):
    """The seasonal baseline uses the 15min default season of 96 steps (a day), not models_conf.yaml's 7."""
    train, kwargs, run_id = runs["15min"]
    score = _rows(spark, kwargs["scoring_output"], run_id, SCORE_COLS)
    row = score[(score["model"] == "StatsForecastBaselineSeasonalNaive") & (score["unique_id"] == "s0")].iloc[0]
    history = train[train["unique_id"] == "s0"]["y"].to_numpy()
    np.testing.assert_allclose(row["y"], history[-96:-96 + 8])


def test_calibrate_intervals_at_15min(spark, runs):
    train, kwargs, run_id = runs["15min"]
    prefix = "default.sub_15min_cal"
    out = calibrate_intervals(spark, train_data=kwargs["train_data"], evaluation_output=kwargs["evaluation_output"],
                              scoring_output=kwargs["scoring_output"], freq="15T", output_prefix=prefix,
                              models=["StatsForecastBaselineNaive", "StatsForecastAutoETS"],
                              settings={"levels": [80], "output_format": "lo_hi"})
    assert all("error" not in summary for summary in out["models"].values()), out["models"]
    intervals = spark.table(f"{prefix}_scoring_output_intervals").select("model", "y_lo_80", "y_hi_80").toPandas()
    assert set(intervals["model"]) == {"StatsForecastBaselineNaive", "StatsForecastAutoETS"}
    for _, row in intervals.iterrows():
        lo, hi = np.asarray(row["y_lo_80"], dtype=float), np.asarray(row["y_hi_80"], dtype=float)
        assert len(lo) == 8 and (lo <= hi).all()

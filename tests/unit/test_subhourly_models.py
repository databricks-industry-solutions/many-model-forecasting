"""run_forecast at 15min and 1min with one model of the other families, on a local Spark session: sktime (Prophet),
MLForecast (LightGBM), NeuralForecast (NHITS, a few training steps), Chronos-Bolt and Chronos-2 (on the driver, as on
serverless).

The 1min panel has 3 days (4,320 steps per series), more than Chronos-Bolt's context of 2,048 steps: the history is
truncated to the model's context rather than failing. Each test checks that the forecasts of every series are dated
at the frequency. Skipped when a library, or the Chronos-Bolt weights (Hugging Face cache), are not available.
"""
import mlflow
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from mmf_sa import run_forecast

CASES = {
    # freq: (days of history, season in steps, prediction_length, backtest_length, stride)
    "15min": (14, 96, 8, 96, 32),
    "1min": (3, 60, 15, 120, 60),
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
def tmp(tmp_path_factory, spark):
    path = tmp_path_factory.mktemp("subhourly_models")
    mlflow.set_tracking_uri(f"sqlite:///{path}/mlruns.db")
    return path


def _panel(freq, days, season, n_series=3, seed=0):
    n = int(pd.Timedelta(days=days) / pd.Timedelta(freq))
    dates = pd.date_range("2025-01-06 00:00", periods=n, freq=freq)
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pd.concat([
        pd.DataFrame({"unique_id": f"s{i}", "ds": dates,
                      "y": 50 + 10 * i + 8 * np.sin(2 * np.pi * t / season) + rng.normal(0, 1, n)})
        for i in range(n_series)
    ], ignore_index=True)


def _forecast(spark, tmp, freq, model, conf=None, **kwargs):
    days, season, h, backtest_length, stride = CASES[freq]
    prefix = f"subm_{model}_{freq}".lower()
    train = _panel(freq, days, season)
    spark.createDataFrame(train).createOrReplaceTempView(f"{prefix}_train")
    run_id = run_forecast(
        spark=spark, conf=conf, train_data=f"{prefix}_train", scoring_data=f"{prefix}_train",
        scoring_output=f"default.{prefix}_scoring", evaluation_output=f"default.{prefix}_eval",
        group_id="unique_id", date_col="ds", target="y", freq=freq, prediction_length=h,
        backtest_length=backtest_length, stride=stride, train_predict_ratio=1, active_models=[model],
        experiment_path=f"{tmp}/{prefix}", use_case_name=prefix, register_models=False, **kwargs,
    )
    ev = (spark.table(f"default.{prefix}_eval").filter(F.col("run_id") == run_id)
          .select("model", "unique_id", "backtest_window_start_date", "forecast", "metric_value").toPandas())
    score = (spark.table(f"default.{prefix}_scoring").filter(F.col("run_id") == run_id)
             .select("model", "unique_id", "ds", "y").toPandas())
    return train, ev, score


def _check(freq, train, ev, score, model):
    _, season, h, backtest_length, stride = CASES[freq]
    step = pd.Timedelta(freq)
    assert len(ev) and set(ev["model"]) == {model} and ev["unique_id"].nunique() == 3
    starts = pd.to_datetime(ev["backtest_window_start_date"]).drop_duplicates().sort_values()
    assert len(starts) == (backtest_length - h) // stride + 1
    assert (starts.diff().dropna() == stride * step).all()
    assert all(len(f) == h for f in ev["forecast"])
    assert np.isfinite(ev["metric_value"].astype(float)).all()
    assert len(score) == 3 and set(score["model"]) == {model}
    expected = pd.date_range(train["ds"].max() + step, periods=h, freq=freq)
    for _, row in score.iterrows():
        assert pd.DatetimeIndex(row["ds"]).equals(expected)
        assert np.isfinite(np.asarray(row["y"], dtype=float)).all()


@pytest.mark.parametrize("freq", list(CASES))
def test_mlforecast_lightgbm(spark, tmp, freq):
    pytest.importorskip("mlforecast")
    pytest.importorskip("lightgbm")
    conf = {"models": {"MLForecastLGBM": {"model_params": {"n_estimators": 50}}}}
    _check(freq, *_forecast(spark, tmp, freq, "MLForecastLGBM", conf=conf), "MLForecastLGBM")


@pytest.mark.parametrize("freq", list(CASES))
def test_neuralforecast_nhits(spark, tmp, freq):
    pytest.importorskip("neuralforecast")
    conf = {"models": {"NeuralForecastNHITS": {"max_steps": 5}}}
    _check(freq, *_forecast(spark, tmp, freq, "NeuralForecastNHITS", conf=conf), "NeuralForecastNHITS")


@pytest.mark.parametrize("freq", list(CASES))
def test_sktime_prophet(spark, tmp, freq):
    pytest.importorskip("prophet")
    _check(freq, *_forecast(spark, tmp, freq, "SKTimeProphet"), "SKTimeProphet")


def _skip_without_weights(repo):
    pytest.importorskip("chronos")
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(repo, "config.json"), str):
        pytest.skip(f"{repo} is not in the Hugging Face cache")


@pytest.mark.parametrize("freq", list(CASES))
def test_chronos_bolt(spark, tmp, freq):
    _skip_without_weights("amazon/chronos-bolt-small")
    _check(freq, *_forecast(spark, tmp, freq, "ChronosBoltSmall", serverless=True), "ChronosBoltSmall")


def test_chronos_2_at_15min(spark, tmp):
    _skip_without_weights("amazon/chronos-2")
    _check("15min", *_forecast(spark, tmp, "15min", "Chronos2", serverless=True), "Chronos2")

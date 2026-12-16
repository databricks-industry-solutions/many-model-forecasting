"""The loss MLForecastAutoLGBM tunes on (AutoMLForecast.fit(loss=...)).

Tests cover:
- the tuning loss defaults to the run's metric, and the model's `loss` key overrides it
- an unsupported loss or metric raises UnsupportedMetricError naming the key the user set
- the loss averages the per-series metric over the series of a cross-validation window
- mape equals the backtest's metric_function("mape") (sktime), zero actuals included, and ranks
  forecasts the same way
- smape equals mlforecast's default tuning loss, zero actuals and forecasts included
- fit() scores the Optuna trials with the configured loss, and mape tuning completes on a
  validation window of zeros
"""
import numpy as np
import optuna
import pandas as pd
import pytest
from omegaconf import OmegaConf
from utilsforecast.losses import smape

from mmf_sa.exceptions import UnsupportedMetricError
from mmf_sa.models.abstract_model import metric_function
from mmf_sa.models.mlforecast import MLForecastPipeline
from mmf_sa.models.mlforecast.MLForecastPipeline import MLForecastAutoLGBM, _resolve_tuning_loss

H = 7


@pytest.fixture(scope="module", autouse=True)
def spark_session():
    # Overrides the autouse Spark session from conftest; these tests never use Spark.
    yield None


def _params(**overrides):
    return OmegaConf.create({
        "group_id": "store", "date_col": "day", "target": "sales", "freq": "D",
        "prediction_length": H, "metric": "mae",
        "num_samples": 2, "num_windows": 1, "num_threads": 1,
        "model_hp_space": {"n_estimators": [10, 20]},
        "feature_space": {"lags": [[1, 7]]},
        **overrides,
    })


def _train_df(n_series=3, n_days=60):
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    return pd.concat(
        pd.DataFrame({"store": f"s{i}", "day": days, "sales": rng.poisson(3 + i, n_days).astype(float)})
        for i in range(n_series)
    )


def _frame(series):
    """A cross-validation window from {series id: (actuals, forecasts)}."""
    return pd.concat([
        pd.DataFrame({
            "unique_id": uid,
            "ds": pd.date_range("2024-01-01", periods=len(y), freq="D"),
            "y": np.asarray(y, dtype=np.float64),
            "model": np.asarray(m, dtype=np.float64),
        })
        for uid, (y, m) in series.items()
    ], ignore_index=True)


def _backtest_loss(df, metric_name):
    """The backtest's metric (metric_function, sktime) per series, averaged over the series."""
    metric = metric_function(metric_name)
    return np.mean([
        metric(g["y"].to_numpy(dtype=np.float64), g["model"].to_numpy(dtype=np.float64))
        for _, g in df.groupby("unique_id")
    ])


def _mlforecast_default_loss(df):
    """The loss AutoMLForecast.fit uses when none is passed (mlforecast 1.0.31, auto.py)."""
    return smape(df, models=["model"], id_col="unique_id", target_col="y")["model"].mean()


def _window():
    """One cross-validation window as AutoMLForecast passes it to the loss: series a and b, two days each."""
    return pd.DataFrame({
        "unique_id": ["a", "a", "b", "b"],
        "ds": pd.to_datetime(["2024-01-01", "2024-01-02"] * 2),
        "y": [1.0, 3.0, 0.0, 4.0],
        "model": [2.0, 1.0, 0.0, 0.0],
    })


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "mape", "smape"])
def test_tuning_loss_defaults_to_run_metric(metric):
    assert MLForecastAutoLGBM(_params(metric=metric)).tuning_loss == metric


def test_loss_key_overrides_run_metric():
    assert MLForecastAutoLGBM(_params(metric="smape", loss="mae")).tuning_loss == "mae"


def test_unsupported_loss_raises_naming_loss():
    with pytest.raises(UnsupportedMetricError, match="^loss 'wape'"):
        MLForecastAutoLGBM(_params(metric="mae", loss="wape"))


def test_unsupported_metric_raises_naming_metric():
    # No loss set, so the name came from the run's metric.
    with pytest.raises(UnsupportedMetricError, match="^metric 'wape'"):
        MLForecastAutoLGBM(_params(metric="wape"))


@pytest.mark.parametrize("name, expected", [
    ("mae", (1.5 + 2.0) / 2),                    # a: (1 + 2) / 2, b: (0 + 4) / 2
    ("mse", (2.5 + 8.0) / 2),                    # a: (1 + 4) / 2, b: (0 + 16) / 2
    ("rmse", (np.sqrt(2.5) + np.sqrt(8.0)) / 2),
])
def test_loss_averages_per_series_metric(name, expected):
    assert _resolve_tuning_loss(name, "loss")(_window(), train_df=None) == pytest.approx(expected)


MAPE_WINDOWS = {
    "all positive": {"a": ([1, 3], [2, 1]), "b": ([2, 4], [2, 5])},
    "zeros and positives": {"a": ([0, 3, 5], [0, 3, 4]), "b": ([2, 0, 4], [1, 0.5, 4])},
    "zero actual, zero forecast": {"a": ([0, 4], [0, 2])},
    "zero actual, non-zero forecast": {"a": ([0, 4], [1, 2])},
    "zero series beside a positive one": {"a": ([0, 0], [1, 0]), "b": ([2, 4], [3, 4])},
    "window of zeros": {"a": ([0, 0], [1, 0.5]), "b": ([0, 0], [0, 2])},
}


@pytest.mark.parametrize("series", MAPE_WINDOWS.values(), ids=MAPE_WINDOWS.keys())
def test_mape_matches_backtest_metric(series):
    df = _frame(series)
    loss = _resolve_tuning_loss("mape", "metric")(df, train_df=None)
    assert np.isfinite(loss)
    assert loss == pytest.approx(_backtest_loss(df, "mape"))


def test_mape_ranks_forecasts_like_the_backtest():
    # Actuals [0, 10]: A forecasts 5 for the zero, B is 2 under the 10.
    a = _frame({"s": ([0, 10], [5, 10])})
    b = _frame({"s": ([0, 10], [0, 8])})
    loss = _resolve_tuning_loss("mape", "metric")
    assert _backtest_loss(b, "mape") < _backtest_loss(a, "mape")
    assert loss(b, train_df=None) < loss(a, train_df=None)


SMAPE_WINDOWS = {
    "zero actual, zero forecast": {"a": ([0, 2], [0, 3])},
    "zero actual, non-zero forecast": {"a": ([0, 2], [1, 3])},
    "non-zero actual, zero forecast": {"a": ([1, 2], [0, 3])},
    "window of zeros": {"a": ([0, 0], [0, 1]), "b": ([0, 0], [0, 0])},
    "series 1000x apart": {"a": ([1, 3], [2, 1]), "b": ([1000, 3000], [1500, 2900])},
}


@pytest.mark.parametrize("series", SMAPE_WINDOWS.values(), ids=SMAPE_WINDOWS.keys())
def test_smape_matches_mlforecast_default(series):
    df = _frame(series)
    loss = _resolve_tuning_loss("smape", "metric")(df, train_df=None)
    assert np.isfinite(loss)
    assert loss == pytest.approx(_mlforecast_default_loss(df))


def test_fit_scores_trials_with_configured_loss(monkeypatch):
    scores = []
    mae = MLForecastPipeline._TUNING_LOSSES["mae"]

    def spy(df, models):
        result = mae(df, models=models)
        scores.append(result["model"].mean())
        return result

    monkeypatch.setitem(MLForecastPipeline._TUNING_LOSSES, "mae", spy)
    model = MLForecastAutoLGBM(_params(metric="mae"))
    model.fit(_train_df())

    study = model.model.results_["lgb"]
    assert len(scores) == 2  # 2 trials x 1 window
    assert study.best_value == pytest.approx(min(scores))


def test_mape_tuning_completes_on_a_validation_window_of_zeros():
    # Positive history, then zeros in every series for the last H days, the one validation window.
    df = _train_df().reset_index(drop=True)
    df.loc[df["day"] > df["day"].max() - pd.Timedelta(days=H), "sales"] = 0.0
    model = MLForecastAutoLGBM(_params(metric="mape"))
    model.fit(df)

    study = model.model.results_["lgb"]
    assert any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    assert np.isfinite(study.best_value)

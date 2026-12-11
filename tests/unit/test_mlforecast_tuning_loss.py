"""The loss MLForecastAutoLGBM tunes on (AutoMLForecast.fit(loss=...)).

Tests cover:
- the tuning loss defaults to the run's metric, and the model's `loss` key overrides it
- an unsupported loss or metric raises UnsupportedMetricError naming the key the user set
- the loss averages the per-series metric over the series of a cross-validation window
- fit() scores the Optuna trials with the configured loss
"""
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa.exceptions import UnsupportedMetricError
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

"""Unit tests for the loss curves of global models (log_training_curves).

Tests cover:
- run_forecast keeps the configuration's log_training_curves unless the argument is given
- Global evaluation: with log_training_curves (the default), models that support it record their curves, the
  backtest model with the backtest region as validation data, and the curves are logged to the run, linked to the
  logged models; without it, or for models without support, models are fit as before and nothing is logged
- A failure to log the curves does not fail the evaluation
- MLForecastLGBM, MLForecastAutoLGBM and the plain NeuralForecast models record a training curve, and a validation
  curve when given validation data, without changing the trained model; MLForecastAutoLGBM with the run metric or the
  loss key as its tuning loss
- The LightGBM validation curve is LightGBM's own loss on the validation data, and needs the l2 metric
- NeuralForecast only validates when every series has all the validation dates
- The curves stay finite with a series of zeros only (intermittent data)
- The NeuralForecast models with hyperparameter tuning only record the training loss and never train on the
  validation data
"""
import contextlib
import copy
import importlib
import logging
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa import Forecaster
from mmf_sa.models import ModelRegistry

forecaster_module = importlib.import_module("mmf_sa.Forecaster")


def _forecaster(log_training_curves=None):
    conf = {"freq": "D", "backtest_length": 2, "group_id": "uid", "date_col": "ds", "target": "y",
            "metric": "smape", "model_output": "cat.sch", "use_case_name": "uc", "active_models": []}
    if log_training_curves is not None:
        conf["log_training_curves"] = log_training_curves
    return Forecaster(conf=OmegaConf.create(conf), data_conf={}, spark=None, experiment_id="e", run_id="r1")



class _CapturingForecaster:
    captured = None

    def __init__(self, conf, data_conf, spark, run_id):
        type(self).captured = conf

    def evaluate_score(self, evaluate, score):
        return "run"


@pytest.mark.parametrize("conf,kwargs,expected", [
    (None, {}, True),                                                            # neither: Forecaster's default
    ({"log_training_curves": False}, {}, False),                                 # the conf's value is kept
    ({"log_training_curves": False}, {"log_training_curves": True}, True),       # the argument overrides it
    (None, {"log_training_curves": False}, False),
])
def test_run_forecast_log_training_curves_keeps_the_conf_value(monkeypatch, conf, kwargs, expected):
    import mmf_sa
    monkeypatch.setattr(mmf_sa, "Forecaster", _CapturingForecaster)
    mmf_sa.run_forecast(spark=None, train_data="catalog.schema.train", group_id="uid", date_col="ds", target="y",
                        freq="D", prediction_length=7, backtest_length=14, stride=7, conf=conf, **kwargs)
    assert bool(_CapturingForecaster.captured.get("log_training_curves", True)) is expected

class _FakeModel:
    """A global model recording its fit calls; with curve support, it records one curve point per curve."""

    def __init__(self, model_id, training_curves_supported=True):
        self.model_id = model_id
        self.params = OmegaConf.create({"name": "M"})
        if training_curves_supported:
            self.training_curves_supported = True
        self.training_curves = {}
        self.fit_calls = []

    def fit(self, df, **kwargs):
        self.fit_calls.append((len(df), kwargs))
        if kwargs.get("record_curves"):
            self.training_curves = {"train_loss": [(1, 2.0), (2, 1.0)]}
            if kwargs.get("val_df") is not None:
                self.training_curves["val_loss"] = [(2, 1.5)]

    def register(self, **kwargs):
        return SimpleNamespace(model_id=self.model_id, model_uri=f"models:/{self.model_id}")


@pytest.fixture
def tracking(monkeypatch):
    """Stubs the MLflow calls of the evaluation and records the metric batches logged with MlflowClient.log_batch."""
    batches = []
    run = SimpleNamespace(info=SimpleNamespace(run_id="run"))
    monkeypatch.setattr(mlflow, "start_run", lambda **k: contextlib.nullcontext(run))
    monkeypatch.setattr(mlflow, "autolog", lambda **k: None)
    monkeypatch.setattr(mlflow, "set_tag", lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "set_logged_model_tags", lambda *a, **k: None)
    monkeypatch.setattr(forecaster_module, "MlflowClient", lambda: SimpleNamespace(
        log_batch=lambda run_id, metrics: batches.append((run_id, metrics))))
    return batches


def _history():
    return pd.DataFrame({"uid": ["a"] * 6 + ["b"] * 6,
                         "ds": list(pd.date_range("2024-01-01", periods=6)) * 2,
                         "y": [float(i) for i in range(12)]})


def _evaluate(monkeypatch, f, models):
    monkeypatch.setattr(f, "prepare_data_for_global_model", lambda mode=None: (_history(), []))
    monkeypatch.setattr(f.model_registry, "get_model", lambda name, override_conf=None: models.pop(0))
    monkeypatch.setattr(f, "backtest_global_model", lambda **k: 0.1)
    f.evaluate_global_model(OmegaConf.create({"name": "M", "model_type": "global"}))


@pytest.mark.parametrize("log_training_curves", [None, True])
def test_global_evaluation_logs_the_loss_curves(monkeypatch, tracking, log_training_curves):
    f = _forecaster(log_training_curves)
    final, backtest = _FakeModel("m-final"), _FakeModel("m-backtest")
    _evaluate(monkeypatch, f, [final, backtest])

    [(final_rows, final_kwargs)] = final.fit_calls
    assert final_rows == 12 and final_kwargs == {"record_curves": True, "val_df": None}
    [(backtest_rows, backtest_kwargs)] = backtest.fit_calls
    assert backtest_rows == 8 and backtest_kwargs["record_curves"]
    assert sorted(backtest_kwargs["val_df"]["ds"].unique()) == list(pd.date_range("2024-01-05", periods=2))
    [(run_id, final_metrics), (_, backtest_metrics)] = tracking
    assert run_id == "run"
    assert [(m.key, m.step, m.value, m.model_id) for m in final_metrics] == [
        ("final/train_loss", 1, 2.0, "m-final"), ("final/train_loss", 2, 1.0, "m-final")]
    assert [(m.key, m.step, m.value, m.model_id) for m in backtest_metrics] == [
        ("backtest/train_loss", 1, 2.0, "m-backtest"), ("backtest/train_loss", 2, 1.0, "m-backtest"),
        ("backtest/val_loss", 2, 1.5, "m-backtest")]


def test_no_loss_curves_when_disabled(monkeypatch, tracking):
    f = _forecaster(False)
    final, backtest = _FakeModel("m-final"), _FakeModel("m-backtest")
    _evaluate(monkeypatch, f, [final, backtest])

    assert final.fit_calls == [(12, {})] and backtest.fit_calls == [(8, {})]
    assert tracking == []


def test_models_without_curve_support_are_fit_as_before(monkeypatch, tracking):
    f = _forecaster()
    final = _FakeModel("m-final", training_curves_supported=False)
    backtest = _FakeModel("m-backtest", training_curves_supported=False)
    _evaluate(monkeypatch, f, [final, backtest])

    assert final.fit_calls == [(12, {})] and backtest.fit_calls == [(8, {})]
    assert tracking == []


def test_a_logging_failure_does_not_fail_the_evaluation(monkeypatch, tracking, caplog):
    def fail(run_id, metrics):
        raise RuntimeError("too many metrics")
    monkeypatch.setattr(forecaster_module, "MlflowClient", lambda: SimpleNamespace(log_batch=fail))
    f = _forecaster()
    with caplog.at_level(logging.WARNING):
        _evaluate(monkeypatch, f, [_FakeModel("m-final"), _FakeModel("m-backtest")])

    assert f.logged_model_uris == {"M": "models:/m-final"}
    assert "Could not log the backtest loss curves of M: too many metrics" in caplog.text


# -- Models ----------------------------------------------------------------------------------------------------------

H = 7
VAL_DAYS = 14


def _series(num_series=4, days=120):
    rng = np.random.default_rng(0)
    t = np.arange(days)
    return pd.concat([
        pd.DataFrame({"unique_id": f"s{i}", "ds": pd.date_range("2024-01-01", periods=days),
                      "y": 20 + 3 * i + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, days)})
        for i in range(num_series)
    ], ignore_index=True)


def _split(df):
    cutoff = df["ds"].max() - pd.DateOffset(days=VAL_DAYS)
    return df[df["ds"] <= cutoff], df[df["ds"] > cutoff]


def _model(name, metric="smape", **model_conf):
    conf = OmegaConf.create({"date_col": "ds", "target": "y", "group_id": "unique_id", "freq": "D",
                             "prediction_length": H, "backtest_length": VAL_DAYS, "stride": H, "metric": metric,
                             "accelerator": "cpu", "active_models": [name], "models": {name: model_conf}})
    return ModelRegistry(conf).get_model(name)


def _forecast(model, train):
    forecast, _ = model.predict(train)
    return forecast["y"].to_numpy()


def _steps(curve):
    return [step for step, _ in curve]


def test_lgbm_records_train_and_validation_loss_without_changing_the_model():
    train, val = _split(_series())
    plain = _model("MLForecastLGBM", model_params={"n_estimators": 20})
    plain.fit(train)
    with_curves = _model("MLForecastLGBM", model_params={"n_estimators": 20})
    with_curves.fit(train, record_curves=True, val_df=val)

    assert plain.training_curves == {}
    curves = with_curves.training_curves
    assert set(curves) == {"train_loss", "val_loss"}
    assert _steps(curves["train_loss"]) == _steps(curves["val_loss"]) == list(range(1, 21))
    assert curves["train_loss"][-1][1] < curves["train_loss"][0][1]
    np.testing.assert_array_equal(_forecast(plain, train), _forecast(with_curves, train))


@pytest.mark.parametrize("empty_validation", [False, True])
def test_lgbm_records_only_the_train_loss_without_validation_data(empty_validation):
    model = _model("MLForecastLGBM", model_params={"n_estimators": 5})
    if empty_validation:
        train, val = _split(_series())
        model.fit(train, record_curves=True, val_df=val.iloc[:0])
    else:
        model.fit(_series(), record_curves=True)

    assert set(model.training_curves) == {"train_loss"}
    assert _steps(model.training_curves["train_loss"]) == [1, 2, 3, 4, 5]


def test_lgbm_validation_loss_is_lightgbms_loss_on_the_validation_data():
    train, val = _split(_series())
    model = _model("MLForecastLGBM", model_params={"n_estimators": 20})
    model.fit(train, record_curves=True, val_df=val)

    # LightGBM's own curve: the same model trained with the validation rows as its eval_set.
    reference = _model("MLForecastLGBM", model_params={"n_estimators": 20})
    x, y = copy.deepcopy(reference.model).preprocess(train, return_X_y=True, **reference._fit_kwargs)
    rows = copy.deepcopy(reference.model).preprocess(pd.concat([train, val]), **reference._fit_kwargs)
    rows = rows[rows["ds"] > train["ds"].max()]
    lgbm = reference.model.models["lgb"].fit(x, y, eval_set=[(rows[x.columns], rows["y"])])
    np.testing.assert_allclose([loss for _, loss in model.training_curves["val_loss"]],
                               lgbm.evals_result_["valid_0"]["l2"], rtol=1e-6)


def test_lgbm_has_no_validation_curve_with_another_metric(caplog):
    train, val = _split(_series())
    model = _model("MLForecastLGBM", model_params={"n_estimators": 5, "objective": "l1"})
    with caplog.at_level(logging.WARNING):
        model.fit(train, record_curves=True, val_df=val)

    assert set(model.training_curves) == {"train_loss"}
    assert "LightGBM's metric is l1, not l2" in caplog.text


AUTO_LGBM_CONF = {"num_samples": 3,
                  "model_hp_space": {"n_estimators": [5, 15], "num_leaves": [4, 8], "min_child_samples": [5, 10]}}


# The tuning loss is the run metric unless the model's loss key sets it.
@pytest.mark.parametrize("metric,loss", [("smape", None), ("mape", None), ("smape", "mae")])
def test_auto_lgbm_records_the_curves_of_the_best_model_without_changing_it(metric, loss):
    train, val = _split(_series())
    conf = {**AUTO_LGBM_CONF, **({"loss": loss} if loss else {})}
    plain = _model("MLForecastAutoLGBM", metric=metric, **conf)
    plain.fit(train)
    with_curves = _model("MLForecastAutoLGBM", metric=metric, **conf)
    with_curves.fit(train, record_curves=True, val_df=val)

    curves = with_curves.training_curves
    trees = with_curves.model.models_["lgb"].models_["lgb"].n_estimators
    assert set(curves) == {"train_loss", "val_loss"}
    assert _steps(curves["train_loss"]) == _steps(curves["val_loss"]) == list(range(1, trees + 1))
    np.testing.assert_array_equal(_forecast(plain, train), _forecast(with_curves, train))


# NeuralForecast validates every val_check_steps (100), or at max_steps when that is lower.
NF_CONF = {"max_steps": 10, "batch_size": 4}


# The curve code is the same for every NeuralForecast model. These two train with any torch: with neuralforecast's
# defaults, RNN, LSTM, TiDE and PatchTST give StepLR a float step_size, which torch 2.16 rejects.
NF_MODELS = ["NeuralForecastNBEATSx", "NeuralForecastNHITS"]


@pytest.mark.parametrize("name", NF_MODELS)
def test_neuralforecast_records_train_and_validation_loss_without_changing_the_model(name):
    train, val = _split(_series())
    plain = _model(name, **NF_CONF)
    plain.fit(train)
    with_curves = _model(name, **NF_CONF)
    with_curves.fit(train, record_curves=True, val_df=val)

    curves = with_curves.training_curves
    assert set(curves) == {"train_loss", "val_loss"}
    assert _steps(curves["train_loss"]) == list(range(1, 11))
    assert _steps(curves["val_loss"]) == [10]
    np.testing.assert_array_equal(_forecast(plain, train), _forecast(with_curves, train))


def test_neuralforecast_skips_validation_unless_every_series_has_all_validation_dates(caplog):
    train, val = _split(_series())
    val = val[~((val["unique_id"] == "s0") & (val["ds"] == val["ds"].max()))]
    plain = _model("NeuralForecastNHITS", **NF_CONF)
    plain.fit(train)
    model = _model("NeuralForecastNHITS", **NF_CONF)
    with caplog.at_level(logging.WARNING):
        model.fit(train, record_curves=True, val_df=val)

    assert set(model.training_curves) == {"train_loss"}
    assert "no validation loss curve" in caplog.text
    np.testing.assert_array_equal(_forecast(plain, train), _forecast(model, train))


@pytest.mark.parametrize("name,conf", [
    ("MLForecastLGBM", {"model_params": {"n_estimators": 20}}), ("NeuralForecastNHITS", NF_CONF)])
def test_curves_stay_finite_with_a_series_of_zeros_only(name, conf):
    df = _series()
    df.loc[df["unique_id"] == "s0", "y"] = 0.0
    train, val = _split(df)
    plain = _model(name, **conf)
    plain.fit(train)
    with_curves = _model(name, **conf)
    with_curves.fit(train, record_curves=True, val_df=val)

    curves = with_curves.training_curves
    assert set(curves) == {"train_loss", "val_loss"}
    assert all(np.isfinite(loss) for curve in curves.values() for _, loss in curve)
    np.testing.assert_array_equal(_forecast(plain, train), _forecast(with_curves, train))


AUTO_NF_CONF = {"max_steps": 10, "num_samples": 2}


@pytest.mark.parametrize("name", [n.replace("NeuralForecast", "NeuralForecastAuto") for n in NF_MODELS])
def test_auto_neuralforecast_records_the_training_loss_and_never_trains_on_the_validation_data(name):
    train, val = _split(_series())
    model = _model(name, **AUTO_NF_CONF)
    model.fit(train, record_curves=True, val_df=val)

    assert set(model.training_curves) == {"train_loss"}
    assert _steps(model.training_curves["train_loss"]) == list(range(1, 11))
    assert model.model.last_dates.max() == train["ds"].max()

"""MMF Skill 7 template: contract tests for a custom MMF global model. Save as ``tests/test_contract.py`` next to
``{package}/`` and run ``python -m pytest tests``.

Spark-free: the tests drive MMF's own ModelRegistry, the inherited backtest loop and the MLflow pyfunc path, the same
calls Forecaster makes. Adapt the names marked CUSTOMIZE and ``make_data``/``params`` to your model; keep every test.
"""

import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root, holding {package}/


import subprocess
import textwrap

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa.models import ModelRegistry
from my_mmf_model.pipeline import MyGlobalModel, load_models_conf  # CUSTOMIZE: {package}.pipeline


# -- Synthetic data in the data contract (CUSTOMIZE: give it your model's inputs) -------------------------------
GROUP, DATE, TARGET = "unique_id", "ds", "y"


def make_data(n_series=40, n_periods=48, horizon=3, n_future=0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-31", periods=n_periods + n_future, freq=pd.offsets.MonthEnd())
    frames = []
    for i in range(n_series):
        segment = ["a", "b"][i % 2]
        size = float(rng.choice([1, 2, 4]))
        phase = 0.0 if segment == "a" else np.pi
        shock = rng.normal(0, 0.25, len(dates))  # unpredictable from history, partly known to the external system
        mu = 20 * size * (1 + 0.4 * np.sin(2 * np.pi * np.arange(len(dates)) / 12 + phase) + shock)
        y = rng.poisson(np.clip(mu, 0.1, None)).astype(float)
        y[n_periods:] = np.nan
        frame = {GROUP: f"s{i:03d}", DATE: dates, TARGET: y, "segment": segment, "size": size}
        for lag in range(1, horizon + 1):
            ext = np.clip(mu, 0, None) * (1 + 0.03 * lag * rng.standard_normal(len(dates)))
            ext[:lag] = np.nan  # issued before the series starts
            frame[f"ext_fcst__LAG{lag}"] = ext
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True)


def params(horizon=3, **overrides) -> dict:
    """Run-level (promoted) keys plus the model entry, as ModelRegistry hands them to the model."""
    p = {
        "name": "MyGlobalModel",
        "module": "my_mmf_model.pipeline",
        "model_class": "MyGlobalModel",
        "model_type": "global",
        "framework": "Custom",
        "group_id": GROUP,
        "date_col": DATE,
        "target": TARGET,
        "freq": "M",
        "metric": "mae",
        "prediction_length": horizon,
        "backtest_length": 6,
        "stride": 1,
        "private_inputs": ["ext_fcst"],
        "static_num": ["size"],
        "static_cat": ["segment"],
        "rolling_window": 12,
        "min_train_rows": 20,
        "estimator_params": {"max_iter": 100, "learning_rate": 0.1},
    }
    p.update(overrides)
    return p


def wmape(actual, forecast) -> float:
    return float(np.sum(np.abs(np.asarray(forecast) - actual)) / np.sum(np.abs(actual)))


# -- Contract tests ----------------------------------------------------------------------------------------------------

MODEL_NAME, MODEL_CLASS = "MyGlobalModel", MyGlobalModel
H, BACKTEST = 3, 6
PRIVATE = [f"ext_fcst__LAG{k}" for k in range(1, H + 1)]


def make_model(**overrides):
    return MODEL_CLASS(OmegaConf.create(params(horizon=H, **overrides)))


def split(df, n=H):
    cutoff = df[DATE].max() - pd.offsets.MonthEnd(n)
    return df[df[DATE] <= cutoff].copy(), df[df[DATE] > cutoff].copy()


def registry(active):
    synthetic = params(horizon=H)
    keys = ["private_inputs", "static_num", "static_cat", "estimator_params"]
    return ModelRegistry(
        OmegaConf.create(
            {
                "group_id": GROUP,
                "date_col": DATE,
                "target": TARGET,
                "freq": "M",
                "metric": "mae",
                "prediction_length": H,
                "backtest_length": BACKTEST,
                "stride": 1,
                "active_models": active,
                "models": load_models_conf(**{k: synthetic[k] for k in keys}),
            }
        )
    )


def local_mlflow(tmp_path, experiment):
    """Tracking DB *and* artifacts under tmp_path (with only a sqlite URI, artifacts land in ./mlruns)."""
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    return uri


@pytest.fixture(scope="module")
def data():
    return make_data(horizon=H)


@pytest.fixture(scope="module")
def fitted(data):
    return make_model().fit(split(data)[0])


def test_registered_through_conf_next_to_builtin_models():
    reg = registry([MODEL_NAME, "MLForecastLGBM"])
    model = reg.get_model(MODEL_NAME)
    assert isinstance(model, MODEL_CLASS) and model.model_name() == MODEL_NAME
    assert model.params["prediction_length"] == H  # promoted run-level key


def test_conf_entries_do_not_share_mutable_values():
    shared = ["segment"]
    models = load_models_conf(static_cat=shared)
    models[MODEL_NAME]["static_cat"].append("other")
    assert shared == ["segment"] and load_models_conf()[MODEL_NAME] == load_models_conf()[MODEL_NAME]


def test_predict_returns_h_steps_on_the_period_grid(data, fitted):
    train, val = split(data)
    pred, _ = fitted.predict(train, val)
    assert list(pred.columns) == [GROUP, DATE, TARGET]
    assert pred.groupby(GROUP).size().eq(H).all()
    expected = list(pd.date_range(train[DATE].max(), periods=H + 1, freq=pd.offsets.MonthEnd())[1:])
    assert pred[pred[GROUP] == pred[GROUP].iloc[0]][DATE].tolist() == expected
    assert pred[TARGET].notna().all()


def test_one_origin_for_every_series(data, fitted):
    """MMF scores forecasts by position: a series whose last actual is missing still forecasts the shared H steps."""
    train, val = split(data)
    last = train[DATE].max()
    item = train[GROUP].iloc[0]
    gappy = train.copy()
    gappy.loc[(gappy[GROUP] == item) & (gappy[DATE] == last), TARGET] = np.nan
    pred, _ = fitted.predict(gappy, val)
    expected = list(pd.date_range(last, periods=H + 1, freq=pd.offsets.MonthEnd())[1:])
    assert pred[pred[GROUP] == item][DATE].tolist() == expected

    df = make_data(horizon=H, n_future=H)
    last = df[df[TARGET].notna()][DATE].max()
    df.loc[(df[GROUP] == item) & (df[DATE] == last), TARGET] = np.nan
    pred, _ = fitted.forecast(df)
    assert pred[pred[GROUP] == item][DATE].tolist() == list(
        pd.date_range(last, periods=H + 1, freq=pd.offsets.MonthEnd())[1:]
    )


def test_no_leakage(data, fitted):
    """Future actuals and every input not known at the origin may change without changing the forecast."""
    train, val = split(data)
    base, _ = fitted.predict(train, val)
    tampered = val.copy()
    rng = np.random.default_rng(1)
    tampered[TARGET] = rng.uniform(0, 1e6, len(tampered))
    origin = train[DATE].max()
    step = ((tampered[DATE].dt.year - origin.year) * 12 + tampered[DATE].dt.month - origin.month).to_numpy()
    for k, col in enumerate(PRIVATE, start=1):
        tampered.loc[step != k, col] = rng.uniform(0, 1e6, int((step != k).sum()))  # only LAG k is known at step k
    after, _ = fitted.predict(train, tampered)
    pd.testing.assert_frame_equal(base, after)


def test_private_input_is_used(data, fitted):
    """The model must learn from its private input (the synthetic one is informative)."""
    train, val = split(data)
    actual = val.sort_values([GROUP, DATE])[TARGET].to_numpy()
    with_input = fitted.predict(train, val)[0][TARGET]
    without = make_model(private_inputs=[]).fit(train).predict(train, val)[0][TARGET]
    assert wmape(actual, with_input) < wmape(actual, without)


def test_backtest_like_forecaster(data):
    model = registry([MODEL_NAME]).get_model(MODEL_NAME)
    cutoff = data[DATE].max() - pd.DateOffset(months=BACKTEST)
    train_df = data[data[DATE] <= cutoff]
    model.fit(train_df)
    res = model.backtest(data, start=train_df[DATE].max(), spark=None)
    assert res.groupby(GROUP).size().eq(BACKTEST - H + 1).all()
    assert res["forecast"].map(len).eq(H).all() and np.isfinite(res["metric_value"]).all()


def test_forecast_reads_future_rows():
    df = make_data(horizon=H, n_future=H)
    model = make_model().fit(df[df[TARGET].notna()])
    pred, _ = model.forecast(df)
    assert pred[DATE].min() > df[df[TARGET].notna()][DATE].max()
    assert pred.groupby(GROUP).size().eq(H).all()


def test_missing_input_column_is_reported(data):
    from mmf_sa.exceptions import MissingFeatureError

    with pytest.raises(MissingFeatureError):
        make_model().fit(data.drop(columns=[PRIVATE[0]]))


def test_logged_model_loads_in_a_fresh_process(tmp_path):
    """code_paths must make the logged model self-contained, as on a fresh scoring cluster."""
    uri = local_mlflow(tmp_path, "contract")
    df = make_data(horizon=H, n_future=H)
    history = df[df[TARGET].notna()]
    model = make_model().fit(history)
    with mlflow.start_run():
        info = model.register(model=model, registered_model_name=None, input_example=history.head(5))
    df.to_pickle(tmp_path / "score.pkl")
    model.forecast(df)[0].to_pickle(tmp_path / "expected.pkl")
    package = MODEL_CLASS.__module__.split(".")[0]
    script = textwrap.dedent(f"""
        import importlib.util, mlflow, pandas as pd
        assert importlib.util.find_spec({package!r}) is None, "package importable before load: test proves nothing"
        mlflow.set_tracking_uri({uri!r})
        got = mlflow.pyfunc.load_model({info.model_uri!r}).predict(pd.read_pickle({str(tmp_path / 'score.pkl')!r}))
        pd.testing.assert_frame_equal(got.reset_index(drop=True), pd.read_pickle({str(tmp_path / 'expected.pkl')!r}))
        print("PORTABLE_OK")
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "PORTABLE_OK" in out.stdout, out.stderr[-3000:]

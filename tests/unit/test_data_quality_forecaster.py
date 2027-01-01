"""Real Spark checks and local models, without writing tables or tracking runs."""

import math
from unittest.mock import patch

import pandas as pd
import pytest

from mmf_sa import Forecaster, run_forecast
from mmf_sa.data_quality_checks import DataQualityChecks

MODELS = ["StatsForecastBaselineNaive", "StatsForecastBaselineSeasonalNaive"]


def series(uid, periods):
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": pd.date_range(end="2024-02-11", periods=periods),
            "y": [float(10 + i % 7) for i in range(periods)],
        }
    )


@pytest.fixture
def inputs(spark_session):
    pytest.importorskip("statsforecast")
    train = pd.concat([series("A", 42), series("B", 42), series("short", 3)])
    # A rejected ID must not come back when separate scoring rows are appended.
    future = spark_session.createDataFrame(
        [(uid, "2024-02-12", None) for uid in ("A", "B", "short")],
        "unique_id string, ds string, y double",
    )
    data = {
        "train_data": spark_session.createDataFrame(train),
        "scoring_data": future.selectExpr("unique_id", "cast(ds as timestamp) ds", "y"),
    }
    conf = {
        "group_id": "unique_id",
        "date_col": "ds",
        "target": "y",
        "freq": "D",
        "prediction_length": 3,
        "backtest_length": 3,
        "stride": 3,
        "metric": "smape",
        "data_quality_check": True,
        "use_case_name": "quality",
        "active_models": MODELS,
        "register_models": False,
    }
    return conf, data


@pytest.fixture
def observed(monkeypatch):
    cached, scored = [], []
    run = DataQualityChecks.run

    def check(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        cached.append(self._cached)
        return result

    def capture(self, df):
        scored.extend(df.select("model", "unique_id", "y").collect())

    monkeypatch.setattr(DataQualityChecks, "run", check)
    monkeypatch.setattr(Forecaster, "write_scoring_output", capture)
    with patch("mmf_sa.Forecaster.mlflow") as tracking:
        yield cached, scored, tracking


@pytest.mark.parametrize("evaluate,score", [(True, True), (True, False), (False, True)])
def test_one_check_across_models_and_phases(
    spark_session, inputs, observed, evaluate, score
):
    conf, data = inputs
    cached, scored, tracking = observed
    if evaluate:
        with patch.object(Forecaster, "set_mlflow_experiment", return_value="test"):
            run_forecast(
                spark=spark_session,
                experiment_path="test",
                scoring_output="in_memory" if score else None,
                **conf,
                **data,
            )
    else:
        # run_forecast always evaluates. The Forecaster API also supports scoring alone.
        Forecaster(conf, data, spark_session, experiment_id="test").evaluate_score(
            evaluate=False
        )

    assert len(cached) == 1
    assert not cached[0].is_cached
    # Evaluation catches model exceptions internally, so require a metric for each model.
    metrics = tracking.log_metric.call_args_list
    assert len(metrics) == (len(MODELS) if evaluate else 0)
    assert all(math.isfinite(call.args[1]) for call in metrics)
    evaluated = [
        c.args[1] for c in tracking.set_tag.call_args_list if c.args[0] == "model_name"
    ]
    assert sorted(evaluated) == (sorted(MODELS) if evaluate else [])
    expected = [(model, uid) for model in MODELS for uid in ("A", "B")] if score else []
    assert sorted((r.model, r.unique_id) for r in scored) == sorted(expected)
    assert all(len(r.y) == 3 and all(map(math.isfinite, r.y)) for r in scored)


def test_scoring_cannot_reintroduce_missing_ids(spark_session, inputs):
    conf, _ = inputs
    future = spark_session.createDataFrame(
        [(uid, "2024-02-12") for uid in (1.0, None, float("nan"))],
        "unique_id double, ds string",
    )
    data = {
        "train_data": spark_session.createDataFrame(series(1.0, 42)),
        "scoring_data": future.selectExpr("unique_id", "cast(ds as timestamp) ds"),
    }
    forecaster = Forecaster(conf, data, spark_session, experiment_id="test")
    try:
        combined, removed = forecaster.prepare_data_for_global_model("scoring")
        assert removed == []
        assert combined.unique_id.tolist() == [1.0] * 43
    finally:
        forecaster.release_data_quality_checks()


def test_direct_calls_and_repeated_invocations(spark_session, inputs, observed):
    conf, data = inputs
    cached, scored, tracking = observed
    forecaster = Forecaster(conf, data, spark_session, experiment_id="test")
    try:
        forecaster.evaluate_models()
        assert tracking.log_metric.call_count == len(MODELS)
        assert len(cached) == 1 and cached[0].is_cached
        forecaster.score_models()
        assert len(cached) == 1
        assert {r.unique_id for r in scored} == {"A", "B"}
    finally:
        forecaster.release_data_quality_checks()
    assert not cached[0].is_cached

    for uid in ("C", "D"):
        scored.clear()
        forecaster.data_conf = {
            "train_data": spark_session.createDataFrame(series(uid, 42))
        }
        forecaster.evaluate_score(evaluate=False)
        assert [r.unique_id for r in scored] == [uid] * len(MODELS)
        assert forecaster._data_quality is None
        assert not cached[-1].is_cached
    assert len(cached) == 3

"""Regression tests for the two Spark actions in Forecaster.evaluate_local_model."""
from datetime import timedelta
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from pyspark.sql import functions as F

from mmf_sa.Forecaster import Forecaster


@pytest.fixture
def local_evaluation(spark_session):
    conf = {
        "freq": "D", "backtest_length": 7, "group_id": "id", "active_models": [],
        "use_case_name": "sales", "evaluation_output": f"evaluation_{uuid4().hex}",
    }
    f = Forecaster(conf, {}, spark_session, experiment_id="test")
    # Use real Spark expressions for the metadata, filtering and average.
    rows = spark_session.range(2).selectExpr("id", "'mae' AS metric_name", "double(id + 1) AS metric_value")
    source = Mock(schema=rows.schema)
    source.groupby.return_value.applyInPandas.return_value = rows
    f.resolve_source = Mock(return_value=source)
    f.get_model_with_native_quantiles = Mock()
    f.evaluation_writer = Mock()
    with patch("mmf_sa.Forecaster.DataQualityChecks") as checks, patch("mmf_sa.Forecaster.mlflow") as tracking:
        checks.return_value.run.return_value = source, []
        yield f, tracking, source.groupby.return_value.applyInPandas


@pytest.mark.parametrize("use_case", ["sales", None])
def test_logs_only_the_current_append(spark_session, local_evaluation, use_case):
    f, tracking, _ = local_evaluation
    f.conf.use_case_name = use_case
    table = f.conf.evaluation_output

    def writer(df):
        # Deliberately make persisted values different from the lazy UDF output.
        saved = df.withColumn("metric_value", F.col("metric_value") + 10)
        other = df.withColumn("metric_value", F.lit(1000.0))
        for key, value in [
            ("run_id", "other"), ("model", "other"), ("use_case", "other"),
            ("run_date", f.run_date - timedelta(microseconds=1)),
        ]:
            saved = saved.unionByName(other.withColumn(key, F.lit(value)))
        return Mock(saveAsTable=saved.createOrReplaceTempView)

    f.evaluation_writer.side_effect = writer
    try:
        f.evaluate_local_model({"name": "naive"})
        tracking.log_metric.assert_called_once_with("mae", 11.5)
        tracking.set_tag.assert_any_call("model_name", "naive")
        tracking.set_tag.assert_any_call("run_id", f.run_id)
    finally:
        spark_session.catalog.dropTempView(table)


@pytest.mark.parametrize("missing", [True, False])
def test_no_output_aggregates_the_udf_directly(local_evaluation, missing):
    f, tracking, _ = local_evaluation
    if missing:
        del f.conf.evaluation_output
    else:
        f.conf.evaluation_output = None
    f.evaluate_local_model({"name": "naive"})
    f.evaluation_writer.assert_not_called()
    tracking.log_metric.assert_called_once_with("mae", 1.5)


def test_empty_append_does_not_log_old_metrics(local_evaluation, spark_session):
    f, tracking, udf = local_evaluation
    table = f.conf.evaluation_output
    old = udf.return_value
    udf.return_value = old.limit(0)

    def writer(df):
        previous = old.select(
            "metric_name", "metric_value", F.lit(f.run_id).alias("run_id"),
            F.lit(f.run_date - timedelta(days=1)).alias("run_date"),
            F.lit("naive").alias("model"), F.lit(f.conf.use_case_name).alias("use_case"),
        )
        return Mock(saveAsTable=df.unionByName(previous, allowMissingColumns=True).createOrReplaceTempView)

    f.evaluation_writer.side_effect = writer
    try:
        f.evaluate_local_model({"name": "naive"})
        tracking.log_metric.assert_not_called()
    finally:
        spark_session.catalog.dropTempView(table)


def test_write_failure_does_not_log_metrics(local_evaluation):
    f, tracking, _ = local_evaluation
    f.evaluation_writer.return_value.saveAsTable.side_effect = RuntimeError("write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        f.evaluate_local_model({"name": "naive"})
    tracking.log_metric.assert_not_called()


def test_read_failure_does_not_repeat_the_fit(local_evaluation):
    f, tracking, _ = local_evaluation
    f.spark = Mock()
    f.spark.table.side_effect = RuntimeError("read failed")
    with pytest.raises(RuntimeError, match="read failed"):
        f.evaluate_local_model({"name": "naive"})
    tracking.log_metric.assert_not_called()

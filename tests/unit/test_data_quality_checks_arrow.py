"""
Unit tests for mmf_sa/data_quality_checks_arrow.py.

ArrowDataQualityChecks must behave exactly like the pandas DataQualityChecks,
so most Spark tests run both and compare removed groups, removal reasons and
output rows. The _GroupChecker helpers are also tested without Spark.
"""
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from omegaconf import OmegaConf

from mmf_sa.data_quality_checks import DataQualityChecks, DataQualityThresholds
from mmf_sa.data_quality_checks_arrow import (
    ArrowDataQualityChecks,
    _fill_zero,
    _GroupChecker,
    _to_utc,
)
from mmf_sa.exceptions import (
    EmptyDatasetError,
    InvalidConfigurationError,
    ParameterValidationError,
)

from .fixtures import spark_session

END = "2024-01-20"  # every test series ends here, so the global max date is shared
PANDAS_FREQ = {"H": "h", "D": "D", "W": "W", "M": "ME"}


def make_conf(**overrides):
    conf = {
        "group_id": "unique_id",
        "date_col": "ds",
        "target": "y",
        "freq": "D",
        "backtest_length": 5,
        "prediction_length": 2,
        "train_predict_ratio": 1,
        "data_quality_check": True,
        "resample": False,
    }
    conf.update(overrides)
    return OmegaConf.create(conf)


def make_series(uid, periods=20, freq="D", end=END, **columns):
    """One series of positive float targets ending at `end`."""
    ds = pd.date_range(end=end, periods=periods, freq=PANDAS_FREQ[freq])
    data = {"unique_id": uid, "ds": ds, "y": np.arange(1.0, periods + 1)}
    data.update(columns)
    return pd.DataFrame(data)


def to_sorted_pandas(df, columns):
    return df.toPandas()[columns].sort_values(["unique_id", "ds"]).reset_index(drop=True)


def run_both(spark, pdf, conf, prepare=lambda sdf: sdf):
    """Run the pandas and Arrow implementations on the same input."""
    sdf = prepare(spark.createDataFrame(pdf))

    ref = DataQualityChecks(sdf, conf, spark)
    ref_df, ref_removed = ref.run()
    columns = list(pdf.columns)

    arrow = ArrowDataQualityChecks(sdf, conf, spark)
    arrow_df, arrow_removed = arrow.run()
    return (ref, to_sorted_pandas(ref_df, columns), ref_removed), (arrow, to_sorted_pandas(arrow_df, columns), arrow_removed)


def assert_same_as_pandas(spark, pdf, conf, prepare=lambda sdf: sdf):
    (ref, ref_rows, ref_removed), (arrow, arrow_rows, arrow_removed) = run_both(spark, pdf, conf, prepare)
    assert arrow_removed == ref_removed
    assert arrow.metrics.removal_reasons == ref.metrics.removal_reasons
    assert arrow.metrics.total_groups == ref.metrics.total_groups
    assert arrow.metrics.removed_groups == ref.metrics.removed_groups
    pd.testing.assert_frame_equal(arrow_rows, ref_rows, check_dtype=False)
    return arrow, arrow_rows, arrow_removed


# ---------------------------------------------------------------------- #
# Helpers, no Spark needed
# ---------------------------------------------------------------------- #
def make_checker(freq="D", max_date=datetime(2024, 1, 20), **overrides):
    conf = make_conf(freq=freq, **overrides)
    return _GroupChecker.from_conf(conf, DataQualityThresholds(), {}, max_date)


class TestGroupCheckerHelpers:
    @pytest.mark.parametrize("freq", ["D", "W", "M"])
    @pytest.mark.parametrize(
        "start, end",
        [
            (datetime(2024, 1, 3), datetime(2024, 5, 17)),
            (datetime(2024, 1, 31), datetime(2024, 3, 31)),  # starts on a month end
            (datetime(2024, 1, 15), datetime(2024, 1, 20)),  # shorter than one period
        ],
    )
    def test_date_grid_matches_pandas(self, freq, start, end):
        checker = make_checker(freq=freq, max_date=end)
        grid = checker._date_grid(start, pa.timestamp("us")).to_numpy()
        expected = pd.date_range(start, end, freq=PANDAS_FREQ[freq]).values.astype("datetime64[us]")
        np.testing.assert_array_equal(grid, expected)

    def test_date_grid_hourly_keeps_time_of_day(self):
        start, end = datetime(2024, 1, 7, 5, 30), datetime(2024, 1, 9, 2)
        grid = make_checker(freq="H", max_date=end)._date_grid(start, pa.timestamp("us")).to_numpy()
        expected = pd.date_range(start, end, freq="h").values.astype("datetime64[us]")
        np.testing.assert_array_equal(grid, expected)

    def test_date_grid_normalizes_max_date_for_daily(self):
        checker = make_checker(freq="D", max_date=datetime(2024, 1, 20, 13, 45))
        grid = checker._date_grid(datetime(2024, 1, 18), pa.timestamp("us")).to_pylist()
        assert grid == [datetime(2024, 1, 18), datetime(2024, 1, 19), datetime(2024, 1, 20)]

    def test_fill_zero_matches_pandas_fillna(self):
        assert _fill_zero(pa.array([1.5, float("nan"), None])).to_pylist() == [1.5, 0.0, 0.0]
        assert _fill_zero(pa.array([1, None, 3])).to_pylist() == [1, 0, 3]
        assert _fill_zero(pa.array([1, None], pa.int32())).to_pylist() == [1, 0]
        decimals = _fill_zero(pa.array([Decimal("1.50"), None], pa.decimal128(10, 2)))
        assert decimals.type == pa.decimal128(10, 2)
        assert decimals.to_pylist() == [Decimal("1.50"), Decimal("0.00")]
        assert _fill_zero(pa.array([True, None])).to_pylist() == [True, False]
        assert _fill_zero(pa.array(["a", None])).to_pylist() == ["a", None]  # non-numeric untouched

    def test_to_utc_relabels_time_zone_only(self):
        ts = pa.array([datetime(2024, 1, 1, 5)], pa.timestamp("us", tz="America/New_York"))
        out = _to_utc(pa.table({"ds": ts, "y": [1.0]}))
        assert out.schema.field("ds").type == pa.timestamp("us", tz="UTC")
        assert out["ds"].cast(pa.int64()).to_pylist() == ts.cast(pa.int64()).to_pylist()  # same instant
        assert out.schema.field("y").type == pa.float64()

    def test_group_checker_returns_marker_row_on_failure(self):
        table = pa.table(
            {
                "unique_id": ["B"] * 3,
                "ds": pa.array([datetime(2024, 1, d) for d in (18, 19, 20)], pa.timestamp("us")),
                "y": [1.0, 2.0, 3.0],
            }
        )
        out = make_checker()(table)
        assert out.num_rows == 1
        assert out["__dq_reason"].to_pylist() == ["insufficient training data"]

    def test_group_checker_turns_check_error_into_removal_reason(self):
        table = pa.table(
            {
                "unique_id": ["B"] * 20,
                "ds": pa.array(pd.date_range(end=END, periods=20).to_pydatetime(), pa.timestamp("us")),
                "y": np.arange(1.0, 21),
            }
        )
        checker = make_checker()
        with patch.object(_GroupChecker, "_short_training", side_effect=RuntimeError("boom")):
            out = checker(table)
        assert out["__dq_reason"].to_pylist() == ["error in training_period_length check"]

    def test_group_checker_resamples_passing_group(self):
        days = [d for d in range(1, 21) if d != 10]  # 2024-01-10 missing
        table = pa.table(
            {
                "unique_id": ["A"] * len(days),
                "ds": pa.array([datetime(2024, 1, d) for d in days], pa.timestamp("us")),
                "y": [float(d) for d in days],
            }
        )
        out = make_checker(resample=True)(table)
        assert out.num_rows == 20
        assert out["unique_id"].to_pylist() == ["A"] * 20
        assert out["y"][9].as_py() == 0.0  # gap filled with 0
        assert out["__dq_reason"].null_count == 20


# ---------------------------------------------------------------------- #
# ArrowDataQualityChecks vs pandas DataQualityChecks
# ---------------------------------------------------------------------- #
def with_gaps(pdf, n):
    """Drop n rows from the middle of a series."""
    return pdf.drop(pdf.index[5 : 5 + n])


class TestArrowDataQualityChecks:
    def test_keeps_spark_dataframe(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        checker = ArrowDataQualityChecks(sdf, make_conf(), spark_session)
        assert checker.df is sdf

    def test_all_groups_pass(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B")])
        _, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf())
        assert removed == []
        assert len(rows) == 40

    @pytest.mark.parametrize(
        "bad_group, conf_overrides, reason",
        [
            (
                make_series("B", x=[np.nan] + [1.0] * 19),
                {"dynamic_historical_numerical": ["x"]},
                "null values in dynamic historical numerical",
            ),
            (make_series("B", periods=6), {}, "insufficient training data"),
            (with_gaps(make_series("B"), 1), {}, "missing entries detected and resampling disabled"),
            (
                with_gaps(make_series("B"), 6),
                {"resample": True},
                "missing data ratio exceeds threshold (0.2)",
            ),
            (
                make_series("B").assign(y=lambda d: np.where(d.index < 5, -1.0, d.y)),
                {"resample": True},
                "negative data ratio exceeds threshold (0.2)",
            ),
            (
                pd.concat([make_series("B"), make_series("B").tail(1)]),
                {},
                "error in missing_entries check",
            ),
        ],
        ids=["null_regressor", "short_training", "missing_no_resample", "missing_ratio", "negative", "duplicate_dates"],
    )
    def test_removal_reasons(self, spark_session, bad_group, conf_overrides, reason):
        good = make_series("A")
        if "x" in bad_group:
            good = good.assign(x=1.0)
        pdf = pd.concat([good, bad_group])
        arrow, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf(**conf_overrides))
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {reason: 1}
        assert set(rows["unique_id"]) == {"A"}

    @pytest.mark.parametrize("resample", [False, True])
    def test_decimal_target(self, spark_session, resample):
        pdf = pd.concat([make_series("A"), with_gaps(make_series("B"), 2) if resample else make_series("B")])
        prepare = lambda sdf: sdf.withColumn("y", sdf["y"].cast("decimal(10,2)"))
        _, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf(resample=resample), prepare)
        assert removed == []
        assert len(rows) == 40

    def test_one_null_date_keeps_series(self, spark_session):
        bad = make_series("B")
        bad.loc[bad.index[7], "ds"] = pd.NaT
        pdf = pd.concat([make_series("A"), bad])
        _, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf())
        assert removed == []
        assert set(rows["unique_id"]) == {"A", "B"}

    def test_two_null_dates_remove_series(self, spark_session):
        bad = make_series("B")
        bad.loc[bad.index[7:9], "ds"] = pd.NaT
        pdf = pd.concat([make_series("A"), bad])
        arrow, _, removed = assert_same_as_pandas(spark_session, pdf, make_conf())
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {"error in missing_entries check": 1}

    def test_nan_target_is_not_positive(self, spark_session):
        bad = make_series("B", periods=8).assign(y=lambda d: np.where(d.index < 6, np.nan, d.y))
        pdf = pd.concat([make_series("A"), bad])
        arrow, _, removed = assert_same_as_pandas(spark_session, pdf, make_conf())
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {"insufficient training data": 1}

    def test_resample_fills_gaps_with_zero(self, spark_session):
        pdf = pd.concat([make_series("A"), with_gaps(make_series("B"), 2)])
        _, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf(resample=True))
        assert removed == []
        b = rows[rows["unique_id"] == "B"]
        assert len(b) == 20
        assert (b["y"] == 0).sum() == 2

    @pytest.mark.parametrize("freq", ["H", "W", "M"])
    def test_other_frequencies(self, spark_session, freq):
        end = {"H": "2024-01-20 23:00", "W": "2024-01-21", "M": "2024-01-31"}[freq]
        pdf = pd.concat(
            [
                make_series("A", freq=freq, end=end),
                with_gaps(make_series("B", freq=freq, end=end), 2),
                make_series("C", periods=6, freq=freq, end=end),
            ]
        )
        _, _, removed = assert_same_as_pandas(spark_session, pdf, make_conf(freq=freq, resample=True))
        assert removed == ["C"]

    def test_non_utc_session_time_zone(self, spark_session):
        original = spark_session.conf.get("spark.sql.session.timeZone")
        spark_session.conf.set("spark.sql.session.timeZone", "America/New_York")
        try:
            pdf = pd.concat([make_series("A"), with_gaps(make_series("B"), 2), make_series("C", periods=6)])
            _, _, removed = assert_same_as_pandas(spark_session, pdf, make_conf(resample=True))
            assert removed == ["C"]
        finally:
            spark_session.conf.set("spark.sql.session.timeZone", original)

    def test_data_quality_check_disabled(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B", periods=3)])
        sdf = spark_session.createDataFrame(pdf)
        checker = ArrowDataQualityChecks(sdf, make_conf(data_quality_check=False), spark_session)
        clean_df, removed = checker.run()
        assert removed == []
        assert clean_df.count() == len(pdf)
        assert dict(clean_df.dtypes)["ds"] == "timestamp"

    def test_backtest_shorter_than_prediction_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        checker = ArrowDataQualityChecks(sdf, make_conf(backtest_length=1, prediction_length=3), spark_session)
        with pytest.raises(ParameterValidationError):
            checker.run()

    def test_all_groups_removed_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A", periods=3))
        checker = ArrowDataQualityChecks(sdf, make_conf(), spark_session)
        with pytest.raises(EmptyDatasetError):
            checker.run()

    @pytest.mark.parametrize("data_quality_check", [True, False])
    def test_empty_input_raises(self, spark_session, data_quality_check):
        sdf = spark_session.createDataFrame([], "unique_id string, ds timestamp, y double")
        checker = ArrowDataQualityChecks(sdf, make_conf(data_quality_check=data_quality_check), spark_session)
        with pytest.raises(EmptyDatasetError):
            checker.run()

    @pytest.mark.parametrize("with_removed_group", [False, True], ids=["none_removed", "one_removed"])
    def test_null_group_ids_are_dropped(self, spark_session, with_removed_group):
        # Both versions drop rows with a null group id and never report None in
        # `removed`: Forecaster filters scoring data with ~isin(removed), which
        # drops every row when None is in the list.
        nulls = make_series("A").assign(unique_id=None)
        parts = [make_series("A"), make_series("B"), nulls]
        if with_removed_group:
            parts.append(make_series("C", periods=6))
        pdf = pd.concat(parts)
        with patch("mmf_sa.data_quality_checks_arrow._logger") as arrow_logger, patch(
            "mmf_sa.data_quality_checks._logger"
        ) as base_logger:
            arrow, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf())
        assert removed == (["C"] if with_removed_group else [])
        assert set(rows["unique_id"]) == {"A", "B"}
        assert len(rows) == 40
        assert arrow.metrics.total_groups == (3 if with_removed_group else 2)
        arrow_logger.warning.assert_any_call("Dropping 20 records with a null unique_id")
        base_logger.warning.assert_any_call("Dropping 20 records with a null unique_id")

    def test_verbose_run_matches_and_logs(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B"), make_series("C", periods=6)])
        sdf = spark_session.createDataFrame(pdf)
        columns = list(pdf.columns)
        quiet_df, quiet_removed = ArrowDataQualityChecks(sdf, make_conf(), spark_session).run()

        checker = ArrowDataQualityChecks(sdf, make_conf(), spark_session)
        with patch("mmf_sa.data_quality_checks_arrow._logger") as arrow_logger, patch(
            "mmf_sa.data_quality_checks._logger"
        ) as base_logger:
            verbose_df, verbose_removed = checker.run(verbose=True)

        assert verbose_removed == quiet_removed == ["C"]
        pd.testing.assert_frame_equal(
            to_sorted_pandas(verbose_df, columns), to_sorted_pandas(quiet_df, columns)
        )
        arrow_logger.info.assert_any_call("Initial dataset: 46 records across 3 groups")
        arrow_logger.info.assert_any_call(
            "Data quality checks completed successfully. Final dataset: 40 records across 2 groups"
        )
        # _log_quality_metrics is inherited and logs through the pandas module's logger
        base_logger.info.assert_any_call("  - Initial groups: 3")
        base_logger.info.assert_any_call("  - Final groups: 2")
        base_logger.info.assert_any_call("  - Removed groups: 1 (33.3%)")


# ---------------------------------------------------------------------- #
# Configuration checks inherited from DataQualityChecks
# ---------------------------------------------------------------------- #
class TestArrowCaching:
    def test_run_caches_until_unpersist(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B", periods=6)])
        checker = ArrowDataQualityChecks(spark_session.createDataFrame(pdf), make_conf(), spark_session)
        clean_df, removed = checker.run()
        cached = checker._cached
        assert cached is not None and cached.is_cached
        assert removed == ["B"]
        assert clean_df.count() == 20
        checker.unpersist()
        assert not cached.is_cached and checker._cached is None

    def test_same_results_when_cache_is_unsupported(self, spark_session, monkeypatch):
        """Serverless before environment 5 rejects cache(): the output stays lazy."""
        def reject(self, *args, **kwargs):
            raise RuntimeError(
                "[NOT_SUPPORTED_WITH_SERVERLESS] PERSIST TABLE is not supported on serverless compute"
            )

        pdf = pd.concat([make_series("A"), with_gaps(make_series("B"), 2), make_series("C", periods=6)])
        sdf = spark_session.createDataFrame(pdf)  # created before cache is patched
        monkeypatch.setattr(type(sdf), "cache", reject)
        arrow, rows, removed = assert_same_as_pandas(spark_session, pdf, make_conf(resample=True))
        assert arrow._cached is None
        assert removed == ["C"]
        assert len(rows) == 40
        arrow.unpersist()  # nothing cached: a no-op


class TestArrowInheritedConfigChecks:
    def test_missing_required_params_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        conf = OmegaConf.create({"group_id": "unique_id", "date_col": "ds"})
        with pytest.raises(InvalidConfigurationError, match="Missing required parameters"):
            ArrowDataQualityChecks(sdf, conf, spark_session)

    def test_unsupported_frequency_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        with pytest.raises(InvalidConfigurationError, match="Unsupported frequency: X"):
            ArrowDataQualityChecks(sdf, make_conf(freq="X"), spark_session)

    def test_regressors_with_resampling_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A", x=[1.0] * 20))
        conf = make_conf(static_features=["x"], resample=True)
        checker = ArrowDataQualityChecks(sdf, conf, spark_session)
        with pytest.raises(InvalidConfigurationError, match="Resampling must be disabled"):
            checker.run()

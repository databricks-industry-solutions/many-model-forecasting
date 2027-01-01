"""Grouped Arrow checks: expected rows, removal reasons, serialization and caching."""

import io
import pickle
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from omegaconf import OmegaConf
from pyspark import cloudpickle
from pyspark.sql import types as T

from mmf_sa.data_quality_checks import (
    DataQualityChecks,
    DataQualityThresholds,
    ExternalRegressorValidator,
    build_group_checker,
)
from mmf_sa.exceptions import (
    EmptyDatasetError,
    InvalidConfigurationError,
    ParameterValidationError,
)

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
    return (
        df.toPandas()[columns].sort_values(["unique_id", "ds"]).reset_index(drop=True)
    )


def run_checks(spark, pdf, conf, prepare=lambda sdf: sdf, verbose=False):
    sdf = prepare(spark.createDataFrame(pdf))
    checker = DataQualityChecks(sdf, conf, spark)
    try:
        df, removed = checker.run(verbose=verbose)
        assert df.columns == sdf.columns
        assert df.dtypes == sdf.dtypes
        rows = to_sorted_pandas(df, list(pdf.columns))
        assert checker.metrics.total_groups == pdf.unique_id.nunique()
        assert (
            checker.metrics.removed_groups
            == len(removed)
            == sum(checker.metrics.removal_reasons.values())
        )
        assert sorted(rows.unique_id.unique()) == sorted(
            set(pdf.unique_id.dropna()) - set(removed)
        )
        return checker, rows, removed
    finally:
        checker.unpersist()


def make_checker(freq="D", max_date=datetime(2024, 1, 20), **overrides):
    conf = make_conf(freq=freq, **overrides)
    return build_group_checker(conf, DataQualityThresholds(), {}, max_date)


class TestGroupCheckerHelpers:
    def test_worker_does_not_import_mmf_or_driver_dependencies(self):
        """A GPU worker can deserialize and run the function without driver-only packages."""

        class WorkerUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.split(".")[0] in {"mmf_sa", "mlflow", "omegaconf", "antlr4"}:
                    raise AssertionError(f"Worker requires {module}.{name}")
                return super().find_class(module, name)

        conf = make_conf(dynamic_historical_numerical=["price"])
        checker = build_group_checker(
            conf,
            DataQualityThresholds(),
            ExternalRegressorValidator(conf).get_external_regressors(),
            datetime(2024, 1, 20),
        )
        worker = WorkerUnpickler(io.BytesIO(cloudpickle.dumps(checker))).load()
        data = make_series("A", price=1.0)
        assert (
            worker(pa.Table.from_pandas(data, preserve_index=False))[
                "__dq_reason"
            ].null_count
            == 20
        )
        data.loc[0, "price"] = np.nan
        assert worker(pa.Table.from_pandas(data, preserve_index=False))[
            "__dq_reason"
        ].to_pylist() == ["null values in dynamic historical numerical"]

    @pytest.mark.parametrize(
        "freq,start,end",
        [
            ("H", "2024-01-07 05:30", "2024-01-09 02:00"),
            ("D", "2024-01-18", "2024-01-20 13:45"),
            ("W", "2024-01-03", "2024-05-17"),
            ("M", "2024-01-03", "2024-05-17"),
            ("M", "2024-01-31", "2024-03-31"),
        ],
    )
    def test_date_grid(self, freq, start, end):
        # Feed the worker off-grid dates too, so it must select the correct boundaries.
        dates = pd.date_range(start, end, freq="h" if freq == "H" else "D")
        data = pa.table(
            {"unique_id": ["A"] * len(dates), "ds": dates, "y": np.ones(len(dates))}
        )
        worker = make_checker(freq, datetime.fromisoformat(end), train_predict_ratio=0)
        expected = pd.date_range(start, end, freq=PANDAS_FREQ[freq])
        np.testing.assert_array_equal(
            worker(data)["ds"].to_numpy(), expected.to_numpy()
        )

    def test_to_utc_preserves_instants(self):
        dates = pd.date_range(end=END, periods=20, tz="America/New_York")
        data = pa.table({"unique_id": ["A"] * 20, "ds": dates, "y": np.ones(20)})
        out = make_checker()(data)
        assert out["ds"].type.tz == "UTC"
        assert (
            out["ds"].cast(pa.int64()).to_pylist()
            == data["ds"].cast(pa.int64()).to_pylist()
        )

    def test_resampling_fills_typed_columns_on_leap_day(self):
        data = make_series("A", end="2024-03-05", flag=True, count=1, label="value")
        data = data[data.ds != "2024-02-29"]
        table = pa.Table.from_pandas(data, preserve_index=False)
        table = table.append_column(
            "amount", pa.array([1.5, float("nan"), None] + [1.0] * 16)
        )
        out = make_checker(resample=True, max_date=datetime(2024, 3, 5))(table)
        assert out["amount"].to_pylist()[:3] == [1.5, 0.0, 0.0]
        row = out.slice(14, 1).to_pylist()[0]
        assert row["ds"] == datetime(2024, 2, 29)
        assert row["flag"] is False
        assert row["count"] == 0
        assert row["label"] is None

    def test_group_checker_returns_marker_row_on_failure(self):
        table = pa.table(
            {
                "unique_id": ["B"] * 3,
                "ds": pa.array(
                    [datetime(2024, 1, d) for d in (18, 19, 20)], pa.timestamp("us")
                ),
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
                "ds": pa.array(
                    pd.date_range(end=END, periods=20).to_pydatetime(),
                    pa.timestamp("us"),
                ),
                "y": np.arange(1.0, 21),
            }
        )
        # A missing target makes the training check raise, not the entire Spark job.
        out = make_checker()(table.drop(["y"]))
        assert out["__dq_reason"].to_pylist() == [
            "error in training_period_length check"
        ]

    def test_group_checker_resamples_passing_group(self):
        days = [d for d in range(1, 21) if d != 10]  # 2024-01-10 missing
        table = pa.table(
            {
                "unique_id": ["A"] * len(days),
                "ds": pa.array(
                    [datetime(2024, 1, d) for d in days], pa.timestamp("us")
                ),
                "y": [float(d) for d in days],
            }
        )
        out = make_checker(resample=True)(table)
        assert out.num_rows == 20
        assert out["unique_id"].to_pylist() == ["A"] * 20
        assert out["y"][9].as_py() == 0.0  # gap filled with 0
        assert out["__dq_reason"].null_count == 20


def with_gaps(pdf, n):
    """Drop n rows from the middle of a series."""
    return pdf.drop(pdf.index[5 : 5 + n])


class TestDataQualityChecks:
    @pytest.mark.parametrize("kind", ["missing", "negative"])
    def test_threshold_is_strictly_greater_than_twenty_percent(
        self, spark_session, kind
    ):
        groups = []
        for n in (19, 20, 21):
            series = make_series(str(n), periods=100)
            if kind == "missing":
                series = with_gaps(series, n)
            else:
                series.loc[: n - 1, "y"] = -1.0
            groups.append(series)

        checker, rows, removed = run_checks(
            spark_session, pd.concat(groups), make_conf(resample=True)
        )
        assert removed == ["21"]
        assert checker.metrics.removal_reasons == {
            f"{kind} data ratio exceeds threshold (0.2)": 1
        }
        for uid in ("19", "20"):
            values = rows[rows.unique_id == uid].y
            assert len(values) == 100
            assert (values == (0 if kind == "missing" else -1)).sum() == int(uid)

    def test_null_and_nan_are_distinct_spark_inputs(self, spark_session):
        # Creating through pandas can convert NaN to SQL NULL before the checker runs.
        data = []
        for i, ts in enumerate(pd.date_range(end=END, periods=20).to_pydatetime()):
            data.append(("target", ts, [None, float("nan")][i] if i < 2 else 1.0, 2.0))
            data.append(("null", ts, 1.0, None if i == 0 else 2.0))
            data.append(("nan", ts, 1.0, float("nan") if i == 0 else 2.0))
        sdf = spark_session.createDataFrame(
            data, "unique_id string, ds timestamp, y double, x double"
        )
        checker = DataQualityChecks(
            sdf, make_conf(dynamic_historical_numerical=["x"]), spark_session
        )
        try:
            clean, removed = checker.run()
            assert removed == ["nan", "null"]
            assert checker.metrics.removal_reasons == {
                "null values in dynamic historical numerical": 2
            }
            assert [r.y for r in clean.orderBy("ds").collect()] == [0.0, 0.0] + [
                1.0
            ] * 18
        finally:
            checker.unpersist()

    @pytest.mark.parametrize("end", ["2024-03-17", "2024-11-10"])
    def test_daily_dst_preserves_local_midnights(self, spark_session, end):
        original = spark_session.conf.get("spark.sql.session.timeZone")
        spark_session.conf.set("spark.sql.session.timeZone", "America/New_York")
        try:
            pdf = make_series("A", end=end)
            _, rows, removed = run_checks(spark_session, pdf, make_conf())
            assert not removed
            pd.testing.assert_frame_equal(rows, pdf, check_dtype=False)
        finally:
            spark_session.conf.set("spark.sql.session.timeZone", original)

    def test_keeps_spark_dataframe(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        checker = DataQualityChecks(sdf, make_conf(), spark_session)
        assert checker.df is sdf

    def test_all_groups_pass(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B")])
        _, rows, removed = run_checks(spark_session, pdf, make_conf())
        assert removed == []
        pd.testing.assert_frame_equal(
            rows, pdf.reset_index(drop=True), check_dtype=False
        )

    @pytest.mark.parametrize(
        "bad_group, conf_overrides, reason",
        [
            (
                make_series("B", x=[np.nan] + [1.0] * 19),
                {"dynamic_historical_numerical": ["x"]},
                "null values in dynamic historical numerical",
            ),
            (make_series("B", periods=6), {}, "insufficient training data"),
            (
                with_gaps(make_series("B"), 1),
                {},
                "missing entries detected and resampling disabled",
            ),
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
        ids=[
            "null_regressor",
            "short_training",
            "missing_no_resample",
            "missing_ratio",
            "negative",
            "duplicate_dates",
        ],
    )
    def test_removal_reasons(self, spark_session, bad_group, conf_overrides, reason):
        good = make_series("A")
        if "x" in bad_group:
            good = good.assign(x=1.0)
        pdf = pd.concat([good, bad_group])
        arrow, rows, removed = run_checks(
            spark_session, pdf, make_conf(**conf_overrides)
        )
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {reason: 1}
        pd.testing.assert_frame_equal(rows, good, check_dtype=False)

    @pytest.mark.parametrize("resample", [False, True])
    def test_decimal_target(self, spark_session, resample):
        pdf = pd.concat(
            [
                make_series("A"),
                with_gaps(make_series("B"), 2) if resample else make_series("B"),
            ]
        )

        def prepare(sdf):
            return sdf.withColumn("y", sdf["y"].cast("decimal(10,2)"))

        _, rows, removed = run_checks(
            spark_session, pdf, make_conf(resample=resample), prepare
        )
        assert removed == []
        assert len(rows) == 40
        assert rows.y.iloc[0] == Decimal("1.00")
        assert rows.y.iloc[25:27].tolist() == (
            [Decimal("0.00")] * 2 if resample else [Decimal(6), Decimal(7)]
        )

    def test_one_null_date_keeps_series(self, spark_session):
        bad = make_series("B")
        bad.loc[bad.index[7], "ds"] = pd.NaT
        pdf = pd.concat([make_series("A"), bad])
        _, rows, removed = run_checks(spark_session, pdf, make_conf())
        assert removed == []
        assert set(rows["unique_id"]) == {"A", "B"}

    def test_two_null_dates_remove_series(self, spark_session):
        bad = make_series("B")
        bad.loc[bad.index[7:9], "ds"] = pd.NaT
        pdf = pd.concat([make_series("A"), bad])
        arrow, _, removed = run_checks(spark_session, pdf, make_conf())
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {"error in missing_entries check": 1}

    def test_nan_target_is_not_positive(self, spark_session):
        bad = make_series("B", periods=8).assign(
            y=lambda d: np.where(d.index < 6, np.nan, d.y)
        )
        pdf = pd.concat([make_series("A"), bad])
        arrow, _, removed = run_checks(spark_session, pdf, make_conf())
        assert removed == ["B"]
        assert arrow.metrics.removal_reasons == {"insufficient training data": 1}

    def test_resample_fills_gaps_with_zero(self, spark_session):
        pdf = pd.concat([make_series("A"), with_gaps(make_series("B"), 2)])
        _, rows, removed = run_checks(spark_session, pdf, make_conf(resample=True))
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
        _, rows, removed = run_checks(
            spark_session, pdf, make_conf(freq=freq, resample=True)
        )
        assert removed == ["C"]
        expected = make_series("B", freq=freq, end=end)
        expected.loc[5:6, "y"] = 0
        pd.testing.assert_frame_equal(
            rows[rows.unique_id == "B"].reset_index(drop=True),
            expected,
            check_dtype=False,
        )

    def test_non_utc_session_time_zone(self, spark_session):
        original = spark_session.conf.get("spark.sql.session.timeZone")
        spark_session.conf.set("spark.sql.session.timeZone", "America/New_York")
        try:
            pdf = pd.concat(
                [
                    make_series("A"),
                    with_gaps(make_series("B"), 2),
                    make_series("C", periods=6),
                ]
            )
            _, _, removed = run_checks(spark_session, pdf, make_conf(resample=True))
            assert removed == ["C"]
        finally:
            spark_session.conf.set("spark.sql.session.timeZone", original)

    def test_data_quality_check_disabled(self, spark_session):
        pdf = pd.concat(
            [make_series("A"), make_series("B", periods=3), make_series(None)]
        )
        sdf = spark_session.createDataFrame(pdf)
        checker = DataQualityChecks(
            sdf, make_conf(data_quality_check=False), spark_session
        )
        clean_df, removed = checker.run()
        assert removed == []
        assert clean_df.count() == len(pdf)
        assert dict(clean_df.dtypes)["ds"] == "timestamp"
        assert checker._cached is None

    def test_backtest_shorter_than_prediction_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        checker = DataQualityChecks(
            sdf, make_conf(backtest_length=1, prediction_length=3), spark_session
        )
        with pytest.raises(ParameterValidationError):
            checker.run()

    def test_all_groups_removed_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A", periods=3))
        checker = DataQualityChecks(sdf, make_conf(), spark_session)
        with pytest.raises(EmptyDatasetError):
            checker.run()
        assert checker._cached is None

    @pytest.mark.parametrize("data_quality_check", [True, False])
    def test_empty_input_raises(self, spark_session, data_quality_check):
        sdf = spark_session.createDataFrame(
            [], "unique_id string, ds timestamp, y double"
        )
        checker = DataQualityChecks(
            sdf, make_conf(data_quality_check=data_quality_check), spark_session
        )
        with pytest.raises(EmptyDatasetError):
            checker.run()

    @pytest.mark.parametrize(
        "with_removed_group", [False, True], ids=["none_removed", "one_removed"]
    )
    def test_null_group_ids_are_dropped(self, spark_session, with_removed_group):
        # Drop rows with a null group id and never report None in
        # `removed`: Forecaster filters scoring data with ~isin(removed), which
        # drops every row when None is in the list.
        nulls = make_series("A").assign(unique_id=None)
        parts = [make_series("A"), make_series("B"), nulls]
        if with_removed_group:
            parts.append(make_series("C", periods=6))
        pdf = pd.concat(parts)
        with patch("mmf_sa.data_quality_checks._logger") as logger:
            checker, rows, removed = run_checks(spark_session, pdf, make_conf())
        assert removed == (["C"] if with_removed_group else [])
        assert set(rows["unique_id"]) == {"A", "B"}
        assert len(rows) == 40
        assert checker.metrics.total_groups == (3 if with_removed_group else 2)
        logger.warning.assert_any_call(
            "Dropping 20 records with a null or NaN unique_id"
        )

    @pytest.mark.parametrize(
        "dtype,uid", [("float", 1.0), ("double", 1.0), ("string", "NaN"), ("int", 1)]
    )
    def test_missing_ids_do_not_extend_date_grid(self, spark_session, dtype, uid):
        dates = pd.date_range(end=END, periods=20).to_pydatetime()
        rows = [(uid, d, 1.0) for d in dates]
        rows.append((None, datetime(2024, 2, 1), 1.0))
        if dtype in ("float", "double"):
            rows.extend((float("nan"), d, 1.0) for d in dates)
            rows.append((float("nan"), datetime(2024, 2, 1), 1.0))
        sdf = spark_session.createDataFrame(
            rows, f"unique_id {dtype}, ds timestamp, y double"
        )
        checker = DataQualityChecks(sdf, make_conf(), spark_session)
        try:
            clean, removed = checker.run()
            assert removed == []
            assert checker.metrics.total_groups == 1
            assert [r.unique_id for r in clean.collect()] == [uid] * 20
        finally:
            checker.unpersist()

    @pytest.mark.parametrize("with_gap", [False, True])
    def test_preserves_metadata_and_safe_nullability(
        self, spark_session, with_gap, monkeypatch
    ):
        fields = [
            ("unique_id", T.StringType()),
            ("ds", T.DateType()),
            ("y", T.DoubleType()),
            ("quantity", T.IntegerType()),
            ("promo", T.BooleanType()),
            ("label", T.StringType()),
        ]
        schema = T.StructType(
            [
                T.StructField(name, dtype, False, {"comment": name})
                for name, dtype in fields
            ]
        )
        rows = [
            ("A", ts.date(), 1.0, 5, True, "blue")
            for ts in pd.date_range(end=END, periods=20)
            if not with_gap or ts.day != 10
        ]
        sdf = spark_session.createDataFrame(rows, schema)
        checker = DataQualityChecks(sdf, make_conf(resample=with_gap), spark_session)
        # Inspect the actual Arrow output before Spark's cache can relax nullability.
        cache = type(sdf).cache
        before_cache = {}

        def record_schema(df):
            before_cache.update({field.name: field for field in df.schema})
            return cache(df)

        monkeypatch.setattr(type(sdf), "cache", record_schema)
        try:
            clean, removed = checker.run()
            assert removed == []
            assert clean.columns == sdf.columns
            clean_schema = clean.schema
            for field in schema:
                out = clean_schema[field.name]
                assert before_cache[field.name].nullable == (field.name == "label")
                assert out.metadata == field.metadata
                assert out.dataType == (
                    T.TimestampType() if field.name == "ds" else field.dataType
                )
            result = clean.orderBy("ds").collect()
            assert len(result) == 20
            assert tuple(result[9])[2:] == (
                (0.0, 0, False, None) if with_gap else (1.0, 5, True, "blue")
            )
        finally:
            checker.unpersist()

        # Compare with a plain Spark cache read: Standard v6 can widen every
        # field to nullable even without MMF, whereas classic preserves flags.
        reference = cache(sdf)
        try:
            reference.collect()
            cached_schema = reference.select("*").schema
            for out in clean_schema:
                assert out.nullable == (
                    out.name == "label" or cached_schema[out.name].nullable
                )
        finally:
            reference.unpersist()

    def test_verbose_run_matches_and_logs(self, spark_session):
        pdf = pd.concat(
            [make_series("A"), make_series("B"), make_series("C", periods=6)]
        )
        _, quiet, removed = run_checks(spark_session, pdf, make_conf())
        with patch("mmf_sa.data_quality_checks._logger") as logger:
            _, verbose, verbose_removed = run_checks(
                spark_session, pdf, make_conf(), verbose=True
            )
        assert verbose_removed == removed == ["C"]
        pd.testing.assert_frame_equal(verbose, quiet)
        logger.info.assert_any_call("Initial dataset: 46 records across 3 groups")
        logger.info.assert_any_call("  - Initial groups: 3")
        logger.info.assert_any_call("  - Final groups: 2")
        logger.info.assert_any_call("  - Removed groups: 1 (33.3%)")
        logger.info.assert_any_call("    * insufficient training data: 1 (100.0%)")
        logger.info.assert_any_call(
            "Data quality checks completed successfully. Final dataset: 40 records across 2 groups"
        )


class TestArrowCaching:
    def test_releases_cache_on_collection_error(self, spark_session):
        checker = DataQualityChecks(
            spark_session.createDataFrame(make_series("A")), make_conf(), spark_session
        )
        with (
            patch.object(
                checker,
                "_collect_results",
                side_effect=RuntimeError("collection failed"),
            ),
            pytest.raises(RuntimeError, match="collection failed"),
        ):
            checker.run()
        assert checker._cached is None

    def test_run_caches_until_unpersist(self, spark_session):
        pdf = pd.concat([make_series("A"), make_series("B", periods=6)])
        checker = DataQualityChecks(
            spark_session.createDataFrame(pdf), make_conf(), spark_session
        )
        clean_df, removed = checker.run()
        cached = checker._cached
        try:
            assert cached is not None and cached.is_cached
            assert removed == ["B"]
            assert clean_df.count() == 20
        finally:
            checker.unpersist()
        assert not cached.is_cached and checker._cached is None

    def test_same_results_when_cache_is_unsupported(self, spark_session, monkeypatch):
        """Serverless before environment 5 rejects cache(): the output stays lazy."""

        def reject(self, *args, **kwargs):
            raise RuntimeError(
                "[NOT_SUPPORTED_WITH_SERVERLESS] PERSIST TABLE is not supported on serverless compute"
            )

        pdf = pd.concat(
            [
                make_series("A"),
                with_gaps(make_series("B"), 2),
                make_series("C", periods=6),
            ]
        )
        sdf = spark_session.createDataFrame(pdf)  # created before cache is patched
        monkeypatch.setattr(type(sdf), "cache", reject)
        checker = DataQualityChecks(sdf, make_conf(resample=True), spark_session)
        clean, removed = checker.run()
        assert checker._cached is None
        assert removed == ["C"]
        assert clean.count() == 40
        checker.unpersist()  # nothing cached: a no-op


class TestConfigChecks:
    def test_no_grouped_arrow_support(self, spark_session, monkeypatch):
        sdf = spark_session.createDataFrame(make_series("A"))
        monkeypatch.setattr(type(sdf.groupBy("unique_id")), "applyInArrow", None)
        with pytest.raises(InvalidConfigurationError, match="Spark 4.0"):
            DataQualityChecks(sdf, make_conf(), spark_session).run()

    def test_missing_required_params_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        conf = OmegaConf.create({"group_id": "unique_id", "date_col": "ds"})
        with pytest.raises(
            InvalidConfigurationError, match="Missing required parameters"
        ):
            DataQualityChecks(sdf, conf, spark_session)

    def test_unsupported_frequency_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A"))
        with pytest.raises(InvalidConfigurationError, match="Unsupported frequency: X"):
            DataQualityChecks(sdf, make_conf(freq="X"), spark_session)

    def test_regressors_with_resampling_raises(self, spark_session):
        sdf = spark_session.createDataFrame(make_series("A", x=[1.0] * 20))
        conf = make_conf(static_features=["x"], resample=True)
        checker = DataQualityChecks(sdf, conf, spark_session)
        with pytest.raises(
            InvalidConfigurationError, match="Resampling must be disabled"
        ):
            checker.run()

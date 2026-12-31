"""
Arrow implementation of DataQualityChecks.

Runs the same checks, in the same order, with the same thresholds and removal
reasons as the pandas version in ``mmf_sa.data_quality_checks``, but the
per-group checks run distributed via ``groupBy(group_id).applyInArrow`` with
pyarrow + numpy, so no data is converted to pandas.

The UDF returns the processed rows of a passing group, or a single marker row
carrying the removal reason for a failing group. The driver only collects one
(group_id, reason) row per group to build the metrics.
"""
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyspark
from dateutil.relativedelta import relativedelta
from pyspark.sql import functions as F
from pyspark.sql import types as T

from mmf_sa.data_quality_checks import (
    DEFAULT_MIN_TRAIN_PREDICT_RATIO,
    DataQualityChecks,
    DataQualityMetrics,
    SupportedFrequencies,
)
from mmf_sa.exceptions import DataQualityError, EmptyDatasetError

_logger = logging.getLogger(__name__)

_REASON = "__dq_reason"
_FREQ_UNITS = {"H": "hours", "D": "days", "W": "weeks", "M": "months"}


def _fill_zero(arr: pa.Array) -> pa.Array:
    """Arrow equivalent of pandas fillna(0) for numeric/boolean columns (NaN included)."""
    typ = arr.type
    if pa.types.is_floating(typ):
        zero = pa.scalar(0, typ)
        return pc.fill_null(pc.if_else(pc.is_nan(arr), zero, arr), zero)
    if pa.types.is_integer(typ) or pa.types.is_decimal(typ):
        # pa.scalar(0, typ), not pc.cast: casting an int64 zero to a decimal
        # needs precision >= 21, so it fails for e.g. DECIMAL(10, 2)
        return pc.fill_null(arr, pa.scalar(0, typ))
    if pa.types.is_boolean(typ):
        return pc.fill_null(arr, False)
    return arr


def _to_utc(table: pa.Table) -> pa.Table:
    """
    Spark passes tz-aware timestamps in the session time zone but expects them
    back as UTC; relabelling the time zone keeps the same instants.
    """
    schema = pa.schema(
        [
            field.with_type(pa.timestamp(field.type.unit, tz="UTC"))
            if pa.types.is_timestamp(field.type) and field.type.tz
            else field
            for field in table.schema
        ]
    )
    return table.cast(schema)


@dataclass(frozen=True)
class _GroupChecker:
    """
    Per-group checks, run on the executors by applyInArrow.

    Separate from ArrowDataQualityChecks because Spark pickles the UDF: this
    holds only plain config values, while the driver class holds a Spark
    DataFrame, which cannot be pickled.
    """

    group_col: str
    date_col: str
    target_col: str
    freq: str
    resample: bool
    backtest_offset: relativedelta
    required_points: float
    missing_threshold: float
    negative_threshold: float
    regressors: Dict[str, List[str]]
    max_date: datetime  # naive wall-clock time in the session time zone

    @classmethod
    def from_conf(cls, conf, thresholds, regressors, max_date) -> "_GroupChecker":
        return cls(
            group_col=conf["group_id"],
            date_col=conf["date_col"],
            target_col=conf["target"],
            freq=conf["freq"],
            resample=bool(conf.get("resample")),
            backtest_offset=relativedelta(**{_FREQ_UNITS[conf["freq"]]: int(conf["backtest_length"])}),
            required_points=
                conf.get("train_predict_ratio", DEFAULT_MIN_TRAIN_PREDICT_RATIO) * conf["prediction_length"],
            missing_threshold=thresholds.missing_data_threshold,
            negative_threshold=thresholds.negative_data_threshold,
            regressors={regressor_type: list(features) for regressor_type, features in regressors.items()},
            max_date=max_date,
        )

    def __call__(self, table: pa.Table) -> pa.Table:
        """pyarrow port of DataQualityChecks._run_group_checks for one group."""
        return _to_utc(self._check(table))

    def _check(self, table: pa.Table) -> pa.Table:
        # As in pandas, an exception in a check removes the group as
        # "error in <check> check" instead of failing the job.
        dates = self._local_dates(table)
        try:
            reason = self._null_regressors(table)
        except Exception as err:
            return self._error(table, "external_regressor_nulls", err)
        if reason:
            return self._fail(table, reason)

        try:
            reason = self._short_training(table, dates)
        except Exception as err:
            return self._error(table, "training_period_length", err)
        if reason:
            return self._fail(table, reason)

        try:
            hourly = self.freq == SupportedFrequencies.HOURLY.value
            norm = dates if hourly else pc.floor_temporal(dates, unit="day")
            # pandas reindex drops a row with a null date, but raises on duplicate
            # labels, and two null dates (NaT) count as duplicates
            if pc.count_distinct(norm, mode="all").as_py() < table.num_rows:
                return self._fail(table, "error in missing_entries check")

            grid = self._date_grid(pc.min(norm).as_py(), norm.type)
            # Compared with all rows, null dates included, as pandas does
            reason = self._missing(len(grid), table.num_rows)
            if reason:
                return self._fail(table, reason)
            resampled = self._resample(table, norm, grid)
        except Exception as err:
            return self._error(table, "missing_entries", err)

        # Outside a try, as in pandas
        reason = self._negative(resampled)
        if reason:
            return self._fail(table, reason)
        return resampled.append_column(_REASON, pa.nulls(len(grid), pa.string()))

    def _error(self, table: pa.Table, check: str, err: Exception) -> pa.Table:
        _logger.error(f"Error in {check} check for group {table[self.group_col][0]}: {err}")
        return self._fail(table, f"error in {check} check")

    @staticmethod
    def _fail(table: pa.Table, reason: str) -> pa.Table:
        """One marker row carrying the removal reason."""
        return table.slice(0, 1).append_column(_REASON, pa.array([reason], pa.string()))

    def _local_dates(self, table: pa.Table) -> pa.Array:
        """Dates as naive wall-clock times in the session time zone (what pandas sees)."""
        dates = table[self.date_col].combine_chunks()
        return pc.local_timestamp(dates) if dates.type.tz else dates

    def _null_regressors(self, table: pa.Table) -> Optional[str]:
        """Nulls, including NaN as in pandas isnull(), in external regressors."""
        for regressor_type, features in self.regressors.items():
            if any(pc.any(pc.is_null(table[feature], nan_is_null=True)).as_py() for feature in features):
                return f"null values in {regressor_type.replace('_', ' ')}"
        return None

    def _short_training(self, table: pa.Table, dates: pa.Array) -> Optional[str]:
        """Too few positive points before max(positive date) - backtest_length."""
        target = table[self.target_col].combine_chunks()
        positive = pc.fill_null(pc.greater(target, 0), False)  # NaN > 0 is False, as in pandas
        pos_dates = pc.filter(dates, positive)
        points = 0
        if len(pos_dates):
            split = pa.scalar(pc.max(pos_dates).as_py() - self.backtest_offset, dates.type)
            points = pc.sum(pc.and_(positive, pc.less(dates, split))).as_py() or 0
        return "insufficient training data" if points < self.required_points else None

    def _missing(self, expected: int, actual: int) -> Optional[str]:
        if expected <= actual:
            return None
        if not self.resample:
            return "missing entries detected and resampling disabled"
        if (expected - actual) / expected > self.missing_threshold:
            return f"missing data ratio exceeds threshold ({self.missing_threshold})"
        return None

    def _negative(self, resampled: pa.Table) -> Optional[str]:
        num_rows = resampled.num_rows
        negatives = pc.sum(pc.less(resampled[self.target_col], 0)).as_py() or 0
        if num_rows == 0 or negatives / num_rows > self.negative_threshold:
            return f"negative data ratio exceeds threshold ({self.negative_threshold})"
        return None

    def _date_grid(self, start: datetime, type_: pa.DataType) -> pa.Array:
        """Expected dates from start to max_date, equal to pd.date_range for H/D/W/ME."""
        start_ts, end_ts = np.datetime64(start, "us"), np.datetime64(self.max_date, "us")
        if self.freq == SupportedFrequencies.HOURLY.value:
            return pa.array(
                np.arange(start_ts, end_ts + np.timedelta64(1, "us"), np.timedelta64(1, "h")), type_
            )

        # also normalizes max_date
        start_day, end_day = start_ts.astype("datetime64[D]"), end_ts.astype("datetime64[D]")
        if self.freq == SupportedFrequencies.DAILY.value:
            days = np.arange(start_day, end_day + 1)
        elif self.freq == SupportedFrequencies.WEEKLY.value:
            # pandas "W" == W-SUN; 1970-01-01 was a Thursday -> weekday = (days + 3) % 7, Sunday = 6
            weekday = (start_day.astype(np.int64) + 3) % 7
            days = np.arange(start_day + np.timedelta64((6 - weekday) % 7, "D"), end_day + 1, 7)
        else:  # MONTHLY -> month ends ("ME")
            months = np.arange(start_day.astype("datetime64[M]"), end_day.astype("datetime64[M]") + 1)
            days = (months + 1).astype("datetime64[D]") - 1
            days = days[(days >= start_day) & (days <= end_day)]
        return pa.array(days.astype("datetime64[us]"), type_)

    def _resample(self, table: pa.Table, norm: pa.Array, grid: pa.Array) -> pa.Table:
        """pandas reindex + fillna(0): off-grid rows are dropped, gaps become zero-filled rows."""
        taken = table.take(pc.index_in(grid, value_set=norm))
        date_type = table.schema.field(self.date_col).type
        dates = grid
        if date_type.tz:
            dates = pc.assume_timezone(grid, date_type.tz, ambiguous="earliest", nonexistent="earliest")

        def column(name: str) -> pa.Array:
            if name == self.group_col:
                return pa.repeat(table[name][0], len(grid))
            if name == self.date_col:
                return dates.cast(date_type)
            return _fill_zero(taken[name].combine_chunks())

        return pa.table({name: column(name) for name in table.column_names})


class ArrowDataQualityChecks(DataQualityChecks):
    """
    DataQualityChecks with the per-group checks distributed via applyInArrow.

    Mandatory checks: backtest length and external regressor / resample config.
    Optional per-group checks (data_quality_check=True); the first failing
    check determines the removal reason:
      1. Nulls in external regressors
      2. Training period length
      3. Missing entries (resampled to the full date grid and filled with 0)
      4. Negative entries ratio (on the resampled data)

    run() caches the per-group results, so the checks run once even though
    callers read clean_df several times (logging, then every model's evaluate
    and score). Where caching is not supported (serverless before environment
    version 5), clean_df stays lazy. Call unpersist() once clean_df is no longer
    needed; using clean_df after that raises on serverless.
    """

    _cached: Optional[pyspark.sql.DataFrame] = None

    def unpersist(self) -> None:
        """Release the results cached by run(); clean_df must not be used afterwards."""
        if self._cached is not None:
            self._cached.unpersist()
            self._cached = None

    def _convert_to_pandas(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Keep the Spark DataFrame: the checks run distributed, not on the driver."""
        return df

    @staticmethod
    def _raise_empty():
        error_msg = "No time series passed the data quality checks"
        _logger.error(error_msg)
        raise EmptyDatasetError(error_msg)

    def run(self, verbose: bool = False) -> Tuple[pyspark.sql.DataFrame, List[str]]:
        """
        Run data quality checks.

        Returns:
            Tuple of (clean_df, removed_groups):
                - clean_df: Spark DataFrame with time series that passed all checks
                - removed_groups: sorted list of group IDs that were removed
        """
        self.unpersist()  # results of a previous run
        group_col, date_col = self.conf["group_id"], self.conf["date_col"]
        if verbose:
            _logger.info("Starting data quality checks...")

        try:
            df = self.df.withColumn(date_col, F.col(date_col).cast("timestamp"))
        except Exception as err:
            _logger.error(f"Failed to prepare data: {err}")
            raise DataQualityError(f"Data preparation failed: {err}")

        if verbose:
            stats = df.agg(
                F.count("*").alias("num_records"), F.countDistinct(group_col).alias("num_groups")
            ).first()
            _logger.info(
                f"Initial dataset: {stats['num_records']} records across {stats['num_groups']} groups"
            )
            _logger.info("Running mandatory configuration checks...")
        self._validate_external_regressors()
        self._validate_backtest_length()

        if not self.conf.get("data_quality_check", False):
            if verbose:
                _logger.info("Skipping detailed data quality checks (data_quality_check=False)")
            if df.isEmpty():
                self._raise_empty()
            return df, []

        if verbose:
            _logger.info("Running optional data quality checks...")
        # Rows without a group id belong to no series: they are dropped and not
        # reported in `removed` (a None there would make callers' `~isin(removed)`
        # filters drop every row). Same as DataQualityChecks.
        has_group = F.col(group_col).isNotNull()
        # Global max date (casting to string uses the session time zone, which is
        # how the UDF sees timestamps after local_timestamp()) and null-group count
        # in one pass.
        max_date, null_records = df.agg(
            F.max(F.when(has_group, F.col(date_col))).cast("string"),
            F.count_if(~has_group),
        ).first()
        if null_records:
            _logger.warning(f"Dropping {null_records} records with a null {group_col}")
        df = df.filter(has_group)
        if max_date is None:
            self._raise_empty()

        checker = _GroupChecker.from_conf(
            self.conf,
            self.thresholds,
            self.regressor_validator.get_external_regressors(),
            datetime.fromisoformat(max_date),
        )
        schema = T.StructType(
            [T.StructField(field.name, field.dataType) for field in df.schema]
            + [T.StructField(_REASON, T.StringType())]
        )
        # A lambda, not the checker itself or functools.partial: Spark 4.1's
        # applyInArrow fails inferring the UDF type from their signatures.
        out = df.groupBy(group_col).applyInArrow(lambda table: checker(table), schema)
        # Cached: read below for the reasons and again by every consumer of clean_df.
        # Serverless before environment version 5 rejects it ([NOT_SUPPORTED_WITH_SERVERLESS]
        # PERSIST TABLE); there out stays lazy, with the same results, recomputed by each action.
        try:
            out = self._cached = out.cache()
        except Exception as err:
            _logger.debug(f"Not caching the data quality output ({type(err).__name__}: {err})")

        # One (group, reason) row per group; reason is null for groups that passed
        reasons = {
            row[group_col]: row[_REASON]
            for row in out.groupBy(group_col)
            .agg(F.first(_REASON, ignorenulls=True).alias(_REASON))
            .collect()
        }
        removed = sorted(group for group, reason in reasons.items() if reason)
        self.metrics = DataQualityMetrics(
            total_groups=len(reasons),
            removed_groups=len(removed),
            removal_reasons=dict(Counter(reason for reason in reasons.values() if reason)),
        )

        final_groups = set(reasons) - set(removed)
        if not final_groups:
            self.unpersist()
            self._raise_empty()

        clean_df = out.filter(F.col(_REASON).isNull()).drop(_REASON)
        if verbose:
            self._log_quality_metrics(set(reasons), final_groups, removed)
            _logger.info(
                f"Data quality checks completed successfully. "
                f"Final dataset: {clean_df.count()} records across {len(final_groups)} groups"
            )
        return clean_df, removed

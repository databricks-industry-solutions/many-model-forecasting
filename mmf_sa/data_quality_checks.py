"""Distributed time-series validation with Spark's grouped Arrow API."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dateutil.relativedelta import relativedelta
from omegaconf import DictConfig
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from mmf_sa.exceptions import (
    DataQualityError,
    EmptyDatasetError,
    InvalidConfigurationError,
    ParameterValidationError,
)

_logger = logging.getLogger(__name__)
_REASON = "__dq_reason"
_FREQ_UNITS = {"H": "hours", "D": "days", "W": "weeks", "M": "months"}


class SupportedFrequencies(Enum):
    """Supported time series frequencies."""

    HOURLY = "H"
    DAILY = "D"
    WEEKLY = "W"
    MONTHLY = "M"


class ExternalRegressorTypes(Enum):
    """Types of external regressors."""

    STATIC_FEATURES = "static_features"
    DYNAMIC_FUTURE_NUMERICAL = "dynamic_future_numerical"
    DYNAMIC_FUTURE_CATEGORICAL = "dynamic_future_categorical"
    DYNAMIC_HISTORICAL_NUMERICAL = "dynamic_historical_numerical"
    DYNAMIC_HISTORICAL_CATEGORICAL = "dynamic_historical_categorical"


# Default thresholds
DEFAULT_MISSING_DATA_THRESHOLD = 0.2
DEFAULT_NEGATIVE_DATA_THRESHOLD = 0.2
DEFAULT_MIN_TRAIN_PREDICT_RATIO = 1.0


@dataclass
class DataQualityThresholds:
    """Configuration class for data quality check thresholds."""

    missing_data_threshold: float = DEFAULT_MISSING_DATA_THRESHOLD
    negative_data_threshold: float = DEFAULT_NEGATIVE_DATA_THRESHOLD
    min_train_predict_ratio: float = DEFAULT_MIN_TRAIN_PREDICT_RATIO

    def __post_init__(self):
        """Validate threshold values."""
        self._validate_thresholds()

    def _validate_thresholds(self):
        """Validate all threshold values."""
        if not (0 <= self.missing_data_threshold <= 1):
            raise ParameterValidationError(
                f"missing_data_threshold must be between 0 and 1, got {self.missing_data_threshold}"
            )
        if not (0 <= self.negative_data_threshold <= 1):
            raise ParameterValidationError(
                f"negative_data_threshold must be between 0 and 1, got {self.negative_data_threshold}"
            )
        if self.min_train_predict_ratio < 0:
            raise ParameterValidationError(
                f"min_train_predict_ratio must be non-negative, got {self.min_train_predict_ratio}"
            )


@dataclass
class DataQualityMetrics:
    """Data structure to track data quality metrics."""

    total_groups: int = 0
    removed_groups: int = 0
    removal_reasons: dict[str, int] = field(default_factory=dict)

    def add_removal_reason(self, reason: str, count: int = 1):
        """Add a removal reason with count."""
        self.removal_reasons[reason] = self.removal_reasons.get(reason, 0) + count

    def get_removal_rate(self) -> float:
        """Get the removal rate as a percentage."""
        if self.total_groups == 0:
            return 0.0
        return (self.removed_groups / self.total_groups) * 100


class ExternalRegressorValidator:
    """Validator for external regressors."""

    def __init__(self, conf: DictConfig):
        self.conf = conf
        self.regressor_types = [e.value for e in ExternalRegressorTypes]

    def get_external_regressors(self) -> dict[str, list[str]]:
        """Get all external regressors from configuration."""
        external_regressors = {}
        for regressor_type in self.regressor_types:
            regressors = self.conf.get(regressor_type, None)
            if regressors:
                external_regressors[regressor_type] = regressors
        return external_regressors

    def has_external_regressors(self) -> bool:
        """Check if any external regressors are configured."""
        return any(
            self.conf.get(regressor_type, None)
            for regressor_type in self.regressor_types
        )

    def validate_resampling_compatibility(self):
        """Validate that resampling is disabled when external regressors are provided."""
        if self.has_external_regressors():
            _logger.info(
                "External regressors detected, checking resampling configuration"
            )
            if self.conf.get("resample"):
                error_msg = (
                    "Resampling must be disabled when external regressors are provided"
                )
                _logger.error(error_msg)
                raise InvalidConfigurationError(error_msg)
            _logger.info("External regressors configuration validation passed")
        else:
            _logger.debug("No external regressors detected")


def build_group_checker(
    conf: DictConfig,
    thresholds: DataQualityThresholds,
    regressors: dict[str, list[str]],
    max_date: datetime,
) -> Callable[[pa.Table], pa.Table]:
    """Build a worker function that needs only Arrow, NumPy and dateutil.

    Keep all helpers nested: cloudpickle ships them by value. Referencing an
    MMF class or module-level helper here would make workers import mmf_sa
    and its driver-only dependencies (notably OmegaConf on serverless GPU).
    """
    group_col = conf["group_id"]
    date_col = conf["date_col"]
    target_col = conf["target"]
    freq = conf["freq"]
    resample = bool(conf.get("resample"))
    backtest_offset = relativedelta(**{_FREQ_UNITS[freq]: int(conf["backtest_length"])})
    required_points = (
        conf.get("train_predict_ratio", thresholds.min_train_predict_ratio)
        * conf["prediction_length"]
    )
    missing_threshold = thresholds.missing_data_threshold
    negative_threshold = thresholds.negative_data_threshold
    regressors = {kind: list(features) for kind, features in regressors.items()}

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

    def _check(table: pa.Table) -> pa.Table:
        dates = _local_dates(table)
        try:
            reason = _null_regressors(table)
        except Exception as err:  # noqa: BLE001 - a failed check rejects this series only
            return _error(table, "external_regressor_nulls", err)
        if reason:
            return _fail(table, reason)

        try:
            reason = _short_training(table, dates)
        except Exception as err:  # noqa: BLE001 - a failed check rejects this series only
            return _error(table, "training_period_length", err)
        if reason:
            return _fail(table, reason)

        try:
            hourly = freq == "H"
            norm = dates if hourly else pc.floor_temporal(dates, unit="day")
            # pandas reindex drops a row with a null date, but raises on duplicate
            # labels, and two null dates (NaT) count as duplicates
            if pc.count_distinct(norm, mode="all").as_py() < table.num_rows:
                return _fail(table, "error in missing_entries check")

            grid = _date_grid(pc.min(norm).as_py(), norm.type)
            # Compared with all rows, null dates included, as pandas does
            reason = _missing(len(grid), table.num_rows)
            if reason:
                return _fail(table, reason)
            resampled = _resample(table, norm, grid)
        except Exception as err:  # noqa: BLE001 - a failed check rejects this series only
            return _error(table, "missing_entries", err)

        reason = _negative(resampled)
        if reason:
            return _fail(table, reason)
        return resampled.append_column(_REASON, pa.nulls(len(grid), pa.string()))

    def _error(table: pa.Table, check: str, err: Exception) -> pa.Table:
        logging.getLogger(__name__).error(
            f"Error in {check} check for group {table[group_col][0]}: {err}"
        )
        return _fail(table, f"error in {check} check")

    def _fail(table: pa.Table, reason: str) -> pa.Table:
        """One marker row carrying the removal reason."""
        return table.slice(0, 1).append_column(_REASON, pa.array([reason], pa.string()))

    def _local_dates(table: pa.Table) -> pa.Array:
        """Dates as naive wall-clock times in the session time zone (what pandas sees)."""
        dates = table[date_col].combine_chunks()
        return pc.local_timestamp(dates) if dates.type.tz else dates

    def _null_regressors(table: pa.Table) -> str | None:
        """Nulls, including NaN as in pandas isnull(), in external regressors."""
        for regressor_type, features in regressors.items():
            if any(
                pc.any(pc.is_null(table[feature], nan_is_null=True)).as_py()
                for feature in features
            ):
                return f"null values in {regressor_type.replace('_', ' ')}"
        return None

    def _short_training(table: pa.Table, dates: pa.Array) -> str | None:
        """Too few positive points before max(positive date) - backtest_length."""
        target = table[target_col].combine_chunks()
        positive = pc.fill_null(
            pc.greater(target, 0), False
        )  # NaN > 0 is False, as in pandas
        pos_dates = pc.filter(dates, positive)
        points = 0
        if len(pos_dates):
            split = pa.scalar(pc.max(pos_dates).as_py() - backtest_offset, dates.type)
            points = pc.sum(pc.and_(positive, pc.less(dates, split))).as_py() or 0
        return "insufficient training data" if points < required_points else None

    def _missing(expected: int, actual: int) -> str | None:
        if expected <= actual:
            return None
        if not resample:
            return "missing entries detected and resampling disabled"
        if (expected - actual) / expected > missing_threshold:
            return f"missing data ratio exceeds threshold ({missing_threshold})"
        return None

    def _negative(resampled: pa.Table) -> str | None:
        num_rows = resampled.num_rows
        negatives = pc.sum(pc.less(resampled[target_col], 0)).as_py() or 0
        if num_rows == 0 or negatives / num_rows > negative_threshold:
            return f"negative data ratio exceeds threshold ({negative_threshold})"
        return None

    def _date_grid(start: datetime, type_: pa.DataType) -> pa.Array:
        """Expected dates from start to max_date, equal to pd.date_range for H/D/W/ME."""
        start_ts, end_ts = np.datetime64(start, "us"), np.datetime64(max_date, "us")
        if freq == "H":
            return pa.array(
                np.arange(
                    start_ts, end_ts + np.timedelta64(1, "us"), np.timedelta64(1, "h")
                ),
                type_,
            )

        # also normalizes max_date
        start_day, end_day = (
            start_ts.astype("datetime64[D]"),
            end_ts.astype("datetime64[D]"),
        )
        if freq == "D":
            days = np.arange(start_day, end_day + 1)
        elif freq == "W":
            # pandas "W" == W-SUN; 1970-01-01 was a Thursday -> weekday = (days + 3) % 7, Sunday = 6
            weekday = (start_day.astype(np.int64) + 3) % 7
            days = np.arange(
                start_day + np.timedelta64((6 - weekday) % 7, "D"), end_day + 1, 7
            )
        else:  # MONTHLY -> month ends ("ME")
            months = np.arange(
                start_day.astype("datetime64[M]"), end_day.astype("datetime64[M]") + 1
            )
            days = (months + 1).astype("datetime64[D]") - 1
            days = days[(days >= start_day) & (days <= end_day)]
        return pa.array(days.astype("datetime64[us]"), type_)

    def _resample(table: pa.Table, norm: pa.Array, grid: pa.Array) -> pa.Table:
        """pandas reindex + fillna(0): off-grid rows are dropped, gaps become zero-filled rows."""
        taken = table.take(pc.index_in(grid, value_set=norm))
        date_type = table.schema.field(date_col).type
        dates = grid
        if date_type.tz:
            dates = pc.assume_timezone(
                grid, date_type.tz, ambiguous="earliest", nonexistent="earliest"
            )

        def column(name: str) -> pa.Array:
            if name == group_col:
                return pa.repeat(table[name][0], len(grid))
            if name == date_col:
                return dates.cast(date_type)
            return _fill_zero(taken[name].combine_chunks())

        return pa.table({name: column(name) for name in table.column_names})

    # An unannotated single argument works with Spark 4.0 and 4.1 UDF inference.
    def check_group(table):
        return _to_utc(_check(table))

    return check_group


class DataQualityChecks:
    """Validate the configuration and optionally clean each series on Spark workers.

    A series is removed on its first failed check: null regressors, insufficient
    training history, missing entries, or excessive negatives after resampling.
    Call unpersist() after consuming the result. Forecaster.evaluate_score() does this automatically.
    """

    def __init__(
        self,
        df: DataFrame,
        conf: DictConfig,
        spark: SparkSession | None = None,
        thresholds: DataQualityThresholds | None = None,
    ):
        self.df = df
        self.conf = conf
        self.spark = spark
        self.thresholds = thresholds or DataQualityThresholds()
        self.metrics = DataQualityMetrics()
        self.regressor_validator = ExternalRegressorValidator(conf)

        self._cached: DataFrame | None = None
        self._validate_configuration()

    def _validate_configuration(self):
        """Validate essential configuration parameters."""
        required_params = [
            "group_id",
            "date_col",
            "target",
            "freq",
            "backtest_length",
            "prediction_length",
        ]

        missing_params = [param for param in required_params if param not in self.conf]
        if missing_params:
            raise InvalidConfigurationError(
                f"Missing required parameters: {missing_params}"
            )

        # Validate frequency
        try:
            SupportedFrequencies(self.conf["freq"])
        except ValueError:
            raise InvalidConfigurationError(
                f"Unsupported frequency: {self.conf['freq']}"
            )

    def _validate_backtest_length(self):
        """
        Validate that backtest_length contains at least one prediction_length.
        This is a mandatory check regardless of data_quality_check setting.

        Raises:
            ParameterValidationError: If backtest length is shorter than prediction length
        """
        backtest_length = self.conf["backtest_length"]
        prediction_length = self.conf["prediction_length"]

        _logger.debug(
            f"Checking backtest length: {backtest_length} vs prediction length: {prediction_length}"
        )

        if backtest_length < prediction_length:
            error_msg = (
                f"Backtest length ({backtest_length}) is shorter than "
                f"prediction length ({prediction_length})"
            )
            _logger.error(error_msg)
            raise ParameterValidationError(error_msg)

    def unpersist(self) -> None:
        """Release the results cached by run(); clean_df must not be used afterwards."""
        if self._cached is not None:
            self._cached.unpersist()
            self._cached = None

    @staticmethod
    def _raise_empty():
        error_msg = "No time series passed the data quality checks"
        _logger.error(error_msg)
        raise EmptyDatasetError(error_msg)

    def run(self, verbose: bool = False) -> tuple[DataFrame, list[str]]:
        """
        Run data quality checks.

        Returns:
            Tuple of (clean_df, removed_groups):
                - clean_df: Spark DataFrame with time series that passed all checks
                - removed_groups: sorted list of group IDs that were removed
        """
        self.unpersist()
        self.metrics = DataQualityMetrics()
        group_col, date_col = self.conf["group_id"], self.conf["date_col"]
        if verbose:
            _logger.info("Starting data quality checks...")

        try:
            df = self.df
            date_field = df.schema[date_col]
            if not isinstance(date_field.dataType, T.TimestampType):
                df = df.withColumn(date_col, F.col(date_col).cast("timestamp"))
                if date_field.metadata:
                    df = df.withMetadata(date_col, date_field.metadata)
        except Exception as err:
            _logger.error(f"Failed to prepare data: {err}")
            raise DataQualityError(f"Data preparation failed: {err}") from err

        if verbose:
            stats = df.agg(
                F.count("*").alias("num_records"),
                F.countDistinct(group_col).alias("num_groups"),
            ).first()
            _logger.info(
                f"Initial dataset: {stats['num_records']} records across {stats['num_groups']} groups"
            )
            _logger.info("Running mandatory configuration checks...")
        self.regressor_validator.validate_resampling_compatibility()
        self._validate_backtest_length()

        if not self.conf.get("data_quality_check", False):
            if verbose:
                _logger.info(
                    "Skipping detailed data quality checks (data_quality_check=False)"
                )
            if df.isEmpty():
                self._raise_empty()
            return df, []

        if verbose:
            _logger.info("Running optional data quality checks...")
        # Rows without a group id belong to no series: they are dropped and not
        # reported in `removed` (a None there would make callers' `~isin(removed)`
        # filters drop every row).
        has_group = F.col(group_col).isNotNull()
        # Spark treats NaN as a distinct key. Avoid casting string IDs such as "NaN".
        if isinstance(df.schema[group_col].dataType, (T.FloatType, T.DoubleType)):
            has_group = has_group & ~F.isnan(group_col)
        grouped = df.filter(has_group).groupBy(group_col)
        if not callable(getattr(grouped, "applyInArrow", None)):
            raise InvalidConfigurationError(
                "Detailed data quality checks require Spark 4.0+ with GroupedData.applyInArrow."
            )
        if _REASON in df.columns:
            raise InvalidConfigurationError(
                f"Column {_REASON} is reserved for data quality checks."
            )

        # Global max date (casting to string uses the session time zone, which is
        # how the UDF sees timestamps after local_timestamp()) and missing-ID count
        # in one pass.
        max_date, missing_ids = df.agg(
            F.max(F.when(has_group, F.col(date_col))).cast("string"),
            F.count_if(~has_group),
        ).first()
        if missing_ids:
            _logger.warning(
                f"Dropping {missing_ids} records with a null or NaN {group_col}"
            )
        if max_date is None:
            self._raise_empty()

        checker = build_group_checker(
            self.conf,
            self.thresholds,
            self.regressor_validator.get_external_regressors(),
            datetime.fromisoformat(max_date),
        )
        # _resample always aligns to the grid, even when gaps are disallowed.
        # It rebuilds keys and dates and fills numeric/boolean gaps, but other
        # auxiliary columns can acquire nulls for previously absent timestamps.
        schema = T.StructType()
        for column in df.schema:
            if column.name in (group_col, date_col) or isinstance(
                column.dataType, (T.NumericType, T.BooleanType)
            ):
                schema.add(column)
            else:
                schema.add(
                    column.name,
                    column.dataType,
                    nullable=True,
                    metadata=column.metadata,
                )
        schema.add(_REASON, T.StringType())
        out = grouped.applyInArrow(checker, schema)
        # Cache the common parent of the metrics and clean rows, not just the latter.
        try:
            out = self._cached = out.cache()
        except Exception as err:
            # Serverless workspaces without DataFrame caching can still run the checks.
            if "NOT_SUPPORTED_WITH_SERVERLESS" not in str(err):
                raise
            _logger.debug("Not caching the data quality output: %s", err)

        try:
            return self._collect_results(out, verbose)
        except BaseException:
            # Forecaster does not own this checker until run() returns successfully.
            self.unpersist()
            raise

    def _collect_results(
        self, out: DataFrame, verbose: bool
    ) -> tuple[DataFrame, list[str]]:
        group_col = self.conf["group_id"]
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
            removal_reasons=dict(
                Counter(reason for reason in reasons.values() if reason)
            ),
        )
        if self.metrics.removed_groups == self.metrics.total_groups:
            self._raise_empty()

        clean_df = out.filter(F.col(_REASON).isNull()).drop(_REASON)
        if verbose:
            self._log_quality_metrics()
            _logger.info(
                f"Data quality checks completed successfully. Final dataset: {clean_df.count()} records "
                f"across {self.metrics.total_groups - self.metrics.removed_groups} groups"
            )
        return clean_df, removed

    def _log_quality_metrics(self):
        total = self.metrics.total_groups
        removed = self.metrics.removed_groups
        if not removed:
            _logger.info("All groups passed data quality checks")
            return

        _logger.info("Data quality summary:")
        _logger.info(f"  - Initial groups: {total}")
        _logger.info(f"  - Final groups: {total - removed}")
        _logger.info(
            f"  - Removed groups: {removed} ({self.metrics.get_removal_rate():.1f}%)"
        )
        _logger.info("  - Removal reasons:")
        for reason, count in self.metrics.removal_reasons.items():
            _logger.info(f"    * {reason}: {count} ({count / removed * 100:.1f}%)")

    def get_quality_metrics(self) -> DataQualityMetrics:
        return self.metrics

"""Distributed prediction-interval calibration.

The path calibrate_intervals runs, on the math of intervals.conformal. Nothing that grows with the number of series
is collected to the driver: only window/horizon counts, group-label counts, pool order statistics (pools x steps x
requests), the adaptive-split miss rates, and scalars.

- Backtest rows are aligned and exploded to one row per series, window and step (long_backtest).
- Pool quantiles are exact order statistics at the conformal ranks of each (fold, pool, step) group
  (pool_statistics): row_number() for groups of up to EXACT_GROUP_MAX scores, and for larger ones percentile_approx
  brackets refined by one grouped aggregate, so that no task sorts a whole pool. Tests check them against a sort and
  a rank in numpy (numpy_pool_statistics in tests/unit/calibration_reference.py).
- The per-series combination, the corrections and the leave-one-window-out metrics run per series in
  applyInPandas, with intervals.conformal.fit_from_statistics.
"""
import logging
import math
import uuid
from contextlib import contextmanager
from typing import Tuple

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType, BooleanType, DoubleType, IntegerType, LongType, StringType, StructField, StructType, TimestampType,
)
from pyspark.sql.window import Window

from mmf_sa.intervals.config import interval_levels, level_quantiles
from mmf_sa.intervals.conformal import (
    MARGINAL_POOL, MEAN_ABS_REQUEST, OTHER_GROUP, SERIES_SCALE, conformal_rank, cqr_lower_from_statistics,
    finalize_bounds, fit_from_statistics, fit_plan, interval_metrics, score_cubes, scaled_absolute_error,
    shrinkage_weight, stat_requests, window_bounds, wis_from_metrics,
)
from mmf_sa.intervals.features import ABC_SHARES, SB_ADI, SB_CV2
from mmf_sa.intervals.quantiles import quantile_key
from mmf_sa.intervals.calibration_scoring import _metric_name

_logger = logging.getLogger(__name__)


FULL = "full"  # fold label of the calibration on all windows (fold index W)


class Materializer:
    """
    Caches intermediate DataFrames of the prediction-interval steps, which run many Spark actions on them.
    Uses df.persist() where available. Where it is not (serverless clients before environment version 5
    reject it with CACHE_REQUIRES_NEWER_CLIENT_ON_SERVERLESS_GC), each DataFrame is written to a temporary
    table named <scratch_prefix>_<id> and read back, so that it is not recomputed by every action; the
    tables are dropped by uncache() and close().
    """

    def __init__(self, spark: SparkSession, scratch_prefix: str):
        self.spark = spark
        self.scratch_prefix = scratch_prefix
        self.can_persist = None
        self.tables = {}
        self.persisted = []

    def cache(self, df: DataFrame) -> DataFrame:
        if self.can_persist is not False:
            try:
                out = df.persist()
                self.can_persist = True
                self.persisted.append(out)
                return out
            except Exception as err:
                self.can_persist = False
                _logger.warning(f"DataFrame caching is not available on this compute ({type(err).__name__}); "
                                f"prediction-interval steps materialize intermediate results to temporary tables "
                                f"{self.scratch_prefix}_* instead, dropped at the end.")
        name = f"{self.scratch_prefix}_{uuid.uuid4().hex[:12]}"
        df.write.mode("overwrite").saveAsTable(name)
        out = self.spark.table(name)
        self.tables[id(out)] = name
        return out

    def uncache(self, df: DataFrame) -> None:
        name = self.tables.pop(id(df), None)
        if name is not None:
            self._drop(name)
            return
        try:
            df.unpersist()
        except Exception:
            pass
        self.persisted = [p for p in self.persisted if p is not df]

    @contextmanager
    def scratch(self, df: DataFrame):
        """Caches df for the body of a with block, and releases it on exit, also when the block raises."""
        cached = self.cache(df)
        try:
            yield cached
        finally:
            self.uncache(cached)

    def close(self) -> None:
        """Releases everything still cached: unpersists DataFrames, drops the temporary tables."""
        for df in self.persisted:
            try:
                df.unpersist()
            except Exception:
                pass
        self.persisted = []
        for name in list(self.tables.values()):
            self._drop(name)
        self.tables.clear()

    def _drop(self, name: str) -> None:
        try:
            self.spark.sql(f"DROP TABLE IF EXISTS {name}")
        except Exception as err:
            _logger.warning(f"Could not drop temporary table {name}: {err}")


def _mode(sdf: DataFrame, column: str) -> int:
    """Most frequent value of an integer column; the smallest on ties (as pandas Series.mode().iloc[0])."""
    row = sdf.groupBy(column).count().orderBy(F.col("count").desc(), F.col(column).asc()).limit(1).collect()
    return int(row[0][0])


def mode_by(sdf: DataFrame, key: str, column: str) -> DataFrame:
    """Most frequent value of column per key, the smallest on ties."""
    counts = sdf.groupBy(key, column).count()
    rank = Window.partitionBy(key).orderBy(F.col("count").desc(), F.col(column).asc())
    return counts.withColumn("_rn", F.row_number().over(rank)).filter(F.col("_rn") == 1).select(key, column)


def _finite(c):
    return ~(F.isnan(c) | c.isNull() | (c == float("inf")) | (c == float("-inf")))


def _all_finite(arr):
    return F.forall(arr, lambda x: _finite(x))


def long_backtest(eval_sdf: DataFrame, series_col: str, levels, has_quantiles: bool, require_native: bool = False):
    """
    One model's backtest rows aligned (each series' last W windows), exploded to one row per
    series, window and step.
    Parameters:
        eval_sdf (DataFrame): The model's evaluation_output rows (series_col as string,
            backtest_window_start_date, forecast, actual, optionally forecast_quantiles).
        levels: Central levels whose native bands to extract.
        has_quantiles (bool): Whether native quantiles are read (else no lo/hi columns).
        require_native (bool): Whether every window needs its native band at every level (CQR): a series with a
            window whose quantile map is NULL, or lacks a level's quantile, or holds one of the wrong length or with a
            non-finite value, is dropped, as an incomplete one, rather than scored on a zero-width band (scoring gives
            such a forecast no bounds either). Otherwise those bounds fall back to the point forecast.
    Returns: (DataFrame, int, int, int, int): Rows (series, window, window_date, step, y, yhat, lo_<i>, hi_<i>),
        W, H, the number of series dropped, and the number kept.
    """
    w = _mode(eval_sdf.groupBy(series_col).count(), "count")
    h = _mode(eval_sdf.select(F.coalesce(F.size("forecast"), F.lit(0)).alias("h")), "h")
    ranked = eval_sdf.withColumn(
        "_rn", F.row_number().over(Window.partitionBy(series_col).orderBy(F.col("backtest_window_start_date").desc())))
    kept = ranked.filter(F.col("_rn") <= w).withColumn("window", F.lit(w) - F.col("_rn"))
    valid = (
        F.col("forecast").isNotNull() & F.col("actual").isNotNull()
        & (F.size("forecast") == h) & (F.size("actual") == h)
        & _all_finite(F.col("forecast")) & _all_finite(F.col("actual"))
    )
    if has_quantiles and require_native:
        valid = valid & F.col("forecast_quantiles").isNotNull()
        for lv in levels:
            for q in level_quantiles(lv):
                # try_element_at: NULL for a missing key, also under ANSI mode, where element_at raises.
                band = F.try_element_at("forecast_quantiles", F.lit(quantile_key(q)))
                valid = valid & band.isNotNull() & (F.size(band) == h) & _all_finite(band)
    good = (kept.groupBy(series_col)
            .agg(F.count(F.lit(1)).alias("_n"), F.min(F.when(valid, 1).otherwise(0)).alias("_ok"))
            .filter((F.col("_n") == w) & (F.col("_ok") == 1)).select(series_col))
    n_all = eval_sdf.select(series_col).distinct().count()
    rows = kept.join(good, on=series_col, how="inner")
    n_kept = good.count()
    dropped = n_all - n_kept

    arrays = {"y": F.col("actual"), "yhat": F.col("forecast")}
    if has_quantiles:
        for i, lv in enumerate(levels):
            k_lo, k_hi = (quantile_key(q) for q in level_quantiles(lv))
            lo = F.coalesce(F.try_element_at("forecast_quantiles", F.lit(k_lo)), F.col("forecast"))
            hi = F.coalesce(F.try_element_at("forecast_quantiles", F.lit(k_hi)), F.col("forecast"))
            same = (F.size(lo) == h) & (F.size(hi) == h)
            lo, hi = F.when(same, lo).otherwise(F.col("forecast")), F.when(same, hi).otherwise(F.col("forecast"))
            # Non-finite native values fall back to the point forecast.
            arrays[f"lo_{i}"] = F.zip_with(lo, F.col("forecast"), lambda x, f: F.when(_finite(x), x).otherwise(f))
            arrays[f"hi_{i}"] = F.zip_with(hi, F.col("forecast"), lambda x, f: F.when(_finite(x), x).otherwise(f))
    wide = rows.select(series_col, "window", F.col("backtest_window_start_date").alias("window_date"),
                       *[c.alias(n) for n, c in arrays.items()])
    long = wide.withColumn("step", F.explode(F.sequence(F.lit(1), F.lit(h)))).select(
        series_col, "window", "window_date", "step",
        *[F.element_at(n, F.col("step")).cast(DoubleType()).alias(n) for n in arrays])
    return long, w, h, dropped, n_kept


def series_features(train: DataFrame, first_window: DataFrame, series_col: str, date_col: str, target: str,
                    season_length: int, periods: int, extra_cols=(), scale_floor: float = 0.0) -> DataFrame:
    """
    Per-series scale and classification features in Spark SQL, over the last `periods` points before each series'
    first backtest window (missing or non-finite target values count as 0): sigma, the in-sample seasonal-naive MAE
    (see scale_floor); level, the mean |y|; volume, the sum; cv = std / mean (population; infinite when the mean is
    not positive); adi = points / non-zero points (the average demand interval); cv2 = (std / mean)^2 of the non-zero
    points (0 with fewer than 2).
    Parameters:
        train (DataFrame): series_col (string), date_col (timestamp), target (double) and extra_cols.
        first_window (DataFrame): series_col and _first_window (timestamp).
        extra_cols: Group columns; each takes the series' first non-null value by date, as a string.
        scale_floor (float): coverage.scale_floor, epsilon. With 0, sigma is the MAE, or the level when the MAE is 0.
            Above 0, sigma = sqrt(MAE^2 + (epsilon level)^2): the MAE, smoothly floored at epsilon times the level, so
            that a near-constant history cannot give a near-zero scale.
    Returns: DataFrame: series_col, sigma, level (the mean |y| of the history), volume, cv, adi, cv2 and
        extra_cols, one row per series of first_window that has training rows.
    """
    base = train.join(first_window, on=series_col, how="inner")
    ids = base.select(series_col).distinct()
    recent = Window.partitionBy(series_col).orderBy(F.col(date_col).desc())
    in_order = Window.partitionBy(series_col).orderBy(date_col)
    # A NaN or infinite target is missing, as a NULL is: it would make the series' scale, volume and CV NaN or
    # infinite, and move the classes of the other series (their ABC shares and XYZ terciles).
    y = F.when(_finite(F.col(target)), F.col(target)).otherwise(F.lit(0.0))
    hist = (base.filter(F.col(date_col) < F.col("_first_window"))
            .withColumn("_y", y)
            .withColumn("_rn", F.row_number().over(recent))
            .filter(F.col("_rn") <= periods)
            .withColumn("_diff", F.abs(F.col("_y") - F.lag("_y", season_length).over(in_order))))
    positive = F.when(F.col("_y") > 0, F.col("_y"))
    agg = hist.groupBy(series_col).agg(
        F.count(F.lit(1)).alias("_n"), F.sum("_y").alias("volume"), F.avg("_y").alias("_mean"),
        F.stddev_pop("_y").alias("_std"), F.avg(F.abs("_y")).alias("_mean_abs"), F.avg("_diff").alias("_snaive"),
        F.count(positive).alias("_nz"), F.avg(positive).alias("_nz_mean"), F.stddev_pop(positive).alias("_nz_std"))
    out = ids.join(agg, on=series_col, how="left").fillna({"_n": 0, "volume": 0.0, "_nz": 0})
    snaive = F.when(F.col("_n") > season_length, F.col("_snaive")).otherwise(F.lit(0.0))
    level = F.when(F.col("_n") > 0, F.col("_mean_abs")).otherwise(F.lit(0.0))
    if scale_floor > 0:
        sigma = F.sqrt(snaive * snaive + F.pow(F.lit(float(scale_floor)) * level, 2))
    else:
        sigma = F.when(snaive > 0, snaive).otherwise(level)
    out = out.select(
        series_col,
        sigma.alias("sigma"),
        level.alias("level"),
        F.col("volume").cast(DoubleType()).alias("volume"),
        F.when(F.col("_mean") > 0, F.col("_std") / F.col("_mean")).otherwise(F.lit(float("inf"))).alias("cv"),
        (F.col("_n") / F.greatest(F.col("_nz"), F.lit(1))).cast(DoubleType()).alias("adi"),
        F.when(F.col("_nz") > 1, F.pow(F.col("_nz_std") / F.col("_nz_mean"), 2)).otherwise(F.lit(0.0)).alias("cv2"),
    )
    for c in extra_cols:
        firsts = (base.filter(F.col(c).isNotNull())
                  .withColumn("_rn", F.row_number().over(in_order))
                  .filter(F.col("_rn") == 1)
                  .select(series_col, F.col(c).cast(StringType()).alias(c)))
        out = out.join(firsts, on=series_col, how="left")
    return out


def classify(features: DataFrame, series_col: str, abc_xyz: bool = True) -> DataFrame:
    """
    Syntetos-Boylan classes (ADI and CV2 against SB_ADI and SB_CV2), ABC (cumulative shares of volume, largest first,
    up to ABC_SHARES), XYZ (terciles of the rank by CV, X the least volatile; X for fewer than 3 series) and ABC x
    XYZ. Ties are broken by series id.
    abc_xyz (bool): False leaves abc_class, xyz_class and abc_xyz NULL. They rank every series by volume and by CV
        in a window without partition, that is in one task (features.uses_abc_xyz tells when a pool needs them).
    """
    sb = (F.when((F.col("adi") < SB_ADI) & (F.col("cv2") < SB_CV2), "smooth")
          .when(F.col("adi") < SB_ADI, "erratic")
          .when(F.col("cv2") < SB_CV2, "intermittent").otherwise("lumpy"))
    if not abc_xyz:
        null = F.lit(None).cast(StringType())
        return (features.withColumn("sb_class", sb).withColumn("abc_class", null).withColumn("xyz_class", null)
                .withColumn("abc_xyz", null))
    everyone = Window.partitionBy()
    by_volume = Window.orderBy(F.col("volume").desc(), F.col(series_col).asc()).rowsBetween(
        Window.unboundedPreceding, Window.currentRow)
    by_cv = Window.orderBy(F.col("cv").asc(), F.col(series_col).asc())
    out = (
        features.withColumn("sb_class", sb)
        .withColumn("_total", F.sum("volume").over(everyone))
        .withColumn("_n", F.count(F.lit(1)).over(everyone))
        .withColumn("_share", F.sum("volume").over(by_volume) / F.col("_total"))
        .withColumn("_rank", F.row_number().over(by_cv))
    )
    abc = (F.when(F.col("_total") == 0, "nan").when(F.col("_share") <= ABC_SHARES[0], "A")
           .when(F.col("_share") <= ABC_SHARES[1], "B").otherwise("C"))
    e1 = 1 + (F.col("_n") - 1) / 3
    e2 = 1 + 2 * (F.col("_n") - 1) / 3
    xyz = (F.when(F.col("_n") < 3, "X").when(F.col("_rank") <= e1, "X").when(F.col("_rank") <= e2, "Y")
           .otherwise("Z"))
    return (out.withColumn("abc_class", abc).withColumn("xyz_class", xyz)
            .withColumn("abc_xyz", F.concat("abc_class", "xyz_class"))
            .drop("_total", "_n", "_share", "_rank"))


def label_column(pi_conf):
    """Spark expression of the group label for coverage.group_col ("auto" is ABC x XYZ), or None."""
    group_col = pi_conf["coverage"]["group_col"]
    if group_col is None:
        return None
    cols = ["abc_xyz"] if group_col == "auto" else ([group_col] if isinstance(group_col, str) else list(group_col))
    return F.concat_ws("|", *[F.coalesce(F.col(c).cast(StringType()), F.lit("None")) for c in cols])


def merged_pools(spark: SparkSession, labels: DataFrame, plan: dict, w: int, has_labels: bool) -> DataFrame:
    """
    Small table label -> pool_full / pool_lowo: the pool of each group label for the calibration (W windows) and the
    leave-one-window-out folds (W - 1). A label with fewer than min_scores_per_group scores per step (series x
    windows) merges into OTHER_GROUP; one pool (MARGINAL_POOL) for the marginal and native targets, or without labels.
    """
    counts = labels.groupBy("_label").agg(F.count(F.lit(1)).alias("_count")).toPandas()
    rows = []
    for label, count in zip(counts["_label"], counts["_count"]):
        def merged(n_windows):
            if plan["target"] in ("marginal", "native") or not has_labels:
                return MARGINAL_POOL
            return label if count * n_windows >= plan["min_scores_per_group"] else OTHER_GROUP
        rows.append((label, merged(w), merged(w - 1)))
    schema = StructType([StructField("_label", StringType()), StructField("pool_full", StringType()),
                         StructField("pool_lowo", StringType())])
    return spark.createDataFrame(pd.DataFrame(rows, columns=["_label", "pool_full", "pool_lowo"]), schema)


def score_columns(plan: dict, level_index: int, clip_lower):
    """Spark expressions of intervals.conformal.score_cubes (same operations, so the same doubles)."""
    y, yhat, sigma = F.col("y"), F.col("yhat"), F.col("sigma")
    if plan["kind"] == "conformal":
        scale = sigma if plan["score"] == "signed_normalized" else F.lit(1.0)
        return {"e": (y - yhat) / scale}
    if plan["kind"] == "native":
        return {}
    lo, hi = F.col(f"lo_{level_index}"), F.col(f"hi_{level_index}")
    if clip_lower is not None:
        lo = F.greatest(lo, F.lit(float(clip_lower)))
    if plan["score"] == "symmetric":
        return {"sym": F.greatest(lo - y, y - hi) / sigma}
    if plan["score"] == "scaled":
        return {"scl": F.abs(y - yhat) / F.greatest((hi - lo) / 2, F.lit(1e-3) * sigma)}
    return {"slo": (lo - y) / sigma, "shi": (y - hi) / sigma}


def folded(long: DataFrame, w: int) -> DataFrame:
    """
    Rows of every fold: fold W (all windows) and fold j < W (leave window j out), with the fold's pool and the fold's
    scale as sigma (from _sigmas, see fold_scale_column).
    """
    folds = F.filter(F.sequence(F.lit(0), F.lit(w)), lambda f: f != F.col("window"))
    return (long.withColumn("fold", F.explode(folds))
            .withColumn("pool", F.when(F.col("fold") == w, F.col("pool_full")).otherwise(F.col("pool_lowo")))
            .withColumn("sigma", F.element_at("_sigmas", F.col("fold") + 1)))


def fold_scale_column(long: DataFrame, series_col: str, w: int, h: int, floor: float) -> DataFrame:
    """
    long with _sigmas, each series' scale in every fold (W + 1 values, fold j < W leaving window j out, fold W using
    every window), as intervals.conformal.fold_scales: the history scale sigma, floored at floor (c) times the
    series' mean |y - yhat| over the fold's windows, from its sums per window.
    """
    if not floor > 0:
        return long.withColumn("_sigmas", F.array(*[F.col("sigma")] * (w + 1)))
    sums = (long.groupBy(series_col, "window").agg(F.sum(F.abs(F.col("y") - F.col("yhat"))).alias("_abs"))
            .groupBy(series_col).agg(F.sum("_abs").alias("_total"),
                                     F.map_from_entries(F.collect_list(F.struct("window", "_abs"))).alias("_by_w")))
    sigma, total, c = F.col("sigma"), F.col("_total"), F.lit(float(floor))
    folds = [F.greatest(sigma, c * ((total - F.element_at("_by_w", F.lit(j))) / F.lit(float((w - 1) * h))))
             if w >= 2 else sigma for j in range(w)] + [F.greatest(sigma, c * (total / F.lit(float(w * h))))]
    return (long.join(sums, on=series_col, how="inner")
            .withColumn("_sigmas", F.array(*folds)).drop("_total", "_by_w"))


def series_scale_scores(folded_rows: DataFrame, series_col: str, plan: dict, e) -> Tuple[DataFrame, DataFrame]:
    """
    The scaled scores es = e / c_i of the series_scale target per fold:
    c_i = (n_i d_i + kappa d_pool) / ((n_i + kappa) d_pool), with d_i the mean |e| of the series in the fold and
    d_pool that of its pool (1 when d_pool is 0).
    Returns: (rows with fold, pool, step, e and es; the small table fold, pool, _d_pool).
    """
    kappa = float(plan["kappa"])
    rows = folded_rows.select("fold", "pool", "step", series_col, e.alias("e"))
    means = rows.groupBy("fold", "pool").agg(F.avg(F.abs(F.col("e"))).alias("_d_pool"))
    by_series = Window.partitionBy("fold", series_col)
    n_i, d_i, d_pool = F.col("_n_i"), F.col("_d_i"), F.col("_d_pool")
    c = F.when(d_pool > 0, (n_i * d_i + F.lit(kappa) * d_pool) / ((n_i + F.lit(kappa)) * d_pool)).otherwise(F.lit(1.0))
    scored = (rows.withColumn("_d_i", F.avg(F.abs(F.col("e"))).over(by_series))
              .withColumn("_n_i", F.count(F.lit(1)).over(by_series).cast(DoubleType()))
              .join(F.broadcast(means), on=["fold", "pool"], how="inner")
              .withColumn("es", F.col("e") / c)
              .select("fold", "pool", "step", "e", "es"))
    return scored, means


# Groups of scores (fold, pool[, step]) larger than this are not sorted in one task: their order statistics are
# bracketed first by percentile_approx, a distributed aggregate (_bracketed_statistics). Both ways are exact.
EXACT_GROUP_MAX = 1_000_000
# percentile_approx's accuracy: the rank of each bracket bound is within n / APPROX_ACCURACY of the one asked for.
APPROX_ACCURACY = 100_000
# Half-width of a bracket, as a share of the group's scores: three times the rank error of percentile_approx.
BRACKET = 3.0 / APPROX_ACCURACY


def _exact_statistics(spark: SparkSession, scored: DataFrame, keys: list, targets: list) -> list:
    """
    The order statistics of targets (dicts of keys, _rn the 1-based rank, _req, _inf), by row_number over each group
    of keys ordered by score (_s). Only the groups of targets are ranked. Returns the target dicts with their _s.
    """
    schema = StructType(
        [StructField("fold", IntegerType()), StructField("pool", StringType())]
        + ([] if "step" not in keys else [StructField("step", IntegerType())])
        + [StructField("_rn", IntegerType()), StructField("_req", StringType()), StructField("_inf", BooleanType())])
    pdf = pd.DataFrame(targets)[[f.name for f in schema.fields]]
    pdf = pdf.astype({c: "int32" for c in ("fold", "step", "_rn") if c in pdf.columns})
    target_df = spark.createDataFrame(pdf, schema)
    rows = scored.join(F.broadcast(target_df.select(*keys).distinct()), on=keys, how="left_semi")
    ranked = rows.withColumn("_rn", F.row_number().over(Window.partitionBy(*keys).orderBy("_s")))
    return ranked.join(F.broadcast(target_df), on=keys + ["_rn"], how="inner").toPandas().to_dict("records")


def _bracket_levels(k: int, n: int):
    """The percentile_approx levels that bracket rank k of n scores, on a grid of 1 / APPROX_ACCURACY (few distinct
    levels across groups and folds)."""
    lo = math.floor((k / n - BRACKET) * APPROX_ACCURACY) / APPROX_ACCURACY
    hi = math.ceil((k / n + BRACKET) * APPROX_ACCURACY) / APPROX_ACCURACY
    return round(min(max(lo, 0.0), 1.0), 9), round(min(max(hi, 0.0), 1.0), 9)


def _bracketed_statistics(spark: SparkSession, scored: DataFrame, keys: list, targets: list) -> Tuple[list, list]:
    """
    Exact order statistics of large groups in two distributed aggregates, without sorting a group in one task:
    1. percentile_approx gives bounds a <= b around each target rank k (BRACKET on each side);
    2. one grouped aggregate counts the scores below and at a and b, and collects the scores strictly between them,
       of which there are about 2 x BRACKET x n whatever the ties (their ranks lie between those of a and b).
    The k-th score is then a, the (k - #(s <= a))-th of the scores between, or b. A target whose rank falls outside
    its bracket (beyond percentile_approx's error bound) is returned in the second list, for _exact_statistics.
    Returns: (the target dicts with their _s, the targets left out).
    """
    by_group = {}
    for t in targets:
        by_group.setdefault(tuple(t[c] for c in keys), []).append(t)
    levels = sorted({lv for t in targets for lv in _bracket_levels(t["_rn"], t["_n"])})
    group_keys = spark.createDataFrame(pd.DataFrame([dict(zip(keys, g)) for g in by_group]).astype(
        {c: "int32" for c in ("fold", "step") if c in keys}))
    rows = scored.join(F.broadcast(group_keys), on=keys, how="left_semi")
    approx = (rows.groupBy(*keys).agg(F.percentile_approx("_s", levels, APPROX_ACCURACY).alias("_q"))
              .toPandas().to_dict("records"))
    index = {lv: i for i, lv in enumerate(levels)}
    width = max(len(ts) for ts in by_group.values())
    bounds = {}
    for rec in approx:
        group = tuple(rec[c] for c in keys)
        q = [float(v) for v in rec["_q"]]
        pairs = [(q[index[lo]], q[index[hi]]) for lo, hi in (_bracket_levels(t["_rn"], t["_n"])
                                                             for t in by_group[group])]
        pairs += [(None, None)] * (width - len(pairs))
        bounds[group] = {**dict(zip(keys, group)), "_a": [a for a, _ in pairs], "_b": [b for _, b in pairs]}
    bounds_df = spark.createDataFrame(
        pd.DataFrame(list(bounds.values())).astype({c: "int32" for c in ("fold", "step") if c in keys}),
        StructType([StructField(c, IntegerType() if c != "pool" else StringType()) for c in keys]
                   + [StructField("_a", ArrayType(DoubleType())), StructField("_b", ArrayType(DoubleType()))]))
    s = F.col("_s")
    aggs = []
    for i in range(width):
        a, b = F.element_at("_a", i + 1), F.element_at("_b", i + 1)
        aggs += [F.sum(F.when(s < a, 1).otherwise(0)).alias(f"_lt_a{i}"),
                 F.sum(F.when(s <= a, 1).otherwise(0)).alias(f"_le_a{i}"),
                 F.sum(F.when(s < b, 1).otherwise(0)).alias(f"_lt_b{i}"),
                 F.sum(F.when(s <= b, 1).otherwise(0)).alias(f"_le_b{i}"),
                 F.collect_list(F.when((s > a) & (s < b), s)).alias(f"_in{i}")]
    counted = rows.join(F.broadcast(bounds_df), on=keys, how="inner").groupBy(*keys).agg(*aggs)
    found, missed = [], []
    for rec in counted.toPandas().to_dict("records"):
        group = tuple(rec[c] for c in keys)
        for i, t in enumerate(by_group[group]):
            k, a, b = t["_rn"], bounds[group]["_a"][i], bounds[group]["_b"][i]
            lt_a, le_a, lt_b, le_b = (int(rec[f"_{n}{i}"]) for n in ("lt_a", "le_a", "lt_b", "le_b"))
            if lt_a < k <= le_a:
                value = a
            elif le_a < k <= lt_b:
                value = sorted(float(v) for v in rec[f"_in{i}"])[k - le_a - 1]
            elif lt_b < k <= le_b:
                value = b
            else:
                missed.append(t)
                continue
            found.append({**t, "_s": value})
    return found, missed


def group_counts(scored: DataFrame) -> pd.DataFrame:
    """The number of scores of each (fold, pool, step) group of folded rows, in one aggregate (small: pools x steps
    x folds). It does not depend on the score column, so every request and pass over the same rows can share it."""
    return scored.groupBy("fold", "pool", "step").agg(F.count(F.lit(1)).alias("_count")).toPandas()


def pool_statistics(spark: SparkSession, scored: DataFrame, requests: dict, counts: pd.DataFrame = None) -> dict:
    """
    Exact pool order statistics of every fold, at the conformal ranks of each (fold, pool, step) group of scores.
    Groups of up to EXACT_GROUP_MAX scores are ranked with row_number; larger ones (one pool of many series) are
    bracketed first by percentile_approx (_bracketed_statistics), so that no task sorts a whole group.
    Parameters:
        scored (DataFrame): Folded rows with fold, pool, step and the score columns.
        requests (dict): fold -> list of (score, q, upper, steps_pooled) requests.
        counts (pd.DataFrame): group_counts(scored), if already computed; the steps-pooled counts are their sums.
    Returns: dict fold -> {(pool, step, request): (value, infinite)}, step 0 for steps-pooled requests.
    """
    out = {fold: {} for fold in requests}
    if counts is None:
        counts = group_counts(scored)
    by_id = {repr(r): r for reqs in requests.values() for r in reqs}
    groups = sorted({(r[0], r[3]) for reqs in requests.values() for r in reqs})
    for score, pooled in groups:
        keys = ["fold", "pool"] + ([] if pooled else ["step"])
        by_keys = counts.groupby(keys, as_index=False)["_count"].sum() if pooled else counts
        targets = []
        for rec in by_keys.to_dict("records"):
            for req in requests.get(int(rec["fold"]), []):
                if (req[0], req[3]) != (score, pooled):
                    continue
                n = int(rec["_count"])
                k, inf = conformal_rank(n, req[1], upper=req[2])
                targets.append({**{c: rec[c] for c in keys}, "_rn": k, "_req": repr(req), "_inf": inf, "_n": n})
        if not targets:
            continue
        rows = scored.select(*keys, F.col(score).alias("_s"))
        small = [t for t in targets if t["_n"] <= EXACT_GROUP_MAX]
        large = [t for t in targets if t["_n"] > EXACT_GROUP_MAX]
        values = []
        if large:
            found, missed = _bracketed_statistics(spark, rows, keys, large)
            if missed:
                _logger.warning(f"{len(missed)} pool statistics fell outside their percentile_approx bracket; they "
                                "are ranked exactly in one task per group.")
            values += found
            small += missed
        if small:
            values += _exact_statistics(spark, rows, keys, small)
        for rec in values:
            step = 0 if pooled else int(rec["step"])
            out[int(rec["fold"])][(rec["pool"], step, by_id[rec["_req"]])] = (float(rec["_s"]), bool(rec["_inf"]))
    return out


SERIES_PER_BUCKET = 2000


def bucket_column(series_col: str, n_series: int):
    """Hash bucket of a series, so that the per-series numpy work runs on ~SERIES_PER_BUCKET series per UDF call."""
    n_buckets = max(1, -(-int(n_series) // SERIES_PER_BUCKET))
    return F.pmod(F.xxhash64(F.col(series_col)), F.lit(n_buckets))


def _batch_cubes(pdf: pd.DataFrame, series_col: str, n_levels: int, has_band: bool, w: int, h: int):
    """Cubes (n, W, H) of the series of one batch (every series has exactly W x H rows), and their first rows."""
    pdf = pdf.sort_values([series_col, "window", "step"], kind="mergesort")
    n = len(pdf) // (w * h)

    def cube(c):
        return pdf[c].to_numpy(dtype=float).reshape(n, w, h)

    bands = {i: (cube(f"lo_{i}"), cube(f"hi_{i}")) for i in range(n_levels)} if has_band else {}
    firsts = pdf.iloc[:: w * h]
    dates = pdf["window_date"].to_numpy().reshape(n, w, h)[:, :, 0]
    pools = {"full": firsts["pool_full"].to_numpy(dtype=object), "lowo": firsts["pool_lowo"].to_numpy(dtype=object)}
    return cube("y"), cube("yhat"), bands, dates, firsts, pools


def _folds(w: int):
    # Fold W uses all windows; the leave-one-window-out folds only exist with 2 windows or more.
    return range(w + 1) if w >= 2 else [w]


def _fold_cubes(plan, y, yhat, scales, band, w, fold):
    """Scores of one fold's windows at the fold's scale (scales (N, W + 1), the batch's _sigmas)."""
    idx = np.arange(w) if fold == w else np.delete(np.arange(w), fold)
    sub_band = None if band is None else (band[0][:, idx], band[1][:, idx])
    return score_cubes(plan, y[:, idx], yhat[:, idx], scales[:, fold], sub_band)


def _batch_scales(firsts) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=float) for v in firsts["_sigmas"]])


def batch_udf_lower(pdf, *, plan, level, w, h, clip_lower, stats, series_col):
    """Phase 1 of the adaptive CQR split: per fold, the lower-tail misses of the corrected band over a batch."""
    y, yhat, bands, _, firsts, pools = _batch_cubes(pdf, series_col, 1, True, w, h)
    scales = _batch_scales(firsts)
    band = bands[0]
    if clip_lower is not None:
        band = (np.maximum(band[0], clip_lower), band[1])
    rows = []
    for fold in _folds(w):
        sub = _fold_cubes(plan, y, yhat, scales, band, w, fold)
        q_lo, _ = cqr_lower_from_statistics(plan, level, sub, pools["full" if fold == w else "lowo"],
                                                stats[fold])
        rows.append((fold, int((sub["slo"] > q_lo[:, None, :]).sum()), int(sub["slo"].size)))
    return pd.DataFrame(rows, columns=["fold", "misses", "n"])


def batch_udf_final(pdf, *, plan, levels, has_band, w, h, clip_lower, stats, m_lo, series_col, model):
    """calibration_output rows (fold W) and leave-one-window-out metric rows (folds j < W) of a batch of series."""
    y, yhat, bands, dates, firsts, pools = _batch_cubes(pdf, series_col, len(levels), has_band, w, h)
    n = len(firsts)
    ids = firsts[series_col].to_numpy(dtype=object)
    sigma = firsts["sigma"].to_numpy(dtype=float)  # the history scale: the metrics divide by it
    scales = _batch_scales(firsts)                 # the scores' and bounds' scale of every fold
    pool_key = (np.full(n, "", dtype=object) if plan["kind"] == "native"
                else np.full(n, MARGINAL_POOL, dtype=object) if plan["target"] == "marginal"
                else pools["full"])
    cal_frames, metric_frames = [], []
    msis = {(lv, native): np.full((n, w), np.nan) for lv in levels for native in (False, True)}

    def add_metrics(j, lv, lo, hi, native):
        metrics = interval_metrics(y[:, j:j + 1], lo, hi, sigma, lv)
        for name, value in metrics.items():
            metric_frames.append(pd.DataFrame({
                series_col: ids, "window_date": dates[:, j],
                "metric_name": _metric_name(name, lv, native), "metric_value": value}))
        msis[(lv, native)][:, j] = metrics["msis"]

    for i, lv in enumerate(levels):
        band = bands.get(i)
        if band is not None and clip_lower is not None:
            band = (np.maximum(band[0], clip_lower), band[1])

        def fit(fold):
            sub = _fold_cubes(plan, y, yhat, scales, band, w, fold)
            return fit_from_statistics(plan, lv, sub, pools["full" if fold == w else "lowo"], stats[lv][fold],
                                           m_lo.get((lv, fold)), horizon=h)

        q_lo, q_hi, inf = fit(w)
        cal_frames.append(pd.DataFrame({
            "model": model, "method": plan["kind"], "score": plan["score"], "coverage_target": plan["target"],
            series_col: np.repeat(ids, h), "pool_key": np.repeat(pool_key, h),
            "step": np.tile(np.arange(1, h + 1), n), "level": float(lv),
            "q_lo": q_lo.ravel(), "q_hi": q_hi.ravel(), "n_windows": w,
            "shrinkage_weight": shrinkage_weight(plan, w, h),
            "infinite_bound": np.repeat(np.asarray(inf, dtype=bool), h), "clip_lower": clip_lower,
            "sigma": np.repeat(scales[:, w], h),
            "abc_class": np.repeat(firsts["abc_class"].to_numpy(dtype=object), h),
            "xyz_class": np.repeat(firsts["xyz_class"].to_numpy(dtype=object), h),
            "sb_class": np.repeat(firsts["sb_class"].to_numpy(dtype=object), h),
        }))

        if w >= 2:
            for j in range(w):
                fq_lo, fq_hi, _ = fit(j)
                b = None if band is None else (band[0][:, j:j + 1], band[1][:, j:j + 1])
                add_metrics(j, lv, *finalize_bounds(*window_bounds(plan, yhat[:, j:j + 1], b, scales[:, j], fq_lo,
                                                                   fq_hi), clip_lower), False)
        if band is not None:
            for j in range(w):
                add_metrics(j, lv, *finalize_bounds(band[0][:, j:j + 1], band[1][:, j:j + 1], clip_lower), True)
    # Level-free metrics: scaled_ae, and the WIS of the calibrated
    # and of the native bands (from the msis of every level).
    level_free = {"scaled_ae": scaled_absolute_error(y, yhat, sigma)}
    if w >= 2:
        level_free["wis"] = wis_from_metrics(level_free["scaled_ae"], {lv: msis[(lv, False)] for lv in levels}, levels)
    if has_band:
        level_free["native_wis"] = wis_from_metrics(level_free["scaled_ae"],
                                                    {lv: msis[(lv, True)] for lv in levels}, levels)
    for name, values in level_free.items():
        for j in range(w):
            metric_frames.append(pd.DataFrame({
                series_col: ids, "window_date": dates[:, j], "metric_name": name, "metric_value": values[:, j]}))
    cal_df = pd.concat(cal_frames, ignore_index=True)
    cal_df["kind"] = "calibration"
    met_df = (pd.concat(metric_frames, ignore_index=True) if metric_frames else
              pd.DataFrame(columns=[series_col, "window_date", "metric_name", "metric_value"]))
    met_df["kind"] = "metric"
    met_df["model"] = model
    return pd.concat([cal_df, met_df], ignore_index=True)


def lower_miss_rates(long: DataFrame, series_col: str, plan: dict, level: float, level_index: int, w: int, h: int,
                     clip_lower, lower_stats: dict) -> dict:
    """Adaptive CQR split: realised lower miss rate m_lo of every fold, aggregated over all series."""
    schema = StructType([StructField("fold", IntegerType()), StructField("misses", LongType()),
                         StructField("n", LongType())])

    def fn(pdf):
        out = batch_udf_lower(pdf, plan=plan, level=level, w=w, h=h, clip_lower=clip_lower, stats=lower_stats,
                              series_col=series_col)
        return out.astype({"fold": "int32", "misses": "int64", "n": "int64"})

    totals = (
        long.select(series_col, "_bucket", "window", "window_date", "step", "y", "yhat",
                    F.col(f"lo_{level_index}").alias("lo_0"), F.col(f"hi_{level_index}").alias("hi_0"),
                    "sigma", "_sigmas", "pool_full", "pool_lowo")
        .groupBy("_bucket").applyInPandas(fn, schema)
        .groupBy("fold").agg(F.sum("misses").alias("misses"), F.sum("n").alias("n"))
        .toPandas()
    )
    return {(level, int(f)): float(m) / float(n) for f, m, n in zip(totals["fold"], totals["misses"], totals["n"])}


def output_schema(series_col: str) -> StructType:
    """Union schema of batch_udf_final: calibration_output rows and metric rows, told apart by kind."""
    return StructType(
        [StructField(c, StringType()) for c in ("kind", "model", "method", "score", "coverage_target", series_col,
                                                "pool_key")]
        + [StructField("step", IntegerType()), StructField("level", DoubleType()),
           StructField("q_lo", DoubleType()), StructField("q_hi", DoubleType()),
           StructField("n_windows", IntegerType()), StructField("shrinkage_weight", DoubleType()),
           StructField("infinite_bound", BooleanType()), StructField("clip_lower", DoubleType()),
           StructField("sigma", DoubleType())]
        + [StructField(c, StringType()) for c in ("abc_class", "xyz_class", "sb_class")]
        + [StructField("window_date", TimestampType()), StructField("metric_name", StringType()),
           StructField("metric_value", DoubleType())]
    )


def _score_frame(long: DataFrame, w: int, cols: dict) -> DataFrame:
    """Folded rows with fold, pool, step and the score columns cols (name -> expression)."""
    return folded(long, w).select("fold", "pool", "step", *[c.alias(n) for n, c in cols.items()])


def _conformal_statistics(spark: SparkSession, long: DataFrame, series_col: str, plan: dict, levels, w: int,
                          clip_lower, materializer: Materializer) -> Tuple[dict, dict]:
    """
    Pool statistics of the conformal target, as numpy_pool_statistics. Residual scores do not depend on the level:
    they are folded, sorted and ranked once for all levels.
    Returns: (dict level -> statistics per fold, {}), as _band_statistics.
    """
    cols = score_columns(plan, 0, clip_lower)
    means = None
    if plan["target"] == SERIES_SCALE:
        scored, means = series_scale_scores(folded(long, w), series_col, plan, cols["e"])
    else:
        scored = _score_frame(long, w, cols)
    folds = list(_folds(w))
    with materializer.scratch(scored) as cached:
        shared = pool_statistics(spark, cached, {
            f: [r for lv in levels for r in stat_requests(plan, lv, "main")] for f in folds})
        if means is not None:
            for rec in means.toPandas().to_dict("records"):
                shared.setdefault(int(rec["fold"]), {})[(rec["pool"], 0, MEAN_ABS_REQUEST)] = (
                    float(rec["_d_pool"]), False)
    return {lv: shared for lv in levels}, {}


def _band_statistics(spark: SparkSession, long: DataFrame, series_col: str, plan: dict, levels, w: int, h: int,
                     clip_lower, materializer: Materializer) -> Tuple[dict, dict]:
    """
    Pool statistics of the native-band targets (CQR, native), per level. The adaptive CQR split ranks the lower tail
    first (phase 1), then the upper tail with the realised lower miss rates m_lo (phase 2).
    Returns: (dict level -> statistics per fold, dict (level, fold) -> m_lo, empty unless the split is adaptive).
    """
    folds = list(_folds(w))
    adaptive = plan["kind"] == "cqr" and plan["score"] == "asymmetric" and plan["tail_split"] == "adaptive"
    stats, m_lo = {}, {}
    for i, lv in enumerate(levels):
        cols = score_columns(plan, i, clip_lower)
        if not cols:
            stats[lv] = {f: {} for f in folds}
            continue
        with materializer.scratch(_score_frame(long, w, cols)) as scored:
            if not adaptive:
                stats[lv] = pool_statistics(spark, scored, {
                    f: stat_requests(plan, lv, "main", m_lo.get((lv, f))) for f in folds})
                continue
            lower_reqs = stat_requests(plan, lv, "lower")
            counts = group_counts(scored)  # shared by both passes
            lower = pool_statistics(spark, scored, {f: lower_reqs for f in folds}, counts)
            m_lo.update(lower_miss_rates(long, series_col, plan, lv, i, w, h, clip_lower, lower))
            # The main pass repeats the lower-tail requests: only the upper tail is ranked again.
            main_reqs = {f: stat_requests(plan, lv, "main", m_lo.get((lv, f))) for f in folds}
            upper = pool_statistics(spark, scored, {f: [r for r in reqs if r not in lower_reqs]
                                                    for f, reqs in main_reqs.items()}, counts)
            stats[lv] = {f: {**lower[f], **upper[f]} for f in folds}
    return stats, m_lo


def calibrate_model_spark(spark: SparkSession, eval_sdf: DataFrame, features: DataFrame, series_col: str,
                          model: str, pi_conf, clip_lower, materializer: Materializer):
    """
    Calibrates one model in Spark.
    Parameters:
        eval_sdf (DataFrame): The model's evaluation_output rows for the run (series_col as string).
        features (DataFrame): Per-series sigma, classes and group columns (series_col as string).
        materializer (Materializer): Caches the intermediate results; the returned result is cached with it.
    Returns: (DataFrame or None, dict): Rows of output_schema (kind "calibration" or "metric"), and a
        summary (dropped series, W, H, method) for logging. None when there is nothing to calibrate.
    """
    levels = interval_levels(pi_conf)
    has_quantiles = ("forecast_quantiles" in eval_sdf.columns
                     and eval_sdf.filter(F.col("forecast_quantiles").isNotNull()).limit(1).count() > 0)
    plan = fit_plan(pi_conf, has_quantiles, model)
    eval_sdf = eval_sdf.join(features.select(series_col), on=series_col, how="left_semi")
    if eval_sdf.limit(1).count() == 0:
        return None, {"dropped": 0}
    # CQR scores come from the native bands: a window without them must not score a zero-width band.
    long, w, h, dropped, n_kept = long_backtest(eval_sdf, series_col, levels, has_quantiles,
                                                require_native=plan["kind"] == "cqr")

    label = label_column(pi_conf)
    feats = features.withColumn("_label", label if label is not None else F.lit(MARGINAL_POOL))
    long = long.join(feats.select(series_col, "sigma", "_label", "abc_class", "xyz_class", "sb_class"),
                     on=series_col, how="inner")
    long = fold_scale_column(long, series_col, w, h, plan["backtest_scale_floor"])
    pools = merged_pools(spark, long.select(series_col, "_label").distinct(), plan, w, label is not None)
    base = long.join(F.broadcast(pools), on="_label", how="left").drop("_label").withColumn(
        "_bucket", bucket_column(series_col, n_kept))
    with materializer.scratch(base) as long:
        if plan["kind"] == "conformal":
            stats, m_lo = _conformal_statistics(spark, long, series_col, plan, levels, w, clip_lower, materializer)
        else:
            stats, m_lo = _band_statistics(spark, long, series_col, plan, levels, w, h, clip_lower, materializer)

        def final_fn(pdf):
            out = batch_udf_final(pdf, plan=plan, levels=levels, has_band=has_quantiles, w=w, h=h,
                                  clip_lower=clip_lower, stats=stats, m_lo=m_lo, series_col=series_col, model=model)
            for c, t in (("step", "Int32"), ("n_windows", "Int32")):
                if c in out.columns:
                    out[c] = out[c].astype(t)
            return out.reindex(columns=[f.name for f in output_schema(series_col).fields])

        cols = [series_col, "_bucket", "window", "window_date", "step", "y", "yhat", "sigma", "_sigmas", "pool_full",
                "pool_lowo", "abc_class", "xyz_class", "sb_class"]
        if has_quantiles:
            cols += [f"{side}_{i}" for i in range(len(levels)) for side in ("lo", "hi")]
        result = long.select(*cols).groupBy("_bucket").applyInPandas(final_fn, output_schema(series_col))
        result = materializer.cache(result)
        result.count()
    return result, {"dropped": dropped, "w": w, "h": h, "method": plan["kind"], "score": plan["score"],
                    "target": plan["target"]}

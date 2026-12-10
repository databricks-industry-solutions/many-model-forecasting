"""Calibration of prediction intervals from the tables that run_forecast writes (calibrate_intervals).

The calibration reads the backtest rows of evaluation_output, with the native quantiles that run_forecast writes for
models with native intervals; the training data, for each series' scale; and the forecasts of scoring_output. It
writes three tables of its own and never modifies the tables it reads, so it runs on its own CPU compute after the
forecast jobs, and can be re-run with other settings without re-running the models. Nothing here collects data that
grows with the number of series to the driver: the calibration runs in intervals.spark.
"""
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig, OmegaConf
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    abs as abs_, array_contains, array_sort, arrays_zip, avg, coalesce, col, collect_list, count, create_map, explode, expr, first, greatest, isnan, lit, map_keys, max,
    min, round as round_, struct, sum as sum_, to_timestamp, when,
)
from pyspark.sql.types import ArrayType, DoubleType, MapType, StringType, StructField, StructType, TimestampType

from mmf_sa.exceptions import ConfigurationError
from mmf_sa.intervals import spark as calibration_spark
from mmf_sa.intervals.calibration_config import (
    model_method, resolve_clip_lower, resolve_prediction_intervals_conf,
)
from mmf_sa.intervals.calibration_scoring import (
    CORRECTION_FIELDS, FALLBACK_COLUMNS, FALLBACK_SIGMA_COLUMN, _metric_name, apply_joined_corrections,
    correction_column, median_corrections,
)
from mmf_sa.intervals.config import interval_levels, level_quantiles
from mmf_sa.intervals.conformal import wis_weights
from mmf_sa.intervals.scoring import interval_column, interval_columns, quantiles_column
from mmf_sa.intervals.features import FEATURE_PERIODS, SEASON_LENGTH, group_columns, uses_abc_xyz
from mmf_sa.intervals.quantiles import quantile_key

_logger = logging.getLogger(__name__)

# Column of the forecasts holding the native quantile map, as in evaluation_output and the calibration functions.
NATIVE_FIELD = "forecast_quantiles"


def default_output_prefix(evaluation_output: str) -> str:
    """The output_prefix of calibrate_intervals by default: evaluation_output without its _evaluation_output suffix."""
    suffix = "_evaluation_output"
    return evaluation_output[:-len(suffix)] if evaluation_output.endswith(suffix) else evaluation_output


def _usable_scale(s):
    """Whether a series' scale can divide its scores: not NULL, finite and positive (never NULL itself)."""
    return calibration_spark._finite(s) & (s > 0)


class IntervalCalibrator:
    """
    Calibrates the prediction intervals of the latest run of each model, from the tables of run_forecast.
    Parameters:
        spark (SparkSession): The Spark session.
        settings (DictConfig): train_data (table name or DataFrame), evaluation_output, scoring_output,
            output_prefix, group_id, date_col, target, freq, models (or None), run_ids ({model: run_id} or None),
            use_case (or None) and prediction_intervals (the calibration block, see calibration_config).
    """

    def __init__(self, spark: SparkSession, settings: DictConfig, train_data=None):
        self.spark = spark
        self.settings = settings
        self.train_data = train_data if train_data is not None else settings.train_data
        self.calibration_date = datetime.now()

    @property
    def pi(self):
        return self.settings.prediction_intervals

    def table(self, name: str) -> str:
        """Name of an output table: <output_prefix>_<name>."""
        return f"{self.settings.output_prefix}_{name}"

    def materializer(self) -> "calibration_spark.Materializer":
        """Cache of the calibration steps, with temporary tables next to the outputs as fallback."""
        return calibration_spark.Materializer(self.spark, self.table("pi_tmp"))

    def train(self) -> DataFrame:
        if isinstance(self.train_data, DataFrame):
            return self.train_data
        if isinstance(self.train_data, str):
            return self.spark.table(self.train_data)
        return self.spark.createDataFrame(self.train_data)  # a pandas DataFrame

    # --- Run selection -------------------------------------------------------------------------------------

    def use_case_rows(self, sdf: DataFrame) -> DataFrame:
        """The rows of settings.use_case (the use_case column that run_forecast writes), or all rows when it is None."""
        use_case = self.settings.get("use_case")
        if not use_case:
            return sdf
        if "use_case" not in sdf.columns:
            raise ConfigurationError(f"calibrate_intervals: use_case={use_case!r} is given, but the forecast tables "
                                     "have no use_case column (written by an older run_forecast)")
        return sdf.filter(col("use_case") == use_case)

    def latest_runs(self) -> Dict[str, Dict[str, Any]]:
        """
        The run to calibrate for each model: run_ids[model] if given, else the model's latest run in
        evaluation_output, by run_date. Within a run, the latest run_date (a re-run with the same run_id appends)
        and one metric_name (the backtest rows repeat per metric). Models not in `models` are left out, and so are
        the rows of other use cases than settings.use_case.
        Returns: {model: {"run_id", "run_date", "metric_name"}}.
        """
        ev = self.use_case_rows(self.spark.table(self.settings.evaluation_output))
        models, run_ids = self.settings.models, self.settings.run_ids or {}
        if models:
            ev = ev.filter(col("model").isin(list(models)))
        # One row per append (model, run_id, run_date): the metric_name is taken from the latest append of a run, so
        # that a re-run with another metric does not pair its run_date with an older append's metric.
        appends = ev.groupBy("model", "run_id", "run_date").agg(min("metric_name").alias("metric_name")).collect()
        runs = {}
        for r in appends:
            key = (r["model"], r["run_id"])
            if key not in runs or r["run_date"] > runs[key]["run_date"]:
                runs[key] = {"run_id": r["run_id"], "run_date": r["run_date"], "metric_name": r["metric_name"]}
        chosen = {}
        for (model, run_id), run in runs.items():
            wanted = run_ids.get(model)
            if wanted is not None:
                if run_id == wanted:
                    chosen[model] = run
            elif model not in chosen or (run["run_date"], run_id) > (chosen[model]["run_date"],
                                                                      chosen[model]["run_id"]):
                chosen[model] = run
        missing = sorted((set(models or []) | set(run_ids)) - set(chosen))
        if missing:
            _logger.warning(f"No backtest rows in {self.settings.evaluation_output} for {', '.join(missing)}; "
                            "they are not calibrated.")
        return chosen

    def backtest_rows(self, model: str, run: dict) -> DataFrame:
        """The model's backtest rows of its run: series (string), window, forecast, actual and native quantiles."""
        gid = self.settings.group_id
        ev = self.use_case_rows(self.spark.table(self.settings.evaluation_output)).filter(
            (col("model") == model) & (col("run_id") == run["run_id"]) & (col("run_date") == lit(run["run_date"]))
            & (col("metric_name") == run["metric_name"]))
        cols = [col(gid).cast(StringType()).alias(gid), "backtest_window_start_date", "forecast", "actual"]
        if NATIVE_FIELD in ev.columns:
            cols.append(NATIVE_FIELD)
        return ev.select(*cols)

    # --- Calibration ---------------------------------------------------------------------------------------

    def calibration_features(self, first_window: DataFrame, materializer) -> Tuple[DataFrame, float]:
        """
        Per-series features (sigma, classes, user group columns) as a Spark DataFrame, and the minimum of
        the training target. The ABC and XYZ classes are computed only when group_col uses them (NULL otherwise);
        the Syntetos-Boylan class always.
        Parameters:
            first_window (DataFrame): Series id (string) and first backtest window start date per series.
            materializer (calibration_spark.Materializer): Caches the features (returned cached).
        """
        gid, date_col, target = self.settings.group_id, self.settings.date_col, self.settings.target
        freq = self.settings.freq
        extra_cols = group_columns(self.pi)
        train = self.train()
        missing = [c for c in extra_cols if c not in train.columns]
        if missing:
            raise ConfigurationError(f"settings.coverage.group_col: column(s) {missing} "
                                     "not found in train_data")
        # Over finite values: a single -inf would otherwise turn clip_lower "auto" off.
        y = col(target)
        stats = train.filter(calibration_spark._finite(y)).agg(
            min(y).alias("lo"), max(y).alias("hi"), max(abs_(y - round_(y))).alias("frac"),
        ).collect()[0]
        min_target = stats["lo"]
        self.warn_if_not_volume(stats["lo"], stats["hi"], stats["frac"])
        train = self.feature_train(train, extra_cols)
        windows = first_window.withColumnRenamed("backtest_window_start_date", "_first_window")
        feats = materializer.cache(calibration_spark.series_features(
            train, windows, gid, date_col, target, SEASON_LENGTH[freq],
            FEATURE_PERIODS[freq], extra_cols, scale_floor=self.pi.coverage.scale_floor))
        cached = feats
        good = _usable_scale(col("sigma"))
        n_bad = feats.filter(~good).count()
        if n_bad:
            median = feats.filter(good).agg(expr("percentile(sigma, 0.5)")).collect()[0][0]
            _logger.warning(f"{n_bad} series have no positive seasonal-naive scale (e.g. an all-zero history); "
                            "they use the median scale of the other series.")
            feats = feats.withColumn("sigma", when(good, col("sigma")).otherwise(lit(1.0 if median is None
                                                                                       else float(median))))
        classified = materializer.cache(calibration_spark.classify(feats, gid, abc_xyz=uses_abc_xyz(self.pi)))
        classified.count()
        materializer.uncache(cached)
        return classified, 0.0 if min_target is None else float(min_target)

    def warn_if_not_volume(self, lo, hi, frac) -> None:
        """
        One warning when group_col is "auto" (ABC x XYZ classes, made for volumes) and the training target looks like a
        price (negative values) or a rate (every value in [0, 1], not all of them integers). On such targets ABC x XYZ
        lost coverage in the pooling study (tests/validation/POOLING_VALIDATION.md: Traffic occupancy, EPF prices).
        Parameters lo, hi, frac: the minimum, the maximum and the largest distance to an integer of the finite target
        values (None when there is none). The result is not changed.
        """
        if self.pi.coverage.group_col != "auto" or lo is None:
            return
        if lo < 0:
            kind = f"has negative values (minimum {lo:g}), like a price"
        elif hi <= 1 and frac is not None and frac > 0:
            kind = "lies in [0, 1], like a rate"
        else:
            return
        _logger.warning(f"settings group_col='auto' pools by ABC x XYZ classes, which are made for volumes, but the "
                        f"training target {kind}. On rates and prices they lost coverage in "
                        "tests/validation/POOLING_VALIDATION.md (Traffic, EPF); pool='marginal' is recommended.")

    def feature_train(self, train: DataFrame, extra_cols=()) -> DataFrame:
        """train_data with the columns spark.series_features reads: series id (string), date, target, extra_cols."""
        gid, date_col, target = self.settings.group_id, self.settings.date_col, self.settings.target
        return train.select(col(gid).cast(StringType()).alias(gid), to_timestamp(col(date_col)).alias(date_col),
                            col(target).cast(DoubleType()).alias(target), *extra_cols)

    def backtest_mae(self, model: str, run: dict, ids: DataFrame) -> DataFrame:
        """The mean |y - yhat| of each series of ids over the finite steps of its backtest rows in the run (_bt_mae)."""
        gid = self.settings.group_id
        rows = self.backtest_rows(model, run).join(ids, on=gid, how="left_semi")
        pairs = rows.select(gid, explode(arrays_zip(col("forecast"), col("actual"))).alias("_p"))
        err = abs_(col("_p.actual") - col("_p.forecast"))
        return pairs.filter(calibration_spark._finite(err)).groupBy(gid).agg(avg(err).alias("_bt_mae"))

    def fallback_scales(self, ids: DataFrame, features: DataFrame, model: str = None, run: dict = None) -> DataFrame:
        """
        Own scale (FALLBACK_SIGMA_COLUMN) of series without calibration rows, for their fallback corrections, in the
        units of the calibrated scale that the median corrections are in:
        - series with backtest rows that were dropped from the calibration: the sigma of features, floored as the
          calibrated series' are, at coverage.backtest_scale_floor (c) times the series' mean |y - yhat| over its
          backtest rows (its finite steps; given model and run);
        - series without backtest rows: the seasonal-naive scale over the last FEATURE_PERIODS points of train_data,
          as calibration_features computes it. They have no backtest error, so their scale is not floored by it.
        These series are not classified, so that they cannot change the classes, and the pools, of the calibrated ones.
        Series without a positive scale are left out: they use the median sigma of the fallback corrections, which is
        the calibrated (floored) one.
        Parameters:
            ids (DataFrame): Series ids (string) without calibration rows.
            features (DataFrame): The features of calibration_features.
        """
        gid, date_col, target, freq = (self.settings.group_id, self.settings.date_col, self.settings.target,
                                       self.settings.freq)
        own = ids.join(features.select(gid, col("sigma").alias(FALLBACK_SIGMA_COLUMN)), on=gid, how="inner")
        floor = float(self.pi.coverage.backtest_scale_floor)
        if floor > 0 and model is not None:
            s = col(FALLBACK_SIGMA_COLUMN)
            own = (own.join(self.backtest_mae(model, run, own.select(gid)), on=gid, how="left")
                   .withColumn(FALLBACK_SIGMA_COLUMN, when(col("_bt_mae").isNotNull(),
                                                           greatest(s, lit(floor) * col("_bt_mae"))).otherwise(s))
                   .drop("_bt_mae"))
        rest = ids.join(features.select(gid), on=gid, how="left_anti")
        train = self.feature_train(self.train()).join(rest, on=gid, how="left_semi")
        # No backtest window: the history is the series' last FEATURE_PERIODS points.
        end = rest.withColumn("_first_window", lit("9999-12-31").cast(TimestampType()))
        computed = calibration_spark.series_features(train, end, gid, date_col, target, SEASON_LENGTH[freq],
                                                     FEATURE_PERIODS[freq], scale_floor=self.pi.coverage.scale_floor)
        scales = own.unionByName(computed.select(gid, col("sigma").alias(FALLBACK_SIGMA_COLUMN)))
        s = col(FALLBACK_SIGMA_COLUMN)
        return scales.filter(_usable_scale(s))

    def run(self) -> Dict[str, Any]:
        """
        Calibrates each model's latest run and writes, for each, its calibration_output rows, its leave-one-window-out
        interval metrics and its calibrated scoring intervals. One model's failure is logged and does not stop the
        others.
        Returns: {"tables": {...}, "models": {model: summary}}.
        """
        pi = self.pi
        gid = self.settings.group_id
        tables = {"calibration": self.table("evaluation_output_calibration"),
                  "interval_metrics": self.table("evaluation_output_interval_metrics"),
                  "scoring_intervals": self.table("scoring_output_intervals")}
        out = {"tables": tables, "models": {}}
        runs = self.latest_runs()
        if not runs:
            _logger.warning(f"No backtest rows in {self.settings.evaluation_output}; nothing to calibrate.")
            return out
        known = set(runs)
        unknown_methods = set(pi.method_by_model) - known
        if unknown_methods:
            _logger.warning("settings.method_by_model names models that are not calibrated, ignored: "
                            f"{', '.join(sorted(unknown_methods))}.")
        materializer = self.materializer()
        try:
            backtests = {m: self.backtest_rows(m, r) for m, r in runs.items()}
            first_window = None
            for rows in backtests.values():
                fw = rows.groupBy(gid).agg(min("backtest_window_start_date").alias("backtest_window_start_date"))
                first_window = fw if first_window is None else first_window.unionByName(fw)
            first_window = first_window.groupBy(gid).agg(
                min("backtest_window_start_date").alias("backtest_window_start_date"))
            features, min_target = self.calibration_features(first_window, materializer)
            clip_lower = resolve_clip_lower(pi.clip_lower, min_target)
            print(f"Prediction intervals: clip_lower resolved to {clip_lower}")
            for model in sorted(runs):
                try:
                    out["models"][model] = self.calibrate_one(model, runs[model], backtests[model], features,
                                                              clip_lower, materializer)
                except Exception as err:
                    # Its rows are written only once all are computed (calibrate_one): its tables hold part of them
                    # only if one of the three writes itself failed.
                    _logger.error(f"Calibration of {model} failed (run {runs[model]['run_id']}); its output tables "
                                  "hold none of its rows unless one of their writes failed. The other models "
                                  f"continue: {repr(err)}", exc_info=err)
                    out["models"][model] = {"run_id": runs[model]["run_id"], "methods": {},
                                            "error": repr(err)[:500]}
        finally:
            materializer.close()
        return out

    def native_levels(self, backtest: DataFrame, levels) -> list:
        """The levels whose two native quantiles are in every backtest row that has native quantiles."""
        if NATIVE_FIELD not in backtest.columns:
            return []
        with_map = backtest.filter(col(NATIVE_FIELD).isNotNull())
        n = with_map.count()
        if not n:
            return []
        counts = with_map.select(explode(map_keys(col(NATIVE_FIELD))).alias("key")).groupBy("key").count().collect()
        complete = {r["key"] for r in counts if r["count"] == n}
        return [lv for lv in levels if all(quantile_key(q) in complete for q in level_quantiles(lv))]

    def level_blocks(self, model: str, backtest: DataFrame) -> list:
        """
        The (calibration block, backtest rows) pairs to calibrate a model with. The levels whose native quantiles
        the model returned get native-band methods (CQR by default); the levels it has none for (e.g. 95% for a model
        whose native range is 10-90%, left out by run_forecast) get conformal intervals from the backtest errors,
        which need no native band at scoring.
        """
        pi = self.pi
        levels = interval_levels(pi)
        if model_method(pi, model) == "conformal":
            return [(pi, backtest)]
        native = self.native_levels(backtest, levels)
        rest = [lv for lv in levels if lv not in native]
        if not rest:
            return [(pi, backtest)]
        plain = backtest.drop(NATIVE_FIELD) if NATIVE_FIELD in backtest.columns else backtest
        if not native:
            return [(pi, plain)]  # calibrate_model_spark warns that the native method falls back to conformal
        _logger.warning(f"{model}: no native quantiles for levels {rest}; they get conformal intervals, and "
                        f"levels {native} get calibrated native bands.")
        with_levels = lambda lv, extra: OmegaConf.merge(pi, OmegaConf.create({"levels": lv, "quantiles": None, **extra}))
        return [(with_levels(native, {}), backtest),
                (with_levels(rest, {"method_by_model": {**pi.method_by_model, model: "conformal"}}), plain)]

    def combined_wis(self, metrics: DataFrame, native: bool = False) -> DataFrame:
        """
        wis over all levels from the metric rows of several calibration passes (one row per series, window and
        metric), with the weights of conformal.wis_weights, as conformal.wis_from_metrics. native=True gives
        native_wis, from the native_msis_<L> rows and the same scaled_ae (the point forecast's, shared by both).
        Only the series and windows with a msis row at every level get a row.
        """
        gid = self.settings.group_id
        levels = interval_levels(self.pi)
        w_ae, w_level, d = wis_weights(levels)
        keys = [gid, "window_date", "model"]
        msis_names = [_metric_name("msis", lv, native) for lv in levels]
        terms = metrics.filter(col("metric_name").isin(["scaled_ae"] + msis_names))
        weight = when(col("metric_name") == "scaled_ae", lit(w_ae))
        for lv, name in zip(levels, msis_names):
            weight = weight.when(col("metric_name") == name, lit(w_level[lv]))
        return (terms.groupBy(*keys)
                .agg((sum_(weight * col("metric_value")) / lit(d)).alias("metric_value"),
                     count(lit(1)).alias("_terms"))
                .filter(col("_terms") == len(levels) + 1)
                .select(*keys, lit(_metric_name("wis", None, native)).alias("metric_name"), "metric_value"))

    def calibrate_one(self, model: str, run: dict, backtest: DataFrame, features: DataFrame, clip_lower,
                      materializer) -> Dict[str, Any]:
        """Calibrates one model and writes its rows to the three output tables. Returns a summary."""
        gid = self.settings.group_id
        summary = {"run_id": run["run_id"], "methods": {}}
        backtest = materializer.cache(backtest)
        blocks = self.level_blocks(model, backtest)
        results, staged = [], []
        try:
            for pi, rows in blocks:
                try:
                    result, info = calibration_spark.calibrate_model_spark(
                        self.spark, rows, features, gid, model, pi, clip_lower, materializer)
                except Exception as err:
                    _logger.error(f"Calibration failed for {model}: {repr(err)}", exc_info=err)
                    return {**summary, "error": repr(err)[:500]}
                if info.get("dropped"):
                    _logger.warning(f"{model}: {info['dropped']} series dropped from calibration "
                                    "(incomplete or non-finite backtest windows).")
                if info.get("w") is not None:
                    summary["windows"] = info["w"]
                    if info["w"] < 2 and pi is blocks[0][0]:  # once per model: its blocks share the backtest
                        _logger.warning(f"{model}: {info['w']} backtest window. The intervals are calibrated on it, "
                                        "but their leave-one-window-out metrics (coverage, MSIS, WIS) need 2 windows "
                                        "or more and are not written; 3 or more also give better per-series "
                                        "intervals.")
                if result is None:
                    _logger.warning(f"{model}: no series to calibrate.")
                    return {**summary, "error": "no series to calibrate"}
                results.append(result)
                for lv in interval_levels(pi):
                    summary["methods"][f"{lv:g}"] = f"{info.get('method')}/{info.get('score')}/{info.get('target')}"
            cal = results[0].filter(col("kind") == "calibration")
            metrics = results[0].filter(col("kind") == "metric")
            for extra in results[1:]:
                cal = cal.unionByName(extra.filter(col("kind") == "calibration"))
                # Level-free metrics are recomputed over all levels below; scaled_ae comes from the first pass.
                metrics = metrics.unionByName(extra.filter((col("kind") == "metric") & ~col("metric_name").isin(
                    "scaled_ae", "wis", "native_wis")))
            metric_cols = [gid, "window_date", "model", "metric_name", "metric_value"]
            metrics = metrics.select(*metric_cols)
            if len(results) > 1:
                metrics = metrics.filter(~col("metric_name").isin("wis", "native_wis"))
                combined = self.combined_wis(metrics).select(*metric_cols)
                levels = interval_levels(self.pi)
                native_msis = [_metric_name("msis", lv, True) for lv in levels]
                present = {r[0] for r in metrics.filter(col("metric_name").isin(native_msis))
                           .select("metric_name").distinct().collect()}
                if len(present) == len(levels):
                    combined = combined.unionByName(self.combined_wis(metrics, native=True).select(*metric_cols))
                else:
                    # The levels calibrated without a native band have no native msis: a native_wis over the others
                    # would not compare with the calibrated wis, which covers every level.
                    missing = [lv for lv, name in zip(levels, native_msis) if name not in present]
                    _logger.info(f"{model}: no native_wis, as its native bands do not cover levels {missing}.")
                metrics = metrics.unionByName(combined)
            # The three tables are written last, once all their rows are computed: a failure before then writes none
            # of them, so that a calibration_date cannot have calibration rows without scoring intervals (they are
            # separate Delta tables, written without a transaction across them). The calibration and metric rows are
            # filters of the cached results; the scoring rows, computed from scoring_output in a Python step, are
            # materialized here.
            scoring, scales = self.scoring_intervals(model, run, cal, features, materializer)
            if scales is not None:
                staged.append(scales)
            scoring = materializer.cache(scoring)
            staged.append(scoring)
            n_scoring = scoring.count()
            if not n_scoring:
                # Its backtest ran but its scoring did not (or failed): calibration rows without scoring intervals
                # would look like a success, so the model is an error and none of its tables are written.
                use_case = self.settings.get("use_case")
                message = (f"no forecasts of run {run['run_id']} in {self.settings.scoring_output}"
                           f"{f' for use_case {use_case!r}' if use_case else ''}: its scoring failed or did not run; "
                           "none of its rows are written")
                _logger.error(f"{model}: {message}.")
                return {**summary, "error": message, "scoring_rows": 0}
            n_null, n_partial = self.null_interval_rows(scoring)
            summary["null_interval_rows"] = n_null
            if n_null == n_scoring:
                # Calibration rows without a single usable interval would look like a success (the leave-one-window-
                # out coverage is computed on the backtest): the model is an error, and none of its tables are written.
                message = (f"every one of its {n_scoring} scoring rows got NULL intervals, e.g. a CQR model whose "
                           "scoring_output has no native quantiles (scored with prediction_intervals off); none of its "
                           "rows are written")
                _logger.error(f"{model}: {message}.")
                return {**summary, "error": message, "scoring_rows": n_scoring}
            if n_null or n_partial:
                _logger.warning(f"{model}: {n_null} of {n_scoring} scoring rows got NULL intervals at every level, and "
                                f"{n_partial} at some levels only (a missing or non-finite native band, or a missing "
                                "or non-finite forecast).")
            summary["coverage"] = {}
            for r in (metrics.filter(col("metric_name").rlike("^(native_)?coverage_"))
                      .groupBy("metric_name").agg(avg("metric_value").alias("v"))
                      .orderBy("metric_name").collect()):
                summary["coverage"][r["metric_name"]] = round(float(r["v"]), 4)
                print(f"{model} ({summary['methods']}): leave-one-window-out {r['metric_name']} {r['v']:.3f}")
            self.write_calibration_output(cal, run)
            self.write_interval_metrics(metrics, run)
            self.append(scoring, self.table("scoring_output_intervals"))
            summary["scoring_rows"] = n_scoring
        finally:
            for df in staged:
                materializer.uncache(df)
            for result in results:
                materializer.uncache(result)
            materializer.uncache(backtest)
        return summary

    def null_interval_rows(self, scoring: DataFrame) -> Tuple[int, int]:
        """
        The scoring rows (scoring_intervals) whose interval columns are NULL at every level, and those NULL at some
        levels only, counted in one aggregate of the cached rows. A level is NULL when its quantile pair is missing
        from the quantile map (quantile_map) or its bound columns are NULL (lo_hi).
        """
        levels = interval_levels(self.pi)
        target, output_format = self.settings.target, self.pi.output_format
        missing = []
        for lv in levels:
            if output_format in ("lo_hi", "both"):
                missing.append(col(interval_column(target, "lo", lv)).isNull())
            else:
                keys = [quantile_key(q) for q in level_quantiles(lv)]
                qmap = col(quantiles_column(target))
                missing.append(qmap.isNull() | ~(array_contains(map_keys(qmap), keys[0])
                                                 & array_contains(map_keys(qmap), keys[1])))
        every, some = missing[0], missing[0]
        for m in missing[1:]:
            every, some = every & m, some | m
        r = scoring.agg(sum_(when(every, 1).otherwise(0)).alias("every"),
                        sum_(when(some & ~every, 1).otherwise(0)).alias("some")).collect()[0]
        return int(r["every"] or 0), int(r["some"] or 0)

    def append(self, sdf: DataFrame, table: str) -> None:
        """
        Appends to an output table with mergeSchema. Columns of the table that the rows lack (e.g. a re-run with
        another output_format) are added as typed NULLs, which tables that are not Delta also need.
        """
        if self.spark.catalog.tableExists(table):
            for field in self.spark.table(table).schema.fields:
                if field.name not in sdf.columns:
                    sdf = sdf.withColumn(field.name, lit(None).cast(field.dataType))
        sdf.write.mode("append").option("mergeSchema", "true").saveAsTable(table)

    def _run_columns(self, sdf: DataFrame, run: dict) -> DataFrame:
        return (sdf.withColumn("run_id", lit(run["run_id"]))
                .withColumn("run_date", lit(run["run_date"]))
                .withColumn("calibration_date", lit(self.calibration_date)))

    def write_calibration_output(self, rows: DataFrame, run: dict):
        gid = self.settings.group_id
        names = ["model", "method", "score", "coverage_target", gid, "pool_key", "step", "level", "q_lo", "q_hi",
                 "n_windows", "shrinkage_weight", "infinite_bound", "clip_lower", "sigma", "abc_class",
                 "xyz_class", "sb_class"]
        sdf = (
            rows.select(*names)
            .withColumn("clip_lower", when(isnan(col("clip_lower")), lit(None)).otherwise(col("clip_lower")))
            .withColumn("shrinkage_weight",
                        when(isnan(col("shrinkage_weight")), lit(None)).otherwise(col("shrinkage_weight")))
        )
        self.append(self._run_columns(sdf, run), self.table("evaluation_output_calibration"))

    def write_interval_metrics(self, rows: DataFrame, run: dict):
        """Appends interval metric rows (series, window, metric_name, metric_value, model)."""
        gid = self.settings.group_id
        sdf = rows.select(gid, col("window_date").alias("backtest_window_start_date"), "metric_name",
                          "metric_value", "model")
        self.append(self._run_columns(sdf, run), self.table("evaluation_output_interval_metrics"))

    # --- Scoring ---------------------------------------------------------------------------------------------

    def native_scoring_map(self, sdf: DataFrame):
        """
        The native quantile map of scoring_output rows, as a column: <target>_quantiles where the row has one, else
        the map rebuilt from the <target>_lo_<L> / <target>_hi_<L> columns (output_format lo_hi); None when there is
        neither column. Per row, so that an all-NULL <target>_quantiles column does not hide the bounds.
        """
        target = self.settings.target
        pairs = []
        for level in interval_levels(self.pi):
            for side, q in zip(("lo", "hi"), level_quantiles(level)):
                name = interval_column(target, side, level)
                if name in sdf.columns:
                    pairs += [lit(quantile_key(q)), col(name)]
        from_bounds = create_map(*pairs) if pairs else None
        if quantiles_column(target) not in sdf.columns:
            return from_bounds
        if from_bounds is None:
            return col(quantiles_column(target))
        return coalesce(col(quantiles_column(target)), from_bounds)

    def scoring_rows(self, model: str, run: dict) -> DataFrame:
        """The model's forecasts of its run in scoring_output, with the native quantile map as NATIVE_FIELD."""
        gid, date_col, target = self.settings.group_id, self.settings.date_col, self.settings.target
        sc = self.use_case_rows(self.spark.table(self.settings.scoring_output)).filter(
            (col("model") == model) & (col("run_id") == run["run_id"]))
        latest = sc.agg(max("run_date")).collect()[0][0]
        sc = sc.filter(col("run_date") == lit(latest))
        native = self.native_scoring_map(sc)
        cols = [col(gid).cast(StringType()).alias(gid), date_col, target, "model"]
        if "use_case" in sc.columns:
            cols.append("use_case")
        out = sc.select(*cols, (native if native is not None
                                else lit(None).cast(MapType(StringType(), ArrayType(DoubleType())))).alias(NATIVE_FIELD))
        # NULL bounds (levels outside a model's native range) are dropped from the map.
        return out.withColumn(NATIVE_FIELD, expr(f"map_filter({NATIVE_FIELD}, (k, v) -> v IS NOT NULL)"))

    def wide_corrections(self, cal: DataFrame, levels: list) -> DataFrame:
        """
        One row per series with its corrections in correction_column(i, field) columns: q_lo and
        q_hi as arrays ordered by step, sigma, method and score, for each level i.
        """
        gid = self.settings.group_id
        per_level = cal.groupBy(gid, "level").agg(
            array_sort(collect_list(struct("step", "q_lo", "q_hi"))).alias("_steps"),
            first("sigma").alias("sigma"), first("method").alias("method"), first("score").alias("score"),
        ).select(gid, "level", col("_steps.q_lo").alias("q_lo"), col("_steps.q_hi").alias("q_hi"),
                 "sigma", "method", "score")
        aggs = []
        for i, level in enumerate(levels):
            for field in CORRECTION_FIELDS:
                aggs.append(first(when(col("level") == float(level), col(field)), ignorenulls=True)
                            .alias(correction_column(i, field)))
        return per_level.groupBy(gid).agg(*aggs)

    def fallback_corrections(self, cal: DataFrame) -> dict:
        """
        Per-level median corrections for series without calibration rows (FALLBACK_COLUMNS): per level and step, the
        median q_lo and q_hi over the series; per level, the median sigma of the series (their step-1 rows) and the
        most frequent method and score (the smallest on ties). Only levels x horizon rows are collected.
        """
        steps = cal.groupBy("level", "step").agg(
            expr("percentile(q_lo, 0.5)").alias("q_lo"), expr("percentile(q_hi, 0.5)").alias("q_hi"))
        first = cal.filter(col("step") == 1)
        sigma = first.groupBy("level").agg(expr("percentile(sigma, 0.5)").alias("sigma"))
        stats = (steps.join(sigma, "level")
                 .join(calibration_spark.mode_by(first, "level", "method"), "level")
                 .join(calibration_spark.mode_by(first, "level", "score"), "level"))
        return median_corrections(stats.select(*FALLBACK_COLUMNS).toPandas())

    def scoring_intervals(self, model: str, run: dict, cal: DataFrame, features: DataFrame, materializer):
        """
        The model's forecasts in scoring_output with their calibrated interval columns, the rows of
        scoring_output_intervals (not written: calibrate_one writes them with the other tables). The corrections are
        joined to the forecasts and applied per partition, so nothing is collected to the driver except the per-level
        fallback corrections. Series without calibration rows use the model's median correction with their own scale
        (fallback_scales). Returns (DataFrame, scales): scales is cached by materializer, or None; the caller
        releases it once the rows are written.
        """
        gid, target = self.settings.group_id, self.settings.target
        levels = interval_levels(self.pi)
        output_format = self.pi.output_format
        sdf = self.scoring_rows(model, run)
        fallback = self.fallback_corrections(cal)
        clip_row = (cal.select("clip_lower").filter(col("clip_lower").isNotNull() & ~isnan(col("clip_lower")))
                    .limit(1).collect())
        clip_lower = float(clip_row[0][0]) if clip_row else None
        wide = self.wide_corrections(cal, levels)
        missing = sdf.select(gid).distinct().join(wide.select(gid), on=gid, how="left_anti")
        n_missing = missing.count()
        joined = sdf.join(wide, on=gid, how="left")
        scales = None
        if n_missing:
            scales = materializer.cache(self.fallback_scales(missing, features, model, run))
            n_scaled = scales.count()
            _logger.warning(f"{model}: {n_missing} series without calibration rows use the model's median correction "
                            f"with their own scale; {n_missing - n_scaled} of them, without a usable history, with "
                            "the median scale.")
            joined = joined.join(scales, on=gid, how="left")

        fields = [f for f in sdf.schema.fields if f.name != NATIVE_FIELD]
        for name in interval_columns(target, levels, output_format):
            dtype = (MapType(StringType(), ArrayType(DoubleType())) if name == quantiles_column(target)
                     else ArrayType(DoubleType()))
            fields.append(StructField(name, dtype))
        schema = StructType(fields)
        names = [f.name for f in fields]

        def apply_batches(batches):
            for batch in batches:
                out, _ = apply_joined_corrections(
                    batch.reset_index(drop=True), gid, target, levels, output_format, clip_lower, fallback)
                yield out[names]

        return self._run_columns(joined.mapInPandas(apply_batches, schema), run), scales


def calibrate_intervals(
    spark: SparkSession,
    train_data: Union[str, DataFrame, Any],
    evaluation_output: str,
    scoring_output: str,
    *,
    group_id: str = "unique_id",
    date_col: str = "ds",
    target: str = "y",
    freq: str,
    output_prefix: Optional[str] = None,
    models: Optional[List[str]] = None,
    run_ids: Optional[Dict[str, str]] = None,
    use_case: Optional[str] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calibrates the prediction intervals of the latest run of each model, from the tables that run_forecast wrote.
    Run it after the forecast jobs, on CPU compute: it does not use the models, only their backtest and forecasts.
    Models whose backtest has native quantiles (prediction_intervals enabled in run_forecast) get their native bands
    corrected (CQR); the others get conformal intervals from their backtest errors.
    Parameters:
        spark (SparkSession): The Spark session.
        train_data: The training data of run_forecast (table name or DataFrame), for each series' scale.
        evaluation_output (str): The evaluation_output table of run_forecast (backtest rows).
        scoring_output (str): The scoring_output table of run_forecast (forecasts).
        freq (str): The frequency of the data, H, D, W or M, as in run_forecast. Required: it sets the season length
            of the seasonal-naive scale of each series (24, 7, 52 or 12) and the length of its history.
        group_id, date_col, target (str): As in run_forecast.
        output_prefix (str): Prefix of the output tables. Default: evaluation_output without its
            "_evaluation_output" suffix, e.g. "cat.sch.uc" for "cat.sch.uc_evaluation_output".
        models (List[str]): Models to calibrate. Default: every model in evaluation_output.
        run_ids (Dict[str, str]): The run to calibrate per model. Default: each model's latest run.
        use_case (str): Calibrate only the rows of this use case (the use_case column that run_forecast writes), when
            evaluation_output and scoring_output are shared by several use cases. Default: all rows. The output tables
            have no use_case column, so give each use case its own output_prefix.
        settings (Dict[str, Any]): The calibration block, resolved by calibration_config. Its keys:
            levels: central levels in percent, default [80, 95]; or quantiles: quantile levels in central pairs, e.g.
                [0.1, 0.5, 0.9], which replace levels.
            method: auto (CQR on native bands where available, else conformal), conformal, native (the band as is) or
                cqr; method_by_model: {model: method}, per-model overrides.
            pool: "marginal" (default): the CQR corrections are pooled over all series, per horizon step (one pool, no
                per-series shrinkage). The conformal intervals pool their scores the same way, and shrink each series'
                own tail toward that pool (coverage.target "series", the default). "group": pooled per group_col.
            group_col: With pool "group", the groups: a column of train_data, a list of columns, or "auto" for the
                ABC x XYZ classes that MMF computes (volume and volatility classes; recommended for intermittent
                demand, not for rates or prices).
            output_format: quantile_map (default), lo_hi or both, for scoring_output_intervals.
            Advanced: cqr_score, cqr_tail_split, cqr_pool ("series" shrinks the CQR corrections toward the pool),
            coverage (target, shrinkage_kappa, pool_horizon, min_scores_per_group, group_col), score, clip_lower.
            See calibration_config and mmf_sa/README.md.
    Returns: Dict with the output table names ("tables") and a summary per model ("models"). A model whose
        calibration failed, whose run has no forecasts in scoring_output (its scoring failed), or whose forecasts all
        got NULL intervals (e.g. a CQR model scored without native quantiles) has an "error" in its summary, and none
        of its rows are written. The summary counts the scoring rows with NULL intervals at every level
        ("null_interval_rows"); rows NULL at some levels are logged.
    Writes, appending, with run_id, run_date (of the forecast run) and calibration_date:
        <output_prefix>_evaluation_output_calibration: the corrections per model, series, step and level;
        <output_prefix>_evaluation_output_interval_metrics: leave-one-window-out coverage, miss rates, MSIS, width,
            scaled_ae and WIS per series and backtest window;
        <output_prefix>_scoring_output_intervals: the calibrated interval columns of each forecast.
    """
    if freq not in SEASON_LENGTH:
        raise ConfigurationError(f"calibrate_intervals: freq must be one of {', '.join(SEASON_LENGTH)}, got {freq!r}")
    block = dict(settings or {})
    conf = OmegaConf.create({
        "evaluation_output": evaluation_output, "scoring_output": scoring_output,
        "train_data": train_data if isinstance(train_data, str) else None,
        "output_prefix": output_prefix or default_output_prefix(evaluation_output),
        "group_id": group_id, "date_col": date_col, "target": target, "freq": freq,
        "models": list(models) if models else None, "run_ids": dict(run_ids) if run_ids else None,
        "use_case": use_case,
    })
    conf["prediction_intervals"] = resolve_prediction_intervals_conf(block)
    return IntervalCalibrator(spark, conf, train_data=train_data).run()

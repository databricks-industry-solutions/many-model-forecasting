"""Numpy/pandas reference of the distributed calibration (mmf_sa.intervals.spark and IntervalCalibrator), for tests.

Production never runs this module: calibrate_intervals runs the Spark path. It is the readable statement of the
method that the Spark path is checked against (test_calibration_spark.py, test_calibrate_intervals.py), and what the
golden tests check against the research notebook (test_calibration.py). Both paths share the math of
mmf_sa.intervals.conformal (fit_plan, score_cubes, fit_from_statistics, window_bounds, the metrics); what is here is
the rest, written once more in numpy: the features and classes, the pools and their statistics, and the application
of the corrections. The backtest cubes are given as they are: the tests build Spark's rows from them, so that
spark.long_backtest is checked against them.

Backtest values are cubes of shape (N series, W windows, H steps). tests/validation/pi_scale_candidates.py imports it
too, for calibrate_model.
"""
import numpy as np
import pandas as pd

from mmf_sa.intervals.calibration_scoring import _add_intervals, median_corrections, FALLBACK_COLUMNS
from mmf_sa.intervals.config import interval_levels
from mmf_sa.intervals.conformal import (
    MARGINAL_POOL, MEAN_ABS_REQUEST, OTHER_GROUP, SERIES_SCALE, conformal_rank, cqr_lower_from_statistics,
    finalize_bounds, fit_from_statistics, fit_plan, fold_scales, interval_metrics, scaled_absolute_error, score_cubes,
    series_scale_factors, shrinkage_weight, stat_requests, upper_quantile, window_bounds, wis_from_metrics,
)
from mmf_sa.intervals.features import ABC_SHARES, SB_ADI, SB_CV2


# --- Features and classes (intervals.spark.series_features, classify) ---------------------------------------------


def series_features(y: np.ndarray, season_length: int, scale_floor: float = 0.0) -> dict:
    """
    Scale and classification features of one series' recent history.
    Parameters:
        y (np.ndarray): Target values in time order (e.g. the last 365 days before the first backtest window).
        season_length (int): Season length of the seasonal-naive scale.
        scale_floor (float): coverage.scale_floor, epsilon. With 0, sigma is the in-sample seasonal-naive MAE, or the
            level (mean |y|) when that is 0. Above 0, sigma = sqrt(MAE^2 + (epsilon level)^2): the MAE, smoothly
            floored at epsilon times the level, so that a near-constant history cannot give a near-zero scale.
    Returns: dict: sigma, level (mean |y|), volume, cv, adi (average demand interval) and cv2 (squared CV of
        non-zero demand).
    """
    y = np.asarray(y, dtype=float)
    snaive_mae = np.mean(np.abs(y[season_length:] - y[:-season_length])) if len(y) > season_length else 0.0
    level = np.mean(np.abs(y)) if len(y) else 0.0
    nz = y[y > 0]
    mean = y.mean() if len(y) else 0.0
    sigma = (np.sqrt(snaive_mae ** 2 + (scale_floor * level) ** 2) if scale_floor > 0
             else snaive_mae if snaive_mae > 0 else level)
    return {
        "sigma": sigma,
        "level": level,
        "volume": y.sum(),
        "cv": y.std() / mean if mean > 0 else np.inf,
        "adi": len(y) / max(len(nz), 1),
        "cv2": (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0,
    }


def classify_series(features: pd.DataFrame) -> pd.DataFrame:
    """
    Adds sb_class (Syntetos-Boylan), abc_class (80/15/5 of volume), xyz_class (terciles of CV, X =
    least volatile) and abc_xyz (e.g. "AX") to a frame of series_features, indexed by series.
    """
    out = features.copy()
    out["sb_class"] = np.select(
        [(out.adi < SB_ADI) & (out.cv2 < SB_CV2), out.adi < SB_ADI, out.cv2 < SB_CV2],
        ["smooth", "erratic", "intermittent"],
        "lumpy",
    )
    # Ties are broken by series id, so that the Spark path (intervals.spark.classify) gives the same classes.
    ids = np.asarray(out.index.astype(str))
    by_volume = np.lexsort((ids, -out["volume"].to_numpy(dtype=float)))
    share = pd.Series(np.cumsum(out["volume"].to_numpy(dtype=float)[by_volume]) / out["volume"].sum(),
                      index=out.index[by_volume])
    out["abc_class"] = (
        pd.cut(share, [-1, ABC_SHARES[0], ABC_SHARES[1], 2], labels=["A", "B", "C"]).astype(str).reindex(out.index)
    )
    if len(out) >= 3:
        rank = np.empty(len(out))
        rank[np.lexsort((ids, out["cv"].to_numpy(dtype=float)))] = np.arange(1, len(out) + 1)
        out["xyz_class"] = pd.qcut(rank, 3, labels=["X", "Y", "Z"]).astype(str)
    else:
        out["xyz_class"] = "X"
    out["abc_xyz"] = out["abc_class"] + out["xyz_class"]
    return out


# --- Pools and the fit of one model (intervals.spark.merged_pools, pool_statistics, calibrate_model_spark) --------


def merge_small_groups(labels, n_windows: int, min_scores_per_group: int) -> np.ndarray:
    """
    Merges groups with fewer than min_scores_per_group scores per step into one OTHER_GROUP pool.
    A group of m series contributes m * n_windows scores per step.
    """
    labels = pd.Series(np.asarray(labels, dtype=object))
    sizes = labels.map(labels.value_counts())
    return labels.where(sizes * n_windows >= min_scores_per_group, OTHER_GROUP).to_numpy()


def _check_cube(name: str, cube: np.ndarray) -> None:
    if cube.ndim != 3:
        raise ValueError(f"{name} must have shape (series, windows, steps), got {cube.shape}")
    if not np.isfinite(cube).all():
        raise ValueError(f"{name} contains non-finite values")


def pools_for(plan: dict, labels, n_series: int, n_windows: int) -> np.ndarray:
    """Pool of each series for a plan: one marginal pool, or its group label merged for n_windows windows."""
    if plan["target"] in ("marginal", "native") or labels is None or not plan.get("grouped", True):
        return np.full(n_series, MARGINAL_POOL, dtype=object)
    return merge_small_groups(labels, n_windows, plan["min_scores_per_group"])


def pool_mean_abs(e: np.ndarray, pools: np.ndarray) -> dict:
    """Mean absolute residual score of each pool, over its series' scores (N, W, H)."""
    return {p: float(np.abs(e[pools == p]).mean()) for p in pd.unique(pools)}


def series_scale_inputs(plan: dict, cubes: dict, pools: np.ndarray):
    """
    The scaled scores es = e / c_i of the series_scale target, added to the cubes, and the pool statistics of the
    pools' mean absolute score ({(pool, 0, MEAN_ABS_REQUEST): (value, False)}). The Spark path computes the same in
    SQL. Returns (cubes, {}) unchanged for other plans.
    """
    if plan["kind"] != "conformal" or plan["target"] != SERIES_SCALE:
        return cubes, {}
    mean_abs = pool_mean_abs(cubes["e"], pools)
    c = series_scale_factors(cubes["e"], pools, mean_abs, plan["kappa"])
    return {**cubes, "es": cubes["e"] / c[:, None, None]}, {(p, 0, MEAN_ABS_REQUEST): (v, False)
                                                             for p, v in mean_abs.items()}


def _native_band(native, level, n, w, h):
    band = (native or {}).get(level)
    if band is None:
        return None
    lo, hi = band
    if lo.shape != (n, w, h) or hi.shape != (n, w, h):
        raise ValueError(f"native band at level {level} must have shape {(n, w, h)}")
    return lo, hi


def numpy_pool_statistics(cubes: dict, pools: np.ndarray, requests: list) -> dict:
    """
    Pool order statistics: {(pool, step, request): (value, infinite)}, step 0 for steps-pooled requests.
    The reference of the Spark path (intervals.spark.pool_statistics).
    """
    out = {}
    for p in pd.unique(pools):
        m = pools == p
        for req in requests:
            score, q, upper, pooled = req
            sub = cubes[score][m]
            if pooled:
                value, inf = upper_quantile(sub.reshape(-1), q) if upper else _lower_quantile(sub.reshape(-1), q)
                out[(p, 0, req)] = (float(value), inf)
            else:
                h = sub.shape[2]
                values, inf = (upper_quantile(sub.reshape(-1, h), q) if upper
                               else _lower_quantile(sub.reshape(-1, h), q))
                for step in range(h):
                    out[(p, step + 1, req)] = (float(values[step]), inf)
    return out


def _lower_quantile(scores: np.ndarray, q: float):
    k, inf = conformal_rank(scores.shape[0], q, upper=False)
    return np.sort(scores, axis=0)[k - 1], inf


def calibrate_model(y, yhat, sigma, pi_conf, labels=None, native=None, clip_lower=None, model=None):
    """
    Calibrates one model's prediction intervals from its backtest, for every configured level.
    Numpy reference of the distributed calibration (intervals.spark), which shares fit_from_statistics.
    Parameters:
        y, yhat (np.ndarray): Actuals and point forecasts of the backtest windows (N, W, H), oldest window first.
        sigma (np.ndarray): Per-series scale (N,), positive.
        pi_conf: The resolved prediction_intervals block.
        labels: Group label per series (N,), for the group target, the series target's shrinkage
            and the CQR group pool. None means one pool.
        native (dict): Optional native bands {level: (lo, hi)} of shape (N, W, H).
        clip_lower (float): Lower bound of the intervals (resolve_clip_lower), or None.
        model (str): The model's name, to use its method_by_model entry; None uses the method of the block.
    Returns: dict level -> dict with
        method ("conformal", "cqr" or "native"), score, target, q_lo and q_hi (N, H), infinite (N,),
        shrinkage_weight (float, or None), metrics {name: (N, W) array} computed leave-one-window-out
        (empty when W < 2), native_metrics {name: (N, W) array} for the uncorrected native band,
        level_free {name: (N, W) array}: scaled_ae, wis and native_wis (the same dict for every level), and sigma
        (N,), the scale the scoring applies q_lo and q_hi with (fold_scales of every window).
    The scores of each fold divide by that fold's scale (fold_scales); the metrics by the history scale sigma, so
    that they compare across models.
    """
    _check_cube("y", y)
    _check_cube("yhat", yhat)
    n, w, h = y.shape
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (n,) or not (sigma > 0).all():
        raise ValueError("sigma must be positive, with one value per series")
    has_band = native is not None
    plan = fit_plan(pi_conf, has_band, model)
    scales = fold_scales(sigma, y, yhat, plan["backtest_scale_floor"])
    results = {}
    for level in interval_levels(pi_conf):
        band = _native_band(native, level, n, w, h)
        if band is not None and clip_lower is not None:
            # Calibration and forecast bands are clipped alike.
            band = (np.maximum(band[0], clip_lower), band[1])
        def fit(fold):
            idx = np.arange(w) if fold == w else np.delete(np.arange(w), fold)
            sub_band = None if band is None else (band[0][:, idx], band[1][:, idx])
            sub = score_cubes(plan, y[:, idx], yhat[:, idx], scales[:, fold], sub_band)
            pools = pools_for(plan, labels, n, len(idx))
            sub, scale_stats = series_scale_inputs(plan, sub, pools)
            m_lo = None
            if plan["kind"] == "cqr" and plan["score"] == "asymmetric" and plan["tail_split"] == "adaptive":
                stats = numpy_pool_statistics(sub, pools, stat_requests(plan, level, "lower"))
                q_lo, _ = cqr_lower_from_statistics(plan, level, sub, pools, stats)
                # Realised lower miss rate of the corrected band; it is close to 0 once lo is clipped.
                m_lo = float(np.mean(sub["slo"] > q_lo[:, None, :]))
            stats = numpy_pool_statistics(sub, pools, stat_requests(plan, level, "main", m_lo))
            stats.update(scale_stats)
            return fit_from_statistics(plan, level, sub, pools, stats, m_lo, horizon=h)

        def bounds(q_lo, q_hi, j):
            # Window j is scored with the fit that left it out, at that fold's scale.
            b = None if band is None else (band[0][:, j:j + 1], band[1][:, j:j + 1])
            return window_bounds(plan, yhat[:, j:j + 1], b, scales[:, j], q_lo, q_hi)

        q_lo, q_hi, infinite = fit(w)
        metrics = {}
        if w >= 2:
            per_window = []
            for j in range(w):
                lo, hi = finalize_bounds(*bounds(*fit(j)[:2], j), clip_lower)
                per_window.append(interval_metrics(y[:, j:j + 1], lo, hi, sigma, level))
            metrics = {k: np.stack([m[k] for m in per_window], axis=1) for k in per_window[0]}
        native_metrics = {}
        if band is not None:
            per_window = [interval_metrics(y[:, j:j + 1], *finalize_bounds(band[0][:, j:j + 1], band[1][:, j:j + 1],
                                                                          clip_lower), sigma, level)
                          for j in range(w)]
            native_metrics = {k: np.stack([m[k] for m in per_window], axis=1) for k in per_window[0]}
        results[level] = {
            "method": plan["kind"], "score": plan["score"], "target": plan["target"], "q_lo": q_lo, "q_hi": q_hi,
            "infinite": np.asarray(infinite, dtype=bool),
            "shrinkage_weight": shrinkage_weight(plan, w, h),
            "metrics": metrics, "native_metrics": native_metrics, "sigma": scales[:, w],
        }
    level_free = _level_free_metrics(y, yhat, sigma, results, interval_levels(pi_conf), native is not None)
    for r in results.values():
        r["level_free"] = level_free
    return results


def _level_free_metrics(y, yhat, sigma, results: dict, levels, has_band: bool) -> dict:
    """
    Metrics that do not belong to one level, as {name: (N, W)}: scaled_ae, and the WIS of the calibrated bands
    (wis, when W >= 2) and of the native bands (native_wis, when every level has one).
    """
    scaled_ae = scaled_absolute_error(y, yhat, sigma)
    out = {"scaled_ae": scaled_ae}
    if results[levels[0]]["metrics"]:
        out["wis"] = wis_from_metrics(scaled_ae, {lv: results[lv]["metrics"]["msis"] for lv in levels}, levels)
    if has_band and all(results[lv]["native_metrics"] for lv in levels):
        out["native_wis"] = wis_from_metrics(scaled_ae, {lv: results[lv]["native_metrics"]["msis"] for lv in levels},
                                             levels)
    return out


# --- Applying the calibration (IntervalCalibrator.fallback_corrections, apply_joined_corrections) -----------------


def mode_value(values: pd.Series):
    """The most frequent value, the smallest on ties (as intervals.spark.mode_by)."""
    counts = values.value_counts()
    return counts[counts == counts.max()].index.min()


def fallback_stats(cal_rows: pd.DataFrame, series_col: str) -> pd.DataFrame:
    """
    The per-level statistics of calibration_output rows that median_corrections consumes (FALLBACK_COLUMNS): per
    level and step, q_lo and q_hi are medians over the series; per level, sigma is the median scale of the series
    (their step-1 rows) and method and score the most frequent. IntervalCalibrator.fallback_corrections computes
    the same frame in Spark.
    """
    steps = cal_rows.groupby(["level", "step"], as_index=False).agg(q_lo=("q_lo", "median"), q_hi=("q_hi", "median"))
    first = cal_rows[cal_rows["step"] == 1].groupby("level").agg(
        sigma=("sigma", "median"), method=("method", mode_value), score=("score", mode_value)).reset_index()
    return steps.merge(first, on="level")[list(FALLBACK_COLUMNS)]


def _corrections(cal_rows: pd.DataFrame, series_col: str):
    """
    Per-(series, level) corrections from calibration_output rows, plus per-level fallbacks (median_corrections of
    fallback_stats) for series without rows.
    """
    rows = cal_rows.sort_values([series_col, "level", "step"])
    per_series = {}
    for (sid, level), g in rows.groupby([series_col, "level"], sort=False):
        per_series[(str(sid), float(level))] = {
            "q_lo": g["q_lo"].to_numpy(float), "q_hi": g["q_hi"].to_numpy(float),
            "sigma": float(g["sigma"].iloc[0]), "method": g["method"].iloc[0], "score": g["score"].iloc[0],
        }
    return per_series, median_corrections(fallback_stats(cal_rows, series_col))


def apply_calibration(forecasts: pd.DataFrame, cal_rows: pd.DataFrame, series_col: str, target: str,
                      levels, output_format: str = "quantile_map"):
    """
    Adds the prediction-interval columns of one model's scoring output, from its calibration_output rows.
    Pure pandas reference of the distributed path (apply_joined_corrections).
    Parameters:
        forecasts (pd.DataFrame): One row per series with series_col, the target array (point forecast)
            and optionally forecast_quantiles (native quantiles at forecast time).
        cal_rows (pd.DataFrame): The model's calibration_output rows.
        series_col, target (str): Column names.
        levels: Central levels in percent.
        output_format (str): quantile_map, lo_hi or both.
    Series without calibration rows use the per-step median correction of the model. Bounds are null
    when they cannot be computed (no calibration at all, or a missing native band).
    Returns: (pd.DataFrame, dict): The forecasts with the interval columns (forecast_quantiles dropped),
        and counts of series that used the fallback or got null bounds.
    """
    levels = sorted(levels)
    per_series, fallback = _corrections(cal_rows, series_col) if len(cal_rows) else ({}, {})
    clip_lower = None
    if len(cal_rows) and cal_rows["clip_lower"].notna().any():
        clip_lower = float(cal_rows["clip_lower"].dropna().iloc[0])
    return _add_intervals(forecasts, lambda i, sid, lv: per_series.get((str(sid), float(lv))), series_col, target,
                          levels, output_format, clip_lower, fallback)


# --- Test drivers: the golden numpy driver and the Spark driver ----------------------------------------------------


def numpy_fit(y, yhat, sigma, pi_conf, level, labels=None, band=None, clip_lower=None, model=None):
    """
    q_lo, q_hi (N, H) and infinite (N,) of one level's calibration on every window, in numpy: the production scores,
    plan and fit (mmf_sa.intervals.conformal) on the pool statistics of numpy_pool_statistics. Only what the golden
    notebook tests need: no series_scale target, no backtest scale floor, and no merging of small groups
    (min_scores_per_group 1). The Spark path is the one calibrate_intervals runs (spark_fit).
    """
    n, w, h = y.shape
    plan = fit_plan(pi_conf, band is not None, model)
    if plan["target"] == SERIES_SCALE or plan["backtest_scale_floor"] > 0:
        raise NotImplementedError("numpy_fit covers the golden variants only")
    if band is not None and clip_lower is not None:
        band = (np.maximum(band[0], clip_lower), band[1])
    cubes = score_cubes(plan, y, yhat, sigma, band)
    grouped = labels is not None and plan["grouped"] and plan["target"] not in ("marginal", "native")
    if grouped and pi_conf["coverage"]["min_scores_per_group"] != 1:
        raise NotImplementedError("numpy_fit does not merge small groups")
    pools = np.asarray(labels, dtype=object) if grouped else np.full(n, MARGINAL_POOL, dtype=object)
    m_lo = None
    if plan["kind"] == "cqr" and plan["score"] == "asymmetric" and plan["tail_split"] == "adaptive":
        stats = numpy_pool_statistics(cubes, pools, stat_requests(plan, level, "lower"))
        q_lo, _ = cqr_lower_from_statistics(plan, level, cubes, pools, stats)
        m_lo = float(np.mean(cubes["slo"] > q_lo[:, None, :]))
    stats = numpy_pool_statistics(cubes, pools, stat_requests(plan, level, "main", m_lo))
    return fit_from_statistics(plan, level, cubes, pools, stats, m_lo, horizon=h)


def spark_frames(spark, ids, y, yhat, sigma, labels, native, extra_rows=()):
    """
    The evaluation_output rows (one per series and window, oldest window first, 7 days apart) and the features
    (sigma, abc_xyz = labels, constant classes) that calibrate_model_spark reads, from backtest cubes (N, W, H) and
    optional native bands {level: (lo, hi)}.
    """
    from mmf_sa.intervals.quantiles import quantile_key
    from mmf_sa.intervals.config import level_quantiles
    n, w, h = y.shape
    dates = pd.date_range("2024-01-01", periods=w, freq="7D")
    rows = []
    for i, sid in enumerate(ids):
        for j in range(w):
            q = None
            if native is not None:
                q = {}
                for lv, (lo, hi) in native.items():
                    k_lo, k_hi = (quantile_key(x) for x in level_quantiles(lv))
                    q[k_lo], q[k_hi] = [float(x) for x in lo[i, j]], [float(x) for x in hi[i, j]]
            rows.append({"uid": sid, "backtest_window_start_date": dates[j], "forecast": [float(x) for x in yhat[i, j]],
                         "actual": [float(x) for x in y[i, j]], "forecast_quantiles": q})
    rows += list(extra_rows)
    schema = ("uid string, backtest_window_start_date timestamp, forecast array<double>, actual array<double>, "
              "forecast_quantiles map<string,array<double>>")
    eval_sdf = spark.createDataFrame(pd.DataFrame(rows), schema)
    feats = pd.DataFrame({"uid": ids, "sigma": np.asarray(sigma, dtype=float), "abc_xyz": labels, "abc_class": "A",
                          "xyz_class": "X", "sb_class": "smooth"})
    return eval_sdf, spark.createDataFrame(feats)


def series_ids(n: int) -> np.ndarray:
    """Series ids whose sort order is their index, as the Spark output is sorted."""
    return np.array([f"s{i:05d}" for i in range(n)], dtype=object)


def _level_of(name: str):
    head, _, tail = name.rpartition("_")
    try:
        value = float(tail)
    except ValueError:
        return name, None
    return head, int(value) if value.is_integer() else value


def spark_fit(spark, y, yhat, sigma, pi_conf, labels=None, native=None, clip_lower=None, model="m", extra_rows=()):
    """
    calibrate_model_spark (the production path) on backtest cubes (N, W, H), with its output rows arranged by series:
    a dict level -> method, score, target, q_lo and q_hi (N, H), infinite (N,), shrinkage_weight, sigma (N,) (the
    scale the scoring applies), metrics and native_metrics {name: (N, W)} (leave-one-window-out), level_free
    {name: (N, W)} and ids (the series kept, in order). Also returns the summary of calibrate_model_spark.
    labels: the series' group labels (abc_xyz, for group_col "auto"); None puts every series in group "A".
    """
    from mmf_sa.intervals import spark as cs
    n = y.shape[0]
    ids = series_ids(n)
    labels = np.full(n, "A", dtype=object) if labels is None else np.asarray(labels, dtype=object)
    eval_sdf, feats = spark_frames(spark, ids, y, yhat, sigma, labels, native, extra_rows)
    result, info = cs.calibrate_model_spark(spark, eval_sdf, feats, "uid", model, pi_conf, clip_lower,
                                            cs.Materializer(spark, "default.pi_tmp"))
    if result is None:
        return {}, info
    out = result.toPandas()
    result.unpersist()
    cal = out[out["kind"] == "calibration"].sort_values(["uid", "level", "step"])
    met = out[out["kind"] == "metric"].sort_values(["uid", "window_date"])
    kept = np.array(sorted(cal["uid"].unique()), dtype=object)
    k = len(kept)
    level_free = {}
    by_level = {}
    for name, g in met.groupby("metric_name"):
        values = g["metric_value"].to_numpy(dtype=float).reshape(k, -1)
        base, lv = _level_of(name)
        if lv is None:
            level_free[name] = values
            continue
        native_metric = base.startswith("native_")
        by_level.setdefault(lv, ({}, {}))[1 if native_metric else 0][base[7:] if native_metric else base] = values
    res = {}
    for level, g in cal.groupby("level"):
        lv = int(level) if float(level).is_integer() else float(level)
        first = g.drop_duplicates("uid")
        weight = first["shrinkage_weight"].iloc[0]
        metrics, native_metrics = by_level.get(lv, ({}, {}))
        res[lv] = {
            "method": first["method"].iloc[0], "score": first["score"].iloc[0],
            "target": first["coverage_target"].iloc[0],
            "q_lo": g["q_lo"].to_numpy(dtype=float).reshape(k, -1),
            "q_hi": g["q_hi"].to_numpy(dtype=float).reshape(k, -1),
            "infinite": first["infinite_bound"].astype(bool).to_numpy(),
            "shrinkage_weight": None if weight is None or pd.isna(weight) else float(weight),
            "sigma": first["sigma"].to_numpy(dtype=float), "metrics": metrics, "native_metrics": native_metrics,
            "level_free": level_free, "ids": kept,
        }
    return res, info

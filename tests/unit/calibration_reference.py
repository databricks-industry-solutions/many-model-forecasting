"""Numpy/pandas reference of the distributed calibration (mmf_sa.intervals.spark and IntervalCalibrator), for tests.

Production never runs this module: calibrate_intervals runs the Spark path. It is the readable statement of the
method that the Spark path is checked against (test_calibration_spark.py, test_calibrate_intervals.py), and what the
golden tests check against the research notebook (test_calibration.py). Both paths share the math of
mmf_sa.intervals.conformal (fit_plan, score_cubes, fit_from_statistics, window_bounds, the metrics); what is here is
the rest, written once more in numpy: the backtest cubes, the features and classes, the pools and their statistics,
the output rows and the application of the corrections.

Backtest values are cubes of shape (N series, W windows, H steps). The validation notebooks (tests/validation) import
it too.
"""
import numpy as np
import pandas as pd

from mmf_sa.exceptions import ConfigurationError
from mmf_sa.intervals.calibration_scoring import _add_intervals, _metric_name, median_corrections, FALLBACK_COLUMNS
from mmf_sa.intervals.config import interval_levels, level_quantiles
from mmf_sa.intervals.conformal import (
    MARGINAL_POOL, MEAN_ABS_REQUEST, OTHER_GROUP, SERIES_SCALE, conformal_rank, cqr_lower_from_statistics,
    finalize_bounds, fit_from_statistics, fit_plan, interval_metrics, scaled_absolute_error, score_cubes,
    series_scale_factors, shrinkage_weight, stat_requests, upper_quantile, window_bounds, wis_from_metrics,
)
from mmf_sa.intervals.features import ABC_SHARES, SB_ADI, SB_CV2
from mmf_sa.intervals.quantiles import quantile_key


# --- Backtest alignment (intervals.spark.long_backtest) -----------------------------------------------------------


def backtest_cubes(frame: pd.DataFrame, series_col: str, levels=(), require_native: bool = False):
    """
    Cubes of one model's backtest rows from evaluation_output.
    Parameters:
        frame (pd.DataFrame): Rows with series_col, backtest_window_start_date, forecast and actual
            arrays, and optionally forecast_quantiles maps.
        series_col (str): Series id column.
        levels: Central levels whose native bands to extract from forecast_quantiles.
        require_native (bool): Whether every window needs its native quantiles (CQR); a series with a window
            without them is dropped, as in intervals.spark.long_backtest.
    Every series keeps its last W windows, W being the most common window count. Series with
    fewer windows, or with arrays of the wrong length or non-finite values, are dropped.
    Missing native quantiles fall back to the point forecast (or drop the series, with require_native).
    Returns: dict with ids (N,), dates (N, W), y and yhat (N, W, H), native {level: (lo, hi)} or None,
        and dropped (number of series dropped).
    """
    frame = frame.sort_values([series_col, "backtest_window_start_date"])
    counts = frame.groupby(series_col).size()
    w = int(counts.mode().iloc[0])
    h = int(pd.Series([np.size(a) if a is not None else 0 for a in frame["forecast"]]).mode().iloc[0])
    has_q = "forecast_quantiles" in frame.columns
    keys = {lv: tuple(quantile_key(q) for q in level_quantiles(lv)) for lv in levels}
    ids, dates, ys, yhats, bands = [], [], [], [], []
    dropped = 0
    for sid, g in frame.groupby(series_col, sort=True):
        g = g.iloc[-w:]
        if len(g) < w:
            dropped += 1
            continue
        if require_native and has_q and g["forecast_quantiles"].isna().any():
            dropped += 1
            continue
        try:
            y = np.stack([np.asarray(a, dtype=float).reshape(-1) for a in g["actual"]])
            yhat = np.stack([np.asarray(a, dtype=float).reshape(-1) for a in g["forecast"]])
        except (ValueError, TypeError):
            dropped += 1
            continue
        if y.shape != (w, h) or yhat.shape != (w, h) or not (np.isfinite(y).all() and np.isfinite(yhat).all()):
            dropped += 1
            continue
        band = {}
        for lv, (k_lo, k_hi) in keys.items():
            los, his = [], []
            for m, fallback in zip(g["forecast_quantiles"] if has_q else [None] * w, yhat):
                # Spark returns map columns as dicts, or as lists of (key, value) pairs with some Arrow versions.
                m = dict(m) if m is not None and not isinstance(m, dict) else (m or {})
                lo = np.asarray(m.get(k_lo, fallback), dtype=float)
                hi = np.asarray(m.get(k_hi, fallback), dtype=float)
                if lo.shape != (h,) or hi.shape != (h,):
                    lo, hi = fallback, fallback
                los.append(np.where(np.isfinite(lo), lo, fallback))
                his.append(np.where(np.isfinite(hi), hi, fallback))
            band[lv] = (np.stack(los), np.stack(his))
        ids.append(sid)
        dates.append(g["backtest_window_start_date"].to_numpy())
        ys.append(y)
        yhats.append(yhat)
        bands.append(band)
    native = None
    if has_q and levels and frame["forecast_quantiles"].notna().any():
        native = {lv: (np.stack([b[lv][0] for b in bands]), np.stack([b[lv][1] for b in bands])) for lv in levels}
    return {
        "ids": np.array(ids, dtype=object),
        "dates": np.array(dates) if dates else np.empty((0, w)),
        "y": np.stack(ys) if ys else np.empty((0, w, h)),
        "yhat": np.stack(yhats) if yhats else np.empty((0, w, h)),
        "native": native if ids else None,
        "dropped": dropped,
    }


# --- Features, classes and group labels (intervals.spark.series_features, classify, label_column) -----------------


def series_features(y: np.ndarray, season_length: int) -> dict:
    """
    Scale and classification features of one series' recent history.
    Parameters:
        y (np.ndarray): Target values in time order (e.g. the last 365 days before the first backtest window).
        season_length (int): Season length of the seasonal-naive scale.
    Returns: dict: sigma (in-sample seasonal-naive MAE, or mean |y| when that is 0), volume, cv,
        adi (average demand interval) and cv2 (squared CV of non-zero demand).
    """
    y = np.asarray(y, dtype=float)
    snaive_mae = np.mean(np.abs(y[season_length:] - y[:-season_length])) if len(y) > season_length else 0.0
    nz = y[y > 0]
    mean = y.mean() if len(y) else 0.0
    return {
        "sigma": snaive_mae if snaive_mae > 0 else (np.mean(np.abs(y)) if len(y) else 0.0),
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


def group_labels(features: pd.DataFrame, pi_conf):
    """
    Group label per series (in the order of features.index) for coverage.group_col, or None.
    "auto" is ABC x XYZ; several columns are combined as "a|b".
    """
    group_col = pi_conf["coverage"]["group_col"]
    if group_col is None:
        return None
    cols = ["abc_xyz"] if group_col == "auto" else ([group_col] if isinstance(group_col, str) else list(group_col))
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise ConfigurationError(f"prediction_intervals.coverage.group_col: column(s) {missing} not found")
    return features[cols].astype(str).agg("|".join, axis=1).to_numpy(dtype=object)


def positive_sigma(sigma: np.ndarray):
    """
    Replaces non-positive or missing scales (e.g. all-zero history) by the median positive scale.
    Returns: (np.ndarray, int): The scales and the number of series replaced.
    """
    sigma = np.asarray(sigma, dtype=float)
    bad = ~(np.isfinite(sigma) & (sigma > 0))
    if bad.all():
        return np.ones_like(sigma), int(bad.sum())
    return np.where(bad, np.median(sigma[~bad]), sigma), int(bad.sum())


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
        (empty when W < 2), native_metrics {name: (N, W) array} for the uncorrected native band, and
        level_free {name: (N, W) array}: scaled_ae, wis and native_wis (the same dict for every level).
    """
    _check_cube("y", y)
    _check_cube("yhat", yhat)
    n, w, h = y.shape
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != (n,) or not (sigma > 0).all():
        raise ValueError("sigma must be positive, with one value per series")
    has_band = native is not None
    plan = fit_plan(pi_conf, has_band, model)
    results = {}
    for level in interval_levels(pi_conf):
        band = _native_band(native, level, n, w, h)
        if band is not None and clip_lower is not None:
            # Calibration and forecast bands are clipped alike.
            band = (np.maximum(band[0], clip_lower), band[1])
        cubes = score_cubes(plan, y, yhat, sigma, band)

        def fit(idx):
            sub = {k: v[:, idx] for k, v in cubes.items()}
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
            b = None if band is None else (band[0][:, j:j + 1], band[1][:, j:j + 1])
            return window_bounds(plan, yhat[:, j:j + 1], b, sigma, q_lo, q_hi)

        q_lo, q_hi, infinite = fit(np.arange(w))
        metrics = {}
        if w >= 2:
            per_window = []
            for j in range(w):
                lo, hi = finalize_bounds(*bounds(*fit(np.delete(np.arange(w), j))[:2], j), clip_lower)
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
            "metrics": metrics, "native_metrics": native_metrics,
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


# --- Output rows (the rows calibrate_model_spark writes) ----------------------------------------------------------


def calibration_rows(model: str, series_col: str, ids, results: dict, features: pd.DataFrame, labels,
                     n_windows: int, min_scores_per_group: int, clip_lower) -> pd.DataFrame:
    """
    calibration_output rows of one model: one row per series, step and level.
    q_lo and q_hi are in units of sigma (or 1 for score "signed"; of the native half-width for CQR "scaled").
    """
    n = len(ids)
    feats = features.loc[ids]
    if labels is None:
        pool = np.full(n, MARGINAL_POOL, dtype=object)
    else:
        pool = merge_small_groups(labels, n_windows, min_scores_per_group)
    frames = []
    for level, r in results.items():
        h = r["q_lo"].shape[1]
        pool_key = (np.full(n, MARGINAL_POOL, dtype=object) if r["target"] == "marginal"
                    else np.full(n, "", dtype=object) if r["method"] == "native" else pool)
        frames.append(pd.DataFrame({
            "model": model,
            "method": r["method"],
            "score": r["score"],
            "coverage_target": r["target"],
            series_col: np.repeat(np.asarray(ids, dtype=object), h),
            "pool_key": np.repeat(pool_key, h),
            "step": np.tile(np.arange(1, h + 1), n),
            "level": float(level),
            "q_lo": r["q_lo"].ravel(),
            "q_hi": r["q_hi"].ravel(),
            "n_windows": n_windows,
            "shrinkage_weight": r["shrinkage_weight"],
            "infinite_bound": np.repeat(r["infinite"], h),
            "clip_lower": clip_lower,
            "sigma": np.repeat(feats["sigma"].to_numpy(dtype=float), h),
            "abc_class": np.repeat(feats["abc_class"].to_numpy(dtype=object), h),
            "xyz_class": np.repeat(feats["xyz_class"].to_numpy(dtype=object), h),
            "sb_class": np.repeat(feats["sb_class"].to_numpy(dtype=object), h),
        }))
    return pd.concat(frames, ignore_index=True)


def metric_rows(model: str, series_col: str, ids, dates, results: dict) -> pd.DataFrame:
    """
    Interval metric rows of one model for evaluation_output: one row per series, window and metric
    (coverage_<L>, miss_lo_<L>, miss_hi_<L>, msis_<L>, width_<L>, computed leave-one-window-out, and native_* for the
    native band). The level-free metrics (scaled_ae, wis, native_wis) are the same for every level, so they are
    written once, from the first level.
    """
    n, w = dates.shape
    frames = []
    for level, r in results.items():
        for native, metrics in ((False, r["metrics"]), (True, r["native_metrics"])):
            for name, values in metrics.items():
                frames.append(pd.DataFrame({
                    series_col: np.repeat(np.asarray(ids, dtype=object), w),
                    "backtest_window_start_date": dates.ravel(),
                    "metric_name": _metric_name(name, level, native),
                    "metric_value": values.ravel(),
                }))
    for name, values in (next(iter(results.values()))["level_free"].items() if results else []):
        frames.append(pd.DataFrame({
            series_col: np.repeat(np.asarray(ids, dtype=object), w),
            "backtest_window_start_date": dates.ravel(),
            "metric_name": name,
            "metric_value": values.ravel(),
        }))
    if not frames:
        return pd.DataFrame(columns=[series_col, "backtest_window_start_date", "metric_name", "metric_value"])
    out = pd.concat(frames, ignore_index=True)
    out["model"] = model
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

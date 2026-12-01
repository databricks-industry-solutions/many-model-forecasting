"""Applying the calibration to forecasts: apply_joined_corrections, which runs in mapInPandas at scoring time, and the
fallback corrections of series without calibration. The native interval columns of scoring_output are
mmf_sa.intervals.scoring.

Pandas, apart from the column names (intervals.scoring). The pandas reference (apply_calibration) and the builders of
the calibration_output and metric rows are in tests/unit/calibration_reference.py.
"""
from typing import Optional

import numpy as np
import pandas as pd

from mmf_sa.intervals.config import level_quantiles
from mmf_sa.intervals.conformal import finalize_bounds
from mmf_sa.intervals.quantiles import quantile_key
from mmf_sa.intervals.scoring import interval_column, quantiles_column


def _metric_name(name: str, level: Optional[float], native: bool) -> str:
    """Metric name with its level suffix, e.g. coverage_80 or native_msis_95; level None gives a level-free name."""
    suffix = "" if level is None else f"_{level:g}"
    return f"{'native_' if native else ''}{name}{suffix}"


def _as_dict(m):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return {}
    return dict(m) if not isinstance(m, dict) else m


# Columns of the per-level statistics that median_corrections consumes: one row per level and step.
FALLBACK_COLUMNS = ("level", "step", "q_lo", "q_hi", "sigma", "method", "score")


def series_bounds(yhat: np.ndarray, native: dict, corr: dict, level: float, clip_lower):
    """
    Interval bounds of one series' forecast for one level.
    Parameters:
        yhat (np.ndarray): Point forecast (H,).
        native (dict): The series' native quantiles {key: array (H,)} (may be empty).
        corr (dict): q_lo, q_hi (H,), sigma, method and score of the series from calibration_output.
        level (float): Central level in percent.
        clip_lower (float): Lower bound, or None.
    Returns: (lo, hi) arrays (H,), or None when the method needs a native band that is missing or not finite.
    """
    h = len(yhat)
    q_lo, q_hi = corr["q_lo"][:h], corr["q_hi"][:h]
    if len(q_lo) != h:
        return None
    sigma = corr["sigma"]
    if corr["method"] == "conformal":
        scale = sigma if corr["score"] == "signed_normalized" else 1.0
        lo, hi = yhat + scale * q_lo, yhat + scale * q_hi
    else:
        k_lo, k_hi = (quantile_key(q) for q in level_quantiles(level))
        if k_lo not in native or k_hi not in native:
            return None
        lo, hi = np.asarray(native[k_lo], dtype=float), np.asarray(native[k_hi], dtype=float)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return None  # no finite band to correct: no bounds, as for a missing band
        if clip_lower is not None:
            lo = np.maximum(lo, clip_lower)
        if corr["method"] == "cqr":
            if corr["score"] == "scaled":
                half = np.maximum((hi - lo) / 2, 1e-3 * sigma)
                lo, hi = yhat - q_lo * half, yhat + q_hi * half
            else:
                lo, hi = lo - sigma * q_lo, hi + sigma * q_hi
    lo, hi = finalize_bounds(lo, hi, clip_lower)
    return lo, hi


def correction_column(level_index: int, field: str) -> str:
    """Wide column of a forecast batch holding one correction field (q_lo, q_hi, sigma, method, score) of one level."""
    return f"_corr{level_index}_{field}"


CORRECTION_FIELDS = ("q_lo", "q_hi", "sigma", "method", "score")

# Column of a forecast batch with the own scale of a series without calibration rows
# (IntervalCalibrator.fallback_scales): its fallback correction uses it instead of the median sigma. Null when the
# series has no usable scale.
FALLBACK_SIGMA_COLUMN = "_corr_fallback_sigma"


def nest_bounds(level_bounds: dict, median: np.ndarray = None) -> dict:
    """
    Makes the intervals of one series nested, so that its quantiles do not cross: each level is widened to contain
    the next narrower one, and the narrowest one to contain the median (if given).
    Levels are calibrated independently, and the per-series step profile of pooled conformal scores can order them
    the wrong way on zero-heavy series. Widening keeps every level's calibrated coverage (it can only increase).
    Parameters:
        level_bounds (dict): level -> (lo, hi) arrays (H,).
        median (np.ndarray): Native median (H,), or None.
    Returns: dict level -> (lo, hi), nested.
    """
    out, inner = {}, (median, median) if median is not None else None
    for lv in sorted(level_bounds):
        lo, hi = level_bounds[lv]
        if inner is not None:
            lo, hi = np.minimum(lo, inner[0]), np.maximum(hi, inner[1])
        out[lv] = inner = (lo, hi)
    return out


def _add_intervals(forecasts: pd.DataFrame, corrections, series_col: str, target: str, levels, output_format: str,
                   clip_lower, fallback: dict, fallback_sigma=None):
    """
    Shared loop of apply_joined_corrections and its reference (calibration_reference.apply_calibration).
    corrections(i, sid, level) returns the series' correction dict for a level, or None. A series without one uses the
    fallback correction of the level, with its own scale fallback_sigma[i] when that is positive (else the fallback's
    median sigma): the median q is in units of sigma, the scale is the series'.
    """
    out = forecasts.drop(columns=["forecast_quantiles"], errors="ignore")
    out = out[[c for c in out.columns if not str(c).startswith("_corr")]].copy()
    natives = (forecasts["forecast_quantiles"].map(_as_dict) if "forecast_quantiles" in forecasts.columns
               else pd.Series([{}] * len(forecasts), index=forecasts.index))
    maps, bounds = [], {(side, lv): [] for lv in levels for side in ("lo", "hi")}
    stats = {"fallback": 0, "null": 0}
    for i, (sid, yhat, native) in enumerate(zip(forecasts[series_col], forecasts[target], natives)):
        yhat = None if yhat is None else np.asarray(yhat, dtype=float)
        if yhat is None or not np.isfinite(yhat).all():
            # A missing forecast, or one with a non-finite step (a failed model): no intervals, not NaN bounds.
            stats["null"] += yhat is not None
            maps.append(None)
            for key in bounds:
                bounds[key].append(None)
            continue
        qmap, used_fallback, missing, median = {}, False, False, None
        level_bounds = {}
        for lv in levels:
            corr = corrections(i, sid, lv)
            if corr is None:
                corr, used_fallback = fallback.get(float(lv)), True
                own = None if fallback_sigma is None else fallback_sigma[i]
                if corr is not None and own is not None and not pd.isna(own) and own > 0:
                    corr = {**corr, "sigma": float(own)}
            b = series_bounds(yhat, native, corr, lv, clip_lower) if corr is not None else None
            if b is None:
                missing = True
                continue
            level_bounds[lv] = b
            if corr["method"] != "conformal" and "0.5" in native:
                median = np.asarray(native["0.5"], dtype=float)
                if clip_lower is not None:
                    median = np.maximum(median, clip_lower)
        level_bounds = nest_bounds(level_bounds, median)
        for lv in levels:
            if lv not in level_bounds:
                bounds[("lo", lv)].append(None)
                bounds[("hi", lv)].append(None)
                continue
            lo, hi = level_bounds[lv]
            k_lo, k_hi = (quantile_key(q) for q in level_quantiles(lv))
            qmap[k_lo], qmap[k_hi] = [float(x) for x in lo], [float(x) for x in hi]
            bounds[("lo", lv)].append([float(x) for x in lo])
            bounds[("hi", lv)].append([float(x) for x in hi])
        if median is not None and qmap:
            qmap["0.5"] = [float(x) for x in median]
        stats["fallback"] += used_fallback
        stats["null"] += missing
        maps.append({k: qmap[k] for k in sorted(qmap, key=float)} if qmap else None)
    if output_format in ("quantile_map", "both"):
        out[quantiles_column(target)] = maps
    if output_format in ("lo_hi", "both"):
        for (side, lv), values in bounds.items():
            out[interval_column(target, side, lv)] = values
    return out, stats


def apply_joined_corrections(batch: pd.DataFrame, series_col: str, target: str, levels, output_format: str,
                             clip_lower, fallback: dict):
    """
    Adds the prediction-interval columns to a batch of forecasts that carry their own corrections in the
    correction_column(i, field) columns (level i of sorted levels; null when the series has no calibration).
    Runs in mapInPandas at scoring time, so that nothing is collected to the driver.
    Parameters:
        fallback (dict): level -> correction dict used for series without calibration (median_corrections). A series
            with its own scale in FALLBACK_SIGMA_COLUMN uses it instead of the fallback's median sigma.
    Returns: (pd.DataFrame, dict): As apply_calibration; the correction columns are dropped.
    """
    levels = sorted(levels)
    cols = {(j, f): batch[correction_column(j, f)].to_numpy() for j in range(len(levels)) for f in CORRECTION_FIELDS
            if correction_column(j, f) in batch.columns}
    index = {float(lv): j for j, lv in enumerate(levels)}

    def corrections(i, sid, lv):
        j = index[float(lv)]
        if (j, "q_lo") not in cols:
            return None
        q_lo = cols[(j, "q_lo")][i]
        if q_lo is None or (isinstance(q_lo, float) and np.isnan(q_lo)):
            return None
        return {"q_lo": np.asarray(q_lo, dtype=float), "q_hi": np.asarray(cols[(j, "q_hi")][i], dtype=float),
                "sigma": float(cols[(j, "sigma")][i]), "method": cols[(j, "method")][i],
                "score": cols[(j, "score")][i]}

    fallback_sigma = batch[FALLBACK_SIGMA_COLUMN].to_numpy() if FALLBACK_SIGMA_COLUMN in batch.columns else None
    return _add_intervals(batch, corrections, series_col, target, levels, output_format, clip_lower, fallback,
                          fallback_sigma)


def median_corrections(stats: pd.DataFrame) -> dict:
    """
    Fallback corrections per level, from the statistics of fallback_stats (FALLBACK_COLUMNS): one row per level and
    step, with q_lo and q_hi, and the level's sigma, method and score.
    """
    fallback = {}
    for level, g in stats.sort_values(["level", "step"]).groupby("level"):
        fallback[float(level)] = {
            "q_lo": g["q_lo"].to_numpy(float), "q_hi": g["q_hi"].to_numpy(float),
            "sigma": float(g["sigma"].iloc[0]), "method": g["method"].iloc[0], "score": g["score"].iloc[0],
        }
    return fallback

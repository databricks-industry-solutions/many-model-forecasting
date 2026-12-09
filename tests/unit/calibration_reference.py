"""Test oracle and drivers of the calibration (mmf_sa.intervals.spark), for tests.

Production never runs this module: calibrate_intervals runs the Spark path. What is here:
- numpy_pool_statistics: the pool order statistics by a sort and a conformal rank on small arrays, the oracle of
  spark.pool_statistics;
- numpy_fit: the production scores, plan and fit (mmf_sa.intervals.conformal) on those statistics, for one level
  calibrated on every window; the golden tests (test_calibration.py) check it against the research notebook, and
  test_calibration_spark.py checks calibrate_model_spark against it;
- spark_fit: calibrate_model_spark on backtest cubes, its output rows arranged by series (spark_frames builds its
  input rows).

Backtest values are cubes of shape (N series, W windows, H steps).
"""
import numpy as np
import pandas as pd

from mmf_sa.intervals.conformal import (
    MARGINAL_POOL, SERIES_SCALE, conformal_rank, cqr_lower_from_statistics, fit_from_statistics, fit_plan,
    score_cubes, stat_requests, upper_quantile,
)


# --- The oracle of the pool order statistics (spark.pool_statistics) ----------------------------------------------


def numpy_pool_statistics(cubes: dict, pools: np.ndarray, requests: list) -> dict:
    """
    Pool order statistics: {(pool, step, request): (value, infinite)}, step 0 for steps-pooled requests, by a sort and
    a conformal rank: the oracle of spark.pool_statistics.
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


# --- Drivers: numpy_fit (golden tests) and spark_fit (the production path) ------------------------------------------


def numpy_fit(y, yhat, sigma, pi_conf, level, labels=None, band=None, clip_lower=None, model=None):
    """
    q_lo, q_hi (N, H) and infinite (N,) of one level's calibration on every window, in numpy: the production scores,
    plan and fit (mmf_sa.intervals.conformal) on the pool statistics of numpy_pool_statistics. No series_scale target,
    no backtest scale floor (pass the floored scale as sigma), and no merging of small groups (pass the merged labels,
    with min_scores_per_group 1). The Spark path is the one calibrate_intervals runs (spark_fit).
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

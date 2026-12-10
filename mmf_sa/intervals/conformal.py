"""Conformal and CQR calibration of the prediction intervals, as pure numpy/pandas functions.

Backtest values are cubes of shape (N series, W windows, H steps). Interval levels are central levels in percent
(80 means the 10%-90% interval). This is the math of the distributed calibration (intervals.spark), which runs it
in pandas UDFs.

The math was ported from the experiment that chose the defaults.
"""
import logging
import math
from typing import Optional

import numpy as np
import pandas as pd

from mmf_sa.intervals.calibration_config import model_method
from mmf_sa.intervals.config import interval_levels

_logger = logging.getLogger(__name__)


OTHER_GROUP = "__other__"

MARGINAL_POOL = "__all__"

# Coverage target that shrinks a scale estimate of each series toward its pool (an option), see series_scale_factors.
SERIES_SCALE = "series_scale"

# Pool statistic of the series_scale target: the mean absolute residual score of the pool.
MEAN_ABS_REQUEST = ("e", "mean_abs", None, True)

# Floor of the denominator of a step profile (step_ratio), as a fraction of the pool's spread.
PROFILE_FLOOR = 0.1


def conformal_rank(n: int, q: float, upper: bool):
    """
    1-based finite-sample conformal rank of the q-quantile of n scores.
    Parameters:
        n (int): Number of scores.
        q (float): Quantile level in (0, 1).
        upper (bool): True for an upper quantile (ceil((n+1)q)), False for a lower one (floor((n+1)q)).
    Returns: (int, bool): The rank clipped to [1, n], and whether it had to be clipped (an infinite bound).
    """
    pos = round((n + 1) * q, 8)
    k = math.ceil(pos) if upper else math.floor(pos)
    return min(max(k, 1), n), (k < 1 or k > n)


def windows_for_finite_bounds(level: float) -> int:
    """
    Fewest scores for which both conformal ranks of a central level are finite: 9 at 80%, 39 at 95%.
    With pool_horizon "auto", a series' horizon steps are pooled when it has fewer backtest windows than this
    for the widest calibrated level, since each step alone has only W scores.
    """
    a = 1 - level / 100
    n = 1
    while conformal_rank(n, 1 - a / 2, True)[1] or conformal_rank(n, a / 2, False)[1]:
        n += 1
    return n


def tail_quantiles(scores: np.ndarray, level: float):
    """
    Lower and upper conformal quantiles of signed scores for a central level, along axis 0.
    Parameters:
        scores (np.ndarray): Scores of shape (n, ...).
        level (float): Central level in percent.
    Returns: (np.ndarray, np.ndarray, bool): q_lo and q_hi of shape scores.shape[1:], and whether a rank was clipped.
    """
    a = (1 - level / 100) / 2
    n = scores.shape[0]
    s = np.sort(scores, axis=0)
    k_lo, inf_lo = conformal_rank(n, a, upper=False)
    k_hi, inf_hi = conformal_rank(n, 1 - a, upper=True)
    return s[k_lo - 1], s[k_hi - 1], (inf_lo or inf_hi)


def upper_quantile(scores: np.ndarray, q: float):
    """
    Upper conformal quantile at level q along axis 0.
    Returns: (np.ndarray, bool): The quantile of shape scores.shape[1:], and whether the rank was clipped.
    """
    k, inf = conformal_rank(scores.shape[0], q, upper=True)
    return np.sort(scores, axis=0)[k - 1], inf


def series_scale_factors(e: np.ndarray, pools: np.ndarray, mean_abs: dict, kappa: float) -> np.ndarray:
    """
    Scale factor of each series for the series_scale target: its mean absolute residual score d_i, shrunk toward
    its pool's d_pool with weight n_i / (n_i + kappa), relative to d_pool:
    c_i = (n_i d_i + kappa d_pool) / ((n_i + kappa) d_pool), where n_i is the series' number of scores (W x H).
    A mean is estimated well from a few windows where a tail quantile (e.g. 97.5%) is not: the tail comes from the
    pool, the width from the series. c_i is 1 when the pool's d_pool is 0.
    Parameters:
        e (np.ndarray): Residual scores (N, W, H).
        pools (np.ndarray): Pool of each series (N,).
        mean_abs (dict): d_pool of each pool (pool_mean_abs).
    Returns: np.ndarray (N,).
    """
    n = e.shape[0]
    a = np.abs(e.reshape(n, -1))
    n_i = a.shape[1]
    d_i = a.mean(axis=1)
    d_pool = np.array([mean_abs[p] for p in pools], dtype=float)
    out = np.ones(n)
    ok = d_pool > 0
    out[ok] = (n_i * d_i[ok] + kappa * d_pool[ok]) / ((n_i + kappa) * d_pool[ok])
    return out


def shrinkage_weight(plan: dict, w: int, h: int):
    """Weight of a series' own estimate in its shrinkage: W / (W + kappa) for the series target (tail quantiles),
    W H / (W H + kappa) for series_scale (mean absolute score), None otherwise."""
    if not plan.get("kappa"):
        return None
    if plan["target"] == SERIES_SCALE:
        return (w * h) / (w * h + plan["kappa"])
    return w / (w + plan["kappa"])


def native_half_width(lo: np.ndarray, hi: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Half-width of a native band, floored at 1e-3 * sigma so that a zero-width band cannot blow up a score."""
    return np.maximum((hi - lo) / 2, 1e-3 * sigma[:, None, None])


def residual_bounds(yhat: np.ndarray, sigma: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray):
    """Bounds yhat + sigma * q for residual quantiles q of shape (N, H), applied to forecasts (N, K, H)."""
    s3 = sigma[:, None, None]
    return yhat + s3 * q_lo[:, None, :], yhat + s3 * q_hi[:, None, :]


def cqr_bounds(yhat: np.ndarray, lo: np.ndarray, hi: np.ndarray, sigma: np.ndarray,
               q_lo: np.ndarray, q_hi: np.ndarray, score: str = "asymmetric"):
    """Corrected bounds of native bands (N, K, H), for CQR corrections of shape (N, H) from fit_from_statistics."""
    if score == "scaled":
        half = native_half_width(lo, hi, sigma)
        return yhat - q_lo[:, None, :] * half, yhat + q_hi[:, None, :] * half
    s3 = sigma[:, None, None]
    return lo - s3 * q_lo[:, None, :], hi + s3 * q_hi[:, None, :]


def finalize_bounds(lo: np.ndarray, hi: np.ndarray, clip_lower=None):
    """Clips lo at clip_lower (if not None), then uncrosses the bounds (hi >= lo)."""
    if clip_lower is not None:
        lo = np.maximum(lo, clip_lower)
    return lo, np.maximum(hi, lo)


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, sigma: np.ndarray, level: float):
    """
    Per-series interval metrics on held-out windows.
    msis is the mean interval score (Gneiting and Raftery, 2007) over sigma. It equals (2/alpha) times the sum of the
    pinball losses of the two tails at alpha/2 and 1 - alpha/2, which is why no separate pinball metric is kept.
    miss_lo and miss_hi are the shares of points below lo and above hi, so coverage + miss_lo + miss_hi = 1.
    Parameters:
        y, lo, hi (np.ndarray): Actuals and bounds (N, K, H).
        sigma (np.ndarray): Per-series scale (N,), used to make width and interval score comparable.
        level (float): Central level in percent.
    Returns: dict of (N,) arrays: coverage, miss_lo (y < lo), miss_hi (y > hi), msis (mean interval score / sigma)
        and width (mean width / sigma).
    """
    a = 1 - level / 100
    s3 = sigma[:, None, None]
    cover = (y >= lo) & (y <= hi)
    iscore = ((hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)) / s3
    return {
        "coverage": cover.mean(axis=(1, 2)),
        "miss_lo": (y < lo).mean(axis=(1, 2)),
        "miss_hi": (y > hi).mean(axis=(1, 2)),
        "msis": iscore.mean(axis=(1, 2)),
        "width": ((hi - lo) / s3).mean(axis=(1, 2)),
    }


def scaled_absolute_error(y: np.ndarray, yhat: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """
    Mean |y - yhat| / sigma of each window, from the point forecast. It is the same for every model, native or not,
    and does not depend on the level. Parameters: y, yhat (N, W, H); sigma (N,). Returns: (N, W).
    """
    return (np.abs(y - yhat) / sigma[:, None, None]).mean(axis=2)


def wis_weights(levels):
    """
    Weights of the weighted interval score (Bracher et al., 2021), a quantile-based approximation of CRPS:
    wis = (w_ae * scaled_ae + sum_k w_k * msis_k) / d, with w_ae = 0.5, w_k = alpha_k / 2, alpha_k = 1 - L_k / 100
    and d = K + 0.5 for K levels. The numpy wis_from_metrics and the Spark combined_wis (calibrator) both use them.
    The point term is the point forecast's error |y - yhat| (scaled_ae), where Bracher et al. use the median's
    |y - median|: the term is the same for a model's calibrated and native bands, so the two compare fairly, and it
    exists for models without a native median. The values are therefore not comparable with published WIS, except
    for models whose point forecast is their median.
    Returns: (w_ae, {level: w_k}, d).
    """
    return 0.5, {lv: (1 - lv / 100) / 2 for lv in levels}, len(levels) + 0.5


def wis_from_metrics(scaled_ae: np.ndarray, msis_by_level: dict, levels) -> np.ndarray:
    """
    The wis of wis_weights, exact on the scaled scale because every term is a mean over the same points.
    Parameters:
        scaled_ae (np.ndarray): scaled_absolute_error of the window(s), any shape.
        msis_by_level (dict): level -> msis of the same shape, for every level in levels.
        levels: The calibrated central levels in percent.
    Returns: np.ndarray of the shape of scaled_ae.
    """
    w_ae, w_level, d = wis_weights(levels)
    total = w_ae * np.asarray(scaled_ae, dtype=float)
    for lv in levels:
        total = total + w_level[lv] * msis_by_level[lv]
    return total / d


def fit_plan(pi_conf, has_band: bool, model: Optional[str] = None) -> dict:
    """
    How one model is calibrated at every level: the method, score, pool and settings.
    method auto (or cqr) uses CQR when the model has native bands, otherwise conformal calibration of its
    residuals; native keeps the bands. The method is the model's (model_method).
    """
    cov = pi_conf["coverage"]
    method = model_method(pi_conf, model)
    if method in ("native", "cqr") and not has_band:
        _logger.warning(f"calibration method {method!r} for {model or 'the model'} needs a native band "
                        "it does not have; falling back to conformal calibration of its residuals.")
    kind = "conformal" if not has_band or method == "conformal" else ("native" if method == "native" else "cqr")
    if kind == "cqr":
        score, target = pi_conf["cqr_score"], pi_conf["cqr_pool"]
    elif kind == "native":
        score, target = "native", "native"
    else:
        score, target = pi_conf["score"], cov["target"]
    return {
        "kind": kind, "score": score, "target": target,
        "kappa": cov["shrinkage_kappa"] if target in ("series", SERIES_SCALE) else None,
        "tail_split": pi_conf["cqr_tail_split"], "pool_horizon": cov["pool_horizon"],
        # pool_horizon "auto" pools a series' horizon steps when it has fewer windows than this.
        "pool_windows": windows_for_finite_bounds(max(interval_levels(pi_conf))),
        "min_scores_per_group": cov["min_scores_per_group"],
        # The scale the scores divide by, floored at c times the series' backtest MAE (fold_scales); 0 when the scores
        # are not normalized.
        "backtest_scale_floor": float(cov["backtest_scale_floor"]) if (
            kind != "conformal" or pi_conf["score"] == "signed_normalized") and kind != "native" else 0.0,
        # Without group_col there are no groups, whatever labels are passed (as the Spark path's label_column).
        "grouped": cov["group_col"] is not None,
    }


def score_cubes(plan: dict, y, yhat, sigma, band=None) -> dict:
    """
    Calibration scores of a plan, as cubes (N, W, H). The Spark path computes the same expressions in SQL.
    band (lo, hi) must already be clipped at clip_lower.
    """
    s3 = sigma[:, None, None]
    if plan["kind"] == "conformal":
        scale = s3 if plan["score"] == "signed_normalized" else np.ones_like(s3)
        return {"e": (y - yhat) / scale}
    if plan["kind"] == "native":
        return {}
    lo, hi = band
    if plan["score"] == "symmetric":
        return {"sym": np.maximum(lo - y, y - hi) / s3}
    if plan["score"] == "scaled":
        return {"scl": np.abs(y - yhat) / native_half_width(lo, hi, sigma)}
    return {"slo": (lo - y) / s3, "shi": (y - hi) / s3}


def stat_requests(plan: dict, level: float, phase: str = "main", m_lo: float = None) -> list:
    """
    Pool order statistics a plan needs at a level: (score, q, upper, steps_pooled) tuples.
    phase "lower" is the first pass of the adaptive CQR split (lower tail only); "main" is everything
    else, with the upper tail at 1 - alpha + m_lo for the adaptive split.
    """
    a = 1 - level / 100
    series = plan["target"] == "series"
    if plan["kind"] == "conformal" and plan["target"] == SERIES_SCALE:
        # Per step, and over all steps for pools too small for a finite per-step rank.
        return [("es", a / 2, False, False), ("es", 1 - a / 2, True, False),
                ("es", a / 2, False, True), ("es", 1 - a / 2, True, True)]
    if plan["kind"] == "conformal":
        reqs = [("e", a / 2, False, False), ("e", 1 - a / 2, True, False)]
        if series:
            reqs += [("e", a / 2, False, True), ("e", 1 - a / 2, True, True)]
        return reqs
    if plan["kind"] != "cqr":
        return []

    def upper(score, q):
        return [(score, q, True, False)] + ([(score, q, True, True)] if series else [])

    if plan["score"] == "symmetric":
        return upper("sym", 1 - a)
    if plan["score"] == "scaled":
        return upper("scl", 1 - a)
    lower = upper("slo", 1 - a / 2)
    if plan["tail_split"] == "equal":
        return lower + upper("shi", 1 - a / 2)
    if phase == "lower":
        return lower
    return lower + upper("shi", adaptive_upper_level(level, m_lo))


def adaptive_upper_level(level: float, m_lo: float) -> float:
    """Upper-tail quantile level of the adaptive CQR split, from the lower tail's realised miss rate m_lo."""
    a = 1 - level / 100
    return min(1 - a + m_lo, 1 - a / 2)


def _lookup(stats: dict, pools: np.ndarray, req: tuple, h: int):
    """Per-series values (N, H) and infinite flags (N,) of a per-step request (looked up once per pool)."""
    uniq, inv = np.unique(np.asarray(pools, dtype=object).astype(str), return_inverse=True)
    by_pool = {str(p): p for p in pools}
    values = np.array([[stats[(by_pool[u], step + 1, req)][0] for step in range(h)] for u in uniq], dtype=float)
    inf = np.array([stats[(by_pool[u], 1, req)][1] for u in uniq], dtype=bool)
    return values.reshape(len(uniq), h)[inv], inf[inv]


def _lookup_pooled(stats: dict, pools: np.ndarray, req: tuple) -> np.ndarray:
    return _lookup_pooled_inf(stats, pools, req)[0]


def _lookup_pooled_inf(stats: dict, pools: np.ndarray, req: tuple):
    """Per-series values (N,) and infinite flags (N,) of a steps-pooled request."""
    uniq, inv = np.unique(np.asarray(pools, dtype=object).astype(str), return_inverse=True)
    by_pool = {str(p): p for p in pools}
    values = np.array([stats[(by_pool[u], 0, req)][0] for u in uniq], dtype=float)
    inf = np.array([stats[(by_pool[u], 0, req)][1] for u in uniq], dtype=bool)
    return values[inv], inf[inv]


def _pooled_upper(stats, pools, cubes, score, q, kappa, w, h):
    req = (score, q, True, False)
    out, inf = _lookup(stats, pools, req, h)
    if kappa is None:
        return out, inf
    n = len(pools)
    q_series, _ = upper_quantile(cubes[score].reshape(n, -1).T, q)
    q_all = _lookup_pooled(stats, pools, (score, q, True, True))
    lam = w / (w + kappa)
    return lam * (q_series[:, None] + out - q_all[:, None]) + (1 - lam) * out, inf


def cqr_lower_from_statistics(plan, level, cubes, pools, stats):
    """Lower-tail CQR correction (N, H) of the asymmetric score, from pool statistics."""
    n, w, h = cubes["slo"].shape
    a = 1 - level / 100
    return _pooled_upper(stats, pools, cubes, "slo", 1 - a / 2, plan["kappa"], w, h)


def fold_scales(sigma: np.ndarray, y: np.ndarray, yhat: np.ndarray, floor: float) -> np.ndarray:
    """
    The scale of each series in every fold, (N, W + 1): column j < W leaves window j out (the leave-one-window-out
    fits), column W uses every window (the calibration). With floor c = 0, the history scale sigma in every fold;
    above, max(sigma, c times the series' mean |y - yhat| over the fold's windows), so that a history much calmer than
    the backtest (a series stuck at one value, then moving) cannot give scores that set its pool's tail. The held-out
    window never enters its own fold's scale. The Spark path computes the same from sums per window
    (spark.fold_scale_column).
    """
    n, w, _ = y.shape
    sigma = np.asarray(sigma, dtype=float)
    if not floor > 0:
        return np.repeat(sigma[:, None], w + 1, axis=1)
    err = np.abs(y - yhat)
    folds = [np.delete(np.arange(w), j) for j in range(w)] + [np.arange(w)]
    return np.stack([np.maximum(sigma, floor * err[:, idx].mean(axis=(1, 2))) if len(idx) else sigma
                     for idx in folds], axis=1)


def step_ratio(g: np.ndarray, pooled: np.ndarray, spread: np.ndarray, default_sign: float) -> np.ndarray:
    """
    Step profile g(k) / pooled of a pool's tail, (N, H): g (N, H) is the tail at each step, pooled (N,) the tail over
    all steps. The denominator is floored at PROFILE_FLOOR x the pool's spread (upper minus lower tail over all steps),
    keeping its sign (default_sign when it is 0), and the ratio is clipped at 0, so that a pooled tail near zero cannot
    blow the profile up and a step whose tail has the other sign cannot invert it.
    """
    sign = np.where(pooled != 0, np.sign(pooled), default_sign)
    den = sign * np.maximum(np.abs(pooled), PROFILE_FLOOR * np.maximum(spread, 1e-9))
    return np.clip(g / den[:, None], 0.0, None)


def fit_from_statistics(plan: dict, level: float, cubes: dict, pools: np.ndarray, stats: dict, m_lo: float = None,
                        horizon: int = None):
    """
    Calibration of a set of series from their own score cubes (N, W, H) and the pool statistics, which may
    have been computed over many more series (numpy_pool_statistics or the Spark path).
    horizon is only needed for the native method, which has no scores.
    Returns: (q_lo, q_hi, infinite): q_lo and q_hi of shape (N, H), infinite of shape (N,).
    """
    n = len(pools)
    if plan["kind"] == "native":
        return np.zeros((n, horizon)), np.zeros((n, horizon)), np.zeros(n, dtype=bool)
    a = 1 - level / 100
    if plan["kind"] == "conformal" and plan["target"] == SERIES_SCALE:
        e = cubes["e"]
        _, w, h = e.shape
        mean_abs = {p: stats[(p, 0, MEAN_ABS_REQUEST)][0] for p in pd.unique(pools)}
        c = series_scale_factors(e, pools, mean_abs, plan["kappa"])
        g_lo, inf_lo = _lookup(stats, pools, ("es", a / 2, False, False), h)
        g_hi, inf_hi = _lookup(stats, pools, ("es", 1 - a / 2, True, False), h)
        p_lo, pinf_lo = _lookup_pooled_inf(stats, pools, ("es", a / 2, False, True))
        p_hi, pinf_hi = _lookup_pooled_inf(stats, pools, ("es", 1 - a / 2, True, True))
        # A pool too small for a finite per-step rank uses its quantiles over all steps.
        step_inf = (inf_lo | inf_hi)[:, None]
        q_lo = np.where(step_inf, p_lo[:, None], g_lo) * c[:, None]
        q_hi = np.where(step_inf, p_hi[:, None], g_hi) * c[:, None]
        return q_lo, q_hi, (inf_lo | inf_hi) & (pinf_lo | pinf_hi)
    if plan["kind"] == "conformal":
        e = cubes["e"]
        _, w, h = e.shape
        g_lo, inf_lo = _lookup(stats, pools, ("e", a / 2, False, False), h)
        g_hi, inf_hi = _lookup(stats, pools, ("e", 1 - a / 2, True, False), h)
        if plan["target"] != "series":
            return g_lo, g_hi, inf_lo | inf_hi
        lam = w / (w + plan["kappa"])
        pool = (w < plan["pool_windows"]) if plan["pool_horizon"] == "auto" else bool(plan["pool_horizon"])
        if pool:
            s_lo, s_hi, s_inf = tail_quantiles(e.reshape(n, -1).T, level)
            all_lo = _lookup_pooled(stats, pools, ("e", a / 2, False, True))
            all_hi = _lookup_pooled(stats, pools, ("e", 1 - a / 2, True, True))
            # The series' tail over its steps takes its pool's step profile as a ratio: residual tails grow roughly
            # in proportion with the horizon, so a series twice as wide as its pool is twice as wide at every step.
            # CQR adds its profile instead (_pooled_upper): its scores are corrections of bands that already have a
            # step profile, and sit near zero, where a ratio is ill-defined. On the pooling study's datasets the
            # additive form under-covers (tests/validation/POOLING_VALIDATION.md, "Step profile").
            r_lo = step_ratio(g_lo, all_lo, all_hi - all_lo, -1.0)
            r_hi = step_ratio(g_hi, all_hi, all_hi - all_lo, 1.0)
            q_lo = lam * s_lo[:, None] * r_lo + (1 - lam) * g_lo
            q_hi = lam * s_hi[:, None] * r_hi + (1 - lam) * g_hi
        else:
            s_lo, s_hi, s_inf = tail_quantiles(e.transpose(1, 0, 2), level)
            q_lo = lam * s_lo + (1 - lam) * g_lo
            q_hi = lam * s_hi + (1 - lam) * g_hi
        # A series' own tail is clipped whenever its scores are too few (W x H < 39 at 95%), which every series shares;
        # its interval is flagged only when the pool's tail, which carries 1 - lambda of the weight, is clipped too
        # (as CQR and series_scale do).
        return q_lo, q_hi, bool(s_inf) & (inf_lo | inf_hi)
    score = {"symmetric": "sym", "scaled": "scl"}.get(plan["score"])
    first = next(iter(cubes.values()))
    _, w, h = first.shape
    if score is not None:
        q, inf = _pooled_upper(stats, pools, cubes, score, 1 - a, plan["kappa"], w, h)
        return q, q, inf
    q_lo, inf_lo = _pooled_upper(stats, pools, cubes, "slo", 1 - a / 2, plan["kappa"], w, h)
    q_hi_level = 1 - a / 2 if plan["tail_split"] == "equal" else adaptive_upper_level(level, m_lo)
    q_hi, inf_hi = _pooled_upper(stats, pools, cubes, "shi", q_hi_level, plan["kappa"], w, h)
    return q_lo, q_hi, inf_lo | inf_hi


def window_bounds(plan, yhat, band, sigma, q_lo, q_hi):
    """Bounds of forecasts (N, K, H) for corrections (N, H): residual, CQR-corrected or native band."""
    if plan["kind"] == "native":
        return band
    if plan["kind"] == "cqr":
        return cqr_bounds(yhat, band[0], band[1], sigma, q_lo, q_hi, plan["score"])
    scale = sigma if plan["score"] == "signed_normalized" else np.ones_like(sigma)
    return residual_bounds(yhat, scale, q_lo, q_hi)

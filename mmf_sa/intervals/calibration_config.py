"""Configuration of the interval calibration: the calibration block, which is the `settings` of calibrate_intervals.
Its defaults and validation, and the interval method of each model. The `prediction_intervals`
block of run_forecast is mmf_sa.intervals.config. The level helpers (level_quantiles, central_levels, interval_levels)
are those of mmf_sa.intervals.config.

The pooling has two spellings at the top of the block, which users name: pool ("marginal" or "group") and group_col.
They are mapped here, and checked together, to cqr_pool and coverage.group_col. Pure Python and OmegaConf, no Spark.
"""
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig, OmegaConf

from mmf_sa.exceptions import ConfigurationError
from mmf_sa.intervals.config import _check_level, _is_number


# Defaults of the calibration block, the `settings` of calibrate_intervals. run_forecast's own `prediction_intervals`
# block (which has `enabled`) is mmf_sa.intervals.config.
DEFAULT_PREDICTION_INTERVALS: Dict[str, Any] = {
    "levels": [80, 95],
    "quantiles": None,
    "method": "auto",
    "method_by_model": {},
    "cqr_score": "asymmetric",
    "cqr_tail_split": "adaptive",
    "cqr_pool": "marginal",
    "coverage": {
        # series: each series' tail quantiles (over its horizon steps when it has few windows, pool_horizon) shrunk
        # toward its pool's with weight W / (W + shrinkage_kappa); one pool, or one per group_col if set.
        # series_scale (an option) shrinks a scale estimate of each series instead.
        "target": "series",
        # None: no groups. "auto" pools by ABC x XYZ class (helps on intermittent demand, hurts on rates and prices:
        # tests/validation/POOLING_VALIDATION.md), or user columns.
        "group_col": None,
        "min_scores_per_group": 100,
        "shrinkage_kappa": 10,
        "pool_horizon": "auto",
        # epsilon of each series' scale sigma = sqrt(MAE^2 + (epsilon level)^2), the seasonal-naive MAE smoothly floored
        # at epsilon times the series' mean |y|, so that a near-constant history cannot give a near-zero scale whose
        # scores set a pool's tail (tests/validation/POOLING_VALIDATION.md, "Scale floor"). 0 keeps the MAE alone (the
        # level when the MAE is 0).
        "scale_floor": 0.03,
        # c: floor each series' scale at c times its own mean |y - yhat| over the calibration windows (per model; per
        # fold for the leave-one-window-out metrics, without the held-out window), so that a history much calmer than
        # the backtest cannot give scores that set a pool's tail. 0.5 binds only where the backtest is twice as rough
        # as the history (tests/validation/POOLING_VALIDATION.md, "Backtest scale floor"). 0: no floor.
        "backtest_scale_floor": 0.5,
    },
    "score": "signed_normalized",
    "clip_lower": "auto",
    "output_format": "quantile_map",
}

_CHOICES = {
    "method": {"auto", "conformal", "native", "cqr"},
    "cqr_score": {"asymmetric", "scaled", "symmetric"},
    "cqr_tail_split": {"adaptive", "equal"},
    "cqr_pool": {"group", "marginal", "series"},
    "score": {"signed", "signed_normalized"},
    "output_format": {"quantile_map", "lo_hi", "both"},
}

_COVERAGE_TARGETS = {"marginal", "group", "series", "series_scale"}


def _check_keys(conf: Dict[str, Any], defaults: Dict[str, Any], where: str) -> None:
    unknown = set(conf) - set(defaults)
    if unknown:
        raise ConfigurationError(
            f"Unknown key(s) in {where}: {', '.join(sorted(unknown))}. "
            f"Supported keys: {', '.join(sorted(defaults))}"
        )


def _map_pooling(user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Maps the top-level pool and group_col of a block to cqr_pool and coverage.group_col, and checks them together:
    pool "group" needs group_col, and group_col needs pool "group". Only when the block names one of them: a block with
    the internal names alone is checked by the rules of the resolver. Giving a setting by both names raises.
    """
    if "pool" not in user and "group_col" not in user:
        return user
    user = dict(user)
    cov = dict(user.get("coverage") or {})
    if "pool" in user:
        if user["pool"] not in ("marginal", "group"):
            raise ConfigurationError(f"settings.pool must be 'marginal' or 'group', got {user['pool']!r}")
        if "cqr_pool" in user:
            raise ConfigurationError("settings: give pool or cqr_pool, not both")
        user["cqr_pool"] = user.pop("pool")
    if "group_col" in user:
        if "group_col" in cov:
            raise ConfigurationError("settings: give group_col or coverage.group_col, not both")
        cov["group_col"] = user.pop("group_col")
    user["coverage"] = cov
    pool = user.get("cqr_pool", DEFAULT_PREDICTION_INTERVALS["cqr_pool"])
    if (pool == "group") != (cov.get("group_col") is not None):
        raise ConfigurationError(
            "settings: pool='group' needs group_col, and group_col needs pool='group'")
    return user


def resolve_prediction_intervals_conf(
        conf: Optional[Union[DictConfig, Dict[str, Any]]]) -> DictConfig:
    """
    Merges the user's `prediction_intervals` block over the defaults and validates it.
    Parameters:
        conf (Optional[Union[DictConfig, Dict[str, Any]]]): The user's block, or None.
    Returns: DictConfig: The complete, validated block.
    Raises: ConfigurationError: If a key is unknown or a value is invalid.
    """
    if conf is None:
        user = {}
    elif isinstance(conf, DictConfig):
        user = OmegaConf.to_container(conf, resolve=True)
    else:
        user = dict(conf)
    _check_keys(user, {**DEFAULT_PREDICTION_INTERVALS, "pool": None, "group_col": None}, "settings")
    user = _map_pooling(user)
    if "method_by_model" in user and user["method_by_model"] is None:
        user["method_by_model"] = {}
    if not isinstance(user.get("method_by_model", {}), dict):
        raise ConfigurationError(
            f"settings.method_by_model must map model names to methods, got {user['method_by_model']!r}")
    if user.get("coverage") is not None:
        _check_keys(user["coverage"], DEFAULT_PREDICTION_INTERVALS["coverage"], "settings.coverage")

    merged = OmegaConf.merge(OmegaConf.create(DEFAULT_PREDICTION_INTERVALS), OmegaConf.create(user))
    pi = OmegaConf.to_container(merged, resolve=True)
    cov = pi["coverage"]

    # `quantiles`, when set, replaces `levels` (the shipped YAML always carries `levels`).
    if pi["quantiles"] is not None:
        pi["levels"] = None
    elif pi["levels"] is None:
        raise ConfigurationError("settings: set `levels` or `quantiles`")
    if pi["levels"] is not None:
        if not pi["levels"]:
            raise ConfigurationError("settings.levels must not be empty")
        for level in pi["levels"]:
            _check_level(level, "levels")
    else:
        if not pi["quantiles"]:
            raise ConfigurationError("settings.quantiles must not be empty")
        for q in pi["quantiles"]:
            if not _is_number(q) or not 0 < q < 1:
                raise ConfigurationError(
                    f"settings.quantiles must be numbers in (0, 1), got {q!r}")
        # Intervals are central: every quantile other than the median needs its mirror 1 - q.
        qs = {round(float(q), 6) for q in pi["quantiles"]}
        unpaired = sorted(q for q in qs if q != 0.5 and round(1 - q, 6) not in qs)
        if unpaired:
            raise ConfigurationError(
                f"settings.quantiles must come in central pairs (q and 1 - q); missing the mirror of "
                f"{unpaired}")

    for key, choices in _CHOICES.items():
        if pi[key] not in choices:
            raise ConfigurationError(
                f"settings.{key} must be one of {', '.join(sorted(choices))}, got {pi[key]!r}")
    for name, method in pi["method_by_model"].items():
        if method not in _CHOICES["method"]:
            raise ConfigurationError(
                f"settings.method_by_model[{name!r}] must be one of "
                f"{', '.join(sorted(_CHOICES['method']))}, got {method!r}")
    if pi["cqr_score"] == "scaled" and pi["cqr_pool"] == "series":
        # Near-zero native half-widths make the per-series scaled score blow up.
        raise ConfigurationError("settings: cqr_score 'scaled' cannot be combined with cqr_pool 'series'")

    if cov["target"] not in _COVERAGE_TARGETS:
        raise ConfigurationError(
            f"settings.coverage.target must be one of {', '.join(sorted(_COVERAGE_TARGETS))}, "
            f"got {cov['target']!r}")
    group_col = cov["group_col"]
    if not (group_col is None or isinstance(group_col, str)
            or (isinstance(group_col, list) and group_col and all(isinstance(c, str) for c in group_col))):
        raise ConfigurationError(
            "settings.coverage.group_col must be 'auto', a column name, a list of column names, or null")
    if group_col is None and (cov["target"] == "group" or pi["cqr_pool"] == "group"):
        raise ConfigurationError(
            "settings.coverage.group_col is required when coverage.target or cqr_pool is 'group'")
    if not (isinstance(cov["min_scores_per_group"], int) and not isinstance(cov["min_scores_per_group"], bool)
            and cov["min_scores_per_group"] >= 1):
        raise ConfigurationError("settings.coverage.min_scores_per_group must be an integer >= 1")
    if not _is_number(cov["shrinkage_kappa"]) or cov["shrinkage_kappa"] <= 0:
        raise ConfigurationError("settings.coverage.shrinkage_kappa must be a positive number")
    if not _is_number(cov["scale_floor"]) or not 0 <= cov["scale_floor"] < float("inf"):
        raise ConfigurationError("settings.coverage.scale_floor must be a number >= 0")
    if not _is_number(cov["backtest_scale_floor"]) or not 0 <= cov["backtest_scale_floor"] < float("inf"):
        raise ConfigurationError("settings.coverage.backtest_scale_floor must be a number >= 0")
    if cov["pool_horizon"] not in ("auto", True, False):
        raise ConfigurationError("settings.coverage.pool_horizon must be 'auto', true or false")

    clip = pi["clip_lower"]
    if not (clip in ("auto", "none") or _is_number(clip)):
        raise ConfigurationError("settings.clip_lower must be 'auto', 'none' or a number")

    return OmegaConf.create(pi)


def resolve_clip_lower(clip_lower, min_target: float):
    """
    Lower clipping bound of the intervals.
    Parameters:
        clip_lower: "auto", "none" or a number.
        min_target (float): Minimum of the training target over all series.
    Returns: float or None: The bound, or None for no clipping. "auto" clips at 0 when min_target >= 0.
    """
    if clip_lower == "none":
        return None
    if clip_lower == "auto":
        return 0.0 if min_target >= 0 else None
    return float(clip_lower)


def model_method(pi_conf, model: Optional[str] = None) -> str:
    """
    The interval method of one model: its method_by_model entry, or the method of the block when the model
    is not listed. Without a model name, the method of the block.
    """
    if model is None:
        return pi_conf["method"]
    return pi_conf["method_by_model"].get(model, pi_conf["method"])

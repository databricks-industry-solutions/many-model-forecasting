"""Unit tests for applying the calibration at scoring time (prediction intervals).

Tests cover:
- Bounds per method: residual conformal (signed_normalized and signed), CQR asymmetric and
  scaled, native; clipping and uncrossing
- Nested levels: wider intervals contain the narrower ones and the median, so quantiles never cross
- A series whose forecast is missing gets null intervals
- Fallback for series without calibration rows (with their own scale or the median one), and null bounds without
  a native band
- output_format columns (quantile_map, lo_hi, both) and their names
- The local scoring UDF with native quantiles, and statsforecast forecast() quantiles

The bounds come from apply_joined_corrections, which scoring runs in mapInPandas, on forecasts joined with their
calibration rows as Forecaster.wide_corrections joins them; the expected values are worked out by hand.
"""
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa import Forecaster
from mmf_sa.intervals.quantiles import QUANTILE_COLUMN_PREFIX
from mmf_sa.intervals.calibration_scoring import (
    CORRECTION_FIELDS, FALLBACK_SIGMA_COLUMN, apply_joined_corrections, correction_column, median_corrections,
    nest_bounds,
)
from mmf_sa.intervals.scoring import interval_columns
from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcAutoETS

H = 3


def _cal_rows(method, score, series=("a", "b"), levels=(80,), q_lo=-1.0, q_hi=2.0, sigma=0.5, clip=0.0):
    rows = []
    for sid in series:
        for lv in levels:
            for step in range(1, H + 1):
                rows.append({"uid": sid, "level": float(lv), "step": step, "q_lo": q_lo * step, "q_hi": q_hi * step,
                             "sigma": sigma, "method": method, "score": score, "clip_lower": clip})
    return pd.DataFrame(rows)


def _forecasts(native=None):
    return pd.DataFrame({
        "uid": ["a", "b"],
        "ds": [np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")] * 2,
        "y": [np.array([1.0, 2.0, 3.0]), np.array([0.2, 0.2, 0.2])],
        "forecast_quantiles": native if native is not None else [None, None],
    })


def _joined(cal_rows, forecasts, levels):
    """The wide correction columns that Forecaster.wide_corrections joins to the forecasts."""
    out = forecasts.copy()
    for j, lv in enumerate(sorted(levels)):
        for field in CORRECTION_FIELDS:
            values = []
            for sid in out["uid"]:
                g = (cal_rows[(cal_rows["uid"] == sid) & (cal_rows["level"] == float(lv))].sort_values("step")
                     if len(cal_rows) else cal_rows)
                if g.empty:
                    values.append(None)
                elif field in ("q_lo", "q_hi"):
                    values.append(g[field].to_numpy())
                else:
                    values.append(g[field].iloc[0])
            out[correction_column(j, field)] = values
    return out


def _fallback(method, score, levels=(80,), q_lo=-1.0, q_hi=2.0, sigma=0.5):
    """Fallback corrections (median_corrections) whose median q per step is q_lo * step and q_hi * step."""
    return median_corrections(pd.DataFrame([
        {"level": float(lv), "step": step, "q_lo": q_lo * step, "q_hi": q_hi * step, "sigma": sigma, "method": method,
         "score": score} for lv in levels for step in range(1, H + 1)]))


def _apply(forecasts, cal_rows, levels, output_format="quantile_map", fallback=None):
    """
    apply_joined_corrections on the forecasts joined with their calibration rows (in calibration_output's columns),
    with the rows' clip_lower, and fallback (none by default) for the series without rows.
    """
    clip = cal_rows["clip_lower"].dropna() if len(cal_rows) else pd.Series(dtype=float)
    return apply_joined_corrections(_joined(cal_rows, forecasts, levels), "uid", "y", sorted(levels), output_format,
                                    float(clip.iloc[0]) if len(clip) else None, fallback or {})


def test_conformal_bounds():
    out, stats = _apply(_forecasts(), _cal_rows("conformal", "signed_normalized"), [80])
    qa = out.loc[0, "y_quantiles"]
    # lo = yhat + 0.5 * (-1, -2, -3), clipped at 0; hi = yhat + 0.5 * (2, 4, 6)
    np.testing.assert_allclose(qa["0.1"], [0.5, 1.0, 1.5])
    np.testing.assert_allclose(qa["0.9"], [2.0, 4.0, 6.0])
    np.testing.assert_allclose(out.loc[1, "y_quantiles"]["0.1"], [0.0, 0.0, 0.0])  # clipped
    assert "forecast_quantiles" not in out.columns
    assert stats == {"fallback": 0, "null": 0}


def test_signed_score_is_not_scaled():
    out, _ = _apply(_forecasts(), _cal_rows("conformal", "signed"), [80])
    np.testing.assert_allclose(out.loc[0, "y_quantiles"]["0.9"], [3.0, 6.0, 9.0])


def _native():
    band = {"0.1": [0.5, 1.0, 2.0], "0.9": [2.0, 3.0, 4.0], "0.5": [1.0, 2.0, 3.0],
            "0.025": [-1.0, 0.0, 1.0], "0.975": [3.0, 4.0, 5.0]}
    return [band, [(k, v) for k, v in band.items()]]  # dict, and (key, value) pairs as some Arrow versions return


def test_cqr_asymmetric_bounds():
    out, _ = _apply(_forecasts(_native()), _cal_rows("cqr", "asymmetric", q_lo=0.0, q_hi=1.0), [80])
    qa = out.loc[0, "y_quantiles"]
    np.testing.assert_allclose(qa["0.1"], [0.5, 1.0, 2.0])        # lo - sigma * 0
    np.testing.assert_allclose(qa["0.9"], [2.5, 4.0, 5.5])        # hi + 0.5 * (1, 2, 3)
    np.testing.assert_allclose(qa["0.5"], [1.0, 2.0, 3.0])        # native median is kept
    assert list(qa) == ["0.1", "0.5", "0.9"]


def test_cqr_clips_the_native_band_first():
    out, _ = _apply(_forecasts(_native()), _cal_rows("cqr", "asymmetric", levels=(95,), q_lo=0.0, q_hi=0.0), [95])
    np.testing.assert_allclose(out.loc[0, "y_quantiles"]["0.025"], [0.0, 0.0, 1.0])


def test_cqr_scaled_bounds():
    out, _ = _apply(_forecasts(_native()), _cal_rows("cqr", "scaled", q_lo=1.0, q_hi=1.0), [80])
    half = np.array([0.75, 1.0, 1.0])
    yhat = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(out.loc[0, "y_quantiles"]["0.9"], yhat + half * [1, 2, 3])


def test_native_method_passes_the_band():
    out, _ = _apply(_forecasts(_native()), _cal_rows("native", "native", q_lo=0, q_hi=0), [80])
    np.testing.assert_allclose(out.loc[1, "y_quantiles"]["0.9"], [2.0, 3.0, 4.0])


def test_crossed_bounds_are_uncrossed():
    rows = _cal_rows("conformal", "signed_normalized", q_lo=-1.0, q_hi=-1.0, sigma=1.0, clip=None)
    rows["clip_lower"] = np.nan
    out, _ = _apply(_forecasts(), rows, [80])
    qa = out.loc[1, "y_quantiles"]
    assert (np.array(qa["0.9"]) >= np.array(qa["0.1"])).all()
    assert min(qa["0.1"]) < 0  # no clipping without clip_lower


def test_missing_series_uses_the_fallback():
    out, stats = _apply(_forecasts(), _cal_rows("conformal", "signed_normalized", series=("a",)), [80],
                        fallback=_fallback("conformal", "signed_normalized"))
    assert stats == {"fallback": 1, "null": 0}
    np.testing.assert_allclose(out.loc[1, "y_quantiles"]["0.9"], np.array([0.2] * 3) + 0.5 * np.array([2, 4, 6]))


def test_cqr_without_native_band_gives_null_bounds():
    out, stats = _apply(_forecasts(), _cal_rows("cqr", "asymmetric"), [80], "both")
    assert stats["null"] == 2
    assert out["y_quantiles"].isna().all() and out["y_lo_80"].isna().all()


def test_no_calibration_gives_null_columns():
    out, _ = _apply(_forecasts(), pd.DataFrame(), [80], "both")
    assert out["y_quantiles"].isna().all() and out["y_hi_80"].isna().all()


@pytest.mark.parametrize("fmt, columns", [
    ("quantile_map", ["y_quantiles"]),
    ("lo_hi", ["y_lo_80", "y_hi_80", "y_lo_97_5", "y_hi_97_5"]),
    ("both", ["y_quantiles", "y_lo_80", "y_hi_80", "y_lo_97_5", "y_hi_97_5"]),
])
def test_output_formats(fmt, columns):
    assert interval_columns("y", [80, 97.5], fmt) == columns
    rows = _cal_rows("conformal", "signed_normalized", levels=(80, 97.5))
    out, _ = _apply(_forecasts(), rows, [80, 97.5], fmt)
    assert [c for c in out.columns if c.startswith("y_")] == columns
    if fmt != "quantile_map":
        np.testing.assert_allclose(out.loc[0, "y_hi_80"], out.loc[0, "y_hi_80"])
        assert len(out.loc[0, "y_lo_97_5"]) == H


def _ets(quantiles=None):
    params = dict(group_id="uid", date_col="date", target="y", freq="D", prediction_length=7, metric="smape",
                  stride=7, backtest_length=14, model_spec={"season_length": 7, "model": "ZNZ"})
    if quantiles:
        params["native_quantiles"] = quantiles
    return StatsFcAutoETS(OmegaConf.create(params))


def _series(n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"uid": "a", "date": pd.date_range("2023-01-01", periods=n),
                         "y": rng.poisson(3, n).astype(float)})


def test_statsforecast_forecast_quantiles():
    plain, _ = _ets().forecast(_series())
    with_q, _ = _ets([0.1, 0.5, 0.9]).forecast(_series())
    np.testing.assert_array_equal(plain["y"], with_q["y"])
    assert [c for c in with_q.columns if c.startswith(QUANTILE_COLUMN_PREFIX)] == ["__q_0.1", "__q_0.5", "__q_0.9"]


@pytest.mark.parametrize("with_quantiles", [False, True])
def test_local_scoring_udf(with_quantiles):
    out = Forecaster.score_one_local_model(_series(), _ets([0.1, 0.5, 0.9]), with_quantiles=with_quantiles)
    assert ("forecast_quantiles" in out.columns) == with_quantiles
    if with_quantiles:
        fq = out["forecast_quantiles"].iloc[0]
        assert list(fq) == ["0.1", "0.5", "0.9"] and len(fq["0.9"]) == 7


@pytest.mark.parametrize("method, score, native, hi_a, hi_b", [
    # yhat + sigma q_hi, with q_hi = step and sigma 0.5; yhat is (1, 2, 3) for "a", 0.2 for "b".
    ("conformal", "signed_normalized", None, [1.5, 3.0, 4.5], [0.7, 1.2, 1.7]),
    # hi + sigma q_hi: both series have the band hi = (2, 3, 4).
    ("cqr", "asymmetric", "native", [2.5, 4.0, 5.5], [2.5, 4.0, 5.5]),
    # yhat + q_hi (hi - lo) / 2, half-width (0.75, 1, 1); for "b", 0.95 is raised to the native median 1.
    ("cqr", "scaled", "native", [1.75, 4.0, 6.0], [1.0, 2.2, 3.2]),
])
def test_both_formats_hold_the_same_bounds_at_every_level(method, score, native, hi_a, hi_b):
    """Series "a" has rows at 80 and 95%; "b" has none and uses the fallback, here the same q and sigma."""
    rows = _cal_rows(method, score, series=("a",), levels=(80, 95), q_lo=0.5, q_hi=1.0)
    forecasts = _forecasts(_native() if native else None)
    got, stats = _apply(forecasts, rows, [80, 95], "both",
                        fallback=_fallback(method, score, levels=(80, 95), q_lo=0.5, q_hi=1.0))
    assert stats == {"fallback": 1, "null": 0}
    np.testing.assert_allclose(got.loc[0, "y_hi_80"], hi_a)
    np.testing.assert_allclose(got.loc[1, "y_hi_80"], hi_b)
    for _, r in got.iterrows():
        q = r["y_quantiles"]
        for lv, k_lo, k_hi in ((80, "0.1", "0.9"), (95, "0.025", "0.975")):
            np.testing.assert_allclose(q[k_lo], r[f"y_lo_{lv}"])
            np.testing.assert_allclose(q[k_hi], r[f"y_hi_{lv}"])


@pytest.mark.parametrize("own, scale", [(50.0, 50.0), (None, 0.5), (float("nan"), 0.5), (0.0, 0.5)])
def test_a_series_without_calibration_uses_the_median_q_with_its_own_scale(own, scale):
    """Series "b" has no rows: the median q (in units of sigma) times its own scale, or the median sigma without one."""
    rows = _cal_rows("conformal", "signed_normalized", series=("a",), q_lo=-1.0, q_hi=2.0, sigma=0.5)
    fallback = median_corrections(pd.DataFrame([
        {"level": 80.0, "step": step, "q_lo": -1.0 * step, "q_hi": 2.0 * step, "sigma": 0.5,
         "method": "conformal", "score": "signed_normalized"} for step in range(1, H + 1)]))
    batch = _joined(rows, _forecasts(), [80])
    batch[FALLBACK_SIGMA_COLUMN] = [None, own]
    got, stats = apply_joined_corrections(batch, "uid", "y", [80], "both", None, fallback)
    assert stats == {"fallback": 1, "null": 0}
    assert FALLBACK_SIGMA_COLUMN not in got.columns
    steps = np.arange(1, H + 1)
    np.testing.assert_allclose(got.loc[1, "y_lo_80"], 0.2 - scale * steps)
    np.testing.assert_allclose(got.loc[1, "y_hi_80"], 0.2 + scale * 2 * steps)
    np.testing.assert_allclose(got.loc[0, "y_hi_80"], np.array([1.0, 2.0, 3.0]) + 0.5 * 2 * steps)  # "a": its own rows


def test_a_cqr_series_without_calibration_uses_its_own_scale():
    rows = _cal_rows("cqr", "asymmetric", series=("a",), q_lo=0.5, q_hi=1.0, sigma=0.5)
    fallback = median_corrections(pd.DataFrame([
        {"level": 80.0, "step": step, "q_lo": 0.5 * step, "q_hi": 1.0 * step, "sigma": 0.5, "method": "cqr",
         "score": "asymmetric"} for step in range(1, H + 1)]))
    batch = _joined(rows, _forecasts(_native()), [80])
    batch[FALLBACK_SIGMA_COLUMN] = [None, 10.0]
    got, _ = apply_joined_corrections(batch, "uid", "y", [80], "both", None, fallback)
    steps = np.arange(1, H + 1)
    np.testing.assert_allclose(got.loc[1, "y_lo_80"], np.array([0.5, 1.0, 2.0]) - 10.0 * 0.5 * steps)  # lo - sigma q_lo
    np.testing.assert_allclose(got.loc[1, "y_hi_80"], np.array([2.0, 3.0, 4.0]) + 10.0 * 1.0 * steps)  # hi + sigma q_hi


def test_nest_bounds_widens_each_level_to_contain_the_narrower_one():
    nested = nest_bounds({95: (np.array([1.5, 0.5]), np.array([2.5, 4.0])),
                          80: (np.array([1.0, 1.0]), np.array([3.0, 3.0]))})
    np.testing.assert_array_equal(nested[80][0], [1.0, 1.0])  # the narrowest level is unchanged
    np.testing.assert_array_equal(nested[95][0], [1.0, 0.5])
    np.testing.assert_array_equal(nested[95][1], [3.0, 4.0])


def test_nest_bounds_contains_the_median():
    nested = nest_bounds({80: (np.array([1.0, 1.0]), np.array([3.0, 3.0]))}, median=np.array([0.5, 3.5]))
    np.testing.assert_array_equal(nested[80][0], [0.5, 1.0])
    np.testing.assert_array_equal(nested[80][1], [3.0, 3.5])


def test_scored_quantiles_never_cross_across_levels():
    # The 95% corrections are narrower than the 80% ones, as the pooled step profile can make them on
    # zero-heavy series: scoring widens the 95% interval to contain the 80% one.
    rows = pd.concat([_cal_rows("conformal", "signed_normalized", levels=(80,), q_lo=-2.0, q_hi=2.0),
                      _cal_rows("conformal", "signed_normalized", levels=(95,), q_lo=-1.0, q_hi=1.0)])
    out, _ = _apply(_forecasts(), rows, [80, 95], output_format="both")
    for _, r in out.iterrows():
        q = r["y_quantiles"]
        cube = np.stack([q[k] for k in sorted(q, key=float)])
        assert (np.diff(cube, axis=0) >= 0).all()
        np.testing.assert_array_equal(r["y_lo_95"], r["y_lo_80"])
        np.testing.assert_array_equal(q["0.975"], r["y_hi_95"])


def test_the_native_median_is_clipped_and_inside_the_band():
    native = {"0.1": [0.5, 1.0, 2.0], "0.9": [2.0, 3.0, 4.0], "0.5": [-1.0, 3.5, 3.0]}
    out, _ = _apply(_forecasts([native, native]), _cal_rows("cqr", "asymmetric", q_lo=0.0, q_hi=0.0), [80])
    q = out.loc[0, "y_quantiles"]
    np.testing.assert_array_equal(q["0.5"], [0.0, 3.5, 3.0])  # clipped at clip_lower = 0
    np.testing.assert_array_equal(q["0.1"], [0.0, 1.0, 2.0])  # widened down to the clipped median
    np.testing.assert_array_equal(q["0.9"], [2.0, 3.5, 4.0])  # widened up to the median


def test_a_missing_forecast_gets_null_intervals():
    forecasts = _forecasts()
    forecasts.at[1, "y"] = None
    out, stats = _apply(forecasts, _cal_rows("conformal", "signed_normalized"), [80],
                                   output_format="both")
    assert out.loc[1, "y_quantiles"] is None and out.loc[1, "y_lo_80"] is None
    assert out.loc[0, "y_quantiles"] is not None and stats == {"fallback": 0, "null": 0}

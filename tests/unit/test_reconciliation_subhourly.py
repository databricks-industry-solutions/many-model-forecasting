"""Reconciliation at the sub-hourly frequencies: the residual frame rebuilds each backtest step's ds on the n-minute
grid, and the frequency codes are validated (and normalised) as in run_forecast."""
import pandas as pd
import pytest

pl = pytest.importorskip("polars", reason="polars not installed")

from mmf_sa.reconciliation import build_residual_Y_df_from_evaluation  # noqa: E402


def _eval_frame(start, h, windows, stride):
    rows = [{
        "unique_id": uid,
        "backtest_window_start_date": pd.Timestamp(start) + w * stride,
        "forecast": [float(i) for i in range(h)],
        "actual": [float(i + 1) for i in range(h)],
        "model": "ModelA",
    } for uid in ("S1", "S2") for w in range(windows)]
    return pl.from_pandas(pd.DataFrame(rows))


@pytest.mark.parametrize("freq, alias, h", [
    ("15min", "15T", 8), ("5min", "5min", 12), ("1min", "1MIN", 15),
])
def test_residual_ds_steps_on_the_n_minute_grid(freq, alias, h):
    step = pd.Timedelta(freq)
    eval_df = _eval_frame("2025-01-06 08:00", h, windows=3, stride=h * step)
    bm = pl.DataFrame([{"unique_id": uid, "model": "ModelA"} for uid in ("S1", "S2")])
    result = build_residual_Y_df_from_evaluation(eval_df, bm, freq=alias).to_pandas()
    assert len(result) == 2 * 3 * h  # contiguous windows: no overlap to deduplicate
    for _, series in result.groupby("unique_id"):
        ds = pd.to_datetime(series["ds"]).sort_values()
        expected = pd.date_range("2025-01-06 08:00", periods=3 * h, freq=freq)
        assert (ds.to_numpy() == expected.to_numpy()).all()
        assert (ds.diff().dropna() == step).all()


@pytest.mark.parametrize("bad", ["7min", "2H", "Q"])
def test_unsupported_freq_is_a_value_error(bad):
    eval_df = _eval_frame("2025-01-06", 2, windows=1, stride=pd.Timedelta(0))
    with pytest.raises(ValueError, match=f"Unsupported freq '{bad}'"):
        build_residual_Y_df_from_evaluation(eval_df, None, freq=bad)

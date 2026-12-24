"""Data quality checks at the sub-hourly frequencies (1min, 5min, 15min) on synthetic series: the timestamps keep their
time of day, gaps and resampling follow the n-minute grid, misaligned timestamps are floored onto it, and the
backtest offset is backtest_length steps of the frequency."""
import logging
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa.data_quality_checks import DataQualityChecks, DateOffsetUtility
from mmf_sa.exceptions import InvalidConfigurationError

# freq, steps of synthetic history, backtest_length, prediction_length, and the span of backtest_length steps.
CASES = [
    ("15min", 14 * 96, 96, 8, pd.Timedelta(days=1)),
    ("5min", 7 * 288, 288, 12, pd.Timedelta(days=1)),
    ("1min", 2 * 1440, 60, 15, pd.Timedelta(hours=1)),
]
IDS = [c[0] for c in CASES]


def _series(freq, n, ids=("A", "B"), start="2025-03-29 00:00"):
    """Regular series over a European daylight-saving change (timezone-naive UTC: no gap, no repeated hour)."""
    dates = pd.date_range(start, periods=n, freq=freq)
    return pd.concat([
        pd.DataFrame({"group_id": i, "date_col": dates, "target": 10.0 + np.arange(n) % 7}) for i in ids
    ], ignore_index=True)


def _conf(freq, backtest_length, prediction_length, **extra):
    return OmegaConf.create({
        "group_id": "group_id", "date_col": "date_col", "target": "target", "freq": freq,
        "backtest_length": backtest_length, "prediction_length": prediction_length, "train_predict_ratio": 1.0,
        "data_quality_check": True, "resample": False, **extra,
    })


def _checker(df, conf, spark_session):
    mock_df = Mock()
    mock_df.toPandas.return_value = df.copy()
    return DataQualityChecks(mock_df, conf, spark_session)


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_backtest_offset_is_backtest_length_steps(freq, n, backtest_length, h, span):
    offset = DateOffsetUtility.get_backtest_offset(freq, backtest_length)
    start = pd.Timestamp("2025-03-30 00:00")
    assert start + offset - start == span


@pytest.mark.parametrize("alias", ["15T", "15MIN", "5T", "min"])
def test_aliases_are_accepted(alias, spark_session):
    _checker(_series("15min", 10), _conf(alias, 4, 2), spark_session)  # does not raise


@pytest.mark.parametrize("bad", ["7min", "2H"])
def test_unsupported_codes_are_rejected(bad, spark_session):
    with pytest.raises(InvalidConfigurationError, match=f"Unsupported frequency: {bad}"):
        _checker(_series("15min", 10), _conf(bad, 4, 2), spark_session)


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_complete_series_keep_their_time_of_day(freq, n, backtest_length, h, span, spark_session):
    df = _series(freq, n, ids=("A",))
    checker = _checker(df, _conf(freq, backtest_length, h), spark_session)
    result = checker._check_missing_entries(df.copy(), "A", df["date_col"].max())
    assert result.is_valid
    out = result.processed_data
    assert len(out) == n
    pd.testing.assert_series_equal(out["date_col"].reset_index(drop=True), df["date_col"].reset_index(drop=True))
    assert (out["date_col"].dt.time != pd.Timestamp("00:00").time()).any()  # not stripped to midnight
    assert checker._check_training_period_length(df, "A").is_valid


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_gaps_are_detected_on_the_n_minute_grid(freq, n, backtest_length, h, span, spark_session):
    df = _series(freq, n, ids=("A",))
    gappy = df.drop(index=[10, 11, 12]).reset_index(drop=True)
    checker = _checker(gappy, _conf(freq, backtest_length, h), spark_session)
    result = checker._check_missing_entries(gappy.copy(), "A", gappy["date_col"].max())
    assert not result.is_valid and result.reason == "missing entries detected and resampling disabled"

    checker = _checker(gappy, _conf(freq, backtest_length, h, resample=True), spark_session)
    result = checker._check_missing_entries(gappy.copy(), "A", gappy["date_col"].max())
    assert result.is_valid
    out = result.processed_data
    assert len(out) == n
    step = pd.Timedelta(freq)
    assert (out["date_col"].diff().dropna() == step).all()
    assert (out.loc[10:12, "target"] == 0).all()


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_misaligned_timestamps_are_floored_onto_the_grid(freq, n, backtest_length, h, span, spark_session):
    df = _series(freq, n, ids=("A",))
    shifted = df.copy()
    shifted.loc[5, "date_col"] += pd.Timedelta(seconds=20)  # 20 s late: still within its step
    checker = _checker(shifted, _conf(freq, backtest_length, h), spark_session)
    result = checker._check_missing_entries(shifted.copy(), "A", shifted["date_col"].max())
    assert result.is_valid
    pd.testing.assert_series_equal(result.processed_data["date_col"].reset_index(drop=True),
                                   df["date_col"].reset_index(drop=True))


def test_two_timestamps_in_one_step_remove_the_series(spark_session):
    df = _series("15min", 96, ids=("A",))
    dup = pd.concat([df, df.iloc[[3]].assign(date_col=df["date_col"].iloc[3] + pd.Timedelta(minutes=7))])
    checker = _checker(dup, _conf("15min", 8, 4), spark_session)
    result = checker._check_missing_entries(dup.sort_values("date_col").copy(), "A", dup["date_col"].max())
    assert not result.is_valid and result.reason == "several timestamps in one 15min step"


def test_misaligned_timestamps_are_reported(spark_session, caplog):
    df = _series("15min", 200)
    df.loc[3, "date_col"] += pd.Timedelta(minutes=7)
    checker = _checker(df, _conf("15min", 96, 8, data_quality_check=False), spark_session)
    with caplog.at_level(logging.WARNING, logger="mmf_sa.data_quality_checks"):
        checker._warn_misaligned_timestamps()
    assert any("1 of 400 timestamps are not on the 15min grid" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_insufficient_training_data_is_counted_in_steps(freq, n, backtest_length, h, span, spark_session):
    """Only backtest_length + a few steps of history: fewer than train_predict_ratio * prediction_length before."""
    df = _series(freq, backtest_length + 3, ids=("A",))
    checker = _checker(df, _conf(freq, backtest_length, h, train_predict_ratio=2), spark_session)
    assert not checker._check_training_period_length(df, "A").is_valid


@pytest.mark.parametrize("freq, n, backtest_length, h, span", CASES, ids=IDS)
def test_run_keeps_every_complete_series(freq, n, backtest_length, h, span, spark_session):
    """Through Spark: the dates avoid a daylight-saving change, as the local test session is not in UTC."""
    df = _series(freq, n, ids=("A", "B", "C"), start="2025-01-06 00:00")
    df = df[~((df["group_id"] == "C") & (df.index % 10 == 0))]  # C has gaps and resampling is off
    checker = _checker(df, _conf(freq, backtest_length, h), spark_session)
    clean, removed = checker.run()
    assert removed == ["C"]
    out = clean.toPandas()
    assert sorted(out["group_id"].unique()) == ["A", "B"]
    for _, g in out.groupby("group_id"):
        assert len(g) == n and (g["date_col"].sort_values().diff().dropna() == pd.Timedelta(freq)).all()

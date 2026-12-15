"""mmf_sa.frequency: parsing and normalisation of the frequency codes, offsets, seasonalities and base confs."""
import importlib.resources as pkg_resources

import pandas as pd
import pytest
from omegaconf import OmegaConf

import mmf_sa
from mmf_sa import frequency
from mmf_sa.exceptions import UnsupportedFrequencyError


@pytest.mark.parametrize("alias, code", [
    ("min", "1min"), ("1min", "1min"), ("1T", "1min"), ("1MIN", "1min"), ("T", "1min"), ("1t", "1min"),
    ("5min", "5min"), ("5T", "5min"), ("5MIN", "5min"),
    ("15min", "15min"), ("15T", "15min"), ("15MIN", "15min"), ("15Min", "15min"),
    ("10min", "10min"), ("30T", "30min"), ("2min", "2min"), ("20min", "20min"),
    ("H", "H"), ("D", "D"), ("W", "W"), ("M", "M"),
])
def test_aliases_normalise_to_one_canonical_code(alias, code):
    assert frequency.canonical_code(alias) == code
    assert frequency.parse(alias).code == code


@pytest.mark.parametrize("bad", ["7min", "2H", "60min", "0min", "45min", "7T", "15 min", "15s", "h", "Q", "MS", "",
                                 None, 15])
def test_unsupported_codes_are_rejected(bad):
    with pytest.raises(UnsupportedFrequencyError, match="Unsupported frequency"):
        frequency.parse(bad)
    assert frequency.try_parse(bad) is None


def test_pandas_aliases_are_not_deprecated():
    assert {c: frequency.parse(c).alias for c in ("H", "D", "W", "M", "1min", "5min", "15min")} == {
        "H": "h", "D": "D", "W": "W", "M": "ME", "1min": "1min", "5min": "5min", "15min": "15min"}
    for code in frequency.SUPPORTED_CODES:
        pd.tseries.frequencies.to_offset(frequency.parse(code).alias)  # a valid pandas alias


@pytest.mark.parametrize("code, n, expected", [
    ("1min", 60, pd.Timedelta(hours=1)),
    ("5min", 288, pd.Timedelta(days=1)),
    ("15min", 96, pd.Timedelta(days=1)),
    ("15min", 1, pd.Timedelta(minutes=15)),
    ("30min", 48, pd.Timedelta(days=1)),
])
def test_subhourly_offsets_are_n_minute_steps(code, n, expected):
    f = frequency.parse(code)
    start = pd.Timestamp("2025-10-26 00:00")  # a daylight-saving change in Europe: naive timestamps ignore it
    assert start + f.offset(n) - start == expected
    assert start + f.span(n) - start == expected
    assert pd.date_range(start, periods=n + 1, freq=f.alias)[-1] - start == expected


def test_hourly_and_coarser_offsets_are_unchanged():
    assert frequency.parse("H").offset(3) == pd.DateOffset(hours=3) == frequency.parse("H").span(3)
    assert frequency.parse("D").offset(3) == pd.DateOffset(days=3) == frequency.parse("D").span(3)
    assert frequency.parse("W").offset(3) == pd.DateOffset(weeks=3) == frequency.parse("W").span(3)
    # Models step by month-ends; run_forecast cuts the backtest period in calendar months.
    assert frequency.parse("M").offset(3) == pd.offsets.MonthEnd(3)
    assert frequency.parse("M").span(3) == pd.DateOffset(months=3)


@pytest.mark.parametrize("code, per_hour, per_day, season, secondary", [
    ("15min", 4, 96, 96, 672),
    ("5min", 12, 288, 288, 2016),
    ("1min", 60, 1440, 60, 1440),
    ("10min", 6, 144, 144, 1008),
    ("30min", 2, 48, 48, 336),
])
def test_default_seasonalities(code, per_hour, per_day, season, secondary):
    f = frequency.parse(code)
    assert (f.steps_per_hour, f.steps_per_day) == (per_hour, per_day)
    assert (f.season_length, f.secondary_season_length) == (season, secondary)
    assert f.feature_periods == 28 * season
    assert f.is_subhourly and f.keeps_time


def test_hourly_and_coarser_seasonalities_match_the_interval_features():
    from mmf_sa.intervals.features import FEATURE_PERIODS, SEASON_LENGTH
    assert {c: SEASON_LENGTH[c] for c in "HDWM"} == {"H": 24, "D": 7, "W": 52, "M": 12}
    assert {c: FEATURE_PERIODS[c] for c in "HDWM"} == {"H": 24 * 28, "D": 365, "W": 104, "M": 24}
    assert (SEASON_LENGTH["15min"], FEATURE_PERIODS["15min"]) == (96, 2688)
    assert frequency.parse("H").keeps_time and not any(frequency.parse(c).keeps_time for c in "DWM")


def test_alignment_to_the_grid():
    f = frequency.parse("15min")
    ts = pd.Series(pd.to_datetime(["2025-01-01 00:00:00", "2025-01-01 00:15:00", "2025-01-01 00:07:00",
                                   "2025-01-01 00:30:01"]))
    assert f.is_aligned(ts).tolist() == [True, True, False, False]
    assert frequency.parse("D").is_aligned(ts).all()


@pytest.mark.parametrize("code", ["1min", "5min", "15min", "10min", "30min"])
def test_the_subhourly_base_conf_resolves_to_the_frequency(code):
    f = frequency.parse(code)
    base = OmegaConf.create(pkg_resources.read_text(mmf_sa, f.conf_file))
    base["_freq"] = f.conf_values()
    conf = OmegaConf.to_container(base, resolve=True)
    models = conf["models"]
    assert conf["freq"] == code
    # No statistical model keeps the daily default season of models_conf.yaml.
    for name, spec in models.items():
        if "model_spec" in spec and "season_length" in spec["model_spec"] and name != "StatsForecastAutoMfles":
            assert spec["model_spec"]["season_length"] == f.season_length, name
    assert models["StatsForecastAutoMfles"]["model_spec"]["season_length"] == [f.season_length,
                                                                               f.secondary_season_length]
    assert models["MLForecastAutoLGBM"]["season_length"] == f.season_length
    lags = models["MLForecastLGBM"]["features"]["lags"]
    assert lags[0] == 1 and f.season_length in lags and lags == sorted(set(lags))
    assert models["MLForecastLGBM"]["features"]["date_features"] == ["minute", "hour", "dayofweek"]
    assert models["NeuralForecastNHITS"]["input_size"] == 2 * f.season_length
    assert "StatsForecastAutoArima" not in conf["active_models"]


def test_conf_values_are_only_defined_for_subhourly_frequencies():
    with pytest.raises(ValueError):
        frequency.parse("H").conf_values()


def _model_params(freq, **spec):
    return OmegaConf.create({"freq": freq, "prediction_length": 8, "stride": 8, "group_id": "unique_id",
                             "date_col": "ds", "target": "y", "model_spec": {"season_length": 7, **spec}})


@pytest.mark.parametrize("freq, code, step", [
    ("15T", "15min", pd.DateOffset(minutes=15)), ("15min", "15min", pd.DateOffset(minutes=15)),
    ("5min", "5min", pd.DateOffset(minutes=5)), ("min", "1min", pd.DateOffset(minutes=1)),
    ("H", "H", pd.DateOffset(hours=1)), ("D", "D", pd.DateOffset(days=1)), ("W", "W", pd.DateOffset(weeks=1)),
    ("M", "M", pd.offsets.MonthEnd(1)),
    ("daily", "D", pd.DateOffset(days=1)),  # unchanged: unknown codes keep their first letter
])
def test_models_step_at_their_frequency(freq, code, step):
    from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcBaselineNaive
    model = StatsFcBaselineNaive(_model_params(freq))
    t = pd.Timestamp("2025-01-31")
    assert model.freq == code
    assert t + model.one_ts_offset == t + step
    eight_steps = t
    for _ in range(8):
        eight_steps = eight_steps + step
    assert t + model.prediction_length_offset == eight_steps


def test_models_of_an_unknown_frequency_have_no_offsets():
    from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcBaselineNaive
    model = StatsFcBaselineNaive(_model_params("Q"))
    assert (model.freq, model.one_ts_offset, model.prediction_length_offset) == ("Q", None, None)


def test_seasonal_autoarima_is_guarded_at_subhourly_frequencies():
    from mmf_sa.exceptions import ConfigurationError
    from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcAutoArima
    with pytest.raises(ConfigurationError, match=r"season_length=96 at freq=15min.*e\.g\. 4 \(one hour\)"):
        StatsFcAutoArima(_model_params("15min", season_length=96, approximation=False))
    with pytest.raises(ConfigurationError, match=r"season_length=60 at freq=1min.*e\.g\. 1 \(no season\)"):
        StatsFcAutoArima(_model_params("1min", season_length=60, approximation=False))
    StatsFcAutoArima(_model_params("15min", season_length=4, approximation=False))  # an hourly season runs
    StatsFcAutoArima(_model_params("W", season_length=52, approximation=False))  # coarser frequencies unchanged


def test_mfles_and_tbats_take_several_seasons():
    from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcAutoMfles, StatsFcAutoTbats
    assert StatsFcAutoMfles(_model_params("15min", season_length=[96, 672])).model_spec.season_length == [96, 672]
    tbats = StatsFcAutoTbats(_model_params("15min", season_length=[96, 672], use_boxcox=True, bc_lower_bound=0.0,
                                           bc_upper_bound=1.0, use_trend=True, use_damped_trend=True,
                                           use_arma_errors=True))
    assert tbats.model_spec.season_length == [96, 672]


@pytest.mark.parametrize("bad", ["7min", "2H", "Q"])
def test_run_forecast_rejects_an_unsupported_frequency_before_any_work(bad):
    """It used to fail with a NameError: UnsupportedFrequencyError was not imported in mmf_sa/__init__.py."""
    with pytest.raises(UnsupportedFrequencyError, match=f"Unsupported frequency '{bad}'"):
        mmf_sa.run_forecast(None, None, "unique_id", "ds", "y", bad, 8, 96, 8)


def test_calibrate_intervals_normalises_the_frequency(monkeypatch):
    from mmf_sa.intervals.calibrator import IntervalCalibrator
    seen = {}
    monkeypatch.setattr(IntervalCalibrator, "run", lambda self: seen.setdefault("freq", self.settings.freq))
    mmf_sa.calibrate_intervals(None, train_data=None, evaluation_output="c.s.u_evaluation_output",
                               scoring_output="c.s.u_scoring_output", freq="15T")
    assert seen["freq"] == "15min"

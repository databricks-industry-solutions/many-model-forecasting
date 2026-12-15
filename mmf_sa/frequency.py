"""The frequencies MMF supports, in one place: the canonical code of each, its pandas alias, its step offsets, its
default seasonalities and its base configuration.

MMF codes are "H" (hourly), "D" (daily), "W" (weekly), "M" (monthly) and the sub-hourly "<n>min", where n divides 60
(1, 2, 3, 4, 5, 6, 10, 12, 15, 20 or 30). The sub-hourly aliases "min", "<n>T" and "<n>MIN" (any case) normalise to
"<n>min": "min", "1T" and "1MIN" become "1min", "15T" becomes "15min".

Default seasonalities of a sub-hourly frequency of n minutes (steps_per_hour = 60 / n, steps_per_day = 1440 / n):
- the primary season (season_length) is one day when a day has at most 288 steps (n >= 5), and one hour otherwise:
  a daily season of 1,440 steps (n = 1) is impractical for the seasonal statistical models (AutoARIMA, AutoETS,
  TBATS);
- the secondary season, for the models that accept several, is one week when the primary season is a day, and one
  day when it is an hour.

    freq    steps/hour  steps/day  season_length       secondary season
    15min   4           96         96 (daily)          672 (weekly)
    5min    12          288        288 (daily)         2016 (weekly)
    1min    60          1440       60 (hourly)         1440 (daily)

Sub-hourly timestamps are taken as they are: their time of day is kept, and they must fall on the n-minute grid.
Use timezone-naive UTC timestamps; local time has days of 23 or 25 hours at the daylight-saving changes.
"""

from dataclasses import dataclass
import re
from typing import Optional

import pandas as pd

from mmf_sa.exceptions import UnsupportedFrequencyError

# Minutes per step of the sub-hourly frequencies: the divisors of 60 below 60 (60 minutes is "H").
SUBHOURLY_MINUTES = (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30)

# Largest number of steps per day for which the primary season of a sub-hourly frequency is a day.
MAX_DAILY_SEASON = 288

_SUBHOURLY_PATTERN = re.compile(r"^(?P<n>\d*)(?:min|t)$", re.IGNORECASE)


@dataclass(frozen=True)
class Frequency:
    """One MMF frequency.

    code: the canonical MMF code ("H", "D", "W", "M", "15min", ...), as run_forecast stores it in the conf.
    alias: the pandas offset alias passed to pandas and the forecasting libraries ("h", "D", "W", "ME", "15min").
    minutes: minutes per step of a sub-hourly frequency, None otherwise.
    season_length: default season, in steps (the seasonal-naive scale of calibrate_intervals uses it too).
    secondary_season_length: second season, in steps, for the models that accept several (None when there is none).
    feature_periods: steps of history before the first backtest window used for the interval scale and classes.
    conf_file: base configuration of run_forecast.
    """

    code: str
    alias: str
    minutes: Optional[int]
    season_length: int
    secondary_season_length: Optional[int]
    feature_periods: int
    conf_file: str

    @property
    def is_subhourly(self) -> bool:
        return self.minutes is not None

    @property
    def keeps_time(self) -> bool:
        """Whether timestamps keep their time of day. Daily and coarser timestamps are normalised to midnight."""
        return self.code == "H" or self.is_subhourly

    @property
    def steps_per_hour(self) -> Optional[int]:
        return 60 // self.minutes if self.is_subhourly else (1 if self.code == "H" else None)

    @property
    def steps_per_day(self) -> Optional[int]:
        return 1440 // self.minutes if self.is_subhourly else (24 if self.code == "H" else None)

    def offset(self, n: int = 1) -> pd.DateOffset:
        """Offset of n steps, as the models move from one step to the next (month-end for "M")."""
        if self.code == "M":
            return pd.offsets.MonthEnd(n)
        return self._calendar_offset(n)

    def span(self, n: int) -> pd.DateOffset:
        """Calendar span of n steps, as run_forecast cuts the backtest period (n calendar months for "M")."""
        if self.code == "M":
            return pd.DateOffset(months=n)
        return self._calendar_offset(n)

    def _calendar_offset(self, n: int) -> pd.DateOffset:
        if self.is_subhourly:
            return pd.DateOffset(minutes=n * self.minutes)
        return {"H": pd.DateOffset(hours=n), "D": pd.DateOffset(days=n), "W": pd.DateOffset(weeks=n)}[self.code]

    def is_aligned(self, timestamps: pd.Series) -> pd.Series:
        """Whether each timestamp falls on this frequency's grid (always true for "H" and coarser)."""
        if not self.is_subhourly:
            return pd.Series(True, index=timestamps.index)
        timestamps = pd.to_datetime(timestamps)
        return timestamps == timestamps.dt.floor(self.alias)

    def conf_values(self) -> dict:
        """
        Values of the sub-hourly base configuration (forecasting_conf_subhourly.yaml interpolates them), derived from
        the steps per hour, the steps per day and the two seasons. Only defined for sub-hourly frequencies.
        """
        if not self.is_subhourly:
            raise ValueError(f"conf_values is only defined for sub-hourly frequencies, not {self.code!r}")
        s, s2, per_hour, per_day = (self.season_length, self.secondary_season_length, self.steps_per_hour,
                                    self.steps_per_day)
        # The short window is an hour, or a quarter of the season when the season is an hour (1min: 15 steps).
        short = per_hour if per_hour < s else max(s // 4, 2)
        lags = sorted({1, short, s, per_day})
        # NHITS: the first stack pools and interpolates over about a quarter of the season, the second over the short
        # window (or over a quarter of the first, when that is shorter), the last keeps every step.
        coarse = max(s // 4, 2)
        medium = max(short if short < coarse else coarse // 4, 1)
        return {
            "freq": self.code,
            "season_length": s,
            "secondary_season_length": s2,
            "steps_per_hour": per_hour,
            "steps_per_day": per_day,
            "input_size": 2 * s,
            "nhits_n_pool_kernel_size": [min(coarse, 16), min(medium, 8), 1],
            "nhits_n_freq_downsample": [coarse, medium, 1],
            "mlforecast_lags": lags,
            "mlforecast_rolling_mean": f"rolling_mean_{short}",
            "mlforecast_rolling_mean_season": f"rolling_mean_{s}",
            "auto_lags_short": [1, short],
            "auto_lags_season": sorted({1, short, s}),
            "auto_lags_long": lags,
        }


_LEGACY = {
    "H": Frequency("H", "h", None, 24, 168, 24 * 28, "forecasting_conf_hourly.yaml"),
    "D": Frequency("D", "D", None, 7, None, 365, "forecasting_conf_daily.yaml"),
    "W": Frequency("W", "W", None, 52, None, 104, "forecasting_conf_weekly.yaml"),
    "M": Frequency("M", "ME", None, 12, None, 24, "forecasting_conf_monthly.yaml"),
}


def _subhourly(minutes: int) -> Frequency:
    per_hour, per_day = 60 // minutes, 1440 // minutes
    daily = per_day <= MAX_DAILY_SEASON
    season = per_day if daily else per_hour
    secondary = 7 * per_day if daily else per_day
    return Frequency(f"{minutes}min", f"{minutes}min", minutes, season, secondary, 28 * season,
                     "forecasting_conf_subhourly.yaml")


FREQUENCIES = {**_LEGACY, **{f"{m}min": _subhourly(m) for m in SUBHOURLY_MINUTES}}

SUPPORTED_CODES = tuple(FREQUENCIES)


def supported_description() -> str:
    return "H, D, W, M or a sub-hourly frequency " + ", ".join(f"{m}min" for m in SUBHOURLY_MINUTES)


def canonical_code(freq: str) -> str:
    """The canonical MMF code of freq ("15T" -> "15min"); raises UnsupportedFrequencyError when it has none."""
    if isinstance(freq, str):
        if freq in _LEGACY:
            return freq
        match = _SUBHOURLY_PATTERN.match(freq.strip())
        if match:
            code = f"{int(match.group('n') or 1)}min"
            if code in FREQUENCIES:
                return code
    raise UnsupportedFrequencyError(f"Unsupported frequency '{freq}'. Supported frequencies: {supported_description()}")


def parse(freq: str) -> Frequency:
    """The Frequency of an MMF code or sub-hourly alias; raises UnsupportedFrequencyError when it is not supported."""
    return FREQUENCIES[canonical_code(freq)]


def try_parse(freq: str) -> Optional[Frequency]:
    """The Frequency of freq, or None when it is not supported."""
    try:
        return parse(freq)
    except UnsupportedFrequencyError:
        return None

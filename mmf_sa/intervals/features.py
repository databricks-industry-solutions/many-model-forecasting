"""Constants of the series features (scale, classes), and the user columns of coverage.group_col.

intervals.spark computes the features and classes (series_features, classify).
"""

from mmf_sa.frequency import FREQUENCIES


# Syntetos-Boylan thresholds (Syntetos, Boylan and Croston, 2005).
SB_ADI = 1.32

SB_CV2 = 0.49

# ABC cumulative volume shares.
ABC_SHARES = (0.80, 0.95)


# Season length of the seasonal-naive scale, and length of the history used for the scale
# and the classes (the periods just before the first backtest window), per frequency code:
# H 24 and 24 * 28, D 7 and 365, W 52 and 104, M 12 and 24; a sub-hourly frequency uses its default season
# (mmf_sa.frequency: 96 at 15min, 288 at 5min, 60 at 1min) and 28 seasons of history, as H does.
SEASON_LENGTH = {code: f.season_length for code, f in FREQUENCIES.items()}

FEATURE_PERIODS = {code: f.feature_periods for code, f in FREQUENCIES.items()}

COMPUTED_GROUP_COLS = ("abc_xyz", "sb_class", "abc_class", "xyz_class")


def group_columns(pi_conf) -> list:
    """User columns of the training data that coverage.group_col refers to (none for MMF-computed classes)."""
    group_col = pi_conf["coverage"]["group_col"]
    if group_col is None or group_col == "auto":
        return []
    cols = [group_col] if isinstance(group_col, str) else list(group_col)
    return [c for c in cols if c not in COMPUTED_GROUP_COLS]


def uses_abc_xyz(pi_conf) -> bool:
    """
    Whether coverage.group_col pools by the ABC or XYZ classes ("auto" is ABC x XYZ). They rank every series by volume
    and by CV, so they are computed only then; the Syntetos-Boylan class needs no ranking and is always computed.
    """
    group_col = pi_conf["coverage"]["group_col"]
    if group_col is None:
        return False
    cols = ["abc_xyz"] if group_col == "auto" else ([group_col] if isinstance(group_col, str) else list(group_col))
    return any(c in ("abc_xyz", "abc_class", "xyz_class") for c in cols)

"""Constants of the series features (scale, classes), and the user columns of coverage.group_col.

intervals.spark computes the features and classes (series_features, classify).
"""


# Syntetos-Boylan thresholds (Syntetos, Boylan and Croston, 2005).
SB_ADI = 1.32

SB_CV2 = 0.49

# ABC cumulative volume shares.
ABC_SHARES = (0.80, 0.95)


# Season length of the seasonal-naive scale, and length of the history used for the scale
# and the classes (the periods just before the first backtest window), per frequency.
SEASON_LENGTH = {"H": 24, "D": 7, "W": 52, "M": 12}

FEATURE_PERIODS = {"H": 24 * 28, "D": 365, "W": 104, "M": 24}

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

"""Loading of the raw UCI Airfoil Self-Noise file and experimental-group ids.

No statistic is fitted here: everything in this module is a deterministic function
of a single row (or of the raw file), so it is safe to call before the train/test split.
"""
import pandas as pd

from src.config import COLUMNS, DATA_RAW, FEATURES, TARGET

# A "configuration" is one wind-tunnel run: everything except the frequency.
# The rows of one configuration are the 1/3-octave bands of the same measured spectrum.
CONFIG_COLUMNS = [c for c in FEATURES if c != "frequency_hz"]


def load_raw() -> pd.DataFrame:
    """Return the 1,503 x 6 raw table with explicit column names."""
    df = pd.read_csv(DATA_RAW, sep="\t", header=None, names=COLUMNS)
    if df.shape != (1503, 6):
        raise ValueError(f"Unexpected shape {df.shape}, expected (1503, 6)")
    return df


def split_xy(df: pd.DataFrame):
    """Return (X, y) with the 5 input features and the target."""
    return df[FEATURES], df[TARGET]


def config_groups(df: pd.DataFrame) -> pd.Series:
    """Integer id of the physical configuration of each row (106 groups in the raw data).

    Use as `groups=` in GroupKFold / GroupShuffleSplit so that all frequencies of one
    measured spectrum fall on the same side of a split.
    """
    return df.groupby(CONFIG_COLUMNS, sort=True).ngroup().rename("config_id")

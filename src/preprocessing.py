"""Module M2 — split strategy and preprocessing (leakage control).

Owner: PERRET-DU-CRAY Louis-Marie.

Public interface used by M3 / M4:

    from src.preprocessing import holdout_split, get_cv, build_preprocessor

    df = load_raw()
    train, test = holdout_split(df)          # test is locked until the final evaluation (M4)
    X_tr, y_tr = split_xy(train)
    g_tr = config_groups(df).loc[train.index]  # ids from the FULL table; pass groups= to EVERY CV call
    model = Pipeline([("prep", build_preprocessor()), ("reg", LinearRegression())])
    cross_validate(model, X_tr, y_tr, cv=get_cv(), groups=g_tr, ...)

Rules enforced here:
- The split is grouped by physical configuration (`src.data.config_groups`): all frequency
  bands of one measured spectrum fall on the same side.
- Anything with a fitted parameter (scaler, ...) lives inside an sklearn Pipeline, so it is
  fitted on the training fold only. Row-wise transforms (log10, Strouhal) are stateless.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import SEED
from src.data import config_groups

TEST_FOLDS = 5  # 1 fold out of 5 -> ~20 % of the configurations held out


# --------------------------------------------------------------------------- split
def stratum(df: pd.DataFrame) -> pd.Series:
    """Stratification label used to balance the held-out set.

    Chord length (6 values) is used because the design confounds chord and angle: a purely
    random draw of ~21 configurations could leave out a whole chord, or put most of the
    high-angle runs on one side.
    Decision (notebook 02, section 2): chord alone is sufficient — every chord is in the test set
    and train/test distributions match. A chord x angle-regime label is not used: some of its classes
    have only 1-2 configurations, fewer than the 5 folds StratifiedGroupKFold needs to balance them.
    """
    return df["chord_length_m"].astype(str).rename("stratum")


def holdout_split(df: pd.DataFrame, seed: int = SEED):
    """Return (train_df, test_df): grouped by configuration, stratified by `stratum`.

    Deterministic for a given seed, so every module gets exactly the same test set.
    The original row index is kept, so group ids can be taken from the full table with
    `config_groups(df).loc[train.index]`. Do NOT call `config_groups(train)` and
    `config_groups(test)` separately: ids are renumbered 0..n-1 per frame and are not comparable.
    """
    groups = config_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, stratum(df), groups))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    assert_no_group_overlap(groups.iloc[train_idx], groups.iloc[test_idx])
    return train, test


def get_cv(n_splits: int = 5):
    """CV splitter for model selection on the training set. Always call with groups=.

    Decision (notebook 02, section 3): GroupKFold is kept; its folds already hold 16-17 configurations
    each, so stratification is not needed for model selection.
    """
    return GroupKFold(n_splits=n_splits)


def assert_no_group_overlap(groups_a: pd.Series, groups_b: pd.Series) -> None:
    """Raise if a configuration appears on both sides of a split."""
    shared = set(groups_a) & set(groups_b)
    if shared:
        raise AssertionError(f"{len(shared)} configuration(s) on both sides: {sorted(shared)[:10]}")


def assert_cv_grouped(cv, X, y, groups) -> None:
    """Check that every fold of `cv` keeps configurations together."""
    groups = pd.Series(np.asarray(groups))
    for tr, va in cv.split(X, y, groups):
        assert_no_group_overlap(groups.iloc[tr], groups.iloc[va])


# --------------------------------------------------------------------------- features
def physics_features(X: pd.DataFrame, log_features: bool = True, add_strouhal: bool = False) -> pd.DataFrame:
    """Stateless, row-wise feature transform (no fitted parameter -> leakage-free).

    - log_features: log10 of frequency and displacement thickness (both span ~2 decades).
    - add_strouhal: log10(St), St = f * delta* / U (BPM scaling). Kept or dropped by M3 via CV.
    """
    out = X.copy()
    if add_strouhal:
        st = X["frequency_hz"] * X["displacement_thickness_m"] / X["velocity_m_s"]
        out["log10_strouhal"] = np.log10(st)
    if log_features:
        for col in ["frequency_hz", "displacement_thickness_m"]:
            out[f"log10_{col}"] = np.log10(out.pop(col))
    return out


def build_preprocessor(log_features: bool = True, add_strouhal: bool = False, scale: bool = True) -> Pipeline:
    """Preprocessing to put in front of any regressor, inside the same Pipeline.

    scale=True is useful for linear / distance / kernel models, harmless for trees.
    """
    steps = [(
        "features",
        FunctionTransformer(
            physics_features,
            kw_args={"log_features": log_features, "add_strouhal": add_strouhal},
            feature_names_out=lambda _, names: physics_features(
                pd.DataFrame(np.ones((1, len(names))), columns=names), log_features, add_strouhal
            ).columns.to_numpy(),
        ),
    )]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")

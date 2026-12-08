"""Small, dependency-free helpers used by notebooks/01_eda.ipynb."""
import numpy as np
import pandas as pd


def iqr_outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    """True where s lies outside [Q1 - k*IQR, Q3 + k*IQR] (Tukey's fences)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factors.

    VIF_j = 1 / (1 - R_j^2), where R_j^2 comes from regressing feature j on all others
    with an intercept. This equals the j-th diagonal term of the inverse correlation matrix.
    Only captures LINEAR redundancy.
    """
    corr = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(corr)), index=X.columns, name="VIF")


def between_group_variance_share(y: pd.Series, groups: pd.Series) -> float:
    """Share of the total sum of squares of y explained by group means (eta squared)."""
    group_mean = y.groupby(groups).transform("mean")
    return float(((group_mean - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())

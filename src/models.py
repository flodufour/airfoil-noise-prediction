"""Module M3 — baselines, standard regressors and a small AutoML search.

All comparisons use M2's grouped cross-validation on the training set. The
held-out test set is deliberately absent from this module; M4 evaluates it.
"""

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.preprocessing import build_preprocessor, get_cv


SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def build_model_pipeline(regressor, *, log_features=True, add_strouhal=False, scale=True):
    """Keep every fitted preprocessing step inside the estimator's CV fold."""
    return Pipeline([
        ("prep", build_preprocessor(log_features, add_strouhal, scale)),
        ("reg", regressor),
    ])


def standard_models():
    """Small, fixed comparison set; no model is tuned on the test set."""
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": build_model_pipeline(LinearRegression()),
        "Ridge": build_model_pipeline(Ridge(alpha=1.0)),
        "kNN": build_model_pipeline(KNeighborsRegressor(n_neighbors=7)),
        "Random forest": build_model_pipeline(
            RandomForestRegressor(
                n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=1
            ),
            scale=False,
        ),
    }


def compare_models(X, y, groups, *, cv=None, models=None):
    """Return one RMSE, MAE and R² per grouped validation fold and model.

    ``groups`` must be ids computed once on the full raw table, then sliced to
    the training rows. No held-out rows or targets should be passed here.
    """
    if cv is None:
        cv = get_cv()
    if models is None:
        models = standard_models()

    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, groups=groups, cv=cv, scoring=SCORING, error_score="raise"
        )
        for fold in range(len(scores["test_rmse"])):
            rows.append({
                "model": name,
                "fold": fold + 1,
                "rmse_db": -scores["test_rmse"][fold],
                "mae_db": -scores["test_mae"][fold],
                "r2": scores["test_r2"][fold],
            })
    return pd.DataFrame(rows)


def summarize_cv(fold_scores):
    """Summarize CV folds, including a descriptive 95% t interval for RMSE.

    Folds are related because their training sets overlap. The interval is an
    approximation for communication, not an independent test-set guarantee.
    """
    rows = []
    for name, group in fold_scores.groupby("model", sort=False):
        n = len(group)
        rmse_mean = group["rmse_db"].mean()
        rmse_std = group["rmse_db"].std(ddof=1)
        margin = t.ppf(0.975, n - 1) * rmse_std / np.sqrt(n)
        rows.append({
            "model": name,
            "folds": n,
            "rmse_mean_db": rmse_mean,
            "rmse_std_db": rmse_std,
            "rmse_ci95_low_db": rmse_mean - margin,
            "rmse_ci95_high_db": rmse_mean + margin,
            "mae_mean_db": group["mae_db"].mean(),
            "mae_std_db": group["mae_db"].std(ddof=1),
            "r2_mean": group["r2"].mean(),
            "r2_std": group["r2"].std(ddof=1),
        })
    return pd.DataFrame(rows).sort_values("rmse_mean_db").reset_index(drop=True)


def automl_search(X, y, groups, *, cv=None):
    """Search 19 explicit pipelines by grouped CV, then refit the winner on train.

    The search is intentionally small enough to run on a laptop. Its CV score
    guides model selection; M4 alone may evaluate the untouched test set.
    """
    if cv is None:
        cv = get_cv()

    raw_scaled = build_preprocessor(log_features=False)
    log_scaled = build_preprocessor()
    log_strouhal_scaled = build_preprocessor(add_strouhal=True)
    log_unscaled = build_preprocessor(scale=False)
    raw_unscaled = build_preprocessor(log_features=False, scale=False)

    grid = [
        {
            "prep": [raw_scaled, log_scaled, log_strouhal_scaled],
            "reg": [LinearRegression()],
        },
        {
            "prep": [raw_scaled, log_scaled, log_strouhal_scaled],
            "reg": [Ridge()],
            "reg__alpha": [0.1, 10.0],
        },
        {
            "prep": [log_scaled, log_strouhal_scaled],
            "reg": [KNeighborsRegressor()],
            "reg__n_neighbors": [3, 7, 15],
        },
        {
            "prep": [log_unscaled, raw_unscaled],
            "reg": [RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1)],
            "reg__min_samples_leaf": [1, 3],
        },
    ]
    search = GridSearchCV(
        build_model_pipeline(LinearRegression()),
        param_grid=grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    return search.fit(X, y, groups=groups)


def automl_results(search):
    """Readable ranking of the candidates tried by :func:`automl_search`."""
    rows = []
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        reg = params["reg"]
        features = params["prep"].named_steps["features"].kw_args
        prep_name = "log10" if features["log_features"] else "raw"
        if features["add_strouhal"]:
            prep_name += " + Strouhal"
        settings = {key.removeprefix("reg__"): value for key, value in params.items()
                    if key.startswith("reg__")}
        rows.append({
            "rank": results["rank_test_score"][i],
            "model": type(reg).__name__,
            "preprocessing": prep_name,
            "parameters": settings,
            "rmse_mean_db": -results["mean_test_score"][i],
            "rmse_std_db": results["std_test_score"][i],
        })
    return pd.DataFrame(rows).sort_values(["rank", "model"]).reset_index(drop=True)

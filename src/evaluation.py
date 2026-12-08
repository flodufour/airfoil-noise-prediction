"""M4: advanced models, grouped validation and final errors in dB.

Model selection takes training data only. Final evaluation never selects a model.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV

from src.config import SEED
from src.data import CONFIG_COLUMNS
from src.models import SCORING, build_model_pipeline
from src.preprocessing import assert_cv_grouped, assert_no_group_overlap, get_cv


def _check_alignment(X, y, groups):
    """Reject reordered pandas labels rather than silently score the wrong rows."""
    if not (len(X) == len(y) == len(groups)):
        raise ValueError("Features, targets and groups must have the same length")
    for values in (y, groups):
        if isinstance(values, pd.Series) and not values.index.equals(X.index):
            raise ValueError("Targets and groups must follow the feature row index")
    if pd.isna(groups).any():
        raise ValueError("Every row needs a configuration group")


def regression_metrics(y_true, y_pred):
    """RMSE and MAE are in dB; R² is dimensionless."""
    true, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if true.ndim != 1 or pred.shape != true.shape or true.size == 0:
        raise ValueError("Expected two nonempty, equally sized one-dimensional arrays")
    if not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError("Targets and predictions must be finite")
    return {
        "rmse_db": root_mean_squared_error(true, pred),
        "mae_db": mean_absolute_error(true, pred),
        "r2": r2_score(true, pred) if len(true) > 1 else np.nan,
    }


def advanced_searches(cv=None):
    """Six Extra Trees, four boosting and six Gaussian-process candidates.

    Kernel hyperparameters are fixed within a fit and selected by grouped CV.
    The GP's target normalisation is learned on that fit's training rows only.
    """
    cv = get_cv() if cv is None else cv
    extra = build_model_pipeline(
        ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
        log_features=False, scale=False,
    )
    boosting = build_model_pipeline(
        GradientBoostingRegressor(n_estimators=200, random_state=SEED),
        log_features=False, scale=False,
    )
    kernels = [RBF(length, length_scale_bounds="fixed")
               + WhiteKernel(noise, noise_level_bounds="fixed")
               for length in (1.0, 2.0, 4.0) for noise in (0.01, 0.1)]
    gp = build_model_pipeline(GaussianProcessRegressor(
        kernel=kernels[0], optimizer=None, normalize_y=True,
        alpha=1e-8, random_state=SEED,
    ))
    specs = {
        "Extra Trees": (extra, {"reg__min_samples_leaf": [1, 2, 4],
                                 "reg__max_features": [0.7, 1.0]}),
        "Gradient boosting": (boosting, {"reg__learning_rate": [0.03, 0.1],
                                         "reg__max_depth": [2, 3]}),
        "Gaussian process": (gp, {"reg__kernel": kernels}),
    }
    return {name: GridSearchCV(
        estimator, grid, scoring=SCORING, refit="rmse", cv=cv,
        n_jobs=1, error_score="raise",
    ) for name, (estimator, grid) in specs.items()}


def fit_advanced_models(X, y, groups, *, cv=None):
    """Tune using training configurations only; the test set is not an argument."""
    _check_alignment(X, y, groups)
    cv = get_cv() if cv is None else cv
    assert_cv_grouped(cv, X, y, groups)
    searches = advanced_searches(cv)
    for search in searches.values():
        search.fit(X, y, groups=groups)
    return searches


def search_fold_scores(searches):
    """Recover each winner's actual fold scores, for a consistent sample SD.

    These are selection scores, not nested validation. GridSearchCV's built-in
    std uses ddof=0; summarize_cv on these rows uses ddof=1, as in M3's table.
    """
    rows = []
    for name, search in searches.items():
        for fold in range(search.n_splits_):
            i = search.best_index_
            rows.append({
                "model": name, "fold": fold + 1,
                "rmse_db": -search.cv_results_[f"split{fold}_test_rmse"][i],
                "mae_db": -search.cv_results_[f"split{fold}_test_mae"][i],
                "r2": search.cv_results_[f"split{fold}_test_r2"][i],
            })
    return pd.DataFrame(rows)


def build_voting_model(searches):
    """Equal-weight average; each member retains its own preprocessing pipeline.

    No stacking CV or validation-fitted weights: averaging adds no new fitted
    combination parameter. Component hyperparameters were selected on train.
    """
    return VotingRegressor([
        ("extra", clone(searches["Extra Trees"].best_estimator_)),
        ("boosting", clone(searches["Gradient boosting"].best_estimator_)),
        ("gp", clone(searches["Gaussian process"].best_estimator_)),
    ], n_jobs=1)


def evaluate_holdout(models, X_train, y_train, X_test, y_test, g_train, g_test):
    """Refit the frozen comparison set on train and evaluate it on held-out rows.

    The caller must choose the primary model before calling this function.
    Both group ids and physical configurations are checked: independent group
    numbering on subsets must not conceal overlap.
    """
    _check_alignment(X_train, y_train, g_train)
    _check_alignment(X_test, y_test, g_test)
    if not X_train.index.intersection(X_test.index).empty:
        raise ValueError("Train and test row indices overlap")
    assert_no_group_overlap(g_train, g_test)
    train_configs = set(map(tuple, X_train[CONFIG_COLUMNS].to_numpy()))
    test_configs = set(map(tuple, X_test[CONFIG_COLUMNS].to_numpy()))
    if train_configs & test_configs:
        raise ValueError("Physical configurations overlap despite different group ids")
    scores, predictions = [], []
    for name, estimator in models.items():
        model = clone(estimator).fit(X_train, y_train)
        pred = model.predict(X_test)
        scores.append({"model": name, **regression_metrics(y_test, pred)})
        frame = X_test.copy()
        frame.insert(0, "row_id", X_test.index)
        frame["config_id"] = np.asarray(g_test)
        frame["model"] = name
        frame["measured_db"] = np.asarray(y_test)
        frame["predicted_db"] = pred
        frame["residual_db"] = np.asarray(y_test) - pred
        predictions.append(frame.reset_index(drop=True))
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def errors_by_regime(predictions):
    """Predefined input regimes, with sample sizes; no target-driven cut points."""
    rows = []
    for name, frame in predictions.groupby("model", sort=False):
        regimes = {
            "frequency_hz": pd.cut(frame["frequency_hz"], [0, 1000, 5000, np.inf],
                                    labels=["<=1000", "1000-5000", ">5000"]),
            "angle_deg": pd.cut(frame["angle_of_attack_deg"], [-np.inf, 5, 10, 15, np.inf],
                                 labels=["<=5", "5-10", "10-15", ">15"]),
            "chord_m": frame["chord_length_m"],
            "velocity_m_s": frame["velocity_m_s"],
        }
        for variable, labels in regimes.items():
            for label, part in frame.groupby(labels, observed=True, sort=True):
                rows.append({
                    "model": name, "variable": variable, "regime": str(label),
                    "rows": len(part), "configurations": part["config_id"].nunique(),
                    **regression_metrics(part["measured_db"], part["predicted_db"]),
                })
    return pd.DataFrame(rows)


def bootstrap_intervals(predictions, *, reference="M3 AutoML", n_resamples=2000, seed=SEED):
    """Approximate 95% percentile intervals by resampling whole configurations.

    The same draws are used for each model and its paired RMSE difference from
    the reference. Fits remain fixed: these intervals do not include training
    or model-selection uncertainty. Negative differences favour the model.
    """
    if n_resamples < 2:
        raise ValueError("At least two bootstrap replicates are required")
    grouped = {name: part.sort_values("row_id")
               for name, part in predictions.groupby("model", sort=False)}
    if reference not in grouped:
        raise ValueError(f"Missing reference model: {reference}")
    ref = grouped[reference]
    if ref["row_id"].duplicated().any():
        raise ValueError("A model must have one prediction per row")
    ids = np.sort(ref["config_id"].unique())
    if len(ids) < 2:
        raise ValueError("At least two test configurations are required")
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_resamples, len(ids)))
    samples = {}
    for name, frame in grouped.items():
        keys = ["row_id", "config_id", "measured_db"]
        if not frame[keys].reset_index(drop=True).equals(ref[keys].reset_index(drop=True)):
            raise ValueError("Paired comparisons require identical test rows, targets and groups")
        err = frame["measured_db"].to_numpy() - frame["predicted_db"].to_numpy()
        if not np.isfinite(err).all():
            raise ValueError("Bootstrap errors must be finite")
        sums = pd.DataFrame({"group": frame["config_id"].to_numpy(),
                             "squared": err ** 2, "absolute": np.abs(err), "count": 1})
        sums = sums.groupby("group").sum().reindex(ids)
        counts = sums["count"].to_numpy()[draws].sum(axis=1)
        samples[name] = {
            "rmse": np.sqrt(sums["squared"].to_numpy()[draws].sum(axis=1) / counts),
            "mae": sums["absolute"].to_numpy()[draws].sum(axis=1) / counts,
        }
    rows = []
    for name, scores in samples.items():
        row = {"model": name, "test_configurations": len(ids), "reference": reference}
        for metric, values in {**scores, "delta_rmse": scores["rmse"] - samples[reference]["rmse"]}.items():
            low, high = np.quantile(values, [0.025, 0.975])
            row[f"{metric}_ci95_low_db"] = low
            row[f"{metric}_ci95_high_db"] = high
        rows.append(row)
    return pd.DataFrame(rows)

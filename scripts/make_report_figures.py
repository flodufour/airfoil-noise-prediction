"""Build the report figures that are not saved by notebook 01.

Run from the repository root after notebook 04 (it reads results/m4/).
Leakage figure: recomputed on training configurations only, same models and folds as M2/M3.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from src.config import FIGURES_DIR, RESULTS_DIR, SEED
from src.data import config_groups, load_raw, split_xy
from src.models import standard_models
from src.preprocessing import get_cv, holdout_split

M4 = RESULTS_DIR / "m4"
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def leakage_figure():
    df = load_raw()
    groups = config_groups(df)
    train, _ = holdout_split(df)
    X, y = split_xy(train)
    g = groups.loc[train.index]
    models = standard_models()
    rows = []
    for name in ["Linear regression", "Random forest"]:
        for label, kw in {"Random KFold(5)": dict(cv=KFold(5, shuffle=True, random_state=SEED)),
                          "GroupKFold(5)": dict(cv=get_cv(), groups=g)}.items():
            s = -cross_val_score(models[name], X, y, scoring="neg_root_mean_squared_error", **kw)
            rows.append({"model": name, "protocol": label, "mean": s.mean(), "sd": s.std(ddof=1)})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    width = 0.38
    for k, (label, colour) in enumerate({"Random KFold(5)": "#c8c8c8", "GroupKFold(5)": "#397da8"}.items()):
        part = t[t.protocol == label]
        xs = [i + (k - 0.5) * width for i in range(len(part))]
        ax.bar(xs, part["mean"], width, yerr=part["sd"], capsize=3, color=colour, label=label)
        for x, m, sd in zip(xs, part["mean"], part["sd"]):
            ax.text(x, m + sd + 0.12, f"{m:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(2), ["Linear regression", "Random forest"])
    ax.set_ylabel("CV RMSE (dB), mean ± SD")
    ax.set_ylim(0, 6.5)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "leakage_cv")


def model_cv_figure():
    s = pd.read_csv(M4 / "cv_summary.csv").sort_values("rmse_mean_db", ascending=False)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    colours = ["#397da8" if m in {"Voting", "Gaussian process", "Extra Trees", "Gradient boosting"} else "#9a9a9a"
               for m in s.model]
    ax.barh(s.model, s.rmse_mean_db, xerr=s.rmse_std_db, color=colours, capsize=2)
    ax.set_xlabel("Grouped CV RMSE on training configurations (dB), mean ± SD")
    save(fig, "model_cv")


def test_figure():
    p = pd.read_csv(M4 / "test_predictions.csv")
    v = p[p.model == "Voting"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    axes[0].scatter(v.measured_db, v.predicted_db, s=8, alpha=0.6, color="#397da8")
    lim = [min(v.measured_db.min(), v.predicted_db.min()) - 1, max(v.measured_db.max(), v.predicted_db.max()) + 1]
    axes[0].plot(lim, lim, "--", color="black", linewidth=1)
    axes[0].set_xlabel("Measured SPL (dB)")
    axes[0].set_ylabel("Predicted SPL (dB)")
    axes[0].set_title("Voting, held-out test (332 rows)")

    r = pd.read_csv(M4 / "test_regimes.csv")
    r = r[(r.variable == "angle_deg") & r.model.isin(["Voting", "M3 AutoML"])]
    order = ["<=5", "5-10", "10-15", ">15"]
    width = 0.38
    for k, (model, colour) in enumerate({"M3 AutoML": "#9a9a9a", "Voting": "#397da8"}.items()):
        part = r[r.model == model].set_index("regime").loc[order]
        axes[1].bar([i + (k - 0.5) * width for i in range(4)], part.rmse_db, width, color=colour, label=model)
    counts = r[r.model == "Voting"].set_index("regime").loc[order, "configurations"]
    axes[1].set_xticks(range(4), [f"{o}°\n({c} cfg)" for o, c in zip(order, counts)])
    axes[1].set_ylabel("Test RMSE (dB)")
    axes[1].set_title("Test error by angle of attack")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "test_results")


if __name__ == "__main__":
    leakage_figure()
    model_cv_figure()
    test_figure()

# Prompt log

4–6 high-stakes interactions, **at least 1 per student**. Show the iteration from a bare prompt
to a constrained one (data schema, leakage boundaries, statistical assumptions, fallback tests).
Trivial syntax lookups do not belong here.

---

## P1 — Constrained EDA audit for module M1
- **Author:** DUFOUR Florian
- **Date:** 2026-12-08
- **Tool / model:** Claude Code (Claude Opus 5.5), agent mode with file access to the repository
- **Decision at stake:** data quality, outlier policy, preprocessing transforms, **split strategy (leakage)**

**Prompt (verbatim):**
```
Module M1 (EDA) — redo and verify notebooks/01_eda.ipynb under these constraints.
Data: data/raw/airfoil_self_noise.dat, 1,503 rows, 5 numeric inputs (frequency Hz, angle of attack deg,
chord m, velocity m/s, suction-side displacement thickness m), target = scaled sound pressure level dB.
Task: regression.
1. Load + inspect: dtypes, missing values, duplicates, conflicting duplicates (same X, different y).
2. Distributions: skewness; justify any transform and state whether it is stateless (no fitted parameter).
3. Target normality: Shapiro-Wilk and D'Agostino-Pearson + Q-Q plot; explain whether normality is required
   at all for regression (target vs residuals).
4. Outliers: Tukey fences per variable; inspect flagged rows physically before dropping anything.
5. Dependence: rows sharing (angle, chord, velocity, thickness) are one measured spectrum. Count the groups
   and quantify random KFold vs GroupKFold CV error.
6. Collinearity: Pearson, Spearman, VIF, mutual information.
Constraints: nothing fitted on the full data is reused later (structural decisions only); seed 42;
units on every axis; every claim in the markdown must be backed by a printed output.
Report anything in the current notebook that violates these constraints before changing it.
```

**What the AI produced (AI-generated code and prose, disclosed here):** the repository structure, `src/data.py`,
`src/eda.py`, the whole of `notebooks/01_eda.ipynb` and the figures `report/figures/eda_*.pdf`.

**How each constraint shaped the output:**
- *Schema given up front* (rows, units, target, task): no guessing of column meaning; every axis carries units.
- *Stateless transforms only*: `log10` on frequency and δ* is justified as parameter-free; nothing is fitted before the split.
- *Normality: target vs residuals*: the notebook rejects normality of the target (Shapiro-Wilk, D'Agostino) but explains
  that only the baseline *residuals* matter, to be checked in M3.
- *Inspect outliers physically before dropping*: all rows kept; the 4 low targets are explained by thick boundary layers.
- *Dependence / GroupKFold*: 106 configurations found; random KFold RMSE 1.81 dB vs GroupKFold 2.80 dB, so a grouped split is recommended to M2.
- *Every claim backed by a printed output*: the most useful constraint. It exposed an overstated velocity claim
  (true in 73.6 % of matched cells, not always); see AI_AUDIT A1.
- *Leakage boundary*: the full-data random-forest diagnostic is explicitly labelled as not a performance estimate.

**What I kept / changed after my own review:** I re-ran `notebooks/01_eda.ipynb` from scratch and read it; the printed
outputs match the text (e.g. 73.6 % of 477 matched cells for the velocity check). Decisions I keep:
- **Split:** grouped split by configuration is adopted as the protocol for M2 (`GroupShuffleSplit` for the held-out
  test set, `GroupKFold(5)` on the training part, groups from `src.data.config_groups`).
- **Outliers:** all 1,503 rows are kept; no row is removed, and errors will be reported per regime later.
- **Transforms / Strouhal feature:** not decided at this stage; left open for M2/M3.
I did not change any code after the review.

---

## P2 — <short title> (template)
- **Author:** 
- **Date:** 
- **Tool / model:** 
- **Decision at stake:** (feature engineering / leakage / test choice / model selection / metric …)

**Bare prompt (v1):**
```
```

**Constrained prompt (v2):**
```
```

**What changed in the answer and what we kept:**

---

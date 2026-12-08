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

## P2 — Split strategy and preprocessing pipeline for module M2
- **Author:** PERRET-DU-CRAY Louis-Marie
- **Date:** 2026-12-08
- **Tool / model:** Claude Code (Claude Opus 5.5), agent mode with file access to the repository
- **Decision at stake:** held-out test set, CV scheme, preprocessing (**leakage control**)

**Constrained prompt (v2):**
```
Module M2 (split & preprocessing) — review and finish src/preprocessing.py and notebooks/02_split_preprocessing.ipynb.
Data: 1,503 rows, 106 configurations (config_groups on the FULL table, never on a subset), target in dB.
1. Held-out test: ~20 % of configurations, grouped; compare GroupShuffleSplit vs StratifiedGroupKFold by chord,
   report chord x angle coverage of each and justify the choice.
2. CV on train only: GroupKFold(5) vs StratifiedGroupKFold(5); every CV call must receive groups=.
3. Every fitted transformer inside a Pipeline; stateless transforms only outside.
Constraints: seed 42; execute the notebook end-to-end and report any failing cell; every leakage assert must be
shown to fail on a deliberately leaky split (negative test); every claim backed by a printed output.
List anything in the current code that violates these constraints before changing it.
```

**What the AI produced (AI-generated code and prose, disclosed here):** an explanation of module M2 and a work plan,
then the skeletons of `src/preprocessing.py` (`holdout_split`, `get_cv`, `stratum`, `assert_no_group_overlap`,
`assert_cv_grouped`, `physics_features`, `build_preprocessor`) and of `notebooks/02_split_preprocessing.ipynb`
(all code cells, then the "Findings" cells and the protocol of section 7, written from the outputs of my run).

**What changed in the answer and what I kept:** I ran the notebook myself; the first run exposed a wrong leakage check,
which was fixed (AI_AUDIT A2). After reading the outputs, I kept:
- **Held-out test:** 1 fold out of 5 of `StratifiedGroupKFold` stratified by chord: 22 configurations, 332 rows (22.1 %).
  Every chord is in the test set and train/test distributions match. This replaces the `GroupShuffleSplit` planned in P1,
  which could leave a chord out of the test set because chord and angle are confounded.
- **Stratification label:** chord only. A chord × angle label would create classes of 1-2 configurations, fewer than 5 folds.
- **CV:** `GroupKFold(5)`, always with `groups=`; folds already hold 16-17 configurations each.
- **Preprocessing:** no default imposed. On a linear model, raw, log10 and log10 + Strouhal are within one fold std
  (4.76-4.98 dB); the choice is left to M3 on non-linear models, with grouped CV.
- **Evidence for grouped CV:** on the training set only, the random split underestimates the random-forest RMSE by
  1.12 dB (1.86 vs 2.97 dB), while the linear model is barely affected.

---

## P3 — Baselines and transparent AutoML for module M3
- **Author:** LUSTEAU Adrien
- **Date:** 2026-12-08
- **Tool / model:** Codex (GPT-6), with local repository access
- **Decision at stake:** baseline choice, grouped model selection, leakage boundaries and interpretation of CV scores

**Constrained prompt (English translation of the original French request; no earlier bare implementation prompt was used):**
```
I am Adrien Lusteau, responsible for M3: baseline models, standard models, and AutoML v0.1
in the Airfoil Noise Prediction project.

My deliverables are:
- `src/models.py`
- `notebooks/03_baseline_models.ipynb`

Pull the latest changes and review the repository and its documentation, especially
`ai_governance/CONTRIBUTIONS.md`, to understand the requirements and scope of my contribution.
Implement M3 fully while following the project's conventions and the other members' work.
Compare the models with relevant metrics and propose an initial AutoML approach.

Keep the code simple, modular, reproducible, and appropriate for a fourth-year ESILV student.
Make the notebook educational, with visualizations and an interpretation of the results.
Run and verify the implementation. Do not change other members' contributions, and do not
commit or push. Finish with a summary of the work, results, and technical choices I should
understand for the oral defense.
```

**What the AI produced (disclosed):** `src/models.py`, all code and prose in
`notebooks/03_baseline_models.ipynb`, and this P3/A3 governance documentation.
It ran the notebook with the pinned project dependencies. A later user request explicitly
authorised committing and pushing the finished M3 work.

**How the constraints shaped the output and what I kept:**
- Reused M2's `holdout_split`, `get_cv` and `build_preprocessor`; group ids come from the full table.
- Kept the held-out test set for M4. All M3 scores use grouped CV on training configurations only.
- Compared mean, linear, Ridge, kNN and random forest with RMSE, MAE and R² in dB where applicable.
- Used an explicit 19-candidate grid for AutoML v0.1, with seed 42 and preprocessing inside each pipeline.
- Reviewed the initially ambiguous out-of-fold diagnostic wording: model fitting excludes the validation
  configuration, but hyperparameter selection used its target. The notebook now labels those plots as diagnostics,
  not independent performance estimates (see A3).

---

## P4 — Advanced models and held-out evaluation for M4
- **Module owner:** MOCHEL Antoine
- **Date:** 2026-12-08
- **Tool / model:** Codex (GPT-6), with local repository access
- **Decision at stake:** grouped model selection, final comparison and uncertainty in dB

**Implementation prompt:**
```
Implement M4 for issue #4 in flodufour/airfoil-noise-prediction: src/evaluation.py and notebooks/04_advanced_models.ipynb.

Reuse the existing split, preprocessing and baselines from M1–M3. Compute configuration groups on the full dataset and use grouped cross-validation on training data only, with preprocessing fitted inside each fold.

Compare ensemble methods and one out-of-course model justified by a scientific paper. Report RMSE and MAE in dB, mean ± standard deviation across folds, and errors by physical regime. Select the models before evaluating them against the baselines on the held-out test set. Discuss the results and their limitations.
```

**AI contribution:** M4 code and notebook text, execution runner, tests, reproduction instructions
and P4/A4 documentation. The assistant executed the notebook and automated checks.

**Result:** M2's split and M3's models are reused; Extra Trees, gradient boosting, a paper-based
Gaussian process and equal-weight voting are compared on grouped training folds. The primary
model is fixed before the test comparison. Errors include regime counts and configuration-level
bootstrap intervals. Fold SD reporting is harmonised (A4).

---

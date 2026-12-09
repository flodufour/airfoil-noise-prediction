# Step 2 — Evaluation protocol, risks and prioritized plan

Airfoil Self-Noise Prediction · ESILV A4 ML Project 2026 · Majors CMI & LIA
Team: DUFOUR Florian, PERRET-DU-CRAY Louis-Marie, LUSTEAU Adrien, MOCHEL Antoine

This document closes Step 2. It summarises the evaluation protocol built in modules M1–M3, lists the risks and failure
modes we identified, and sets a prioritized plan for Step 3. Every number comes from an executed notebook
(`notebooks/01`–`03`), reproducible with `requirements.txt` (Python 3.13) and seed 42.

## 1. Evaluation protocol

| Element | Choice | Justification | Source |
|---|---|---|---|
| Unit of independence | **Configuration** (chord, angle, velocity, δ*): 106 configurations, 8–19 frequency bands each | Rows of one configuration are points of the same measured spectrum | M1 §3 |
| Held-out test set | 22 configurations (332 rows, 22.1 %), one fold of `StratifiedGroupKFold(5)` stratified by chord | Grouped, so no spectrum is split; every chord is tested | M2 §2 |
| Model selection | `GroupKFold(5)` on the 84 training configurations, always with `groups=` | Same grouping as the test set; folds of 16–17 configurations | M2 §3 |
| Leakage control | Every fitted step (scaler) inside an sklearn `Pipeline`; group ids computed on the full table, then sliced; asserts on group overlap | Fitted statistics never see validation or test rows | M2 §2, §5 |
| Metrics | RMSE and MAE in dB (main: RMSE), R² as a secondary indicator | Errors in physical units, as required by the business case | M3 §1 |
| Uncertainty | Mean ± std over the 5 grouped folds; descriptive 95 % t-interval | Training folds overlap, so the interval is indicative only | M3 §1 |
| Test-set use | **Once**, at the end of Step 3, on the final pipeline refitted on train | Any decision taken after seeing the test score would make it optimistic | M2 §7 |

**Reference scores (grouped CV on training configurations, RMSE mean ± std):**

| Model | RMSE (dB) |
|---|---|
| Mean predictor (baseline) | 6.97 ± 0.50 |
| Linear regression (learned baseline) | 4.97 ± 0.36 |
| Random forest, fixed | 3.01 ± 0.45 |
| AutoML v0.1 winner (random forest, raw inputs) | 2.98 |

**Decision rule for Step 3.** A new model is called better only if its mean grouped-CV RMSE improves on the AutoML
v0.1 winner by more than one fold standard deviation (≈ 0.45 dB) **or** if it wins on all 5 folds (paired
comparison, same folds). Smaller differences are reported as "not distinguishable".

## 2. Risks and failure modes

| # | Risk / failure mode | Evidence | Mitigation |
|---|---|---|---|
| R1 | **Extrapolation outside the tested design.** Chord and angle are confounded: the 0.3048 m chord was only tested at 0–5°, the 0.2286 m chord never above 10°, angles above 15° only on chords ≤ 0.1016 m. | M1 §4 coverage table | Predictions for large chords at high angle are declared out of scope in the report. |
| R2 | **Thin regimes.** The test set holds only 2 configurations at 10–15° and 4 at >15°. | M2 §2 | Per-regime test errors are reported as indications, with the number of spectra behind each one. |
| R3 | **Test set narrower than train.** The test set stops at 12.5 kHz (train: 20 kHz) and at δ* = 0.037 m (train: 0.058 m); per-chord test counts range from 1 to 8 configurations. | M2 §2 | The final score does not cover the highest frequency bands or the thickest boundary layers; stated as a limitation. |
| R4 | **Small test set, high variance.** 22 configurations give one noisy estimate. | M2 §2 | Bootstrap confidence interval resampling **configurations** (not rows) on the test predictions. |
| R5 | **Selection optimism.** The AutoML winner was picked among 19 candidates; its 2.98 dB is optimistic, and it differs from the fixed forest (3.01 dB) by less than the fold std. | M3 §3 | Judge improvements with the decision rule above; keep the test set for one final evaluation. |
| R6 | **Leakage through random splits.** A random split under-estimates the forest RMSE (1.86 vs 2.97 dB in M2). Published results use row-level random splits. | M2 §4, M3 §5 | Report both protocols side by side; never compare our grouped score with published random-split scores. |
| R7 | **Violated linear assumptions.** Linear residuals are non-normal (Shapiro-Wilk p ≈ 1e-10), heteroscedastic (Breusch-Pagan p ≈ 3e-19) and curved in log-frequency. | M3 §2b | Linear model used only as a reference score, no inference on its coefficients. |
| R8 | **Reproducibility depends on the environment.** Running M2 under another Python/library setup drew a different test set (309 vs 332 rows). | M2 PR #7 | Everyone runs with `requirements.txt` on Python 3.13; notebooks are re-run from scratch before submission. |
| R9 | **Redundant input.** δ* is a deterministic function of chord, angle and velocity. | M1 §3 | Feature importances involving δ* are interpreted with care (shared credit with angle). |
| R10 | **Unverified literature values.** Nadkarni et al. (2023) values were transcribed from a table image. | M3 §5 | Check against the PDF before quoting them in the report. |

## 3. Prioritized plan for Step 3 and the report

**Priority 1: required by the guidelines (Step 3), owner M4 (MOCHEL Antoine)**
1. **Limits of v0.1:** per-regime grouped out-of-fold errors of the AutoML winner (by angle band, chord, frequency) to locate where it fails.
2. **Advanced models from the course:** Extra Trees and gradient boosting (e.g. `HistGradientBoostingRegressor`), tuned with `GroupKFold(5)` only. Extra Trees and boosting are the best models reported by Nadkarni et al. (2023).
3. **Ensemble:** stacking or averaging of the best models, evaluated on the same folds.
4. **One model outside the course**, justified by a scientific paper (e.g. a neural network), compared with the baseline and v0.1 under the same protocol.
5. **Final evaluation:** a single run on the held-out configurations, RMSE/MAE with a configuration-level bootstrap interval, per-regime errors.

**Priority 2: improves the analysis**

6. Test the M2 options (`log_features`, `add_strouhal`) on the non-linear models, where they may help unlike for the linear model.
7. Report random-split and grouped scores side by side for the final model (R6).

**Priority 3: deliverables (whole team)**

8. Governance: Antoine's PROMPT_LOG and AI_AUDIT entries (needed to reach 4 entries and 1 per student); complete P2; fill reviewers in `CONTRIBUTIONS.md`.
9. Report in English, in LaTeX: data and method sections can start now from M1–M3; results after step 5.
10. Final archive `DUFOUR_PERRET-DU-CRAY_LUSTEAU_MOCHEL_DS_Project.zip` with the mandatory structure; all notebooks re-run from scratch first (R8).

---
*Drafted with AI assistance (Claude Code) from the executed notebooks; to be reviewed by the team.*

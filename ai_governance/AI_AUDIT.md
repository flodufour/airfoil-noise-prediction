# AI audit — "Catch & Correct"

At least 4 concrete flaws caught in AI output, **at least 1 per student**.
Claiming the AI made zero errors scores 0/5.

---

## A1 — Overstated physical claim about velocity in the EDA
- **Author:** DUFOUR Florian
- **Date:** 2026-12-08
- **Where:** `notebooks/01_eda.ipynb`, section 4 (Relationships, correlations and coverage)
- **What the AI produced:** in v1 the findings stated "At fixed other settings, higher velocity gives louder noise (the colours are layered)", based only on reading a scatter plot.
- **Why it is wrong (root cause):** a claim was generalised from a visual impression without a test. The scatter plot mixes all chords, angles and frequencies, so the colour layering cannot show a "fixed other settings" effect. The AI also stated it as a rule rather than a tendency.
- **How it was caught:** the constrained prompt (PROMPT_LOG P1 v2) required every claim to be backed by a printed output. The check holds chord, angle and frequency fixed and computes Spearman(velocity, level) per cell. The level increases with velocity in **73.6 %** of the 477 matched cells, not in all of them.
- **Fix applied:** new code cell computing the matched-cell check; the text now says velocity *tends* to raise the level and that its effect depends on the frequency band (a non-linear interaction). It also notes that δ* changes with velocity, so the effect is that of the tunnel speed as tested, not of U alone.
- **How we verified the fix:** I re-ran the notebook myself; the matched-cell check prints 477 cells and 73.6 % with the level increasing with velocity, consistent with the corrected text.

---

## A2 — Leakage check that compared group ids from two separate numberings
- **Author:** PERRET-DU-CRAY Louis-Marie
- **Date:** 2026-12-08
- **Where:** `notebooks/02_split_preprocessing.ipynb`, section 2 (held-out test set); docstrings of `src/preprocessing.py`
- **What the AI produced:** after the held-out split, the notebook checked for leakage with
  `g_train, g_test = config_groups(train), config_groups(test)` followed by `assert_no_group_overlap(g_train, g_test)`.
  The module docstring also stated that `config_groups(train_df)` "remains valid" after the split.
  The AI delivered the notebook without running it: the machine had no free disk space for the environment.
- **Why it is wrong (root cause):** `config_groups()` uses `groupby(...).ngroup()`, which numbers the configurations
  0..n-1 **inside the table it receives**. Called separately on `train` and on `test`, it produces two independent
  numberings: id 0 in train and id 0 in test are different configurations. The check therefore compared labels, not
  configurations. The split itself was correct, because the check inside `holdout_split()` used ids computed on the full table.
  The same error in the other direction could hide a real leak (two identical configurations with different ids).
- **How it was caught:** I ran the notebook and the assert failed with
  `AssertionError: 22 configuration(s) on both sides: [0, 1, 2, ...]`. This contradicted the check inside `holdout_split()`,
  which had passed. 22 is the number of configurations in the test set, so every test id also existed as a train id.
- **Fix applied (link to commit):** group ids are computed once on the full table and sliced:
  `g_train, g_test = groups.loc[train.index], groups.loc[test.index]`. The docstrings and the hand-over table now say
  never to call `config_groups()` on a subset.
  PR: https://github.com/flodufour/airfoil-noise-prediction/pull/6
- **How we verified the fix:** After re-running the notebook from scratch: the assert passes; train and test
  configurations add up to 106; all CV folds pass `assert_cv_grouped`.

---

## A3 — Selected-model diagnostics are not independent validation
- **Author:** LUSTEAU Adrien
- **Date:** 2026-12-08
- **Where:** `notebooks/03_baseline_models.ipynb`, section 4 (diagnostic plots)
- **What the AI produced:** the first draft described predictions from `cross_val_predict` on the selected
  pipeline as simply "out of fold", which could suggest a fresh, unbiased evaluation of the AutoML winner.
- **Why it is wrong (root cause):** `GridSearchCV` selected the hyperparameters using all training targets.
  Although `cross_val_predict` refits without each validation configuration, the choice of hyperparameters
  has already seen that configuration's target through model selection. This can make the diagnostic look better
  than a truly nested or held-out evaluation.
- **Fix applied:** the notebook now states this distinction explicitly, calls the plots diagnostics only,
  and reserves final performance claims for M4's untouched held-out test.
- **How we verified the fix:** the full notebook runs end to end; every selection call receives training rows
  and `groups=g_tr`, while the held-out output of `holdout_split` is discarded in M3. The wording was checked
  against the executed cells and printed scores.

---

## A4 — Inconsistent standard-deviation conventions in CV tables
- **Module owner:** MOCHEL Antoine
- **Date:** 2026-12-08
- **Observed issue:** the existing AI-generated `src/models.py` uses sample SD (`ddof=1`) in
  `summarize_cv`, but `automl_results` reports GridSearchCV's population SD (`ddof=0`) under the
  same `rmse_std_db` label. Combining the tables directly would mix two uncertainty conventions.
- **Evidence:** inspection of both functions, followed by the M4 rerun of M3's search. The same
  winning forest has a CV RMSE SD of approximately 0.424 dB with `ddof=0` and 0.474 dB with
  `ddof=1`. The mean and model ranking are unchanged; the reported variability differs.
- **Correction in M4:** recover individual winning-candidate scores with `search_fold_scores`,
  then summarise every model with `summarize_cv`. All displayed CV errors use sample SD and say so.
  M3's source and historical outputs are preserved.
- **Verification:** the assistant ran `test_fold_scores_use_sample_standard_deviation`, which
  checks the extracted scores against an independently calculated sample SD, and executed
  notebook 04 with the pinned dependencies. The issue was found during integration of the existing M3 output.

---

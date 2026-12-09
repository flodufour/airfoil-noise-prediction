# Airfoil Self-Noise Prediction

ESILV A4 — Machine Learning Project 2026 (N. Mellouli) · Majors CMI & LIA
Team: DUFOUR Florian, PERRET-DU-CRAY Louis-Marie, LUSTEAU Adrien, MOCHEL Antoine

**Question.** Can a regression model predict the scaled sound pressure level (dB) of a NACA 0012
airfoil from frequency, angle of attack, chord length, free-stream velocity and suction-side
displacement thickness? Dataset: UCI Airfoil Self-Noise (1,503 rows, 5 numeric inputs, 1 target).

## Repository layout

Mirrors the mandatory Moodle archive structure (`DUFOUR_PERRET-DU-CRAY_LUSTEAU_MOCHEL_DS_Project.zip`).

```
requirements.txt          pinned dependencies
data/raw/                 original UCI file (never modified)
src/                      reusable code (config, loading, preprocessing, models, evaluation)
notebooks/                numbered analysis notebooks (01_eda, 02_..., ...)
results/                  generated metrics/tables (git-ignored)
report/                   LaTeX source + Report_DUFOUR_PERRET-DU-CRAY_LUSTEAU_MOCHEL.pdf, figures/
ai_governance/            CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
docs/deliverables/        milestone documents (Step 1 spec, ...)
docs/instructions/        course PDFs (local only, git-ignored)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

Run notebooks from the repo root so `from src... import ...` works. All randomness uses `src.config.SEED`.

### Reproduce M4

Use **Python 3.13** with the pinned dependencies to reproduce M2's split (1,171 training rows,
332 test rows). Notebook 04 includes its executed tables and plots. To rerun it from a fresh kernel:

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python scripts/run_m4.py
```

The runner uses the active Python environment. It regenerates the executed notebook and
`results/m4/`: fold scores, search results, frozen protocol, test metrics, predictions,
configuration-bootstrap intervals and regime errors. Generated tables remain git-ignored.
See notebook 04 for model selection, the GPR paper and the limitations of the final comparison.

### Report and archive

```bash
python scripts/make_report_figures.py      # after notebook 04: leakage_cv, model_cv, test_results
# compile report/main.tex (Overleaf or MiKTeX/TeX Live), save as report/Report_DUFOUR_PERRET-DU-CRAY_LUSTEAU_MOCHEL.pdf
python scripts/build_zip.py                # DUFOUR_PERRET-DU-CRAY_LUSTEAU_MOCHEL_DS_Project.zip, refuses if a mandatory file is missing
```

## Roadmap

| Week | Milestone | Weight | Status |
|---|---|---|---|
| 1 | Project definition & dataset selection | 15% | Done (`docs/deliverables/Step1_...docx`) |
| 2 | Data preparation & baseline (EDA, split, mean-predictor + linear regression) | 25% | Done (notebooks 01–03, `docs/deliverables/Step2_protocol_risks_plan.md`) |
| 3 | Model development: AutoML v0.1, advanced models, ensembles, one out-of-course model + paper | 30% | Implemented (notebooks 03–04; grouped CV and held-out evaluation) |
| 4 | Final report (LaTeX, English) & oral defense | 30% | Report drafted (`report/main.tex`); PDF, zip and oral to do |

## Ground rules (from the governance policy)

- Fit **every** transformer (scaler, imputer, feature selector) on the training fold only — use sklearn `Pipeline`. Uncaught leakage caps the grade at 10/20.
- Split decision to make in week 2: rows sharing a physical configuration (chord, velocity, angle, thickness) differ only by frequency. A purely random split lets the model see the same configuration in train and test; consider a grouped split (`GroupKFold` on configuration) and compare both.
- Each student owns one module (`ai_governance/CONTRIBUTIONS.md`) and writes ≥1 entry in both `PROMPT_LOG.md` and `AI_AUDIT.md` (–2 pts individually otherwise).
- Log any substantial AI-generated code or prose in `PROMPT_LOG.md` (–4 pts if undisclosed).
- Report uncertainty (CV mean ± std, confidence intervals), errors in dB.

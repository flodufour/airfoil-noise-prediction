# AI audit — "Catch & Correct"

At least 4 concrete flaws caught in AI output, **at least 1 per student**.
Claiming the AI made zero errors scores 0/5.

---

## A1 — Overstated physical claim about velocity in the EDA
- **Author:** DUFOUR Florian
- **Date:** 2026-12-08
- **Where:** `notebooks/01_eda.ipynb`, section 6 (Relationships with the target)
- **What the AI produced:** in v1 the findings stated "At fixed other settings, higher velocity gives louder noise (the colours are layered)", based only on reading a scatter plot.
- **Why it is wrong (root cause):** a claim was generalised from a visual impression without a test. The scatter plot mixes all chords, angles and frequencies, so the colour layering cannot show a "fixed other settings" effect. The AI also stated it as a rule rather than a tendency.
- **How it was caught:** the constrained prompt (PROMPT_LOG P1 v2) required every claim to be backed by a printed output. The check holds chord, angle and frequency fixed and computes Spearman(velocity, level) per cell. The level increases with velocity in **73.6 %** of the 477 matched cells, not in all of them.
- **Fix applied:** new code cell computing the matched-cell check; the text now says velocity *tends* to raise the level and that its effect depends on the frequency band (a non-linear interaction). It also notes that δ* changes with velocity, so the effect is that of the tunnel speed as tested, not of U alone.
- **How we verified the fix:** I re-ran the notebook myself; the matched-cell check prints 477 cells and 73.6 % with the level increasing with velocity, consistent with the corrected text.

---

## A2 — <short title> (template)
- **Author:** 
- **Date:** 
- **Where:** (file / notebook cell / commit)
- **What the AI produced:**
- **Why it is wrong (root cause):**
- **Fix applied (link to commit):**
- **How we verified the fix:**

---

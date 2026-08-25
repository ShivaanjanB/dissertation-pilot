# Response to the inconsistency review

Working document for `u5734960_Full_Diss_Draft.docx`, answering the 25 items in
`inconsistency_log.md` (review dated 25 August 2026).

Each item is in one of four states:

| State | Meaning |
|---|---|
| **RESOLVED** | Settled here, from the draft's own text or from the code. Apply the edit. |
| **NOT AN ERROR** | The review misread the draft. Do not "fix" it — check the reasoning first. |
| **NEEDS A RUN** | Genuinely open, and the named script answers it when the data exists. |
| **EDITORIAL** | No fact in dispute; a wording decision. Suggested text given. |

---

## Read this before anything else: the two priority-1 items

The review puts **B1** and **B4** first, on the grounds that they could
propagate into the headline result. One of them is not an error, and the other
is not what the review thinks it is.

### B1 — NOT AN ERROR. The residual SD is attributed consistently.

The review reads the two statements as contradicting each other:

> Table 5.1 note: winsorisation "lowers the residual standard deviation from
> **7.71%** to 6.93%"
> §5.4: "the broader sample carries higher residual volatility (**7.71%** versus
> 5.27% monthly)"

and concludes that 7.71% is being claimed for two different samples. It is not.
Both sentences attribute 7.71% to the **same** sample — the current 187-firm
panel. §5.4's "the broader sample" *is* the main panel; the comparison figure
5.27% is the **pilot study's** residual SD, from before the universe was
expanded. `HANDOFF.md` records this directly: *"Residual SD 7.71% vs pilot
5.27%"*, and *"the broader universe is noisier (7.71% vs 5.27%), so the bound
tightened but did not collapse."*

So there is nothing to re-derive, and **the ±75 bp band is not at risk.** This
matters: the review calls B1 "blocking" and "the only flagged item that could
move the ±75 band". It cannot.

There *is* a real defect, but it is a much smaller one: §5.4 never tells the
reader what the 5.27% sample is. A reader meeting "7.71% versus 5.27%" cold has
no way to know the second figure is the pilot.

**Fix — §5.4, replace:**

> Expanding the universe fourfold narrows but does not eliminate the bound,
> because the broader sample carries higher residual volatility (7.71% versus
> 5.27% monthly).

**with:**

> Expanding the universe fourfold narrows but does not eliminate the bound,
> because the broader sample carries higher residual volatility than the pilot
> it replaced: 7.71% monthly across the 187-firm panel against 5.27% in the
> pilot. The gain in cross-sectional power is therefore partly offset by noisier
> returns, which is why the bound tightened without collapsing.

### B4 — NEEDS A RUN, and the review has the wrong suspect.

The review is right that 10.43 + 0.21 ≠ 10.80, and right that the cost model
itself checks out. But it concludes the **10.80% gross return** is the outlier.
More likely it is the **0.21 pp cost figure**.

The reason: costs are charged monthly and returns are annualised linearly, so
`gross − cost = net` holds **exactly**, with no rounding slack. Verified in
`27_bl_sensitivity.py` — the reconciliation residual is 0.0000%. What does *not*
hold exactly is the review's reconstruction of the cost from *average* turnover.
Turnover is not constant across months, and the first rebalance buys the whole
portfolio from cash at 100% turnover rather than the steady-state 5.1%.
Averaging turnover and then costing the average is not the same as costing each
month and averaging — and on synthetic data that gap is ~0.07 pp, the same order
as the 0.16 pp discrepancy in the draft.

**So: do not "recompute the gross benchmark return to ≈10.64%".** That would
replace a probably-correct number with a derived one. `27_bl_sensitivity.py` now
prints gross, realised cost, net and the residual for each strategy, plus the
turnover-implied cost for comparison. Quote the **realised** cost, not the
turnover-implied one.

---

## Resolved here

### B5 — RESOLVED. The announcement window is days 0 to +1.

The draft reports βA of +112.5 bps for "the announcement window" while Table 5.4
gives +117.8 for day 0. These are different windows, and the arithmetic
identifies which: Table 5.4's day 0 (+117.8) plus day +1 (−5.3) gives **+112.5**
exactly. The announcement window is **[0, +1]**.

`21_event_study.py` now estimates and prints that window explicitly, labelled
`Announcement window [0,+1]`.

**Fix — §5.5, replace** "predicting the announcement-window return at +112.5 bps"
**with** "predicting the two-day announcement window return, days 0 to +1, at
+112.5 basis points", and add a row for it to Table 5.4 so it is never an
unlabelled figure again.

### A4 — RESOLVED. The three period lengths, with mechanisms.

| Count | What it is | Why it differs |
|---|---|---|
| **55 months** | signal months, Jun 2021 – Dec 2025 | the panel period |
| **54 months** | event study, and the long-short | one month carries no qualifying observation; for the backtest, each month trades into the next, so the last signal month has no forward return to realise |
| **45 rebalances** | Black-Litterman | 55 − 1 (trades into the next month) − 9 (the 252-trading-day covariance burn-in leaves the first nine months with too few firms having a full year of daily returns) |

`30_reconcile_counts.py` derives all three from source and names the blocked
months. It reproduces 55 → 54 → 45 exactly on test data.

**Fix — §3.6, add:** "The first nine months are consumed by the 252-trading-day
covariance estimation window, and the final month has no subsequent month to
trade into, so the walk-forward evaluation runs over 45 rebalances."
**And at each 54-month mention, add:** "(the 55 signal months less the final
month, which has no realised forward return)".

### B13 — RESOLVED, and it is more consequential than the review says.

The regressors are **not** rescaled to unit variance. `12_reg_core.py` prints
`params × 10000` directly, and D enters as constructed, `(M_std − R_std)/2`.
So every coefficient is **per unit of D**, not per standard deviation *of* D.

The review guesses that `reg_inference_scaled.py` implies rescaling. It does
not — "scaled" there refers to the **scaled-up universe** (187 firms, up from
the pilot's 43). `HANDOFF.md`: *"Power boost — scaled to 187 firms."*

This matters because the two readings differ by a factor of SD(D) = 0.516:

| Quantity | per unit of D (as reported) | per SD of D |
|---|---|---|
| βD main specification | +11.4 bps | +5.9 bps |
| βD winsorised | +12.0 bps | +6.2 bps |
| Equivalence band | ±75 bps | ±38.7 bps |

Both are defensible; silence is not. **Recommended fix: keep every number as
reported and define the convention**, because relabelling would mean restating
every magnitude in the dissertation for no gain in accuracy.

**Fix — §3.4, add after the specification:** "Coefficients are reported per unit
of D and A. Because M and R are each standardised to unit variance within month,
a one-unit change in D corresponds to a one-standard-deviation divergence
between the two standardised views. D itself has a standard deviation of 0.52,
so a coefficient expressed per standard deviation of D would be 0.52 times the
figures reported here."

`19_descriptives.py` now prints this conversion, and verifies that SD(D) = 0.52
and SD(A) = 0.86 are exactly what ρ = 0.468 implies — which is a genuine
internal-consistency check and worth one sentence in §5.1.

---

## Contradictions to fix in the text

### A1 — The funnel ends at 5,288, not 5,433. **S1**

§4.2 currently calls 5,433 the event-study sample. It is an intermediate.

**Fix — §4.2, replace the final sentence with:** "Two conditions then apply
independently: 6,680 (86.7%) returned a valid machine score, and 6,262 fall
inside the June 2021 to December 2025 analysis window. Of the 5,433 meeting both,
5,384 match to a trading day, 5,314 have a complete pre-event window, and 5,288
have every event window populated. That balanced sample of 5,288 is the
event-study sample used in Section 5.5 and Appendix E."

### A2 — The abstract's 6,262 is not an estimation sample. **S1**

**Fix — abstract, replace** "on 6,262 Regulatory News Service disclosures from
187 large-capitalisation UK firms" **with** "on 7,706 Regulatory News Service
disclosures from 187 large-capitalisation UK firms, aggregated to a panel of
4,017 firm-months".

That leads with the scored corpus and names the estimation object, so both
figures a marker looks for are in the first sentence.

### A6 — 341 vs 282, and the ten firms. **S1 — the most exposed item**

Every pilot statistic (r = 0.847, 91.5% sign agreement, 15.0% variance
reduction, +0.512 vs +0.374) is computed on **282**, not 341. And the ten-firm
coverage appears only in Appendix I, where it undercuts a main-text claim.

**Fix — §3.3, replace** "Re-scoring 341 disclosures with a matched tone prompt"
**with** "Re-scoring 341 disclosures from ten firms with a matched tone prompt,
of which 282 were valid under both prompts".

Then use 282 at every point where a pilot statistic is quoted (§3.3, §6.5, §6.6,
Table 6.1), and keep 341 only in the phrase "341 rescored, 282 valid under both
prompts".

The review is right that this is the most exposed point in the draft. There is
now a stronger answer than a wording fix: `28_score_machine_tone.py` runs the
matched prompt over the **whole corpus** for about $29, which removes the
ten-firm limitation rather than disclosing it.

### B2 — One CI, three values. **S1**

| Location | Winsorised βD CI |
|---|---|
| Table 5.1, §6.1 | [−46.5, +70.4] |
| Table 5.2 row 2 | [−46.6, +70.5] |
| `HANDOFF.md`, `12_reg_core.py` | [−44.9, +68.9] |

The review found two; there is a **third**, in the code package's own recorded
expectations, and it differs by ~1.6 bps — more than rounding. Whichever
`12_reg_core.py` prints on a real run is the answer. `12_reg_core.py` now flags
all three in its docstring rather than asserting one.

**Do not** simply propagate the draft's value on the assumption that the draft
is right. It may have been written from an earlier run.

### B3 — Nominate one headline. **S1**

**Recommendation: +11.4 bps (raw) is the headline everywhere.** It is the main
specification; winsorisation is a reported sensitivity, and Table 5.1 already
presents it that way. Change the abstract ("12 basis points" → "11 basis
points"), §6.1, §5.8 and Chapter 7 to +11.4, and label +12.0 as the winsorised
check wherever it appears.

The alternative — winsorised as headline — is equally defensible but requires
changing more places and demoting the specification the methodology chapter
builds.

### B10 — The ±75 caveat must travel upward. **S1 (claim-strength)**

Appendix F says the power simulation assumes independent errors, likely
overstates power, and that the true MDE may exceed 75 bps. The abstract, §1.3,
§5.4, §5.8, §6.5 and Chapter 7 all state ±75 without qualification.

**Correction to an earlier version of this file.** The qualification attaches to
the **power simulation**, not to the equivalence bound, and the distinction is
the whole point. Appendix F says so explicitly: *"The equivalence result is
therefore the more conservative statement, because it is based directly on the
estimated sampling uncertainty rather than the simulation."* The ±75 band comes
from TOST on month-clustered standard errors, which already allow arbitrary
within-month cross-sectional correlation. The simulation is what assumes
independent errors, and it only corroborates the band.

Writing "±75 is a floor because the power simulation assumes independent errors"
therefore transfers a weakness from the weaker instrument to the stronger one,
and gives away a result the appendix defends.

**Fix — §5.4, at first use, replace** "±75 bps is the tightest band the panel
supports and matches the minimum detectable effect at 80% power" **with:**

> ±75 basis points is the tightest band the panel supports, and the simulation
> places the minimum detectable effect at approximately the same magnitude
> (power 0.79). Because that simulation assumes independent errors while monthly
> returns are cross-sectionally correlated, it likely overstates power, so the
> true minimum detectable effect may be larger. The equivalence bound does not
> depend on the simulation: month-clustered standard errors already accommodate
> within-month correlation, which is why Appendix F treats the equivalence
> result as the more conservative of the two.

**In the abstract**, the same discipline applies. The claim to qualify is the
MDE, not the exclusion. If space is tight, qualify nothing in the abstract and
carry it in §5.4 — an unqualified exclusion band that the appendix defends is
safer than a qualified one that misnames its own weakness.

The review's judgement here is right and worth acting on: volunteering this
converts a viva vulnerability into evidence of statistical care.

*Also:* §5.4 says ±75 "matches the minimum detectable effect at 80% power";
Appendix F reports 0.79. Say "approximately 80%", or say 0.79.

### B8 — Carry §5.4's conditional into Table 6.1. **S3**

§5.4 correctly hedges ("*If* the divergence regressor carries error of that
order"); Table 6.1 states it flatly. The hedge is load-bearing: the 0.859
reliability is estimated on **R**, the only view with two independent readings,
and applied to **D**.

**Fix — Table 6.1, replace** "reliability 0.859 → band widens to ±87 bps"
**with** "reliability 0.859 (estimated on the comparison view) → band widens to
about ±87 bps if divergence carries similar measurement error".

`24_reliability.py` prints this assumption in its output and prices the fix: a
second temperature-zero draw of the machine view would replace the assumption
with a measurement.

---

## One sentence each

| Item | Fix |
|---|---|
| **A3** firms 187 vs 186 | Add to the Appendix E note: "One firm contributes no announcement with a complete event window and therefore does not appear in the balanced sample." `30_reconcile_counts.py` names it. |
| **A5** orphan 6,634 | `30_reconcile_counts.py` prints every candidate population and flags any within 1% of 6,634. State whichever matches; if none does, restate the timestamp check on 5,288. |
| **A7** category denominators | Appendix D: "of the 7,706 scored disclosures". Appendix E: "of the 5,288 in the balanced event sample". `30_reconcile_counts.py` prints both. |
| **B6** Table 5.6 p-value ordering | Not a transposition — the paired t-statistic is mean shortfall over its standard error, so tracking error can move the p-value against the return. `27_bl_sensitivity.py` now reports shortfall and tracking error alongside; add the tracking-error column to Table 5.6. |
| **B7** 0.468 coincidence | `23_matched_prompt_pilot.py` and `29_tone_view_analysis.py` both print SD(D_matched) from source. Almost certainly coincidence — SD(D) and ρ are related through SD(D) = √((1−ρ)/2), so values in this range are not independent — but verify. |
| **B9** "same threshold" clause | No referent exists in §5.6. **Delete the clause.** Nothing else in the sentence depends on it. |
| **B11** 150 replications | Raised to 1,000 in `14_reg_equivalence_power.py`, which cuts Monte Carlo error from ~3.3 pp to ~1.3 pp. Re-run and update Appendix F. |
| **B12** few-clusters at 45 | Add to §5.7.2 where the paired t-test first appears: "Appendix H reports the same comparison under Newey–West and moving-block bootstrap inference, which do not rely on the paired test's independence assumption." |
| **B14** Table 5.0 range | `19_descriptives.py` now reports Min and Max. Add both columns. |
| **B15** interaction vs split | Add: "The interaction is estimated in a pooled model with common controls and fixed effects, so it need not equal the difference between separately estimated split-sample coefficients." |
| **B16** 197 firms / July 2026 | Add to §4.3: "Daily data covers 197 securities to July 2026 because the capitalisation-weighted market return is computed over the full matched universe, not only the firms entering the panel, and the extract post-dates the analysis window." Confirm the 197 figure with `30_reconcile_counts.py` before asserting the reason. |
| **B17** recall interval | `26_filter_audit.py` now reports a stratified bootstrap 95% CI for recall. Report it — giving precision an interval while recall goes bare inverts which estimate is weaker. |
| **B18** 300 vs 296 | "a stratified audit of 300 announcements, of which 296 were classified after excluding four unsure cases". `26_filter_audit.py` reports both counts. |

---

## What the code now answers by itself

| Script | Items it settles on a real run |
|---|---|
| `30_reconcile_counts.py` *(new)* | A1, A3, A4, A5, A7 |
| `19_descriptives.py` | B13, B14 |
| `21_event_study.py` | B5, and the A1 funnel |
| `26_filter_audit.py` | B17, B18 |
| `27_bl_sensitivity.py` | B4, B6 |
| `14_reg_equivalence_power.py` | B11 |
| `12_reg_core.py` | B2 (flags all three values) |
| `24_reliability.py` | B8 |
| `28`/`29` | A6, by removing the ten-firm limitation |

Run `python scripts\30_reconcile_counts.py` first once the data exists. It is
the cheapest script here and it closes five items at once.

---

## Assessment of the nine proposed rewrites

Reviewed separately. Five are sound and can be pasted in; four introduce a new
problem while fixing an old one. Details in the response accompanying this file;
the substantive findings are:

| Rewrite | Verdict |
|---|---|
| 1 Abstract | Adopt the 7,706 and +11.4 changes. **Reword the power caveat** — as drafted it misattributes the simulation's weakness to the equivalence bound (see B10 above). |
| 2 §4.2 | Adopt. **Add** a clause explaining 186 against the panel's 187, or §4.2 contradicts §4.1 two paragraphs apart. |
| 3 §5.4 | **Do not adopt as drafted.** It deletes the 7.71/5.27 comparison to fix a contradiction that does not exist, and downgrades "narrows but does not eliminate" to "narrows only marginally", which understates a result the supervisor asked for. |
| 4 §5.5 | Adopt. The window is [0, +1] and the arithmetic confirms it. |
| 5 §5.2 | Adopt unchanged. The cleanest of the nine. |
| 6 §5.7.2 | Adopt the Appendix H p-values. **Do not adopt 10.64%** — see B4 above. |
| 7 §5.8 | Adopt unchanged. |
| 8 §3.3 | Adopt. |
| 9 Chapter 7 | Adopt the units fix, but it **entrenches a deeper error**: the 7.00%/1.34 figures are the equal-weight long-short over 54 months, while −0.85%/−0.04 is the Black-Litterman tilt over 45 rebalances. Two different portfolios, presented as one before and after costs. |

## Two places to disagree with the review

The review is careful and mostly right — its arithmetic checks in §3 are
correct and worth trusting. But it is a document to argue with, not to apply:

1. **B1 is not a contradiction**, and acting on it as drafted would mean
   re-deriving a number that is already right, on the belief that the headline
   band is at risk when it is not.
2. **B4 names the wrong suspect.** Its own verification shows the cost model is
   sound, then concludes the gross return is wrong. The likelier reading is that
   the 0.21 pp figure is a turnover-implied approximation rather than the
   realised cost.

Neither undermines the review. Both are the kind of thing worth checking before
editing a number in a dissertation.

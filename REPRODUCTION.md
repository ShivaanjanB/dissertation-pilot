# REPRODUCTION — how to validate this dissertation

MSc Financial Technology, Warwick Business School — u5734960
*Do Large Language Models Read Corporate Disclosures Differently?*

This file exists so that a reader can check any number in the dissertation
against the code that produced it, without reading the code first.

---

## 1. What is in this package, and what is not

**Included:** every script, the frozen prompts and filters, the decision log,
the dissertation draft, and the hand-verified identifier spine.

**Not included:** the data. A laptop hardware failure and factory reset
destroyed the working directory, so the cached HTML, the scored JSONL archives
and all derived panels have to be regenerated. They are also, in the licensed
cases, not redistributable: Datastream and Jensen, Kelly and Pedersen (2023)
data cannot be shared, which is why replication starts from cached intermediates
rather than raw vendor files.

Regenerating everything costs roughly **12 hours of mostly unattended runtime
and about US$30** of OpenAI usage. `MISSING.md` prices each artefact
individually. Nothing is lost that money and time cannot restore, and every
*number* is recorded in `HANDOFF.md` and in the draft itself.

**Honest caveat on exact reproduction.** The scrape re-runs today. Investegate
may have added announcements since the original collection and may have changed
its page structure. Restricting to the June 2021 – December 2025 analysis window
should reproduce the corpus closely, but counts may differ by a handful of
announcements. GPT-4o at temperature zero on a frozen snapshot should reproduce
scores near-exactly. Where a number moves slightly, that is why — and it is
precisely the measurement error Section 5.4 discusses rather than a defect.

---

## 2. Fastest path to a meaningful check

If you want to verify the central claim without rebuilding the corpus, the
cheapest sufficient path is:

1. Obtain `machine_scores.jsonl` and `baseline_scores.jsonl` (the two scored
   archives) — these are the only artefacts that cost money.
2. Run steps 08–11 to pull returns and build the panels (WRDS, minutes, free).
3. Run `python scripts\18_show_all_results.py`.

That reproduces the core regression, the equivalence bound and the βA
decomposition live from the saved panel in seconds. Steps 19–27 then extend it
to the full set of tables and appendices.

---

## 3. Every result and the script that produces it

### Chapter 4 — Data

| Claim | Value | Script |
|---|---|---|
| Candidate universe → tickered | 204 → 202 | `01_resolve_tickers.py` |
| Raw announcement index | 200,884 | `02_scrape_index.py` |
| After the frozen title filter | 7,710 (3.8%) | `03_filter_relevance.py` |
| Full text retrieved | 7,706 | `04_fetch_fulltext.py` |
| Valid machine scores | 6,680 (86.7%) | `06_score_machine.py` |
| Filter precision / recall | 77% (CI 70–83%) / ~50% | `26_filter_audit.py` |
| Firms with scoreable announcements → panel | 190 → 187 | `10_build_panel.py` |
| Daily returns | 237,749 firm-days, 197 firms | `09_pull_daily.py` |
| Analysis panel | 4,017 firm-months, 187 firms, 55 months | `10_build_panel.py` |
| Complete cases for regression | 3,928 | `19_descriptives.py` |
| corr(M, R) | 0.468 | `10_build_panel.py`, `19_descriptives.py` |
| FinBERT truncation | 78.6% exceed 512 tokens; ~68% read | `22_finbert_chunked.py` |

### Chapter 5 — Results

| Output | Value to expect | Script |
|---|---|---|
| **Table 5.0** descriptive statistics | D sd 0.52, A sd 0.86, returns sd 9.93% | `19_descriptives.py` |
| **Table 5.1** core regression | βD +11.4 (p 0.742) raw; +12.0 (p 0.689) winsorised; βA −30.1 / −31.5; b/m +125.2 (p<0.001) | `12_reg_core.py` |
| **Table 5.2** fourteen specifications | βD from −58.5 to +46.1; every CI contains zero | `20_robustness_table.py` |
| **Figure 5.1** forest plot | no interval excludes zero | `20_robustness_table.py` |
| **Table 5.3** three inference methods | βD 0.742 / 0.751 / 0.625; βA 0.066 / 0.070 / 0.045 | `13_reg_inference.py` |
| Dependence robustness | firm-clustered 0.699, two-way 0.733 | `20_robustness_table.py` |
| **Section 5.3** contamination splits | D×post +61.8 (p 0.303); snapshot split p 0.161 | `25_contamination_split.py` |
| **Section 5.4** equivalence | TOST concludes at ±75 bps (p 0.033 / 0.017) | `14_reg_equivalence_power.py` |
| **Appendix F** power | 0.17 at 25, 0.43 at 50, 0.79 at 75 bps | `14_reg_equivalence_power.py` |
| **Section 5.4** measurement error | reliability 0.859 → ±87 bps adjusted band | `24_reliability.py` |
| **Table 5.4** event windows | day 0 βD +181.5 (p<0.001), zero thereafter | `21_event_study.py` |
| **Figure 5.2** event-time coefficients | one significant post-day of twenty | `21_event_study.py` |
| **Appendix E** sensitivities | run-up control +181.9; market model +191.2; past-only +177.4; permutation 0.001 / 0.451 | `21_event_study.py` |
| **Section 5.6** decomposition | between +71.0 (p 0.080), within −44.5 (p 0.018); jackknife [−36.1, −25.8] | `15_betaA_decomposition.py` |
| **Section 5.7.1** gross long-short | cross-sectional +6.58% (p 0.060); within-firm +7.00%, Sharpe 1.34 (p 0.006) | `16_backtest_reversal.py` |
| **Table 5.5** Black-Litterman, net | divergence +0.42% (p 0.007); no-view = capweight | `17_black_litterman.py` |
| **Table 5.6** calibration grid | no setting beats the benchmark | `27_bl_sensitivity.py` |
| **Appendix H** portfolio inference | Ljung-Box p 0.644; Newey-West p 0.0005 / <0.0001 | `27_bl_sensitivity.py` |
| **Appendix G** chunked FinBERT | βD +5.0 (p 0.872); corr 0.888 with truncated | `22_finbert_chunked.py` |
| **Appendix I** matched prompt | corr 0.847; matching removes 15.0% of variance in D; proxy βD +14.3 (p 0.604) | `23_matched_prompt_pilot.py` |
| **Appendix I** at full corpus scale (extension) | removes the 341-disclosure limitation | `28_score_machine_tone.py`, `29_tone_view_analysis.py` |
| **Appendix B** filter audit | precision 77%, recall ~50% | `26_filter_audit.py` |
| **Appendix C** decision log | the abort of the retail-sentiment leg | `docs/decision_log.md` |

Every script writes a machine-readable copy of its table to `outputs/tables/`
and its figures to `outputs/figures/`, so a reproduction can be diffed against
the values above rather than read off a screen.

---

## 4. Verification built into the scripts

Scripts 19–27 print a `[PASS]` or `[CHECK]` line for each headline number,
comparing what they computed against what the draft reports, with an explicit
tolerance. `[CHECK]` is not automatically a failure — see the caveat in §1 —
but it marks a number that needs explaining rather than accepting.

Four structural checks matter more than any single coefficient, and each is
built into the code because getting one wrong silently produces plausible
nonsense:

1. **Timestamp parsing.** RNS timestamps mix `T` and space separators. Without
   `format="mixed"` pandas returns silent `NaT` and the firm-month join
   collapses. `10_build_panel.py` prints the `NaT` count; it must be ~0.
2. **Returns coverage.** The returns panel must span the whole universe, not a
   subset. `10_build_panel.py` prints `View firms MISSING returns`; it must be
   empty.
3. **Black-Litterman universe.** BL must hold the full universe (~181 assets)
   and tilt only signalled firms (~73 views). Around 22 assets per month means
   the analysis panel is being used instead of `bt_panel_full.parquet`.
4. **Optimiser identity.** With no views the posterior equals the prior, so
   no-view BL must equal the capitalisation benchmark to numerical tolerance
   (<1.5×10⁻¹⁵). If it does not, the optimiser is wrong and nothing downstream
   is interpretable.

Two positive controls establish that the pipeline can detect a real effect, so
that the divergence null carries evidential weight rather than merely reflecting
a dead pipeline: **book-to-market** is strongly significant in the core panel,
and the **common component** predicts a robust within-firm reversal.

---

## 5. What is frozen, and when it was frozen

Fixed before confirmatory estimation, as recorded in `docs/decision_log.md`:
the relevance filter, the scoring prompt (`machine_v1`), the model snapshot
(`gpt-4o-2024-08-06`), the aggregation rule (median to firm-month, standardised
within month), the empirical specification, the equivalence bounds and the
inference procedures.

Model artefacts are version-pinned rather than referenced as moving endpoints:
GPT-4o at `gpt-4o-2024-08-06`, temperature 0; FinBERT at `ProsusAI/finbert`
revision `4556d13015211d73dccd3fdd39d39232506f3e43`.

Scores are stored in append-only JSONL keyed by announcement identifier and the
SHA-256 hash of the input text, which prevents both duplicate API charges and
silent rescoring of an altered document.

---

## 6. Limitations a reader should hold the work to

These are stated in the dissertation and repeated here so they are not
discovered by surprise:

- **Recall near 50%.** The frozen filter misses roughly half of materially
  relevant announcements, with the shortfall in the whitelist. This reduces
  power, and would bias the estimand if the missing disclosures were
  concentrated where the two models disagree — which a title-based audit cannot
  establish either way.
- **Universe membership is fixed ex post.** A firm enters if it was ever large
  or mega cap in the window. All *variables* remain point-in-time, and the
  point-in-time eligibility restriction leaves βD at +9.6 bps (p = 0.777).
- **55 clusters.** Just above the range where cluster-robust inference becomes
  unreliable, which is why three inference methods are reported rather than one.
- **Power simulation assumes independent errors** while real monthly returns
  are cross-sectionally correlated, so the simulation likely overstates power
  and the true MDE may exceed 75 bps. The equivalence result is the more
  conservative statement.
- **The measurement-error adjustment is an assumption, not a measurement.**
  Reliability is estimated on the comparison view, the only view with two
  independent readings, and applied to the divergence regressor. A repeated-draw
  reliability estimate for the machine view would replace the assumption with a
  measurement, for about US$30.
- **The matched-prompt pilot covers 341 of 7,706 disclosures** because the full
  rescore was not funded. The full-corpus rationale proxy is a proxy. Scripts 28
  and 29 remove this limitation if the rescore is run; they do not remove the
  construct caveat, since a prompted tone score and FinBERT's own tone construct
  still differ in scale, output format and training.
- **Investegate coverage was not independently verified** against the official
  Regulatory News Service, so source-level completeness is assumed.
- **The portfolio test bounds a required effect size**, rather than testing the
  signal independently: at 160% monthly turnover, an implementation like this
  costs 674 bps a year, roughly an order of magnitude above the excluded band.

---

## 7. Provenance of the code in this package

Scripts `01`–`18` are the working pipeline. Scripts `19`–`27`, `_common.py` and
`bl_engine.py` were rewritten from the methods descriptions in the dissertation
after the original files were destroyed; they reproduce analyses the draft
already reports rather than introducing new ones. Where the draft does not
specify an implementation detail, the script says so in its docstring and names
the choice made — the market-model estimation window in `21_event_study.py` and
the pilot-subset selection rule in `23_matched_prompt_pilot.py` are the two
places this arises.

Appendix J of the draft names the original filenames. The mapping to this
package is: `build_panel_universe.py` → `10`; `robustness_summary.py` → `20`;
`reg_inference_scaled.py` → `13`; `reviewer_event_final.py` and
`figure_eventtime.py` → `21`; `black_litterman.py` and `bl_inference.py` → `17`
and `27`; `filter_audit_score.py` → `26`; `finbert_chunked_full.py` and
`token_share.py` → `22`; `matched_prompt_pilot.py` and `rationale_analysis.py`
→ `23`.

The git history did not survive the reset, so there is no commit-level record of
when each analysis was written. The dated `docs/decision_log.md` is the
surviving contemporaneous record.

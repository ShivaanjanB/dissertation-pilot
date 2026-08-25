# HANDOFF — MSc FinTech Dissertation (Rishi, u5734960)

**Purpose.** This file is the complete project memory in one place, written after
a factory reset destroyed the working directory. It connects every recovered
script to the section of your dissertation draft it supports, records every
number, and states plainly what could not be recovered.

**What survived the reset:** `u5734960_Full_Diss_Draft.docx` (your written
dissertation — the single most valuable artefact) plus this rebuilt pipeline.
**What did not:** all data artefacts, the git history, and the scripts written
independently of the recovered pipeline. The data must be regenerated
(`MISSING.md` prices each item); the lost scripts have since been rewritten from
the draft as scripts 19–27.

---

## 1. The project in one paragraph

The study tests whether the signed divergence between two scoring pipelines
applied to the *same* UK regulatory disclosure — a frozen, issuer-masked GPT-4o
snapshot prompted for one-month return implication, and FinBERT scoring
contemporaneous tone — predicts next-month excess returns among large-cap UK
equities, and whether any signal survives portfolio implementation. It does not.
The estimated effect is +12 bps/SD; effects above roughly ±75 bps are excluded;
an announcement-level test shows divergence tracks the announcement-day return
but nothing after it. The *average* of the two readings does predict a 45 bps
within-firm reversal, which serves as a positive control on the pipeline, but it
vanishes net of trading costs.

**The one-line version:** the LLM and the conventional model agree on genuine
sentiment; their disagreement is noise.

---

## 2. Design decisions and why (maps to Ch. 3–4 and Appendix C)

| Decision | Reason | Draft section |
|---|---|---|
| Dropped LLM-vs-retail-sentiment, adopted disclosure-conditioned design | No lawful, timestamped, directional retail series existed for the window | 3.2, App. C |
| JKP large/mega-cap UK screen instead of FTSE 100 membership | Point-in-time FTSE constituents unavailable in WRDS (the FTSE libraries are US Russell samples; Compustat's `g_idxcst_his` has no FTSE 100). Screen includes delisted firms → mitigates survivorship bias | 4.1 |
| Tickers via Datastream `wrds_ds_names` (ISIN → Header Ticker) | Compustat has no LSE tickers; Investegate rejects ISINs; LSE master is paid. Datastream's Header Ticker *is* the TIDM, dots included (BP., NG., BA.) | 4.1, App. D |
| Investegate as the disclosure source | Public LSE RNS aggregator, per-company paginated pages, stable structure, cacheable | 4.2, App. B |
| Strip auto-generated AI summary blocks before extraction | Never score one model's summary with another model | 4.2 |
| `.news-window` fallback selector in the fetcher | Without it some issuers (e.g. Shell) silently returned **0%** coverage — a corpus-biasing bug caught in the pilot | 4.2 |
| Frozen title filter, set before returns were examined | Prevents specification search; audited at 77% precision / ~50% recall | 4.2, App. B |
| `BARC` excluded | Pure investment-bank structured-product filings dominate the feed | 4.2 |
| Issuer masking + frozen snapshot, temperature 0 | Guards against contamination (Glasserman & Lin, 2023) | 3.3 |
| Median aggregation to firm-month, standardised within month | Makes D and A orthogonal by construction (sample corr 0.000) | 3.3 |
| Winsorise returns at 1%/99% as a reported sensitivity | 80 of 3,928 obs; residual SD 7.71% → 6.93%. Always reported **alongside** raw | 3.4, 5.2 |
| Three inference methods, not one | 55 clusters sits just above the 30–50 danger zone (Cameron & Miller, 2015) | 3.5 |
| TOST equivalence + simulation power | So non-rejection carries evidential weight (Lakens, 2017) | 3.5, 5.4, App. F |
| BL holds full universe, tilts only signalled firms | Assets without views stay at equilibrium — the defining BL feature. Restricting the portfolio to signalled firms collapses it to ~22 assets and is wrong | 3.6, App. H |

---

## 3. Script → draft section map

Run scripts in numeric order. Every script prints its expected output so you can
verify reproduction.

| Script | Produces | Supports |
|---|---|---|
| `01_resolve_tickers.py` | `universe_final.csv` (202 firms) | 4.1, App. D |
| `02_scrape_index.py` | `rns_index_universe.parquet` (200,884) | 4.2, App. B |
| `03_filter_relevance.py` | `..._kept.parquet` (7,710 = 3.8%) | 4.2, App. B |
| `04_fetch_fulltext.py` | `rns_fulltext_universe.parquet` (7,706) | 4.2 |
| `05_add_category.py` | adds `category` column | 4.2 |
| `06_score_machine.py` | `machine_scores.jsonl` (M) | 3.3, App. A |
| `07_score_baseline.py` | `baseline_scores.jsonl` (R) | 3.3 |
| `08_pull_returns.py` | `returns_panel_universe.parquet` | 4.3 |
| `09_pull_daily.py` | `daily_returns.parquet` (237,749) | 4.3, App. H |
| `10_build_panel.py` | `analysis_panel_universe.parquet` (4,017) | 4.3, 5.1 |
| `11_build_bt_panel.py` | `bt_panel_full.parquet` (10,345) | 3.6, App. H |
| `12_reg_core.py` | Table 5.1 | 5.2 |
| `13_reg_inference.py` | Table 5.3 | 5.3 |
| `14_reg_equivalence_power.py` | equivalence + MDE | 5.4, App. F |
| `15_betaA_decomposition.py` | within/between + jackknife | 5.6 |
| `16_backtest_reversal.py` | gross long-short | 5.7.1 |
| `17_black_litterman.py` | Table 5.5 | 5.7.2, App. H |
| `18_show_all_results.py` | everything, one screen | writing companion |
| `19_descriptives.py` | Table 5.0 | 5.1 |
| `20_robustness_table.py` | Table 5.2, Figure 5.1 | 5.2 |
| `21_event_study.py` | Table 5.4, Figure 5.2 | 5.5, App. E |
| `22_finbert_chunked.py` | chunked comparison view, truncation shares | 3.3, App. G |
| `23_matched_prompt_pilot.py` | tone rescore + rationale proxy | 3.3, App. I |
| `24_reliability.py` | reliability and the adjusted band | 5.4 |
| `25_contamination_split.py` | cutoff and snapshot splits | 5.3 |
| `26_filter_audit.py` | precision/recall audit | 4.2, App. B |
| `27_bl_sensitivity.py` | Table 5.6, portfolio inference | 5.7.2, App. H |
| `28_score_machine_tone.py` | full-corpus tone view (**~$29**) | App. I extension |
| `29_tone_view_analysis.py` | Appendix I at full corpus scale | App. I extension |

Scripts 19–27 were rewritten after the reset from the methods descriptions in
the draft; 01–18 are the original working pipeline. Ordering: 22 must run before
the chunked row of 20 and before 24. `run_all.ps1` sequences everything and logs
each run to `outputs/logs/`. `REPRODUCTION.md` maps every table and figure to
its script for an examiner.

---

## 4. Every number, for verification

**Corpus and panel.** 204 candidates → 202 tickered → 190 with scoreable
announcements → **187 in the panel**. Index 200,884 → filter 7,710 (3.8%) →
full text 7,706 → valid machine score 6,680 (86.7%) → **6,262 in-window
disclosures**; 5,433 meet both conditions (event study); 5,288 in-window
announcements used in Table 5.4. Panel **4,017 firm-months, 187 firms, 55
months**; regressions on **3,928** complete cases (b/m, momentum, vol missing
for 41/45/25). corr(M,R) = **0.468**. Daily 237,749 firm-days, 197 firms.
FinBERT truncation: 78.6% of disclosures exceed 512 tokens; FinBERT reads ~68%
of the average disclosure.

**Core regression (Table 5.1).** Raw: βD **+11.4** bps/SD, p=0.742,
CI[−56.5,+79.4]; βA **−30.1**, p=0.066. Winsorised: βD **+12.0**, p=0.689,
CI[−44.9,+68.9]; βA **−31.5**, p=0.026, CI[−59.2,−3.8]. Book-to-market strongly
positive (internal validity check). Within R² = 0.012.

**Robustness (Table 5.2).** Fourteen specifications; βD ranges **−58.5 to
+46.1** bps and changes sign; **every** CI contains zero. Untruncated chunked
FinBERT: βD +5.0 (p=0.872). All-disclosures (no validity screen): +14.9
(p=0.653). Firm-month eligibility screen: +9.6 (p=0.777). Quintile sort on D:
+0.93 pp/month, non-monotonic, p=0.065 unclustered.

**Inference (Table 5.3).** βD 0.742 / 0.751 / 0.625 (clustered / bootstrap /
permutation). βA 0.066 / 0.070 / **0.045**. Dependence robustness: firm-clustered
0.699, two-way 0.733. Cutoff split (1 Oct 2023): divergence interaction +61.8
(p=0.303) — no structural break; βA weakens −48.6 → −31.6 (p=0.059 raw, 0.023
winsorised). Snapshot split (6 Aug 2024): p=0.161.

**Equivalence and power (5.4, App. F).** TOST concludes at **±75 bps** (p=0.033
raw, 0.017 winsorised); inconclusive at ±50 (0.133/0.101) and ±60 (0.081/0.054).
Winsorised 90% CI **[−37.1, +61.0]**. MDE ≈ **75 bps** at 80% power (power 0.17
at 25, 0.43 at 50, 0.79 at 75, 0.97 at 100). Residual SD 7.71% vs pilot 5.27%.
Reliability 0.859 → measurement-error-adjusted band ≈ **±87 bps**.

**Announcement level (5.5, Table 5.4, App. E).** 5,288 announcements. A predicts
announcement-window return **+112.5** bps (p<0.001) — alignment check. D
significant **only on day 0**: **+181.5** bps (p<0.001), zero thereafter.
Placebo days −20 to −2: +99.5 (p=0.001); controlling for run-up leaves day 0 at
+181.9. Market model: day 0 **+191.2**; pre-announcement falls to +36.4
(p=0.186). Past-only standardisation: +177.4. Permutation: day 0 p=0.001, days
+2..+20 p=0.451.

**Common component (5.6).** Raw quintile sort **flat**: Q1−Q5 = −0.003 pp
(p=0.995). Decomposition: between-firm **+71.0** (p=0.080), within-firm
**−44.5** (p=0.018). Jackknife: **[−36.1, −25.8]**, sd 2.0, never flips.

**Gross long-short (5.7.1).** Cross-sectional +6.58%/yr, Sharpe 0.90, p=0.060.
Within-firm **+7.00%/yr, Sharpe 1.34, p=0.006**. Tercile extremes +4.94%,
p=0.104 (diffuse).

**Black-Litterman (5.7.2, Table 5.5).** 45 rebalances, 181 assets, 73 views.
divergence_BL +0.42% (0.02, p=0.007); machine_BL +0.40% (0.02, p=0.010);
comparison_BL −0.58% (−0.03, p=0.008); noview_BL **+10.43% (0.69)** = capweight
(differ by <1.5e−15, no test reported); within_reversal −0.85% (−0.04, p=0.010).
Turnover 160.3%/mth vs 5.1% → 6.74 vs 0.21 pp/yr costs. **Gross** tilt 7.18% vs
10.80%, gap insignificant (p=0.319) — so the signal adds nothing gross, and
turnover converts that into significant net underperformance.

---

## 5. Traps that cost real time — do not repeat

1. **Mixed timestamp formats.** RNS timestamps mix `T` and space separators.
   Without `pd.to_datetime(..., format="mixed")` you get silent `NaT` and the
   join collapses (once to 914 rows, looking plausible). `10_build_panel.py`
   prints the NaT count — check it is ~0.
2. **Returns panel must cover the whole universe.** An early join used a
   43-firm returns file against 190 firms of signal and silently dropped 147
   firms. The script prints `View firms MISSING returns` — it must be empty.
3. **Black-Litterman must hold the full universe.** Building it off the analysis
   panel (signalled firm-months only) gives ~22 assets/month and meaningless
   results. Use `bt_panel_full.parquet`. Sanity gate: ~181 assets, ~73 views.
4. **No-view BL must equal cap-weight.** If it doesn't, the optimiser is wrong.
5. **OpenAI rate limits.** Scoring 7,706 documents hits 429s; the scorer has
   retry+backoff and 0.4s pacing, and resumes from the JSONL cache without
   re-charging.
6. **Don't chase ±60 bp.** TOST at ±60 is p=0.054 winsorised. The honest bound
   is ±75. Chasing 0.05 across specification tweaks is p-hacking.
7. **Don't call βA a clean reversal.** The raw sort is flat; the effect is
   specifically *within-firm* and only visible under firm fixed effects.
8. **Don't let a new prompt overwrite `machine_scores.jsonl`.** M is defined by
   `machine_v1` — GPT-4o's one-month return implication. A tone prompt measures
   something else, and swapping it in place would silently redefine D and make
   every number in Chapter 5 refer to a study that was never run. Score new
   prompts to a NEW file (as `28_score_machine_tone.py` does) and compare.

---

## 6. What remains to be done

**Analysis:** nothing new. Every analysis in the draft now has code behind it
again (scripts 19–27 close the gap the reset opened), but none of it has been
RE-RUN, because the data has to be regenerated first. Until then the numbers in
the draft stand on the original runs and on `REPRODUCTION.md`, not on a fresh
reproduction. The one analysis needing your own judgement rather than compute is
the blind filter audit in `26_filter_audit.py`.

**Writing (yours):** the draft already contains a written Abstract,
Introduction, Literature Review, Methodology, Data, Results and Discussion
scaffolding. Remaining: finish/polish Discussion 6.1–6.6, the Conclusion,
References (Harvard), and Appendices A–J. Section 5.4 flags one cheap
improvement you identified yourself: a repeated-draw reliability estimate for
the machine view would tighten the measurement-error bound.

**Admin:** send Siamak the follow-up (all three of his requests are answered —
power boost via 187 firms; falsification via the within-firm reversal; CIs
throughout). Delete any "how to use" page before submission. **Push to a private
GitHub repo before doing anything else.**

---

## 7. Supervisor context

Dr Siamak Naderi asked for three things and all three are delivered:
1. **Power boost** — scaled to 187 firms; CI tightened from [−104,+53] to
   [−37,+61]; MDE ~100 → ~75 bps; equivalence now concludes at ±75 where the
   pilot concluded at no band. Honest caveat: the broader universe is noisier
   (7.71% vs 5.27%), so the bound tightened but did not collapse.
2. **Falsification check** — the common component *does* predict returns, as a
   robust within-firm reversal, confirming the pipeline measures return-relevant
   sentiment and that the divergence null is meaningful.
3. **Confidence intervals** — reported throughout.

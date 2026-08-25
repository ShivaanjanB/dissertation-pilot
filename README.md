# Do Large Language Models Read Corporate Disclosures Differently?
LLM-versus-Baseline Sentiment Divergence and the Cross-Section of UK Equity Returns

MSc Financial Technology, Warwick Business School — u5734960
Supervisor: Dr Siamak Naderi

---

## Read these first

1. **`REPRODUCTION.md`** — the examiner-facing map: every table, figure and
   headline number in the dissertation, the script that produces it, and the
   value to expect. **Start here if you are validating this work.**
2. **`docs/INCONSISTENCIES_RESOLVED.md`** — response to the draft review: which
   flagged inconsistencies are real, which are not, and the exact edit for each.
   Two of the review's priority-1 items do not need the fix it prescribes.
3. **`HANDOFF.md`** — complete project memory: design decisions and why, every
   number for verification, script→dissertation-section map, and the traps that
   cost real time.
4. **`MISSING.md`** — what this package cannot ship: the data artefacts that must
   be regenerated, with time and cost for each.
5. **`setup_windows.txt`** — clean-machine setup, and **push to GitHub before
   anything else**.
6. **`docs/`** — the dissertation draft, the surviving `decision_log.md`
   (this is Appendix C — do not rewrite it), the interpretation notes, and
   `recovered_originals/` with the pilot scrapers and earlier chapter drafts.

## Quick start

```powershell
cd ~\dissertation-pilot
python -m venv .venv313
.\.venv313\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Then add your OpenAI key to `.env`, and set your WRDS username at the top of
scripts 01, 08 and 09.

## Pipeline

Run in order, from the project root (not from `scripts/`), e.g.
`python scripts\12_reg_core.py`. Every script prints the value to expect, so a
reproduction can be checked line by line as it runs.

### Collection and scoring

| # | Script | Produces | Runtime | Cost |
|---|---|---|---|---|
| 00 | `00_preflight.py` | **run this first** — checks keys, sources, disk, state | secs | free |
| 01 | `01_resolve_tickers.py` | `universe_final.csv` (202 firms) | 2 min | free |
| 02 | `02_scrape_index.py` | RNS index (200,884) | **~5 h** | free |
| 03 | `03_filter_relevance.py` | kept announcements (7,710) | secs | free |
| 04 | `04_fetch_fulltext.py` | full text (7,706) | **~4.5 h** | free |
| 05 | `05_add_category.py` | category labels | secs | free |
| 06 | `06_score_machine.py` | `machine_scores.jsonl` | ~1 h | **~$29** |
| 07 | `07_score_baseline.py` | `baseline_scores.jsonl` | ~40 min | free |
| 08 | `08_pull_returns.py` | monthly returns panel | 1 min | free |
| 09 | `09_pull_daily.py` | daily returns (237,749) | 3 min | free |
| 10 | `10_build_panel.py` | analysis panel (4,017) | secs | free |
| 11 | `11_build_bt_panel.py` | backtest panel (10,345) | secs | free |

### Core results

| # | Script | Produces |
|---|---|---|
| 12 | `12_reg_core.py` | Table 5.1 |
| 13 | `13_reg_inference.py` | Table 5.3 |
| 14 | `14_reg_equivalence_power.py` | Section 5.4, Appendix F |
| 15 | `15_betaA_decomposition.py` | Section 5.6 |
| 16 | `16_backtest_reversal.py` | Section 5.7.1 |
| 17 | `17_black_litterman.py` | Table 5.5 |
| 18 | `18_show_all_results.py` | every headline number, one screen |

### Extended results

| # | Script | Produces | Runtime | Cost |
|---|---|---|---|---|
| 19 | `19_descriptives.py` | Table 5.0 | secs | free |
| 20 | `20_robustness_table.py` | Table 5.2, Figure 5.1 | <1 min | free |
| 21 | `21_event_study.py` | Table 5.4, Figure 5.2, Appendix E | ~10 min | free |
| 22 | `22_finbert_chunked.py` | Appendix G, truncation shares | **~2.5 h** | free |
| 23 | `23_matched_prompt_pilot.py` | Appendix I | ~45 min | **~$1.40** |
| 24 | `24_reliability.py` | Section 5.4 measurement error | secs | free |
| 25 | `25_contamination_split.py` | Section 5.3 splits | secs | free |
| 26 | `26_filter_audit.py` | Appendix B (needs manual coding) | secs + coding | free |
| 27 | `27_bl_sensitivity.py` | Table 5.6, Appendix H | ~20 min | free |
| 30 | `30_reconcile_counts.py` | every funnel, firm and period count | ~2 min | free |

### Full-corpus tone rescore (optional extension)

| # | Script | Produces | Runtime | Cost |
|---|---|---|---|---|
| 28 | `28_score_machine_tone.py` | tone view over all 7,706 disclosures | ~1 h | **~$29** |
| 29 | `29_tone_view_analysis.py` | Appendix I at full corpus scale | secs | free |

Step 28 re-scores the corpus with a matched **tone** prompt, holding the model
snapshot, temperature and corpus fixed so that only the question changes. It
writes to a separate archive and never touches `machine_scores.jsonl`, so the
main specification is unaffected. This is the extension Appendix I names as
unfunded; running it removes the 341-disclosure sample limitation. Check the
cost with `--estimate` and pilot with `--limit 25` before committing.

Ordering constraints: 22 must run before the chunked row of 20 and before 24;
26 runs in two passes with hand-coding in between. `run_all.ps1` sequences
everything and tees each script's console output to `outputs/logs/`.

Steps 02 and 04 are long unattended runs — keep the laptop awake and plugged in.
Both cache to `data_raw/` and resume if interrupted.

## Headline results

- **βD (divergence) = +12 bps/SD, p = 0.69.** Null across three inference methods
  and fourteen specifications; effects above ±75 bps excluded; portfolio tilts
  destroy value net of costs. **The main finding.**
- **βA (common component) = −45 bps within-firm, p = 0.018.** Robust to a
  leave-one-month-out jackknife, masked in raw cross-sectional sorts by an
  offsetting between-firm association. Positive control: the pipeline does
  capture return-relevant textual variation. Gross Sharpe 1.34; dies net of costs.
- Book-to-market significant (panel construction check); no-view BL reproduces
  the cap-weighted benchmark (optimiser check).

## Keeping this safe

The reset that destroyed the original working directory is why this package
exists. Before re-running anything: `git init`, commit, and push to a **private**
GitHub repo. `.gitignore` already excludes `.env` and the large data files.

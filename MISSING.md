# MISSING — what this package cannot ship

Three categories, in decreasing order of how much they should worry you.

---

## A. Data artefacts — recoverable, but they cost time and money

The scripts regenerate all of these. They are not in the zip because they were
gigabytes, and because the scored data cost real money.

| Artefact | How to regenerate | Cost |
|---|---|---|
| `data_raw/` HTML cache (~200k pages) | `02_scrape_index.py`, `04_fetch_fulltext.py` | **~9.5 hours** wall clock |
| `rns_index_universe.parquet` (200,884) | `02` | included above |
| `rns_fulltext_universe.parquet` (7,706) | `04` | included above |
| **`machine_scores.jsonl` (GPT-4o, 7,706)** | `06_score_machine.py` | **~$29 and ~1 hour** |
| `baseline_scores.jsonl` (FinBERT, 7,706) | `07_score_baseline.py` | free, ~40 min |
| `baseline_scores_chunked.jsonl` (Appendix G) | `22_finbert_chunked.py` | free, ~2.5 h |
| `machine_scores_tone.jsonl` (341, Appendix I) | `23_matched_prompt_pilot.py` | **~$1.40**, ~5 min |
| `rationale_proxy_scores.jsonl` (Appendix I) | `23_matched_prompt_pilot.py --proxy-only` | free, ~40 min |
| `machine_scores_tone_full.jsonl` (optional extension) | `28_score_machine_tone.py` | **~$29**, ~1 h |
| WRDS pulls (returns, daily, universe) | `01`, `08`, `09` | free, minutes — **the raw data still lives on WRDS servers** |
| All derived panels | `10`, `11` | free, seconds |

**Full rebuild ≈ 12 hours of mostly unattended runtime plus about $30.**

**The GPT-4o scores are the only irreplaceable-without-payment item.** Everything
else is time. If you rebuild nothing else, note that `machine_scores.jsonl` is
what $29 buys — back it up the moment it exists, off this machine.

**Reproducibility caveat, stated honestly:** the scrape re-runs *today*, so the
index may contain announcements published since the original collection, and
Investegate pages may have changed. Restricting to the June 2021 – December 2025
analysis window should reproduce the corpus closely, but exact counts may differ
by a handful of announcements. If a number moves slightly, that is why. GPT-4o at
temperature 0 on a frozen snapshot should reproduce scores near-exactly; small
differences are possible and are precisely the measurement error the Section 5.4
reliability discussion addresses.

---

## B. Code that was lost — now rewritten (scripts 19–27)

The draft reports analyses whose original scripts did not survive. They have
been rewritten from the methods descriptions in the dissertation, and now run as
part of the pipeline. This section is kept for provenance: a reader is entitled
to know which code is the original working pipeline and which was reconstructed.

| Analysis | Draft location | Script |
|---|---|---|
| Descriptive statistics table | Table 5.0 | `19_descriptives.py` |
| 14-specification robustness table | 5.2, Table 5.2, Fig 5.1 | `20_robustness_table.py` |
| Announcement-level event study | 5.5, Table 5.4, Fig 5.2, App. E | `21_event_study.py` |
| Chunked / untruncated FinBERT | 3.3, App. G | `22_finbert_chunked.py` |
| Matched-prompt pilot + rationale proxy | 3.3, App. I | `23_matched_prompt_pilot.py` |
| Measurement-error / reliability | 5.4 | `24_reliability.py` |
| Contamination split | 5.3 | `25_contamination_split.py` |
| Filter precision/recall audit | 4.2, App. B | `26_filter_audit.py` |
| BL calibration grid + portfolio inference | 5.7.2, Table 5.6, App. H | `27_bl_sensitivity.py` |

Scripts `28` and `29` are not recovery: they are a new extension, the full-corpus
tone rescore Appendix I names as unfunded. They write to their own archive and
leave `machine_scores.jsonl` and the main specification untouched.

Two supporting modules were written alongside them: `scripts/_common.py` holds
panel construction and estimation helpers so every robustness variant differs
from the main specification in exactly one documented way, and
`scripts/bl_engine.py` exposes the Black-Litterman calibration as parameters.
`17_black_litterman.py` is left untouched as the frozen base case, and
`27_bl_sensitivity.py` checks itself against it before reporting anything.

**Where the draft is silent, the script says so.** Two implementation details
were not specified in the dissertation and are documented choices rather than
recovered constants:

- the market-model estimation window in `21_event_study.py` (event days −250 to
  −21, minimum 60 observations);
- the rule selecting the 341 pilot disclosures in `23_matched_prompt_pilot.py`
  (in-window, validly scored announcements of the ten pilot firms, sorted by
  announcement id).

Both are stated in the relevant docstring. Neither affects a headline result,
but a reader should know which numbers rest on a recovered specification and
which on a reasonable reconstruction.

**One analysis still needs you, not the computer.** `26_filter_audit.py` draws
the stratified sample of 300 titles and computes precision and recall, but the
blind coding in between is human judgement. The rubric is generated at
`docs/audit/filter_audit_rubric.md`. Appendix B reports one coder, so there is
no inter-coder reliability statistic — recoding it yourself will not reproduce
the original labels exactly, and the audit's own limitations section says so.

---

## C. RECOVERED after all — check `docs/` before rewriting anything

- **`docs/decision_log.md`** — the real append-only decision log, dated, with
  the full evidenced rationale for aborting the retail-sentiment leg (ShareChat
  JS-only pagination behind a robots-disallowed `/ajax/` path plus board
  cross-contamination; ADVFN Cloudflare *managed* challenge; StockTwits
  developer portal closed; cloudscraper unmaintained and ineffective against
  managed challenges). **This is Appendix C.** Do not rewrite it.
- **`data_intermediate/identifier_spine.csv`** — the hand-verified pilot
  identifier spine (tidm, company, gvkey, iid, isin, sedol, exchg, excntry,
  verified). Used by `23_matched_prompt_pilot.py` to identify the ten pilot
  firms, and a useful cross-check on `01_resolve_tickers.py` output.
- **`docs/Results_Interpretation_Notes.docx`** — findings with interpretation,
  honesty callouts, and the strengthening checklist.
- **`docs/recovered_originals/`** — `PILOT_BRIEF.md` (the original free-source
  design brief and kill-switch logic), the earlier `Chapter3_Methodology.docx`
  and `Chapter4_Data.docx`, `Results_Summary.docx`, an earlier
  `Dissertation_Draft.docx`, and the original pilot scrapers
  (`pilot_rns.py`, `pilot_rns_investegate.py`, `pilot_sharechat.py`,
  `fetch_rns_fulltext.py`, `fetch_rns_fulltext_v2.py`). The ShareChat pilot is
  the code behind the Appendix C abort decision.

---

## D. Genuinely gone

- **Git history** — every commit message and intermediate version. There is
  therefore no commit-level record of when each analysis was written; the dated
  decision log is the surviving contemporaneous record.
- **`.env`** — recreate with your OpenAI key (see `.env.example`).
- **The anomaly and candidate-statistic logs** (Section 3.7) — only the decision
  log survived.
- **`universe_final.csv`, `infocode_map.csv`** — regenerated by `01` and `09`.

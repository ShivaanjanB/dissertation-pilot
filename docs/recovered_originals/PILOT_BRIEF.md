# Dissertation Pilot Brief: Free-Source Base Case

Stage: Forum pilot + Text-corpus pilot (the two kill switches).
No paid data sources are required. RavenPack, MarketPsych, Bigdata, IG, and
StockTwits are all upgrades or excluded, per the locked design document.

## The free stack (all five data layers)

| Layer | Free source | Status |
|---|---|---|
| Universe and identifier spine | Datastream / FTSE quarterly review files via Warwick; Wikipedia FTSE 100 revision history as cross-check | Build AFTER pilots pass |
| Machine-view text corpus (M) | Investegate RNS index + full text; LSE per-company RNS (lse.co.uk/rns/TIDM/) as backup | Pilot now |
| Platform-view corpus (R) | London South East ShareChat, per-ticker boards, server-rendered HTML with usernames, timestamps, thread GUIDs, price-at-post | Pilot now |
| Market and firm controls | WRDS (already connected), Datastream via Warwick, yfinance for pilot-stage prices | Have it |
| Audit and reproducibility | Local logs in this repo | Live now |

## This week

1. Run `src/pilot_sharechat.py` on the ten pilot firms. Expect a one-time
   selector/pagination probe: run once, open the first cached HTML file in
   `data_raw/sharechat/`, tighten the selectors, re-run (cache prevents
   re-hitting the site).
2. Run `src/pilot_rns.py` for the same firms over a three-month window. Same
   probe-then-tighten workflow.
3. Fill in the gate reports and write the go / narrow / abort decision to
   `docs/logs/decision_log.md`.
4. Send the permission email to LSE (template below) and log the date sent.

## Gate criteria

Forum pilot PROCEED: post history reaches Jan 2022 and a workable median of
relevant posts per firm-month for most pilot names. NARROW: only high-chat
names pass, so restrict the universe honestly. ABORT: shallow history
everywhere, fall back to the non-retail (LLM vs FinBERT) design.

RNS pilot PROCEED: clean minute-level timestamps and unambiguous company
mapping. This gate is expected to pass; its output is a frozen extraction
workflow, not suspense.

## Legal and ethics checklist (do before full build, log everything)

- Read lse.co.uk/robots.txt and terms-and-conditions.html; save copies to
  data_raw/ with the date retrieved.
- Rate limit at 2.5s+ per request, honest User-Agent with contact email.
- Cache raw HTML immutably; scrape each page once, ever.
- Hash usernames at ingestion; never store or publish raw usernames; never
  quote posts verbatim in the dissertation (paraphrase or aggregate).
- Send a good-faith permission request to LSE for academic use; log the send
  date and any reply in decision_log.md.
- Confirm with supervisor / WBS ethics that publicly available forum data,
  pseudonymised, aggregated, for non-commercial academic research is covered.

### Permission email template

Subject: Academic use of publicly visible Share Chat data (MSc dissertation)

Dear London South East team,

I am an MSc Financial Technology student at Warwick Business School writing a
dissertation on retail investor sentiment in UK equities. I would like to
collect publicly visible Share Chat posts for a sample of FTSE 100 boards for
non-commercial academic analysis. Collection would be low-rate (one page every
few seconds), usernames would be pseudonymised, no posts would be republished,
and the data would be used only in aggregate statistical form. I would be glad
to share the resulting dissertation and to follow any conditions you specify.

Could you confirm whether this use is acceptable, or point me to the right
contact? Thank you for your time.

Kind regards,
Shivaanjan Bhattacharjee, Warwick Business School

## What to write while pilots run

The methodology chapter (Chapter 3) is writable NOW because the design is
frozen: construct definitions (M, R, D, A), the D/A regression with firm and
month fixed effects, wild month-cluster bootstrap plus within-month
permutation inference, TOST equivalence for beta_A (15 bps primary band),
the four audits, and the six-benchmark Black-Litterman evaluation with
Idzorek confidence mapping. None of this depends on which source wins the
pilot; the only conditional sentence is "news-conditioned or
disclosure-conditioned," which is already hedged in the research question.

Draft the Data chapter as a skeleton with the five-layer table and leave the
coverage numbers as TODO fields that the gate reports will fill in.

## After both gates pass

Scope freeze and preregistration (analysis_plan.md), then identifier spine,
then full data build. Do not touch confirmatory data before the freeze.

# Decision log

Append-only. Every irreversible design choice and its rationale, dated.

---

## 2026-08-01 — Forum leg (platform-based retail sentiment): ABORTED after pilot

**Decision:** Drop the platform-based directional retail sentiment leg. Pivot to
a disclosure-only ("Shape 3") design.

**Evidence (pilot, ten-firm feasibility test):**
- London South East (lse.co.uk) ShareChat: pagination is JavaScript-only and
  routes through an `/ajax/` path that robots.txt disallows; boards are also
  cross-contaminated (the "LSE" board carried posts about unrelated small-caps),
  so the ticker attached to a post is not a reliable company mapping. Rejected.
- ADVFN: clean per-company boards and real `?page=N` pagination, but the site is
  behind a Cloudflare **managed challenge** (`cType: 'managed'`) that blocks
  simple HTTP requests. Beating it needs a stealth browser + residential
  proxies, an open-ended and brittle build. Rejected on effort/robustness.
- StockTwits: official developer portal closed to new registrations; sentiment
  data is enterprise/paid. No budget. Rejected.
- cloudscraper: handles only the legacy Cloudflare JS challenge, not managed
  challenges; project effectively unmaintained. Would not solve ADVFN. Rejected.

**Conclusion:** Free, clean, directly-collectable *directional* retail sentiment
on UK equities over 2022–2026 is not accessible without paid tooling or a
brittle bypass. This infeasibility is itself a documented finding for the Data
and Limitations chapters. The locked design's own fallback (LLM-view vs
non-LLM baseline on disclosures) is invoked.

**Supervisor action:** email sent [DATE] summarising the constraint and the
reframed research question; awaiting confirmation. [UPDATE WHEN REPLIED]

---

## 2026-08-01 — Machine leg (text corpus): Investegate RNS confirmed, PROCEED

**Decision:** Use Investegate `/company/<CODE>` as the base-case machine-view
text source. Gate = PROCEED (with universe caveats below).

**Evidence (same ten-firm pilot):**
- robots.txt permits `/company/<CODE>` (only `/search-company`, some `/ad`,
  `/ui`, `/callback` paths disallowed). Plain HTML, no Cloudflare. Copy of
  robots.txt saved to data_raw with date.
- Announcement index is a clean HTML table (Date | Time | Source | link) with
  `?page=N` pagination. Minute-level timestamps parsed at 100% for all ten
  firms (with_timestamp == announcements_total everywhere).
- Company mapping clean: every page H1 matched the expected firm (equity
  tickers resolved correctly; no subsidiary-code mismatch for these ten).
- History reaches 2021 for 9/10 firms → full 55-month window (Jan 2022–Jun 2026)
  covered.

**Caveats surfaced by the pilot (carry into design + Data chapter):**
1. **High-filing financials.** Barclays did not reach the window in 40 pages
   (~44 substantive-tagged items/month); an investment bank's structured-product
   filings dominate. The heaviest financials need a higher page cap, stronger
   filtering, or exclusion. Decision pending: [likely exclude pure
   product-filing volume or filter by RNS category].
2. **Announcement-type filter is first-pass only.** Current keyword filter both
   over-strips (drops "final terms"/"publication of") and under-catches (leaves
   Barclays product filings tagged substantive). MUST move to RNS category
   codes for the real build. This filtering rule is a documented methodological
   choice, not incidental.
3. **Investegate AI summaries.** Some announcement pages now carry AI-generated
   summaries. The scorer MUST target the ORIGINAL RNS body, not the AI summary,
   to avoid scoring one model's output with another. Verify at full-text stage.

**Per-firm substantive-announcement medians (in-window, first-pass filter):**
LLOY 3.0, BP. 3.0, RR. 1.5, VOD 4.0, TSCO 2.0, AZN 6.0, SGE 1.0, CRDA 1.0,
SMIN 2.0 (BARC not comparable — page-capped). Thin per month, as expected for
RNS; the locked design explicitly permits a lower per-firm threshold for
disclosure-only text because disclosures are fewer and more information-dense.

**Next steps:**
- Refine the announcement-type filter (RNS category codes).
- Decide Barclays / heavy-financial handling.
- Build the full-text fetch stage (original body only), then the machine-view
  scoring pipeline.
- Begin methodology chapter now (construct + inference + BL are source-agnostic).

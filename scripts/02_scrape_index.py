"""
STEP 2: Scrape the RNS announcement index for every firm in the universe.

Investegate publishes each company's RNS announcements on a paginated
per-company page with date, time, source wire and a link to full text.
Every page is cached immutably to data_raw/ before parsing, so a re-run
resumes instead of re-fetching.

Output: data_intermediate/rns_index_universe.parquet  (~200,884 rows)
Runtime: ~3-5 hours for ~200 firms. Run undisturbed (keep the laptop awake:
    powercfg /change standby-timeout-ac 0
    powercfg /change monitor-timeout-ac 0
).

REPAIRED 2026-08-26 - three guards restored, after a run logged
"[85/203] MRW: 10000 anns".

  1. COMPANY-PAGE VALIDATION. For a ticker it does not recognise - typically a
     firm that has since delisted - Investegate serves its HOMEPAGE rather than
     a 404. That homepage carries 55 announcement links belonging to OTHER
     companies. With no check, those are parsed, attributed to the requested
     ticker, and never trigger the window-start break because their dates are
     always current, so the loop runs to MAX_PAGES. Observed on AVV, MRW, WSE
     and MGGT: about 8 minutes and ~11,000 wrong-company rows each.

     This matters beyond the wasted time. The firms affected are delisted ones,
     which are in the universe precisely to avoid survivorship bias, so the
     contamination was systematic rather than random.

     A real company page has an <h1> of the form "<Name> (<TIDM>) RNS
     Announcements". The homepage has no <h1> at all.

  2. PAGINATION-ADVANCE CHECK. If two fetched pages are byte-identical the
     paginator is not advancing, so stop. pilot_sharechat.py had this guard and
     it was lost when this script was written; restored here.

  3. EXCLUDED FIRMS SKIPPED HERE. BARC is dropped by the frozen filter in step
     03 anyway (Appendix B documents why), so collecting its 200+ pages first
     was pure cost.

Firms skipped by guard 1 are written to data_intermediate/scrape_skipped.csv.
They are NOT silently dropped: a firm that cannot be collected is a coverage
fact that belongs in the write-up, so read that file before quoting counts.
"""
import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser

BASE = "https://www.investegate.co.uk"
DELAY = 2.5                     # polite rate limit
MAX_PAGES = 200
WINDOW_START = datetime(2021, 6, 1, tzinfo=timezone.utc)
HEADERS = {"User-Agent": "WarwickMScDissertation/1.0 (academic research; contact: u5734960@live.warwick.ac.uk)"}

# Dropped by the frozen filter in step 03; no reason to pay to collect it.
EXCLUDE_CODES = {"BARC"}

ROOT = Path.cwd()
OUT = ROOT / "data_intermediate"
RAW = ROOT / "data_raw" / "rns_investegate"
RAW.mkdir(parents=True, exist_ok=True)
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

uni = pd.read_csv(OUT / "universe_final.csv", dtype=str)
todo = uni[uni["already_scraped"].astype(str).str.lower() != "true"]["ticker"].tolist()
print(f"Firms to scrape: {len(todo)}")


def fetch(tidm, page):
    safe = tidm.replace(".", "_").replace("/", "_")
    cache = RAW / f"{safe}_p{page:03d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    url = f"{BASE}/company/{tidm}" + ("" if page == 1 else f"?page={page}")
    try:
        r = SESSION.get(url, timeout=30)
        if r.status_code != 200:
            return None
        cache.write_text(r.text, encoding="utf-8")
        time.sleep(DELAY)
        return r.text
    except requests.RequestException:
        return None


def is_company_page(html):
    """True only for a real per-company index page.

    Investegate answers an unrecognised ticker with its homepage, which carries
    no <h1>. A company page always has "<Name> (<TIDM>) RNS Announcements".
    """
    return re.search(r"<h1[^>]*>[^<]*RNS Announcements", html) is not None


def parse_rows(html, tidm):
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        link = tr.find("a", href=re.compile(r"/announcement/"))
        if not link:
            continue
        cells = tr.find_all(["td", "th"])
        if len(cells) < 4:
            continue
        dt, tm = cells[0].get_text(strip=True), cells[1].get_text(strip=True)
        ts = None
        try:
            ts = dtparser.parse(f"{dt} {tm}", dayfirst=True).replace(tzinfo=timezone.utc)
        except Exception:
            pass
        href = link["href"]
        url = href if href.startswith("http") else BASE + href
        m = re.search(r"/(\d+)$", url)
        rows.append({
            "code": tidm,
            "title": link.get_text(strip=True),
            "announcement_id": str(m.group(1)) if m else "",
            "url": url,
            "timestamp_utc": ts.isoformat() if ts else "",
        })
    return rows


all_rows = []
skipped = []
t0 = datetime.now()

for i, tidm in enumerate(todo, 1):
    if tidm in EXCLUDE_CODES:
        print(f"[{i}/{len(todo)}] {tidm}: SKIPPED - excluded by the frozen filter",
              flush=True)
        skipped.append({"ticker": tidm, "reason": "excluded_firm", "rows_discarded": 0})
        continue

    fr = []
    seen = set()
    stop_reason = "max_pages"
    for page in range(1, MAX_PAGES + 1):
        html = fetch(tidm, page)
        if html is None:
            stop_reason = "fetch_failed"
            break

        if page == 1 and not is_company_page(html):
            stop_reason = "no_company_page"
            break

        digest = hashlib.md5(html.encode("utf-8", "ignore")).hexdigest()
        if digest in seen:
            stop_reason = "pagination_not_advancing"
            break
        seen.add(digest)

        rows = parse_rows(html, tidm)
        if not rows:
            stop_reason = "no_rows"
            break
        fr.extend(rows)

        earliest = min((dtparser.isoparse(r["timestamp_utc"]) for r in rows
                        if r["timestamp_utc"]), default=None)
        if earliest and earliest < WINDOW_START:
            stop_reason = "reached_window_start"
            break

    if stop_reason in ("no_company_page", "pagination_not_advancing"):
        # Discard everything parsed for this firm: on a homepage fallback the
        # rows belong to other companies, and on a stalled paginator they are
        # duplicates of page 1.
        print(f"[{i}/{len(todo)}] {tidm}: SKIPPED - {stop_reason} "
              f"(discarded {len(fr)} rows)", flush=True)
        skipped.append({"ticker": tidm, "reason": stop_reason,
                        "rows_discarded": len(fr)})
        continue

    all_rows.extend(fr)
    el = (datetime.now() - t0).total_seconds() / 60
    print(f"[{i}/{len(todo)}] {tidm}: {len(fr)} anns  [{stop_reason}]  "
          f"({el:.0f} min elapsed, ~{el/i*(len(todo)-i):.0f} left)", flush=True)

combined = pd.DataFrame(all_rows)
for c in combined.columns:
    combined[c] = combined[c].astype(str)
combined = combined.drop_duplicates("announcement_id")
combined.to_parquet(OUT / "rns_index_universe.parquet", index=False)

if skipped:
    pd.DataFrame(skipped).to_csv(OUT / "scrape_skipped.csv", index=False)

print(f"\n=== SCRAPE COMPLETE in {(datetime.now()-t0).total_seconds()/60:.0f} min ===")
print(f"Announcements: {len(combined)} | firms: {combined['code'].nunique()}")
print(f"Firms skipped: {len(skipped)}")
for s in skipped:
    print(f"   {s['ticker']:8s} {s['reason']}  ({s['rows_discarded']} rows discarded)")
if skipped:
    print("   -> data_intermediate/scrape_skipped.csv")
print("DONE")

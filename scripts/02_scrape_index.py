"""
STEP 2: Scrape the RNS announcement index for every firm in the universe.

Investegate publishes each company's RNS announcements on a paginated
per-company page with date, time, source wire and a link to full text.
Every page is cached immutably to data_raw/ before parsing, so a re-run
resumes instead of re-fetching.

Output: data_intermediate/rns_index_universe.parquet  (~200,884 rows)
Runtime: ~5 hours for ~200 firms. Run undisturbed (keep the laptop awake:
    powercfg /change standby-timeout-ac 0
    powercfg /change monitor-timeout-ac 0
).
"""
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
t0 = datetime.now()
for i, tidm in enumerate(todo, 1):
    fr = []
    for page in range(1, MAX_PAGES + 1):
        html = fetch(tidm, page)
        if html is None:
            break
        rows = parse_rows(html, tidm)
        if not rows:
            break
        fr.extend(rows)
        earliest = min((dtparser.isoparse(r["timestamp_utc"]) for r in rows if r["timestamp_utc"]), default=None)
        if earliest and earliest < WINDOW_START:
            break
    all_rows.extend(fr)
    el = (datetime.now() - t0).total_seconds() / 60
    print(f"[{i}/{len(todo)}] {tidm}: {len(fr)} anns  ({el:.0f} min elapsed, ~{el/i*(len(todo)-i):.0f} left)", flush=True)

combined = pd.DataFrame(all_rows)
for c in combined.columns:
    combined[c] = combined[c].astype(str)
combined = combined.drop_duplicates("announcement_id")
combined.to_parquet(OUT / "rns_index_universe.parquet", index=False)
print(f"\n=== SCRAPE COMPLETE in {(datetime.now()-t0).total_seconds()/60:.0f} min ===")
print(f"Announcements: {len(combined)} | firms: {combined['code'].nunique()}")
print("DONE")

"""
Text-corpus pilot: RNS announcements via Investegate (machine-leg gate).

Purpose (Stage: Text-corpus pilot, second kill switch):
  For the same ten pilot firms, collect RNS announcement metadata over a test
  window and verify: timestamps to the minute, clean company mapping, and a
  workable count of scoreable disclosures per firm-month. This gate almost
  certainly passes; the point is to freeze the extraction workflow and log it.

Investegate exposes per-company announcement index pages, free, no login:
  https://www.investegate.co.uk/company/<TIDM>
  (announcements listed with release date and exact time; each links to the
  full text page, which is also free)

One-time probe required: open a company page in a browser, confirm the current
URL pattern and the HTML structure of the announcement list, then tighten the
selectors below. Investegate has changed layout before; the cache protects you
from re-hitting the site while iterating.

Gate criteria:
  PROCEED : timestamps clean, mapping unambiguous, >= 1 substantive RNS per
            firm-month typical (results, trading updates, directorate etc.)
  NARROW  : some firms sparse -> lower the per-month threshold, doc says a
            lower threshold is defensible for RNS-only
  ABORT   : only if no lawful timestamped text source works at all

Run:  python pilot_rns.py
Requires: pip install requests beautifulsoup4 pandas python-dateutil
"""

import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser

PILOT_TIDMS = ["LLOY", "BP.", "RR.", "BARC", "VOD", "TSCO", "AZN", "SGE", "CRDA", "SMIN"]
PILOT_WINDOW_START = datetime(2025, 3, 1, tzinfo=timezone.utc)   # 3-month pilot window
PILOT_WINDOW_END = datetime(2025, 6, 1, tzinfo=timezone.utc)

BASE = "https://www.investegate.co.uk"
REQUEST_DELAY_SECONDS = 2.5
HEADERS = {
    "User-Agent": (
        "WarwickMScDissertationPilot/0.1 (academic research; "
        "contact: YOUR_WARWICK_EMAIL_HERE)"
    )
}

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw" / "rns"
OUT_DIR = ROOT / "data_intermediate"
LOG_DIR = ROOT / "docs" / "logs"
for d in (RAW_DIR, OUT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch(url: str, cache_name: str) -> str | None:
    cache_file = RAW_DIR / cache_name
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")
    try:
        resp = SESSION.get(url, timeout=30)
        if resp.status_code != 200:
            print(f"[error] {url}: HTTP {resp.status_code}")
            return None
        cache_file.write_text(resp.text, encoding="utf-8")
        time.sleep(REQUEST_DELAY_SECONDS)
        return resp.text
    except requests.RequestException as exc:
        print(f"[error] {url}: {exc}")
        return None


def parse_company_index(html: str, tidm: str) -> list[dict]:
    """
    Parse the announcement list for one company.

    Defensive approach: find links to announcement pages and pull the nearest
    date/time text. After the first cached page exists, open it, confirm the
    real structure, and replace this with exact selectors.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for link in soup.find_all("a", href=re.compile(r"/announcement/|/article/", re.I)):
        title = link.get_text(strip=True)
        if not title or len(title) < 4:
            continue
        context = link.find_parent(["tr", "li", "div"])
        ctx_text = context.get_text(" ", strip=True) if context else ""
        m = re.search(
            r"(\d{1,2}\s+\w{3,9}\s+\d{4}[,\s]+\d{1,2}:\d{2}"
            r"|\d{1,2}:\d{2}\s*[,\s]*\d{1,2}\s+\w{3,9}\s+\d{4})",
            ctx_text,
        )
        ts = None
        if m:
            try:
                ts = dtparser.parse(m.group(1), dayfirst=True).replace(tzinfo=timezone.utc)
            except (ValueError, OverflowError):
                ts = None
        rows.append(
            {
                "tidm": tidm,
                "title": title,
                "url": link["href"] if link["href"].startswith("http") else BASE + link["href"],
                "release_ts_utc": ts.isoformat() if ts else None,
            }
        )
    return rows


def main() -> None:
    all_rows = []
    for tidm in PILOT_TIDMS:
        safe = tidm.replace(".", "_")
        url = f"{BASE}/company/{tidm}"
        html = fetch(url, f"index_{safe}.html")
        if html is None:
            continue
        rows = parse_company_index(html, tidm)
        print(f"{tidm}: parsed {len(rows)} announcement links")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("No announcements parsed. Open a cached index_*.html file, confirm the "
              "current Investegate URL pattern and selectors, update, re-run (cache "
              "means no extra site hits).")
        return

    df["release_ts_utc"] = pd.to_datetime(df["release_ts_utc"], utc=True, errors="coerce")
    df["month"] = df["release_ts_utc"].dt.to_period("M").astype(str)
    df.to_parquet(OUT_DIR / "pilot_rns_index.parquet", index=False)

    gate = (
        df.dropna(subset=["release_ts_utc"])
        .groupby("tidm")
        .agg(
            announcements=("title", "count"),
            with_timestamp=("release_ts_utc", "count"),
            earliest=("release_ts_utc", "min"),
            latest=("release_ts_utc", "max"),
        )
        .reset_index()
    )
    gate.to_csv(OUT_DIR / "pilot_rns_gate_report.csv", index=False)
    print("\n=== RNS PILOT GATE REPORT ===")
    print(gate.to_string(index=False))

    with open(LOG_DIR / "results_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(
            f"\n## RNS pilot run {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
            + gate.to_markdown(index=False)
            + "\n"
        )


if __name__ == "__main__":
    main()

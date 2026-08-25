"""
STEP 4: Fetch the original full text of every kept announcement.

IMPORTANT: extracts the ORIGINAL RNS body and explicitly removes any
auto-generated AI summary block, so no model is ever applied to another
model's summary. The .news-window fallback selector matters: without it,
some issuers (e.g. Shell) silently returned 0% coverage.

Checkpoints every 100 announcements so a long run is recoverable.

Input:  data_intermediate/rns_index_universe_kept.parquet
Output: data_intermediate/rns_fulltext_universe.parquet  (~7,706 rows)
Runtime: ~4.5 hours for ~5,700 new announcements.
"""
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.investegate.co.uk"
DELAY = 2.5
MIN_BODY = 200
TRUNC_LONG, TRUNC_SHORT = 6000, 3500
HEADERS = {"User-Agent": "WarwickMScDissertation/1.0 (academic research; contact: u5734960@live.warwick.ac.uk)"}

ROOT = Path.cwd()
OUT = ROOT / "data_intermediate"
RAW = ROOT / "data_raw" / "rns_investegate" / "articles"
RAW.mkdir(parents=True, exist_ok=True)
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

kept = pd.read_parquet(OUT / "rns_index_universe_kept.parquet")
kept["announcement_id"] = kept["announcement_id"].astype(str)

existing = OUT / "rns_fulltext_universe.parquet"
prev, done_ids = pd.DataFrame(), set()
if existing.exists():
    prev = pd.read_parquet(existing)
    done_ids = set(prev["announcement_id"].astype(str))

todo = kept[~kept["announcement_id"].isin(done_ids)]
print(f"Total kept: {len(kept)} | already have: {len(done_ids)} | to fetch: {len(todo)}")


def fetch_article(url, aid):
    cache = RAW / f"{aid}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    try:
        r = SESSION.get(url, timeout=30)
        if r.status_code != 200:
            return None
        cache.write_text(r.text, encoding="utf-8")
        time.sleep(DELAY)
        return r.text
    except requests.RequestException:
        return None


def extract_body(html):
    soup = BeautifulSoup(html, "html.parser")
    for ai in soup.select("[class*='ai-summary']"):    # never score a model's summary
        ai.decompose()
    body = (soup.select_one(".news-window .fr-view-element")
            or soup.select_one(".news-window")          # fallback: prevents silent 0% coverage
            or soup.select_one(".fr-view-element"))
    if body is None:
        return None
    for junk in body.select("nav, header, script, style, [class*='ad-']"):
        junk.decompose()
    text = re.sub(r"\n{3,}", "\n\n", body.get_text("\n", strip=True))
    return text or None


def truncate(text, is_results):
    target = TRUNC_LONG if is_results else TRUNC_SHORT
    if len(text) <= target:
        return text
    tail = text[target:]
    brk = tail.find("\n\n")
    cut = target + brk if (brk != -1 and brk < 1500) else target
    return text[:cut].rstrip()


records = []
t0 = time.time()
for i, row in enumerate(todo.itertuples(index=False), 1):
    html = fetch_article(row.url, row.announcement_id)
    if html is None:
        continue
    body = extract_body(html)
    if not body or len(body) < MIN_BODY:
        continue
    is_results = "results" in row.title.lower() or "trading statement" in row.title.lower()
    records.append({
        "code": str(row.code),
        "announcement_id": str(row.announcement_id),
        "title": str(row.title),
        "timestamp_utc": str(row.timestamp_utc),
        "url": str(row.url),
        "body_text_scored": truncate(body, is_results),
        "body_text_full": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
    })
    if i % 100 == 0:
        el = (time.time() - t0) / 60
        print(f"  {i}/{len(todo)} ({el:.0f} min, ~{el/i*(len(todo)-i):.0f} left)", flush=True)
        pd.DataFrame(records).to_parquet(OUT / "rns_fulltext_universe_ckpt.parquet", index=False)

new = pd.DataFrame(records)
combined = pd.concat([prev, new], ignore_index=True) if len(prev) else new
for c in combined.columns:
    combined[c] = combined[c].astype(str)
combined = combined.drop_duplicates("announcement_id")
combined.to_parquet(OUT / "rns_fulltext_universe.parquet", index=False)
print(f"\n=== FETCH COMPLETE in {(time.time()-t0)/60:.0f} min ===")
print(f"New fetched: {len(new)} | total corpus: {len(combined)}")
print("DONE")

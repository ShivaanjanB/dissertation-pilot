"""
Shape 3 machine-leg: RNS announcement filter + full-text fetcher.

Pipeline position: runs AFTER pilot_rns_investegate.py has collected the
announcement INDEX (data_intermediate/pilot_rns_index.parquet). This script:

  1. FILTER: classify each indexed announcement by RNS type using a frozen
     category whitelist, keeping only information-bearing disclosures and
     dropping routine mechanical filings. The whitelist is an explicit,
     documented methodological choice (see WHITELIST below) and is frozen
     BEFORE any returns are examined, per the preregistration plan.

  2. FETCH: for kept announcements, download the full announcement page and
     extract ONLY the original RNS body (.news-window .fr-view-element),
     deliberately excluding Investegate's AI-generated summary block so the
     LLM scores original disclosure text, never another model's summary.

Confirmed structure (verified 2026-08 on live Investegate pages):
  - Announcement page ~86 KB, plain HTML, no Cloudflare on individual pages.
  - Original body container: .news-window .fr-view-element (clean, unobfuscated).
  - AI summary lives in a separate .ai-summary* block — NOT extracted.

Output: data_intermediate/rns_fulltext.parquet with one row per kept
announcement, containing the original body text + metadata + a content hash,
ready for the scoring stage.

Robots/ethics: only /announcement/ and /company/ paths are hit (both permitted;
/search-company is NOT used). 2.5s delay, honest User-Agent, immutable cache.

Run:  python fetch_rns_fulltext.py
Requires: pip install requests beautifulsoup4 pandas pyarrow python-dateutil
"""

import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ============================ FROZEN FILTER ================================= #
# Information-bearing RNS announcement types to KEEP. Matching is done on the
# lowercased headline. This whitelist is the study's relevance rule: it is
# defined here, frozen before returns are examined, and documented in the
# methodology chapter. Rationale grouped by category.
#
# NOTE ON DESIGN: this is the "Option B" filter-then-score approach. The
# alternative (score everything, let the LLM zero out routine filings) is
# recorded in the decision log as considered and rejected on cost/noise grounds.

WHITELIST_PATTERNS = {
    # --- Periodic financial performance (core price-sensitive) ---
    "results": r"\b(final results|interim results|half[- ]year(ly)? results|"
               r"quarterly results|q[1-4] results|full[- ]year results|"
               r"annual results|preliminary results|trading (statement|update)|"
               r"pre[- ]close (trading )?update|interim management statement)\b",
    # --- Forward guidance / material operational news ---
    "guidance_ops": r"\b(profit warning|trading (ahead|below)|guidance|"
                    r"contract (win|award)|major contract|significant contract|"
                    r"strategic (update|review)|business update|operational update)\b",
    # --- Corporate actions / M&A / structure ---
    "corporate_action": r"\b(acquisition|disposal|merger|takeover|offer for|"
                        r"recommended (cash )?offer|scheme of arrangement|"
                        r"tender offer|joint venture|demerger|spin[- ]off|"
                        r"rule 2\.7|firm offer|possible offer)\b",
    # --- Capital / financing decisions with directional content ---
    "capital": r"\b(rights issue|placing|share (issue|placement|subscription)|"
               r"open offer|dividend (declaration|increase|cut|suspension)|"
               r"share buyback programme|capital (raise|return)|"
               r"refinancing|debt issuance|bond issue)\b",
    # --- Governance changes that move prices ---
    "governance": r"\b(board change|(chief executive|ceo|cfo|chair(man)?|"
                  r"finance director) (appoint|resign|step|depart)|"
                  r"directorate change|management change|"
                  r"appointment of (ceo|cfo|chair))\b",
    # --- Regulatory / legal materiality ---
    "regulatory": r"\b(regulatory (approval|decision)|fca|cma|investigation|"
                  r"litigation|legal proceedings|fine|sanction|"
                  r"approval (of|for)|clinical trial|phase [1-3]|"
                  r"drug approval|marketing authorisation)\b",
}

# Routine mechanical filings to DROP even if a whitelist word appears loosely.
# These are the noise that flooded the pilot (esp. for banks like Barclays).
BLOCKLIST_PATTERN = re.compile(
    r"\b(transaction in own shares|total voting rights|holding\(s\) in company|"
    r"tr-1|form 8\.[35]|net asset value|nav|block (admission|listing) "
    r"(application|update)|admission to trading|issue of (equity|debt)|"
    r"director/pdmr shareholding|pdmr|dividend record date|"
    r"temporary suspension|price monitoring|statement re share price|"
    r"publication of (final terms|prospectus|supplement)|final terms|"
    r"notification of (major )?holdings|company secretary change|"
    r"result of (block )?listing)\b",
    re.I,
)

WHITELIST_COMBINED = re.compile("|".join(p for p in WHITELIST_PATTERNS.values()), re.I)

# ---------------------------- configuration -------------------------------- #

BASE = "https://www.investegate.co.uk"
REQUEST_DELAY_SECONDS = 2.5
MIN_BODY_CHARS = 200          # skip pages whose body is suspiciously short
HEADERS = {
    "User-Agent": (
        "WarwickMScDissertationPilot/0.1 (academic research; "
        "contact: u5734960@live.warwick.ac.uk)"
    )
}

ROOT = Path(__file__).resolve().parents[1]
INDEX_PARQUET = ROOT / "data_intermediate" / "pilot_rns_index.parquet"
RAW_DIR = ROOT / "data_raw" / "rns_investegate" / "articles"
OUT_DIR = ROOT / "data_intermediate"
LOG_DIR = ROOT / "docs" / "logs"
for d in (RAW_DIR, OUT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def log_error(msg: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_DIR / "error_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(f"- {stamp} {msg}\n")
    print(f"[error] {msg}")


# ------------------------------- FILTER ------------------------------------ #

def classify(title: str) -> tuple[bool, str]:
    """Return (keep, category). Blocklist wins over whitelist on conflict."""
    t = (title or "").lower()
    if BLOCKLIST_PATTERN.search(t):
        return False, "routine"
    for cat, pat in WHITELIST_PATTERNS.items():
        if re.search(pat, t, re.I):
            return True, cat
    return False, "unmatched"


# ------------------------------- FETCH ------------------------------------- #

def fetch_article(url: str, announcement_id: str) -> str | None:
    cache = RAW_DIR / f"{announcement_id}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    try:
        resp = SESSION.get(url, timeout=30)
        if resp.status_code != 200:
            log_error(f"article {announcement_id}: HTTP {resp.status_code}")
            return None
        cache.write_text(resp.text, encoding="utf-8")
        time.sleep(REQUEST_DELAY_SECONDS)
        return resp.text
    except requests.RequestException as exc:
        log_error(f"article {announcement_id}: {exc}")
        return None


def extract_body(html: str) -> str | None:
    """
    Extract ONLY the original RNS body. Confirmed container:
    .news-window .fr-view-element . We explicitly do not read any .ai-summary
    block, so the AI-generated summary never enters the corpus.
    """
    soup = BeautifulSoup(html, "html.parser")

    # defensively drop any ai-summary node if it somehow sits inside our target
    for ai in soup.select("[class*='ai-summary']"):
        ai.decompose()

    body = soup.select_one(".news-window .fr-view-element") or soup.select_one(
        ".fr-view-element"
    )
    if body is None:
        return None
    text = body.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)  # tidy whitespace
    return text or None


# --------------------------------- main ------------------------------------ #

def main() -> None:
    if not INDEX_PARQUET.exists():
        print(f"Index not found at {INDEX_PARQUET}. Run pilot_rns_investegate.py first.")
        return

    idx = pd.read_parquet(INDEX_PARQUET)
    print(f"Loaded {len(idx)} indexed announcements.")

    # --- apply frozen filter ---
    keep_flags, cats = zip(*(classify(t) for t in idx["title"]))
    idx = idx.assign(keep=keep_flags, category=cats)
    kept = idx[idx["keep"]].copy()

    print("\n=== FILTER SUMMARY (per firm) ===")
    summary = (
        idx.groupby("code")
        .agg(indexed=("title", "count"), kept=("keep", "sum"))
        .reset_index()
    )
    print(summary.to_string(index=False))
    print("\n=== KEPT BY CATEGORY ===")
    print(kept["category"].value_counts().to_string())
    print(f"\nTotal kept for full-text fetch: {len(kept)} of {len(idx)}")

    # de-duplicate by announcement id (same story can list twice)
    kept = kept.dropna(subset=["announcement_id"]).drop_duplicates("announcement_id")

    # --- fetch full text for kept announcements ---
    records = []
    for i, row in enumerate(kept.itertuples(index=False), 1):
        html = fetch_article(row.url, row.announcement_id)
        if html is None:
            continue
        body = extract_body(html)
        if not body or len(body) < MIN_BODY_CHARS:
            log_error(f"article {row.announcement_id}: body too short/missing "
                      f"({0 if not body else len(body)} chars)")
            continue
        records.append(
            {
                "code": row.code,
                "announcement_id": row.announcement_id,
                "category": row.category,
                "title": row.title,
                "timestamp_utc": row.timestamp_utc,
                "url": row.url,
                "body_text": body,
                "body_chars": len(body),
                "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            }
        )
        if i % 25 == 0:
            print(f"  fetched {i}/{len(kept)} ...")

    out = pd.DataFrame(records)
    if out.empty:
        print("No full-text records produced. Check selectors / errors log.")
        return
    out.to_parquet(OUT_DIR / "rns_fulltext.parquet", index=False)

    print("\n=== FULL-TEXT FETCH COMPLETE ===")
    print(f"Stored {len(out)} announcements with original RNS body.")
    print(f"Median body length: {int(out['body_chars'].median())} chars")
    print(f"Output: {OUT_DIR / 'rns_fulltext.parquet'}")

    with open(LOG_DIR / "results_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(
            f"\n## RNS filter+fetch {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
            f"Indexed: {len(idx)} | Kept after filter: {int(idx['keep'].sum())} | "
            f"Full-text fetched: {len(out)}\n\n"
            + summary.to_markdown(index=False)
            + "\n"
        )


if __name__ == "__main__":
    main()

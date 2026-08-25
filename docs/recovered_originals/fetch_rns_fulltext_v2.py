"""
Shape 3 machine-leg: RNS filter v2 + full-text fetch + smart truncation.

Supersedes fetch_rns_fulltext.py. Changes driven by pilot-corpus inspection
(all logged in decision_log.md):

  FILTER CHANGES
  - Whitelist WIDENED to catch real events the v1 regex missed, using the
    ACTUAL headline wording these firms use:
      * board changes phrased "<name> appointed CEO/CFO/chair" (not just
        "appointment of CEO")
      * terse results titles: "2024 Results", "2021 Full Year Results"
      * "Motor Finance Update" and similar named material updates
      * trading statements phrased "1Q25 Trading Statement"
  - Blocklist KEPT STRICT (it performed well): still drops Transaction in Own
    Shares, PDMR, TVR, Holdings, all Form 8.3/8.5 third-party dealing forms,
    block listing, final terms, prospectus supplements.
  - EXCLUDE_CODES: Barclays (BARC) dropped. Its index is shallow AND dominated
    by Takeover-Panel Form 38.5 dealings in OTHER companies (e.g. DCC PLC),
    which contaminate own-firm event identification. Documented exclusion.
  - EQS non-RNS wire items flagged (source_wire column) so you can include or
    exclude them explicitly; default excludes to keep a pure-RNS corpus.

  BODY TRUNCATION (new)
  - RNS narrative leads; tables/boilerplate trail. We keep a leading window cut
    at a paragraph boundary, sized by category:
      results/guidance -> up to ~6000 chars (more narrative up front)
      everything else  -> up to ~3500 chars
  - Full untruncated body is still stored (body_text_full) for audit; the
    scorer consumes body_text_scored. Multi-part results ("Part 1 of 2") keep
    only Part 1 by default (the narrative half).

Run:  python fetch_rns_fulltext_v2.py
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

# ============================ FROZEN FILTER v2 ============================== #

EXCLUDE_CODES = {"BARC"}          # documented exclusion (see module docstring)
INCLUDE_EQS_WIRE = False          # keep corpus pure-RNS by default

# Widened whitelist. Patterns matched on lowercased headline.
WHITELIST_PATTERNS = {
    "results": (
        r"\b(final results|interim results|half[- ]?year(ly)? results|"
        r"quarterly results|q[1-4]\s*results|[1-4]q\d{2}\b|full[- ]year results|"
        r"annual results|preliminary results|"
        r"\d{4}\s+results|results\s+for|"                 # '2024 Results'
        r"trading (statement|update)|"
        r"[1-4]q\d{2}.*trading statement|"                # '1Q25 Trading Statement'
        r"pre[- ]close (trading )?update|"
        r"interim management statement)\b"
    ),
    "guidance_ops": (
        r"\b(profit warning|profit (ahead|below)|trading (ahead|below|in line)|"
        r"guidance|outlook|contract (win|award|extension)|major contract|"
        r"significant contract|strategic (update|review|report)|"
        r"business update|operational update|"
        r"motor finance|"                                 # named material issue
        r"regulatory (provision|charge)|remediation|redress)\b"
    ),
    "corporate_action": (
        r"\b(acquisition|disposal|merger|takeover|offer for|"
        r"recommended (cash )?offer|scheme of arrangement|"
        r"tender offer|exchange offer|joint venture|demerger|spin[- ]?off|"
        r"rule 2\.7|firm offer|possible offer|"
        r"consent solicitation|repurchase offer)\b"
    ),
    "capital": (
        r"\b(rights issue|placing|share (issue|placement|subscription)|"
        r"open offer|dividend (declaration|increase|cut|suspension|per share)|"
        r"(commencement of )?share buyback( programme)?|"
        r"capital (raise|return|reduction)|"
        r"refinancing|debt issuance|bond issue|notes? offering)\b"
    ),
    "governance": (
        r"\b((chief executive|ceo|cfo|chair(man)?|"
        r"finance director|non[- ]exec(utive)?( director)?) "
        r"(appoint|resign|step down|steps down|depart|join)|"
        r"\bappoint(s|ed|ment)?\b.*\b(ceo|cfo|chair|chief exec|"
        r"finance director|non[- ]exec)|"                 # '<name> appointed CEO'
        r"\b(ceo|cfo|chair|chief exec).*\bappoint|"       # 'appointed ... CEO' order
        r"directorate change|board (change|appointment|"
        r"change to.*board)|management change)\b"
    ),
    "regulatory": (
        r"\b(regulatory (approval|decision|provision)|fca|cma|pra|"
        r"investigation|litigation|legal proceedings|fine|sanction|"
        r"(regulatory |marketing )?approval (of|for)|"
        r"clinical trial|phase [1-3]|topline|top[- ]line (data|results)|"
        r"drug approval|marketing authorisation|fda|ema|chmp)\b"
    ),
}
WHITELIST_COMBINED = re.compile("|".join(WHITELIST_PATTERNS.values()), re.I)

# Strict blocklist (unchanged, performs well). Wins over whitelist on conflict.
BLOCKLIST_PATTERN = re.compile(
    r"\b(transaction in own shares|total voting rights|holding\(s\) in company|"
    r"tr-1|form\s*8\.[35]|form\s*38\.5|form\s*8\.5\s*ept|"
    r"net asset value|^nav\b|block (admission|listing)|admission to trading|"
    r"director/pdmr( shareholding)?|\bpdmr\b|dividend record date|"
    r"temporary suspension|price monitoring extension|statement re share price|"
    r"publication of (final terms|prospectus|suppl|base prospectus)|"
    r"final terms|suppl\.?prospcts|"
    r"notification of (major )?holdings|company secretary( change)?|"
    r"result of (block )?listing|director declaration|"
    r"holdings? in company|net asset value)\b",
    re.I,
)

EQS_PATTERN = re.compile(r"\beqs[- ](news|adhoc)\b", re.I)

# Truncation windows by category (chars). Cut at nearest paragraph break after.
TRUNC_LONG = 6000     # results, guidance
TRUNC_SHORT = 3500    # everything else
LONG_CATS = {"results", "guidance_ops"}

# ---------------------------- configuration -------------------------------- #

BASE = "https://www.investegate.co.uk"
REQUEST_DELAY_SECONDS = 2.5
MIN_BODY_CHARS = 200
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

def classify(title: str, code: str) -> tuple[bool, str, str]:
    """Return (keep, category, source_wire)."""
    t = (title or "").lower()
    wire = "EQS" if EQS_PATTERN.search(t) else "RNS"
    if code in EXCLUDE_CODES:
        return False, "excluded_firm", wire
    if wire == "EQS" and not INCLUDE_EQS_WIRE:
        return False, "eqs_excluded", wire
    if BLOCKLIST_PATTERN.search(t):
        return False, "routine", wire
    # multi-part results: keep Part 1, drop later parts (narrative is in Part 1)
    if re.search(r"part\s*[2-9]\s*of\s*\d", t):
        return False, "later_part", wire
    for cat, pat in WHITELIST_PATTERNS.items():
        if re.search(pat, t, re.I):
            return True, cat, wire
    return False, "unmatched", wire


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
    soup = BeautifulSoup(html, "html.parser")
    for ai in soup.select("[class*='ai-summary']"):
        ai.decompose()
    body = soup.select_one(".news-window .fr-view-element") or soup.select_one(
        ".fr-view-element"
    )
    if body is None:
        return None
    text = body.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text or None


def truncate_body(text: str, category: str) -> str:
    """Keep a leading window, cut at the next paragraph break after the target."""
    target = TRUNC_LONG if category in LONG_CATS else TRUNC_SHORT
    if len(text) <= target:
        return text
    # find next paragraph boundary at or after target, else hard cut
    tail = text[target:]
    brk = tail.find("\n\n")
    cut = target + brk if brk != -1 and brk < 1500 else target
    return text[:cut].rstrip() + "\n\n[...truncated for scoring; full text retained in body_text_full...]"


# --------------------------------- main ------------------------------------ #

def main() -> None:
    if not INDEX_PARQUET.exists():
        print(f"Index not found at {INDEX_PARQUET}. Run pilot_rns_investegate.py first.")
        return

    idx = pd.read_parquet(INDEX_PARQUET)
    print(f"Loaded {len(idx)} indexed announcements.")

    results = [classify(t, c) for t, c in zip(idx["title"], idx["code"])]
    keep_flags, cats, wires = zip(*results)
    idx = idx.assign(keep=keep_flags, category=cats, source_wire=wires)
    kept = idx[idx["keep"]].copy()

    print("\n=== FILTER v2 SUMMARY (per firm) ===")
    summary = (
        idx.groupby("code")
        .agg(indexed=("title", "count"), kept=("keep", "sum"))
        .reset_index()
    )
    print(summary.to_string(index=False))
    print("\n=== KEPT BY CATEGORY ===")
    print(kept["category"].value_counts().to_string())
    print("\n=== WHY DROPPED (reasons) ===")
    print(idx[~idx["keep"]]["category"].value_counts().to_string())
    print(f"\nTotal kept for full-text fetch: {len(kept)} of {len(idx)}")

    kept = kept.dropna(subset=["announcement_id"]).drop_duplicates("announcement_id")

    records = []
    for i, row in enumerate(kept.itertuples(index=False), 1):
        html = fetch_article(row.url, row.announcement_id)
        if html is None:
            continue
        body_full = extract_body(html)
        if not body_full or len(body_full) < MIN_BODY_CHARS:
            log_error(f"article {row.announcement_id}: body too short/missing")
            continue
        body_scored = truncate_body(body_full, row.category)
        records.append(
            {
                "code": row.code,
                "announcement_id": row.announcement_id,
                "category": row.category,
                "source_wire": row.source_wire,
                "title": row.title,
                "timestamp_utc": row.timestamp_utc,
                "url": row.url,
                "body_text_scored": body_scored,
                "body_text_full": body_full,
                "scored_chars": len(body_scored),
                "full_chars": len(body_full),
                "was_truncated": len(body_full) > len(body_scored),
                "body_sha256": hashlib.sha256(body_full.encode("utf-8")).hexdigest(),
            }
        )
        if i % 25 == 0:
            print(f"  fetched {i}/{len(kept)} ...")

    out = pd.DataFrame(records)
    if out.empty:
        print("No full-text records produced. Check selectors / errors log.")
        return
    out.to_parquet(OUT_DIR / "rns_fulltext_v2.parquet", index=False)

    print("\n=== FULL-TEXT FETCH v2 COMPLETE ===")
    print(f"Stored {len(out)} announcements.")
    print(f"Truncated (long docs shortened for scoring): {int(out['was_truncated'].sum())}")
    print(f"Median scored length: {int(out['scored_chars'].median())} chars "
          f"(was median full: {int(out['full_chars'].median())})")
    print("\nPer-firm final counts:")
    print(out.groupby("code").size().to_string())
    print(f"\nOutput: {OUT_DIR / 'rns_fulltext_v2.parquet'}")

    with open(LOG_DIR / "results_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(
            f"\n## RNS filter+fetch v2 {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
            f"Kept: {len(kept)} | Full-text: {len(out)} | "
            f"Truncated: {int(out['was_truncated'].sum())}\n\n"
            + summary.to_markdown(index=False)
            + "\n"
        )


if __name__ == "__main__":
    main()

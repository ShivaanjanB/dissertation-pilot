"""
Forum pilot: London South East ShareChat scraper (ten-firm feasibility gate).

Purpose (Stage: Forum pilot, first kill switch):
  For each pilot ticker, page backwards through the ShareChat board and record
  (a) how far back post history goes, (b) posts per firm-month, (c) whether
  timestamps and thread mapping are clean. Raw HTML is cached immutably so the
  site is hit exactly once per page, ever.

Gate criteria (write the go / narrow / abort decision to the decision log):
  PROCEED : history reaches Jan 2022 and median relevant-post count per
            firm-month >= threshold for most pilot names
  NARROW  : history is deep enough only for high-chat names -> restrict universe
  ABORT   : history shallow across the board -> kill platform-retail leg

Run:  python pilot_sharechat.py
Requires: pip install requests beautifulsoup4 pandas python-dateutil
"""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser

# ----------------------------- configuration ------------------------------- #

PILOT_TICKERS = {
    # ticker on lse.co.uk : (company label, stratum)
    "LLOY": ("Lloyds", "high"),
    "BP.":  ("BP", "high"),
    "RR.":  ("Rolls-Royce", "high"),
    "BARC": ("Barclays", "high"),
    "VOD":  ("Vodafone", "high"),
    "TSCO": ("Tesco", "medium"),
    "AZN":  ("AstraZeneca", "medium"),
    "SGE":  ("Sage", "medium"),
    "CRDA": ("Croda", "low"),
    "SMIN": ("Smiths Group", "low"),
}

BASE_URL = "https://www.lse.co.uk/ShareChat.html"
TARGET_EARLIEST = datetime(2022, 1, 1, tzinfo=timezone.utc)  # dissertation window start
MAX_PAGES_PER_TICKER = 400          # hard safety cap for the pilot
REQUEST_DELAY_SECONDS = 2.5         # polite rate limit, do not lower
HEADERS = {
    "User-Agent": (
        "WarwickMScDissertationPilot/0.1 (academic research; "
        "contact: YOUR_WARWICK_EMAIL_HERE)"
    )
}

RAW_DIR = Path(__file__).resolve().parents[1] / "data_raw" / "sharechat"
OUT_DIR = Path(__file__).resolve().parents[1] / "data_intermediate"
LOG_DIR = Path(__file__).resolve().parents[1] / "docs" / "logs"
for d in (RAW_DIR, OUT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# ------------------------------- utilities --------------------------------- #

def log_error(msg: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_DIR / "error_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(f"- {stamp} {msg}\n")
    print(f"[error] {msg}")


def hash_user(username: str) -> str:
    """Pseudonymise usernames at ingestion. Raw names never leave data_raw."""
    return hashlib.sha256(("lse:" + username.strip().lower()).encode()).hexdigest()[:16]


def fetch_page(ticker: str, page: int) -> str | None:
    """Fetch one board page, using the immutable raw cache if present."""
    safe_ticker = ticker.replace(".", "_")
    cache_file = RAW_DIR / f"{safe_ticker}_p{page:04d}.html"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")

    # NOTE: pagination parameter needs a one-time probe. Try ?page=N first;
    # if page 2 returns identical content to page 1, inspect the pagination
    # links in the saved HTML and update PARAM_NAME accordingly.
    params = {"ShareTicker": ticker, "page": page}
    try:
        resp = SESSION.get(BASE_URL, params=params, timeout=30)
        if resp.status_code != 200:
            log_error(f"{ticker} page {page}: HTTP {resp.status_code}")
            return None
        cache_file.write_text(resp.text, encoding="utf-8")
        time.sleep(REQUEST_DELAY_SECONDS)
        return resp.text
    except requests.RequestException as exc:
        log_error(f"{ticker} page {page}: {exc}")
        return None


def parse_timestamp(raw: str, fetched_at: datetime) -> datetime | None:
    """Board shows 'Today 14:11', 'Yesterday 09:30', or '12 Jul 2026 17:44'."""
    raw = raw.strip()
    try:
        if raw.lower().startswith("today"):
            t = dtparser.parse(raw[5:].strip()).time()
            return datetime.combine(fetched_at.date(), t, tzinfo=timezone.utc)
        if raw.lower().startswith("yesterday"):
            t = dtparser.parse(raw[9:].strip()).time()
            return datetime.combine(fetched_at.date(), t, tzinfo=timezone.utc) - pd.Timedelta(days=1)
        return dtparser.parse(raw, dayfirst=True).replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError):
        return None


def parse_board_page(html: str, ticker: str, fetched_at: datetime) -> list[dict]:
    """
    Extract posts from one board page.

    The board renders each post as a block containing: a profile link
    (username), 'Member since', 'Posts:', 'Price:' (share price at post time),
    a thread-title link into ShareChat.html?...&thread=GUID, a timestamp, and
    the post body. Selectors below are written defensively; after the first
    cached page exists, open it and tighten them, then re-run (cache means no
    extra requests).
    """
    soup = BeautifulSoup(html, "html.parser")
    posts = []

    # Thread links carry a GUID; each post block contains exactly one.
    for thread_link in soup.find_all("a", href=re.compile(r"thread=[0-9A-Fa-f-]{36}")):
        if "reply=true" in thread_link.get("href", ""):
            continue  # skip the Reply button, keep the title link
        block = thread_link
        # climb to the enclosing post container
        for _ in range(6):
            if block.parent is None:
                break
            block = block.parent
            text = block.get_text(" ", strip=True)
            if "Member since" in text and "Posts:" in text:
                break
        else:
            continue

        text = block.get_text("\n", strip=True)

        user_link = block.find("a", href=re.compile(r"/profiles/"))
        username = user_link.get_text(strip=True) if user_link else None

        m_price = re.search(r"Price:\s*([\d.,]+)", text)
        m_time = re.search(
            r"(Today \d{1,2}:\d{2}|Yesterday \d{1,2}:\d{2}|\d{1,2} \w{3} \d{4} \d{1,2}:\d{2})",
            text,
        )
        ts = parse_timestamp(m_time.group(1), fetched_at) if m_time else None

        thread_guid = re.search(r"thread=([0-9A-Fa-f-]{36})", thread_link["href"]).group(1)

        # crude body extraction: text after the timestamp line, before 'Reply'
        body = None
        if m_time:
            after = text.split(m_time.group(1), 1)[-1]
            body = after.split("\nReply", 1)[0].strip() or None

        if username and ts:
            posts.append(
                {
                    "ticker": ticker,
                    "post_ts_utc": ts.isoformat(),
                    "thread_guid": thread_guid,
                    "thread_title": thread_link.get_text(strip=True),
                    "hashed_user_id": hash_user(username),
                    "price_at_post": m_price.group(1) if m_price else None,
                    "raw_text": body,
                }
            )
    return posts


# --------------------------------- main ------------------------------------ #

def run_ticker(ticker: str) -> pd.DataFrame:
    fetched_at = datetime.now(timezone.utc)
    all_posts, prev_first_guid = [], None

    for page in range(1, MAX_PAGES_PER_TICKER + 1):
        html = fetch_page(ticker, page)
        if html is None:
            break
        posts = parse_board_page(html, ticker, fetched_at)
        if not posts:
            log_error(f"{ticker} page {page}: 0 posts parsed, check selectors/pagination")
            break
        # detect pagination that isn't advancing (same first post as last page)
        if posts[0]["thread_guid"] == prev_first_guid and page > 1:
            log_error(f"{ticker} page {page}: pagination not advancing, probe param name")
            break
        prev_first_guid = posts[0]["thread_guid"]
        all_posts.extend(posts)

        earliest = min(dtparser.isoparse(p["post_ts_utc"]) for p in posts)
        print(f"{ticker} p{page}: {len(posts)} posts, earliest {earliest.date()}")
        if earliest < TARGET_EARLIEST:
            print(f"{ticker}: reached target window start, stopping")
            break

    return pd.DataFrame(all_posts)


def main() -> None:
    frames, gate_rows = [], []
    for ticker, (label, stratum) in PILOT_TICKERS.items():
        print(f"\n=== {ticker} ({label}, {stratum}) ===")
        df = run_ticker(ticker)
        if df.empty:
            gate_rows.append({"ticker": ticker, "stratum": stratum, "posts": 0})
            continue
        df["post_ts_utc"] = pd.to_datetime(df["post_ts_utc"], utc=True)
        df["month"] = df["post_ts_utc"].dt.to_period("M").astype(str)
        frames.append(df)

        monthly = df.groupby("month").size()
        gate_rows.append(
            {
                "ticker": ticker,
                "stratum": stratum,
                "posts": len(df),
                "unique_users": df["hashed_user_id"].nunique(),
                "earliest_post": str(df["post_ts_utc"].min().date()),
                "months_covered": monthly.shape[0],
                "median_posts_per_month": float(monthly.median()),
                "months_below_5_posts": int((monthly < 5).sum()),
            }
        )

    if frames:
        panel = pd.concat(frames, ignore_index=True)
        panel.to_parquet(OUT_DIR / "pilot_sharechat_posts.parquet", index=False)

    gate = pd.DataFrame(gate_rows)
    gate.to_csv(OUT_DIR / "pilot_forum_gate_report.csv", index=False)
    print("\n=== FORUM PILOT GATE REPORT ===")
    print(gate.to_string(index=False))
    print(
        "\nDecision rule: PROCEED if earliest_post <= 2022-01 and "
        "median_posts_per_month is workable for most names; NARROW if only "
        "high-chat names pass; ABORT if history is shallow everywhere. "
        "Write the decision to docs/logs/decision_log.md."
    )

    with open(LOG_DIR / "results_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(
            f"\n## Forum pilot run {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
            + gate.to_markdown(index=False)
            + "\n"
        )


if __name__ == "__main__":
    main()

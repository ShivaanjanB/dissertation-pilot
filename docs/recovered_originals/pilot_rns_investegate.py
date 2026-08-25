"""
Shape 3 machine-leg pilot: Investegate RNS collector (the data leg).

Confirmed page structure (verified 2026-08, live LLOY page):
  Company index:  https://www.investegate.co.uk/company/<CODE>
    - Plain HTML <table>: columns Date | Time | Source | Announcement
    - Date like '09 Jun 2026', Time like '05:51 PM', Source 'RNS', and a link
      to /announcement/rns/<slug>/<title-slug>/<id>
    - Pagination via ?page=N ; footer states 'Showing X to Y of Z results'
  Announcement page: /announcement/rns/<slug>/<title>/<id>  (full RNS text)

This pilot collects the INDEX (metadata) for the ten pilot firms across a
bounded set of pages and reports: announcements per firm, per-month coverage,
timestamp cleanliness, and headline-type mix. It does NOT yet fetch full
article bodies (that's the next stage once the gate passes) and it does NOT
touch /search-company (disallowed by robots.txt).

IMPORTANT ethics/robots notes baked in:
  - robots.txt disallows /search-company and some /ad, /ui, /callback paths.
    We only hit /company/<CODE> which is permitted.
  - 2.5s delay per request; honest User-Agent with your contact email.
  - Every raw page cached immutably under data_raw/rns_investegate.

Run:  python pilot_rns_investegate.py
Requires: pip install requests beautifulsoup4 pandas python-dateutil tabulate
"""

import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser

# --------------------------- configuration --------------------------------- #

# Investegate company CODE per pilot firm. For most FTSE 100 names the equity
# ticker IS the code, but VERIFY each on the site first: some firms resolve to
# subsidiary codes (e.g. Lloyds debt entities YX45/88CS are NOT the LLOY equity).
# The pilot prints the page <h1> so you can confirm each code maps to the
# expected company before trusting the numbers.
PILOT_FIRMS = {
    "LLOY": "Lloyds Banking Group",
    "BP.": "BP",           # NOTE: verify — code may be 'BP.' or 'BP'
    "RR.": "Rolls-Royce",  # NOTE: verify code
    "BARC": "Barclays",
    "VOD": "Vodafone",
    "TSCO": "Tesco",
    "AZN": "AstraZeneca",
    "SGE": "Sage",
    "CRDA": "Croda",
    "SMIN": "Smiths Group",
}

BASE = "https://www.investegate.co.uk"
MAX_PAGES_PER_FIRM = 40          # pilot cap; 40 pages x 50 = up to 2000 anns/firm
REQUEST_DELAY_SECONDS = 2.5      # polite; do not lower
WINDOW_START = datetime(2022, 1, 1, tzinfo=timezone.utc)  # stop paging past this

HEADERS = {
    "User-Agent": (
        "WarwickMScDissertationPilot/0.1 (academic research; "
        "contact: u5734960@live.warwick.ac.uk)"
    )
}

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw" / "rns_investegate"
OUT_DIR = ROOT / "data_intermediate"
LOG_DIR = ROOT / "docs" / "logs"
for d in (RAW_DIR, OUT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# Information-bearing vs routine administrative headline types. This is a
# FIRST-PASS filter you will refine and document; it does not drop anything in
# the pilot, it just tags rows so the gate report shows the mix.
ROUTINE_PATTERNS = re.compile(
    r"transaction in own shares|total voting rights|director/pdmr|"
    r"holding\(s\) in company|block admission|admission to trading|"
    r"net asset value|form 8|rule 8|final terms|publication of",
    re.I,
)

# --------------------------------- helpers --------------------------------- #

def log_error(msg: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_DIR / "error_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(f"- {stamp} {msg}\n")
    print(f"[error] {msg}")


def fetch_index_page(code: str, page: int) -> str | None:
    safe = code.replace(".", "_").replace("/", "_")
    cache = RAW_DIR / f"{safe}_p{page:03d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    url = f"{BASE}/company/{code}" + ("" if page == 1 else f"?page={page}")
    try:
        resp = SESSION.get(url, timeout=30)
        if resp.status_code != 200:
            log_error(f"{code} p{page}: HTTP {resp.status_code}")
            return None
        cache.write_text(resp.text, encoding="utf-8")
        time.sleep(REQUEST_DELAY_SECONDS)
        return resp.text
    except requests.RequestException as exc:
        log_error(f"{code} p{page}: {exc}")
        return None


def parse_h1(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    return h1.get_text(" ", strip=True) if h1 else ""


def parse_total_results(html: str) -> int | None:
    m = re.search(r"Showing\s+[\d,]+\s+to\s+[\d,]+\s+of\s+([\d,]+)\s+results", html)
    return int(m.group(1).replace(",", "")) if m else None


def parse_index_rows(html: str, code: str) -> list[dict]:
    """
    Parse the announcements table. Each data row has 4 cells:
    Date, Time, Source, Announcement(link). We locate rows by finding links to
    /announcement/ and reading the three preceding cells in the same row.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        link = tr.find("a", href=re.compile(r"/announcement/"))
        if not link:
            continue
        cells = tr.find_all(["td", "th"])
        if len(cells) < 4:
            continue
        date_txt = cells[0].get_text(strip=True)
        time_txt = cells[1].get_text(strip=True)
        source_txt = cells[2].get_text(strip=True)
        title = link.get_text(strip=True)
        href = link["href"]
        url = href if href.startswith("http") else BASE + href

        ts = None
        try:
            ts = dtparser.parse(f"{date_txt} {time_txt}", dayfirst=True).replace(
                tzinfo=timezone.utc
            )
        except (ValueError, OverflowError):
            pass

        m_id = re.search(r"/(\d+)$", url)
        rows.append(
            {
                "code": code,
                "date_raw": date_txt,
                "time_raw": time_txt,
                "source": source_txt,
                "title": title,
                "announcement_id": m_id.group(1) if m_id else None,
                "url": url,
                "timestamp_utc": ts.isoformat() if ts else None,
                "is_routine": bool(ROUTINE_PATTERNS.search(title)),
            }
        )
    return rows


# ---------------------------------- main ----------------------------------- #

def run_firm(code: str, expected_name: str) -> pd.DataFrame:
    all_rows, confirmed_name, total = [], None, None
    for page in range(1, MAX_PAGES_PER_FIRM + 1):
        html = fetch_index_page(code, page)
        if html is None:
            break
        if page == 1:
            soup = BeautifulSoup(html, "html.parser")
            confirmed_name = parse_h1(soup)
            total = parse_total_results(html)
            print(f"{code}: page H1 = {confirmed_name!r} | total results = {total}")
            # sanity check the code maps to the right company
            if expected_name.split()[0].lower() not in confirmed_name.lower():
                log_error(
                    f"{code}: H1 {confirmed_name!r} does not match expected "
                    f"{expected_name!r} — CHECK THE CODE before trusting data"
                )
        rows = parse_index_rows(html, code)
        if not rows:
            log_error(f"{code} p{page}: 0 rows parsed — check table selectors")
            break
        all_rows.extend(rows)

        earliest = min(
            (dtparser.isoparse(r["timestamp_utc"]) for r in rows if r["timestamp_utc"]),
            default=None,
        )
        print(f"{code} p{page}: {len(rows)} rows"
              + (f", earliest {earliest.date()}" if earliest else ""))
        if earliest and earliest < WINDOW_START:
            print(f"{code}: reached window start, stopping")
            break

    return pd.DataFrame(all_rows)


def main() -> None:
    frames, gate_rows = [], []
    for code, name in PILOT_FIRMS.items():
        print(f"\n=== {code} ({name}) ===")
        df = run_firm(code, name)
        if df.empty:
            gate_rows.append({"code": code, "name": name, "announcements": 0})
            continue
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        df["month"] = df["timestamp_utc"].dt.to_period("M").astype(str)
        frames.append(df)

        in_window = df[df["timestamp_utc"] >= WINDOW_START]
        monthly = in_window.groupby("month").size()
        substantive = in_window[~in_window["is_routine"]]
        gate_rows.append(
            {
                "code": code,
                "name": name,
                "announcements_total": len(df),
                "in_window": len(in_window),
                "substantive_in_window": len(substantive),
                "with_timestamp": int(df["timestamp_utc"].notna().sum()),
                "earliest": str(df["timestamp_utc"].min()),
                "latest": str(df["timestamp_utc"].max()),
                "months_covered": int(monthly.shape[0]),
                "median_subst_per_month": float(
                    substantive.groupby("month").size().median()
                ) if len(substantive) else 0.0,
            }
        )

    if frames:
        panel = pd.concat(frames, ignore_index=True)
        panel.to_parquet(OUT_DIR / "pilot_rns_index.parquet", index=False)

    gate = pd.DataFrame(gate_rows)
    gate.to_csv(OUT_DIR / "pilot_rns_gate_report.csv", index=False)
    print("\n=== RNS MACHINE-LEG GATE REPORT ===")
    print(gate.to_string(index=False))
    print(
        "\nRead: 'substantive_in_window' strips routine filings (buybacks, TVR, "
        "PDMR, admissions). PROCEED if every firm has clean timestamps and a "
        "workable median of substantive announcements per month; the routine/"
        "substantive split is a design choice to document. Write the decision "
        "to docs/logs/decision_log.md."
    )

    with open(LOG_DIR / "results_log_pilot.md", "a", encoding="utf-8") as f:
        f.write(
            f"\n## RNS machine-leg pilot {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
            + gate.to_markdown(index=False)
            + "\n"
        )


if __name__ == "__main__":
    main()

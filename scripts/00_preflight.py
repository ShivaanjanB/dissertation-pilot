"""
STEP 00: Pre-flight check. Run this BEFORE committing to the full rebuild.

The full rebuild is roughly twelve hours of wall clock and about $29. Almost
every way it fails is something that could have been caught in thirty seconds:
a missing key, an unreachable source, a laptop that sleeps at hour three, a disk
without room for 200,000 cached pages. This checks all of them first.

Nothing here writes data, spends money, or scrapes at volume. It makes one
request to Investegate and one connection attempt to WRDS.

    python scripts\\00_preflight.py

Exit code 0 means every blocking check passed.
"""
import importlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path.cwd()
OUT = ROOT / "data_intermediate"

# ~200k index pages plus ~7.7k article pages, cached as HTML.
ESTIMATED_CACHE_GB = 8

results = []


def check(label, ok, detail="", blocking=True):
    mark = "PASS" if ok else ("FAIL" if blocking else "WARN")
    print(f"  [{mark}] {label}" + (f"  -  {detail}" if detail else ""))
    results.append((label, ok, blocking))
    return ok


def section(title):
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


# --------------------------------------------------------------------------- #

def check_packages():
    section("1. Python environment")
    print(f"  interpreter: {sys.executable}")
    print(f"  version:     {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        check("Python 3.10 or newer", False, f"found {sys.version.split()[0]}")
    else:
        check("Python version", True, sys.version.split()[0])

    needed = {
        "pandas": "panels", "numpy": "everything", "pyarrow": "parquet",
        "requests": "scraping", "bs4": "scraping (beautifulsoup4)",
        "dateutil": "timestamp parsing", "linearmodels": "panel regressions",
        "statsmodels": "inference", "scipy": "tests", "sklearn": "Ledoit-Wolf",
        "matplotlib": "figures 5.1 and 5.2",
    }
    optional = {"wrds": "steps 01, 08, 09", "openai": "step 06",
                "transformers": "steps 07, 22", "torch": "steps 07, 22",
                "tabulate": "markdown tables"}

    for mod, why in needed.items():
        try:
            importlib.import_module(mod)
            check(f"import {mod}", True, why)
        except ImportError:
            check(f"import {mod}", False, f"needed for {why}  ->  pip install -r requirements.txt")
    for mod, why in optional.items():
        try:
            importlib.import_module(mod)
            check(f"import {mod}", True, why)
        except ImportError:
            check(f"import {mod}", False, f"needed for {why}", blocking=False)


def check_credentials():
    section("2. Credentials  (only you can supply these)")

    envp = ROOT / ".env"
    if not envp.exists():
        check(".env exists", False,
              "copy .env.example .env, then paste your key in")
    else:
        text = envp.read_text(encoding="utf-8")
        has_key = any(line.strip().startswith("OPENAI_API_KEY=")
                      and len(line.split("=", 1)[1].strip()) > 20
                      for line in text.splitlines())
        check(".env contains an OPENAI_API_KEY", has_key,
              "step 06 costs about $29 and cannot start without it")
        if has_key and "sk-your-key-here" in text:
            check("key is not the placeholder", False, "still the .env.example value")

    # WRDS stores credentials in a pgpass file after the first interactive login.
    home = Path.home()
    pgpass = [home / ".pgpass", home / "_pgpass",
              Path(os.environ.get("APPDATA", "")) / "postgresql" / "pgpass.conf"]
    found = [p for p in pgpass if p.exists()]
    check("WRDS credentials cached", bool(found),
          str(found[0]) if found
          else "step 01 will prompt for your WRDS password and cache it; "
               "run 01 interactively yourself first",
          blocking=False)


def check_sources():
    section("3. Sources reachable")
    try:
        import requests
        headers = {"User-Agent": "WarwickMScDissertation/1.0 (academic research; "
                                 "contact: u5734960@live.warwick.ac.uk)"}
        r = requests.get("https://www.investegate.co.uk/company/LLOY",
                         headers=headers, timeout=30)
        ok = r.status_code == 200
        check("Investegate reachable", ok, f"HTTP {r.status_code}")
        if ok:
            has_table = "/announcement/" in r.text
            check("announcement links present in the page", has_table,
                  "if this fails the site layout changed and "
                  "02_scrape_index.py needs new selectors")
    except Exception as exc:
        check("Investegate reachable", False, str(exc)[:70])

    try:
        import socket
        socket.create_connection(("wrds-pgdata.wharton.upenn.edu", 9737), timeout=15).close()
        check("WRDS host reachable", True, "wrds-pgdata.wharton.upenn.edu:9737")
    except Exception as exc:
        check("WRDS host reachable", False, str(exc)[:70], blocking=False)


def check_capacity():
    section("4. Machine capacity")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    check(f"disk space (need ~{ESTIMATED_CACHE_GB} GB for the HTML cache)",
          free_gb > ESTIMATED_CACHE_GB, f"{free_gb:.0f} GB free")

    if sys.platform == "win32":
        try:
            import subprocess
            out = subprocess.run(["powercfg", "/getactivescheme"],
                                 capture_output=True, text=True, timeout=10).stdout
            print(f"  power scheme: {out.strip()[:70]}")
        except Exception:
            pass
        print("  Steps 02 and 04 run unattended for about 9.5 hours. Stop the")
        print("  machine sleeping first:")
        print("    powercfg /change standby-timeout-ac 0")
        print("    powercfg /change monitor-timeout-ac 0")


def check_state():
    section("5. Current data state")
    artefacts = [
        ("universe_final.csv", "step 01", "gates step 02"),
        ("rns_index_universe.parquet", "step 02", "~5 hours"),
        ("rns_index_universe_kept.parquet", "step 03", "seconds"),
        ("rns_fulltext_universe.parquet", "step 04", "~4.5 hours"),
        ("machine_scores.jsonl", "step 06", "~$29"),
        ("baseline_scores.jsonl", "step 07", "~40 min"),
        ("returns_panel_universe.parquet", "step 08", "WRDS"),
        ("daily_returns.parquet", "step 09", "WRDS"),
    ]
    done = 0
    for name, step, note in artefacts:
        p = OUT / name
        if p.exists():
            size = p.stat().st_size / 1e6
            print(f"  [HAVE] {name:38s} {size:8.1f} MB   ({step})")
            done += 1
        else:
            print(f"  [ ]    {name:38s} {'':8s}     {step}, {note}")
    print(f"\n  {done} of {len(artefacts)} artefacts present.")
    if done == 0:
        print("  Nothing cached. This is a full rebuild: ~12 hours and ~$29.")
    else:
        print("  Steps 02, 04, 06 and 07 all resume from cache and never repeat work,")
        print("  so re-running is safe and only pays for what is missing.")


def main():
    print("PRE-FLIGHT CHECK  -  run before the full rebuild")
    print(f"project root: {ROOT}")
    if not (ROOT / "scripts").is_dir():
        raise SystemExit("\nRun this from the PROJECT ROOT, not from scripts/:\n"
                         "    python scripts\\00_preflight.py")

    check_packages()
    check_credentials()
    check_sources()
    check_capacity()
    check_state()

    section("VERDICT")
    blocking_failures = [lbl for lbl, ok, blk in results if not ok and blk]
    warnings = [lbl for lbl, ok, blk in results if not ok and not blk]
    if warnings:
        print(f"  {len(warnings)} warning(s) - non-blocking:")
        for w in warnings:
            print(f"    - {w}")
    if blocking_failures:
        print(f"\n  {len(blocking_failures)} BLOCKING failure(s):")
        for f in blocking_failures:
            print(f"    - {f}")
        print("\n  Fix these before starting. A twelve-hour run that dies at hour")
        print("  three because of a missing key is the expensive kind of mistake.")
        raise SystemExit(1)

    print("  All blocking checks passed. The rebuild can start.")
    print("\n  Order:")
    print("    1. python scripts\\01_resolve_tickers.py    (you - WRDS prompts for a password)")
    print("    2. python scripts\\02_scrape_index.py       (~5 h, unattended)")
    print("    3. python scripts\\03_filter_relevance.py   (seconds)")
    print("    4. python scripts\\04_fetch_fulltext.py     (~4.5 h, unattended)")
    print("    5. python scripts\\05_add_category.py       (seconds)")
    print("    6. python scripts\\06_score_machine.py      (~1 h, ~$29)")
    print("    7. python scripts\\07_score_baseline.py     (~40 min, free)")
    print("    8. .\\run_all.ps1 -Stage analysis           (the rest)")


if __name__ == "__main__":
    main()

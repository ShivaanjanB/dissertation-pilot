"""
STEP 3: Apply the FROZEN title-based relevance filter.

Keeps information-bearing disclosures (results, guidance, corporate actions,
capital events, board changes, regulatory/legal) and drops routine mechanical
filings (transactions in own shares, holdings notifications, TVR, PDMR,
listings, final terms). Frozen before returns were examined.

Audit (Appendix B): 77% precision (95% CI 70-83%), recall near 50%, with the
shortfall in the whitelist rather than the blocklist.

Input:  data_intermediate/rns_index_universe.parquet
Output: data_intermediate/rns_index_universe_kept.parquet  (~7,710 kept, 3.8%)
Runtime: seconds. Free.
"""
import re
from pathlib import Path

import pandas as pd

OUT = Path.cwd() / "data_intermediate"
idx = pd.read_parquet(OUT / "rns_index_universe.parquet")
print(f"Input: {len(idx)} announcements, {idx['code'].nunique()} firms")

EXCLUDE_CODES = {"BARC"}    # documented exclusion (pure investment-bank filings)

WHITELIST = re.compile("|".join([
    r"\b(final results|interim results|half[- ]?year(ly)? results|quarterly results|q[1-4]\s*results|[1-4]q\d{2}\b|full[- ]year results|annual results|preliminary results|\d{4}\s+results|results\s+for|trading (statement|update)|[1-4]q\d{2}.*trading statement|pre[- ]close (trading )?update|interim management statement)\b",
    r"\b(profit warning|profit (ahead|below)|trading (ahead|below|in line)|guidance|outlook|contract (win|award|extension)|major contract|significant contract|strategic (update|review|report)|business update|operational update|motor finance|regulatory (provision|charge)|remediation|redress)\b",
    r"\b(acquisition|disposal|merger|takeover|offer for|recommended (cash )?offer|scheme of arrangement|tender offer|exchange offer|joint venture|demerger|spin[- ]?off|rule 2\.7|firm offer|possible offer|consent solicitation|repurchase offer)\b",
    r"\b(rights issue|placing|share (issue|placement|subscription)|open offer|dividend (declaration|increase|cut|suspension|per share)|(commencement of )?share buyback( programme)?|capital (raise|return|reduction)|refinancing|debt issuance|bond issue|notes? offering)\b",
    r"\b((chief executive|ceo|cfo|chair(man)?|finance director|non[- ]exec(utive)?( director)?) (appoint|resign|step down|steps down|depart|join)|\bappoint(s|ed|ment)?\b.*\b(ceo|cfo|chair|chief exec|finance director|non[- ]exec)|\b(ceo|cfo|chair|chief exec).*\bappoint|directorate change|board (change|appointment|change to.*board)|management change)\b",
    r"\b(regulatory (approval|decision|provision)|fca|cma|pra|investigation|litigation|legal proceedings|fine|sanction|(regulatory |marketing )?approval (of|for)|clinical trial|phase [1-3]|topline|top[- ]line (data|results)|drug approval|marketing authorisation|fda|ema|chmp)\b",
]), re.I)

BLOCKLIST = re.compile(
    r"\b(transaction in own shares|total voting rights|holding\(s\) in company|tr-1|form\s*8\.[35]|"
    r"form\s*38\.5|form\s*8\.5\s*ept|net asset value|^nav\b|block (admission|listing)|"
    r"admission to trading|director/pdmr( shareholding)?|\bpdmr\b|dividend record date|"
    r"temporary suspension|price monitoring extension|statement re share price|"
    r"publication of (final terms|prospectus|suppl|base prospectus)|final terms|suppl\.?prospcts|"
    r"notification of (major )?holdings|company secretary( change)?|result of (block )?listing|"
    r"director declaration|holdings? in company)\b", re.I)


def classify(title, code):
    t = (title or "").lower()
    if code in EXCLUDE_CODES:
        return False
    if BLOCKLIST.search(t):
        return False
    if re.search(r"part\s*[2-9]\s*of\s*\d", t):   # multi-part filings: keep part 1 only
        return False
    return bool(WHITELIST.search(t))


idx["keep"] = [classify(t, c) for t, c in zip(idx["title"], idx["code"])]
kept = idx[idx["keep"]].copy()
kept.to_parquet(OUT / "rns_index_universe_kept.parquet", index=False)

print(f"\nKept: {len(kept)} of {len(idx)} ({100*len(kept)/len(idx):.1f}%)")
print(f"Firms with kept announcements: {kept['code'].nunique()}")
print(f"Full-text fetch estimate: ~{len(kept)*2.5/3600:.1f} hours")
print(f"GPT-4o scoring estimate:  ~${len(kept)*0.005:.0f}")
print("DONE")

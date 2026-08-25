"""
STEP 5: Add a coarse category label to each announcement (needed by the scorer).

Input/Output: data_intermediate/rns_fulltext_universe.parquet (in place)
Runtime: seconds. Free.
"""
import re
from pathlib import Path
import pandas as pd

OUT = Path.cwd() / "data_intermediate"
full = pd.read_parquet(OUT / "rns_fulltext_universe.parquet")
full["announcement_id"] = full["announcement_id"].astype(str)
print(f"Corpus: {len(full)} announcements")

def cat(title):
    t = str(title).lower()
    if re.search(r"result|trading statement|interim management", t): return "results"
    if re.search(r"guidance|profit|contract|update|strateg|motor finance|redress", t): return "guidance_ops"
    if re.search(r"acquisition|disposal|merger|takeover|offer|scheme|demerger|joint venture", t): return "corporate_action"
    if re.search(r"placing|rights issue|dividend|buyback|capital|refinanc|bond|notes", t): return "capital"
    if re.search(r"appoint|resign|director|board|ceo|cfo|chair", t): return "governance"
    if re.search(r"fda|ema|chmp|clinical|phase|approval|fca|cma|investigation|litigation", t): return "regulatory"
    return "other"

if "category" not in full.columns:
    full["category"] = full["title"].apply(cat)
for c in full.columns:
    full[c] = full[c].astype(str)
full.to_parquet(OUT / "rns_fulltext_universe.parquet", index=False)
print(full["category"].value_counts().to_string())
print("DONE")

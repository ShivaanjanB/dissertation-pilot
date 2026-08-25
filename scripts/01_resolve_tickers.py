"""
STEP 1: Resolve London tickers for the JKP large-cap UK universe.

Pulls the candidate universe from JKP (contrib.global_factor), then maps
ISIN -> London ticker via the Datastream security master (wrds_ds_names).
This was the step that unblocked the whole project: Compustat has no LSE
tickers, Investegate rejects ISINs, and the LSE master file is paid.
Datastream's "Header Ticker" field IS the LSE TIDM, dots included (BP., NG.).

Output: data_intermediate/universe_final.csv  (202 firms with tickers)
Runtime: ~2 minutes. Free.
"""
import wrds
import pandas as pd
from pathlib import Path

WRDS_USER = "u5734960"          # <-- your WRDS username
OUT = Path.cwd() / "data_intermediate"
OUT.mkdir(exist_ok=True)

db = wrds.Connection(wrds_username=WRDS_USER)
print("connected")

# ---- 1a. candidate universe: UK large/mega cap in JKP ----
db.raw_sql("""
    SELECT DISTINCT gvkey, excntry, size_grp, conm, isin,
           MAX(market_equity) AS market_equity
    FROM contrib.global_factor
    WHERE excntry = 'GBR'
      AND size_grp IN ('large','mega')
      AND date >= '2021-06-01' AND date <= '2026-07-31'
    GROUP BY gvkey, excntry, size_grp, conm, isin
    ORDER BY market_equity DESC
""").to_csv(OUT / "universe_firms.csv", index=False)

uni = pd.read_csv(OUT / "universe_firms.csv", dtype={"gvkey": str})
uni["gvkey"] = uni["gvkey"].str.zfill(6)
uni = uni.sort_values("market_equity", ascending=False).drop_duplicates("gvkey")
isins = [i for i in uni["isin"].dropna().unique()]
print(f"Universe: {len(uni)} firms, {len(isins)} ISINs")

# ---- 1b. ISIN -> ticker via Datastream security master ----
isin_list = "','".join(isins)
db.raw_sql(f"""
    SELECT isin, ticker, dsmnem, primqtsedol, primexchmnem, dssecname,
           isprimqt, typecode
    FROM tr_ds_equities.wrds_ds_names
    WHERE isin IN ('{isin_list}')
""").to_csv(OUT / "ticker_lookup_raw.csv", index=False)
db.close()

look = pd.read_csv(OUT / "ticker_lookup_raw.csv", dtype=str)
print(f"Rows returned: {len(look)} | unique ISINs matched: {look['isin'].nunique()}")
print(look["primexchmnem"].value_counts().to_string())

# prefer the London ('LON') primary quote
def pick(group):
    ln = group[group["primexchmnem"] == "LON"]
    return ln.iloc[0] if len(ln) else group.iloc[0]

best = look.groupby("isin", group_keys=False).apply(pick).reset_index(drop=True)
uni2 = uni.merge(best[["isin", "ticker", "dsmnem", "primexchmnem"]], on="isin", how="left")
uni2 = uni2[uni2["ticker"].notna()].copy()
print(f"\nFirms with a resolved ticker: {len(uni2)}")

# firms already scraped in an earlier pass (leave empty on a clean rebuild)
ALREADY = set()
uni2["already_scraped"] = uni2["ticker"].isin(ALREADY)
uni2.to_csv(OUT / "universe_final.csv", index=False)
print(f"Saved universe_final.csv ({len(uni2)} firms)")
print("DONE")

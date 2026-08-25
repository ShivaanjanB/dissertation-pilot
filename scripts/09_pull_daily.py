"""
STEP 9: Pull DAILY returns (Datastream) for the Black-Litterman covariance.

Maps firms -> Datastream infocode via wrds_ds_names (by ISIN), then pulls daily
returns and market caps from wrds_ds2dsf, in chunks.

Output: data_intermediate/daily_returns.parquet (~237,749 firm-days, 197 firms)
Runtime: ~3 minutes. Free.
"""
import os
from pathlib import Path
import pandas as pd
import wrds

WRDS_USER = "u5734960"
OUT = Path.cwd() / "data_intermediate"

uni = pd.read_csv(OUT / "universe_final.csv", dtype=str)
uni = uni[uni["ticker"].notna()]
isins = [i for i in uni["isin"].dropna().unique()]
print(f"Universe: {len(uni)} firms, {len(isins)} ISINs")

db = wrds.Connection(wrds_username=WRDS_USER)
isin_list = "','".join(isins)
db.raw_sql(f"""
    SELECT isin, ticker, infocode, primexchmnem
    FROM tr_ds_equities.wrds_ds_names
    WHERE isin IN ('{isin_list}') AND primexchmnem='LON'
""").to_csv(OUT / "infocode_map.csv", index=False)
imap = pd.read_csv(OUT / "infocode_map.csv", dtype=str).dropna(subset=["infocode"]).drop_duplicates("isin")
imap["infocode"] = imap["infocode"].str.replace(".0", "", regex=False)
print(f"Mapped {imap['infocode'].nunique()} infocodes")

infocodes = list(imap["infocode"].unique())
CHUNK, parts = 50, []
for k in range(0, len(infocodes), CHUNK):
    ic_list = ",".join(f"'{i}'" for i in infocodes[k:k+CHUNK])
    db.raw_sql(f"""
        SELECT infocode, marketdate, ret, close, mktcap
        FROM tr_ds_equities.wrds_ds2dsf
        WHERE infocode IN ({ic_list})
          AND marketdate >= '2021-06-01' AND marketdate <= '2026-07-31'
    """).to_csv(OUT / f"_daily_chunk_{k}.csv", index=False)
    part = pd.read_csv(OUT / f"_daily_chunk_{k}.csv", dtype={"infocode": str})
    parts.append(part)
    print(f"  chunk {k//CHUNK+1}/{(len(infocodes)+CHUNK-1)//CHUNK}: {len(part)} rows")
db.close()

daily = pd.concat(parts, ignore_index=True)
daily["infocode"] = daily["infocode"].astype(str).str.replace(".0", "", regex=False)
daily["marketdate"] = pd.to_datetime(daily["marketdate"])
daily["ret"] = pd.to_numeric(daily["ret"], errors="coerce")
daily["ticker"] = daily["infocode"].map(dict(zip(imap["infocode"], imap["ticker"])))
daily = daily.dropna(subset=["ticker", "ret"])
for c in daily.columns:
    daily[c] = daily[c].astype(str)
daily.to_parquet(OUT / "daily_returns.parquet", index=False)
for k in range(0, len(infocodes), CHUNK):
    f = OUT / f"_daily_chunk_{k}.csv"
    if f.exists(): os.remove(f)
print(f"Rows: {len(daily)} | Firms: {daily['ticker'].nunique()}")
print("DONE")

"""
STEP 8: Pull monthly returns + characteristics for the full universe (JKP).

Output: data_intermediate/returns_panel_universe.parquet (~10,378 firm-months)
Runtime: ~1 minute. Free.
"""
from pathlib import Path
import pandas as pd
import wrds

WRDS_USER = "u5734960"
OUT = Path.cwd() / "data_intermediate"

uni = pd.read_csv(OUT / "universe_final.csv", dtype=str)
uni = uni[uni["ticker"].notna()].copy()
uni["gvkey"] = uni["gvkey"].str.zfill(6)
gvkeys = list(uni["gvkey"].unique())
tick = dict(zip(uni["gvkey"], uni["ticker"]))
print(f"Pulling returns for {len(gvkeys)} firms")

db = wrds.Connection(wrds_username=WRDS_USER)
gvkey_list = ",".join(f"'{g}'" for g in gvkeys)
db.raw_sql(f"""
    SELECT gvkey, iid, excntry, date, eom, size_grp,
           me, market_equity, ret, ret_exc, ret_exc_lead1m,
           be_me, ret_12_1, rvol_252d
    FROM contrib.global_factor
    WHERE gvkey IN ({gvkey_list}) AND excntry='GBR'
      AND date >= '2021-06-01' AND date <= '2026-07-31'
    ORDER BY gvkey, date
""").to_csv(OUT / "returns_universe_raw.csv", index=False)
db.close()

panel = pd.read_csv(OUT / "returns_universe_raw.csv",
                    dtype={"gvkey": str, "iid": str, "size_grp": str})
panel["gvkey"] = panel["gvkey"].str.zfill(6)
panel["eomdt"] = pd.to_datetime(panel["eom"])
panel["tidm"] = panel["gvkey"].map(tick)
panel["ym"] = panel["eomdt"].dt.to_period("M").astype(str)
panel = panel.sort_values(["gvkey", "eomdt"]).drop_duplicates(["gvkey", "ym"], keep="last")
panel["eom"] = panel["eomdt"]
for c in panel.columns:
    panel[c] = panel[c].astype(str)
panel.to_parquet(OUT / "returns_panel_universe.parquet", index=False)
print(f"Rows: {len(panel)} | Firms: {panel['tidm'].nunique()} | Months: {panel['ym'].nunique()}")
print("DONE")

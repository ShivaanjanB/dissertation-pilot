"""
STEP 11: Build the FULL-UNIVERSE backtest panel for Black-Litterman.

The analysis panel only contains SIGNALLED firm-months. Black-Litterman must
hold the whole universe and tilt only where a view exists, so this starts from
the returns panel (all firms, all months) and LEFT-joins the signals.

Output: data_intermediate/bt_panel_full.parquet
        (10,345 firm-months, 202 firms; avg 188 firms/month, 73 signalled)
Runtime: seconds. Free.
"""
from pathlib import Path
import pandas as pd

OUT = Path.cwd() / "data_intermediate"

rp = pd.read_parquet(OUT / "returns_panel_universe.parquet")
rp["ym"] = rp["ym"].astype(str); rp["tidm"] = rp["tidm"].astype(str)
for c in ["ret_exc_lead1m","me","market_equity"]:
    if c in rp.columns: rp[c] = pd.to_numeric(rp[c], errors="coerce")
rp = rp.dropna(subset=["ret_exc_lead1m","me"]).copy()
print(f"Returns panel: {len(rp)} firm-months, {rp['tidm'].nunique()} firms")

sig = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
for c in ["D","A","M_std","R_std"]:
    sig[c] = pd.to_numeric(sig[c], errors="coerce")
sig = sig[["code","ym","D","A","M_std","R_std"]].copy()
sig["ym"] = sig["ym"].astype(str); sig["code"] = sig["code"].astype(str)
print(f"Signal panel: {len(sig)} signalled firm-months")

panel = rp.merge(sig, left_on=["tidm","ym"], right_on=["code","ym"], how="left")
panel["code"] = panel["tidm"]
panel["ym_dt"] = pd.PeriodIndex(panel["ym"], freq="M").to_timestamp()
panel = panel.sort_values(["code","ym_dt"])
panel["A_trail"] = panel.groupby("code")["A"].transform(lambda s: s.expanding().mean().shift(1))
panel["A_dev"] = panel["A"] - panel["A_trail"]

per_month = panel.groupby("ym").agg(total=("code","nunique"), signalled=("D", lambda s: s.notna().sum()))
print(f"\nPer-month: avg total firms = {per_month['total'].mean():.0f} (expect ~188), "
      f"avg signalled = {per_month['signalled'].mean():.0f} (expect ~73)")

for c in panel.columns:
    if panel[c].dtype == object: panel[c] = panel[c].astype(str)
panel.to_parquet(OUT / "bt_panel_full.parquet", index=False)
print("Saved bt_panel_full.parquet")
print("DONE")

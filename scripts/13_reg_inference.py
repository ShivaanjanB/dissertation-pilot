"""
STEP 13: Honest inference on BOTH coefficients - wild cluster bootstrap and
within-month permutation (999 reps each).

Expected:  beta_D  naive 0.742 | boot 0.751 | perm 0.625  -> NULL everywhere
           beta_A  naive 0.066 | boot 0.070 | perm 0.045  -> survives
Runtime: several minutes (thousands of panel refits).
"""
from pathlib import Path
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS

rng = np.random.default_rng(42)
OUT = Path.cwd() / "data_intermediate"
d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
cols = ["D","A","ret_exc_lead1m","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
for c in cols: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=cols).copy()
d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
ctrl = ["me_z","be_me_z","ret_12_1_z","rvol_252d_z"]

def fit(df):
    dd = df.set_index(["code","month_dt"])
    return PanelOLS(dd["ret_exc_lead1m"], dd[["D","A"]+ctrl], entity_effects=True,
                    time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)

res0 = fit(d)
print(f"Observed: beta_D={res0.params['D']:+.5f} (t={res0.tstats['D']:+.2f}) | "
      f"beta_A={res0.params['A']:+.5f} (t={res0.tstats['A']:+.2f})\n")

print("Within-month permutation (999 reps)...")
P = 999
perm = {"D": np.empty(P), "A": np.empty(P)}
for col in ["D","A"]:
    for p in range(P):
        dpp = d.copy()
        dpp[col] = dpp.groupby("ym")[col].transform(lambda s: rng.permutation(s.values))
        try: perm[col][p] = fit(dpp).params[col]
        except Exception: perm[col][p] = np.nan
    arr = perm[col][~np.isnan(perm[col])]
    print(f"  beta_{col} permutation p = {(np.abs(arr) >= abs(res0.params[col])).mean():.3f}")

print("\nWild cluster bootstrap (999 reps)...")
dd = d.set_index(["code","month_dt"])
months = dd.index.get_level_values("month_dt"); uniq = months.unique()
def boot_for(target):
    other = "A" if target == "D" else "D"
    resr = PanelOLS(dd["ret_exc_lead1m"], dd[[other]+ctrl], entity_effects=True,
                    time_effects=True, drop_absorbed=True).fit()
    residr = resr.resids; fittedr = dd["ret_exc_lead1m"] - residr
    ts = np.empty(999)
    for b in range(999):
        w = {m: rng.choice([-1.0, 1.0]) for m in uniq}
        wv = months.map(w).astype(float)
        ds = dd.copy(); ds["ret_exc_lead1m"] = (fittedr + residr.values*wv).values
        try:
            ts[b] = PanelOLS(ds["ret_exc_lead1m"], ds[["D","A"]+ctrl], entity_effects=True,
                             time_effects=True, drop_absorbed=True).fit(
                             cov_type="clustered", cluster_time=True).tstats[target]
        except Exception: ts[b] = np.nan
    ts = ts[~np.isnan(ts)]
    return (np.abs(ts) >= abs(res0.tstats[target])).mean()
for t in ["D","A"]:
    print(f"  beta_{t} bootstrap p = {boot_for(t):.3f}")
print("\nDONE")

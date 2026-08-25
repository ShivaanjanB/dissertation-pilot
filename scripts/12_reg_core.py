"""
STEP 12: Core panel regression. Reports BOTH beta_D and beta_A with CIs.

Expected (raw):        beta_D = +11.4 bps p=0.742 CI[-56.5,+79.4]
                       beta_A = -30.1 bps p=0.066
Expected (winsorised): beta_D = +12.0 bps p=0.689 CI[-44.9,+68.9]
                       beta_A = -31.5 bps p=0.026
Book-to-market strongly significant (internal validity check).
Runtime: seconds.
"""
from pathlib import Path
import pandas as pd
from linearmodels.panel import PanelOLS

OUT = Path.cwd() / "data_intermediate"
d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
cols = ["D","A","ret_exc_lead1m","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
for c in cols: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=cols).copy()
d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
lo, hi = d["ret_exc_lead1m"].quantile([0.01, 0.99])
d["ret_w"] = d["ret_exc_lead1m"].clip(lo, hi)
dd = d.set_index(["code","month_dt"])
ctrl = ["me_z","be_me_z","ret_12_1_z","rvol_252d_z"]

for ycol, lab in [("ret_exc_lead1m","RAW returns"), ("ret_w","WINSORISED returns (1%/99%)")]:
    r = PanelOLS(dd[ycol], dd[["D","A"]+ctrl], entity_effects=True,
                 time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)
    ci = r.conf_int()
    print("\n" + "="*68)
    print(f"{lab}   N={int(r.nobs)}  within R2={r.rsquared_within:.4f}")
    print("="*68)
    print(f"{'variable':12s} {'bps/SD':>9s} {'p':>7s}   {'95% CI (bps/SD)':>24s}")
    for v in ["D","A"]+ctrl:
        print(f"{v:12s} {r.params[v]*10000:+9.2f} {r.pvalues[v]:>7.3f}   "
              f"[{ci.loc[v,'lower']*10000:+8.1f}, {ci.loc[v,'upper']*10000:+8.1f}]")
print("\nDONE")

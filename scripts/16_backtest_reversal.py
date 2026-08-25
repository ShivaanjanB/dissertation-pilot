"""
STEP 16: Long-short backtests of the common component, GROSS of costs.

Cross-sectional (expect ~null, matching the flat sort) vs within-firm (expect
significant, since that is where beta_A lives).

Expected: cross-sectional  +6.58%/yr Sharpe 0.90 p=0.060  NOT significant
          within-firm       +7.00%/yr Sharpe 1.34 p=0.006  SIGNIFICANT
          tercile extremes  +4.94%/yr Sharpe 0.78 p=0.104  NOT significant
These are GROSS. Step 17 shows they die net of costs.
Runtime: seconds.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

OUT = Path.cwd() / "data_intermediate"
d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
for c in ["A","ret_exc_lead1m"]: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=["A","ret_exc_lead1m"]).copy()
lo, hi = d["ret_exc_lead1m"].quantile([0.01,0.99]); d["ret_w"] = d["ret_exc_lead1m"].clip(lo,hi)
d["ym_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
d = d.sort_values(["code","ym_dt"])
print(f"N = {len(d)}, firms = {d['code'].nunique()}, months = {d['ym'].nunique()}\n")

def perf(rets, label):
    r = rets.dropna(); sharpe = (r.mean()/r.std())*np.sqrt(12) if r.std() > 0 else np.nan
    t, pv = stats.ttest_1samp(r, 0)
    print(f"=== {label} ===")
    print(f"  months {len(r)} | monthly {r.mean()*100:+.3f}% | annualised {r.mean()*12*100:+.2f}%")
    print(f"  Sharpe {sharpe:+.2f} | t={t:+.2f} p={pv:.3f} -> {'SIGNIFICANT' if pv<0.05 else 'not significant'}")

# cross-sectional terciles
d["tercile"] = d.groupby("ym")["A"].transform(
    lambda s: pd.qcut(s, 3, labels=["low","mid","high"], duplicates="drop") if s.nunique() >= 3 else "mid")
xs = pd.DataFrame([{"ls_ret": g[g["tercile"]=="low"]["ret_w"].mean() - g[g["tercile"]=="high"]["ret_w"].mean()}
                   for _, g in d.groupby("ym")])
perf(xs["ls_ret"], "A. CROSS-SECTIONAL (long low-A, short high-A)")

# within-firm: vs the firm's own trailing average (past information only)
d["A_trail"] = d.groupby("code")["A"].transform(lambda s: s.expanding().mean().shift(1))
d["A_dev"] = d["A"] - d["A_trail"]
dd = d.dropna(subset=["A_dev"]).copy()
wf = pd.DataFrame([{"ls_ret": g[g["A_dev"]<0]["ret_w"].mean() - g[g["A_dev"]>0]["ret_w"].mean()}
                   for _, g in dd.groupby("ym")]).dropna()
print(); perf(wf["ls_ret"], "B. WITHIN-FIRM (long below own norm, short above)")

dd["dev_t"] = dd.groupby("ym")["A_dev"].transform(
    lambda s: pd.qcut(s, 3, labels=["below","mid","above"], duplicates="drop") if s.nunique() >= 3 else "mid")
wt = pd.DataFrame([{"ls_ret": g[g["dev_t"]=="below"]["ret_w"].mean() - g[g["dev_t"]=="above"]["ret_w"].mean()}
                   for _, g in dd.groupby("ym")]).dropna()
print(); perf(wt["ls_ret"], "C. WITHIN-FIRM tercile extremes")
print("\nDONE")

"""
STEP 15: Decompose beta_A into between-firm and within-firm variation, and
jackknife for stability. This resolves the puzzle that beta_A is significant in
the FE regression while the RAW quintile sort is FLAT.

Expected: raw Q1-Q5 spread -0.003pp (p=0.995) -> FLAT
          between-firm  +71.0 bps p=0.080 (weak positive)
          within-firm   -44.5 bps p=0.018 (significant negative)
          jackknife: beta_A in [-36.1, -25.8], sd 2.0, never flips sign
Runtime: ~1 minute.
"""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from scipy import stats

OUT = Path.cwd() / "data_intermediate"
d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
cols = ["D","A","ret_exc_lead1m","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
for c in cols: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=cols).copy()
lo, hi = d["ret_exc_lead1m"].quantile([0.01, 0.99]); d["ret_w"] = d["ret_exc_lead1m"].clip(lo, hi)
d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
ctrl = ["me_z","be_me_z","ret_12_1_z","rvol_252d_z"]

print("=== 1. RAW quintile sort on A (expect FLAT) ===")
d["A_q"] = pd.qcut(d["A"], 5, labels=["Q1","Q2","Q3","Q4","Q5"])
q = d.groupby("A_q", observed=True)["ret_w"].mean()*100
print("  " + "  ".join(f"{k}:{v:+.3f}%" for k, v in q.items()))
q1 = d[d["A_q"]=="Q1"]["ret_w"]; q5 = d[d["A_q"]=="Q5"]["ret_w"]
t, pv = stats.ttest_ind(q1, q5)
print(f"  Q1-Q5 spread: {(q1.mean()-q5.mean())*100:+.3f} pp (t={t:.2f}, p={pv:.3f})")

print("\n=== 2. BETWEEN vs WITHIN decomposition ===")
d["A_firmmean"] = d.groupby("code")["A"].transform("mean")
d["A_within"] = d["A"] - d["A_firmmean"]
m = smf.ols("ret_w ~ A_firmmean + A_within + me_z + be_me_z + ret_12_1_z + rvol_252d_z", data=d).fit()
print(f"  BETWEEN (A_firmmean): {m.params['A_firmmean']*10000:+.1f} bps p={m.pvalues['A_firmmean']:.3f}")
print(f"  WITHIN  (A_within):   {m.params['A_within']*10000:+.1f} bps p={m.pvalues['A_within']:.3f}")

print("\n=== 3. JACKKNIFE (drop each month) ===")
betas = []
for m_drop in sorted(d["ym"].unique()):
    sub = d[d["ym"] != m_drop].set_index(["code","month_dt"])
    try:
        betas.append(PanelOLS(sub["ret_w"], sub[["D","A"]+ctrl], entity_effects=True,
                              time_effects=True, drop_absorbed=True).fit().params["A"]*10000)
    except Exception: pass
betas = np.array(betas)
print(f"  range [{betas.min():+.1f}, {betas.max():+.1f}] bps, sd {betas.std():.1f}")
print(f"  {'STABLE - never flips sign' if betas.max() < 0 else 'FRAGILE - sign flips!'}")
print("\nDONE")

"""
STEP 14: TOST equivalence + simulation power for beta_D (raw and winsorised).

Expected: equivalence CONCLUDES at +/-75 bps (p=0.033 raw, 0.017 winsorised),
inconclusive at +/-50 (0.133/0.101) and +/-60 (0.081/0.054).
90% CI winsorised: [-37.1, +61.0] bps.  MDE ~75 bps at 80% power.
Residual SD 7.71% raw / 6.93% winsorised.

NOTE: do NOT chase the +/-60bp p=0.054 across specification tweaks. The honest
bound is +/-75bp; Section 5.4 also reports the measurement-error-adjusted ~87bp.
Runtime: a few minutes (power simulation).
"""
from pathlib import Path
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats

rng = np.random.default_rng(7)

# B11: the draft reports power from 150 replications, giving a Monte Carlo error of
# about 3 percentage points around each estimate. The power curve carries a lot of
# the argument (it is where the ~75 bp MDE comes from), and replications are cheap,
# so this now runs 1,000. Set back to 150 to reproduce the draft exactly.
N_POWER_REPS = 1000
OUT = Path.cwd() / "data_intermediate"
d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
cols = ["D","A","ret_exc_lead1m","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
for c in cols: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=cols).copy()
lo, hi = d["ret_exc_lead1m"].quantile([0.01, 0.99]); d["ret_w"] = d["ret_exc_lead1m"].clip(lo, hi)
d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
dd = d.set_index(["code","month_dt"]); ctrl = ["me_z","be_me_z","ret_12_1_z","rvol_252d_z"]

for ycol, lab in [("ret_exc_lead1m","RAW"), ("ret_w","WINSORISED")]:
    r = PanelOLS(dd[ycol], dd[["D","A"]+ctrl], entity_effects=True, time_effects=True,
                 drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)
    bD, seD, dfree = r.params["D"], r.std_errors["D"], int(r.df_resid)
    crit = stats.t.ppf(0.95, dfree)
    print(f"\n=== {lab} ===  beta_D={bD*10000:+.2f} bps  SE={seD*10000:.2f}  resid SD={np.std(r.resids)*100:.2f}%")
    print(f"  90% CI: [{(bD-crit*seD)*10000:+.1f}, {(bD+crit*seD)*10000:+.1f}] bps")
    for band in [25,40,50,60,75]:
        delta = band/10000.0
        p = max(1-stats.t.cdf((bD+delta)/seD, dfree), stats.t.cdf((bD-delta)/seD, dfree))
        print(f"  +/-{band:3d} bps: TOST p={p:.3f}  {'CONCLUDES' if p<0.05 else 'inconclusive'}")

# power simulation on the raw specification
r = PanelOLS(dd["ret_exc_lead1m"], dd[["D","A"]+ctrl], entity_effects=True,
             time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)
resid_sd = np.std(r.resids); D_vals = dd["D"].values
fitted_null = r.fitted_values.values.flatten() - r.params["D"]*D_vals
print("\n=== POWER (raw) ===")
for eff in [10,25,40,50,75,100]:
    rej = 0
    for _ in range(N_POWER_REPS):
        y = fitted_null + (eff/10000.0)*D_vals + rng.normal(0, resid_sd, len(D_vals))
        s = dd.copy(); s["ret_exc_lead1m"] = y
        try:
            if PanelOLS(s["ret_exc_lead1m"], s[["D","A"]+ctrl], entity_effects=True,
                        time_effects=True, drop_absorbed=True).fit(
                        cov_type="clustered", cluster_time=True).pvalues["D"] < 0.05: rej += 1
        except Exception: pass
    pw = rej / N_POWER_REPS
    mc = (pw * (1 - pw) / N_POWER_REPS) ** 0.5
    print(f"  true beta_D={eff:3d} bps: power={pw:.2f} (MC se {mc:.3f})  {chr(35)*int(pw*40)}")
print("\nDONE")

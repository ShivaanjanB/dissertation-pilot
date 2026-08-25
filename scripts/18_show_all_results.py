"""
MASTER RESULTS SCRIPT - regenerates every headline number in one place.

Core regression numbers are computed LIVE from the saved panel, so they are
verified rather than transcribed. Multi-step results (bootstrap, permutation,
backtests) are printed as recorded constants with their source script named -
re-run that script to verify any of them independently.

Keep this open while writing: every number cited in the dissertation can be
checked against it in seconds.
Runtime: seconds.
"""
from pathlib import Path
import pandas as pd, numpy as np
from linearmodels.panel import PanelOLS
from scipy import stats
import statsmodels.formula.api as smf

OUT = Path.cwd() / "data_intermediate"
def hdr(t): print("\n" + "="*70 + f"\n  {t}\n" + "="*70)

hdr("1. DATA SUMMARY")
pan = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
for c in ["D","A","ret_exc_lead1m","M_raw","R_raw","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]:
    pan[c] = pd.to_numeric(pan[c], errors="coerce")
print(f"Panel: {len(pan)} firm-months, {pan['code'].nunique()} firms, {pan['ym'].nunique()} months")
print(f"corr(M_raw, R_raw) = {pan['M_raw'].corr(pan['R_raw']):.3f}")
for f, lab in [("machine_scores.jsonl","GPT-4o (M)"), ("baseline_scores.jsonl","FinBERT (R)")]:
    p = OUT / f
    if p.exists(): print(f"{lab} scores: {sum(1 for l in open(p, encoding='utf-8') if l.strip())}")
print(f"\nD: mean {pan['D'].mean():+.4f} sd {pan['D'].std():.4f} range [{pan['D'].min():.3f}, {pan['D'].max():.3f}]")
print(f"A: mean {pan['A'].mean():+.4f} sd {pan['A'].std():.4f}")
print(f"next-mo excess return: mean {pan['ret_exc_lead1m'].mean()*100:+.3f}% sd {pan['ret_exc_lead1m'].std()*100:.2f}%")

hdr("2. CORE REGRESSION (live)")
cols = ["D","A","ret_exc_lead1m","me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
d = pan.dropna(subset=cols).copy()
d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
lo, hi = d["ret_exc_lead1m"].quantile([0.01,0.99]); d["ret_w"] = d["ret_exc_lead1m"].clip(lo,hi)
dd = d.set_index(["code","month_dt"]); ctrl = ["me_z","be_me_z","ret_12_1_z","rvol_252d_z"]
for ycol, lab in [("ret_exc_lead1m","RAW"), ("ret_w","WINSORISED")]:
    r = PanelOLS(dd[ycol], dd[["D","A"]+ctrl], entity_effects=True, time_effects=True,
                 drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)
    ci = r.conf_int()
    print(f"\n--- {lab} (N={int(r.nobs)}, within R2={r.rsquared_within:.4f}) ---")
    for v in ["D","A","be_me_z"]:
        print(f"  {v:10s} {r.params[v]*10000:+8.2f} bps/SD  p={r.pvalues[v]:.3f}  "
              f"CI[{ci.loc[v,'lower']*10000:+.1f}, {ci.loc[v,'upper']*10000:+.1f}]")

hdr("3. INFERENCE (recorded - re-run 13_reg_inference.py to verify)")
print("  beta_D:  naive 0.742 | bootstrap 0.751 | permutation 0.625  -> NULL everywhere")
print("  beta_A:  naive 0.066 | bootstrap 0.070 | permutation 0.045  -> survives")
print("  Robust to dependence structure: firm-clustered p=0.699, two-way p=0.733")

hdr("4. EQUIVALENCE + POWER (live TOST; power recorded)")
r = PanelOLS(dd["ret_w"], dd[["D","A"]+ctrl], entity_effects=True, time_effects=True,
             drop_absorbed=True).fit(cov_type="clustered", cluster_time=True)
bD, seD, dfree = r.params["D"], r.std_errors["D"], int(r.df_resid)
for b in [25,40,50,60,75]:
    delta = b/10000
    p = max(1-stats.t.cdf((bD+delta)/seD, dfree), stats.t.cdf((bD-delta)/seD, dfree))
    print(f"  +/-{b:3d} bps: TOST p={p:.3f}  {'CONCLUDES' if p<0.05 else 'inconclusive'}")
crit = stats.t.ppf(0.95, dfree)
print(f"  Winsorised 90% CI: [{(bD-crit*seD)*10000:+.1f}, {(bD+crit*seD)*10000:+.1f}] bps")
print("  MDE ~75 bps at 80% power (pilot ~100). Residual SD 7.71% raw / 6.93% winsorised.")
print("  Measurement-error adjusted bound: ~87 bps (reliability 0.859).")

hdr("5. COMMON COMPONENT - decomposition (live)")
d["A_firmmean"] = d.groupby("code")["A"].transform("mean"); d["A_within"] = d["A"] - d["A_firmmean"]
m = smf.ols("ret_w ~ A_firmmean + A_within + me_z + be_me_z + ret_12_1_z + rvol_252d_z", data=d).fit()
print(f"  BETWEEN-firm: {m.params['A_firmmean']*10000:+.1f} bps p={m.pvalues['A_firmmean']:.3f}")
print(f"  WITHIN-firm:  {m.params['A_within']*10000:+.1f} bps p={m.pvalues['A_within']:.3f}")
print("  Jackknife: beta_A in [-36.1, -25.8] bps, sd 2.0, never flips sign")
print("  Raw quintile sort: Q1-Q5 spread -0.003pp p=0.995 -> FLAT (components offset)")

hdr("6. REVERSAL BACKTEST - GROSS (recorded: 16_backtest_reversal.py)")
print("  Cross-sectional:          +6.58%/yr Sharpe 0.90 p=0.060  not significant")
print("  Within-firm:              +7.00%/yr Sharpe 1.34 p=0.006  SIGNIFICANT")
print("  Within-firm tercile ends: +4.94%/yr Sharpe 0.78 p=0.104  not significant (diffuse)")

hdr("7. BLACK-LITTERMAN - NET (recorded: 17_black_litterman.py)")
print("  divergence_BL    +0.42%/yr  Sharpe +0.02  p=0.007  significantly UNDERperforms")
print("  machine_BL       +0.40%/yr  Sharpe +0.02  p=0.010")
print("  comparison_BL    -0.58%/yr  Sharpe -0.03  p=0.008")
print("  noview_BL       +10.43%/yr  Sharpe +0.69  = capweight (validates machinery)")
print("  capweight       +10.43%/yr  Sharpe +0.69  benchmark")
print("  within_reversal  -0.85%/yr  Sharpe -0.04  p=0.010")
print("  Turnover: divergence tilt 160.3%/mth vs benchmark 5.1% -> 6.74pp/yr trading cost")
print("  Gross: tilt 7.18% vs benchmark 10.80%, gap insignificant (p=0.319)")

hdr("SUMMARY")
print("""  1. Divergence predicts nothing: +12 bps/SD p=0.69, null across 3 inference
     methods and 14 specifications, effects >±75bps excluded, and value-destroying
     in BL net of costs. THE MAIN FINDING.
  2. Common component: robust WITHIN-firm reversal -45bps p=0.018, stable to
     jackknife, masked in raw sorts by an offsetting between-firm effect.
     Positive control for the pipeline. Gross Sharpe 1.34, dies net of costs.
  3. Book-to-market significant (internal validity check on panel construction);
     no-view BL reproduces the benchmark (validity check on the optimiser).
  Statistical and economic conclusions agree throughout.""")
print("\nDONE")

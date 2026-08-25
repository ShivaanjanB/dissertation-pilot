"""
STEP 27: Black-Litterman calibration grid and portfolio inference.
         ->  TABLE 5.6 (Section 5.7.2) + APPENDIX H

Two objections to Table 5.5 need answering: that the tilt underperforms because
it was CALIBRATED badly, and that it underperforms only because it OVERTRADES.
Neither survives. Varying confidence, tau, the view cap and the signal slope
leaves the portfolio behind the benchmark throughout, and slowing the trading
reduces the loss only by weakening exposure to the signal - it never creates
value.

Base-case check. The script first re-runs the base calibration through
bl_engine.py and compares it with the numbers 17_black_litterman.py produces. If
that check fails, 17 is the definition and this grid should not be trusted.

Expected (Table 5.6), divergence portfolio versus the +10.43% benchmark:
  View confidence 25%                +1.29%  Sharpe +0.07  turnover 146.0%  p=0.003
  View confidence 50% (base)         +0.42%  Sharpe +0.02  turnover 160.3%  p=0.007
  View confidence 75%                +0.00%  Sharpe  0.00  turnover 166.0%  p=0.012
  Tau 0.025 / 0.05 / 0.10            +0.42%  Sharpe +0.02  turnover 160.3%  p=0.007
  View cap 2.5%                      +0.45%  Sharpe +0.02  turnover 160.1%  p=0.007
  View cap 5% (base) / 10%           +0.42%  Sharpe +0.02  turnover 160.3%  p=0.007
  View slope 1% / 2% / 3% per SD     +1.25% / +0.42% / +0.11%   p=0.007/0.007/0.008
  Full rebalance (base)              +0.42%  Sharpe +0.02  turnover 160.3%  p=0.007
  50% partial rebalance              +4.36%  Sharpe +0.23  turnover  73.5%  p=0.056
  25% partial rebalance              +6.31%  Sharpe +0.34  turnover  35.4%  p=0.163
  10% partial rebalance              +7.55%  Sharpe +0.41  turnover  14.0%  p=0.328

Expected (Appendix H, inference beyond the paired test) for the divergence
portfolio's return difference from the benchmark:
  autocorrelations at lags 1-3   -0.05, -0.25, -0.06
  Ljung-Box, six lags            p = 0.644          -> little serial dependence
  paired t-test                  p = 0.0075
  Newey-West, three lags         p = 0.0005
  Newey-West, six lags           p < 0.0001
  moving-block bootstrap         p = 0.0017 (3-month blocks), 0.0001 (6-month)
  Gross comparison: tilt 7.18% vs benchmark 10.80%, gap insignificant (p = 0.319)

Reading. The tilt adds nothing GROSS, and 160% monthly turnover converts that
into a significant NET shortfall. The test therefore bounds the effect size an
implementation like this would need before it could pay for itself - roughly an
order of magnitude above the excluded band - rather than testing the signal
independently.

Input:  bt_panel_full.parquet, daily_returns.parquet
Output: outputs/tables/table_5_6_bl_sensitivity.csv
        outputs/tables/appendix_h_bl_inference.csv
Runtime: ~15-25 minutes (each grid cell is a full walk-forward backtest).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from _common import OUT, check, load_daily, print_table, save_table, to_num
from bl_engine import BASE, run_backtest, summarise

RNG = np.random.default_rng(11)
N_BOOT = 5000

GRID = [
    ("View confidence 25%", {"confidence": 0.25}),
    ("View confidence 50% (base)", {}),
    ("View confidence 75%", {"confidence": 0.75}),
    ("Tau 0.025", {"tau": 0.025}),
    ("Tau 0.05 (base)", {}),
    ("Tau 0.10", {"tau": 0.10}),
    ("View cap 2.5%", {"view_cap": 0.025}),
    ("View cap 5% (base)", {}),
    ("View cap 10%", {"view_cap": 0.10}),
    ("View slope 1% per SD", {"view_slope": 0.01}),
    ("View slope 2% per SD (base)", {}),
    ("View slope 3% per SD", {"view_slope": 0.03}),
    ("Full rebalance (base)", {}),
    ("50% partial rebalance", {"rebalance_rate": 0.50}),
    ("25% partial rebalance", {"rebalance_rate": 0.25}),
    ("10% partial rebalance", {"rebalance_rate": 0.10}),
]


def load_panel():
    pan = pd.read_parquet(OUT / "bt_panel_full.parquet")
    to_num(pan, ["D", "A", "ret_exc_lead1m", "me", "M_std", "R_std", "A_dev"])
    pan["code"] = pan["code"].astype(str)
    pan["ym"] = pan["ym"].astype(str)
    return pan.dropna(subset=["ret_exc_lead1m", "me"]).copy()


def newey_west_p(diff, lags):
    """HAC t-test that the mean difference from the benchmark is zero."""
    y = np.asarray(diff, dtype=float)
    X = np.ones((len(y), 1))
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.pvalues[0])


def moving_block_bootstrap_p(diff, block, n_boot=N_BOOT):
    """Circular moving-block bootstrap of the mean, recentred under the null."""
    y = np.asarray(diff, dtype=float)
    n = len(y)
    observed = y.mean()
    centred = y - observed
    n_blocks = int(np.ceil(n / block))
    starts_pool = np.arange(n)
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = RNG.choice(starts_pool, size=n_blocks, replace=True)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        means[b] = centred[idx].mean()
    return float((np.abs(means) >= abs(observed)).mean())


def base_case_check(pan, daily):
    print("=== Base-case reproduction check (must match 17_black_litterman.py) ===")
    ret, turn, gross, diag = run_backtest(pan, daily, verbose=True)
    cap = np.array(ret["capweight"])
    rows = []
    for s in ("divergence_BL", "machine_BL", "comparison_BL", "noview_BL",
              "capweight", "within_reversal"):
        r = np.array(ret[s])
        stat = summarise(r, cap if s != "capweight" else None)
        rows.append({"strategy": s, "ann_return_pct": stat["ann_return"] * 100,
                     "ann_vol_pct": stat["ann_vol"] * 100, "sharpe": stat["sharpe"],
                     "turnover_pct": float(np.mean(turn[s])) * 100,
                     "p_vs_bench": stat.get("p_vs_bench", np.nan)})
    print_table(rows, title="TABLE 5.5 reproduction (net of costs)")

    check("rebalances", float(diag["rebalances"]), 45.0, 3.0)
    check("assets per month", diag["assets_per_month"], 181.0, 10.0)
    check("views per month", diag["views_per_month"], 73.0, 8.0)

    nv = np.array(ret["noview_BL"])
    gap = float(np.abs(nv - cap).max())
    print(f"  no-view BL vs capweight, largest absolute monthly gap: {gap:.2e}  "
          "(draft < 1.5e-15)")
    if gap > 1e-10:
        # Two very different causes, and the fix differs, so separate them.
        max_capweight = float(pan.groupby("ym").apply(
            lambda g: g["me"].max() / g["me"].sum(), include_groups=False).max())
        if max_capweight > BASE["pos_cap"]:
            print(f"  NOTE: the {BASE['pos_cap']:.0%} position cap binds - the "
                  f"largest firm reaches {max_capweight:.1%} of the universe, so "
                  "capping it\n  moves no-view BL away from raw cap weights. "
                  "Appendix H reports that no stock\n  reaches the cap in the "
                  "real universe; if this fires on the real data, the universe\n"
                  "  is too small or too concentrated and Table 5.5 needs "
                  "re-reading.")
        else:
            print("  WARNING: no-view BL does NOT reproduce the benchmark and "
                  "the position cap is\n  not binding, so the optimiser is wrong "
                  "(HANDOFF.md trap 4). Fix that before\n  reading anything below.")

    # gross comparison quoted in Section 5.7.2
    gd, gc = np.array(gross["divergence_BL"]), np.array(gross["capweight"])
    p_gross = float(stats.ttest_rel(gd, gc).pvalue)
    print(f"\n  GROSS: divergence tilt {gd.mean() * 12 * 100:+.2f}% vs benchmark "
          f"{gc.mean() * 12 * 100:+.2f}%, paired p={p_gross:.3f}  "
          "(draft 7.18% vs 10.80%, p=0.319)")
    check("gross gap p-value", p_gross, 0.319, 0.15)

    # ---- gross / net / cost reconciliation ------------------------------ #
    # Section 5.7.2 reports a net benchmark of +10.43%, benchmark costs of
    # 0.21 pp/yr and a gross benchmark of 10.80%. Those three cannot all hold:
    # 10.43 + 0.21 = 10.64. Costs are charged monthly and returns annualised
    # linearly, so gross MINUS cost must equal net exactly, with no rounding
    # slack. This prints all three per strategy so the gap is located rather
    # than argued about.
    print("\n  --- gross / net / cost reconciliation (must close to ~0.00) ---")
    print(f"  {'strategy':22s} {'gross':>9s} {'cost':>9s} {'net':>9s} "
          f"{'residual':>10s}")
    recon = []
    for s in ("divergence_BL", "capweight", "noview_BL"):
        g = np.array(gross[s]).mean() * 12 * 100
        n = np.array(ret[s]).mean() * 12 * 100
        c = g - n
        # cost implied by the reported average turnover, for comparison
        tmean = float(np.mean(turn[s]))
        implied = (tmean * BASE["cost_bps"] / 10000 + (tmean / 2) * BASE["stamp"]) * 12 * 100
        print(f"  {s:22s} {g:>+8.2f}% {c:>8.2f}% {n:>+8.2f}% "
              f"{g - c - n:>+9.4f}%")
        print(f"  {'':22s} cost implied by mean turnover {tmean * 100:.1f}%/mth: "
              f"{implied:.2f}%/yr")
        recon.append({"strategy": s, "ann_gross_pct": g, "ann_cost_pct": c,
                      "ann_net_pct": n, "residual_pct": g - c - n,
                      "mean_turnover_pct": tmean * 100,
                      "cost_implied_by_turnover_pct": implied})
    print("  If the realised cost and the turnover-implied cost differ, the reason is")
    print("  the FIRST rebalance: it buys the whole portfolio from cash, so its")
    print("  turnover is 100% rather than the steady-state figure, and averaging")
    print("  turnover across all months hides that. Quote the realised cost.")
    save_table(pd.DataFrame(recon), "appendix_h_gross_net_reconciliation.csv")

    return ret, turn, gross


def inference(ret):
    """Appendix H: inference on the divergence portfolio beyond the paired test."""
    d = np.array(ret["divergence_BL"]) - np.array(ret["capweight"])
    rows = []

    acf = [float(pd.Series(d).autocorr(lag=k)) for k in (1, 2, 3)]
    print(f"\n  autocorrelations, lags 1-3: {acf[0]:+.2f}, {acf[1]:+.2f}, "
          f"{acf[2]:+.2f}   (draft -0.05, -0.25, -0.06)")

    lb = acorr_ljungbox(d, lags=[6], return_df=True)
    p_lb = float(lb["lb_pvalue"].iloc[0])
    print(f"  Ljung-Box, six lags: p = {p_lb:.3f}   (draft 0.644)")
    check("Ljung-Box p", p_lb, 0.644, 0.20)

    p_paired = float(stats.ttest_1samp(d, 0).pvalue)
    rows.append({"test": "Paired t-test", "p_value": p_paired, "draft": 0.0075})
    for lags in (3, 6):
        rows.append({"test": f"Newey-West, {lags} lags",
                     "p_value": newey_west_p(d, lags),
                     "draft": 0.0005 if lags == 3 else 0.0001})
    for block, draft in ((3, 0.0017), (6, 0.0001)):
        rows.append({"test": f"Moving-block bootstrap, {block}-month blocks",
                     "p_value": moving_block_bootstrap_p(d, block), "draft": draft})

    tab = print_table(rows, title="APPENDIX H  Inference on the divergence "
                                  "portfolio's shortfall")
    tab["autocorr_lag1"] = acf[0]
    tab["autocorr_lag2"] = acf[1]
    tab["autocorr_lag3"] = acf[2]
    tab["ljung_box_6_p"] = p_lb
    tab["mean_monthly_diff_pct"] = d.mean() * 100
    return tab


def sensitivity_grid(pan, daily):
    print("\n=== Calibration grid (each row is a full walk-forward backtest) ===")
    rows = []
    for i, (label, params) in enumerate(GRID, 1):
        print(f"  [{i}/{len(GRID)}] {label} ...", flush=True)
        ret, turn, _, diag = run_backtest(
            pan, daily, params=params,
            strategies=["divergence_BL", "capweight"])
        r = np.array(ret["divergence_BL"])
        cap = np.array(ret["capweight"])
        stat = summarise(r, cap)
        # B6: the p-value ordering across confidence levels looks perverse - the
        # worst-returning variant carries the weakest p-value. That is possible
        # when tracking-error volatility rises faster than the mean shortfall,
        # because the paired t-statistic is mean(diff)/se(diff). Reporting
        # tracking error alongside makes the ordering legible instead of
        # looking like a transposition.
        diff = r - cap
        te = float(diff.std(ddof=1)) * np.sqrt(12) * 100
        rows.append({
            "setting": label,
            "ann_return_pct": stat["ann_return"] * 100,
            "sharpe": stat["sharpe"],
            "turnover_pct": float(np.mean(turn["divergence_BL"])) * 100,
            "shortfall_pct": float(diff.mean()) * 12 * 100,
            "tracking_error_pct": te,
            "p_vs_bench": stat["p_vs_bench"],
            "benchmark_ann_return_pct": summarise(cap)["ann_return"] * 100,
            "rebalances": diag["rebalances"],
            **{k: v for k, v in {**BASE, **params}.items()
               if k in ("confidence", "tau", "view_cap", "view_slope",
                        "rebalance_rate")},
        })
    return print_table(rows, cols=["setting", "ann_return_pct", "sharpe",
                                   "turnover_pct", "shortfall_pct",
                                   "tracking_error_pct", "p_vs_bench",
                                   "benchmark_ann_return_pct"],
                       title="TABLE 5.6  Black-Litterman calibration sensitivity")


def main():
    pan = load_panel()
    daily = load_daily()
    print(f"Backtest panel: {len(pan)} firm-months, {pan['code'].nunique()} firms, "
          f"{pan['ym'].nunique()} months\n")

    ret, _, _ = base_case_check(pan, daily)

    inf_tab = inference(ret)
    save_table(inf_tab, "appendix_h_bl_inference.csv")

    grid = sensitivity_grid(pan, daily)
    save_table(grid, "table_5_6_bl_sensitivity.csv")

    beats = grid[grid["ann_return_pct"] > grid["benchmark_ann_return_pct"]]
    print(f"\n  settings beating the benchmark: {len(beats)} of {len(grid)} "
          "(draft: none)")
    if len(beats):
        print(beats[["setting", "ann_return_pct", "benchmark_ann_return_pct"]]
              .to_string(index=False))

    print("\nREADING: neither calibration nor overtrading explains the shortfall. "
          "Slower trading\nmitigates losses without creating value.")
    print("DONE")


if __name__ == "__main__":
    main()

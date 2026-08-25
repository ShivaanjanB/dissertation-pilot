"""
STEP 17: Black-Litterman walk-forward backtest, NET of costs.

Holds the FULL universe each month (equilibrium prior over ~181 assets) and
applies views ONLY to firms with a current-month signal (~73). Assets without
views stay at equilibrium - that is the defining feature of the BL blend, and
getting this wrong (restricting the portfolio to signalled firms only) collapses
the backtest to ~22 assets and makes it uninterpretable.

Expected (45 rebalances, 181 assets/mth, 73 views/mth):
  divergence_BL    +0.42%/yr  Sharpe +0.02  p=0.007 vs benchmark
  machine_BL       +0.40%/yr  Sharpe +0.02  p=0.010
  comparison_BL    -0.58%/yr  Sharpe -0.03  p=0.008
  noview_BL       +10.43%/yr  Sharpe +0.69  (= benchmark, validates machinery)
  capweight       +10.43%/yr  Sharpe +0.69
  within_reversal  -0.85%/yr  Sharpe -0.04  p=0.010

SANITY GATE: assets/mth must be ~181 and views/mth ~73. If assets/mth is ~22,
the full-universe panel is not being used - rebuild bt_panel_full.parquet.
Runtime: a few minutes.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf
from scipy import stats

OUT = Path.cwd() / "data_intermediate"
LAMBDA, TAU, POS_CAP, CONF = 3.0, 0.05, 0.10, 0.50   # risk aversion, prior scale, cap, Idzorek confidence
COST_BPS, STAMP = 10, 0.005                          # 10bp turnover + 0.5% UK stamp duty on purchases

pan = pd.read_parquet(OUT / "bt_panel_full.parquet")
for c in ["D","A","ret_exc_lead1m","me","M_std","R_std","A_dev"]:
    pan[c] = pd.to_numeric(pan[c], errors="coerce")
pan = pan.dropna(subset=["ret_exc_lead1m","me"]).copy()

daily = pd.read_parquet(OUT / "daily_returns.parquet")
daily["marketdate"] = pd.to_datetime(daily["marketdate"])
daily["ret"] = pd.to_numeric(daily["ret"], errors="coerce")
daily = daily.dropna(subset=["ret"]); daily["ret"] = daily["ret"].clip(-0.25, 0.25)

months = sorted(pan["ym"].unique())

def cov_full(tickers, asof):
    win = daily[(daily["marketdate"] <= asof) & (daily["marketdate"] > asof - pd.Timedelta(days=400))]
    wide = win.pivot_table(index="marketdate", columns="ticker", values="ret")
    wide = wide[[t for t in tickers if t in wide.columns]].tail(252)
    wide = wide.dropna(axis=1, thresh=200).fillna(0.0)
    if wide.shape[1] < 20: return None, None
    lw = LedoitWolf().fit(wide.values)
    return pd.DataFrame(lw.covariance_*21, index=wide.columns, columns=wide.columns), list(wide.columns)

def bl_weights(cov, tickers, mktcap, view_series, use_views=True):
    n = len(tickers)
    w_mkt = (mktcap/mktcap.sum()).reindex(tickers).fillna(0).values
    Sigma = cov.loc[tickers, tickers].values
    pi = LAMBDA * Sigma @ w_mkt
    post = pi
    if use_views and view_series is not None:
        v = view_series.reindex(tickers)
        idx = np.where(v.notna().values)[0]
        if len(idx) >= 1:
            k = len(idx); P = np.zeros((k, n))
            for r, j in enumerate(idx): P[r, j] = 1.0
            q = np.clip(v.iloc[idx].values*0.02, -0.05, 0.05)
            omega = np.diag(np.diag(TAU*(P @ Sigma @ P.T))) * ((1-CONF)/CONF)
            tauS = TAU*Sigma
            try:
                its = np.linalg.inv(tauS)
                post = np.linalg.inv(its + P.T @ np.linalg.inv(omega) @ P) @ (its @ pi + P.T @ np.linalg.inv(omega) @ q)
            except np.linalg.LinAlgError: post = pi
    try: raw = np.linalg.inv(LAMBDA*Sigma) @ post
    except np.linalg.LinAlgError: raw = w_mkt.copy()
    raw = np.maximum(raw, 0)
    if raw.sum() == 0: raw = w_mkt.copy()
    w = raw/raw.sum(); w = np.minimum(w, POS_CAP)
    if w.sum() > 0: w = w/w.sum()
    return pd.Series(w, index=tickers)

strategies = ["divergence_BL","machine_BL","comparison_BL","noview_BL","capweight","within_reversal"]
returns = {s: [] for s in strategies}; prev_w = {s: None for s in strategies}
n_assets, n_views, turnovers = [], [], {s: [] for s in strategies}

for i in range(len(months)-1):
    m, mnext = months[i], months[i+1]
    asof = pd.PeriodIndex([m], freq="M").to_timestamp()[0] + pd.offsets.MonthEnd(0)
    cur = pan[pan["ym"] == m].copy()
    nxt = pan[pan["ym"] == mnext][["code","ret_exc_lead1m"]].set_index("code")["ret_exc_lead1m"]
    if len(cur) < 30: continue
    cov, tickers = cov_full(cur["code"].tolist(), asof)
    if cov is None: continue
    tickers = [t for t in tickers if t in nxt.index]
    cur = cur.set_index("code").reindex(tickers)
    rnext = nxt.reindex(tickers)
    tickers = [t for t, v in zip(tickers, rnext.notna()) if v]
    if len(tickers) < 30: continue
    cov = cov.loc[tickers, tickers]; cur = cur.reindex(tickers)
    mktcap = cur["me"].fillna(cur["me"].median()); rnext = nxt.reindex(tickers)
    views = {"divergence_BL": cur["D"], "machine_BL": cur["M_std"], "comparison_BL": cur["R_std"],
             "noview_BL": None, "within_reversal": -cur["A_dev"]}
    n_assets.append(len(tickers)); n_views.append(int(cur["D"].notna().sum()))
    for s in strategies:
        w = (mktcap/mktcap.sum()) if s == "capweight" else bl_weights(cov, tickers, mktcap, views[s], use_views=(s != "noview_BL"))
        if prev_w[s] is not None:
            ap = prev_w[s].reindex(tickers).fillna(0)
            turnover = (w-ap).abs().sum(); buys = (w-ap).clip(lower=0).sum()
        else:
            turnover = w.abs().sum(); buys = w.sum()
        turnovers[s].append(turnover)
        returns[s].append((w*rnext).sum() - (turnover*COST_BPS/10000 + buys*STAMP))
        prev_w[s] = w

print("="*76)
print("BLACK-LITTERMAN - full universe, tilt signalled subset, net of costs")
print(f"Rebalances {len(n_assets)} | assets/mth {np.mean(n_assets):.0f} (expect ~181) "
      f"| views/mth {np.mean(n_views):.0f} (expect ~73)")
print("="*76)
print(f"{'Strategy':22s} {'Ann.Ret':>9s} {'Ann.Vol':>9s} {'Sharpe':>8s} {'Turnover':>9s} {'vs cap p':>9s}")
cap_r = np.array(returns["capweight"])
for s in strategies:
    r = np.array(returns[s]); sh = (r.mean()/r.std())*np.sqrt(12) if r.std() > 0 else np.nan
    pv = stats.ttest_rel(r, cap_r)[1] if (s != "capweight" and len(r) == len(cap_r)) else np.nan
    print(f"{s:22s} {r.mean()*12*100:>+8.2f}% {r.std()*np.sqrt(12)*100:>8.2f}% {sh:>+8.2f} "
          f"{np.mean(turnovers[s])*100:>8.1f}% {pv:>9.3f}")
print("\nDONE")

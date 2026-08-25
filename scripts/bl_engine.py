"""
Parameterised Black-Litterman walk-forward engine.

17_black_litterman.py is the FROZEN base case and stays untouched; this module
is the same machinery with the calibration choices exposed as arguments, so
27_bl_sensitivity.py can vary one at a time. At base parameters the two must
agree - 27 prints that check first, and if it fails, trust 17.

The two invariants from HANDOFF.md hold here as well:
  - the portfolio holds the FULL universe and tilts only signalled firms, so a
    run showing ~22 assets per month means bt_panel_full.parquet is wrong;
  - with no views the posterior equals the prior and reverse optimisation
    returns market-capitalisation weights, so no-view BL must equal capweight.

Not a script.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

# Base calibration (Appendix H / decision log)
BASE = dict(
    risk_aversion=3.0,      # lambda
    tau=0.05,               # prior scale
    pos_cap=0.10,           # 10% position cap
    confidence=0.50,        # Idzorek confidence
    view_slope=0.02,        # a one-SD signal implies a 2% monthly excess return
    view_cap=0.05,          # views capped at +/-5% monthly
    cost_bps=10,            # 10 bps per unit of turnover
    stamp=0.005,            # 0.5% UK stamp duty on purchases
    rebalance_rate=1.0,     # 1.0 = trade all the way to target
)

STRATEGIES = ["divergence_BL", "machine_BL", "comparison_BL", "noview_BL",
              "capweight", "within_reversal"]


def cov_full(daily, tickers, asof):
    """Ledoit-Wolf shrinkage over the preceding 252 trading days, scaled to monthly."""
    win = daily[(daily["marketdate"] <= asof)
                & (daily["marketdate"] > asof - pd.Timedelta(days=400))]
    wide = win.pivot_table(index="marketdate", columns="ticker", values="ret")
    wide = wide[[t for t in tickers if t in wide.columns]].tail(252)
    wide = wide.dropna(axis=1, thresh=200).fillna(0.0)
    if wide.shape[1] < 20:
        return None, None
    lw = LedoitWolf().fit(wide.values)
    return (pd.DataFrame(lw.covariance_ * 21, index=wide.columns, columns=wide.columns),
            list(wide.columns))


def bl_weights(cov, tickers, mktcap, view_series, params, use_views=True):
    n = len(tickers)
    w_mkt = (mktcap / mktcap.sum()).reindex(tickers).fillna(0).values
    Sigma = cov.loc[tickers, tickers].values
    lam, tau, conf = params["risk_aversion"], params["tau"], params["confidence"]
    pi = lam * Sigma @ w_mkt
    post = pi

    if use_views and view_series is not None:
        v = view_series.reindex(tickers)
        idx = np.where(v.notna().values)[0]
        if len(idx) >= 1:
            k = len(idx)
            P = np.zeros((k, n))
            for r, j in enumerate(idx):
                P[r, j] = 1.0
            q = np.clip(v.iloc[idx].values * params["view_slope"],
                        -params["view_cap"], params["view_cap"])
            omega = np.diag(np.diag(tau * (P @ Sigma @ P.T))) * ((1 - conf) / conf)
            tauS = tau * Sigma
            try:
                its = np.linalg.inv(tauS)
                iom = np.linalg.inv(omega)
                post = np.linalg.inv(its + P.T @ iom @ P) @ (its @ pi + P.T @ iom @ q)
            except np.linalg.LinAlgError:
                post = pi

    try:
        raw = np.linalg.inv(lam * Sigma) @ post
    except np.linalg.LinAlgError:
        raw = w_mkt.copy()
    raw = np.maximum(raw, 0)
    if raw.sum() == 0:
        raw = w_mkt.copy()
    w = raw / raw.sum()
    w = np.minimum(w, params["pos_cap"])
    if w.sum() > 0:
        w = w / w.sum()
    return pd.Series(w, index=tickers)


def run_backtest(pan, daily, params=None, strategies=None, verbose=False):
    """Monthly walk-forward backtest. Returns (returns dict, turnover dict, diag)."""
    p = dict(BASE)
    if params:
        p.update(params)
    strategies = strategies or STRATEGIES

    months = sorted(pan["ym"].unique())
    returns = {s: [] for s in strategies}
    turnovers = {s: [] for s in strategies}
    gross = {s: [] for s in strategies}
    prev_w = {s: None for s in strategies}
    n_assets, n_views, month_labels = [], [], []

    for i in range(len(months) - 1):
        m, mnext = months[i], months[i + 1]
        asof = pd.PeriodIndex([m], freq="M").to_timestamp()[0] + pd.offsets.MonthEnd(0)
        cur = pan[pan["ym"] == m].copy()
        nxt = (pan[pan["ym"] == mnext][["code", "ret_exc_lead1m"]]
               .set_index("code")["ret_exc_lead1m"])
        if len(cur) < 30:
            continue
        cov, tickers = cov_full(daily, cur["code"].tolist(), asof)
        if cov is None:
            continue
        tickers = [t for t in tickers if t in nxt.index]
        cur = cur.set_index("code").reindex(tickers)
        rnext = nxt.reindex(tickers)
        tickers = [t for t, ok in zip(tickers, rnext.notna()) if ok]
        if len(tickers) < 30:
            continue
        cov = cov.loc[tickers, tickers]
        cur = cur.reindex(tickers)
        mktcap = cur["me"].fillna(cur["me"].median())
        rnext = nxt.reindex(tickers)

        views = {"divergence_BL": cur["D"], "machine_BL": cur["M_std"],
                 "comparison_BL": cur["R_std"], "noview_BL": None,
                 "within_reversal": -cur["A_dev"]}

        n_assets.append(len(tickers))
        n_views.append(int(cur["D"].notna().sum()))
        month_labels.append(mnext)

        for s in strategies:
            if s == "capweight":
                target = mktcap / mktcap.sum()
            else:
                target = bl_weights(cov, tickers, mktcap, views.get(s), p,
                                    use_views=(s != "noview_BL"))

            # The anchor is the previous month's weights restricted to this
            # month's investable set, NOT renormalised - matching
            # 17_black_litterman.py exactly, so that at rebalance_rate=1.0 this
            # engine reproduces the frozen base case rather than merely
            # resembling it.
            if prev_w[s] is None:
                anchor = pd.Series(0.0, index=tickers)
                w = target
            else:
                anchor = prev_w[s].reindex(tickers).fillna(0.0)
                rate = p["rebalance_rate"]
                if rate >= 1.0:
                    w = target
                else:
                    w = (anchor + rate * (target - anchor)).clip(lower=0)
                    if w.sum() > 0:
                        w = w / w.sum()

            delta = w - anchor
            turnover = delta.abs().sum()
            buys = delta.clip(lower=0).sum()
            cost = turnover * p["cost_bps"] / 10000 + buys * p["stamp"]
            g = float((w * rnext).sum())

            turnovers[s].append(turnover)
            gross[s].append(g)
            returns[s].append(g - cost)
            prev_w[s] = w

    diag = {"rebalances": len(n_assets),
            "assets_per_month": float(np.mean(n_assets)) if n_assets else np.nan,
            "views_per_month": float(np.mean(n_views)) if n_views else np.nan,
            "months": month_labels}
    if verbose:
        print(f"  rebalances {diag['rebalances']} | assets/mth "
              f"{diag['assets_per_month']:.0f} (expect ~181) | views/mth "
              f"{diag['views_per_month']:.0f} (expect ~73)")
        if diag["assets_per_month"] < 60:
            print("  WARNING: assets/month is far below 181 - you are almost "
                  "certainly running on the analysis panel instead of "
                  "bt_panel_full.parquet (HANDOFF.md trap 3).")
    return returns, turnovers, gross, diag


def summarise(r, bench=None):
    r = np.asarray(r, dtype=float)
    sd = r.std()
    out = {"ann_return": r.mean() * 12, "ann_vol": sd * np.sqrt(12),
           "sharpe": (r.mean() / sd) * np.sqrt(12) if sd > 0 else np.nan}
    if bench is not None and len(bench) == len(r):
        b = np.asarray(bench, dtype=float)
        out["p_vs_bench"] = float(stats.ttest_rel(r, b).pvalue)
    return out

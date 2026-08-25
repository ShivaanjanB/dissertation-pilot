"""
STEP 21: Announcement-level event study.  ->  TABLE 5.4 + FIGURE 5.2
         (Section 5.5, Appendix E)

Monthly aggregation can hide a short-lived effect, so the test is repeated in
event time on individual announcements. The question is whether divergence
predicts anything AFTER the disclosure, or only tracks the price move on the
day itself.

Event-day assignment (Appendix E)
  Timestamps are converted to Europe/London. An announcement released at or
  before 16:30 local is assigned to that calendar day; a later release is
  assigned to the next day. The date is then snapped forward to the firm's next
  available trading day. Using a fixed 16:00 UTC rule instead misclassifies
  announcements during British Summer Time.

Abnormal returns
  Market-adjusted:  AR = r_it - r_mt, where r_mt is the capitalisation-weighted
                    return of the daily universe, weighted by PREVIOUS-day market
                    cap so no same-day information enters the weights.
  Market model:     AR = r_it - (alpha_i + beta_i * r_mt), with alpha and beta
                    estimated on event days -250 to -21 requiring at least 60
                    observations. Appendix E does not state this estimation
                    window, so it is a documented choice of this script, not a
                    recovered constant - see MARKET_MODEL_EST below.
  Daily returns are winsorised at +/-25%; CARs are sums of daily AR.

Signals
  M and R are standardised within calendar month across announcements, then
  D = (M_std - R_std)/2 and A = (M_std + R_std)/2, matching the monthly design.
  Coefficients are printed as coefficient x 10,000 and labelled bps/SD, the
  same convention 12_reg_core.py uses, i.e. per unit of D where the underlying
  views M and R carry unit within-month variance.

Sample funnel (Appendix E), each stage printed so it can be checked:
  7,706 scored -> 6,262 in window -> 5,433 valid machine score
        -> 5,384 matched to a trading day -> 5,314 complete pre-event window
        -> 5,288 with all event windows populated (186 firms, 54 months)

Expected (Table 5.4), bps/SD, SEs clustered by month:
  Days -20 to -2 (placebo)   betaD  +99.5  p=0.001   betaA  +29.8  p=0.057
  Day 0 (announcement)       betaD +181.5  p<0.001   betaA +117.8  p<0.001
  Day +1                     betaD   +4.8  p=0.552   betaA   -5.3  p=0.275
  Days +2 to +5              betaD  +11.8  p=0.310   betaA  +12.0  p=0.062
  Days +2 to +20             betaD  +16.4  p=0.599   betaA  -19.3  p=0.205
  Days +6 to +20             betaD   +4.6  p=0.863   betaA  -31.2  p=0.037
  Announcement window [0,+1]: betaA +112.5 (p<0.001) - the alignment check
  Sensitivities: run-up control leaves day 0 at +181.9; market model +191.2 with
  the pre-event coefficient falling to +36.4 (p=0.186); past-only standardisation
  +177.4; permutation p=0.001 on day 0 and p=0.451 over days +2 to +20.

Input:  machine_scores.jsonl, baseline_scores.jsonl, daily_returns.parquet,
        rns_fulltext_universe.parquet (for category labels)
Output: outputs/tables/table_5_4_event_windows.csv
        outputs/tables/appendix_e_sensitivities.csv
        outputs/tables/appendix_e_daily_coefficients.csv
        outputs/figures/figure_5_2_event_time.png
Runtime: ~5-10 minutes (the permutation test dominates). Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import statsmodels.api as sm

from _common import (FIGURES, KNOWLEDGE_CUTOFF, OUT, WINDOW_END_YM, WINDOW_START_YM,
                     check, is_valid, load_corpus, load_daily, load_scores,
                     print_table, save_table, zscore)

PRE_DAYS, POST_DAYS = 20, 20          # event-time span, -20 .. +20
MIN_PRIOR_DAYS = 25                   # Appendix E: at least 25 prior trading days
MARKET_MODEL_EST = (-250, -21)        # documented choice; Appendix E is silent
MARKET_MODEL_MIN_OBS = 60
CUTOFF_LOCAL = pd.Timestamp("16:30").time()
N_PERM = 999
RNG = np.random.default_rng(42)

WINDOWS = [
    ("Days -20 to -2 (placebo)", -20, -2),
    ("Day 0 (announcement)", 0, 0),
    ("Day +1", 1, 1),
    ("Days +2 to +5", 2, 5),
    ("Days +2 to +20", 2, 20),
    ("Days +6 to +20", 6, 20),
]
# The alignment check in Section 5.5 cites the announcement WINDOW, which is
# day 0 plus day +1 (+117.8 and -5.3 sum to the quoted +112.5 for betaA).
ANNOUNCEMENT_WINDOW = ("Announcement window [0,+1]", 0, 1)


# --------------------------------------------------------------------------- #
#  1. Announcement-level signals
# --------------------------------------------------------------------------- #

def build_announcements():
    M, R = load_scores()
    print(f"Scored announcements: M={len(M)}, R={len(R)}")

    m = M[["announcement_id", "code", "timestamp_utc", "ym", "direction_score",
           "valid", "rationale"]].rename(columns={"direction_score": "M_score"})
    r = R[["announcement_id", "direction_score"]].rename(columns={"direction_score": "R_score"})
    a = m.merge(r, on="announcement_id", how="inner")
    print(f"  with both M and R: {len(a)}")

    a = a[a["timestamp_utc"].notna()].copy()
    in_window = (a["ym"] >= WINDOW_START_YM) & (a["ym"] <= WINDOW_END_YM)
    a = a[in_window].copy()
    print(f"  in analysis window {WINDOW_START_YM}..{WINDOW_END_YM}: {len(a)}  (draft 6,262)")

    a = a[a["valid"].apply(is_valid)].copy()
    a = a[a["M_score"].notna() & a["R_score"].notna()].copy()
    print(f"  with a valid machine score: {len(a)}  (draft 5,433)")

    # standardise within calendar month, then form D and A
    a["M_std"] = a.groupby("ym")["M_score"].transform(zscore)
    a["R_std"] = a.groupby("ym")["R_score"].transform(zscore)
    a["D"] = (a["M_std"] - a["R_std"]) / 2.0
    a["A"] = (a["M_std"] + a["R_std"]) / 2.0

    # past-only (expanding) standardisation, for the real-time sensitivity
    a = a.sort_values("timestamp_utc")
    for col in ("M_score", "R_score"):
        g = a[col]
        mu = g.expanding().mean().shift(1)
        sd = g.expanding().std().shift(1)
        a[col + "_past"] = ((g - mu) / sd).replace([np.inf, -np.inf], np.nan)
    a["D_past"] = (a["M_score_past"] - a["R_score_past"]) / 2.0
    a["A_past"] = (a["M_score_past"] + a["R_score_past"]) / 2.0
    return a


def assign_event_date(ts_utc):
    """16:30 Europe/London cutoff; later releases roll to the next calendar day."""
    local = ts_utc.dt.tz_convert("Europe/London")
    date = local.dt.normalize().dt.tz_localize(None)
    late = local.dt.time > CUTOFF_LOCAL
    return date + pd.to_timedelta(late.astype(int), unit="D")


# --------------------------------------------------------------------------- #
#  2. Daily abnormal returns
# --------------------------------------------------------------------------- #

def build_daily_matrices(daily):
    """Per-ticker aligned arrays of dates, returns, market returns and AR."""
    daily = daily.copy()
    daily["mktcap"] = pd.to_numeric(daily["mktcap"], errors="coerce")
    daily["cap_lag"] = daily.groupby("ticker")["mktcap"].shift(1)

    w = daily.dropna(subset=["cap_lag", "ret"])
    num = w.assign(wr=w["cap_lag"] * w["ret"]).groupby("marketdate")["wr"].sum()
    den = w.groupby("marketdate")["cap_lag"].sum()
    mkt = (num / den).rename("mkt_ret")
    print(f"  market return series: {len(mkt)} trading days "
          f"({mkt.index.min().date()} to {mkt.index.max().date()})")

    daily = daily.merge(mkt, left_on="marketdate", right_index=True, how="left")
    daily = daily.dropna(subset=["mkt_ret"]).sort_values(["ticker", "marketdate"])
    daily["ar_adj"] = daily["ret"] - daily["mkt_ret"]

    firms = {}
    for tic, g in daily.groupby("ticker", sort=False):
        firms[tic] = {
            "dates": g["marketdate"].to_numpy(),
            "ret": g["ret"].to_numpy(dtype=float),
            "mkt": g["mkt_ret"].to_numpy(dtype=float),
            "ar_adj": g["ar_adj"].to_numpy(dtype=float),
        }
    print(f"  firms with a daily series: {len(firms)}")
    return firms


def market_model_ar(f, pos):
    """Alpha/beta estimated on event days MARKET_MODEL_EST, then AR over the span."""
    lo = pos + MARKET_MODEL_EST[0]
    hi = pos + MARKET_MODEL_EST[1]
    lo = max(lo, 0)
    if hi - lo < MARKET_MODEL_MIN_OBS:
        return None
    y = f["ret"][lo:hi]
    x = f["mkt"][lo:hi]
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < MARKET_MODEL_MIN_OBS or np.std(x[ok]) == 0:
        return None
    beta, alpha = np.polyfit(x[ok], y[ok], 1)
    s = slice(pos - PRE_DAYS, pos + POST_DAYS + 1)
    return f["ret"][s] - (alpha + beta * f["mkt"][s])


def attach_event_returns(ann, firms):
    """Map each announcement to event time and extract the -20..+20 AR vectors."""
    ann = ann.copy()
    ann["event_date"] = assign_event_date(ann["timestamp_utc"])

    rows, ar_adj, ar_mm = [], [], []
    n_no_firm = n_no_day = n_short_pre = n_short_post = n_no_mm = 0

    for rec in ann.itertuples(index=False):
        f = firms.get(rec.code)
        if f is None:
            n_no_firm += 1
            continue
        pos = int(np.searchsorted(f["dates"], np.datetime64(rec.event_date), side="left"))
        if pos >= len(f["dates"]):
            n_no_day += 1
            continue
        if pos < MIN_PRIOR_DAYS:
            n_short_pre += 1
            continue
        if pos + POST_DAYS >= len(f["dates"]):
            n_short_post += 1
            continue

        span = f["ar_adj"][pos - PRE_DAYS: pos + POST_DAYS + 1]
        if len(span) != PRE_DAYS + POST_DAYS + 1 or not np.isfinite(span).all():
            n_short_post += 1
            continue

        mm = market_model_ar(f, pos)
        if mm is None or len(mm) != PRE_DAYS + POST_DAYS + 1 or not np.isfinite(mm).all():
            mm = np.full(PRE_DAYS + POST_DAYS + 1, np.nan)
            n_no_mm += 1

        rows.append(rec)
        ar_adj.append(span)
        ar_mm.append(mm)

    print(f"  unmatched firm: {n_no_firm} | no trading day on/after event: {n_no_day}")
    print(f"  fewer than {MIN_PRIOR_DAYS} prior trading days: {n_short_pre}")
    print(f"  incomplete post-event window: {n_short_post}")
    print(f"  market model not estimable: {n_no_mm} (kept, market-adjusted only)")

    out = pd.DataFrame(rows)
    out["trade_month"] = out["event_date"].dt.to_period("M").astype(str)
    return out, np.array(ar_adj), np.array(ar_mm)


def car(matrix, lo, hi):
    """Sum of daily abnormal returns over event days [lo, hi]."""
    return matrix[:, lo + PRE_DAYS: hi + PRE_DAYS + 1].sum(axis=1)


# --------------------------------------------------------------------------- #
#  3. Estimation
# --------------------------------------------------------------------------- #

def reg(y, df, regressors=("D", "A"), extra=None, cluster="trade_month"):
    """OLS of a CAR on the signals with cluster-robust standard errors."""
    cols = list(regressors) + (list(extra) if extra else [])
    frame = df[cols + [cluster]].copy()
    frame["_y"] = y
    frame = frame.dropna()
    if len(frame) < 50:
        return None
    X = sm.add_constant(frame[cols].astype(float))
    return sm.OLS(frame["_y"].astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": frame[cluster]})


def window_table(df, mat, label_suffix="", regressors=("D", "A")):
    rows = []
    for label, lo, hi in [ANNOUNCEMENT_WINDOW] + WINDOWS:
        res = reg(car(mat, lo, hi), df, regressors=regressors)
        if res is None:
            continue
        row = {"window": label + label_suffix, "N": int(res.nobs)}
        for v in regressors:
            row[f"beta_{v}_bps"] = res.params[v] * 10000
            row[f"p_{v}"] = res.pvalues[v]
        rows.append(row)
    return rows


def permutation_p(df, mat, lo, hi, n_perm=N_PERM, target="D"):
    """Reassign the signal across announcements within calendar month."""
    y = car(mat, lo, hi)
    base = reg(y, df)
    if base is None:
        return np.nan, np.nan
    observed = base.params[target]

    work = df[["D", "A", "ym", "trade_month"]].copy()
    work["_y"] = y
    work = work.dropna()
    yv = work["_y"].to_numpy(dtype=float)
    other = "A" if target == "D" else "D"
    ov = work[other].to_numpy(dtype=float)
    groups = work["trade_month"].to_numpy()
    idx_by_month = [np.flatnonzero(work["ym"].to_numpy() == m)
                    for m in work["ym"].unique()]

    stats_arr = np.empty(n_perm)
    tv = work[target].to_numpy(dtype=float)
    for b in range(n_perm):
        shuffled = tv.copy()
        for idx in idx_by_month:
            shuffled[idx] = RNG.permutation(shuffled[idx])
        X = sm.add_constant(np.column_stack([shuffled, ov]))
        try:
            fit = sm.OLS(yv, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
            stats_arr[b] = fit.params[1]
        except Exception:
            stats_arr[b] = np.nan
    arr = stats_arr[np.isfinite(stats_arr)]
    p = float((np.abs(arr) >= abs(observed)).mean()) if len(arr) else np.nan
    return observed * 10000, p


# --------------------------------------------------------------------------- #
#  4. Figure
# --------------------------------------------------------------------------- #

def make_figure(df, mat):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] figure: matplotlib not installed (pip install matplotlib)")
        return None

    days = list(range(-PRE_DAYS, POST_DAYS + 1))
    betas, los, his, ps = [], [], [], []
    for t in days:
        res = reg(mat[:, t + PRE_DAYS], df)
        ci = res.conf_int()
        betas.append(res.params["D"] * 10000)
        los.append(ci.loc["D"].iloc[0] * 10000)
        his.append(ci.loc["D"].iloc[1] * 10000)
        ps.append(res.pvalues["D"])

    daily_tab = pd.DataFrame({"event_day": days, "beta_D_bps": betas,
                              "ci_lo_bps": los, "ci_hi_bps": his, "p_value": ps})
    daily_tab["cumulative_beta_bps"] = daily_tab["beta_D_bps"].cumsum()
    save_table(daily_tab, "appendix_e_daily_coefficients.csv")

    post = daily_tab[daily_tab["event_day"].between(1, 20)]
    n_sig = int((post["p_value"] < 0.05).sum())
    print(f"  significant post-announcement days at 5%: {n_sig} of 20 "
          "(draft: one, i.e. chance)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.fill_between(days, los, his, color="0.82", label="95% confidence band")
    ax1.plot(days, betas, color="black", linewidth=1.2, marker="o", markersize=3)
    ax1.axhline(0, color="0.35", linestyle="--", linewidth=1)
    ax1.axvline(0, color="firebrick", linestyle=":", linewidth=1)
    ax1.set_ylabel("beta_D (bps/SD)")
    ax1.set_title("Figure 5.2  Divergence and abnormal returns in event time", fontsize=10)
    ax1.legend(fontsize=8)

    ax2.plot(days, daily_tab["cumulative_beta_bps"], color="black", linewidth=1.4)
    ax2.axhline(0, color="0.35", linestyle="--", linewidth=1)
    ax2.axvline(0, color="firebrick", linestyle=":", linewidth=1)
    ax2.set_ylabel("cumulated from day -20 (bps/SD)")
    ax2.set_xlabel("Trading day relative to the disclosure")
    fig.tight_layout()
    path = FIGURES / "figure_5_2_event_time.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  -> saved outputs/figures/{path.name}")
    return daily_tab


# --------------------------------------------------------------------------- #
#  5. Main
# --------------------------------------------------------------------------- #

def main():
    print("=== 1. Announcement-level signals ===")
    ann = build_announcements()

    print("\n=== 2. Daily returns and abnormal returns ===")
    firms = build_daily_matrices(load_daily())

    print("\n=== 3. Event-time alignment ===")
    df, ar_adj, ar_mm = attach_event_returns(ann, firms)
    df = df.reset_index(drop=True)
    print(f"\n  BALANCED SAMPLE: {len(df)} announcements, {df['code'].nunique()} firms, "
          f"{df['trade_month'].nunique()} months")
    check("balanced sample size", float(len(df)), 5288.0, 60.0)
    check("firms", float(df["code"].nunique()), 186.0, 3.0)
    check("months", float(df["trade_month"].nunique()), 54.0, 1.0)

    print("\n=== 4. Table 5.4: market-adjusted CARs by event window ===")
    tab = print_table(window_table(df, ar_adj),
                      cols=["window", "beta_D_bps", "p_D", "beta_A_bps", "p_A", "N"],
                      title="TABLE 5.4  Event-window regressions (bps/SD, "
                            "SEs clustered by month)")
    save_table(tab, "table_5_4_event_windows.csv")

    day0 = tab[tab["window"] == "Day 0 (announcement)"].iloc[0]
    placebo = tab[tab["window"].str.startswith("Days -20")].iloc[0]
    annwin = tab[tab["window"].str.startswith("Announcement window")].iloc[0]
    print("\n--- verification against the draft ---")
    check("betaD day 0", day0["beta_D_bps"], 181.5, 25.0)
    check("betaA day 0", day0["beta_A_bps"], 117.8, 25.0)
    check("betaA announcement window [0,+1]", annwin["beta_A_bps"], 112.5, 25.0)
    check("betaD placebo -20..-2", placebo["beta_D_bps"], 99.5, 25.0)

    # ------------------------------------------------------------------ #
    print("\n=== 5. Appendix E sensitivities ===")
    sens = []

    # (a) control for the pre-announcement run-up
    df["car_pre"] = car(ar_adj, -20, -2)
    res = reg(car(ar_adj, 0, 0), df, extra=["car_pre"])
    sens.append({"test": "Day 0, controlling for run-up (days -20..-2)",
                 "beta_D_bps": res.params["D"] * 10000, "p_D": res.pvalues["D"],
                 "draft": 181.9})

    # (b) market model
    mm_ok = np.isfinite(ar_mm).all(axis=1)
    print(f"  market-model sample: {int(mm_ok.sum())} of {len(df)} announcements")
    dmm = df[mm_ok].reset_index(drop=True)
    mm = ar_mm[mm_ok]
    r_mm0 = reg(car(mm, 0, 0), dmm)
    r_mmp = reg(car(mm, -20, -2), dmm)
    sens.append({"test": "Day 0, market model", "beta_D_bps": r_mm0.params["D"] * 10000,
                 "p_D": r_mm0.pvalues["D"], "draft": 191.2})
    sens.append({"test": "Days -20..-2 placebo, market model",
                 "beta_D_bps": r_mmp.params["D"] * 10000, "p_D": r_mmp.pvalues["D"],
                 "draft": 36.4})

    # (c) past-only (expanding) standardisation
    past = df.dropna(subset=["D_past", "A_past"])
    if len(past) > 200:
        idx = past.index.to_numpy()
        r_past = reg(car(ar_adj[idx], 0, 0), past, regressors=("D_past", "A_past"))
        sens.append({"test": "Day 0, past-only standardisation",
                     "beta_D_bps": r_past.params["D_past"] * 10000,
                     "p_D": r_past.pvalues["D_past"], "draft": 177.4})

    # (d) raw (unwinsorised) daily returns are not re-derived here: load_daily()
    #     applies the +/-25% winsorisation Appendix E specifies for the headline
    #     numbers. The draft reports that raw returns strengthen both the
    #     contemporaneous and pre-event coefficients without changing the reading.

    # (e) firm clustering
    r_firm = reg(car(ar_adj, 0, 0), df, cluster="code")
    sens.append({"test": "Day 0, clustered by firm", "beta_D_bps": r_firm.params["D"] * 10000,
                 "p_D": r_firm.pvalues["D"], "draft": 181.5})

    # (f) knowledge-cutoff split
    pre_cut = df[df["timestamp_utc"] < KNOWLEDGE_CUTOFF].index.to_numpy()
    post_cut = df[df["timestamp_utc"] >= KNOWLEDGE_CUTOFF].index.to_numpy()
    for name, idx in [("before cutoff", pre_cut), ("on/after cutoff", post_cut)]:
        if len(idx) < 200:
            continue
        sub = df.loc[idx]
        r0 = reg(car(ar_adj[idx], 0, 0), sub)
        r_post = reg(car(ar_adj[idx], 2, 20), sub)
        sens.append({"test": f"Day 0, {name} (n={len(idx)})",
                     "beta_D_bps": r0.params["D"] * 10000, "p_D": r0.pvalues["D"],
                     "draft": np.nan})
        sens.append({"test": f"Days +2..+20, {name}",
                     "beta_D_bps": r_post.params["D"] * 10000, "p_D": r_post.pvalues["D"],
                     "draft": np.nan})

    print_table(sens, title="APPENDIX E  Sensitivity checks (betaD, bps/SD)")

    # ------------------------------------------------------------------ #
    print(f"\n=== 6. Permutation inference ({N_PERM} replications) ===")
    for label, lo, hi, expected in [("Day 0", 0, 0, 0.001),
                                    ("Days +2 to +20", 2, 20, 0.451)]:
        beta, p = permutation_p(df, ar_adj, lo, hi)
        print(f"  {label:16s} betaD {beta:+8.1f} bps  permutation p = {p:.3f}  "
              f"(draft {expected})")
        sens.append({"test": f"{label}, permutation p", "beta_D_bps": beta,
                     "p_D": p, "draft": expected})

    save_table(pd.DataFrame(sens), "appendix_e_sensitivities.csv")

    # ------------------------------------------------------------------ #
    print("\n=== 7. Exploratory disagreement taxonomy (descriptive) ===")
    df["abs_D"] = df["D"].abs()
    df["sign_disagree"] = (np.sign(df["M_std"]) != np.sign(df["R_std"])).astype(float)
    for var in ("abs_D", "sign_disagree"):
        r0 = reg(car(ar_adj, 0, 0), df, regressors=(var, "A"))
        rp = reg(car(ar_adj, 2, 20), df, regressors=(var, "A"))
        print(f"  {var:14s} day 0 {r0.params[var] * 10000:+8.1f} (p={r0.pvalues[var]:.3f})"
              f"   days +2..+20 {rp.params[var] * 10000:+8.1f} (p={rp.pvalues[var]:.3f})")

    corpus = load_corpus()[["announcement_id", "category"]]
    df2 = df.merge(corpus, on="announcement_id", how="left")
    labelled = df2["category"].notna() & (df2["category"].astype(str) != "") \
        & (df2["category"].astype(str).str.lower() != "other")
    print(f"\n  announcements with a category label: {int(labelled.sum())} "
          f"({100 * labelled.mean():.1f}%)  (draft: 1,390, 26.3%)")
    cat_rows = []
    for cat, g in df2[labelled].groupby("category"):
        if len(g) < 60:
            continue
        idx = g.index.to_numpy()
        r0 = reg(car(ar_adj[idx], 0, 0), g)
        rp = reg(car(ar_adj[idx], 2, 20), g)
        if r0 is None or rp is None:
            continue
        cat_rows.append({"category": cat, "n": len(g),
                         "day0_bps": r0.params["D"] * 10000, "day0_p": r0.pvalues["D"],
                         "post_bps": rp.params["D"] * 10000, "post_p": rp.pvalues["D"]})
    if cat_rows:
        print_table(cat_rows, title="Category breakdown (not pre-specified - descriptive)")
        save_table(pd.DataFrame(cat_rows), "appendix_e_category_breakdown.csv")

    print("\n=== 8. Figure 5.2 ===")
    make_figure(df, ar_adj)

    print("\nREADING: divergence tracks the announcement-day return and nothing "
          "after it.\nDONE")


if __name__ == "__main__":
    main()

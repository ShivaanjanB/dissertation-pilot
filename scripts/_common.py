"""
Shared helpers for the analysis scripts (19 onwards).

Single source of truth for panel construction, so that every robustness variant
differs from the main specification in exactly one documented way. The panel
logic here reproduces 10_build_panel.py step for step; if the two ever
disagree, 10_build_panel.py is the definition and this file is the bug.

Not a script - nothing here runs on import beyond defining helpers.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "data_intermediate"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
for _d in (TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

CTRL = ["me_z", "be_me_z", "ret_12_1_z", "rvol_252d_z"]

# Analysis window (Section 4.3 / Appendix D). Signal months June 2021 - Dec 2025;
# next-month excess returns therefore extend into January 2026.
WINDOW_START_YM = "2021-06"
WINDOW_END_YM = "2025-12"

# GPT-4o documented knowledge cutoff and frozen snapshot date (Section 5.3).
KNOWLEDGE_CUTOFF = pd.Timestamp("2023-10-01", tz="UTC")
SNAPSHOT_DATE = pd.Timestamp("2024-08-06", tz="UTC")


def load_jsonl(path):
    """Read an append-only JSONL score archive into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"Missing required file: {path}\n"
            "Run the script that produces it first (see REPRODUCTION.md)."
        )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


def to_num(df, cols):
    """In-place numeric coercion. Every parquet in this project is stored as str."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def is_valid(v):
    """The `valid` flag survives the JSONL/parquet round trip as bool or string."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(), s.std(ddof=0)
    return (s - mu) / sd if sd and sd > 0 else s * 0.0


def winsorise(s, lower=0.01, upper=0.99):
    lo, hi = s.quantile([lower, upper])
    return s.clip(lo, hi)


def parse_ts(s):
    """RNS timestamps mix 'T' and space separators - format='mixed' is mandatory.

    Without it pandas returns silent NaT and the firm-month join collapses.
    See HANDOFF.md trap 1.
    """
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


def to_ym(ts):
    """Calendar month label from a UTC-aware timestamp series.

    `dt.to_period` silently drops the timezone and warns about it. Dropping it
    explicitly first is the same operation on UTC wall time, without the noise.
    """
    return ts.dt.tz_localize(None).dt.to_period("M").astype(str)


def save_parquet(df, name):
    """Project convention: everything is cast to str on the way to parquet."""
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].astype(str)
    out.to_parquet(OUT / name, index=False)
    print(f"  -> saved data_intermediate/{name}  ({len(out)} rows)")


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #

def load_scores(machine_file="machine_scores.jsonl", baseline_file="baseline_scores.jsonl"):
    """Load both score archives with timestamps parsed and numerics coerced."""
    M = load_jsonl(OUT / machine_file)
    R = load_jsonl(OUT / baseline_file)
    for d in (M, R):
        d["announcement_id"] = d["announcement_id"].astype(str)
        d["code"] = d["code"].astype(str)
        d["direction_score"] = pd.to_numeric(d["direction_score"], errors="coerce")
        d["timestamp_utc"] = parse_ts(d["timestamp_utc"])
        d["ym"] = to_ym(d["timestamp_utc"])
    nat_m, nat_r = M["timestamp_utc"].isna().sum(), R["timestamp_utc"].isna().sum()
    if nat_m or nat_r:
        print(f"  WARNING: NaT timestamps  M={nat_m}  R={nat_r}  (both must be ~0)")
    return M, R


def load_returns():
    rp = pd.read_parquet(OUT / "returns_panel_universe.parquet")
    rp["ym"] = rp["ym"].astype(str)
    rp["tidm"] = rp["tidm"].astype(str)
    to_num(rp, ["ret_exc_lead1m", "me", "market_equity", "be_me", "ret_12_1", "rvol_252d"])
    return rp


def load_corpus():
    """The scored disclosure corpus (7,706 announcements with full text)."""
    df = pd.read_parquet(OUT / "rns_fulltext_universe.parquet")
    df["announcement_id"] = df["announcement_id"].astype(str)
    df["code"] = df["code"].astype(str)
    df["timestamp_utc"] = parse_ts(df["timestamp_utc"])
    return df


def load_daily():
    """Daily Datastream returns and market caps, winsorised at +/-25% (Appendix E)."""
    d = pd.read_parquet(OUT / "daily_returns.parquet")
    d["marketdate"] = pd.to_datetime(d["marketdate"])
    d["ticker"] = d["ticker"].astype(str)
    to_num(d, ["ret", "close", "mktcap"])
    d = d.dropna(subset=["ret"]).copy()
    d["ret"] = d["ret"].clip(-0.25, 0.25)
    return d.sort_values(["ticker", "marketdate"])


# --------------------------------------------------------------------------- #
#  Panel construction
# --------------------------------------------------------------------------- #

def build_panel(M, R, rp=None, use_valid_filter=True, verbose=True):
    """Aggregate announcement scores to firm-month and join returns + controls.

    This is 10_build_panel.py as a function. `use_valid_filter=False` gives the
    'all disclosures (model validity flag ignored)' row of Table 5.2.
    """
    if rp is None:
        rp = load_returns()

    Muse = M[M["valid"].apply(is_valid)].copy() if use_valid_filter else M.copy()
    if verbose:
        tag = " (valid only)" if use_valid_filter else " (validity flag ignored)"
        print(f"  machine scores used: {len(Muse)} of {len(M)}{tag}")

    m_month = (Muse.groupby(["code", "ym"])
               .agg(M_raw=("direction_score", "median"), n_m=("direction_score", "size"))
               .reset_index())
    r_month = (R.groupby(["code", "ym"])
               .agg(R_raw=("direction_score", "median"), n_r=("direction_score", "size"))
               .reset_index())
    views = m_month.merge(r_month, on=["code", "ym"], how="inner")

    missing = sorted(set(views["code"]) - set(rp["tidm"].dropna()))
    if verbose:
        print(f"  view firms missing returns: {missing[:10]} (should be empty)")

    keep = ["tidm", "ym", "eom", "ret_exc_lead1m", "me", "be_me", "ret_12_1", "rvol_252d"]
    if "size_grp" in rp.columns:
        keep.append("size_grp")
    panel = views.merge(rp[keep], left_on=["code", "ym"], right_on=["tidm", "ym"], how="inner")
    panel = panel[panel["ret_exc_lead1m"].notna()].copy()

    panel["M_std"] = panel.groupby("ym")["M_raw"].transform(zscore)
    panel["R_std"] = panel.groupby("ym")["R_raw"].transform(zscore)
    panel["D"] = (panel["M_std"] - panel["R_std"]) / 2.0
    panel["A"] = (panel["M_std"] + panel["R_std"]) / 2.0
    for c in ["me", "be_me", "ret_12_1", "rvol_252d"]:
        panel[c + "_z"] = panel.groupby("ym")[c].transform(zscore)

    panel["month_dt"] = pd.PeriodIndex(panel["ym"], freq="M").to_timestamp()
    panel["ret_w"] = winsorise(panel["ret_exc_lead1m"])
    if verbose:
        print(f"  panel: {len(panel)} firm-months, {panel['code'].nunique()} firms, "
              f"{panel['ym'].nunique()} months, "
              f"corr(M,R)={panel['M_raw'].corr(panel['R_raw']):.3f}")
    return panel


def load_main_panel(add_derived=True):
    """Load the saved main analysis panel with numerics restored."""
    d = pd.read_parquet(OUT / "analysis_panel_universe.parquet")
    to_num(d, ["D", "A", "M_raw", "R_raw", "M_std", "R_std", "ret_exc_lead1m",
               "me", "be_me", "ret_12_1", "rvol_252d"] + CTRL)
    d["code"] = d["code"].astype(str)
    d["ym"] = d["ym"].astype(str)
    if add_derived:
        d["month_dt"] = pd.PeriodIndex(d["ym"], freq="M").to_timestamp()
        d["ret_w"] = winsorise(d["ret_exc_lead1m"])
    return d


def estimation_sample(d, extra=()):
    """The 3,928 complete cases: D, A, y and all four controls non-missing."""
    cols = ["D", "A", "ret_exc_lead1m"] + CTRL + list(extra)
    return d.dropna(subset=[c for c in cols if c in d.columns]).copy()


# --------------------------------------------------------------------------- #
#  Estimation helpers
# --------------------------------------------------------------------------- #

def fit_twoway(d, ycol="ret_exc_lead1m", regressors=("D", "A"), controls=None,
               entity=True, time=True, cluster="time"):
    """Panel regression matching 12_reg_core.py.

    cluster: 'time' (month), 'entity' (firm), 'both', or None (unadjusted).
    entity/time toggle the fixed-effect structure for Table 5.2 rows 5-7.
    """
    from linearmodels.panel import PanelOLS
    controls = CTRL if controls is None else list(controls)
    X = list(regressors) + controls
    dd = d.set_index(["code", "month_dt"])
    mod = PanelOLS(dd[ycol], dd[X], entity_effects=entity, time_effects=time,
                   drop_absorbed=True)
    if cluster == "time":
        return mod.fit(cov_type="clustered", cluster_time=True)
    if cluster == "entity":
        return mod.fit(cov_type="clustered", cluster_entity=True)
    if cluster == "both":
        return mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    return mod.fit()


def fit_ols_clustered(d, ycol, regressors, controls=None, cluster_col="ym"):
    """Pooled OLS with cluster-robust errors - the 'no fixed effects' rows."""
    import statsmodels.api as sm
    controls = [] if controls is None else list(controls)
    X = list(regressors) + controls
    sub = d.dropna(subset=[ycol] + X + [cluster_col]).copy()
    Xm = sm.add_constant(sub[X].astype(float))
    return sm.OLS(sub[ycol].astype(float), Xm).fit(
        cov_type="cluster", cov_kwds={"groups": sub[cluster_col]})


def coef_row(res, var, label, n=None):
    """Uniform (label, bps, CI, p, N) row from a linearmodels or statsmodels fit."""
    b = float(res.params[var])
    p = float(res.pvalues[var])
    ci = res.conf_int()
    if "lower" in getattr(ci, "columns", []):          # linearmodels
        lo, hi = float(ci.loc[var, "lower"]), float(ci.loc[var, "upper"])
    else:                                              # statsmodels
        lo, hi = float(ci.loc[var].iloc[0]), float(ci.loc[var].iloc[1])
    nobs = int(res.nobs)
    return {"specification": label, "beta_bps": b * 10000, "ci_lo_bps": lo * 10000,
            "ci_hi_bps": hi * 10000, "p_value": p, "N": n if n is not None else nobs}


def print_table(rows, cols=None, title=None):
    df = pd.DataFrame(rows)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    if title:
        print("\n" + "=" * 78)
        print(f"  {title}")
        print("=" * 78)
    with pd.option_context("display.width", 220, "display.max_columns", 50,
                           "display.float_format", lambda v: f"{v:,.3f}"):
        print(df.to_string(index=False))
    return df


def save_table(df, name):
    path = TABLES / name
    df.to_csv(path, index=False)
    print(f"  -> saved outputs/tables/{name}")
    return path


def check(label, got, expected, tol):
    """Print a PASS/CHECK line against the value recorded in the draft."""
    ok = abs(got - expected) <= tol
    print(f"  [{'PASS ' if ok else 'CHECK'}] {label}: got {got:+.3f}, draft {expected:+.3f} "
          f"(tolerance +/-{tol})")
    return ok

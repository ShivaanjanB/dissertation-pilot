"""
STEP 10: Build the analysis panel (D, A, controls, next-month returns).

CRITICAL BUG GUARD: RNS timestamps arrive in mixed formats ('T' vs space
separator). Without format="mixed" pandas silently produces NaT and the join
collapses (this cost hours the first time). The script prints the NaT count so
a silent failure is caught immediately.

Output: data_intermediate/analysis_panel_universe.parquet
        (4,017 firm-months, 187 firms, 55 months, corr(M,R)=0.468)
Runtime: seconds. Free.
"""
import json
from pathlib import Path
import pandas as pd

OUT = Path.cwd() / "data_intermediate"

def load_jsonl(path):
    return pd.DataFrame([json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()])

M = load_jsonl(OUT / "machine_scores.jsonl")
R = load_jsonl(OUT / "baseline_scores.jsonl")
print(f"Machine scores: {len(M)} | Baseline scores: {len(R)}")

for d in (M, R):
    d["announcement_id"] = d["announcement_id"].astype(str)
    d["direction_score"] = pd.to_numeric(d["direction_score"], errors="coerce")
    # THE FIX: format="mixed" handles both 'T' and space separators
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True, errors="coerce", format="mixed")
    d["ym"] = d["timestamp_utc"].dt.to_period("M").astype(str)
    d["code"] = d["code"].astype(str)

print(f"M timestamps NaT: {M['timestamp_utc'].isna().sum()} of {len(M)}  (must be ~0)")
print(f"R timestamps NaT: {R['timestamp_utc'].isna().sum()} of {len(R)}  (must be ~0)")

def is_valid(v):
    if isinstance(v, bool): return v
    if isinstance(v, str): return v.strip().lower() in ("true", "1", "yes")
    return bool(v)

M_valid = M[M["valid"].apply(is_valid)].copy()
print(f"Valid M: {len(M_valid)} of {len(M)}")

m_month = M_valid.groupby(["code","ym"]).agg(M_raw=("direction_score","median"), n_m=("direction_score","size")).reset_index()
r_month = R.groupby(["code","ym"]).agg(R_raw=("direction_score","median")).reset_index()
views = m_month.merge(r_month, on=["code","ym"], how="inner")
print(f"Firm-months with both M and R: {len(views)} | firms: {views['code'].nunique()}")

rp = pd.read_parquet(OUT / "returns_panel_universe.parquet")
rp["ym"] = rp["ym"].astype(str); rp["tidm"] = rp["tidm"].astype(str)
for c in ["ret_exc_lead1m","me","be_me","ret_12_1","rvol_252d"]:
    rp[c] = pd.to_numeric(rp[c], errors="coerce")
print(f"Returns panel: {rp['tidm'].nunique()} firms, {len(rp)} rows")

missing = sorted(set(views['code']) - set(rp['tidm'].dropna()))
print(f"View firms MISSING returns: {missing[:20]}  (should be empty)")

panel = views.merge(rp[["tidm","ym","eom","ret_exc_lead1m","me","be_me","ret_12_1","rvol_252d"]],
                    left_on=["code","ym"], right_on=["tidm","ym"], how="inner")
panel = panel[panel["ret_exc_lead1m"].notna()].copy()

def z(s):
    s = pd.to_numeric(s, errors="coerce"); mu, sd = s.mean(), s.std(ddof=0)
    return (s-mu)/sd if sd and sd > 0 else s*0.0

panel["M_std"] = panel.groupby("ym")["M_raw"].transform(z)
panel["R_std"] = panel.groupby("ym")["R_raw"].transform(z)
panel["D"] = (panel["M_std"]-panel["R_std"])/2.0
panel["A"] = (panel["M_std"]+panel["R_std"])/2.0
for c in ["me","be_me","ret_12_1","rvol_252d"]:
    panel[c+"_z"] = panel.groupby("ym")[c].transform(z)
panel.to_parquet(OUT / "analysis_panel_universe.parquet", index=False)

print(f"\n=== PANEL: {len(panel)} firm-months, {panel['code'].nunique()} firms, {panel['ym'].nunique()} months ===")
print(f"corr(M,R) = {panel['M_raw'].corr(panel['R_raw']):.3f}   (expect 0.468)")
print("DONE")

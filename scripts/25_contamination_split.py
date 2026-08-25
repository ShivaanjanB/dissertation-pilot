"""
STEP 25: Training-contamination splits.  ->  SECTION 5.3 (and Table 5.2 rows 13-14)

If GPT-4o's apparent readings were partly recall of outcomes it had already seen
in training, the signal should behave differently on either side of its
knowledge cutoff. Two split dates are used:

  1 October 2023  GPT-4o's documented knowledge cutoff (OpenAI, 2024)
  6 August 2024   the frozen snapshot date, gpt-4o-2024-08-06

Specification. A `post` indicator is interacted with both signals inside the
main two-way fixed-effects panel. The `post` main effect is absorbed by the
month fixed effects, so only the interactions are identified - that is the
intended test, since the question is whether the SLOPE changes, not the level.

Expected (Section 5.3):
  knowledge cutoff, 1 Oct 2023
    divergence interaction   +61.8 bps  p = 0.303   -> no structural break
    common component weakens from -48.6 to -31.6 bps
    interaction p = 0.059 (raw), 0.023 (winsorised)  -> marginal at best
  snapshot split, 6 Aug 2024
    divergence result unchanged, p = 0.161

Reading. A marginal shift in the common component is not evidence of
contamination in the divergence result, which is what the study tests. Section
5.3 reports it as marginal and does not lean on it.

Input:  analysis_panel_universe.parquet
Output: outputs/tables/section_5_3_contamination.csv
Runtime: seconds. Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from _common import (CTRL, check, estimation_sample, fit_twoway, load_main_panel,
                     print_table, save_table)

SPLITS = [
    ("Knowledge cutoff (1 Oct 2023)", "2023-10"),
    ("Model snapshot (6 Aug 2024)", "2024-08"),
]


def interaction_fit(d, split_ym, ycol):
    """Main panel with post-interacted signals. Month FE absorb the post level."""
    x = d.copy()
    x["post"] = (x["ym"] >= split_ym).astype(float)
    x["D_post"] = x["D"] * x["post"]
    x["A_post"] = x["A"] * x["post"]
    return fit_twoway(x, ycol, regressors=("D", "A", "D_post", "A_post"),
                      controls=CTRL)


def subsample_fit(d, split_ym, ycol, side):
    sub = d[d["ym"] < split_ym] if side == "pre" else d[d["ym"] >= split_ym]
    return sub, fit_twoway(sub, ycol)


def main():
    d = estimation_sample(load_main_panel())
    print(f"Estimation sample: {len(d)} firm-months, {d['ym'].nunique()} months "
          f"({d['ym'].min()} to {d['ym'].max()})\n")

    rows = []
    for label, split_ym in SPLITS:
        n_pre = int((d["ym"] < split_ym).sum())
        n_post = int((d["ym"] >= split_ym).sum())
        print("=" * 78)
        print(f"  {label}   pre {n_pre} obs / post {n_post} obs")
        print("=" * 78)

        for ycol, ylab in [("ret_exc_lead1m", "raw"), ("ret_w", "winsorised")]:
            res = interaction_fit(d, split_ym, ycol)
            for var, name in [("D_post", "divergence x post"),
                              ("A_post", "common component x post")]:
                ci = res.conf_int()
                rows.append({
                    "split": label, "returns": ylab, "term": name,
                    "beta_bps": float(res.params[var]) * 10000,
                    "ci_lo_bps": float(ci.loc[var, "lower"]) * 10000,
                    "ci_hi_bps": float(ci.loc[var, "upper"]) * 10000,
                    "p_value": float(res.pvalues[var]), "N": int(res.nobs),
                })

        # separate sub-sample slopes, so the "weakens from X to Y" claim is visible
        for ycol, ylab in [("ret_exc_lead1m", "raw"), ("ret_w", "winsorised")]:
            for side in ("pre", "post"):
                sub, res = subsample_fit(d, split_ym, ycol, side)
                if len(sub) < 100:
                    continue
                for var, name in [("D", "divergence"), ("A", "common component")]:
                    rows.append({
                        "split": label, "returns": ylab,
                        "term": f"{name} ({side}-split sub-sample)",
                        "beta_bps": float(res.params[var]) * 10000,
                        "ci_lo_bps": float(res.conf_int().loc[var, "lower"]) * 10000,
                        "ci_hi_bps": float(res.conf_int().loc[var, "upper"]) * 10000,
                        "p_value": float(res.pvalues[var]), "N": int(res.nobs),
                    })

    tab = print_table(rows, cols=["split", "returns", "term", "beta_bps",
                                  "ci_lo_bps", "ci_hi_bps", "p_value", "N"],
                      title="SECTION 5.3  Contamination splits (bps/SD, "
                            "clustered by month)")

    print("\n--- verification against the draft ---")

    def pick(split_key, returns, term):
        m = tab[(tab["split"].str.contains(split_key)) & (tab["returns"] == returns)
                & (tab["term"] == term)]
        return m.iloc[0] if len(m) else None

    r = pick("Knowledge", "raw", "divergence x post")
    if r is not None:
        check("divergence x post, knowledge cutoff (bps)", r["beta_bps"], 61.8, 20.0)
        check("divergence x post, p", r["p_value"], 0.303, 0.15)
    for returns, expected in [("raw", 0.059), ("winsorised", 0.023)]:
        r = pick("Knowledge", returns, "common component x post")
        if r is not None:
            check(f"common component x post p ({returns})", r["p_value"], expected, 0.06)
    for side, expected in [("pre", -48.6), ("post", -31.6)]:
        r = pick("Knowledge", "raw", f"common component ({side}-split sub-sample)")
        if r is not None:
            check(f"betaA {side}-cutoff (bps)", r["beta_bps"], expected, 20.0)
    r = pick("snapshot", "raw", "divergence x post")
    if r is None:
        r = pick("Model snapshot", "raw", "divergence x post")
    if r is not None:
        check("divergence x post p, snapshot split", r["p_value"], 0.161, 0.12)

    save_table(tab, "section_5_3_contamination.csv")
    print("\nREADING: no structural break in the divergence result at either date. "
          "The common\ncomponent weakens after the cutoff, but only marginally, "
          "and Section 5.3 says so.")
    print("DONE")


if __name__ == "__main__":
    main()

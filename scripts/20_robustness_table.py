"""
STEP 20: The fourteen-specification robustness table.  ->  TABLE 5.2 + FIGURE 5.1
         (Section 5.2)

Reports the divergence coefficient across fixed-effect structures, clustering
choices, the untruncated FinBERT baseline, sample-selection and universe
eligibility rules, and both sides of the GPT-4o knowledge cutoff. Also runs the
quintile sort on D reported in the same section.

Sample discipline. Rows 1-10 are estimated on the SAME 3,928 complete cases, so
they differ from the main specification in exactly one thing each. Rows 11, 12
and 13-14 change the sample deliberately and report their own N.

Row 10 needs data_intermediate/analysis_panel_chunked.parquet from
22_finbert_chunked.py. If that file is absent the row is skipped with a notice
rather than silently dropped.

Expected (Table 5.2), beta_D in bps/SD:
   1 Main specification (two-way FE, controls)      +11.4  [-56.5, +79.4]  0.742
   2 Winsorised returns (1%/99%)                    +12.0  [-46.6, +70.5]  0.689
   3 No fixed effects, no controls                  +22.8  [-36.7, +82.4]  0.453
   4 No fixed effects, with controls                 +7.4  [-53.8, +68.6]  0.813
   5 Firm fixed effects only                         +2.9  [-68.0, +73.8]  0.936
   6 Month fixed effects only                        +5.6  [-61.6, +72.7]  0.871
   7 Two-way fixed effects, no controls              -0.9  [-65.9, +64.2]  0.980
   8 Clustered by firm                              +11.4  [-46.6, +69.4]  0.699
   9 Clustered two-way (firm and month)             +11.4  [-54.1, +77.0]  0.733
  10 Full-document (chunked) FinBERT baseline        +5.0  [-55.3, +65.2]  0.872
  11 All disclosures (validity flag ignored)        +14.9  [-50.0, +79.7]  0.653   N=4,315
  12 Point-in-time universe eligibility              +9.6  [-57.1, +76.4]  0.777   N=2,726
  13 Before the knowledge cutoff                    -58.5  [-144.3, +27.3] 0.181
  14 On or after the knowledge cutoff               +46.1  [-51.0, +143.1] 0.352
  Quintile sort on D: top-minus-bottom +0.93 pp/month, non-monotonic, p=0.065
  Range -58.5 to +46.1, sign changes, every interval contains zero.

Input:  analysis_panel_universe.parquet, machine_scores.jsonl,
        baseline_scores.jsonl, returns_panel_universe.parquet,
        analysis_panel_chunked.parquet (optional, from step 22)
Output: outputs/tables/table_5_2_robustness.csv
        outputs/figures/figure_5_1_robustness.png
Runtime: under a minute. Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

from _common import (CTRL, FIGURES, OUT, build_panel, coef_row, estimation_sample,
                     fit_ols_clustered, fit_twoway, load_main_panel, load_returns,
                     load_scores, print_table, save_table, to_num)

CUTOFF_YM = "2023-10"          # GPT-4o documented knowledge cutoff, 1 October 2023


def chunked_row(base, label):
    """Row 10: swap in the untruncated chunked FinBERT comparison view, holding
    the estimation sample fixed at the same 3,928 observations."""
    path = OUT / "analysis_panel_chunked.parquet"
    if not path.exists():
        print(f"  [skip] {label}: analysis_panel_chunked.parquet not found "
              "- run 22_finbert_chunked.py first")
        return None
    ch = pd.read_parquet(path)
    to_num(ch, ["D", "A"])
    ch["code"] = ch["code"].astype(str)
    ch["ym"] = ch["ym"].astype(str)
    ch = ch[["code", "ym", "D", "A"]].rename(columns={"D": "D_ch", "A": "A_ch"})

    merged = base.merge(ch, on=["code", "ym"], how="inner")
    dropped = len(base) - len(merged)
    if dropped:
        print(f"  note: {dropped} of {len(base)} rows have no chunked counterpart")
    merged = merged.drop(columns=["D", "A"]).rename(columns={"D_ch": "D", "A_ch": "A"})
    res = fit_twoway(merged, "ret_exc_lead1m")
    return coef_row(res, "D", label)


def all_disclosures_row(label):
    """Row 11: rebuild the panel without the model's validity flag."""
    M, R = load_scores()
    rp = load_returns()
    panel = build_panel(M, R, rp, use_valid_filter=False, verbose=True)
    sub = estimation_sample(panel)
    res = fit_twoway(sub, "ret_exc_lead1m")
    return coef_row(res, "D", label)


def pit_eligibility_row(base, label):
    """Row 12: keep only firm-months that were themselves large or mega cap."""
    if "size_grp" not in base.columns:
        rp = load_returns()
        if "size_grp" not in rp.columns:
            print(f"  [skip] {label}: size_grp not present in the returns panel")
            return None
        sg = rp[["tidm", "ym", "size_grp"]].rename(columns={"tidm": "code"})
        base = base.merge(sg, on=["code", "ym"], how="left")
    sub = base[base["size_grp"].astype(str).str.lower().isin(["large", "mega"])].copy()
    print(f"  point-in-time eligible: {len(sub)} of {len(base)} firm-months")
    res = fit_twoway(sub, "ret_exc_lead1m")
    return coef_row(res, "D", label)


def quintile_sort(base):
    """Top-minus-bottom quintile spread on D, unclustered t-test."""
    d = base.copy()
    d["D_q"] = pd.qcut(d["D"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    means = d.groupby("D_q", observed=True)["ret_w"].mean() * 100
    print("\n--- Quintile sort on D (winsorised returns, %/month) ---")
    print("  " + "   ".join(f"{k}:{v:+.3f}" for k, v in means.items()))
    q1 = d[d["D_q"] == "Q1"]["ret_w"]
    q5 = d[d["D_q"] == "Q5"]["ret_w"]
    t, p = stats.ttest_ind(q5, q1)
    spread = (q5.mean() - q1.mean()) * 100
    vals = means.values
    monotone = bool(np.all(np.diff(vals) > 0) or np.all(np.diff(vals) < 0))
    print(f"  Q5-Q1 spread: {spread:+.3f} pp/month (t={t:+.2f}, p={p:.3f}, unclustered)")
    print(f"  monotonic: {monotone}   (draft: not monotonic, spread +0.93 pp, p=0.065)")
    return {"q5_minus_q1_pp": spread, "p_unclustered": p, "monotonic": monotone}


def make_figure(tab):
    """Figure 5.1: forest plot of beta_D with 95% CIs and the +/-75 bp band."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] figure: matplotlib not installed (pip install matplotlib)")
        return

    t = tab.iloc[::-1].reset_index(drop=True)        # first spec at the top
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.8))
    ax.axvspan(-75, 75, color="0.85", zorder=0,
               label="+/-75 bp equivalence bound")
    ax.axvline(0, color="0.35", linestyle="--", linewidth=1, zorder=1)
    ax.errorbar(t["beta_bps"], y,
                xerr=[t["beta_bps"] - t["ci_lo_bps"], t["ci_hi_bps"] - t["beta_bps"]],
                fmt="o", color="black", markersize=4, capsize=3, linewidth=1, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(t["specification"], fontsize=8)
    ax.set_xlabel("Divergence coefficient (basis points per standard deviation)")
    ax.set_title("Figure 5.1  Divergence estimate across fourteen specifications",
                 fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.margins(y=0.02)
    fig.tight_layout()
    path = FIGURES / "figure_5_1_robustness.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  -> saved outputs/figures/{path.name}")


def main():
    panel = load_main_panel()
    base = estimation_sample(panel)
    print(f"Common estimation sample: {len(base)} firm-months, "
          f"{base['code'].nunique()} firms, {base['ym'].nunique()} months\n")

    rows = []

    # ---- rows 1-9: same sample, one change each -------------------------- #
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m"), "D",
                         "Main specification (two-way FE, controls)"))
    rows.append(coef_row(fit_twoway(base, "ret_w"), "D",
                         "Winsorised returns (1%/99%)"))
    rows.append(coef_row(fit_ols_clustered(base, "ret_exc_lead1m", ["D", "A"], controls=[]),
                         "D", "No fixed effects, no controls"))
    rows.append(coef_row(fit_ols_clustered(base, "ret_exc_lead1m", ["D", "A"], controls=CTRL),
                         "D", "No fixed effects, with controls"))
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m", entity=True, time=False),
                         "D", "Firm fixed effects only"))
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m", entity=False, time=True),
                         "D", "Month fixed effects only"))
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m", controls=[]),
                         "D", "Two-way fixed effects, no controls"))
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m", cluster="entity"),
                         "D", "Clustered by firm"))
    rows.append(coef_row(fit_twoway(base, "ret_exc_lead1m", cluster="both"),
                         "D", "Clustered two-way (firm and month)"))

    # ---- row 10: untruncated FinBERT ------------------------------------- #
    r10 = chunked_row(base, "Full-document (chunked) FinBERT baseline")
    if r10:
        rows.append(r10)

    # ---- rows 11-12: sample-selection and eligibility --------------------- #
    print("\n--- Row 11: all disclosures (validity flag ignored) ---")
    rows.append(all_disclosures_row("All disclosures (model validity flag ignored)"))

    print("\n--- Row 12: point-in-time universe eligibility ---")
    r12 = pit_eligibility_row(panel, "Point-in-time universe eligibility")
    if r12:
        rows.append(r12)

    # ---- rows 13-14: knowledge-cutoff split ------------------------------ #
    pre = base[base["ym"] < CUTOFF_YM].copy()
    post = base[base["ym"] >= CUTOFF_YM].copy()
    print(f"\n--- Rows 13-14: split at 1 Oct 2023 "
          f"(pre {len(pre)} obs / {pre['ym'].nunique()} months, "
          f"post {len(post)} obs / {post['ym'].nunique()} months) ---")
    rows.append(coef_row(fit_twoway(pre, "ret_exc_lead1m"), "D",
                         "Before the knowledge cutoff"))
    rows.append(coef_row(fit_twoway(post, "ret_exc_lead1m"), "D",
                         "On or after the knowledge cutoff"))

    tab = print_table(rows, cols=["specification", "beta_bps", "ci_lo_bps",
                                  "ci_hi_bps", "p_value", "N"],
                      title="TABLE 5.2  Divergence coefficient across specifications "
                            "(bps per SD)")

    # ---- the claims made about the table --------------------------------- #
    print("\n--- claims in Section 5.2 ---")
    print(f"  range: {tab['beta_bps'].min():+.1f} to {tab['beta_bps'].max():+.1f} bps "
          "(draft: -58.5 to +46.1)")
    print(f"  changes sign: {bool((tab['beta_bps'] > 0).any() and (tab['beta_bps'] < 0).any())}")
    contains_zero = ((tab["ci_lo_bps"] <= 0) & (tab["ci_hi_bps"] >= 0))
    print(f"  intervals containing zero: {int(contains_zero.sum())} of {len(tab)} "
          "(draft: every one)")
    if not contains_zero.all():
        print("  NOTE: the following intervals exclude zero and contradict the draft:")
        print(tab[~contains_zero][["specification", "ci_lo_bps", "ci_hi_bps"]]
              .to_string(index=False))

    quintile_sort(base)

    save_table(tab, "table_5_2_robustness.csv")
    make_figure(tab)
    print("\nDONE")


if __name__ == "__main__":
    main()

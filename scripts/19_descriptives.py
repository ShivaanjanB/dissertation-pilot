"""
STEP 19: Descriptive statistics for the analysis panel.  ->  TABLE 5.0 (Section 5.1)

Reports N, mean, SD, P10, median and P90 for the two constructed signals, the
two raw views before standardisation, next-month excess returns and the four
within-month standardised controls.

Note on N. D, A, size and returns are populated for every panel row (4,017),
while book-to-market, momentum and trailing volatility are missing for 41, 45
and 25 firm-months. That is why the regressions estimate on 3,928 complete
cases, and the table reports each variable's own N rather than the intersection.

Expected (Table 5.0):
  D                4,017  mean -0.00  sd 0.52  P10 -0.63  med +0.00  P90 +0.62
  A                4,017  mean -0.00  sd 0.86  P10 -1.11  med +0.09  P90 +1.00
  M (pre-std)      4,017  mean +0.40  sd 0.36  P10 -0.20  med +0.50  P90 +0.80
  R (pre-std)      4,017  mean +0.44  sd 0.45  P10 -0.02  med +0.47  P90 +0.94
  next-mo excess   4,017  mean -0.10% sd 9.93% P10 -11.77% med -0.03% P90 +11.17%
  size (z)         4,017 | b/m (z) 3,976 | momentum (z) 3,972 | trailing vol (z) 3,992
  D range [-2.31, +1.90];  corr(M_raw, R_raw) = 0.468

Input:  data_intermediate/analysis_panel_universe.parquet
Output: outputs/tables/table_5_0_descriptives.csv  (+ a markdown copy to paste)
Runtime: seconds. Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from _common import CTRL, ROOT, check, load_main_panel, save_table

PCT_VARS = {"ret_exc_lead1m"}          # reported in percent, not raw units

VARS = [
    ("D", "D (divergence)"),
    ("A", "A (common component)"),
    ("M_raw", "Machine view M (pre-standardisation)"),
    ("R_raw", "Comparison view R (pre-standardisation)"),
    ("ret_exc_lead1m", "Next-month excess return"),
    ("me_z", "Size (z)"),
    ("be_me_z", "Book-to-market (z)"),
    ("ret_12_1_z", "Momentum (z)"),
    ("rvol_252d_z", "Trailing volatility (z)"),
]


def main():
    d = load_main_panel()
    print(f"Panel: {len(d)} firm-months, {d['code'].nunique()} firms, "
          f"{d['ym'].nunique()} months")

    rows = []
    for col, label in VARS:
        s = pd.to_numeric(d[col], errors="coerce").dropna()
        scale = 100.0 if col in PCT_VARS else 1.0
        suffix = "%" if col in PCT_VARS else ""
        q10, q50, q90 = s.quantile([0.10, 0.50, 0.90])
        rows.append({
            "Variable": label,
            "N": len(s),
            "Mean": f"{s.mean() * scale:+.2f}{suffix}",
            "SD": f"{s.std() * scale:.2f}{suffix}",
            # Min and Max are reported because Section 5.1 cites the range of D
            # and the return tails; a table that omits them forces the reader to
            # take those figures on trust.
            "Min": f"{s.min() * scale:+.2f}{suffix}",
            "P10": f"{q10 * scale:+.2f}{suffix}",
            "Median": f"{q50 * scale:+.2f}{suffix}",
            "P90": f"{q90 * scale:+.2f}{suffix}",
            "Max": f"{s.max() * scale:+.2f}{suffix}",
            # unformatted columns so the table can be checked numerically
            "_mean": s.mean() * scale, "_sd": s.std() * scale,
            "_p10": q10 * scale, "_p50": q50 * scale, "_p90": q90 * scale,
        })

    tab = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("  TABLE 5.0  Descriptive statistics, analysis panel")
    print("=" * 78)
    print(tab[["Variable", "N", "Mean", "SD", "Min", "P10", "Median",
               "P90", "Max"]].to_string(index=False))

    # ---- the sentences in Section 5.1 that cite specific numbers ----
    print("\n--- Section 5.1 supporting figures ---")
    dser = pd.to_numeric(d["D"], errors="coerce")
    print(f"  D range: [{dser.min():+.2f}, {dser.max():+.2f}]   (draft: [-2.31, +1.90])")
    print(f"  share of D exactly zero: {(dser == 0).mean() * 100:.2f}%  "
          "(draft: 'no mass at zero')")
    corr = d["M_raw"].corr(d["R_raw"])
    ret = pd.to_numeric(d["ret_exc_lead1m"], errors="coerce")
    print(f"  return tails: min {ret.min() * 100:+.1f}%, max {ret.max() * 100:+.1f}%  "
          "(draft: near -70% and +85%)")
    print(f"  corr(D, A) = {dser.corr(pd.to_numeric(d['A'], errors='coerce')):+.3f}  "
          "(orthogonal by construction, draft: 0.000)")

    print("\n--- verification against the draft ---")
    check("corr(M_raw, R_raw)", corr, 0.468, 0.005)
    check("panel firm-months", float(len(d)), 4017.0, 25.0)
    check("firms", float(d["code"].nunique()), 187.0, 2.0)
    check("months", float(d["ym"].nunique()), 55.0, 1.0)
    n_complete = len(d.dropna(subset=["D", "A", "ret_exc_lead1m"] + CTRL))
    check("complete cases (regression N)", float(n_complete), 3928.0, 25.0)
    for col, target in [("be_me_z", 41), ("ret_12_1_z", 45), ("rvol_252d_z", 25)]:
        miss = int(pd.to_numeric(d[col], errors="coerce").isna().sum())
        check(f"missing {col}", float(miss), float(target), 5.0)


    # ---- coefficient scaling convention -------------------------------- #
    # Every coefficient in the dissertation is printed as (coefficient x 10,000)
    # and labelled "bps per standard deviation". That label refers to the
    # standardised VIEWS: M and R each carry unit within-month variance. It does
    # NOT mean per standard deviation of D, because D enters the regression as
    # constructed, (M_std - R_std)/2, and is never rescaled. The two readings
    # differ by a factor of SD(D), so the convention has to be stated somewhere
    # or every magnitude in the study is ambiguous.
    print("\n--- coefficient scaling convention (state this in Section 3.4) ---")
    sd_d = float(pd.to_numeric(d["D"], errors="coerce").std())
    sd_a = float(pd.to_numeric(d["A"], errors="coerce").std())
    print(f"  SD(D) = {sd_d:.3f}   SD(A) = {sd_a:.3f}")
    print("  Coefficients are per UNIT of D, where D = (M_std - R_std)/2 and")
    print("  M_std, R_std have unit within-month variance. They are NOT per SD of D.")
    print(f"  To read any coefficient per standard deviation OF D, multiply by {sd_d:.3f}:")
    for label, per_unit in [("betaD main specification (+11.4)", 11.4),
                            ("betaD winsorised (+12.0)", 12.0),
                            ("equivalence band (+/-75)", 75.0)]:
        print(f"    {label:34s} {per_unit:+7.1f} per unit  ->  "
              f"{per_unit * sd_d:+6.1f} per SD of D")
    print("  Both readings are defensible. Only silence about which one is in use is not.")

    # Internal consistency check worth citing in the text: with M and R each
    # standardised and correlated at rho, SD(D) and SD(A) are pinned exactly.
    rho = d["M_raw"].corr(d["R_raw"])
    implied_d = ((1 - rho) / 2) ** 0.5
    implied_a = ((1 + rho) / 2) ** 0.5
    print(f"\n  consistency check: rho = {rho:.3f} implies SD(D) = {implied_d:.3f} "
          f"and SD(A) = {implied_a:.3f}")
    check("SD(D) matches the value implied by rho", sd_d, implied_d, 0.02)
    check("SD(A) matches the value implied by rho", sd_a, implied_a, 0.02)

    save_table(tab.drop(columns=[c for c in tab.columns if c.startswith("_")]),
               "table_5_0_descriptives.csv")

    md = ROOT / "outputs" / "tables" / "table_5_0_descriptives.md"
    md.write_text(
        tab[["Variable", "N", "Mean", "SD", "Min", "P10", "Median", "P90", "Max"]]
        .to_markdown(index=False), encoding="utf-8")
    print("  -> saved outputs/tables/table_5_0_descriptives.md")
    print("\nDONE")


if __name__ == "__main__":
    main()

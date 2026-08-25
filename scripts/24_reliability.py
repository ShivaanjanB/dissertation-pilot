"""
STEP 24: Measurement error and the reliability-adjusted band.  ->  SECTION 5.4

Every bound in Section 5.4 is a bound on a MEASURED regressor. D is the
difference of two machine readings, each a single draw at temperature zero, so
it carries measurement error, and classical measurement error in a regressor
attenuates its coefficient toward zero. That makes the reported equivalence band
conservative: the true effect the design can accommodate is larger than the
measured one.

Method
  The truncated and chunked FinBERT scores are two readings of the same
  disclosure by the same model under the same label set, differing only in how
  much of the document each sees. Treating them as parallel measurements of the
  comparison view, reliability is their correlation at the firm-month level
  after within-month standardisation - the level at which the regressor enters
  the panel.

  With reliability rho, a coefficient measured at b implies a true coefficient
  near b / rho, and an equivalence band of +/-delta on the measured regressor
  corresponds to roughly +/-delta / rho on an error-free construct.

Assumption, stated plainly. Reliability is estimated for the COMPARISON view,
because that is the only view with two independent readings. Section 5.4 applies
that figure to the divergence regressor. There is no repeated draw of the
machine view, so this is an assumption, not a measurement, and the script says
so in its output. A repeated-draw reliability estimate for the machine view is
the cheapest available improvement to the bound - Section 6 flags it as such,
and 24b below prices it.

Expected:
  firm-month reliability                 0.859
  equivalence band +/-75 bps  ->  error-free band  ~ +/-87 bps
  disattenuated betaD  =  +12.0 / 0.859  ~  +14.0 bps (winsorised)

Input:  baseline_scores.jsonl, baseline_scores_chunked.jsonl (step 22),
        analysis_panel_universe.parquet
Output: outputs/tables/section_5_4_reliability.csv
Runtime: seconds. Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import (OUT, check, estimation_sample, fit_twoway, load_jsonl,
                     load_main_panel, parse_ts, print_table, save_table, to_ym,
                     zscore)

TOST_BAND_BPS = 75.0            # the band Section 5.4 concludes at
COST_PER_DISCLOSURE = 0.004     # observed GPT-4o cost per scored disclosure


def firm_month(df, name):
    """Median to firm-month, then standardise within month - the panel's own rule."""
    d = df.copy()
    d["announcement_id"] = d["announcement_id"].astype(str)
    d["code"] = d["code"].astype(str)
    d["direction_score"] = pd.to_numeric(d["direction_score"], errors="coerce")
    d["ym"] = to_ym(parse_ts(d["timestamp_utc"]))
    g = (d.dropna(subset=["direction_score"])
         .groupby(["code", "ym"])["direction_score"].median().reset_index())
    g[name] = g.groupby("ym")["direction_score"].transform(zscore)
    return g[["code", "ym", name]]


def main():
    chunk_path = OUT / "baseline_scores_chunked.jsonl"
    if not chunk_path.exists():
        raise SystemExit(
            "baseline_scores_chunked.jsonl not found.\n"
            "Reliability needs two parallel readings of the comparison view - "
            "run 22_finbert_chunked.py first."
        )

    trunc = firm_month(load_jsonl(OUT / "baseline_scores.jsonl"), "R_trunc")
    chunk = firm_month(load_jsonl(chunk_path), "R_chunk")
    both = trunc.merge(chunk, on=["code", "ym"], how="inner").dropna()
    print(f"Parallel firm-month measurements: {len(both)} "
          f"({both['code'].nunique()} firms, {both['ym'].nunique()} months)")

    rho = float(both["R_trunc"].corr(both["R_chunk"]))
    check("firm-month reliability", rho, 0.859, 0.04)

    # Spearman-Brown: reliability of the AVERAGE of the two readings, reported
    # for context - the panel uses one reading, so rho itself is the relevant figure.
    sb = 2 * rho / (1 + rho)
    print(f"  Spearman-Brown reliability of the two-reading average: {sb:.3f} "
          "(context only; the panel uses a single reading)")

    adjusted = TOST_BAND_BPS / rho
    print(f"\n  equivalence band on the measured regressor: +/-{TOST_BAND_BPS:.0f} bps")
    print(f"  corresponding band on an error-free construct: +/-{adjusted:.0f} bps  "
          "(draft: ~87)")
    check("measurement-error-adjusted band (bps)", adjusted, 87.0, 6.0)

    # disattenuated point estimates
    d = estimation_sample(load_main_panel())
    rows = []
    for ycol, lab in [("ret_exc_lead1m", "raw"), ("ret_w", "winsorised")]:
        res = fit_twoway(d, ycol)
        b = float(res.params["D"]) * 10000
        rows.append({"returns": lab, "betaD_measured_bps": b,
                     "betaD_disattenuated_bps": b / rho,
                     "p_value": float(res.pvalues["D"])})
    print_table(rows, title="Disattenuated divergence coefficient (bps/SD)")

    print("\n  ASSUMPTION: reliability is measured on the COMPARISON view, the "
          "only view\n  with two independent readings, and applied to the "
          "divergence regressor.\n  There is no repeated draw of the machine "
          "view, so this is an assumption.")

    n_corpus = len(load_jsonl(OUT / "baseline_scores.jsonl"))
    print(f"\n  Cost of closing that gap: a second temperature-zero draw of the "
          f"machine view\n  over {n_corpus} disclosures would cost about "
          f"${n_corpus * COST_PER_DISCLOSURE:.0f} and would replace the "
          "assumption with a measurement.")

    out = pd.DataFrame([{
        "n_firm_months": len(both), "reliability_rho": rho,
        "spearman_brown_two_readings": sb,
        "tost_band_measured_bps": TOST_BAND_BPS,
        "tost_band_error_free_bps": adjusted,
        "betaD_measured_winsorised_bps": rows[1]["betaD_measured_bps"],
        "betaD_disattenuated_winsorised_bps": rows[1]["betaD_disattenuated_bps"],
    }])
    save_table(out, "section_5_4_reliability.csv")
    print("\nREADING: the reported bound understates how large a true effect this "
          "design can accommodate.")
    print("DONE")


if __name__ == "__main__":
    main()

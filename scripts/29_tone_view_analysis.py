"""
STEP 29: What the full-corpus tone rescore shows.  ->  APPENDIX I at full scale
         (and a new robustness row for Table 5.2)

Appendix I bounds the task component of D on 341 disclosures and states that the
full rescore was not funded. Step 28 funds it. This script reports what it buys.

The question. D as reported = GPT-4o FORECAST minus FinBERT TONE. Two things
differ at once: the reader and the question. Holding the reader, snapshot,
temperature and corpus fixed and changing only the question isolates the task
component, so what survives is attributable to the readers.

Three comparisons, in increasing order of what they let you say.

  1. Announcement level. How far the forecast and tone readings of the SAME
     document diverge, and whether matching the task moves GPT-4o closer to
     FinBERT. This is Appendix I's pilot, now on the whole corpus rather than
     341 disclosures, so it no longer rests on ten firms.

  2. Panel level, task isolated. Rebuild the firm-month panel with the tone view
     in place of the forecast view, holding the estimation sample fixed at the
     main specification's complete cases and holding the validity screen fixed
     at machine_v1's. The ONLY change is the question asked. If betaD stays
     null, the null is not an artefact of the question.

  3. Panel level, tone view as primary. What the study would report if the tone
     view replaced the forecast view outright. Reported because it is the
     obvious next question, and labelled as a DIFFERENT STUDY rather than a
     robustness check - it measures reader disagreement about tone, not the
     forecast-versus-tone divergence the dissertation defines and tests.

Honest reading of what a full-corpus rescore can and cannot settle. It removes
the sample limitation from Appendix I. It does NOT remove the construct caveat:
a prompted tone score and FinBERT's own tone construct are still different
things, differing in scale, output format and training. Matching the question
narrows the gap; it does not close it.

Expected from the 341-disclosure pilot, for orientation - the full corpus will
move these, and moving is not failure:
  corr(forecast, tone) 0.847, sign agreement 91.5%
  tone more positive: +0.512 vs +0.374 (paired, p < 0.001)
  corr with full-document FinBERT rises 0.497 -> 0.610
  matching the task removes 15.0% of the variance in D; corr(D, D_matched) 0.843
  full-corpus rationale proxy gave betaD +14.3 bps (p = 0.604)

Input:  machine_scores.jsonl, machine_scores_tone_full.jsonl (step 28),
        baseline_scores.jsonl, baseline_scores_chunked.jsonl (optional),
        returns_panel_universe.parquet, analysis_panel_universe.parquet
Output: data_intermediate/analysis_panel_tone.parquet
        outputs/tables/appendix_i_full_corpus_tone.csv
        outputs/tables/appendix_i_tone_agreement.csv
Runtime: seconds. Free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

from _common import (OUT, build_panel, check, coef_row, estimation_sample,
                     fit_twoway, is_valid, load_jsonl, load_main_panel,
                     load_returns, load_scores, parse_ts, print_table,
                     save_parquet, save_table, to_ym)

TONE_JSONL = OUT / "machine_scores_tone_full.jsonl"


def load_tone():
    if not TONE_JSONL.exists():
        raise SystemExit(
            f"{TONE_JSONL.name} not found.\n"
            "Run the tone rescore first:\n"
            "  python scripts\\28_score_machine_tone.py --estimate   (check the cost)\n"
            "  python scripts\\28_score_machine_tone.py --limit 25   (pilot first)\n"
            "  python scripts\\28_score_machine_tone.py              (full run)"
        )
    t = load_jsonl(TONE_JSONL)
    t["announcement_id"] = t["announcement_id"].astype(str)
    t["code"] = t["code"].astype(str)
    t["direction_score"] = pd.to_numeric(t["direction_score"], errors="coerce")
    t["timestamp_utc"] = parse_ts(t["timestamp_utc"])
    t["ym"] = to_ym(t["timestamp_utc"])
    if "issuer_masked" in t.columns:
        masked = t["issuer_masked"].astype(str).str.lower().eq("true").mean()
        print(f"  issuer masking applied on {masked * 100:.0f}% of records "
              f"({'machine_v1 guard restored' if masked > 0.5 else 'prompt as specified'})")
    return t


# --------------------------------------------------------------------------- #
#  1. Announcement level
# --------------------------------------------------------------------------- #

def announcement_agreement(M, R, T, Rc):
    m = M[M["valid"].apply(is_valid)][["announcement_id", "direction_score"]].rename(
        columns={"direction_score": "forecast"})
    t = T[["announcement_id", "direction_score"]].rename(
        columns={"direction_score": "tone"})
    r = R[["announcement_id", "direction_score"]].rename(
        columns={"direction_score": "R_trunc"})
    d = m.merge(t, on="announcement_id").merge(r, on="announcement_id")
    if Rc is not None:
        d = d.merge(Rc[["announcement_id", "direction_score"]].rename(
            columns={"direction_score": "R_chunk"}), on="announcement_id", how="left")
    d = d.dropna(subset=["forecast", "tone", "R_trunc"])
    print(f"  disclosures scored under BOTH prompts: {len(d)}  "
          "(pilot had 282 of 341)")

    corr = d["forecast"].corr(d["tone"])
    sign_agree = float((np.sign(d["forecast"]) == np.sign(d["tone"])).mean())
    paired = stats.ttest_rel(d["tone"], d["forecast"])
    check("corr(forecast, tone)", corr, 0.847, 0.10)
    check("sign agreement", sign_agree, 0.915, 0.10)
    print(f"  mean tone {d['tone'].mean():+.3f} vs forecast {d['forecast'].mean():+.3f}"
          f"   paired p={paired.pvalue:.2e}   (pilot: +0.512 vs +0.374)")
    if d["tone"].mean() > d["forecast"].mean():
        print("  -> forecasting produces the more conservative assessment, as in the pilot")

    out = {"n_both_prompts": len(d), "corr_forecast_tone": corr,
           "sign_agreement": sign_agree,
           "mean_tone": float(d["tone"].mean()),
           "mean_forecast": float(d["forecast"].mean()),
           "paired_p": float(paired.pvalue)}

    # does matching the task move GPT-4o toward FinBERT?
    for lab, col in (("truncated", "R_trunc"), ("full-document", "R_chunk")):
        if col not in d.columns or d[col].notna().sum() < 100:
            continue
        sub = d.dropna(subset=[col])
        c_fore = sub["forecast"].corr(sub[col])
        c_tone = sub["tone"].corr(sub[col])
        print(f"  corr with {lab} FinBERT: forecast {c_fore:.3f} -> tone {c_tone:.3f}"
              f"   ({'closer' if c_tone > c_fore else 'not closer'})")
        out[f"corr_forecast_{col}"] = c_fore
        out[f"corr_tone_{col}"] = c_tone

    # how much of the disagreement is the question, rather than the reader?
    d["D_reported"] = d["forecast"] - d["R_trunc"]
    d["D_matched"] = d["tone"] - d["R_trunc"]
    sd_rep, sd_match = float(d["D_reported"].std()), float(d["D_matched"].std())
    var_removed = 1 - (sd_match ** 2) / (sd_rep ** 2) if sd_rep > 0 else np.nan
    corr_dd = float(d["D_reported"].corr(d["D_matched"]))
    print(f"\n  SD(D) reported {sd_rep:.3f} -> matched {sd_match:.3f}")
    print(f"  matching the question removes {var_removed * 100:+.1f}% of the variance "
          f"in D   (pilot: 15.0%)")
    print(f"  corr(D_reported, D_matched) = {corr_dd:.3f}   (pilot: 0.843)")
    out.update({"sd_D_reported": sd_rep, "sd_D_matched": sd_match,
                "variance_removed": var_removed, "corr_D_reported_matched": corr_dd})
    return out


# --------------------------------------------------------------------------- #
#  2 & 3. Panel level
# --------------------------------------------------------------------------- #

def tone_panels(M, R, T):
    """Two tone panels: task-isolated (machine_v1's validity screen) and standalone."""
    rp = load_returns()
    valid_ids = set(M[M["valid"].apply(is_valid)]["announcement_id"].astype(str))

    print("\n  [a] task-isolated: machine_v1's validity screen, tone scores")
    T_screened = T[T["announcement_id"].isin(valid_ids)].copy()
    T_screened["valid"] = True
    print(f"      {len(T_screened)} of {len(T)} tone scores survive the screen")
    panel_iso = build_panel(T_screened, R, rp, use_valid_filter=True)

    print("\n  [b] standalone: every tone-scored disclosure, no validity screen")
    T_all = T.copy()
    T_all["valid"] = True
    panel_all = build_panel(T_all, R, rp, use_valid_filter=False)

    return panel_iso, panel_all


def main():
    print("=== 0. Loading ===")
    M, R = load_scores()
    T = load_tone()
    Rc = None
    chunk_path = OUT / "baseline_scores_chunked.jsonl"
    if chunk_path.exists():
        Rc = load_jsonl(chunk_path)
        Rc["announcement_id"] = Rc["announcement_id"].astype(str)
        Rc["direction_score"] = pd.to_numeric(Rc["direction_score"], errors="coerce")
    print(f"  forecast scores {len(M)} | tone scores {len(T)} | baseline {len(R)}")

    coverage = len(T) / len(M) if len(M) else 0
    print(f"  tone coverage of the corpus: {coverage * 100:.1f}%")
    if coverage < 0.95:
        print("  NOTE: coverage is partial. Every result below is conditional on the\n"
              "  disclosures scored so far, which is a selected subset unless step 28\n"
              "  ran to completion. Finish the run before citing anything.")

    print("\n=== 1. Announcement-level agreement (Appendix I, full corpus) ===")
    agree = announcement_agreement(M, R, T, Rc)
    save_table(pd.DataFrame([agree]), "appendix_i_tone_agreement.csv")

    print("\n=== 2. Panel construction ===")
    panel_iso, panel_all = tone_panels(M, R, T)
    save_parquet(panel_iso, "analysis_panel_tone.parquet")

    print("\n=== 3. Regressions ===")
    main_panel = estimation_sample(load_main_panel())
    keys = main_panel[["code", "ym"]]
    rows = []

    res_main = fit_twoway(main_panel, "ret_exc_lead1m")
    rows.append(coef_row(res_main, "D",
                         "Main specification (forecast view) - for reference"))
    rows.append(coef_row(fit_twoway(main_panel, "ret_w"), "D",
                         "Main specification, winsorised - for reference"))

    # [2] task isolated, estimation sample held fixed
    iso = estimation_sample(panel_iso).merge(keys, on=["code", "ym"], how="inner")
    print(f"  task-isolated panel on the common estimation sample: {len(iso)} "
          f"(main has {len(keys)})")
    if len(iso) > 100:
        rows.append(coef_row(fit_twoway(iso, "ret_exc_lead1m"), "D",
                             "Tone view, task isolated (same sample)"))
        rows.append(coef_row(fit_twoway(iso, "ret_w"), "D",
                             "Tone view, task isolated, winsorised"))

    # [3] tone view as primary, on its own sample
    allp = estimation_sample(panel_all)
    print(f"  standalone tone panel: {len(allp)} firm-months, "
          f"{allp['code'].nunique()} firms, {allp['ym'].nunique()} months")
    if len(allp) > 100:
        rows.append(coef_row(fit_twoway(allp, "ret_exc_lead1m"), "D",
                             "Tone view as primary (different study)"))

    tab = print_table(rows, cols=["specification", "beta_bps", "ci_lo_bps",
                                  "ci_hi_bps", "p_value", "N"],
                      title="APPENDIX I  Divergence under the matched tone prompt "
                            "(bps/SD, clustered by month)")
    save_table(tab, "appendix_i_full_corpus_tone.csv")

    # also report the common component, since the draft claims it is unchanged
    if len(iso) > 100:
        r_iso = fit_twoway(iso, "ret_exc_lead1m")
        print(f"\n  common component under the tone view: "
              f"{float(r_iso.params['A']) * 10000:+.1f} bps "
              f"(p={float(r_iso.pvalues['A']):.3f})")
        print(f"  common component in the main specification: "
              f"{float(res_main.params['A']) * 10000:+.1f} bps "
              f"(p={float(res_main.pvalues['A']):.3f})")

    print("\n--- what this settles, and what it does not ---")
    iso_rows = tab[tab["specification"].str.contains("task isolated", case=False)]
    if len(iso_rows):
        b = iso_rows.iloc[0]
        crosses_zero = b["ci_lo_bps"] <= 0 <= b["ci_hi_bps"]
        print(f"  Task-isolated betaD = {b['beta_bps']:+.1f} bps "
              f"[{b['ci_lo_bps']:+.1f}, {b['ci_hi_bps']:+.1f}], p = {b['p_value']:.3f}")
        if crosses_zero:
            print("  The interval contains zero, so the divergence null survives holding\n"
                  "  the question fixed: it is not an artefact of asking the two models\n"
                  "  different things. Appendix I no longer rests on 341 disclosures.")
        else:
            print("  The interval EXCLUDES zero. That is a material result and it\n"
                  "  contradicts the pilot - check the sample and the coverage note\n"
                  "  above before doing anything else with it.")
    print("  Still open: a prompted tone score and FinBERT's own tone construct differ\n"
          "  in scale, output format and training. Matching the question narrows the\n"
          "  reader-versus-task confound; it does not eliminate the construct gap.")
    print("\nDONE")


if __name__ == "__main__":
    main()

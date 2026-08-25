"""
STEP 26: Blind audit of the relevance filter.  ->  APPENDIX B (Section 4.2)

The frozen title filter keeps 3.8% of the index. Appendix B reports how good
that decision is: 77% precision (95% CI 70-83%) and recall near 50%, with the
shortfall in the whitelist rather than the blocklist.

This runs in two modes, because the middle step is human judgement.

  python scripts\26_filter_audit.py --draw
      Recomputes the three population strata, draws the stratified sample of
      300 titles, SHUFFLES them and writes docs/audit/filter_audit_blind.csv
      with an empty `label` column. The stratum of each title is held back in
      docs/audit/_filter_audit_key.csv so the coding is genuinely blind.
      Also writes the nine-rule rubric to docs/audit/filter_audit_rubric.md.

  ... code the 300 titles by hand, then:

  python scripts\26_filter_audit.py --score
      Rejoins the key, estimates precision with a Wilson interval, reweights
      the rejected strata to their population shares and estimates recall.

Sampling design (Appendix B)
  150 retained titles, 100 unmatched titles, 50 blocklisted titles. The three
  strata cover 198,830 of the 200,884 indexed announcements. The remaining
  2,054 are Barclays announcements excluded at firm level and continuation
  releases, neither of which the audit is about.

Why reweighting is needed. Precision reads straight off the retained stratum,
because that stratum IS the filter's output. Recall does not, because the
rejected strata were sampled at very different rates from their population
shares - the unmatched stratum alone is tens of thousands of announcements. Each
stratum's relevant rate is therefore scaled back to its population count before
the counts are combined.

Known limitations, all stated in Appendix B and reprinted by --score
  - Market Abuse Regulation inside information and sentiment-relevant
    information are related but not equivalent.
  - Title-only classification limits what is observable; precision rises from
    77% to 90% if unspecified board changes are treated as material, which is
    why the coding sheet carries a separate flag for them.
  - One coder, so no inter-coder reliability statistic is available.
  - The audit evaluates the filter CONDITIONAL on the Investegate index;
    source-level completeness against the official RNS feed is assumed, not
    established.

Input:  rns_index_universe.parquet
Output: docs/audit/filter_audit_blind.csv, docs/audit/_filter_audit_key.csv,
        docs/audit/filter_audit_rubric.md,
        outputs/tables/appendix_b_filter_audit.csv
Runtime: seconds either side of the coding. Free.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import OUT, ROOT, check, print_table, save_table

AUDIT_DIR = ROOT / "docs" / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
BLIND = AUDIT_DIR / "filter_audit_blind.csv"
KEY = AUDIT_DIR / "_filter_audit_key.csv"
RUBRIC = AUDIT_DIR / "filter_audit_rubric.md"

SAMPLE_SIZES = {"retained": 150, "unmatched": 100, "blocklisted": 50}
SEED = 20260825

# --- the frozen filter, reproduced verbatim from 03_filter_relevance.py ------ #
EXCLUDE_CODES = {"BARC"}

WHITELIST = re.compile("|".join([
    r"\b(final results|interim results|half[- ]?year(ly)? results|quarterly results|q[1-4]\s*results|[1-4]q\d{2}\b|full[- ]year results|annual results|preliminary results|\d{4}\s+results|results\s+for|trading (statement|update)|[1-4]q\d{2}.*trading statement|pre[- ]close (trading )?update|interim management statement)\b",
    r"\b(profit warning|profit (ahead|below)|trading (ahead|below|in line)|guidance|outlook|contract (win|award|extension)|major contract|significant contract|strategic (update|review|report)|business update|operational update|motor finance|regulatory (provision|charge)|remediation|redress)\b",
    r"\b(acquisition|disposal|merger|takeover|offer for|recommended (cash )?offer|scheme of arrangement|tender offer|exchange offer|joint venture|demerger|spin[- ]?off|rule 2\.7|firm offer|possible offer|consent solicitation|repurchase offer)\b",
    r"\b(rights issue|placing|share (issue|placement|subscription)|open offer|dividend (declaration|increase|cut|suspension|per share)|(commencement of )?share buyback( programme)?|capital (raise|return|reduction)|refinancing|debt issuance|bond issue|notes? offering)\b",
    r"\b((chief executive|ceo|cfo|chair(man)?|finance director|non[- ]exec(utive)?( director)?) (appoint|resign|step down|steps down|depart|join)|\bappoint(s|ed|ment)?\b.*\b(ceo|cfo|chair|chief exec|finance director|non[- ]exec)|\b(ceo|cfo|chair|chief exec).*\bappoint|directorate change|board (change|appointment|change to.*board)|management change)\b",
    r"\b(regulatory (approval|decision|provision)|fca|cma|pra|investigation|litigation|legal proceedings|fine|sanction|(regulatory |marketing )?approval (of|for)|clinical trial|phase [1-3]|topline|top[- ]line (data|results)|drug approval|marketing authorisation|fda|ema|chmp)\b",
]), re.I)

BLOCKLIST = re.compile(
    r"\b(transaction in own shares|total voting rights|holding\(s\) in company|tr-1|form\s*8\.[35]|"
    r"form\s*38\.5|form\s*8\.5\s*ept|net asset value|^nav\b|block (admission|listing)|"
    r"admission to trading|director/pdmr( shareholding)?|\bpdmr\b|dividend record date|"
    r"temporary suspension|price monitoring extension|statement re share price|"
    r"publication of (final terms|prospectus|suppl|base prospectus)|final terms|suppl\.?prospcts|"
    r"notification of (major )?holdings|company secretary( change)?|result of (block )?listing|"
    r"director declaration|holdings? in company)\b", re.I)

RUBRIC_TEXT = """# Filter audit rubric (Appendix B)

Label each title `relevant`, `not_relevant` or `unsure` against the Market Abuse
Regulation inside-information standard (European Union, 2014, Art. 7): information
of a precise nature, not public, relating directly or indirectly to the issuer,
which if made public would likely have a significant effect on the price.

Judge the TITLE ONLY. Do not open the announcement. Do not look up what happened
to the price. You are auditing what the filter could have known.

## The nine rules

1. **Periodic results.** Any scheduled financial result or trading statement is
   relevant, including terse forms ("2024 Results", "1Q25 Trading Statement").
2. **Guidance and material operations.** Profit warnings, upgrades, downgrades,
   named material issues, major contract wins or losses, strategic reviews.
3. **Corporate actions.** Acquisitions, disposals, mergers, offers, schemes of
   arrangement, demergers, joint ventures.
4. **Capital and financing.** Rights issues, placings, buyback commencement,
   dividend declarations or changes, capital raises, refinancing, bond issues.
   A dividend RECORD DATE is administrative, not a declaration.
5. **Senior board changes.** Appointment, resignation or departure of a CEO,
   CFO, chair or finance director is relevant. See rule 6 for the ambiguous case.
6. **Unspecified board changes.** A bare "Directorate Change" or "Board Change"
   with no role named is genuinely ambiguous. Label it by your best reading AND
   set `board_unspecified` to `y`, so the sensitivity in Appendix B can be
   recomputed both ways.
7. **Regulatory, legal and clinical.** Regulatory approvals or decisions,
   investigations, litigation, fines, clinical trial results, marketing
   authorisations.
8. **Mechanical filings are not relevant.** Transactions in own shares, total
   voting rights, TR-1 and Takeover Code forms, PDMR dealings, NAV notices,
   block listings, prospectus and final-terms publications.
9. **Third-party dealings are not relevant to this issuer.** A Form 8.3 or 8.5
   disclosing a position in ANOTHER company is not inside information about the
   issuer whose feed it appears on.

If a title is unreadable or genuinely undecidable, use `unsure`. Appendix B
excludes unsure cases from both estimates and reports how many there were.

## Filling in the sheet

- `label` : `relevant` | `not_relevant` | `unsure`   (required)
- `board_unspecified` : `y` if rule 6 applied, otherwise blank
- `notes` : optional, anything the sensitivity discussion should know

Do not sort, filter or reorder the file. Do not open the key file.
"""


def classify_stratum(title, code):
    t = str(title or "").lower()
    if code in EXCLUDE_CODES:
        return "excluded_firm"
    if BLOCKLIST.search(t):
        return "blocklisted"
    if re.search(r"part\s*[2-9]\s*of\s*\d", t):
        return "continuation"
    return "retained" if WHITELIST.search(t) else "unmatched"


def wilson(k, n, z=1.959963985):
    """Wilson score interval - the interval Appendix B reports."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def populations():
    idx = pd.read_parquet(OUT / "rns_index_universe.parquet")
    idx["code"] = idx["code"].astype(str)
    idx["title"] = idx["title"].astype(str)
    idx["stratum"] = [classify_stratum(t, c) for t, c in zip(idx["title"], idx["code"])]
    counts = idx["stratum"].value_counts()
    print("Population by stratum:")
    for k, v in counts.items():
        print(f"  {k:16s} {v:>8,}")
    covered = int(counts.reindex(["retained", "unmatched", "blocklisted"]).fillna(0).sum())
    print(f"  {'audited strata':16s} {covered:>8,}  (draft 198,830 of 200,884)")
    print(f"  {'total index':16s} {len(idx):>8,}")
    return idx, counts


def do_draw():
    idx, counts = populations()
    rng = np.random.default_rng(SEED)

    picks = []
    for stratum, n in SAMPLE_SIZES.items():
        pool = idx[idx["stratum"] == stratum]
        if len(pool) < n:
            print(f"  WARNING: {stratum} has only {len(pool)} rows, sampling all")
            n = len(pool)
        take = pool.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1)))
        picks.append(take.assign(stratum=stratum))
    sample = pd.concat(picks, ignore_index=True)

    order = rng.permutation(len(sample))
    sample = sample.iloc[order].reset_index(drop=True)
    sample["audit_id"] = [f"A{i:04d}" for i in range(1, len(sample) + 1)]

    blind = sample[["audit_id", "title"]].copy()
    blind["label"] = ""
    blind["board_unspecified"] = ""
    blind["notes"] = ""
    blind.to_csv(BLIND, index=False, encoding="utf-8")

    key = sample[["audit_id", "stratum", "code", "announcement_id"]]
    key.to_csv(KEY, index=False, encoding="utf-8")
    RUBRIC.write_text(RUBRIC_TEXT, encoding="utf-8")

    pd.DataFrame({"stratum": counts.index, "population": counts.values}).to_csv(
        AUDIT_DIR / "_filter_audit_populations.csv", index=False)

    print(f"\n  -> {BLIND.relative_to(ROOT)}   ({len(blind)} titles to code)")
    print(f"  -> {RUBRIC.relative_to(ROOT)}   (read this first)")
    print(f"  -> {KEY.relative_to(ROOT)}   (do NOT open until coding is finished)")
    print("\nNext: code the `label` column, then run "
          "python scripts\\26_filter_audit.py --score")


def do_score():
    for path in (BLIND, KEY):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run --draw first.")
    pops = pd.read_csv(AUDIT_DIR / "_filter_audit_populations.csv")
    pop = dict(zip(pops["stratum"], pops["population"]))

    coded = pd.read_csv(BLIND, dtype=str).fillna("")
    key = pd.read_csv(KEY, dtype=str)
    d = coded.merge(key, on="audit_id", how="inner")
    d["label"] = d["label"].str.strip().str.lower()
    d["board_unspecified"] = d["board_unspecified"].str.strip().str.lower().eq("y")

    blank = int((d["label"] == "").sum())
    if blank:
        raise SystemExit(f"{blank} of {len(d)} titles are still uncoded. "
                         "Finish the coding sheet first.")
    bad = sorted(set(d["label"]) - {"relevant", "not_relevant", "unsure"})
    if bad:
        raise SystemExit(f"Unrecognised labels: {bad}. Use relevant / not_relevant / unsure.")

    n_unsure = int((d["label"] == "unsure").sum())
    print(f"Audited {len(d)} titles; {n_unsure} unsure and excluded "
          "(draft: 300 audited, four excluded)")
    d = d[d["label"] != "unsure"].copy()
    d["relevant"] = d["label"].eq("relevant")

    def stratum_stats(name, relevant_col="relevant"):
        s = d[d["stratum"] == name]
        return len(s), int(s[relevant_col].sum())

    rows = []
    for name in ("retained", "unmatched", "blocklisted"):
        n, k = stratum_stats(name)
        rate = k / n if n else np.nan
        rows.append({"stratum": name, "sampled": n, "labelled_relevant": k,
                     "relevant_rate": rate, "population": pop.get(name, np.nan),
                     "implied_relevant_in_population": rate * pop.get(name, np.nan)})
    strata = print_table(rows, title="APPENDIX B  Audit strata, reweighted to population")

    def estimates(relevant_col):
        ret = d[d["stratum"] == "retained"]
        prec, lo, hi = wilson(int(ret[relevant_col].sum()), len(ret))
        tp = prec * pop["retained"]
        fn = 0.0
        for name in ("unmatched", "blocklisted"):
            s = d[d["stratum"] == name]
            if len(s):
                fn += (s[relevant_col].sum() / len(s)) * pop[name]
        rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        return prec, lo, hi, rec, tp, fn

    def bootstrap_recall(relevant_col="relevant", n_boot=5000, seed=SEED):
        """Stratified bootstrap interval for the reweighted recall estimate.

        Precision gets a Wilson interval because it is a single binomial
        proportion. Recall is not: it combines three stratum rates, each
        estimated on a different sample size and each scaled to a different
        population. Reweighting adds uncertainty rather than removing it, so
        reporting recall as a bare point estimate while precision carries an
        interval understates exactly the quantity that is least well pinned
        down. Resampling within stratum propagates all three.
        """
        rng = np.random.default_rng(seed)
        strata_idx = {name: d.index[d["stratum"] == name].to_numpy()
                      for name in ("retained", "unmatched", "blocklisted")}
        draws = np.empty(n_boot)
        for b in range(n_boot):
            tp_b = fn_b = 0.0
            for name, idx in strata_idx.items():
                if len(idx) == 0:
                    continue
                pick = rng.choice(idx, size=len(idx), replace=True)
                rate = d.loc[pick, relevant_col].mean()
                if name == "retained":
                    tp_b = rate * pop[name]
                else:
                    fn_b += rate * pop[name]
            draws[b] = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else np.nan
        draws = draws[np.isfinite(draws)]
        return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    prec, lo, hi, rec, tp, fn = estimates("relevant")
    rec_lo, rec_hi = bootstrap_recall("relevant")
    print(f"\n  PRECISION {prec * 100:.1f}%  (Wilson 95% CI {lo * 100:.0f}-{hi * 100:.0f}%)"
          "   draft: 77% (70-83%)")
    print(f"  RECALL    {rec * 100:.1f}%  (stratified bootstrap 95% CI "
          f"{rec_lo * 100:.0f}-{rec_hi * 100:.0f}%)   draft: 'near 50%', no interval")
    print("     Report the interval. Recall is the weaker of the two estimates, and")
    print("     giving precision an interval while recall goes bare inverts that.")
    print(f"    implied relevant kept:  {tp:,.0f}")
    print(f"    implied relevant missed: {fn:,.0f}")
    check("precision", prec, 0.77, 0.08)
    check("recall", rec, 0.50, 0.12)

    # where the shortfall sits
    miss = {}
    for name in ("unmatched", "blocklisted"):
        s = d[d["stratum"] == name]
        miss[name] = (s["relevant"].sum() / len(s)) * pop[name] if len(s) else 0.0
    total_miss = sum(miss.values()) or 1.0
    print(f"\n  missed relevant announcements sitting in the WHITELIST gap "
          f"(unmatched): {100 * miss['unmatched'] / total_miss:.0f}%")
    print(f"  ... and in the BLOCKLIST (false drops): "
          f"{100 * miss['blocklisted'] / total_miss:.0f}%")
    print("  draft: the shortfall is in the whitelist rather than the blocklist")

    # sensitivity: unspecified board changes treated as material
    d["relevant_board"] = d["relevant"] | d["board_unspecified"]
    prec_b, lo_b, hi_b, rec_b, _, _ = estimates("relevant_board")
    print(f"\n  SENSITIVITY, unspecified board changes treated as material:")
    print(f"    precision {prec_b * 100:.1f}% (95% CI {lo_b * 100:.0f}-{hi_b * 100:.0f}%)"
          "   draft: rises from 77% to 90%")
    print(f"    recall    {rec_b * 100:.1f}%")

    out = pd.DataFrame([{
        "n_audited": len(coded), "n_unsure_excluded": n_unsure,
        "n_classified": len(d),
        "precision": prec, "precision_ci_lo": lo, "precision_ci_hi": hi,
        "recall": rec, "recall_ci_lo": rec_lo, "recall_ci_hi": rec_hi,
        "implied_kept": tp, "implied_missed": fn,
        "share_of_misses_in_whitelist_gap": miss["unmatched"] / total_miss,
        "precision_board_material": prec_b, "recall_board_material": rec_b,
    }])
    save_table(out, "appendix_b_filter_audit.csv")
    save_table(strata, "appendix_b_filter_audit_strata.csv")

    print("\n  LIMITATIONS (Appendix B): MAR inside information is related but not "
          "equivalent to\n  sentiment relevance; title-only classification limits "
          "observability; one coder, so no\n  inter-coder reliability; and the "
          "audit is conditional on the Investegate index, whose\n  completeness "
          "against the official RNS feed is assumed rather than established.")
    print("DONE")


def main():
    if "--draw" in sys.argv:
        do_draw()
    elif "--score" in sys.argv:
        do_score()
    else:
        print(__doc__)
        print("Choose a mode:  --draw   (before coding)   or   --score  (after coding)")


if __name__ == "__main__":
    main()

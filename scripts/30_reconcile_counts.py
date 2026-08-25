"""
STEP 30: Reconcile every count in the dissertation.  ->  sections 4.2, 4.3, 5.5,
         5.7, Appendices D and E

Written in response to the inconsistency review. Its whole job is to make the
sample sizes, firm counts and period lengths answerable from one screen, so that
a reader who counts months and gets three different answers can see WHY rather
than assuming a data error.

It settles, from source rather than from the draft:

  A1  where the disclosure funnel actually ends, and which counts are
      intermediates (the draft's Section 4.2 ends the funnel one stage early)
  A3  the firm counts at each stage, and NAMES the firms that drop out of the
      balanced event-time sample
  A4  why the study reports 55 months, 54 months and 45 rebalances, each with
      its mechanism
  A5  the candidate populations for the orphaned 6,634 denominator in Appendix E
  A7  the denominator behind each category count

Nothing here is a new analysis. Every number is a count of an existing object.
If a count printed here disagrees with the draft, the draft is what needs
changing - unless the corpus itself moved on a re-scrape, which MISSING.md warns
is possible and would show up as small differences across the board rather than
in one place.

Input:  rns_index_universe.parquet, rns_fulltext_universe.parquet,
        machine_scores.jsonl, baseline_scores.jsonl, daily_returns.parquet,
        analysis_panel_universe.parquet, bt_panel_full.parquet,
        universe_final.csv
Output: outputs/tables/count_reconciliation.csv
Runtime: ~2 minutes (it rebuilds the event-time alignment to get the firm drop).
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import (OUT, ROOT, WINDOW_END_YM, WINDOW_START_YM, is_valid,
                     load_corpus, load_daily, load_main_panel, load_scores,
                     print_table, save_table, to_ym)


def load_event_module():
    """Reuse 21_event_study.py rather than restating its funnel, so the two
    cannot drift apart."""
    path = Path(__file__).resolve().parent / "21_event_study.py"
    spec = importlib.util.spec_from_file_location("event_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def section(title):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def main():
    rows = []

    def rec(stage, n, note=""):
        rows.append({"stage": stage, "count": n, "note": note})
        print(f"  {stage:52s} {n:>8,}  {note}")

    # ------------------------------------------------------------------ #
    section("A1  DISCLOSURE FUNNEL  (the terminal count is the sample)")
    idx = pd.read_parquet(OUT / "rns_index_universe.parquet")
    corpus = load_corpus()
    M, R = load_scores()

    rec("raw announcements indexed", len(idx))
    kept_path = OUT / "rns_index_universe_kept.parquet"
    if kept_path.exists():
        kept = pd.read_parquet(kept_path)
        rec("kept by the frozen title filter", len(kept),
            f"{100 * len(kept) / len(idx):.1f}% retention")
    rec("full text retrieved and scored", len(corpus))

    m_valid = M[M["valid"].apply(is_valid)]
    rec("with a valid machine score", len(m_valid),
        f"{100 * len(m_valid) / len(corpus):.1f}% of the corpus  [INTERMEDIATE]")

    M["ym"] = to_ym(M["timestamp_utc"])
    in_window = M[(M["ym"] >= WINDOW_START_YM) & (M["ym"] <= WINDOW_END_YM)]
    rec("in the analysis window", len(in_window), "[INTERMEDIATE]")

    both = in_window[in_window["valid"].apply(is_valid)]
    rec("in window AND validly scored", len(both), "[INTERMEDIATE - NOT the sample]")

    ev = load_event_module()
    ann = ev.build_announcements()
    firms = ev.build_daily_matrices(load_daily())
    df, ar_adj, _ = ev.attach_event_returns(ann, firms)
    rec("balanced event-time sample", len(df), "<== TERMINAL: this is Table 5.4's N")

    print("\n  Section 4.2 of the draft ends this funnel at the 'in window AND")
    print("  validly scored' stage and calls that the event-study sample. It is not.")
    print("  The funnel has three further stages, and the sample is the last one.")

    # ------------------------------------------------------------------ #
    section("A3  FIRM COUNTS AT EACH STAGE")
    uni_path = OUT / "universe_final.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, dtype=str)
        rec("firms with a resolved London ticker", uni["ticker"].nunique())
    rec("firms with any scoreable announcement", corpus["code"].nunique())
    panel = load_main_panel()
    rec("firms in the analysis panel", panel["code"].nunique())
    rec("firms in the balanced event sample", df["code"].nunique())

    panel_firms = set(panel["code"].astype(str))
    event_firms = set(df["code"].astype(str))
    dropped = sorted(panel_firms - event_firms)
    added = sorted(event_firms - panel_firms)
    print(f"\n  in the panel but NOT in the balanced event sample: {dropped or 'none'}")
    print(f"  in the event sample but not the panel:               {added or 'none'}")
    if dropped:
        print("  Reason: every announcement from these firms fails at least one of the")
        print("  event-time requirements - 25 prior trading days, a complete -20..+20")
        print("  window, or a matched trading day. Name them in the Appendix E note.")

    # ------------------------------------------------------------------ #
    section("A4  PERIOD LENGTHS  (55 vs 54 vs 45)")
    n_signal_months = panel["ym"].nunique()
    rec("signal months in the analysis panel", n_signal_months,
        f"{panel['ym'].min()} to {panel['ym'].max()}")
    print("     Next-month excess returns extend one month beyond the last signal")
    print("     month, which is why the RETURN series runs one month longer.")

    n_event_months = df["trade_month"].nunique()
    rec("months in the balanced event sample", n_event_months,
        "months with no qualifying announcement drop out")
    if n_event_months < n_signal_months:
        ev_months = set(df["trade_month"])
        missing = sorted(set(panel["ym"]) - ev_months)
        print(f"     signal months absent from the event sample: {missing or 'none'}")

    bt_path = OUT / "bt_panel_full.parquet"
    if bt_path.exists():
        bt = pd.read_parquet(bt_path)
        bt["ym"] = bt["ym"].astype(str)
        bt_months = sorted(bt["ym"].unique())
        rec("months in the backtest panel", len(bt_months))
        rec("... less one, because each month trades into the next",
            len(bt_months) - 1, "the rebalance loop stops one short")

        # Replicate cov_full's gate without paying for the shrinkage fit: a month
        # is usable only if enough firms have 200+ daily returns in the trailing
        # 400 calendar days.
        daily = load_daily()
        usable = 0
        blocked = []
        for m in bt_months[:-1]:
            asof = pd.PeriodIndex([m], freq="M").to_timestamp()[0] + pd.offsets.MonthEnd(0)
            win = daily[(daily["marketdate"] <= asof)
                        & (daily["marketdate"] > asof - pd.Timedelta(days=400))]
            n_ok = int((win.groupby("ticker")["ret"].count() >= 200).sum())
            if n_ok >= 20:
                usable += 1
            else:
                blocked.append((m, n_ok))
        rec("... and usable for the covariance estimate", usable,
            "<== TERMINAL: this is Table 5.5's rebalance count")
        if blocked:
            print(f"     blocked months (fewer than 20 firms with 200+ daily returns):")
            for m, n_ok in blocked[:15]:
                print(f"       {m}: only {n_ok} firms")
            print("     This is the 252-trading-day covariance burn-in. Section 3.6")
            print("     should say so; at present the drop to 45 is never explained.")

    # ------------------------------------------------------------------ #
    section("A5  CANDIDATE POPULATIONS FOR THE ORPHANED 6,634")
    print("  Appendix E reports '54 of 6,634 announcements (0.8%)' misclassified by")
    print("  an earlier 16:00 UTC rule, but 6,634 appears nowhere else. Candidates:\n")
    R["ym"] = to_ym(R["timestamp_utc"])
    cands = [
        ("scored announcements with a parsed timestamp",
         int(M["timestamp_utc"].notna().sum())),
        ("valid machine score, any date", len(m_valid)),
        ("in analysis window, any validity", len(in_window)),
        ("in window and valid", len(both)),
        ("matched to a firm with a daily series",
         int(M["code"].isin(firms.keys()).sum())),
        ("valid and matched to a firm with a daily series",
         int(m_valid["code"].isin(firms.keys()).sum())),
    ]
    for label, n in cands:
        flag = "  <-- within 1% of 6,634" if abs(n - 6634) / 6634 < 0.01 else ""
        rec(label, n, flag)
    print("\n  Whichever matches, state it in the Appendix E note. If none matches,")
    print("  restate the timestamp check on the balanced sample instead.")

    # ------------------------------------------------------------------ #
    section("A7  CATEGORY DENOMINATORS")
    corpus["category"] = corpus["category"].astype(str)
    labelled = corpus[corpus["category"].str.strip().ne("")
                      & corpus["category"].str.lower().ne("nan")]
    rec("scored disclosures with a category label", len(labelled),
        f"denominator = {len(corpus)} scored disclosures")
    print("\n  by category (Appendix D):")
    for cat, n in labelled["category"].value_counts().items():
        print(f"    {cat:24s} {n:>6,}")

    ev_cat = df.merge(corpus[["announcement_id", "category"]],
                      on="announcement_id", how="left")
    ev_lab = ev_cat["category"].astype(str).str.strip().ne("") \
        & ev_cat["category"].astype(str).str.lower().ne("nan")
    rec("event-sample announcements with a category label", int(ev_lab.sum()),
        f"denominator = {len(df)} balanced event sample "
        f"({100 * ev_lab.mean():.1f}%)")
    print("\n  These are two different populations. Appendix D counts the scored")
    print("  corpus; Appendix E counts the event sample. Both need their")
    print("  denominator stated, or they read as a contradiction.")

    save_table(pd.DataFrame(rows), "count_reconciliation.csv")
    print("\nDONE")


if __name__ == "__main__":
    main()

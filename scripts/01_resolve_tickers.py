"""
STEP 1: Resolve London tickers for the JKP large-cap UK universe.

Pulls the candidate universe from JKP (contrib.global_factor), attaches ISINs
from the Compustat Global security master, then maps ISIN -> London ticker via
the Datastream security master (wrds_ds_names). This was the step that unblocked
the whole project: Compustat has no LSE tickers, Investegate rejects ISINs, and
the LSE master file is paid. Datastream's "Header Ticker" field IS the LSE TIDM,
dots included (BP., NG.).

REPAIRED 2026-08-26 - schema drift in contrib.global_factor.
  The original query selected `conm` and `isin` directly from
  contrib.global_factor. Neither column exists in the table any more, so the
  script failed at the first query with "column conm does not exist". Both are
  now sourced from Compustat:
    isin, sedol, iid, exchg  <-  comp.g_security
    conm                     <-  comp.g_company

  Picking the right security matters, because a gvkey carries many issues:
  ADRs, foreign listings, preference lines and delisted share classes. BP alone
  returns eleven rows. The primary ordinary line is identified by
      epf  = 'Y'   Compustat's earnings participation flag, one per company
      tpci = '0'   ordinary/common issue, not a preference or depositary line
  and ties are broken toward the London listing. That rule reproduces all ten
  ISINs AND all ten tickers in the hand-verified
  data_intermediate/identifier_spine.csv exactly (10/10), which is the check
  this repair rests on. The script re-runs that comparison at the end; do not
  trust a changed universe until it passes.

  Do NOT add secstat='A'. It looks like a sensible hygiene filter and it is not:
  it drops 35 of the 204 candidates, every one delisted, which reintroduces the
  survivorship bias Section 4.1 says this screen exists to avoid.

Output: data_intermediate/universe_final.csv
Expect: 204 candidates -> 203 with tickers. The draft reports 204 -> 202,
  because one firm that lacked an ISIN at the original extract now carries one
  in Compustat. MISSING.md flags this class of drift; note the difference rather
  than forcing the old number.
Runtime: ~2 minutes. Free.
"""
import wrds
import pandas as pd
from pathlib import Path

WRDS_USER = "u5734960"          # <-- your WRDS username
OUT = Path.cwd() / "data_intermediate"
OUT.mkdir(exist_ok=True)

db = wrds.Connection(wrds_username=WRDS_USER)
print("connected")

# ---- 1a. candidate universe: UK large/mega cap in JKP ----
# `date` bounds define the screen window: a firm enters if it was ever large or
# mega cap in the window (membership is fixed ex post; Section 4.1 and Appendix D
# report the point-in-time eligibility check separately).
db.raw_sql("""
    SELECT gvkey, excntry, size_grp,
           MAX(market_equity) AS market_equity
    FROM contrib.global_factor
    WHERE excntry = 'GBR'
      AND size_grp IN ('large','mega')
      AND date >= '2021-06-01' AND date <= '2026-07-31'
    GROUP BY gvkey, excntry, size_grp
    ORDER BY market_equity DESC
""").to_csv(OUT / "universe_firms.csv", index=False)

uni = pd.read_csv(OUT / "universe_firms.csv", dtype={"gvkey": str})
uni["gvkey"] = uni["gvkey"].str.zfill(6)
uni = uni.sort_values("market_equity", ascending=False).drop_duplicates("gvkey")
print(f"Universe: {len(uni)} firms")

# ---- 1b. gvkey -> ISIN via the Compustat Global security master ----
gvkey_list = "','".join(uni["gvkey"].tolist())
# NOTE ON secstat. An earlier version of this repair also required secstat='A'
# (active). That silently dropped 35 of the 204 candidate firms, every one of
# them secstat='I' - delisted. Excluding them would reintroduce exactly the
# survivorship bias Section 4.1 says the JKP screen avoids ("The screen includes
# delisted firms"), so delisted issues are kept and the status is carried through
# to the output instead.
sec = db.raw_sql(f"""
    SELECT gvkey, iid, isin, sedol, exchg, excntry, secstat, tpci, epf, dldtei
    FROM comp.g_security
    WHERE gvkey IN ('{gvkey_list}')
      AND epf = 'Y' AND tpci = '0'
      AND isin IS NOT NULL
""")
sec["gvkey"] = sec["gvkey"].astype(str).str.zfill(6)
print(f"Security master: {len(sec)} rows for {sec['gvkey'].nunique()} gvkeys")
print(f"  of which delisted (secstat='I'): "
      f"{int((sec['secstat'] == 'I').sum())}  - kept, to avoid survivorship bias")

dupes = int(sec["gvkey"].duplicated().sum())
if dupes:
    # Deterministic tie-break: London listing first, then an active line over a
    # delisted one, then the lowest issue id. Recorded so the choice is auditable.
    sec = (sec.assign(_lon=(sec["exchg"].astype(float) == 194).astype(int),
                      _act=(sec["secstat"] == "A").astype(int))
              .sort_values(["gvkey", "_lon", "_act", "iid"],
                           ascending=[True, False, False, True])
              .drop_duplicates("gvkey")
              .drop(columns=["_lon", "_act"]))
    print(f"  {dupes} gvkeys had multiple primary issues; resolved to "
          f"{len(sec)} by preferring London, then active, then lowest iid")

names = db.raw_sql(f"""
    SELECT gvkey, conm FROM comp.g_company WHERE gvkey IN ('{gvkey_list}')
""")
names["gvkey"] = names["gvkey"].astype(str).str.zfill(6)

uni = (uni.merge(sec[["gvkey", "iid", "isin", "sedol", "exchg"]], on="gvkey", how="left")
          .merge(names.drop_duplicates("gvkey"), on="gvkey", how="left"))
no_isin = uni["isin"].isna().sum()
print(f"Firms without an ISIN: {no_isin}  "
      "(Appendix D reports 2, delisted early in the sample)")

isins = [i for i in uni["isin"].dropna().unique()]
print(f"Distinct ISINs to resolve: {len(isins)}")

# ---- 1c. ISIN -> ticker via Datastream security master ----
isin_list = "','".join(isins)
db.raw_sql(f"""
    SELECT isin, ticker, dsmnem, primqtsedol, primexchmnem, dssecname,
           isprimqt, typecode
    FROM tr_ds_equities.wrds_ds_names
    WHERE isin IN ('{isin_list}')
""").to_csv(OUT / "ticker_lookup_raw.csv", index=False)
db.close()

look = pd.read_csv(OUT / "ticker_lookup_raw.csv", dtype=str)
print(f"Rows returned: {len(look)} | unique ISINs matched: {look['isin'].nunique()}")
print(look["primexchmnem"].value_counts().head(8).to_string())


# prefer the London ('LON') primary quote
def pick(group):
    ln = group[group["primexchmnem"] == "LON"]
    return ln.iloc[0] if len(ln) else group.iloc[0]


best = look.groupby("isin", group_keys=False)[look.columns.tolist()].apply(pick).reset_index(drop=True)
uni2 = uni.merge(best[["isin", "ticker", "dsmnem", "primexchmnem"]], on="isin", how="left")
uni2 = uni2[uni2["ticker"].notna()].copy()
print(f"\nFirms with a resolved ticker: {len(uni2)}  (Appendix D reports 202)")

# firms already scraped in an earlier pass (leave empty on a clean rebuild)
ALREADY = set()
uni2["already_scraped"] = uni2["ticker"].isin(ALREADY)
uni2.to_csv(OUT / "universe_final.csv", index=False)
print(f"Saved universe_final.csv ({len(uni2)} firms)")

# ---- 1d. validate the repaired identifier route against the hand-verified spine ----
spine_path = OUT / "identifier_spine.csv"
if spine_path.exists():
    spine = pd.read_csv(spine_path, dtype=str)
    chk = spine[["tidm", "gvkey", "isin"]].merge(
        uni2[["gvkey", "isin", "ticker"]], on="gvkey", how="left",
        suffixes=("_spine", "_new"))
    chk["isin_ok"] = chk["isin_spine"] == chk["isin_new"]
    chk["tidm_ok"] = chk["tidm"] == chk["ticker"]
    print(f"\nSpine check ({len(chk)} hand-verified firms):")
    print(f"  ISIN matches:   {int(chk['isin_ok'].sum())}/{len(chk)}")
    print(f"  ticker matches: {int(chk['tidm_ok'].sum())}/{len(chk)}")
    bad = chk[~chk["isin_ok"] | ~chk["tidm_ok"]]
    if len(bad):
        print("  MISMATCHES - do not proceed until these are understood:")
        print(bad.to_string(index=False))
    else:
        print("  clean - the identifier route reproduces the verified spine")
else:
    print("\nNo identifier_spine.csv found; skipping the verification check.")


# ---- 1e. count gates -------------------------------------------------------- #
# Borrowed from the user's own repair of this script, which asserted hard counts
# at each stage. That discipline is right: it would have caught the secstat='A'
# mistake above automatically, instead of leaving 35 delisted firms silently
# missing. Softened from a hard raise to a tolerance band, because MISSING.md
# documents that legitimate vendor drift moves these counts by a firm or two and
# a hard equality test would block an otherwise correct run.
def gate(label, got, expected, tol_frac=0.05):
    lo, hi = expected * (1 - tol_frac), expected * (1 + tol_frac)
    if lo <= got <= hi:
        note = "exact" if got == expected else f"drift from {expected}, within tolerance"
        print(f"  [gate] {label}: {got}  ({note})")
        return True
    print(f"  [GATE FAILED] {label}: got {got}, draft reports {expected} "
          f"(tolerance {lo:.0f}-{hi:.0f})")
    return False


print("\nCount gates against the draft:")
_gates = [
    gate("candidate firms", len(uni), 204),
    gate("firms with a resolved ticker", len(uni2), 202),
]
if not all(_gates):
    raise SystemExit(
        "\nA count gate failed. Do NOT scrape on this universe: every downstream "
        "number inherits it, and a ten-hour scrape on the wrong firm list is an "
        "expensive way to discover a broken join. Diagnose it first."
    )

print("DONE")

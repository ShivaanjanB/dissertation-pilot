from pathlib import Path
import pandas as pd
import wrds

WRDS_USER = "u5734960"
OUT = Path.cwd() / "data_intermediate"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE_START = "2021-06-01"
UNIVERSE_END = "2026-01-31"
DAILY_END = "2026-07-31"

db = wrds.Connection(wrds_username=WRDS_USER)
print("Connected to WRDS")

# ---------------------------------------------------------
# 1A. JKP UK large/mega-cap universe
# ---------------------------------------------------------

universe = db.raw_sql(f"""
    SELECT
        gvkey,
        excntry,
        MAX(market_equity) AS market_equity
    FROM contrib.global_factor
    WHERE excntry = 'GBR'
      AND size_grp IN ('large', 'mega')
      AND date >= '{SAMPLE_START}'
      AND date <= '{UNIVERSE_END}'
    GROUP BY gvkey, excntry
    ORDER BY market_equity DESC
""")

universe["gvkey"] = universe["gvkey"].astype(str).str.zfill(6)

print(f"JKP candidate firms: {len(universe)}")

if len(universe) != 204:
    raise RuntimeError(f"Expected 204 candidates, got {len(universe)}")

universe.to_csv(OUT / "universe_firms.csv", index=False)

# ---------------------------------------------------------
# 1B. Find all historical GB/London quotes for these firms
# ---------------------------------------------------------

gvkey_sql = "','".join(universe["gvkey"].tolist())

quotes = db.raw_sql(f"""
    SELECT DISTINCT
        s.gvkey,
        c.conm,
        c.prirow,
        s.iid,
        s.isin,
        s.sedol,
        n.dsseccode,
        q.infocode,
        q.dscode,
        q.dslocalcode,
        q.dsmnem,
        q.region,
        q.isprimqt,
        q.statuscode,
        q.dsqtname
    FROM comp.g_security s
    LEFT JOIN comp.g_company c
        ON s.gvkey = c.gvkey
    JOIN tr_ds_equities.wrds_ds_names_full n
        ON s.isin = n.isin
    JOIN tr_ds_equities.ds2ctryqtinfo q
        ON n.dsseccode = q.dsseccode
    WHERE s.gvkey IN ('{gvkey_sql}')
      AND s.isin IS NOT NULL
      AND q.region = 'GB'
""")

quotes["gvkey"] = quotes["gvkey"].astype(str).str.zfill(6)

print(
    f"GB quote rows: {len(quotes)} | "
    f"London-mapped GVKEYs: {quotes['gvkey'].nunique()}"
)

if quotes["gvkey"].nunique() != 202:
    raise RuntimeError(
        f"Expected 202 London-mapped firms, got {quotes['gvkey'].nunique()}"
    )

# ---------------------------------------------------------
# 1C. Pull coverage ONLY for relevant London infocodes
# ---------------------------------------------------------

infocodes = (
    pd.to_numeric(quotes["infocode"], errors="coerce")
    .dropna()
    .astype("int64")
    .drop_duplicates()
    .tolist()
)

infocode_sql = ",".join(str(x) for x in infocodes)

print(f"Checking daily coverage for only {len(infocodes)} London infocodes...")

coverage = db.raw_sql(f"""
    SELECT
        infocode,
        COUNT(*) AS trading_days,
        MIN(marketdate) AS first_date,
        MAX(marketdate) AS last_date
    FROM tr_ds_equities.wrds_ds2dsf
    WHERE infocode IN ({infocode_sql})
      AND marketdate >= '{SAMPLE_START}'
      AND marketdate <= '{DAILY_END}'
      AND ret IS NOT NULL
    GROUP BY infocode
""")

db.close()

coverage["infocode"] = (
    pd.to_numeric(coverage["infocode"], errors="coerce")
    .astype("Int64")
)

quotes["infocode"] = (
    pd.to_numeric(quotes["infocode"], errors="coerce")
    .astype("Int64")
)

quotes = quotes.merge(
    coverage,
    on="infocode",
    how="left"
)

quotes["trading_days"] = (
    pd.to_numeric(quotes["trading_days"], errors="coerce")
    .fillna(0)
    .astype(int)
)

quotes.to_csv(OUT / "ticker_lookup_raw.csv", index=False)

# ---------------------------------------------------------
# 1D. Recover London TIDM
# ---------------------------------------------------------

quotes["ticker"] = quotes["dsmnem"].astype("string").str.strip()

fallback = (
    quotes["dslocalcode"]
    .astype("string")
    .str.strip()
    .str.replace(r"^UK:", "", regex=True)
)

quotes["ticker"] = quotes["ticker"].fillna(fallback)

quotes.loc[
    quotes["ticker"].isin(["", "<NA>", "nan", "None"]),
    "ticker"
] = pd.NA

# ---------------------------------------------------------
# 1E. Select one relevant London security per GVKEY
# ---------------------------------------------------------

quotes["_has_ticker"] = quotes["ticker"].notna().astype(int)

quotes["_primary_issue"] = (
    quotes["iid"].astype("string").str.strip()
    ==
    quotes["prirow"].astype("string").str.strip()
).astype(int)

quotes["_active"] = (
    quotes["statuscode"]
    .astype("string")
    .str.upper()
    .eq("A")
    .astype(int)
)

quotes = quotes.sort_values(
    [
        "gvkey",
        "_has_ticker",
        "trading_days",
        "_primary_issue",
        "_active",
        "last_date",
    ],
    ascending=[True, False, False, False, False, False],
    na_position="last",
)

best = quotes.drop_duplicates("gvkey", keep="first").copy()

best = best[
    best["ticker"].notna()
    & (best["ticker"].astype(str).str.strip() != "")
].copy()

# ---------------------------------------------------------
# 1F. Final universe
# ---------------------------------------------------------

final = universe.merge(
    best[
        [
            "gvkey",
            "conm",
            "prirow",
            "iid",
            "isin",
            "sedol",
            "dsseccode",
            "infocode",
            "dscode",
            "dslocalcode",
            "ticker",
            "region",
            "statuscode",
            "dsqtname",
            "trading_days",
            "first_date",
            "last_date",
        ]
    ],
    on="gvkey",
    how="inner",
)

print(f"Final London-mapped firms: {len(final)}")

if len(final) != 202:
    raise RuntimeError(f"Expected 202 final firms, got {len(final)}")

final["already_scraped"] = False

final = final.sort_values(
    "market_equity",
    ascending=False
).reset_index(drop=True)

final.to_csv(OUT / "universe_final.csv", index=False)

print(f"Saved: {OUT / 'universe_final.csv'}")
print(f"Final scrape universe: {len(final)}")

print("\nSample:")
print(
    final[
        ["gvkey", "conm", "isin", "ticker", "infocode", "trading_days"]
    ].head(15).to_string(index=False)
)

print("\nSTEP 1 DONE")

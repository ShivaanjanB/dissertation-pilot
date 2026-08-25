# Do Large Language Models Read Corporate Disclosures Differently?
LLM-versus-Baseline Sentiment Divergence and the Cross-Section of UK Equity Returns

MSc Financial Technology, Warwick Business School — u5734960
Supervisor: Dr Siamak Naderi

---

## Read these first

1. **`HANDOFF.md`** — complete project memory: design decisions and why, every
   number for verification, script→dissertation-section map, and the traps that
   cost real time. Start here.
2. **`MISSING.md`** — what this package cannot restore, split into "costs time
   and money to rebuild" and "code you wrote independently that I never saw".
3. **`setup_windows.txt`** — clean-machine setup, and **push to GitHub before
   anything else**.

## Quick start

```powershell
cd ~\dissertation-pilot
python -m venv .venv313
.\.venv313\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your OpenAI key
```

Set your WRDS username at the top of scripts 01, 08 and 09.

## Pipeline

Run in order. Each script prints its expected output so you can verify.

| # | Script | Runtime | Cost |
|---|---|---|---|
| 01 | `01_resolve_tickers.py` | 2 min | free |
| 02 | `02_scrape_index.py` | **~5 h** | free |
| 03 | `03_filter_relevance.py` | secs | free |
| 04 | `04_fetch_fulltext.py` | **~4.5 h** | free |
| 05 | `05_add_category.py` | secs | free |
| 06 | `06_score_machine.py` | ~1 h | **~$29** |
| 07 | `07_score_baseline.py` | ~40 min | free |
| 08 | `08_pull_returns.py` | 1 min | free |
| 09 | `09_pull_daily.py` | 3 min | free |
| 10 | `10_build_panel.py` | secs | free |
| 11 | `11_build_bt_panel.py` | secs | free |
| 12–17 | analysis scripts | secs–min | free |
| 18 | `18_show_all_results.py` | secs | free |

Steps 02 and 04 are long unattended runs — keep the laptop awake and plugged in.
Both cache to `data_raw/` and resume if interrupted.

Run scripts from the project root (not from `scripts/`), e.g.
`python scripts\12_reg_core.py`.

## Headline results

- **βD (divergence) = +12 bps/SD, p = 0.69.** Null across three inference methods
  and fourteen specifications; effects above ±75 bps excluded; portfolio tilts
  destroy value net of costs. **The main finding.**
- **βA (common component) = −45 bps within-firm, p = 0.018.** Robust to a
  leave-one-month-out jackknife, masked in raw cross-sectional sorts by an
  offsetting between-firm association. Positive control: the pipeline does
  capture return-relevant textual variation. Gross Sharpe 1.34; dies net of costs.
- Book-to-market significant (panel construction check); no-view BL reproduces
  the cap-weighted benchmark (optimiser check).

## Keeping this safe

The reset that destroyed the original working directory is why this package
exists. Before re-running anything: `git init`, commit, and push to a **private**
GitHub repo. `.gitignore` already excludes `.env` and the large data files.

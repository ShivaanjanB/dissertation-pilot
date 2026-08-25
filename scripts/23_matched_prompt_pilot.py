"""
STEP 23: Matched-prompt pilot and rationale tone proxy.  ->  APPENDIX I
         (referenced in Section 3.3)

D compares GPT-4o's ONE-MONTH RETURN assessment with FinBERT's CONTEMPORANEOUS
TONE, so it mixes two differences: who is reading (reader effect) and what they
were asked (task effect). Step 22 rules out context length. This step bounds the
task effect two ways.

  Part A - matched-prompt pilot (paid, small)
    Re-score a pilot subset with GPT-4o under a TONE-only prompt
    (machine_tone_v1), holding the snapshot, temperature, masking and corpus
    fixed. Only the question changes. Comparing D under the two prompts bounds
    how much of the measured disagreement the task accounts for.

  Part B - rationale tone proxy (free, full corpus)
    GPT-4o already stored a rationale for every disclosure. Running FinBERT over
    those rationales expresses the generative model's own reading in the
    classifier's tone metric, so the machine and comparison views differ only in
    WHO read the document. Rebuilding the main specification on that proxy
    covers all 7,706 disclosures at no cost.

Pilot selection. Appendix I reports 341 disclosures covering ten firms. The
pilot firms are the ten in data_intermediate/identifier_spine.csv. This script
takes the in-window, validly-scored disclosures of those firms, sorted by
announcement id for determinism, capped at PILOT_N. Note that BARC is excluded
at firm level by the frozen filter (Appendix B), so it contributes nothing. If a
re-scrape changes the corpus slightly the count will move a little; the script
prints what it actually used.

Expected (Appendix I):
  Part A: 341 rescored, 282 valid under both prompts
          corr(forecast, tone) = 0.847, sign agreement 91.5%
          tone more positive: +0.512 vs +0.374 (paired difference, p < 0.001)
          corr with full-document FinBERT rises from 0.497 to 0.610
          SD(D) 0.508 reported vs 0.468 matched -> matching the task removes
          15.0% of the variance in D; corr(D, D_matched) = 0.843
  Part B: proxy correlates 0.794 with GPT-4o's directional score, agrees in sign
          on 92.9% of disclosures
          rebuilt panel: betaD = +14.3 bps (p = 0.604, CI [-39.9, +68.6]) versus
          +11.4 (p = 0.742) in the main specification

Cost: Part A is about US$1.40 for 341 disclosures at the prices used here; a
full-corpus rescore would be about US$26 and was not funded. Part B is free.

SUPERSEDED AT FULL SCALE. If the full-corpus tone rescore has been run,
28_score_machine_tone.py and 29_tone_view_analysis.py answer the same question
on all 7,706 disclosures rather than 341, and Appendix I should cite those
instead. Keep this script: it is the pilot the draft as written reports, and the
two should agree. If they disagree, that is a finding worth chasing, not a
number to quietly replace.

Requires OPENAI_API_KEY in .env for Part A only. Run with
    python scripts\23_matched_prompt_pilot.py            (both parts)
    python scripts\23_matched_prompt_pilot.py --proxy-only   (skip the paid part)

Input:  rns_fulltext_universe.parquet, machine_scores.jsonl,
        baseline_scores.jsonl, baseline_scores_chunked.jsonl (optional),
        identifier_spine.csv, returns_panel_universe.parquet
Output: data_intermediate/machine_scores_tone.jsonl
        data_intermediate/rationale_proxy_scores.jsonl
        data_intermediate/analysis_panel_rationale_proxy.parquet
        outputs/tables/appendix_i_matched_prompt.csv
Runtime: Part A ~5 minutes; Part B ~40 minutes on CPU.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

from _common import (OUT, ROOT, WINDOW_END_YM, WINDOW_START_YM, build_panel, check,
                     coef_row, estimation_sample, fit_twoway, is_valid, load_corpus,
                     load_jsonl, load_main_panel, load_returns, load_scores,
                     print_table, save_parquet, save_table, to_ym)

MODEL = "gpt-4o-2024-08-06"          # same frozen snapshot as machine_v1
TEMPERATURE = 0
PROMPT_VERSION = "machine_tone_v1"
PACE_DELAY = 0.4
PILOT_N = 341
TONE_JSONL = OUT / "machine_scores_tone.jsonl"
PROXY_JSONL = OUT / "rationale_proxy_scores.jsonl"

FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "4556d13015211d73dccd3fdd39d39232506f3e43"

# Only the question differs from machine_v1. Everything else is held fixed.
SYSTEM_PROMPT = (
    "You are scoring the CONTEMPORANEOUS TONE of a single company-related "
    "regulatory disclosure. Use only the supplied text. Do not use outside "
    "knowledge. Do not infer events after the timestamp. Do not forecast future "
    "returns; report the tone the document itself conveys."
)


def user_prompt(issuer_masked, ts, text):
    return (
        f"Company ID: {issuer_masked}\n"
        f"Document timestamp UTC: {ts}\n"
        f"Text:\n{text}\n\n"
        "Return valid JSON only with keys:\n"
        "valid, direction_score, confidence, rationale, evidence_spans\n\n"
        "Rules:\n"
        "- direction_score must be between -1 and 1 (negative = negative tone, "
        "positive = positive tone)\n"
        "- confidence must be between 0 and 1\n"
        "- evidence_spans must quote only exact snippets from the supplied text\n"
        "- valid=false if the text carries no assessable tone"
    )


# --------------------------------------------------------------------------- #
#  Part A: matched tone prompt
# --------------------------------------------------------------------------- #

def load_env():
    envp = ROOT / ".env"
    if envp.exists():
        for line in envp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def pilot_ids(corpus, M):
    spine = ROOT / "data_intermediate" / "identifier_spine.csv"
    if not spine.exists():
        raise SystemExit(f"Missing {spine} - needed to identify the ten pilot firms.")
    firms = pd.read_csv(spine, dtype=str)["tidm"].dropna().unique().tolist()
    print(f"  pilot firms: {', '.join(firms)}")

    valid_ids = set(M[M["valid"].apply(is_valid)]["announcement_id"].astype(str))
    sub = corpus[corpus["code"].isin(firms)].copy()
    sub["ym"] = to_ym(sub["timestamp_utc"])
    sub = sub[(sub["ym"] >= WINDOW_START_YM) & (sub["ym"] <= WINDOW_END_YM)]
    sub = sub[sub["announcement_id"].isin(valid_ids)]
    sub = sub.sort_values("announcement_id").head(PILOT_N)
    print(f"  pilot disclosures selected: {len(sub)} (target {PILOT_N}) across "
          f"{sub['code'].nunique()} firms")
    return sub


def call_with_retry(client, issuer_masked, ts, text):
    for attempt in range(6):
        try:
            return client.chat.completions.create(
                model=MODEL, temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt(issuer_masked, ts, text)}],
            )
        except Exception as exc:
            wait = 2 ** attempt * 5
            print(f"    retry {attempt + 1}/6 after {wait}s: {str(exc)[:80]}")
            time.sleep(wait)
    return None


def run_tone_scoring(pilot):
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not found. Create .env (see .env.example), "
                         "or run with --proxy-only.")
    from openai import OpenAI
    client = OpenAI()

    done = set()
    if TONE_JSONL.exists():
        for line in TONE_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["announcement_id"])
                except json.JSONDecodeError:
                    pass
    todo = pilot[~pilot["announcement_id"].isin(done)]
    print(f"  already tone-scored: {len(done)} | to score: {len(todo)}")

    tin = tout = 0
    for i, row in enumerate(todo.itertuples(index=False), 1):
        masked = "FIRM_" + hashlib.sha256(str(row.code).encode()).hexdigest()[:8]
        resp = call_with_retry(client, masked, row.timestamp_utc, row.body_text_scored)
        if resp is None:
            print(f"  {i}/{len(todo)} [{row.code}] FAILED after retries")
            continue
        try:
            parsed = json.loads(resp.choices[0].message.content)
            u = resp.usage
            rec = {"announcement_id": str(row.announcement_id), "code": str(row.code),
                   "title": str(row.title), "timestamp_utc": str(row.timestamp_utc),
                   "model": MODEL, "prompt_version": PROMPT_VERSION,
                   "temperature": TEMPERATURE, "body_sha256": str(row.body_sha256),
                   "valid": parsed.get("valid"),
                   "direction_score": parsed.get("direction_score"),
                   "confidence": parsed.get("confidence"),
                   "rationale": parsed.get("rationale"),
                   "tokens_in": u.prompt_tokens, "tokens_out": u.completion_tokens}
            with open(TONE_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            tin += u.prompt_tokens
            tout += u.completion_tokens
        except Exception as exc:
            print(f"  {i}/{len(todo)} parse error: {exc}")
        time.sleep(PACE_DELAY)

    if tin or tout:
        print(f"  cost this run: ${tin / 1e6 * 2.50 + tout / 1e6 * 10.0:.2f}")


def analyse_matched_prompt(M, R, Rc):
    tone = load_jsonl(TONE_JSONL)
    tone["announcement_id"] = tone["announcement_id"].astype(str)
    tone["direction_score"] = pd.to_numeric(tone["direction_score"], errors="coerce")
    tone = tone[tone["valid"].apply(is_valid) & tone["direction_score"].notna()]

    m = M[M["valid"].apply(is_valid)][["announcement_id", "direction_score"]]
    m = m.rename(columns={"direction_score": "M_forecast"})
    t = tone[["announcement_id", "direction_score"]].rename(
        columns={"direction_score": "M_tone"})
    r = R[["announcement_id", "direction_score"]].rename(
        columns={"direction_score": "R_trunc"})

    d = m.merge(t, on="announcement_id").merge(r, on="announcement_id")
    if Rc is not None:
        rc = Rc[["announcement_id", "direction_score"]].rename(
            columns={"direction_score": "R_chunk"})
        d = d.merge(rc, on="announcement_id", how="left")
    d = d.dropna(subset=["M_forecast", "M_tone", "R_trunc"])
    print(f"\n  valid under BOTH prompts: {len(d)}  (draft 282)")
    check("valid under both prompts", float(len(d)), 282.0, 20.0)

    corr = d["M_forecast"].corr(d["M_tone"])
    sign_agree = (np.sign(d["M_forecast"]) == np.sign(d["M_tone"])).mean()
    tt = stats.ttest_rel(d["M_tone"], d["M_forecast"])
    check("corr(forecast, tone)", corr, 0.847, 0.05)
    check("sign agreement", sign_agree, 0.915, 0.05)
    print(f"  mean tone {d['M_tone'].mean():+.3f} vs forecast "
          f"{d['M_forecast'].mean():+.3f}  paired p={tt.pvalue:.2e}  "
          "(draft +0.512 vs +0.374, p<0.001)")

    res = {"n_both_valid": len(d), "corr_forecast_tone": corr,
           "sign_agreement": sign_agree, "mean_tone": d["M_tone"].mean(),
           "mean_forecast": d["M_forecast"].mean(), "paired_p": tt.pvalue}

    if "R_chunk" in d.columns and d["R_chunk"].notna().sum() > 50:
        dd = d.dropna(subset=["R_chunk"])
        c_fore = dd["M_forecast"].corr(dd["R_chunk"])
        c_tone = dd["M_tone"].corr(dd["R_chunk"])
        check("corr(forecast, chunked FinBERT)", c_fore, 0.497, 0.06)
        check("corr(tone, chunked FinBERT)", c_tone, 0.610, 0.06)
        res["corr_forecast_chunkedR"] = c_fore
        res["corr_tone_chunkedR"] = c_tone
    else:
        print("  [skip] correlation with chunked FinBERT: run 22_finbert_chunked.py first")

    # Divergence under each prompt. Appendix I reports the raw difference,
    # not the halved standardised construct used in the monthly panel.
    d["D_reported"] = d["M_forecast"] - d["R_trunc"]
    d["D_matched"] = d["M_tone"] - d["R_trunc"]
    sd_rep, sd_match = d["D_reported"].std(), d["D_matched"].std()
    var_removed = 1 - (sd_match ** 2) / (sd_rep ** 2)
    corr_dd = d["D_reported"].corr(d["D_matched"])
    check("SD of reported divergence", sd_rep, 0.508, 0.06)
    check("SD of matched divergence", sd_match, 0.468, 0.06)
    check("share of variance in D removed by matching the task", var_removed, 0.150, 0.10)
    check("corr(D_reported, D_matched)", corr_dd, 0.843, 0.06)
    res.update({"sd_D_reported": sd_rep, "sd_D_matched": sd_match,
                "variance_removed": var_removed, "corr_D_reported_matched": corr_dd})

    print("\n  READING: matching the question removes only a small share of the "
          "variance in D,\n  so most measured disagreement reflects a difference "
          "between READERS, not tasks.\n  This bounds the construct limitation "
          "rather than eliminating it.")
    return res


# --------------------------------------------------------------------------- #
#  Part B: rationale tone proxy over the full corpus
# --------------------------------------------------------------------------- #

def score_rationales(M):
    done = set()
    if PROXY_JSONL.exists():
        for line in PROXY_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["announcement_id"])
                except json.JSONDecodeError:
                    pass

    src = M.copy()
    src["rationale"] = src["rationale"].astype(str)
    src = src[src["rationale"].str.len() > 10]
    todo = src[~src["announcement_id"].isin(done)]
    print(f"  rationales available: {len(src)} | already scored: {len(done)} | "
          f"to score: {len(todo)}")
    if todo.empty:
        return

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(FINBERT_MODEL, revision=FINBERT_REVISION)
    mod = AutoModelForSequenceClassification.from_pretrained(
        FINBERT_MODEL, revision=FINBERT_REVISION)
    mod.eval()
    id2label = mod.config.id2label

    t0 = time.time()
    for i, row in enumerate(todo.itertuples(index=False), 1):
        try:
            inputs = tok(str(row.rationale), return_tensors="pt", truncation=True,
                         max_length=512)
            with torch.no_grad():
                probs = torch.softmax(mod(**inputs).logits, dim=-1).squeeze().tolist()
            pos = neg = 0.0
            for j, p in enumerate(probs):
                lab = id2label[j].lower()
                if lab.startswith("pos"):
                    pos = p
                elif lab.startswith("neg"):
                    neg = p
            rec = {"announcement_id": str(row.announcement_id), "code": str(row.code),
                   "timestamp_utc": str(row.timestamp_utc), "model": FINBERT_MODEL,
                   "model_revision": FINBERT_REVISION,
                   "prompt_version": "rationale_tone_proxy_v1",
                   "direction_score": pos - neg, "prob_positive": pos,
                   "prob_negative": neg}
            with open(PROXY_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as exc:
            print(f"  {i} error: {exc}")
        if i % 500 == 0:
            el = (time.time() - t0) / 60
            print(f"  {i}/{len(todo)} ({el:.0f}m, ~{el / i * (len(todo) - i):.0f}m left)",
                  flush=True)


def analyse_proxy(M, R):
    proxy = load_jsonl(PROXY_JSONL)
    proxy["announcement_id"] = proxy["announcement_id"].astype(str)
    proxy["code"] = proxy["code"].astype(str)
    proxy["direction_score"] = pd.to_numeric(proxy["direction_score"], errors="coerce")
    proxy["timestamp_utc"] = pd.to_datetime(proxy["timestamp_utc"], utc=True,
                                            errors="coerce", format="mixed")
    proxy["ym"] = to_ym(proxy["timestamp_utc"])

    cmp_ = M[["announcement_id", "direction_score", "valid"]].rename(
        columns={"direction_score": "M_dir"}).merge(
        proxy[["announcement_id", "direction_score"]].rename(
            columns={"direction_score": "proxy"}), on="announcement_id")
    cmp_ = cmp_.dropna(subset=["M_dir", "proxy"])
    corr = cmp_["M_dir"].corr(cmp_["proxy"])
    sign_agree = (np.sign(cmp_["M_dir"]) == np.sign(cmp_["proxy"])).mean()
    check("corr(proxy, GPT-4o directional score)", corr, 0.794, 0.05)
    check("sign agreement", sign_agree, 0.929, 0.05)

    # The proxy replaces the MACHINE view: both sides are now FinBERT tone, one
    # reading GPT-4o's interpretation and one reading the document itself, so
    # the task is held fixed and only the reader differs.
    Mproxy = proxy.copy()
    Mproxy["valid"] = True
    panel = build_panel(Mproxy, R, load_returns(), use_valid_filter=False)
    save_parquet(panel, "analysis_panel_rationale_proxy.parquet")

    main = estimation_sample(load_main_panel())[["code", "ym"]]
    sub = estimation_sample(panel).merge(main, on=["code", "ym"], how="inner")
    print(f"  common estimation sample: {len(sub)}")
    res = fit_twoway(sub, "ret_exc_lead1m")
    row = coef_row(res, "D", "Rationale tone proxy (full corpus)")
    rowA = coef_row(res, "A", "Rationale tone proxy - common component")
    print_table([row, rowA], title="APPENDIX I  Rebuilt panel, rationale tone proxy")
    check("betaD (proxy)", row["beta_bps"], 14.3, 20.0)
    check("p-value (proxy)", row["p_value"], 0.604, 0.15)
    return {"corr_proxy_machine": corr, "sign_agreement_proxy": sign_agree,
            "betaD_proxy_bps": row["beta_bps"], "p_proxy": row["p_value"],
            "N_proxy": row["N"]}


# --------------------------------------------------------------------------- #

def main():
    proxy_only = "--proxy-only" in sys.argv
    corpus = load_corpus()
    M, R = load_scores()
    Rc = None
    if (OUT / "baseline_scores_chunked.jsonl").exists():
        Rc = load_jsonl(OUT / "baseline_scores_chunked.jsonl")
        Rc["announcement_id"] = Rc["announcement_id"].astype(str)
        Rc["direction_score"] = pd.to_numeric(Rc["direction_score"], errors="coerce")

    results = {}
    if not proxy_only:
        print("=== PART A: matched tone prompt (paid) ===")
        pilot = pilot_ids(corpus, M)
        est = len(pilot) * 0.004
        print(f"  estimated cost for a full pass: ${est:.2f}")
        run_tone_scoring(pilot)
        results.update(analyse_matched_prompt(M, R, Rc))
    else:
        print("=== PART A skipped (--proxy-only) ===")

    print("\n=== PART B: rationale tone proxy (free, full corpus) ===")
    score_rationales(M)
    results.update(analyse_proxy(M, R))

    save_table(pd.DataFrame([results]), "appendix_i_matched_prompt.csv")
    print("\nREADING: the divergence null is not driven by the two models being "
          "asked different questions.")
    print("DONE")


if __name__ == "__main__":
    main()

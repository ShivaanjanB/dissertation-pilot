"""
STEP 22: Untruncated (chunked) FinBERT comparison view.  ->  APPENDIX G,
         Table 5.2 row 10, and the truncation shares quoted in Section 3.3.

FinBERT reads at most 512 tokens. If the divergence null were an artefact of
the classifier seeing only the opening of each disclosure, removing the limit
should move the coefficient. It does not.

Method (Appendix G)
  Each document's FULL text is tokenised and split into consecutive 510-token
  blocks; start and end tokens are added to form a 512-token input. A trailing
  block of twelve or fewer tokens is discarded unless it is the only block.
  Each block is scored as P(positive) - P(negative) and document sentiment is
  the token-weighted mean across blocks.

Model pinning (Appendix G / J)
  ProsusAI/finbert at revision 4556d13015211d73dccd3fdd39d39232506f3e43, in
  evaluation mode without sampling, so the comparison view is a fixed artefact
  rather than a moving endpoint.

Expected:
  truncation share  78.6% of disclosures exceed 512 tokens
                    FinBERT reads about 68% of the average disclosure
  chunked vs truncated: correlation 0.888, sign agreement 93.9%,
                    mean absolute difference 0.120
  rebuilt panel:    betaD falls from +11.4 (p=0.742) to +5.0 (p=0.872) over the
                    same 3,928 observations; the truncated specification
                    reproduces Table 5.1 exactly

Resume-safe: an announcement already present in baseline_scores_chunked.jsonl is
never re-scored.

Input:  rns_fulltext_universe.parquet, baseline_scores.jsonl,
        machine_scores.jsonl, returns_panel_universe.parquet
Output: data_intermediate/baseline_scores_chunked.jsonl
        data_intermediate/analysis_panel_chunked.parquet
        outputs/tables/appendix_g_chunked_finbert.csv
Runtime: ~2-3 hours on CPU (roughly 3x the truncated pass). FREE.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import (OUT, build_panel, check, coef_row, estimation_sample,
                     fit_twoway, load_corpus, load_jsonl, load_main_panel,
                     load_returns, load_scores, print_table, save_parquet,
                     save_table, to_ym)

MODEL_NAME = "ProsusAI/finbert"
MODEL_REVISION = "4556d13015211d73dccd3fdd39d39232506f3e43"
PROMPT_VERSION = "baseline_finbert_chunked_v1"
BLOCK_TOKENS = 510                 # 510 content tokens + [CLS] + [SEP] = 512
MIN_BLOCK_TOKENS = 12              # discard a trailing stub unless it is the only block
SCORES_JSONL = OUT / "baseline_scores_chunked.jsonl"


# --------------------------------------------------------------------------- #
#  Scoring
# --------------------------------------------------------------------------- #

def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    print(f"Loading {MODEL_NAME} @ {MODEL_REVISION[:12]}...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    mod = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION)
    mod.eval()
    print("  label map:", mod.config.id2label)
    return torch, tok, mod


def signed_from_probs(probs, id2label):
    pos = neg = 0.0
    for i, p in enumerate(probs):
        lab = id2label[i].lower()
        if lab.startswith("pos"):
            pos = p
        elif lab.startswith("neg"):
            neg = p
    return pos - neg


def add_special_tokens(tok, block):
    """Wrap a 510-token block as [CLS] ... [SEP] to form the 512-token input.

    transformers 5.x removed `build_inputs_with_special_tokens`, so the token
    ids are used directly. This is the same operation that method performed for
    a single BERT sequence, and it works on both 4.x and 5.x.
    """
    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
    if cls_id is None or sep_id is None:          # non-BERT tokeniser, unexpected here
        return tok.build_inputs_with_special_tokens(block)
    return [cls_id] + list(block) + [sep_id]


def score_chunked(text, torch, tok, mod):
    """Token-weighted mean of P(pos)-P(neg) over consecutive 510-token blocks."""
    ids = tok.encode(text, add_special_tokens=False, truncation=False)
    n_tokens = len(ids)
    if n_tokens == 0:
        return None

    blocks = [ids[i:i + BLOCK_TOKENS] for i in range(0, n_tokens, BLOCK_TOKENS)]
    if len(blocks) > 1 and len(blocks[-1]) <= MIN_BLOCK_TOKENS:
        blocks = blocks[:-1]

    scores, weights = [], []
    for blk in blocks:
        inp = torch.tensor([add_special_tokens(tok, blk)])
        with torch.no_grad():
            logits = mod(input_ids=inp).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
        scores.append(signed_from_probs(probs, mod.config.id2label))
        weights.append(len(blk))

    signed = float(np.average(scores, weights=weights))
    return {"direction_score": signed, "n_blocks": len(blocks),
            "n_tokens": n_tokens, "block_scores": scores}


def run_scoring(corpus):
    done = set()
    if SCORES_JSONL.exists():
        for line in SCORES_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["announcement_id"])
                except json.JSONDecodeError:
                    pass
    todo = corpus[~corpus["announcement_id"].isin(done)]
    print(f"Corpus {len(corpus)} | already chunk-scored {len(done)} | to score {len(todo)}")
    if todo.empty:
        return

    torch, tok, mod = load_model()
    t0 = time.time()
    for i, row in enumerate(todo.itertuples(index=False), 1):
        text = str(row.body_text_full)
        try:
            res = score_chunked(text, torch, tok, mod)
        except Exception as exc:
            print(f"  {i} [{row.code}] error: {exc}")
            continue
        if res is None:
            continue
        rec = {"announcement_id": str(row.announcement_id), "code": str(row.code),
               "category": str(getattr(row, "category", "")), "title": str(row.title),
               "timestamp_utc": str(row.timestamp_utc), "model": MODEL_NAME,
               "model_revision": MODEL_REVISION, "prompt_version": PROMPT_VERSION,
               "body_sha256": str(row.body_sha256), **res}
        with open(SCORES_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if i % 200 == 0:
            el = (time.time() - t0) / 60
            print(f"  {i}/{len(todo)} ({el:.0f}m elapsed, ~{el / i * (len(todo) - i):.0f}m left)",
                  flush=True)
    print(f"  scoring pass complete in {(time.time() - t0) / 60:.0f} min")


# --------------------------------------------------------------------------- #
#  Diagnostics
# --------------------------------------------------------------------------- #

def truncation_shares(corpus):
    """Section 3.3: how much of each disclosure the truncated reader actually sees."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    except Exception as exc:
        print(f"  [skip] truncation shares: {exc}")
        return {}

    print("  tokenising to measure truncation shares...")
    rows = []
    for row in corpus.itertuples(index=False):
        n_scored = len(tok.encode(str(row.body_text_scored), add_special_tokens=False,
                                  truncation=False))
        n_full = len(tok.encode(str(row.body_text_full), add_special_tokens=False,
                                truncation=False))
        rows.append((n_scored, n_full))
    t = pd.DataFrame(rows, columns=["n_scored", "n_full"])

    out = {
        "share_scored_over_510": float((t["n_scored"] > BLOCK_TOKENS).mean()),
        "share_full_over_510": float((t["n_full"] > BLOCK_TOKENS).mean()),
        "mean_read_share_of_scored": float(
            np.minimum(BLOCK_TOKENS, t["n_scored"]).div(t["n_scored"]).mean()),
        "mean_read_share_of_full": float(
            np.minimum(BLOCK_TOKENS, t["n_full"]).div(t["n_full"]).mean()),
        "median_tokens_scored": float(t["n_scored"].median()),
        "median_tokens_full": float(t["n_full"].median()),
    }
    print(f"  exceeding 512 tokens: {out['share_scored_over_510'] * 100:.1f}% of the "
          f"scored text, {out['share_full_over_510'] * 100:.1f}% of the full text "
          "(draft: 78.6%)")
    print(f"  FinBERT reads on average {out['mean_read_share_of_scored'] * 100:.1f}% of "
          f"the scored text, {out['mean_read_share_of_full'] * 100:.1f}% of the full "
          "text (draft: ~68%)")
    return out


def compare_views():
    trunc = load_jsonl(OUT / "baseline_scores.jsonl")[["announcement_id", "direction_score"]]
    chunk = load_jsonl(SCORES_JSONL)[["announcement_id", "direction_score", "n_blocks",
                                      "n_tokens"]]
    trunc.columns = ["announcement_id", "R_trunc"]
    chunk.columns = ["announcement_id", "R_chunk", "n_blocks", "n_tokens"]
    for d in (trunc, chunk):
        d["announcement_id"] = d["announcement_id"].astype(str)
    both = trunc.merge(chunk, on="announcement_id", how="inner")
    both["R_trunc"] = pd.to_numeric(both["R_trunc"], errors="coerce")
    both["R_chunk"] = pd.to_numeric(both["R_chunk"], errors="coerce")
    both = both.dropna(subset=["R_trunc", "R_chunk"])

    corr = both["R_trunc"].corr(both["R_chunk"])
    sign_agree = (np.sign(both["R_trunc"]) == np.sign(both["R_chunk"])).mean()
    mad = (both["R_trunc"] - both["R_chunk"]).abs().mean()
    print(f"\n  matched on {len(both)} announcements")
    check("correlation chunked vs truncated", corr, 0.888, 0.03)
    check("sign agreement", sign_agree, 0.939, 0.03)
    check("mean absolute difference", mad, 0.120, 0.03)
    print(f"  mean blocks per document: {both['n_blocks'].mean():.2f}")
    return both, {"n_matched": len(both), "correlation": corr,
                  "sign_agreement": sign_agree, "mean_abs_diff": mad}


def rebuild_panel():
    """Row 10 of Table 5.2: same panel, chunked comparison view."""
    M, _ = load_scores()
    Rc = load_jsonl(SCORES_JSONL)
    Rc["announcement_id"] = Rc["announcement_id"].astype(str)
    Rc["code"] = Rc["code"].astype(str)
    Rc["direction_score"] = pd.to_numeric(Rc["direction_score"], errors="coerce")
    Rc["timestamp_utc"] = pd.to_datetime(Rc["timestamp_utc"], utc=True,
                                         errors="coerce", format="mixed")
    Rc["ym"] = to_ym(Rc["timestamp_utc"])

    panel = build_panel(M, Rc, load_returns(), use_valid_filter=True)
    save_parquet(panel, "analysis_panel_chunked.parquet")

    # restrict to the main specification's estimation sample before comparing
    main = estimation_sample(load_main_panel())[["code", "ym"]]
    sub = estimation_sample(panel).merge(main, on=["code", "ym"], how="inner")
    print(f"  common estimation sample: {len(sub)} (main panel has {len(main)})")

    res = fit_twoway(sub, "ret_exc_lead1m")
    row = coef_row(res, "D", "Full-document (chunked) FinBERT baseline")
    print_table([row], title="APPENDIX G  Rebuilt panel, chunked comparison view")
    check("betaD (chunked)", row["beta_bps"], 5.0, 20.0)
    check("p-value (chunked)", row["p_value"], 0.872, 0.15)
    return row


def main():
    corpus = load_corpus()
    corpus["body_text_full"] = corpus["body_text_full"].astype(str)
    corpus["body_text_scored"] = corpus["body_text_scored"].astype(str)
    print(f"Corpus: {len(corpus)} announcements\n")

    print("=== 1. Chunked scoring ===")
    run_scoring(corpus)

    print("\n=== 2. Truncation shares (Section 3.3) ===")
    shares = truncation_shares(corpus)

    print("\n=== 3. Chunked vs truncated agreement (Appendix G) ===")
    _, agree = compare_views()

    print("\n=== 4. Rebuilt panel (Table 5.2 row 10) ===")
    row = rebuild_panel()

    summary = pd.DataFrame([{**shares, **agree,
                             "betaD_chunked_bps": row["beta_bps"],
                             "p_chunked": row["p_value"],
                             "N_chunked": row["N"]}])
    save_table(summary, "appendix_g_chunked_finbert.csv")
    print("\nREADING: the null is not an artefact of FinBERT's context window.")
    print("DONE")


if __name__ == "__main__":
    main()

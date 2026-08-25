"""
STEP 7: Comparison view R - score the SAME disclosures with FinBERT.

ProsusAI/finbert, signed score = P(positive) - P(negative), so M and R are on
the same scale and differ only in the reader (and, as Section 3.3 documents,
the question asked and the context window).

NOTE: FinBERT truncates at 512 tokens; 78.6% of disclosures exceed this, so
FinBERT reads ~68% of the average disclosure. Appendix G rebuilds the panel on
untruncated chunked scores as a robustness check.

Output: data_intermediate/baseline_scores.jsonl (~7,706 records)
Runtime: ~40 minutes on CPU. FREE.
"""
import json, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "ProsusAI/finbert"
PROMPT_VERSION = "baseline_finbert_v1"
OUT = Path.cwd() / "data_intermediate"
CORPUS = OUT / "rns_fulltext_universe.parquet"
SCORES_JSONL = OUT / "baseline_scores.jsonl"

print("Loading FinBERT (first run downloads ~440MB, then cached)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()
id2label = model.config.id2label
print("Loaded. Label map:", id2label)

def score_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().tolist()
    pos = neg = neu = 0.0
    for i, pval in enumerate(probs):
        lab = id2label[i].lower()
        if lab.startswith("pos"): pos = pval
        elif lab.startswith("neg"): neg = pval
        else: neu = pval
    return pos - neg, pos, neg, neu

df = pd.read_parquet(CORPUS)
print(f"Corpus: {len(df)} announcements")

done_ids = set()
if SCORES_JSONL.exists():
    for line in SCORES_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try: done_ids.add(json.loads(line)["announcement_id"])
            except Exception: pass
print(f"Already scored: {len(done_ids)}")

todo = df[~df["announcement_id"].astype(str).isin({str(x) for x in done_ids})]
print(f"Scoring now: {len(todo)}\n")

count, t0 = 0, time.time()
for i, row in enumerate(todo.itertuples(index=False), 1):
    try:
        signed, pos, neg, neu = score_text(row.body_text_scored)
        rec = {"announcement_id": str(row.announcement_id), "code": row.code,
               "category": getattr(row, "category", ""), "title": row.title,
               "timestamp_utc": str(row.timestamp_utc), "model": MODEL_NAME,
               "prompt_version": PROMPT_VERSION, "body_sha256": row.body_sha256,
               "direction_score": signed, "prob_positive": pos,
               "prob_negative": neg, "prob_neutral": neu}
        with open(SCORES_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        count += 1
        if i % 200 == 0:
            el = (time.time()-t0)/60
            print(f"  {i}/{len(todo)} ({el:.0f}m, ~{el/i*(len(todo)-i):.0f}m left)")
    except Exception as e:
        print(f"  {i} [{row.code}] error: {e}")

print(f"\nScored {count} this run.")
print(f"Total R scores in file: {sum(1 for l in open(SCORES_JSONL, encoding='utf-8') if l.strip())}")
print("DONE")

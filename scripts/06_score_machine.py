"""
STEP 6: Machine view M — score every disclosure with a FROZEN GPT-4o snapshot.

Frozen model (gpt-4o-2024-08-06), temperature 0, fixed prompt, issuer MASKED
(guards against the contamination Glasserman & Lin (2023) document). Returns
direction on [-1,1], confidence, rationale and exact evidence spans.

Resume-safe: never re-scores (or re-charges for) an announcement already in
machine_scores.jsonl. Handles OpenAI 429 rate limits with retry + backoff and
paces requests.

Requires: OPENAI_API_KEY in a .env file at the project root.
Output: data_intermediate/machine_scores.jsonl  (~7,706 records)
Runtime: ~1 hour.  COST: ~$29 for the full corpus.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

MODEL = "gpt-4o-2024-08-06"     # frozen snapshot
TEMPERATURE = 0
LIMIT = 8000
PROMPT_VERSION = "machine_v1"
PACE_DELAY = 0.4                # seconds between calls

ROOT = Path.cwd()
OUT = ROOT / "data_intermediate"
CORPUS = OUT / "rns_fulltext_universe.parquet"
SCORES_JSONL = OUT / "machine_scores.jsonl"


def load_env():
    envp = ROOT / ".env"
    if envp.exists():
        for line in envp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found. Create a .env file (see .env.example).")
client = OpenAI()

SYSTEM_PROMPT = (
    "You are scoring the one-month excess-return implication of a single "
    "company-related regulatory disclosure. Use only the supplied text. Do not "
    "use outside knowledge. Do not infer events after the timestamp."
)


def user_prompt(issuer_masked, ts, text):
    return (
        f"Company ID: {issuer_masked}\n"
        f"Document timestamp UTC: {ts}\n"
        f"Text:\n{text}\n\n"
        "Return valid JSON only with keys:\n"
        "valid, direction_score, confidence, rationale, evidence_spans\n\n"
        "Rules:\n"
        "- direction_score must be between -1 and 1 (negative = bearish for the "
        "next month, positive = bullish)\n"
        "- confidence must be between 0 and 1\n"
        "- evidence_spans must quote only exact snippets from the supplied text\n"
        "- valid=false if the text is not informative for one-month equity direction"
    )


def call_with_retry(issuer_masked, ts, text):
    for attempt in range(6):
        try:
            return client.chat.completions.create(
                model=MODEL, temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt(issuer_masked, ts, text)}],
            )
        except Exception as api_err:
            wait = 2 ** attempt * 5      # 5,10,20,40,80,160s
            print(f"    retry {attempt+1}/6 after {wait}s: {str(api_err)[:80]}")
            time.sleep(wait)
    return None


df = pd.read_parquet(CORPUS)
print(f"Corpus: {len(df)} announcements")

done_ids = set()
if SCORES_JSONL.exists():
    for line in SCORES_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                done_ids.add(json.loads(line)["announcement_id"])
            except Exception:
                pass
print(f"Already scored: {len(done_ids)}")

todo = df[~df["announcement_id"].astype(str).isin({str(x) for x in done_ids})].head(LIMIT)
print(f"Scoring now: {len(todo)}\n")

scored, tin, tout = 0, 0, 0
t0 = time.time()
for i, row in enumerate(todo.itertuples(index=False), 1):
    issuer_masked = "FIRM_" + hashlib.sha256(str(row.code).encode()).hexdigest()[:8]
    resp = call_with_retry(issuer_masked, row.timestamp_utc, row.body_text_scored)
    if resp is None:
        print(f"{i}/{len(todo)} [{row.code}] FAILED after retries")
        continue
    try:
        parsed = json.loads(resp.choices[0].message.content)
        u = resp.usage
        rec = {
            "announcement_id": str(row.announcement_id), "code": row.code,
            "category": getattr(row, "category", ""), "title": row.title,
            "timestamp_utc": str(row.timestamp_utc), "model": MODEL,
            "prompt_version": PROMPT_VERSION, "temperature": TEMPERATURE,
            "body_sha256": row.body_sha256,
            "valid": parsed.get("valid"), "direction_score": parsed.get("direction_score"),
            "confidence": parsed.get("confidence"), "rationale": parsed.get("rationale"),
            "evidence_spans": parsed.get("evidence_spans"),
            "tokens_in": u.prompt_tokens, "tokens_out": u.completion_tokens,
        }
        with open(SCORES_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        scored += 1; tin += u.prompt_tokens; tout += u.completion_tokens
        if i % 25 == 0:
            el = (time.time() - t0) / 60
            print(f"{i}/{len(todo)} [{row.code}] dir={rec['direction_score']} "
                  f"({el:.0f}m, ~{el/i*(len(todo)-i):.0f}m left)", flush=True)
    except Exception as e:
        print(f"{i}/{len(todo)} parse error: {e}")
    time.sleep(PACE_DELAY)

cost = tin / 1e6 * 2.50 + tout / 1e6 * 10.0
print(f"\nNewly scored: {scored} | cost this run: ${cost:.2f}")
print(f"Total in file: {sum(1 for l in open(SCORES_JSONL, encoding='utf-8') if l.strip())}")
print("DONE")

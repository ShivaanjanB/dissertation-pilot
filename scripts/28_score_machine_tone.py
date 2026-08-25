"""
STEP 28: Machine TONE view - full-corpus rescore under a matched tone prompt.
         ->  upgrades APPENDIX I from 341 disclosures to the whole corpus

What this is for
  D as reported compares GPT-4o's ONE-MONTH RETURN assessment (prompt
  machine_v1) with FinBERT's CONTEMPORANEOUS TONE. That mixes two differences:
  who is reading, and what they were asked. Appendix I bounds the task component
  on 341 disclosures and says plainly that the full rescore was not funded.
  This script is that rescore.

  It does NOT replace machine_v1. Scores are written to a SEPARATE archive,
  machine_scores_tone_full.jsonl, so the main specification is untouched and
  both readings stay available. 29_tone_view_analysis.py does the comparison.

What is held fixed, and what changes
  Fixed:   model snapshot gpt-4o-2024-08-06, temperature 0, the corpus, the
           truncated body text that machine_v1 scored (body_text_scored).
  Changed: the question, and only the question.
  That is the whole point - a matched-prompt comparison is uninformative if
  anything else moves with it.

Two documented deviations from machine_v1, both consequences of the prompt as
specified. Neither is hidden; both are recorded on every JSONL record.

  1. NO ISSUER MASKING. machine_v1 supplied a pseudonymous "Company ID" derived
     from a SHA-256 hash, following the anonymisation logic of Glasserman and
     Lin (2023), and Section 3.3 and Appendix A both lean on that guard. This
     prompt supplies no identifier at all and instead INSTRUCTS the model not to
     use company identity. That is an instruction-level guard rather than a
     masking-level one, and it is weaker: the disclosure body still names the
     issuer, exactly as it did under machine_v1. Set SUPPLY_MASKED_ID = True
     below to restore the machine_v1 behaviour. Every record carries
     issuer_masked so the choice is visible in the data, not just here.

  2. NO TIMESTAMP AND NO VALIDITY FLAG. machine_v1 supplied the document
     timestamp and asked for a `valid` flag, which screened out 13.3% of
     disclosures as uninformative. This prompt asks for neither. Records are
     therefore written with valid=true whenever a score parses, and the
     firm-month aggregation for this view corresponds to the "all disclosures"
     convention, not the screened one. 29_tone_view_analysis.py holds the
     estimation sample fixed so the comparison is still like for like.

Output schema. The prompt asks for `score`/`evidence`; the pipeline expects
`direction_score`/`evidence_spans`. Both are written: the raw model output is
preserved verbatim under `raw_response`, and the pipeline-facing aliases sit
alongside it. Nothing is silently renamed.

Safety rails, because this spends real money
  - Resume-safe: an announcement already in the archive is never re-scored and
    never re-charged.
  - --estimate    prints the token and cost estimate and exits without calling.
  - --limit N     scores only the first N outstanding disclosures. Do a pilot of
                  25 and read the output before committing to the full run.
  - --yes         skips the confirmation prompt (for unattended runs).
  Cost at the prices used in this study is roughly US$29 for 7,706 disclosures.

Requires OPENAI_API_KEY in .env at the project root. Create it yourself:
    copy .env.example .env      then paste your key into it

Input:  data_intermediate/rns_fulltext_universe.parquet  (from step 04)
Output: data_intermediate/machine_scores_tone_full.jsonl
Runtime: ~1 hour for the full corpus.  COST: ~$29.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from _common import OUT, ROOT, load_corpus

MODEL = "gpt-4o-2024-08-06"      # the frozen snapshot machine_v1 used - do not move it
TEMPERATURE = 0
PROMPT_VERSION = "machine_tone_full_v1"
PACE_DELAY = 0.4                 # seconds between calls; 06 hit 429s without pacing
SCORES_JSONL = OUT / "machine_scores_tone_full.jsonl"

# See deviation 1 in the module docstring. False reproduces the prompt exactly as
# specified; True restores the machine_v1 contamination guard.
SUPPLY_MASKED_ID = False

# Observed machine_v1 usage, used only for the pre-run cost estimate.
EST_TOKENS_IN, EST_TOKENS_OUT = 1200, 130
PRICE_IN_PER_M, PRICE_OUT_PER_M = 2.50, 10.00

SYSTEM_PROMPT = (
    "You are evaluating the tone of a corporate regulatory disclosure."
)

PROMPT_TEMPLATE = """You are evaluating the tone of a corporate regulatory disclosure.

Read the disclosure and assess the tone of the information presented in the text itself.

Do NOT:
- predict the company's future stock price or return;
- infer how the market will react;
- use outside knowledge about the company;
- use the company's identity as a signal.

Base your judgement only on the content of the disclosure provided.

Return a single sentiment score from -1 to +1, where:
- -1 = strongly negative tone
- 0 = neutral or mixed tone
- +1 = strongly positive tone

Focus on the disclosure's current tone rather than its future implications.

Also return:
1. the sentiment score;
2. a confidence score from 0 to 1;
3. a brief rationale explaining the tone;
4. the specific phrases or passages that most influenced the score.

Output only valid JSON in this format:

{{
  "score": 0.0,
  "confidence": 0.0,
  "rationale": "",
  "evidence": []
}}

Disclosure:
{disclosure}"""


def build_prompt(text, masked_id=None):
    """The prompt exactly as specified. A masked issuer id is prepended only if
    SUPPLY_MASKED_ID is on, so the default run is verbatim."""
    body = text if masked_id is None else f"Company ID: {masked_id}\n\n{text}"
    return PROMPT_TEMPLATE.format(disclosure=body)


def load_env():
    envp = ROOT / ".env"
    if envp.exists():
        for line in envp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def call_with_retry(client, prompt):
    """Retry with exponential backoff. 06_score_machine.py hit 429s at this volume."""
    for attempt in range(6):
        try:
            return client.chat.completions.create(
                model=MODEL, temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}],
            )
        except Exception as exc:
            wait = 2 ** attempt * 5      # 5, 10, 20, 40, 80, 160 seconds
            print(f"    retry {attempt + 1}/6 after {wait}s: {str(exc)[:90]}")
            time.sleep(wait)
    return None


def coerce_score(parsed):
    """The prompt asks for `score`; accept the machine_v1 name too, defensively."""
    for key in ("score", "direction_score", "sentiment_score"):
        if key in parsed and parsed[key] is not None:
            try:
                return max(-1.0, min(1.0, float(parsed[key])))
            except (TypeError, ValueError):
                return None
    return None


def already_scored():
    done = set()
    if SCORES_JSONL.exists():
        for line in SCORES_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(str(json.loads(line)["announcement_id"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def estimate(n):
    cost = (n * EST_TOKENS_IN / 1e6 * PRICE_IN_PER_M
            + n * EST_TOKENS_OUT / 1e6 * PRICE_OUT_PER_M)
    print(f"  {n} disclosures to score")
    print(f"  estimated tokens: {n * EST_TOKENS_IN:,} in, {n * EST_TOKENS_OUT:,} out")
    print(f"  ESTIMATED COST: ${cost:.2f}   (machine_v1 actual was ~$29 for 7,706)")
    print(f"  estimated runtime: ~{n * (PACE_DELAY + 0.35) / 60:.0f} minutes")
    return cost


def main():
    args = sys.argv[1:]
    estimate_only = "--estimate" in args
    assume_yes = "--yes" in args
    limit = None
    if "--limit" in args:
        try:
            limit = int(args[args.index("--limit") + 1])
        except (IndexError, ValueError):
            raise SystemExit("--limit needs a number, e.g. --limit 25")

    corpus_path = OUT / "rns_fulltext_universe.parquet"
    if not corpus_path.exists():
        raise SystemExit(
            f"Corpus not found at {corpus_path}.\n"
            "There is nothing to score yet. Rebuild it first:\n"
            "  python scripts\\01_resolve_tickers.py   (WRDS, ~2 min)\n"
            "  python scripts\\02_scrape_index.py      (~5 hours)\n"
            "  python scripts\\03_filter_relevance.py  (seconds)\n"
            "  python scripts\\04_fetch_fulltext.py    (~4.5 hours)\n"
            "See MISSING.md."
        )

    corpus = load_corpus()
    corpus["body_text_scored"] = corpus["body_text_scored"].astype(str)
    done = already_scored()
    todo = corpus[~corpus["announcement_id"].isin(done)]
    print(f"Corpus: {len(corpus)} | already tone-scored: {len(done)} | "
          f"outstanding: {len(todo)}")

    if limit is not None:
        todo = todo.head(limit)
        print(f"  --limit {limit}: scoring only the first {len(todo)}")

    if todo.empty:
        print("Nothing to score. Run 29_tone_view_analysis.py next.")
        return

    print()
    cost = estimate(len(todo))
    if estimate_only:
        print("\n--estimate: no API calls made. Remove the flag to run.")
        return

    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "\nOPENAI_API_KEY not found.\n"
            "Create the .env file yourself and paste your key into it:\n"
            "  copy .env.example .env\n"
            "Then edit .env. Never commit it - .gitignore already excludes it."
        )

    print(f"\n  model: {MODEL} @ temperature {TEMPERATURE}")
    print(f"  prompt version: {PROMPT_VERSION}")
    print(f"  issuer masking: {'ON' if SUPPLY_MASKED_ID else 'OFF (prompt as specified)'}")
    print(f"  writing to: data_intermediate/{SCORES_JSONL.name}")
    print("  machine_scores.jsonl is NOT touched.")

    if not assume_yes:
        reply = input(f"\nThis will spend about ${cost:.2f}. Type YES to proceed: ")
        if reply.strip() != "YES":
            print("Aborted. Nothing charged.")
            return

    from openai import OpenAI
    client = OpenAI()

    scored = failed = unparsed = 0
    tin = tout = 0
    t0 = time.time()

    for i, row in enumerate(todo.itertuples(index=False), 1):
        masked = None
        if SUPPLY_MASKED_ID:
            import hashlib
            masked = "FIRM_" + hashlib.sha256(str(row.code).encode()).hexdigest()[:8]

        resp = call_with_retry(client, build_prompt(row.body_text_scored, masked))
        if resp is None:
            failed += 1
            print(f"  {i}/{len(todo)} [{row.code}] FAILED after retries")
            continue

        content = resp.choices[0].message.content
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            unparsed += 1
            print(f"  {i}/{len(todo)} [{row.code}] unparseable JSON, skipped")
            continue

        score = coerce_score(parsed)
        if score is None:
            unparsed += 1
            print(f"  {i}/{len(todo)} [{row.code}] no usable score field, skipped")
            continue

        u = resp.usage
        rec = {
            "announcement_id": str(row.announcement_id),
            "code": str(row.code),
            "category": str(getattr(row, "category", "")),
            "title": str(row.title),
            "timestamp_utc": str(row.timestamp_utc),
            "model": MODEL,
            "prompt_version": PROMPT_VERSION,
            "temperature": TEMPERATURE,
            "body_sha256": str(row.body_sha256),
            "issuer_masked": bool(SUPPLY_MASKED_ID),
            # pipeline-facing aliases
            "direction_score": score,
            "valid": True,          # this prompt asks for no validity flag - see docstring
            "confidence": parsed.get("confidence"),
            "rationale": parsed.get("rationale"),
            "evidence_spans": parsed.get("evidence"),
            # the model's output, verbatim, so nothing is lost in translation
            "raw_response": parsed,
            "tokens_in": u.prompt_tokens,
            "tokens_out": u.completion_tokens,
        }
        with open(SCORES_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        scored += 1
        tin += u.prompt_tokens
        tout += u.completion_tokens

        if i % 25 == 0:
            el = (time.time() - t0) / 60
            spent = tin / 1e6 * PRICE_IN_PER_M + tout / 1e6 * PRICE_OUT_PER_M
            print(f"  {i}/{len(todo)} [{row.code}] score={score:+.2f}  "
                  f"({el:.0f}m elapsed, ~{el / i * (len(todo) - i):.0f}m left, "
                  f"${spent:.2f} spent)", flush=True)
        time.sleep(PACE_DELAY)

    spent = tin / 1e6 * PRICE_IN_PER_M + tout / 1e6 * PRICE_OUT_PER_M
    print(f"\n=== TONE SCORING PASS COMPLETE in {(time.time() - t0) / 60:.0f} min ===")
    print(f"  scored: {scored} | failed after retries: {failed} | unparseable: {unparsed}")
    print(f"  actual cost this run: ${spent:.2f}")
    print(f"  total in archive: {len(already_scored())}")
    print("\nBack it up now - this is the artefact the money bought.")
    print("Next: python scripts\\29_tone_view_analysis.py")


if __name__ == "__main__":
    main()

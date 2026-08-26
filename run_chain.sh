#!/usr/bin/env bash
# Corpus build chain: everything that does NOT depend on which GPT prompt
# defines the machine view. Stops at the first failure, because a later step
# reading a file an earlier step never wrote produces confusing errors.
#
# Deliberately ends after step 07. The machine-view scoring is a separate,
# paid decision:
#   06_score_machine.py       machine_v1, one-month return implication  (~$29)
#   28_score_machine_tone.py  matched tone prompt                       (~$29)
# Whichever is chosen, run it after this chain, then 10 and 11.
#
# Each script's own output goes to outputs/logs/<name>.log; this script writes
# only status lines to stdout so a monitor can watch without drowning.

cd "$(dirname "$0")" || exit 1
PY=".venv313/Scripts/python.exe"
mkdir -p outputs/logs

run () {
  local script="$1"
  local label="$2"
  local log="outputs/logs/${script%.py}.log"
  echo "CHAIN-START ${script} (${label})"
  local t0=$SECONDS
  if "$PY" "scripts/${script}" > "$log" 2>&1; then
    local mins=$(( (SECONDS - t0) / 60 ))
    echo "CHAIN-OK ${script} in ${mins} min  |  $(tail -n 2 "$log" | tr '\n' ' ' | cut -c1-170)"
  else
    local code=$?
    echo "CHAIN-FAIL ${script} exit=${code}"
    echo "CHAIN-FAIL-TAIL $(tail -n 12 "$log" | tr '\n' ' ' | cut -c1-500)"
    echo "CHAIN-ABORTED"
    exit 1
  fi
}

echo "CHAIN-BEGIN $(date '+%Y-%m-%d %H:%M')"

# 08 and 09 already completed; both are idempotent, so re-running is harmless
# but skipped here to save the WRDS round trips.

# The long unattended legs. Both cache to data_raw and resume if interrupted.
run 02_scrape_index.py     "RNS index scrape"
run 03_filter_relevance.py "frozen title filter"
run 04_fetch_fulltext.py   "full-text fetch"
run 05_add_category.py     "category labels"

# FinBERT comparison view: free, and needed whichever machine prompt is chosen.
run 07_score_baseline.py   "FinBERT comparison view"

echo "CHAIN-CORPUS-READY $(date '+%Y-%m-%d %H:%M')"
echo "Next: choose and run the machine-view scoring, then 10 and 11."

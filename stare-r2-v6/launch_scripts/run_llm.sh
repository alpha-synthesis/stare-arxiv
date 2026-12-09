#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/data/users/diego/Workspace/stare_r3/.venv/bin/python}"
CODE="${CODE:-/data/users/diego/Workspace/stare_r3/code}"
DATA="${DATA:-/data/users/diego/Workspace/stare_r3/data/yahoo_2026-11-04/ohlcv_adjusted.csv}"
ROOT="${ROOT:-/data/users/diego/Workspace/stare_r3/results/llm}"
LOGS="${LOGS:-$ROOT/logs}"
PILOT_CAP_USD="${PILOT_CAP_USD:-47.00}"
PILOT_LEDGER="${PILOT_LEDGER:-$ROOT/ledger_pilot.jsonl}"
BATCH_LEDGER="${BATCH_LEDGER:-$ROOT/ledger_batch.jsonl}"
MODELS=(google/gemma-3-27b-it google/gemini-3-flash-preview anthropic/claude-sonnet-4.6 openai/gpt-5.4)
if [ -n "${MODELS_ONLY:-}" ]; then
  read -r -a SUB <<< "$MODELS_ONLY"
  for m in "${SUB[@]}"; do printf '%s\n' "${MODELS[@]}" | grep -qx "$m" || { echo "MODELS_ONLY: $m is not a protocol model"; exit 2; }; done
  MODELS=("${SUB[@]}")
fi
mkdir -p "$ROOT" "$LOGS"
cd "$CODE"

load_key() {
  if [ -z "${OPENROUTER_API_KEY:-}" ] && [ -n "${KEY_FILE:-}" ]; then
    [ -f "$KEY_FILE" ] || { echo "KEY_FILE $KEY_FILE not found"; exit 3; }
    OPENROUTER_API_KEY="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\{0,1\}OPENROUTER_API_KEY=//p' "$KEY_FILE" | head -n 1 | tr -d '"'"'"' \r')"
    export OPENROUTER_API_KEY
  fi
  [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY is not available (set it or KEY_FILE)"; exit 3; }
}

run_one() {
  slug="${1//\//_}"
  d="$ROOT/pseudonym/$slug/run_$2"
  if [ -f "$d/manifest.json" ] && grep -q '"status": "complete"' "$d/manifest.json"; then echo "skip $1 run $2 (complete)"; return 0; fi
  k=0
  while :; do
    "$PY" -u -m stare_r2.cli llm-run --data "$DATA" --out "$d" --model "$1" --condition pseudonym --run-index "$2" \
        --budget-ledger "$3" --budget-cap-usd "$4" >> "$LOGS/llm_${slug}_run$2.log" 2>&1
    rc=$?
    last="$(tail -n 1 "$LOGS/llm_${slug}_run$2.log")"
    if [ $rc -ne 0 ] && [ $rc -ne 5 ] && [ $k -lt "${RELAUNCHES:-6}" ] && echo "$last" | grep -q "aborted: transport_error" \
       && ! echo "$last" | grep -qi "mismatch\|exceeded the reserved\|HTTP 401\|HTTP 402\|HTTP 403"; then
      k=$((k+1)); echo "RELAUNCH $k $1 run $2 after: $last" >&2; sleep "${RELAUNCH_WAIT_S:-300}"; continue
    fi
    break
  done
  case $rc in
    0) echo "done $1 run $2";;
    5) echo "STOPPED_BUDGET $1 run $2: $last" >&2; return 5;;
    *) echo "FAILED $1 run $2 (rc $rc): $last (relaunch resumes)" >&2; return 1;;
  esac
}
export -f run_one
export PY CODE DATA ROOT LOGS RELAUNCHES RELAUNCH_WAIT_S

case "${1:-status}" in
  pilot)
    "$PY" -c "import sys; c=float('$PILOT_CAP_USD'); sys.exit(0 if 0 < c <= 50/1.055 else 'PILOT_CAP_USD must be in (0, 47.39]: US\$50 including the 5.5% fee')"
    load_key
    for m in "${MODELS[@]}"; do echo "$m 0 $PILOT_LEDGER $PILOT_CAP_USD"; done \
      | xargs -P "${JOBS:-4}" -n 4 bash -c 'set +e; run_one "$0" "$1" "$2" "$3"' ;;
  pilot-report)
    [ -f "$PILOT_LEDGER" ] || { echo "no pilot ledger at $PILOT_LEDGER"; exit 2; }
    "$PY" "$SCRIPT_DIR/llm_report.py" --root "$ROOT" --pilot --ledger "$PILOT_LEDGER" --phase-total-usd 50 --code "$CODE" \
        --out "$ROOT/pilot_report.md" ;;
  batch)
    load_key
    [ -n "${BATCH_CAP_USD:-}" ] || { echo "batch needs BATCH_CAP_USD = the API spend cap of the batch"; exit 4; }
    for r in $(seq 1 9); do for m in "${MODELS[@]}"; do echo "$m $r $BATCH_LEDGER $BATCH_CAP_USD"; done; done \
      | xargs -P "${JOBS:-8}" -n 4 bash -c 'set +e; run_one "$0" "$1" "$2" "$3"' ;;
  status)
    "$PY" "$SCRIPT_DIR/llm_report.py" --root "$ROOT" --code "$CODE" $( [ -f "$PILOT_LEDGER" ] && echo --ledger "$PILOT_LEDGER" ) \
        $( [ -f "$BATCH_LEDGER" ] && echo --ledger "$BATCH_LEDGER" ) ;;
  *) echo "usage: $0 pilot|pilot-report|batch|status"; exit 2 ;;
esac

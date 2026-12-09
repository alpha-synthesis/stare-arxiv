#!/usr/bin/env bash
set -euo pipefail
PY="${PY:-/data/users/diego/Workspace/stare_r3/.venv/bin/python}"
CODE="${CODE:-/data/users/diego/Workspace/stare_r3/code}"
DATA="${DATA:-/data/users/diego/Workspace/stare_r3/data/yahoo_2026-11-04/ohlcv_adjusted.csv}"
OUT="${OUT:-/data/users/diego/Workspace/stare_r3/results/baselines}"
V3="${V3:-}"
cd "$CODE"
TAU_P99=160.39990932273776
run() { "$PY" -m stare_r2.cli baselines --data "$DATA" --out "$1" "${@:2}"; }
for c in 5 10 20; do run "$OUT/test/cost${c}bps_tau-off" --cost-bps $c; done
run "$OUT/test/cost5bps_tau-train_p99" --cost-bps 5 --tau $TAU_P99
run "$OUT/validation/cost5bps_tau-off" --cost-bps 5 --seg 2016-01-04 2018-12-31
if [ -n "$V3" ]; then
  n=0; same=0
  for f in $(cd "$OUT" && find . -name values.csv -o -name records.jsonl | sort); do
    n=$((n+1)); if cmp -s "$OUT/$f" "$V3/$f"; then same=$((same+1)); else echo "DIFFERS: $f"; fi
  done
  echo "byte-identical to v3: $same of $n files (values.csv + records.jsonl)"
fi

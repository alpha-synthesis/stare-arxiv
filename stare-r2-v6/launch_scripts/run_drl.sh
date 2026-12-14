#!/usr/bin/env bash
set -euo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PY="${PY:-/data/users/diego/Workspace/stare_r3/.venv/bin/python}"
CODE="${CODE:-/data/users/diego/Workspace/stare_r3/code}"
DATA="${DATA:-/data/users/diego/Workspace/stare_r3/data/yahoo_2026-11-04/ohlcv_adjusted.csv}"
ROOT="${ROOT:-/data/users/diego/Workspace/stare_r3/results/drl/train_rule-off}"
LOGS="${LOGS:-$ROOT/../logs}"
STEPS="${STEPS:-1000000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
declare -A TAU=( [off]=off [train_p95]=79.4803522987311 [train_p99]=160.39990932273776 [train_p99.6]=198.76876890336763 [train_p99.9]=264.4245544255198 [legacy_200]=200 )
mkdir -p "$ROOT" "$LOGS"
cd "$CODE"

done_training() {
  [ -f "$1/model_final.zip" ] && [ -f "$1/train_log.jsonl" ] && \
  "$PY" -c "import json,sys; l=open('$1/train_log.jsonl').read().splitlines()[-1]; sys.exit(0 if json.loads(l)['timesteps_done']>=$STEPS else 1)"
}

train_one() {
  d="$ROOT/$1/seed_$2"
  case $1 in ddpg|td3) DEV="--device cuda";; *) DEV="--device cpu";; esac
  if done_training "$d"; then echo "skip $1 seed $2 (complete)"; return 0; fi
  mkdir -p "$d"
  "$PY" -u -m stare_r2.cli drl-train --data "$DATA" --out "$d" --algo "$1" --seed "$2" --timesteps $STEPS --checkpoint-every 100000 $DEV \
    >> "$LOGS/train_$1_seed$2.log" 2>&1 && echo "done $1 seed $2" || { echo "FAILED $1 seed $2 (see $LOGS/train_$1_seed$2.log)"; return 1; }
}
export -f train_one done_training
export PY CODE DATA ROOT LOGS STEPS

eval_one() {
  d="$ROOT/$1/seed_$2"
  out="$d/eval_$3_tau-$4_cost$5"
  [ -f "$out/meta.json" ] && return 0
  case $3 in test) S="2019-01-02 2020-12-31";; validation) S="2016-01-04 2018-12-31";; esac
  "$PY" -m stare_r2.cli drl-eval --data "$DATA" --model "$d/model_final.zip" --algo "$1" --out "$out" --seg $S --tau "$6" --cost-bps "$5" \
    >> "$LOGS/eval_$1_seed$2.log" 2>&1 || { echo "FAILED eval $1 $2 $3 $4 $5" >&2; return 1; }
}
export -f eval_one

case "${1:-status}" in
  train-onpolicy)  for a in a2c ppo; do for s in $(seq 0 9); do echo "$a $s"; done; done | xargs -P "${JOBS_CPU:-8}" -n 2 bash -c 'train_one "$0" "$1"' ;;
  train-offpolicy) for a in ddpg td3; do for s in $(seq 0 9); do echo "$a $s"; done; done | xargs -P "${JOBS_GPU:-4}" -n 2 bash -c 'train_one "$0" "$1"' ;;
  launch)
    "$PY" -m pip freeze > "$ROOT/../pip_freeze.txt"
    "$PY" -c "import torch, stable_baselines3 as s; print(torch.__version__, s.__version__, torch.cuda.get_device_name(0))" > "$ROOT/../device.txt"
    setsid -f nohup bash "$SELF" train-onpolicy  > "$LOGS/stream_onpolicy.log" 2>&1 < /dev/null
    setsid -f nohup bash "$SELF" train-offpolicy > "$LOGS/stream_offpolicy.log" 2>&1 < /dev/null
    echo "launched: logs in $LOGS (stream_*.log, train_<algo>_seed<k>.log)" ;;
  eval)
    for a in a2c ppo ddpg td3; do for s in $(seq 0 9); do
      d="$ROOT/$a/seed_$s"; done_training "$d" || { echo "not trained yet: $a $s (skipped)" >&2; continue; }
      for t in off train_p95 train_p99 train_p99.6 train_p99.9 legacy_200; do echo "$a $s test $t 5 ${TAU[$t]}"; done
      echo "$a $s test off 10 off"; echo "$a $s test off 20 off"; echo "$a $s validation off 5 off"
    done; done | xargs -P "${JOBS_EVAL:-8}" -n 6 bash -c 'eval_one "$0" "$1" "$2" "$3" "$4" "$5"' ;;
  status)
    EV="test_tau-off_cost5 test_tau-train_p95_cost5 test_tau-train_p99_cost5 test_tau-train_p99.6_cost5 test_tau-train_p99.9_cost5 test_tau-legacy_200_cost5 test_tau-off_cost10 test_tau-off_cost20 validation_tau-off_cost5"
    for a in a2c ppo ddpg td3; do n=0; e=0; dev=""; for s in $(seq 0 9); do d="$ROOT/$a/seed_$s"
        done_training "$d" && { n=$((n+1)); dev="$dev $("$PY" -c "import json; print(json.loads(open('$d/train_log.jsonl').read().splitlines()[-1])['device'])")"; }
        for x in $EV; do [ -f "$d/eval_$x/meta.json" ] && e=$((e+1)); done; done
      echo "$a trained $n/10  complete evaluations $e/90  devices: ${dev:+$(echo $dev | tr ' ' '\n' | sort | uniq -c | tr '\n' ' ')}"; done ;;
  *) echo "usage: $0 launch|train-onpolicy|train-offpolicy|eval|status"; exit 2 ;;
esac

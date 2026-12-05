#!/bin/bash
# The screen-4 run as a template: P5 + P7, 4 sessions per model, 60 steps,
# plus one recall call per model and task (no tools, 32k output limit).
#
# Order (EXPERIMENT_DESIGN §8, Order): the trials run in a random order,
# interleaved across models: replicate rounds in sequence, each round's
# (model, task) cells shuffled with a seed. The seed is printed and written
# with the full order to $LOGS/plan-<time>.json and to trials/$STUDY/screen_plan-<time>.json.
# SEED=<n> reproduces an order (or: akol screen-order ... --seed <n>).
#
# Concurrency: by default ONE session at a time (each `akol trial` holds the
# machine's session lock exclusively; v2/DESIGN.md: "one session at a time, on a
# quiet machine"). PARALLEL=n runs n workers at once (screen 4 ran 3); its
# trials are recorded as "screening, parallel" (trial.json `concurrency.mode`)
# and their timings are noisy: screening only.
#
# Needs ANTHROPIC_API_KEY in the environment.
# Usage: scripts/run_screen.sh [recall]
#   env: REPS=n sessions per model and task; SEED=n order seed; PARALLEL=n workers (screening only);
#        LOGS, TRIALS: where the logs and the plan copy go (defaults logs/screen4, trials)
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD"
A="${PYTHON:-.venv/bin/python} -m akolbench.cli"
STUDY=screen4-cpu
TASKS="p5-mpspmv p7-sptrsv"
MODELS="anthropic/claude-haiku-5-5 anthropic/claude-sonnet-5-5 anthropic/claude-opus-5-5"
LOGS=${LOGS:-logs/screen4}
TRIALS=${TRIALS:-trials}   # akol trial writes to trials/<STUDY>/ (harness/trials)
mkdir -p "$LOGS"
cap() { case $1 in *haiku*) echo 1.5;; *sonnet*) echo 5;; *opus*) echo 8;; *fable*) echo 10;; esac; }
recall() { for m in $MODELS; do for t in $TASKS; do $A recall --task $t --track cpu-cpp --model $m 2>&1 | tail -2; done; done > "$LOGS/recall.log" 2>&1; }
if [ "$1" = recall ]; then recall; exit; fi
if [ -n "${SERIAL:-}" ]; then
  echo "note: SERIAL is no longer read; serial is the default, PARALLEL=n runs n workers (screening only)" >&2
fi
WORKERS=${PARALLEL:-1}
case $WORKERS in ''|*[!0-9]*|0) echo "PARALLEL must be a positive integer" >&2; exit 2;; esac
if [ "$WORKERS" -gt 1 ]; then MODE=(--parallel-screening); MODE_NAME="screening, parallel ($WORKERS workers)"; else MODE=(); MODE_NAME=serial; fi

STAMP=$(date +%Y%m%d-%H%M%S)
PLAN="$LOGS/plan-$STAMP.json"
ORDER="$LOGS/order-$STAMP.tsv"
$A screen-order --models $MODELS --tasks $TASKS --reps "${REPS:-4}" ${SEED:+--seed "$SEED"} --json "$PLAN" \
  --study "$STUDY" --concurrency "$MODE_NAME" > "$ORDER" || exit 1
mkdir -p "$TRIALS/$STUDY" && cp "$PLAN" "$TRIALS/$STUDY/screen_plan-$STAMP.json"
echo "=== $(date +%H:%M:%S) $(head -1 "$ORDER" | sed 's/^# //'), mode $MODE_NAME, order in $ORDER" | tee -a "$LOGS/done.log"

one() { local m=$1 t=$2 rep=$3
  echo "=== $(date +%H:%M:%S) $m $t r$rep"
  $A trial --task $t --track cpu-cpp --model $m --study $STUDY --replicate $rep --steps 60 "${MODE[@]}" \
    --max-usd $(cap $m) --study-max-usd ${STUDY_MAX:-70} --wall-hours 1.5 2>&1 | tail -3; }
# Worker w (0-based) runs the trials whose position in the order is w modulo WORKERS.
worker() { local w=$1
  grep -v '^#' "$ORDER" | while IFS=$'\t' read -r index m t rep; do
    if [ $(( (index - 1) % WORKERS )) -eq "$w" ]; then one "$m" "$t" "$rep" < /dev/null; fi
  done; }

if [ "$WORKERS" -eq 1 ]; then
  recall  # API calls scored through the judge: run before the sessions, not beside them
  worker 0 >> "$LOGS/serial.log" 2>&1
else
  recall &
  for w in $(seq 0 $((WORKERS - 1))); do worker "$w" > "$LOGS/worker$w.log" 2>&1 & done
  wait
fi
echo "=== screen done $(date +%H:%M:%S)" >> "$LOGS/done.log"

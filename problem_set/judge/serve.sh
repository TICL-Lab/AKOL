#!/usr/bin/env bash
# Start the copied judge and the AKOL front end for one session.   serve.sh <track> <agent folder> <log folder>
# Grades are recorded in <log folder>/grades.db, which also turns on the judge's final anti-cheat checks. It refuses to
# record with the public seeds; setup.sh creates secret ones. Keep the log folder on a real disk and out of the agent's
# reach. harness/session.py runs this script and puts the agent where it can reach the front end but not the judge.
set -euo pipefail
track=$1; agent=$(realpath "$2"); log=$(realpath -m "$3"); here=$(cd "$(dirname "$0")" && pwd); repo=$here/../../third_party/HPCAgent-Bench
export PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH} HPCAGENT_BENCH_RECORD_DEVICE=gpu HPCAGENT_BENCH_RECORD_SETUP=akol-$track
export HPCAGENT_BENCH_RECORD_ENABLED=true HPCAGENT_BENCH_RECORD_DB_PATH=$log/grades.db HPCAGENT_BENCH_SHARED_DIR=$agent
# Time allowed before a slow call is stopped. The judge's 1 s would also cover Julia's start and compilation, so every
# track gets 20 s. Slow solutions are then timed instead of stopped; nothing else in the scoring changes.
export HPCAGENT_BENCH_TIMEOUTS_GUILLOTINE_FLOOR_S=20
mkdir -p "$log"
case $track in
  cpp_cuda) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=source HPCAGENT_BENCH_RECORD_LANGUAGE=cuda ;;
  python_triton) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=py-binding HPCAGENT_BENCH_PYTHON_DEVICE=1 HPCAGENT_BENCH_RECORD_LANGUAGE=triton-device ;;
  *) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=py-binding HPCAGENT_BENCH_PYTHON_DEVICE=1 HPCAGENT_BENCH_RECORD_LANGUAGE=python ;;
esac
port=${AKOL_JUDGE_PORT:-8700}
# Submitted code runs in the judge's own sealed process, outside the agent's box. Hide from it what the box hides from
# the agent: our files, which name techniques, and other sessions.
repo_root=$(cd "$here/../.." && pwd)
export HPCAGENT_BENCH_GRADING_SEAL_HIDE=$repo_root/problem_set,$repo_root/prompts,$repo_root/.git${AKOL_HIDE:+,$AKOL_HIDE}
python3 -m hpcagent_bench.cli serve --host 127.0.0.1 --port "$port" & judge=$!
AKOL_TRACK=$track AKOL_AGENT_DIR=$agent AKOL_LOG=$log AKOL_UPSTREAM=http://127.0.0.1:$port python3 "$here/front.py" & front=$!
trap 'kill $judge $front 2>/dev/null' EXIT
trap exit TERM INT
wait -n   # if either one stops, stop the other, so that a dead judge is noticed at once

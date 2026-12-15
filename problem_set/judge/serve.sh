#!/usr/bin/env bash
# Start the copied judge and the AKOL front end for one session.   serve.sh <track> <agent folder> <log folder>
# The judge needs its own secret seeds and a Linux GPU machine; see third_party/HPCAgent-Bench/docs.
set -euo pipefail
track=$1; agent=$(realpath "$2"); log=$(realpath -m "$3"); here=$(cd "$(dirname "$0")" && pwd); repo=$here/../../third_party/HPCAgent-Bench
export PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH} HPCAGENT_BENCH_RECORD_DEVICE=gpu HPCAGENT_BENCH_RECORD_SETUP=akol-$track
case $track in
  cpp_cuda) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=source HPCAGENT_BENCH_RECORD_LANGUAGE=cuda ;;
  python_triton) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=py-binding HPCAGENT_BENCH_PYTHON_DEVICE=1 HPCAGENT_BENCH_RECORD_LANGUAGE=triton-device ;;
  *) export HPCAGENT_BENCH_SERVICE_INPUT_MODE=py-binding HPCAGENT_BENCH_PYTHON_DEVICE=1 HPCAGENT_BENCH_RECORD_LANGUAGE=python ;;
esac
port=${AKOL_JUDGE_PORT:-8700}
python3 -m hpcagent_bench.cli serve --host 127.0.0.1 --port "$port" & judge=$!
trap 'kill $judge' EXIT
AKOL_TRACK=$track AKOL_AGENT_DIR=$agent AKOL_LOG=$log AKOL_UPSTREAM=http://127.0.0.1:$port python3 "$here/front.py"

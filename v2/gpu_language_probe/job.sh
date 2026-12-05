#!/usr/bin/env bash
# Language probe job, image nvidia/cuda:12.6.3-devel-ubuntu22.04 (Lightning AI batch job).
#   bash job.sh cpu  -> dry run without a GPU: installs (timed), case generation at full size
#                       (timed), nvcc / Triton import / Julia include of every file, Triton
#                       starters in the Triton interpreter on the hidden cases, numpy + plain-Julia
#                       stand-ins through the whole runner on small cases.
#   bash job.sh gpu  -> installs + the full run on the GPU; results printed to the log.
# The job log is how results come back: results.jsonl is printed between markers, and a
# base64 tarball of the results and logs is printed at the end.
MODE=${1:-gpu}
cd "$(dirname "$0")"
HERE=$(pwd)
export DEBIAN_FRONTEND=noninteractive PATH="/usr/local/cuda/bin:$HOME/.juliaup/bin:$PATH"
export JULIA_PROJECT="$HOME/jlenv" PYTHONUNBUFFERED=1
TOTAL_S=${LP_TOTAL_S:-900}           # wall budget for the whole job (15 min); runner stops starting kernels before it
GROUPS_ARG=()                        # LP_GROUPS="p6/julia,p7/cuda,p7/triton,p7/julia" runs only these groups
[ -n "${LP_GROUPS:-}" ] && GROUPS_ARG=(--groups "$LP_GROUPS")
TASKS=${LP_TASKS:-p6,p7}             # tasks to prepare (default both)
T0=$(date +%s); el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }

el "setup: apt"
apt-get update -qq >/dev/null && apt-get install -y -qq python3-pip python-is-python3 curl ca-certificates xz-utils >/dev/null 2>&1
el "setup: julia 1.13.4 + CUDA.jl 6.5.1 (background)"
( set -x
  curl -fsSL https://install.julialang.org | sh -s -- --yes
  export PATH="$HOME/.juliaup/bin:$PATH"
  juliaup add 1.13.4 && juliaup default 1.13.4
  julia --version
  julia --project="$HOME/jlenv" -e 'using Pkg; try Pkg.add(name="CUDA", version="6.5.1") catch e; @warn "pinned CUDA.jl failed; unpinned" e; Pkg.add("CUDA") end; Pkg.precompile()'
  echo "JULIA_SETUP_EXIT $?"
) > julia_setup.log 2>&1 &
JPID=$!
el "setup: pip numpy"
pip install -q --no-cache-dir numpy 2>&1 | grep -v "Running pip as" | tail -2
el "prepare: cases + references (background)"
python runner.py prepare --tasks "$TASKS" > prepare.log 2>&1 &
PPID_=$!
if [ "$MODE" = cpu ]; then
  ( python runner.py prepare --small --work "$HERE/work_small" > prepare_small.log 2>&1 ) &
  PSID=$!
fi
el "setup: pip torch 2.14.1 (cu126 wheels, brings Triton)"
timeout 600 pip install -q --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 2>&1 | grep -v "Running pip as" | tail -2 \
  || timeout 600 pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -2
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda avail', torch.cuda.is_available())"
el "torch done"
wait $PPID_; echo "prepare exit $?"; cat prepare.log
el "prepare done"
wait $JPID; tail -8 julia_setup.log
el "setup done"
nvcc --version | tail -2
command -v julia >/dev/null && julia --version

if [ "$MODE" = cpu ]; then
  wait $PSID; tail -3 prepare_small.log
  el "compile/load every file (no GPU)"
  python runner.py compile 2>&1 | tail -80
  el "Triton starters in the Triton interpreter (hidden cases only)"
  TRITON_INTERPRET=1 timeout 900 python runner.py run --langs triton --only '^$' --case-filter hidden \
      --work "$HERE/work_small" --results interp_results.jsonl --kernel-timeout 600 2>&1 | tail -20
  el "numpy + plain-Julia stand-ins through the runner (small cases)"
  timeout 900 python runner.py run --dry --langs numpy,julia --work "$HERE/work_small" --warm 1 --reps 4 \
      --kernel-timeout 60 2>&1 | tail -60
  el "job end (cpu)"
  exit 0
fi

el "GPU"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.sm --format=csv
LEFT=$(( TOTAL_S - ($(date +%s) - T0) - 90 ))
el "run: budget ${LEFT}s for starting kernels"
free -m
python runner.py run --tasks "$TASKS" --budget-s "$LEFT" "${GROUPS_ARG[@]+"${GROUPS_ARG[@]}"}" 2>&1
el "run end"
echo "=== RESULTS_JSONL_BEGIN ==="
cat work/results.jsonl
echo "=== RESULTS_JSONL_END ==="
tar cJf results.tar.xz work/results.jsonl work/*/manifest.json work/*/out/*/timing.jsonl \
    work/*/out/*/progress.txt work/*/out/*/child.log prepare.log julia_setup.log 2>/dev/null
echo "=== RESULTS_TAR_XZ_BASE64_BEGIN ($(stat -c %s results.tar.xz) bytes) ==="
base64 -w 0 results.tar.xz; echo
echo "=== RESULTS_TAR_XZ_BASE64_END ==="
el "job end"

#!/usr/bin/env bash
# Entry point for a Lightning job on image nvidia/cuda:12.6.3-devel-ubuntu22.04.
#   bash setup_and_run.sh cpu  -> setup only (dry run on a CPU machine: checks installs, compiles, timings)
#   bash setup_and_run.sh gpu  -> setup + all probes (run_all.sh); everything printed to the job log
MODE=${1:-gpu}
cd "$(dirname "$0")"
export DEBIAN_FRONTEND=noninteractive PATH="/usr/local/cuda/bin:$HOME/.juliaup/bin:$PATH"
T0=$(date +%s); el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
el "setup: apt"
apt-get update -qq >/dev/null && apt-get install -y -qq python3-pip python-is-python3 curl ca-certificates >/dev/null 2>&1
el "setup: pip torch (cu126 wheels)"
timeout 600 pip install -q --no-cache-dir numpy torch --extra-index-url https://pypi.org/simple --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -2
el "setup: nvcc builds"
GEN="-gencode arch=compute_89,code=sm_89 -gencode arch=compute_75,code=sm_75"
nvcc -O2 $GEN -o probe4_launch_cuda probe4_launch_cuda.cu && nvcc -O0 -lineinfo $GEN -o probe6_racy probe6_racy.cu && echo "nvcc OK"
python -m py_compile probe1_*.py probe2_*.py probe3_*.py probe4_*.py probe6_*.py && echo "py_compile OK"
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
el "setup: julia (juliaup) + CUDA.jl"
( timeout 900 bash -c '
  curl -fsSL https://install.julialang.org | sh -s -- --yes >/dev/null 2>&1
  export PATH="$HOME/.juliaup/bin:$PATH"
  julia --version
  julia --project=$HOME/jlenv -e "using Pkg; Pkg.add([\"CUDA\", \"Statistics\"]); Pkg.precompile()" 2>&1 | tail -5
' ) || echo "JULIA SETUP FAILED OR TIMED OUT"
el "setup done"
if [ "$MODE" = gpu ]; then
  el "probes start"
  timeout 1500 bash run_all.sh
  el "probes end"
  echo "=== RAW OUTPUTS ==="
  for f in outputs/*.txt; do echo "@@@FILE $f"; cat "$f"; done
  echo "=== END RAW ==="
fi
el "job end"

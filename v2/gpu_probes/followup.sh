#!/usr/bin/env bash
# Follow-up job (same image): p7 (Triton fp64 literal vs atomic) and p8 (CUDA.jl low-level INT8 WMMA).
cd "$(dirname "$0")"
export DEBIAN_FRONTEND=noninteractive PATH="/usr/local/cuda/bin:$HOME/.juliaup/bin:$PATH"
T0=$(date +%s); el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
apt-get update -qq >/dev/null && apt-get install -y -qq python3-pip python-is-python3 curl ca-certificates >/dev/null 2>&1
el pip
timeout 600 pip install -q --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cu126 2>&1 | grep -v "Running pip as" | tail -2
el p7
echo "### probe7_followup_triton_fp64_literal"; timeout 300 python probe7_followup_triton_fp64_literal.py 2>&1
el julia
( timeout 600 bash -c '
  curl -fsSL https://install.julialang.org | sh -s -- --yes >/dev/null 2>&1
  export PATH="$HOME/.juliaup/bin:$PATH"
  julia --project=$HOME/jlenv -e "using Pkg; Pkg.add(\"CUDA\"); Pkg.precompile()" 2>&1 | tail -2
  echo "### probe8_followup_julia_wmma_int8_lowlevel"
  julia --project=$HOME/jlenv probe8_followup_julia_wmma_int8_lowlevel.jl 2>&1
' ) || echo "JULIA PART FAILED OR TIMED OUT"
el "job end"

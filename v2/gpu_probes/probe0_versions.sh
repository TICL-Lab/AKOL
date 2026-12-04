#!/usr/bin/env bash
# Record toolchain versions.
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv 2>&1
nvidia-smi 2>&1 | grep -i "CUDA Version"
which nvcc && nvcc --version | tail -2
which compute-sanitizer && compute-sanitizer --version | tail -1
python -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('triton', triton.__version__)" 2>&1
python --version
export PATH="$HOME/.juliaup/bin:$PATH"
which julia && julia --version
which julia && julia --project=$HOME/jlenv -e 'using Pkg; Pkg.status(); using CUDA; CUDA.versioninfo()' 2>&1 | head -40

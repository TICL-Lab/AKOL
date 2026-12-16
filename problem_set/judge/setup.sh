#!/usr/bin/env bash
# Install the toolchains the adapted tracks need into /opt/akol. Linux with CUDA 12+, inside the judge's environment.
# Also creates this machine's secret seeds, once. Sessions also need bubblewrap: apt install bubblewrap.
#   setup.sh [warp] [julia] [kokkos] [cubecl] [rust_cuda]      default: all
# rust_cuda also needs LLVM 7 (set LLVM_CONFIG); rust-cuda's own container images include it. CubeCL's build
# fetches its own LLVM, so the first build needs a network.
# Versions are pinned. CubeCL's Cargo.lock is committed. The rust_cuda lock and the Julia manifest are made on
# the first run: commit them before a study starts.
set -euo pipefail
H=/opt/akol; here=$(cd "$(dirname "$0")" && pwd); W=${AKOL_WORK:-/var/akol}; mkdir -p $H/{builds,vendor,warm} $W
want=" ${*:-warp julia kokkos cubecl rust_cuda} "; has() { [[ $want == *" $1 "* ]]; }
pip_() { if command -v uv >/dev/null; then uv pip install "$@"; else python3 -m pip install "$@"; fi; }
export CARGO_HOME=$H/cargo RUSTUP_HOME=$H/rustup PATH=$H/cargo/bin:$PATH

# The judge refuses to record grades with the public seeds. The file is ignored by git: keep it secret and back it up.
python3 - "$here/../../third_party/HPCAgent-Bench/hpcagent_bench/harness/hidden_tests/secret_seeds.json" <<'PY'
import json, os, secrets, sys
if not os.path.exists(sys.argv[1]):
    with open(os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump({k: secrets.randbelow(2**31 - 10) + 10 for k in ("first", "second", "harden")}, f)
PY
pip_ hpcagent-agent==1.1.7   # the judge asks for this version or later; we fix it
if has warp; then pip_ warp-lang==1.20.1; fi
if has julia; then
  pip_ juliacall==0.9.37
  V=1.11.7; curl -fsSL https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-$V-linux-x86_64.tar.gz | tar xz -C $H && ln -sfn julia-$V $H/julia
  JULIA_DEPOT_PATH=$H/julia-depot $H/julia/bin/julia --project=$H/julia-project -e 'using Pkg
    Pkg.add([PackageSpec(name="CUDA", version="5"), PackageSpec(name="KernelAbstractions", version="0.9"), PackageSpec(name="PythonCall", version="0.9.37")])
    using CUDA; CUDA.precompile_runtime(); Pkg.precompile()'
fi
if has kokkos; then
  git clone -q --depth 1 -b 5.3.1 https://github.com/kokkos/kokkos $H/vendor/kokkos
  cmake -S $H/vendor/kokkos -B $H/vendor/kokkos/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ARCH_HOPPER90=ON -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_COMPILER=$H/vendor/kokkos/bin/nvcc_wrapper -DCMAKE_INSTALL_PREFIX=$H/kokkos
  cmake --build $H/vendor/kokkos/build -j --target install
fi
if has cubecl || has rust_cuda; then
  command -v $H/cargo/bin/cargo >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain stable
fi
if has cubecl; then
  C=cubecl-cuda-0.11.4; curl -fsSL -o $H/vendor/$C.crate https://static.crates.io/crates/cubecl-cuda/$C.crate
  echo "1d55b98f35f8e9fe6ec8a9b870100fb841a995b866ea3ca1a750d05c96fafc06  $H/vendor/$C.crate" | sha256sum -c -
  rm -rf "$H/vendor/$C"; tar xzf $H/vendor/$C.crate -C $H/vendor; patch -p1 -d $H/vendor/$C < "$here/templates/cubecl-cuda.patch"
fi
# First build online, with the gemm starter, so that later builds are offline and quick.
for t in cubecl rust_cuda; do has $t || continue
  [[ $t == cubecl ]] && t=rust_cubecl
  python3 - "$here" $t <<'PY'
import sys
sys.path.insert(0, sys.argv[1]); import wrap
track = sys.argv[2]; work = wrap.WORK / track
wrap.stage(track, wrap.plan(track, "gemm", (wrap.HERE.parent / "gemm" / track / "candidate.rs").read_text(), work)[0], work)
PY
  (cd $W/$t && CARGO_TARGET_DIR=$W/$t/target cargo build --release && cp Cargo.lock "$here/templates/$t/")
  rm -rf "$H/warm/$t"; cp -a "$W/$t" "$H/warm/$t"   # every session starts from this copy, never from an earlier solution
done

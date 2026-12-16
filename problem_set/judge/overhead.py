#!/usr/bin/env python3
"""Measure what each track pays per call before any useful work, so that short kernels can be read fairly.

  overhead.py [--tracks a,b]      needs the GPU machine, after setup.sh

It calls the `jacobi_2d` starting version on an 8 x 8 grid: with 0 steps (the call alone) and with 1 step (two tiny
kernels). Times are medians of 200 calls after 20 warmup calls, taken with GPU events as in the judge."""

import argparse
import statistics
import subprocess
import tempfile
from pathlib import Path

import wrap


def function(track, folder):
    """The starting version as the Python function the judge would call."""
    kernel = wrap.abi("jacobi_2d")
    name = {"cpp_cuda": "candidate.cu", "cpp_kokkos": "candidate.cpp", "julia_cuda": "candidate.jl"}
    name |= {"julia_ka": "candidate.jl", "rust_cuda": "candidate.rs", "rust_cubecl": "candidate.rs"}
    file = wrap.HERE.parent / "jacobi_2d" / track / name.get(track, "candidate.py")
    if (
        track == "cpp_cuda"
    ):  # the judge builds this track itself, so build it here the same way as the others
        library = Path(folder) / "lib.so"
        command = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-arch=sm_90",
            "-fPIC",
            "-shared",
            str(file),
            "-o",
            str(library),
        ]
        subprocess.run(command, check=True)
        source = wrap.wrap_library(
            kernel, library, wrap.hashlib.sha256(library.read_bytes()).hexdigest()
        )
    else:
        _, source, log = wrap.deliver(track, "jacobi_2d", file.read_text())
        if source is None:
            raise RuntimeError(f"{track} did not build:\n{log}")
    module = {"__name__": "candidate"}
    if track.startswith("python"):  # Warp must be loaded from a file
        import importlib.util

        spec = importlib.util.spec_from_file_location("candidate", file)
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return getattr(loaded, kernel["pyname"])
    exec(source, module)
    return module[kernel["pyname"]]


def measure(call, steps):
    import cupy

    a, b = cupy.ones((8, 8)), cupy.ones((8, 8))
    times = []
    for i in range(220):
        start, stop = cupy.cuda.Event(), cupy.cuda.Event()
        start.record()
        call(steps, a, b)
        stop.record()
        stop.synchronize()
        if i >= 20:
            times.append(cupy.cuda.get_elapsed_time(start, stop) * 1000)
    return statistics.median(times)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tracks", default=",".join(sorted(wrap.TRACKS)))
    print("| Track | Call alone (us) | With two tiny kernels (us) |\n|---|---|---|", flush=True)
    for track in ap.parse_args().tracks.split(","):
        with tempfile.TemporaryDirectory() as folder:
            try:
                call = function(track, folder)
                print(
                    f"| `{track}` | {measure(call, 0):.1f} | {measure(call, 1):.1f} |", flush=True
                )
            except Exception as e:  # one broken track must not hide the others
                print(f"| `{track}` | failed: {str(e).splitlines()[0][:120]} | |", flush=True)

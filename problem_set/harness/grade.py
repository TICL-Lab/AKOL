#!/usr/bin/env python3
"""Start the judge, send it code, and grade many files in one batch.

  grade.py starters [--tracks a,b] [--kernels a,b] [--out folder]    all starting versions: the first thing to run
  grade.py session <session folder>                                  every version an agent saved

Both use `submit`, the full protocol. They can be stopped and started again: files already graded are skipped."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROBLEMS = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROBLEMS), str(PROBLEMS / "judge")]
import wrap  # noqa: E402

KERNELS = sorted(wrap.LENGTHS)
TRACKS = sorted(wrap.TRACKS)
EXTENSION = dict(cpp_cuda="cu", cpp_kokkos="cpp", julia_cuda="jl", julia_ka="jl")
EXTENSION |= dict(python_triton="py", python_warp="py", rust_cuda="rs", rust_cubecl="rs")
FRONT_PORT, JUDGE_PORT = 8801, 8700
RUNS = pathlib.Path(os.environ.get("AKOL_RUNS", wrap.WORK / "runs"))
SERVE = ["bash", str(PROBLEMS / "judge" / "serve.sh")]


@contextlib.contextmanager
def machine_lock():
    """One session or grading batch per machine, so nothing else uses the GPU, the ports or the build folders."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # so that `finally` blocks run
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / ".lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another session or grading batch is running here") from None
        yield


def refuse_old_judge():
    """A judge left over from a killed run would answer in place of the new one, with the wrong track and folder."""
    for port in (FRONT_PORT, JUDGE_PORT):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"port {port} is in use: stop the old judge first")


def clean_build_folders(track):
    """Remove what earlier sessions built. Rust starts again from the warm copy that setup.sh made."""
    shutil.rmtree(wrap.HOME / "builds", ignore_errors=True)
    shutil.rmtree(wrap.WORK / track, ignore_errors=True)
    if (warm := wrap.HOME / "warm" / track).is_dir():
        wrap.WORK.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-a", str(warm), str(wrap.WORK / track)], check=True)


@contextlib.contextmanager
def judge(track, agent_dir, log, full=False, mount=""):
    """The copied judge and our front end, running for the length of a `with` block. `full` returns whole grades."""
    log.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        AKOL_PORT=str(FRONT_PORT),
        AKOL_JUDGE_PORT=str(JUDGE_PORT),
        AKOL_AGENT_MOUNT=mount,
    )
    env["AKOL_HIDE"] = str(RUNS)
    refuse_old_judge()
    if full:
        env["HPCAGENT_BENCH_SERVICE_SUBMIT_FEEDBACK"] = "full"
    with open(log / "judge.log", "a") as out:
        command = [*SERVE, track, str(agent_dir), str(log)]
        process = subprocess.Popen(command, stdout=out, stderr=out, env=env, start_new_session=True)
        try:
            for _ in range(900):
                if process.poll() is not None:
                    raise RuntimeError(f"the judge stopped; see {log / 'judge.log'}")
                with contextlib.suppress(OSError):
                    url = f"http://127.0.0.1:{FRONT_PORT}/health"
                    with urllib.request.urlopen(url, timeout=10) as r:
                        if r.status == 200:
                            break
                time.sleep(1)
            else:
                raise RuntimeError(
                    f"the judge did not answer in 15 minutes; see {log / 'judge.log'}"
                )
            yield
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def submit(track, kernel, path, episode):
    body = dict(
        kernel=kernel, language=track, rank=0, episode_id=episode, build=[], source_file=str(path)
    )
    url = f"http://127.0.0.1:{FRONT_PORT}/submit"
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=7200) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return dict(
            correct=False,
            refused=e.code < 500,
            fault=e.code >= 500,
            detail=e.read().decode(errors="replace"),
        )


def summary(answer):
    """The numbers we keep from a full grade. `score` is the benchmark's task score: the geometric mean over the timed
    inputs of the credited speedups, or 1 when the answer is wrong.

    The judge's last checks run after timing. An answer they reject still says `correct`, but is recorded as an
    attempt and not as a submission, so both are needed."""
    recorded = answer.get("recorded") or {}
    correct = answer.get("correct") is True and recorded.get("table") == "submission"
    cells = [
        c
        for c in answer.get("cells") or []
        if c.get("timed") and c.get("graded") and c.get("correct")
    ]
    score = 1.0
    if correct and cells:
        score = math.exp(sum(math.log(c["ratio"]) for c in cells) / len(cells))
    inputs = [
        dict(
            sizes=json.loads(c["shape"]),
            ns=c["native_ns"],
            baseline_ns=c["baseline_ns"],
            stopped=bool(
                c.get("stopped")
            ),  # cut off as too slow: ns is then the limit, not the time
        )
        for c in cells
    ]
    return dict(
        correct=correct,
        score=score,
        inputs=inputs,
        fault=any(answer.get(k) for k in ("harness_fault", "fault", "judge_fault"))
        or bool(recorded.get("error") or recorded.get("judge_fault")),
        suspect=recorded.get("detail") == "suspect" or any(c.get("suspect") for c in cells),
        detail=str(answer.get("detail") or recorded.get("detail") or answer.get("build_log") or "")[
            :500
        ],
    )


def grade_files(track, kernel_files, folder, label):
    """Grade [(name, kernel, path)] into folder/<name>.json. Judge faults are not kept, so a second run retries them."""
    todo = [x for x in kernel_files if not (folder / f"{x[0]}.json").exists()]
    if not todo:
        return
    source = folder / "source"
    source.mkdir(parents=True, exist_ok=True)
    clean_build_folders(track)
    with judge(track, source, folder / "log", full=True):
        for name, kernel, path in todo:
            copy = source / f"{name}.{EXTENSION[track]}"
            shutil.copyfile(path, copy)
            answer = submit(track, kernel, copy, f"{label}-{name}")
            result = dict(name=name, kernel=kernel, track=track, **summary(answer))
            if not result["fault"]:
                (folder / f"{name}.json").write_text(
                    json.dumps(dict(result, answer=answer), indent=1)
                )
            state = (
                "judge fault"
                if result["fault"]
                else f"score {result['score']:.3g}"
                if result["correct"]
                else "wrong"
            )
            print(
                f"{track} {kernel} {name}: {state} {'' if result['correct'] else result['detail'][:200]}",
                flush=True,
            )


def grade_session(root):
    """Every distinct version of the agent's file."""
    meta = json.loads((root / "session.json").read_text())
    files = {p.stem.split("-")[-1]: p for p in sorted((root / "versions").glob("*-*.*"))}
    jobs = [(sha, meta["kernel"], path) for sha, path in files.items()]
    grade_files(meta["track"], jobs, root / "grades", meta["id"])


def grade_starters(tracks, kernels, out):
    for track in tracks:
        files = [(k, k, PROBLEMS / k / track / f"candidate.{EXTENSION[track]}") for k in kernels]
        try:
            grade_files(track, files, out / track, f"starter-{track}")
        except RuntimeError as e:
            print(f"{track}: {e}")
    rows = ["| Kernel | " + " | ".join(tracks) + " |", "|---" * (len(tracks) + 1) + "|"]
    for k in kernels:
        cells = []
        for track in tracks:
            path = out / track / f"{k}.json"
            r = json.loads(path.read_text()) if path.exists() else None
            cells.append(
                "not graded" if r is None else f"{r['score']:.3g}x" if r["correct"] else "WRONG"
            )
        rows.append(f"| `{k}` | " + " | ".join(cells) + " |")
    text = (
        "Score of each starting version against the judge's CPU baseline.\n\n"
        + "\n".join(rows)
        + "\n"
    )
    (out / "README.md").write_text(text)
    print("\n" + text)


def sha(data):
    return hashlib.sha256(data).hexdigest()[:16]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["starters", "session"])
    ap.add_argument("folder", nargs="?", type=pathlib.Path)
    ap.add_argument("--tracks", default=",".join(TRACKS))
    ap.add_argument("--kernels", default=",".join(["gemm", *(k for k in KERNELS if k != "gemm")]))
    ap.add_argument("--out", type=pathlib.Path, default=wrap.WORK / "starters")
    a = ap.parse_args()
    with machine_lock():
        if a.what == "session":
            grade_session(a.folder.resolve())
        else:
            a.out.mkdir(parents=True, exist_ok=True)
            grade_starters(a.tracks.split(","), a.kernels.split(","), a.out.resolve())

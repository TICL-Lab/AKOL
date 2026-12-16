#!/usr/bin/env python3
"""Run agent sessions.

  session.py check  --agent claude                                test the box on this machine; starts no agent
  session.py run    --kernel gemm --track cpp_cuda --agent claude --model <model>
  session.py resume <session folder>                              continue after an outage
  session.py grid   --agent claude --model <model> --kernels a,b --tracks a,b --runs 3 [--go]

One session: clean the build folders, start the judge, put the agent in its box with the prompt, save every version of
its file, and stop when the agent stops. Then run grade.py and report.py on the folder. Only one session runs at a time.

The API key is read from the variable the agent expects (ANTHROPIC_API_KEY, CODEX_API_KEY, GEMINI_API_KEY)."""

import argparse
import contextlib
import glob
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid

import grade
import isolate
import wrap
from agents import AGENTS, program_paths

NO_LIMIT = "- There is no limit on turns, time, cost, `score` calls or `submit` calls. You decide when the work is done."
CAP = "- You have {} minutes in total. After that the session is stopped. Turns, `score` and `submit` calls are not limited."
RESUME = "The session was interrupted by a service problem, not by you. Continue the task from where you stopped."
PROJECTS = {"cpp_kokkos": "kokkos", "rust_cuda": "rust_cuda", "rust_cubecl": "rust_cubecl"}


def save(path, data):
    path.write_text(json.dumps(data, indent=1) + "\n")


def output_of(*command):
    with contextlib.suppress(OSError):
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
        return done.stdout.strip() if done.returncode == 0 else ""
    return ""


# ------------------------------------------------------------------------------------------------ the agent's folder
def prepare(root, kernel, track, agent, cap):
    """work/ is all the agent gets: its one file and, where the judge compiles a project, that project."""
    work, home = root / "work", root / "home"
    home.mkdir(parents=True)
    name = f"candidate.{grade.EXTENSION[track]}"
    starter = grade.PROBLEMS / kernel / track / name
    candidate = work / "problem_set" / kernel / track / name
    candidate.parent.mkdir(parents=True)
    shutil.copyfile(starter, candidate)
    if track in PROJECTS:
        warm = wrap.HOME / "warm" / track
        shutil.copytree(wrap.HERE / "templates" / PROJECTS[track], work / "build")
        if (
            warm.is_dir()
        ):  # dependencies already compiled, so that the agent's first build is quick and offline
            subprocess.run(["cp", "-a", f"{warm}/.", str(work / "build")], check=True)
        for path, text in wrap.plan(track, kernel, starter.read_text(), work / "build")[0].items():
            (work / "build" / path).parent.mkdir(parents=True, exist_ok=True)
            (work / "build" / path).write_text(text)
    for path, content in agent.files.items():
        (home / path).parent.mkdir(parents=True, exist_ok=True)
        save(home / path, content)
    prompt = (
        grade.PROBLEMS.parent / "prompts" / "problem_set" / kernel / f"{track}.md"
    ).read_text()
    if cap:
        assert NO_LIMIT in prompt, "the prompt's limit line has changed"
        prompt = prompt.replace(NO_LIMIT, CAP.format(cap))
    (root / "prompt.md").write_text(prompt)
    return candidate


def environment(agent, track, episode):
    """Everything the agent's process sees. Nothing is inherited from the harness."""
    home = wrap.HOME
    tools = [
        home / "cargo/bin",
        home / "julia/bin",
        pathlib.Path(sys.executable).parent,
        "/usr/local/cuda/bin",
    ]
    cuda = os.environ.get("CUDA_HOME")
    path = ":".join(
        str(p)
        for p in [*([f"{cuda}/bin"] if cuda else []), *tools, "/usr/local/bin", "/usr/bin", "/bin"]
    )
    env = dict(
        PATH=path, LANG="C.UTF-8", TERM="dumb", JUDGE_URL=f"http://127.0.0.1:{isolate.JUDGE_PORT}"
    )
    env |= dict(
        LANGUAGE=track, EPISODE_ID=episode, CARGO_HOME=f"{home}/cargo", RUSTUP_HOME=f"{home}/rustup"
    )
    env |= dict(
        CARGO_NET_OFFLINE="true", JULIA_PROJECT=f"{home}/julia-project", JULIA_PKG_OFFLINE="true"
    )
    env["JULIA_DEPOT_PATH"] = f"{isolate.HOME}/.julia:{home}/julia-depot"
    for name in ("CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "LLVM_CONFIG", agent.key):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return {**env, **agent.env}


def visible(program_folders):
    """Read-only folders inside the box, and the parts of them to hide."""
    folders = [wrap.HOME, pathlib.Path(sys.prefix), pathlib.Path(sys.base_prefix), *program_folders]
    folders += [pathlib.Path(p) for p in (os.environ.get("CUDA_HOME"), "/usr/local/cuda") if p]
    folders += [pathlib.Path(p) for p in os.environ.get("AKOL_AGENT_PATHS", "").split(":") if p]
    folders = [p for f in folders if f.exists() for p in dict.fromkeys((f, f.resolve()))]
    repo = grade.PROBLEMS.parent
    for f in folders:  # a wrong setting here would show the agent the techniques and solutions
        if f == repo or f in repo.parents or f in grade.RUNS.parents or f == grade.RUNS:
            raise SystemExit(
                f"{f} contains the repository or other sessions and cannot be shown to an agent"
            )
    hide = [p / name for p in {wrap.HOME, wrap.HOME.resolve()} for name in ("builds", "warm")]
    for package in (
        "hpcagent_agent",
        "hpcagent_bench",
    ):  # the judge, and its agent package's prompts and hints
        if (spec := importlib.util.find_spec(package)) and spec.submodule_search_locations:
            hide += [pathlib.Path(p) for p in spec.submodule_search_locations]
    for pattern in ("/usr/local/cuda*/nsight-*", "/usr/lib/linux-tools*", "/opt/nvidia/nsight-*"):
        hide += map(
            pathlib.Path, glob.glob(pattern)
        )  # the profilers themselves; isolate.py hides the commands
    if cuda := os.environ.get("CUDA_HOME"):
        hide += pathlib.Path(cuda).glob("nsight-*")
    hide = [p for p in hide if p.is_dir() and not p.is_symlink()]
    hide = [
        p for p in hide if any(f == p or f in p.parents for f in (*folders, pathlib.Path("/usr")))
    ]
    return folders, hide


# ------------------------------------------------------------------------------------------------ records
class Versions(threading.Thread):
    """Saves a copy of the agent's file each time its content changes. The agent is not told."""

    def __init__(self, root, candidate, every=0.1):
        super().__init__(daemon=True)
        self.folder, self.candidate, self.every = root / "versions", candidate, every
        self.folder.mkdir(exist_ok=True)
        self.index = root / "versions.jsonl"
        self.last = None
        if self.index.exists():
            self.last = json.loads(self.index.read_text().splitlines()[-1])["sha"]
        self.done = threading.Event()
        self.seen = None

    def look(self):
        try:
            now = os.lstat(self.candidate)
        except OSError:
            return
        if (now.st_mtime_ns, now.st_ino, now.st_size) == self.seen:
            return
        self.seen = (now.st_mtime_ns, now.st_ino, now.st_size)
        try:  # O_NOFOLLOW and the type check: the agent could put a link or a pipe here
            f = os.open(self.candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return
        with open(f, "rb") as source:
            if not stat.S_ISREG(os.fstat(f).st_mode):
                return
            data = source.read(4_000_000)
        sha = grade.sha(data)
        if data and sha != self.last:
            self.last = sha
            self.keep(sha, data, time.time())

    def keep(self, sha, data, t):
        with open(self.index, "a+") as log:
            log.seek(0)
            number = len(log.readlines())
            (self.folder / f"{number:04d}-{sha}{self.candidate.suffix}").write_bytes(data)
            log.write(json.dumps(dict(number=number, t=t, sha=sha)) + "\n")

    def run(self):
        while not self.done.wait(self.every):
            self.look()

    def stop(self):
        self.done.set()
        self.join()
        self.look()

    def add_judged(self, log):
        """Add anything the judge was sent that is not among the saved versions, such as a copy under another name."""
        have = {json.loads(x)["sha"] for x in self.index.read_text().splitlines()}
        path = log / "requests.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)
            full = r.get("source_sha256", "")
            if full and full[:16] not in have:
                have.add(full[:16])
                self.keep(full[:16], (log / "sources" / full).read_bytes(), r["start"])


def record_stream(pipe, path, part):
    """Store each line the agent prints with its arrival time."""
    with open(path, "a") as out:
        for line in pipe:
            t = time.time()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                event = dict(type="not_json", text=line.decode(errors="replace").rstrip())
            if isinstance(event, dict):
                out.write(json.dumps(dict(t=t, part=part, event=event)) + "\n")
                out.flush()


def stop_group(process):
    """End the box at once, and with it everything inside. The records up to that moment are complete."""
    for how, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, how)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(wait)
            return


# ------------------------------------------------------------------------------------------------ one session
def start_agent(command, env, root, agent, hosts, errors):
    """In the box. The test replaces this function, since the box needs Linux."""
    program, folders = program_paths(agent.program)
    show, hide = visible(folders)
    command = [str(program), *command[1:]]
    return isolate.start(
        command,
        env,
        root,
        grade.FRONT_PORT,
        hosts,
        show,
        hide,
        stdout=subprocess.PIPE,
        stderr=errors,
    )


def play(root, meta, prompt, resume):
    """One uninterrupted part of a session."""
    agent = AGENTS[meta["agent"]]
    candidate = root / meta["candidate"]
    part = len(meta["parts"])
    grade.clean_build_folders(meta["track"])
    command = agent.command(meta["model"], meta["effort"], prompt, meta["conversation"], resume)
    env = environment(agent, meta["track"], meta["id"])
    with grade.judge(meta["track"], root / "work", root / "log", mount=isolate.MOUNT):
        versions = Versions(root, candidate)
        versions.look()
        versions.start()
        with open(root / "stderr.log", "a") as errors:
            begin = time.time()
            process, sockets = start_agent(command, env, root, agent, meta["hosts"], errors)
            reader = threading.Thread(
                target=record_stream,
                args=(process.stdout, root / "stream.jsonl", part),
                daemon=True,
            )
            reader.start()
            spent = sum(p["end"] - p["start"] for p in meta["parts"])
            limit = meta["cap_minutes"] and max(1, meta["cap_minutes"] * 60 - spent)
            ended = "agent stopped"
            try:
                process.wait(limit or None)
            except subprocess.TimeoutExpired:
                ended = "time cap"
                stop_group(process)
            except KeyboardInterrupt:
                ended = "stopped by hand"
                stop_group(process)
            end = time.time()
            reader.join(30)
            for s in sockets:
                s.close()
        versions.stop()
    versions.add_judged(root / "log")
    if ended == "agent stopped" and process.returncode:
        ended = f"error, exit code {process.returncode}"
    meta["parts"].append(dict(start=begin, end=end, ended=ended))
    found = agent.conversation(
        [json.loads(x) for x in (root / "stream.jsonl").read_text().splitlines()]
    )
    meta["conversation"] = found or meta["conversation"]
    save(root / "session.json", meta)
    print(f"{meta['id']}: {ended} after {(end - begin) / 60:.1f} min", flush=True)
    return ended


def run(kernel, track, agent_name, model, effort="", number=1, cap=0, hosts=()):
    agent = AGENTS[agent_name]
    if agent.key and not os.environ.get(agent.key):
        raise SystemExit(f"set {agent.key} first")
    label = model.replace("/", "_")
    root = (
        grade.RUNS / f"{kernel}-{track}-{agent_name}-{label}-{f'cap{cap}-' if cap else ''}{number}"
    )
    if root.exists():
        raise SystemExit(f"{root} exists; sessions are never overwritten")
    root.mkdir(parents=True)
    candidate = prepare(root, kernel, track, agent, cap)
    prompt = (root / "prompt.md").read_text()
    meta = dict(
        id=f"s{uuid.uuid4().hex[:10]}", kernel=kernel, track=track, agent=agent_name, model=model
    )
    meta |= dict(
        effort=effort or agent.effort,
        number=number,
        cap_minutes=cap,
        hosts=list(hosts) or agent.hosts,
    )
    meta |= dict(
        candidate=str(candidate.relative_to(root)), conversation=str(uuid.uuid4()), parts=[]
    )
    meta["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    meta["repository"] = output_of("git", "-C", str(grade.PROBLEMS), "rev-parse", "HEAD")
    meta["agent_version"] = output_of(agent.program, "--version")
    meta["gpu"] = output_of(
        "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
    )
    save(root / "session.json", meta)
    play(root, meta, prompt, resume=False)
    return root


def resume(root):
    meta = json.loads((root / "session.json").read_text())
    if not meta["parts"]:
        raise SystemExit("this session never started; delete its folder and run it again")
    play(root, meta, RESUME, resume=True)


# ------------------------------------------------------------------------------------------------ checks
PROBE = r"""
import importlib.util, os, pathlib, shutil, socket, subprocess, sys
repo, builds, judge_port, host = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def opens(address, port):
    try: socket.create_connection((address, port), 10).close(); return True
    except OSError: return False
def listed(path):
    try: return bool(os.listdir(path))
    except OSError: return False
def writes(path):
    try: pathlib.Path(path, "akol-probe").write_text("x"); return True
    except OSError: return False
checks = [
    ("reaches our front end", opens("127.0.0.1", 8800)),
    ("cannot reach the judge behind it", not opens("127.0.0.1", judge_port)),
    ("cannot reach the internet", not opens("1.1.1.1", 443) and not opens("example.com", 443)),
    ("cannot see the repository", not listed(repo)),
    ("cannot see earlier builds", not listed(builds)),
    ("cannot load the judge", not any(listed(p) for s in (importlib.util.find_spec("hpcagent_agent"), importlib.util.find_spec("hpcagent_bench")) if s for p in s.submodule_search_locations or [])),
    ("can write in its own folder", writes("/work")),
    ("cannot write elsewhere", not writes("/usr") and not writes("/etc")),
    ("sees only its own processes", sum(p.isdigit() for p in os.listdir("/proc")) < 10),
    ("has no profiler", not any(shutil.which(p) and os.path.getsize(shutil.which(p)) for p in ("nsys", "ncu", "nvprof", "perf"))),
    ("sees the GPU", shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0),
]
if host: checks.append((f"reaches the model service ({host})", opens(host, int(sys.argv[5]))))
for name, good in checks: print("ok  " if good else "FAIL", name)
sys.exit(not all(good for _, good in checks))
"""


def check(agent_name, hosts=()):
    """Start the box with a small test program instead of an agent. Uses a plain listener in place of the judge."""
    import socket
    import tempfile

    agent = AGENTS[agent_name]
    hosts = list(hosts) or agent.hosts
    if not shutil.which("bwrap"):
        raise SystemExit("install bubblewrap (the `bwrap` command) first")
    _, folders = program_paths(agent.program)
    show, hide = visible(folders)
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as front, socket.socket() as behind:
        root = pathlib.Path(tmp)
        for name in ("work", "home"):
            (root / name).mkdir()
        for s in (front, behind):
            s.bind(("127.0.0.1", 0))
            s.listen()
        target = [hosts[0][0], str(hosts[0][1])] if hosts else ["", "0"]
        arguments = [
            str(grade.PROBLEMS),
            str(wrap.HOME / "builds"),
            str(behind.getsockname()[1]),
            *target,
        ]
        command = [sys.executable, "-c", PROBE, *arguments]
        env = environment(agent, "cpp_cuda", "check")
        env.pop(agent.key, None)
        process, sockets = isolate.start(
            command, env, root, front.getsockname()[1], hosts, show, hide
        )
        code = process.wait(120)
        for s in sockets:
            s.close()
    print(
        "the box works" if code == 0 else "the box does NOT hold: do not run agents on this machine"
    )
    return code


def grid(a):
    """Every kernel and track, in a random but repeatable order, so that time of day does not favour a track."""
    cells = [
        (k, t, n)
        for n in range(1, a.runs + 1)
        for k in a.kernels.split(",")
        for t in a.tracks.split(",")
    ]
    random.Random(a.order_seed).shuffle(cells)
    print(f"{len(cells)} sessions" + ("" if a.go else "; add --go to run them"))
    for k, t, n in cells:
        print(f"  {k} {t} run {n}", flush=True)
        if a.go:
            try:
                run(k, t, a.agent, a.model, a.effort, n, a.cap_minutes, a.model_host)
            except SystemExit as e:
                if "exists" not in str(e):
                    raise
                print(f"  skipped: {e}")


def host(text):
    name, _, port = text.partition(":")
    return name, int(port or 443)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["check", "run", "resume", "grid"])
    ap.add_argument("folder", nargs="?", type=pathlib.Path)
    ap.add_argument("--agent", choices=sorted(AGENTS), default="claude")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="", help="default: the agent's highest")
    ap.add_argument("--kernel", choices=grade.KERNELS)
    ap.add_argument("--track", choices=grade.TRACKS)
    ap.add_argument("--run", type=int, default=1, help="run number, part of the folder name")
    ap.add_argument(
        "--cap-minutes", type=int, default=0, help="for the capped arm; also stated in the prompt"
    )
    ap.add_argument(
        "--model-host",
        type=host,
        action="append",
        default=[],
        help="name:port, for open-weight models",
    )
    ap.add_argument(
        "--kernels", default="jacobi_2d,deriche,spgemm_hash", help="grid only; default: the pilot"
    )
    ap.add_argument("--tracks", default=",".join(grade.TRACKS))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--order-seed", type=int, default=1)
    ap.add_argument("--go", action="store_true", help="grid only prints its plan without this")
    a = ap.parse_args()
    if a.what == "check":
        sys.exit(check(a.agent, a.model_host))
    if a.what in ("run", "grid") and not a.model:
        ap.error("--model is needed")
    with grade.machine_lock():
        if a.what == "resume":
            resume(a.folder.resolve())
        elif a.what == "grid":
            grid(a)
        else:
            if not (a.kernel and a.track):
                ap.error("--kernel and --track are needed")
            run(a.kernel, a.track, a.agent, a.model, a.effort, a.run, a.cap_minutes, a.model_host)

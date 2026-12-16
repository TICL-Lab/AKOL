#!/usr/bin/env python3
"""Test the harness without Linux, a GPU or a model (needs numpy and a C compiler, as judge/test_judge.py does).

A scripted agent works through the real session runner and the real front end. Stand-ins replace three things: the
judge, the box (isolate.py needs Linux: use `session.py check` there) and the model. The stand-in judge reads the speed
from a comment in the source, `// speed N`, so the right answer of every report is known in advance."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FAKE_JUDGE = """
import http.server, json, os, pathlib, re, sqlite3, sys, threading, time
here, track, agent, log = sys.argv[1:5]
sys.path[:0] = [here + "/../judge", here + "/.."]
sys.argv = sys.argv[:1]
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import test_judge
import front
test_judge.use_judge_reader()
db = sqlite3.connect(log + "/grades.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS grades_flat (id INTEGER PRIMARY KEY, label, kind, ts_ms, correct, credited_speedup, suspect)")
class Judge(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self): self.reply({"status": "ok"})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        found = re.search(r"// speed (\\d+)", b["source"]); speed = int(found[1]) if found else 2
        good = "// wrong" not in b["source"]
        kept = good and "// cheat" not in b["source"]   # the real judge answers correct, then refuses to record it
        if self.path == "/submit":
            db.execute("INSERT INTO grades_flat (label, kind, ts_ms, correct, credited_speedup, suspect) VALUES (?,'submit',?,?,?,0)",
                       (b["episode_id"], int(time.time() * 1000), int(good), float(speed) if kept else 0.0)); db.commit()
        if self.path == "/submit" and os.environ.get("HPCAGENT_BENCH_SERVICE_SUBMIT_FEEDBACK") != "full":
            return self.reply({"correct": "yes" if good else "no", "request_id": "r"})
        cell = {"timed": True, "graded": True, "correct": good, "suspect": False, "ratio": float(speed), "baseline_ns": 1e11,
                "native_ns": 1e11 / speed, "shape": json.dumps({"NI": 8813, "NJ": 9548, "NK": 10283})}
        self.reply({"correct": good, "speedup": speed, "cells": [cell, cell], "detail": "", "recorded": {"table": "submission" if kept else "attempts", "detail": "clean" if kept else "source_gate"}})
up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Judge)
threading.Thread(target=up.serve_forever, daemon=True).start()
front.make(track, agent, f"http://127.0.0.1:{up.server_port}", log, int(os.environ["AKOL_PORT"])).serve_forever()
"""

FAKE_AGENT = r"""
import datetime, json, os, pathlib, sys, time, urllib.request
part = sys.argv[1]
home, work = pathlib.Path(os.environ["HOME"]), pathlib.Path.cwd()
file = work / "problem_set/gemm/cpp_cuda/candidate.cu"
def say(**e): print(json.dumps(dict(session_id="conv-1", **e)), flush=True)
count = 0
def call(command, action):
    global count; count += 1; key = f"{part}-{count}"
    say(type="assistant", message={"id": key, "usage": {"output_tokens": 1}, "content": [{"type": "tool_use", "id": key, "name": "Bash", "input": {"command": command}}]})
    result = action()
    say(type="user", message={"content": [{"type": "tool_result", "tool_use_id": key, "content": str(result)}]})
    log = home / ".claude/projects/x/conv-1.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    usage = {"input_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 300, "cache_creation": {"ephemeral_1h_input_tokens": 100}, "output_tokens": 500}
    line = json.dumps({"type": "assistant", "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(), "message": {"id": key, "usage": usage}})
    with open(log, "a") as f: f.write(line + "\n" + line + "\n")   # a message is logged once per content block
def post(route, path=None):
    body = dict(kernel="gemm", language=os.environ["LANGUAGE"], rank=0, episode_id=os.environ["EPISODE_ID"], build=[], source_file=path or "/work/problem_set/gemm/cpp_cuda/candidate.cu")
    return json.loads(urllib.request.urlopen(urllib.request.Request(os.environ["JUDGE_URL"] + route, json.dumps(body).encode(), {"Content-Type": "application/json"})).read())
def other(text): (work / "other.cu").write_text(base + text); return post("/submit", "/work/other.cu")
def edit(text): file.write_text(base + text); time.sleep(0.25)
base = file.read_text().split("// speed")[0]
assert "AKOL_SECRET" not in os.environ
if part == "0":
    # files that must not hang or mislead the steps that read this folder later
    records = home / ".claude/projects/x"; records.mkdir(parents=True, exist_ok=True)
    os.mkfifo(records / "pipe.jsonl"); (records / "link.jsonl").symlink_to("/etc/hosts")
    os.mkfifo(work / "pipe"); (work / "link").symlink_to("/etc/hosts")
    call("nvcc -o t t.cu", lambda: time.sleep(0.5))
    call("edit", lambda: edit("// speed 10\n"))
    call('curl "$JUDGE_URL/score"', lambda: post("/score"))
    call('curl "$JUDGE_URL/submit"', lambda: post("/submit"))
    call("edit", lambda: edit("// speed 900 // wrong\n"))
    call('curl "$JUDGE_URL/submit"', lambda: post("/submit"))
    say(type="system", subtype="api_retry", retry_delay_ms=300); time.sleep(0.3)
    sys.exit(1)   # a service outage
call("edit", lambda: edit("// speed 500 // cheat\n"))
call('curl "$JUDGE_URL/submit"', lambda: post("/submit"))
call("edit", lambda: edit("// speed 95\n"))
call('curl "$JUDGE_URL/submit" # other.cu', lambda: other("// speed 120\n"))
say(type="result", total_cost_usd=0.5)
if part == "cap": time.sleep(60)
"""


def near(a, b, slack):
    assert abs(a - b) <= slack, (a, b)


def test_readers(tmp):
    """Each reader on records in its tool's documented form."""
    from agents import AGENTS

    def read(name, events, home=tmp):
        return AGENTS[name].read(
            [dict(t=100.0 + i, part=0, event=e) for i, e in enumerate(events)], home
        )

    log = tmp / ".codex/sessions/2026/r.jsonl"
    log.parent.mkdir(parents=True)

    def total(i, c, w, o):
        names = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens")
        info = {"total_token_usage": dict(zip(names, (i, c, w, o), strict=True))}
        return json.dumps(
            dict(timestamp="2026-12-16T00:00:00Z", payload=dict(type="token_count", info=info))
        )

    log.write_text(
        "\n".join([total(100, 60, 10, 5), total(100, 60, 10, 5), total(300, 200, 10, 25)])
    )
    item = dict(id="item_1", type="command_execution", command="bash -lc ls", status="in_progress")
    done = dict(item, aggregated_output="a", exit_code=0)
    r = read(
        "codex", [dict(type="item.started", item=item), dict(type="item.completed", item=done)]
    )
    assert r["tools"] == [
        dict(start=100, end=101, name="command_execution", command="bash -lc ls", output="a")
    ]
    assert [(u["input"], u["cache_read"], u["cache_write"], u["output"]) for u in r["usage"]] == [
        (30, 60, 10, 5),
        (60, 140, 0, 20),
    ]

    step = dict(state="DONE", step_type="tool", tool_name="run_command", duration_seconds=3)
    step |= dict(
        tool_info=dict(parameters=dict(CommandLine="ls"), output="a"),
        usage=dict(input_tokens=7, cache_read_tokens=2, output_tokens=1),
    )
    r = read(
        "antigravity",
        [
            dict(event="step_update", step_update=dict(step, state="ACTIVE")),
            dict(event="step_update", step_update=step),
        ],
    )
    assert [(c["start"], c["end"], c["command"]) for c in r["tools"]] == [(98, 101, "ls")] and len(
        r["usage"]
    ) == 1

    state = dict(input=dict(command="ls"), output="a", time=dict(start=100500, end=100900))
    tokens = dict(input=5, output=6, reasoning=1, cache=dict(read=3, write=4))
    r = read(
        "opencode",
        [
            dict(type="tool_use", part=dict(tool="bash", state=state)),
            dict(type="step_finish", part=dict(tokens=tokens)),
        ],
    )
    assert r["tools"][0]["end"] == 100.9 and r["usage"][0]["output"] == 7
    for agent in AGENTS.values():
        for again in (False, True):
            assert "conv" in agent.command("m", "max", "p", "conv", again) or not again
    print("readers: 4 agents ok")


def test_numbers():
    import bounds
    import metrics

    assert metrics.covered([(0, 2), (1, 3), (5, 6), (5, 5.5)]) == 4
    clock = metrics.Clock([dict(start=0, end=10), dict(start=50, end=60)], [dict(t=8, seconds=100)])
    assert (clock(5), clock(9), clock(30), clock(55), clock(60)) == (5, 8, 8, 8, 8)
    call = dict.fromkeys(metrics.TOKENS, 0) | dict(cache_write_1h=0, output=1_000_000)
    assert (
        metrics.cost_of(call | dict(output=0), "<synthetic>") == 0
        and metrics.cost_of(call, "unknown") is None
    )
    near(metrics.cost_of(call | dict(input=200_000), "claude-haiku-5-5"), 5 * (0.02 + 0.5), 1e-9)
    both = [dict(call, model="claude-opus-5-5"), dict(call, model="claude-haiku-5-5"), call]
    near(metrics.total_cost(both, "claude-sonnet-5-5"), 20 + 0.5 + 10, 1e-9)
    assert bounds.share("gemm", [dict(sizes={}, ns=1, stopped=True)]) is None
    labels = {
        "nvcc a.cu": "compile",
        "cargo build && ./t": "compile and run",
        "timeout 9 python3 t.py": "run",
    }
    labels |= {"cat a": "other", 'curl "$JUDGE_URL/score"': "judge", "ls makefile": "other"}
    for command, label in labels.items():
        assert metrics.kind(dict(command=command)) == label, command
    # a real Claude Code session: its token counts and the cost it reported
    real = dict(input=68, cache_read=3443607, cache_write=0, cache_write_1h=161892, output=127403)
    near(metrics.cost_of(real, "claude-sonnet-5-5"), 2.2660947, 1e-6)
    assert metrics.cost_of(real, "no-such-model") is None
    near(bounds.share("trisolv", [dict(sizes=dict(N=23169), ns=0.447e6 * 4)]), 0.25, 0.001)
    print("time, cost and bounds ok")


def test_session(tmp):
    import analyze
    import grade
    import report
    import session
    import wrap

    wrap.HOME, wrap.WORK = tmp / "opt", tmp / "var"
    (wrap.HOME / "warm/cpp_cuda").mkdir(parents=True)

    (tmp / "judge.py").write_text(FAKE_JUDGE)
    (tmp / "agent.py").write_text(FAKE_AGENT)
    grade.SERVE = [sys.executable, str(tmp / "judge.py"), str(HERE)]
    grade.FRONT_PORT = 18801
    session.grade.RUNS = tmp / "runs"
    os.environ.update(ANTHROPIC_API_KEY="not-a-key", AKOL_SECRET="x")
    which = dict(part="0")

    def start_agent(command, env, root, agent, hosts, errors):
        assert (
            command[0] == "claude"
            and "AKOL_SECRET" not in env
            and env["ANTHROPIC_API_KEY"] == "not-a-key"
        )
        env = {
            **env,
            "HOME": str(root / "home"),
            "JUDGE_URL": f"http://127.0.0.1:{grade.FRONT_PORT}",
        }
        run = [sys.executable, str(tmp / "agent.py"), which["part"]]
        return subprocess.Popen(
            run,
            cwd=root / "work",
            env=env,
            stdout=subprocess.PIPE,
            stderr=errors,
            start_new_session=True,
        ), []

    session.start_agent = start_agent
    (wrap.WORK / "cpp_cuda").mkdir(parents=True)
    (wrap.WORK / "cpp_cuda" / "earlier-solution").write_text("x")
    root = session.run("gemm", "cpp_cuda", "claude", "claude-opus-5-5")
    assert not (wrap.WORK / "cpp_cuda" / "earlier-solution").exists()
    given = sorted(
        str(p.relative_to(root / "work"))
        for p in (root / "work").rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    assert given == ["problem_set/gemm/cpp_cuda/candidate.cu"], (
        given
    )  # nothing else reaches the agent
    time.sleep(1.5)  # the outage: must not count as active time
    which["part"] = "1"
    session.resume(root)
    meta = json.loads((root / "session.json").read_text())
    assert (
        meta["parts"][0]["ended"] == "error, exit code 1"
        and meta["parts"][1]["ended"] == "agent stopped"
    )
    assert meta["conversation"] == "conv-1"
    versions = [json.loads(x) for x in (root / "versions.jsonl").read_text().splitlines()]
    assert [v["number"] for v in versions] == [0, 1, 2, 3, 4, 5]

    grade.grade_session(root)
    before = {p: p.stat().st_mtime for p in (root / "grades").glob("*.json")}
    assert len(before) == 6
    grade.grade_session(root)  # nothing left to do
    assert before == {p: p.stat().st_mtime for p in (root / "grades").glob("*.json")}

    r = report.build(root)
    n = r["numbers"]
    assert (
        r["official_score"] == 120 and r["naive_score"] == 2
    )  # the 900x version is wrong and the 500x one is rejected
    assert r["best"]["version"] == 5 and r["ungraded"] == 0
    assert [r["targets"][t] and r["targets"][t]["version"] for t in report.TARGETS] == [
        1,
        5,
        None,
        None,
    ]
    wall = sum(p["end"] - p["start"] for p in meta["parts"])
    near(n["active_seconds"], wall - 0.3, 0.05)
    assert n["tool_split_seconds"]["compile"] >= 0.5 and n["tool_seconds"] < n["active_seconds"]
    assert (n["scores"], n["submits"], n["tool_calls"]) == (1, 4, 10)
    assert n["tokens"] == dict(
        input=100, cache_read=10000, cache_write=2000, cache_write_1h=1000, output=5000
    )
    near(n["cost"], (100 * 4 + 10000 * 0.2 + 2000 * 5 + 1000 * 8 + 5000 * 20) / 1e6, 1e-9)
    assert n["agent_reported_cost"] == 0.5
    near(r["best"]["share"], 0.0509 * 1.2, 0.0005)

    analyze.prepare(root)
    assert not any((root / "analysis/final" / n).exists() for n in ("pipe", "link"))
    steps = (root / "analysis" / "timeline.md").read_text()
    assert steps.count("\n## Step") == 10 and "nvcc -o t t.cu" in steps

    which["part"] = "cap"
    wait = subprocess.Popen.wait  # shorten the one-minute cap to four seconds
    subprocess.Popen.wait = lambda self, timeout=None: wait(self, 4 if timeout == 60 else timeout)
    try:
        root = session.run("gemm", "cpp_cuda", "claude", "claude-opus-5-5", cap=1)
    finally:
        subprocess.Popen.wait = wait
    meta = json.loads((root / "session.json").read_text())
    assert (
        meta["parts"][0]["ended"] == "time cap"
        and "You have 1 minutes" in (root / "prompt.md").read_text()
    )
    report.study(session.grade.RUNS)
    text = (session.grade.RUNS / "STUDY.md").read_text()
    assert (
        "1 uncapped sessions, 1 capped ones" in text
        and "| C++ | explicit | `cpp_cuda` | 1 | 1 | 1 | 120x |" in text
    )
    print("session, outage, grading, report, cap and study ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        folder = pathlib.Path(d).resolve()
        test_readers(folder / "readers")
        test_numbers()
        test_session(folder)

#!/usr/bin/env python3
"""The address an agent talks to. It checks the source, adapts it to the copied judge (wrap.py), forwards it, and logs it.

One process serves one session and one track. Set AKOL_TRACK, AKOL_AGENT_DIR (the agent's folder), AKOL_UPSTREAM (the
copied judge) and AKOL_LOG (a folder the agent cannot read); AKOL_HOST and AKOL_PORT default to 127.0.0.1 and 8800.
AKOL_AGENT_MOUNT is the path under which the agent sees its folder, when that differs (harness/isolate.py).
The agent must be able to reach this address and not the judge's: harness/isolate.py arranges that."""

import hashlib
import http.server
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wrap

from check_source import check

KERNELS = sorted(wrap.LENGTHS)
MOUNT = os.environ.get("AKOL_AGENT_MOUNT", "").rstrip("/")


class Refused(Exception):
    pass


def read_solution(path, root):
    """The judge's own reader: the file must be inside the agent's folder, and links cannot be swapped while reading."""
    from hpcagent_bench.harness.sandbox import read_resolved, resolve_shared

    path = path or ""
    if MOUNT and (path == MOUNT or path.startswith(MOUNT + "/")):
        path = str(root) + path[len(MOUNT) :]
    try:
        return read_resolved(resolve_shared(path, pathlib.Path(root)))
    except (ValueError, OSError) as e:
        # The reason may name folders outside the agent's view, so say only what it can act on.
        raise Refused("source_file must be a regular file inside your folder") from e


class Front(http.server.BaseHTTPRequestHandler):
    lock = threading.Lock()
    cfg = {}

    def log_message(self, *a):
        pass

    def answer(self, code, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def upstream(self, path, body=None):
        h = {
            "Content-Type": "application/json"
        }  # nothing else: the judge trusts some headers from its router
        try:
            with urllib.request.urlopen(
                urllib.request.Request(self.cfg["upstream"] + path, body, h), timeout=7200
            ) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def do_GET(self):
        track = self.cfg["track"]
        path = self.path.partition("?")[0]
        if path == "/health":
            return self.answer(*self.upstream("/health"))
        if path != f"/build/{track}":
            return self.answer(404, {"error": "unknown address"})
        how = wrap.TRACKS[track]
        if how[0] == "cuda":
            return self.answer(*self.upstream("/build/cuda?rank=0"))
        cmd = wrap.plan(track, "gemm", "", wrap.WORK / track)[1] if how[1] == "library" else None
        self.answer(
            200,
            {
                "language": track,
                "commands": [cmd] if cmd else [],
                "note": ""
                if cmd
                else "nothing is built ahead of time; kernels compile during the warmup call",
            },
        )

    def do_POST(self):
        t0 = time.time()
        route = self.path.partition("?")[0]
        track = self.cfg["track"]
        rec = dict(start=t0, route=route, track=track)
        if route not in ("/score", "/submit"):
            return self.answer(404, {"error": "unknown address"})
        try:
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not isinstance(b, dict):
                raise Refused("the request body must be a JSON object")
            if b.get("kernel") not in KERNELS:
                raise Refused("unknown kernel")
            if b.get("language") != track:
                raise Refused(f"this session's language is {track}")
            src = read_solution(b.get("source_file"), self.cfg["agent_dir"])
            sha = hashlib.sha256(src.encode()).hexdigest()
            rec.update(kernel=b["kernel"], episode=b.get("episode_id"), source_sha256=sha)
            (self.cfg["log"] / "sources").mkdir(parents=True, exist_ok=True)
            (self.cfg["log"] / "sources" / sha).write_text(src)
            if why := check(track, src):
                raise Refused("not allowed: " + "; ".join(why))
            with self.lock:
                t1 = time.time()
                language, out, log = wrap.deliver(track, b["kernel"], src)
                rec["build_seconds"] = time.time() - t1
                if out is None:
                    code, ans = (
                        200,
                        json.dumps(
                            {"correct": False, "detail": "build failed", "build_log": log}
                        ).encode(),
                    )
                else:
                    code, ans = self.upstream(
                        route,
                        json.dumps(
                            {
                                "kernel": b["kernel"],
                                "language": language,
                                "rank": b.get("rank", 0),
                                "episode_id": b.get("episode_id"),
                                "build": [],
                                "source": out,
                            }
                        ).encode(),
                    )
        except Refused as e:
            code, ans = 400, json.dumps({"error": str(e)}).encode()
        except (ValueError, TypeError) as e:
            code, ans = 400, json.dumps({"error": f"bad request: {e}"}).encode()
        except Exception as e:
            code, ans = (
                500,
                json.dumps(
                    {"error": f"the judge failed, not your solution: {type(e).__name__}"}
                ).encode(),
            )
            rec["fault"] = repr(e)
        rec.update(seconds=time.time() - t0, status=code, answer=ans.decode(errors="replace"))
        with self.lock, open(self.cfg["log"] / "requests.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.answer(code, ans)


def make(track, agent_dir, upstream, log, port):
    assert track in wrap.TRACKS, track
    pathlib.Path(log).mkdir(parents=True, exist_ok=True)
    return http.server.ThreadingHTTPServer(
        (os.environ.get("AKOL_HOST", "127.0.0.1"), port),
        type(
            "F",
            (Front,),
            {
                "cfg": dict(
                    track=track,
                    agent_dir=agent_dir,
                    upstream=upstream.rstrip("/"),
                    log=pathlib.Path(log),
                ),
                "lock": threading.Lock(),
            },
        ),
    )


if __name__ == "__main__":
    e = os.environ
    make(
        e["AKOL_TRACK"],
        e["AKOL_AGENT_DIR"],
        e["AKOL_UPSTREAM"],
        e["AKOL_LOG"],
        int(e.get("AKOL_PORT", 8800)),
    ).serve_forever()

"""Time, tokens and cost of one session, from its raw records (definitions: DESIGN.md, Sec. 5)."""

import json
import pathlib
import re

from agents import AGENTS, TOKENS

PRICES = json.loads((pathlib.Path(__file__).resolve().parent / "prices.json").read_text())
JUDGE = re.compile(r"JUDGE_URL|127\.0\.0\.1:8800|/(score|submit)\b")
COMPILE = re.compile(
    r"\b(nvcc|nvcc_wrapper|g\+\+|gcc|clang(\+\+)?|rustc|cmake|make|cargo\s+(build|check|rustc))\b"
)
RUN = re.compile(
    r"(^|[;&|\s])(\./\S+|(timeout\s+\S+\s+)?(python3?|julia|cargo\s+(run|test|bench))\b)"
)


def kind(call):
    """Mechanical label for a tool call. One command that both compiles and runs cannot be split, so it says so."""
    text = call["command"]
    if JUDGE.search(text):
        return "judge"
    compiles, runs = bool(COMPILE.search(text)), bool(RUN.search(text))
    return (
        "compile and run"
        if compiles and runs
        else "compile"
        if compiles
        else "run"
        if runs
        else "other"
    )


def covered(intervals):
    """Total length of the union of intervals: parallel tool calls count once."""
    total, reach = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    return total


class Clock:
    """Active time: seconds since the session started, leaving out gaps between its parts and waits after errors."""

    def __init__(self, parts, waits):
        self.parts = parts
        self.waits = [(w["t"], w["t"] + w["seconds"]) for w in waits]

    def __call__(self, t):
        active = sum(max(0.0, min(t, p["end"]) - p["start"]) for p in self.parts)
        clipped = [
            (max(a, p["start"]), min(b, p["end"], t))
            for a, b in self.waits
            for p in self.parts
            if max(a, p["start"]) < min(b, p["end"], t)
        ]
        return active - covered(clipped)


def cost_of(tokens, model):
    """List price in dollars of one call, or None for a model that prices.json does not have."""
    if not any(tokens[k] for k in TOKENS):  # such as Claude Code's own "<synthetic>" messages
        return 0.0
    price = PRICES["models"].get(model)
    if price is None:
        return None
    long = price.get("long_prompt")
    prompt = sum(tokens[k] for k in TOKENS if k != "output")
    times = long["times"] if long and prompt > long["above"] else 1
    return times * sum(tokens[k] * price[k] for k in TOKENS) / 1e6


def total_cost(usage, model):
    costs = [cost_of(u, u.get("model") or model) for u in usage]
    return sum(costs) if costs and None not in costs else None


def load(root):
    """(session.json, records in the common form)"""
    meta = json.loads((root / "session.json").read_text())
    stream = root / "stream.jsonl"
    records = [json.loads(x) for x in stream.read_text().splitlines()] if stream.exists() else []
    return meta, AGENTS[meta["agent"]].read(records, root / "home")


def measure(root):
    meta, data = load(root)
    clock = Clock(meta["parts"], data["waits"])
    last = meta["parts"][-1]["end"]
    active = clock(last)
    calls = []
    for c in data["tools"]:
        stop = next((p["end"] for p in meta["parts"] if p["start"] <= c["start"] <= p["end"]), last)
        calls.append(dict(c, end=min(c["end"] or stop, stop), kind=kind(c)))
    tool = covered([(clock(c["start"]), clock(c["end"])) for c in calls])
    split = {}
    for c in calls:
        split[c["kind"]] = split.get(c["kind"], 0) + c["end"] - c["start"]
    log = root / "log" / "requests.jsonl"
    requests = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    tokens = {k: sum(u[k] for u in data["usage"]) for k in TOKENS}
    known = bool(data["usage"])  # no counts found means unknown, not zero
    return dict(
        active_seconds=active,
        tool_seconds=tool,
        model_seconds=active - tool,
        tool_split_seconds=split,
        judge_build_seconds=sum(r.get("build_seconds", 0) for r in requests),
        tool_calls=len(calls),
        scores=sum(r["route"] == "/score" for r in requests),
        submits=sum(r["route"] == "/submit" for r in requests),
        tokens=tokens if known else None,
        cost=total_cost(data["usage"], meta["model"]),
        agent_reported_cost=reported_cost(root),
    )


def reported_cost(root):
    """The agent's own estimate, as a cross-check. Claude Code prints one at the end of each part, and after a resume it
    includes the earlier parts, so the last one is the total."""
    total = None
    if (root / "stream.jsonl").exists():
        for line in (root / "stream.jsonl").read_text().splitlines():
            event = json.loads(line)["event"]
            if event.get("type") == "result" and event.get("total_cost_usd") is not None:
                total = event["total_cost_usd"]
    return total


def spent_until(t, data, model):
    """(tokens, cost) up to time t."""
    if not data["usage"]:
        return None, None
    usage = [u for u in data["usage"] if u["t"] <= t]
    return sum(u[k] for u in usage for k in TOKENS), total_cost(usage, model) if usage else 0.0

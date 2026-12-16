"""The four native harnesses: how to start each one, and how to read its records.

Each agent runs in its own command-line tool with its own tools and prompts. We change three things only: web tools
are off, user settings are not loaded, and the tool's own permission prompts are off, because isolate.py is the limit.

`read` turns a tool's records into one common form, a dict of lists:
  tools   {start, end, name, command, output}     one per tool call, in seconds since the epoch
  usage   {t, model (if it can differ), input, cache_read, cache_write, cache_write_1h, output}     tokens, one per model call where known
  text    {t, text}     what the agent wrote
  waits   {t, seconds}     time lost to retries after a service error
"""

import dataclasses
import datetime
import json
import os
import pathlib
import shutil

TOKENS = ("input", "cache_read", "cache_write", "cache_write_1h", "output")


@dataclasses.dataclass
class Agent:
    program: str
    hosts: list  # the model service, as (name, port)
    key: str  # environment variable that holds the API key
    effort: str  # highest effort; some models accept less
    command: object  # (model, effort, prompt, conversation or None) -> argument list
    read: object  # (records, home) -> the common form
    conversation: object  # (records) -> id used to resume
    env: dict = dataclasses.field(default_factory=dict)
    files: dict = dataclasses.field(default_factory=dict)  # written into the agent's home
    checked: str = ""  # what the reader was checked against


def seconds(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def empty():
    return dict(tools=[], usage=[], text=[], waits=[])


def flat(content):
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return "" if content is None else str(content)


def own_files(home, folder):
    """The tool's record files. The agent can write here, so links, pipes and folders that lead elsewhere are skipped."""
    for path in sorted((home / folder).glob("**/*.jsonl")):
        if path.is_file() and not path.is_symlink() and home.resolve() in path.resolve().parents:
            yield path


def json_lines(path):
    for line in path.read_text(errors="replace").splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


# ------------------------------------------------------------------------------------------------ Claude Code
def claude_command(model, effort, prompt, conversation, resume):
    out = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--effort",
        effort,
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    out += ["--dangerously-skip-permissions", "--disallowedTools", "WebFetch,WebSearch"]
    out += ["--setting-sources", "", "--strict-mcp-config"]
    return out + (["--resume", conversation] if resume else ["--session-id", conversation])


def claude_read(records, home):
    """Tool times come from the stream. Token counts come from the transcript, because the stream's own per-message
    output counts are placeholders."""
    out, open_calls = empty(), {}
    for r in records:
        e, t = r["event"], r["t"]
        content = (
            (e.get("message") or {}).get("content") if isinstance(e.get("message"), dict) else None
        )
        if e.get("subtype") == "api_retry":
            out["waits"].append(dict(t=t, seconds=e.get("retry_delay_ms", 0) / 1000))
        for c in content if isinstance(content, list) else []:
            if c.get("type") == "text" and e["type"] == "assistant":
                out["text"].append(dict(t=t, text=c["text"]))
            elif c.get("type") == "tool_use":
                given = c.get("input") or {}
                call = dict(
                    start=t,
                    end=None,
                    name=c["name"],
                    command=given.get("command") or json.dumps(given),
                    output="",
                )
                open_calls[c["id"]] = call
                out["tools"].append(call)
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in open_calls:
                open_calls[c["tool_use_id"]].update(end=t, output=flat(c.get("content")))
    calls = {}
    for path in own_files(home, ".claude/projects"):
        for e in json_lines(path):
            if (
                e.get("type") == "assistant"
                and (e.get("message") or {}).get("usage")
                and e.get("timestamp")
            ):
                m = e["message"]
                calls[m.get("id")] = (seconds(e["timestamp"]), m["usage"], m.get("model"))
    for t, u, model in calls.values():
        hour = (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0)
        out["usage"].append(
            dict(
                t=t,
                model=model,  # helpers may run on another model, at another price
                input=u.get("input_tokens", 0),
                cache_read=u.get("cache_read_input_tokens", 0),
                cache_write=u.get("cache_creation_input_tokens", 0) - hour,
                cache_write_1h=hour,
                output=u.get("output_tokens", 0),
            )
        )
    return out


# ------------------------------------------------------------------------------------------------ Codex
def codex_command(model, effort, prompt, conversation, resume):
    out = [
        "codex",
        "exec",
        *(["resume", conversation] if resume else []),
        "--json",
        "--skip-git-repo-check",
    ]
    out += ["--dangerously-bypass-approvals-and-sandbox", "-m", model]
    return out + ["-c", f'model_reasoning_effort="{effort}"', "-c", 'web_search="disabled"', prompt]


def codex_read(records, home):
    """Tool times come from the stream, token counts from the session log, which has one running total per model call.
    Its input count includes the cached part."""
    out, open_calls = empty(), {}
    for r in records:
        e, t = r["event"], r["t"]
        item = e.get("item") or {}
        if item.get("type") == "agent_message" and e["type"] == "item.completed":
            out["text"].append(dict(t=t, text=item.get("text", "")))
        elif item.get("type") in ("command_execution", "file_change", "mcp_tool_call", "tool_call"):
            key = (r["part"], item["id"])
            if key not in open_calls:
                command = item.get("command") or json.dumps(
                    item.get("changes") or item.get("tool") or ""
                )
                open_calls[key] = dict(
                    start=t, end=None, name=item["type"], command=command, output=""
                )
                out["tools"].append(open_calls[key])
            if e["type"] == "item.completed":
                open_calls[key].update(end=t, output=item.get("aggregated_output") or "")
    for path in own_files(home, ".codex/sessions"):
        last = dict.fromkeys(
            ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens"), 0
        )
        for e in json_lines(path):
            p = e.get("payload")
            info = p.get("info") if isinstance(p, dict) and p.get("type") == "token_count" else None
            if not info:
                continue
            total = {k: info["total_token_usage"].get(k, 0) for k in last}
            new = {k: total[k] - last[k] for k in last}
            last = total
            if not any(new.values()):
                continue
            cached, written = new["cached_input_tokens"], new["cache_write_input_tokens"]
            out["usage"].append(
                dict(
                    t=seconds(e["timestamp"]),
                    input=new["input_tokens"] - cached - written,
                    cache_read=cached,
                    cache_write=written,
                    cache_write_1h=0,
                    output=new["output_tokens"],
                )
            )
    return out


# ------------------------------------------------------------------------------------------------ Antigravity
def agy_command(model, effort, prompt, conversation, resume):
    out = [
        "agy",
        "-p",
        prompt,
        "--model",
        model,
        "--effort",
        effort,
        "--output-format",
        "stream-json",
    ]
    return out + [
        "--dangerously-skip-permissions",
        *(["--conversation", conversation] if resume else []),
    ]


def agy_read(records, home):
    """Events carry no time, so arrival times are used. A tool step reports its own duration when it is done."""
    out = empty()
    for r in records:
        step, t = r["event"].get("step_update") or {}, r["t"]
        if step.get("state") != "DONE":
            continue
        if step.get("step_type") == "tool":
            info = step.get("tool_info") or {}
            given = info.get("parameters") or {}
            command = given.get("CommandLine") or json.dumps(given)
            start = t - (step.get("duration_seconds") or 0)
            name = step.get("tool_name") or info.get("name", "")
            out["tools"].append(
                dict(
                    start=start, end=t, name=name, command=command, output=flat(info.get("output"))
                )
            )
        elif step.get("step_type") == "agent_response" and step.get("text_delta"):
            out["text"].append(dict(t=t, text=step["text_delta"]))
        if u := step.get("usage"):
            counts = dict(input=u.get("input_tokens", 0), cache_read=u.get("cache_read_tokens", 0))
            out["usage"].append(
                dict(
                    t=t, cache_write=0, cache_write_1h=0, output=u.get("output_tokens", 0), **counts
                )
            )
    return out


# ------------------------------------------------------------------------------------------------ OpenCode
def opencode_command(model, effort, prompt, conversation, resume):
    out = ["opencode", "run", "--format", "json", "--model", model]
    return out + [*(["--session", conversation] if resume else []), prompt]


def opencode_read(records, home):
    out = empty()
    for r in records:
        e, t = r["event"], r["t"]
        part = e.get("part") or {}
        if e.get("type") == "tool_use":
            state = part.get("state") or {}
            given, time = state.get("input") or {}, state.get("time") or {}
            call = dict(
                start=time.get("start", t * 1000) / 1000, end=time.get("end", t * 1000) / 1000
            )
            command = given.get("command") or json.dumps(given)
            out["tools"].append(
                dict(
                    call,
                    name=part.get("tool", ""),
                    command=command,
                    output=flat(state.get("output")),
                )
            )
        elif e.get("type") == "text":
            out["text"].append(dict(t=t, text=part.get("text", "")))
        elif e.get("type") == "step_finish" and part.get("tokens"):
            u = part["tokens"]
            cache = u.get("cache") or {}
            counts = dict(
                input=u.get("input", 0),
                cache_read=cache.get("read", 0),
                cache_write=cache.get("write", 0),
            )
            out["usage"].append(
                dict(
                    t=t,
                    cache_write_1h=0,
                    output=u.get("output", 0) + u.get("reasoning", 0),
                    **counts,
                )
            )
    return out


def first(*path):
    """A function that finds the first record holding this path of keys, such as ("init", "conversation_id")."""

    def find(records):
        for r in records:
            value = r["event"]
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if value:
                return value
        return None

    return find


AGENTS = {
    "claude": Agent(
        program="claude",
        hosts=[("api.anthropic.com", 443)],
        key="ANTHROPIC_API_KEY",
        effort="max",
        command=claude_command,
        read=claude_read,
        conversation=first("session_id"),
        env={"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
        checked="records of a real session",
    ),
    "codex": Agent(
        program="codex",
        hosts=[("api.openai.com", 443)],
        key="CODEX_API_KEY",
        effort="max",
        command=codex_command,
        read=codex_read,
        conversation=first("thread_id"),
        checked="token log of real sessions; stream format from the source code",
    ),
    "antigravity": Agent(
        program="agy",
        hosts=[("generativelanguage.googleapis.com", 443)],
        key="GEMINI_API_KEY",
        effort="max",
        command=agy_command,
        read=agy_read,
        conversation=first("conversation_id"),
        env={"AGY_CLI_DISABLE_AUTO_UPDATE": "true"},
        files={
            ".gemini/antigravity-cli/settings.json": {
                "modelProvider": "gemini",
                "permissions": {"deny": ["read_url(*)", "execute_url(*)", "download_url(*)"]},
            }
        },
        checked="the vendor's documentation only",
    ),
    "opencode": Agent(
        program="opencode",
        hosts=[],  # the model server, given with --model-host
        key="OPENCODE_API_KEY",
        effort="",
        command=opencode_command,
        read=opencode_read,
        conversation=first("sessionID"),
        files={
            ".config/opencode/opencode.json": {
                "update": "disable",
                "share": "disabled",
                "permissions": [
                    {"action": "*", "resource": "*", "effect": "allow"},
                    {"action": "webfetch", "resource": "*", "effect": "deny"},
                    {"action": "websearch", "resource": "*", "effect": "deny"},
                ],
            }
        },
        checked="nothing: its JSON output is undocumented and it is not installed here",
    ),
}


def program_paths(program):
    """The real program, and the folders it needs inside the box."""
    found = shutil.which(program)
    if not found:
        raise SystemExit(f"{program} is not installed or not on PATH")
    real = pathlib.Path(os.path.realpath(found))
    parts = real.parts
    if "node_modules" in parts:  # an npm package: take all its modules, and node itself
        folders = [pathlib.Path(*parts[: parts.index("node_modules") + 1])]
        if node := shutil.which("node"):
            folders.append(pathlib.Path(os.path.realpath(node)).parent.parent)
        return real, folders
    return real, [real]

"""Recall check with a streamed 64k-token reply (OPEN_WORK item 12), for models whose replies hit 32k.

Same prompt, parsing and judge as `akol recall`; only the model call differs:
streamed (long replies time out otherwise) and max_tokens 64000 (at 32000 Opus
spent the budget thinking on P5, 4 Dec).

Usage (from harness/, key in ~/ant.env as for every run):
    PYTHONPATH=. python scripts/recall_streamed.py p5-mpspmv p6-deposit
"""
import json
import sys

import litellm

from akolbench.keys import load_api_key
from akolbench.llm import Reply, cost_of, usage_of
from akolbench.post.recall import recall_check

MODEL = "anthropic/claude-opus-5-5"
MAX_TOKENS = 64000


def streamed(model: str, system: str, user: str) -> Reply:
    load_api_key()
    chunks = list(litellm.completion(
        model=model, max_tokens=MAX_TOKENS, stream=True, stream_options={"include_usage": True},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]))
    response = litellm.stream_chunk_builder(chunks)
    usage = usage_of(response)
    return Reply(text=response.choices[0].message.content or "", usage=usage, cost_usd=cost_of(model, usage),
                 model_returned=getattr(response, "model", model),
                 finish_reason=getattr(response.choices[0], "finish_reason", None))


for task in sys.argv[1:]:
    rec = recall_check(task, "cpu-cpp", MODEL, completer=streamed)
    rec["max_tokens"], rec["streamed"] = MAX_TOKENS, True
    with open(rec["dir"] + "/recall.json", "w") as f:
        json.dump(rec, f, indent=2, default=str)
    print(json.dumps({k: rec.get(k) for k in ("task", "finish_reason", "truncated", "parsed", "correct", "score",
                                             "speedup", "cost_usd", "rule_violations", "dir")}, default=str), flush=True)

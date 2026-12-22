#!/usr/bin/env python3
"""Opt-in check for an isolated ds41-metal candidate on IPv4 loopback.

Measure two fresh concurrent streams, then replay each independently for
correctness. Replays can reuse transition hints and are not timing controls.
Report aggregate metrics only. No tool is executed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import math
import os
import time
import uuid

TOOLS = ("lookup_alpha", "lookup_beta")
VALUES = ("Alpha", "Beta")
PRODUCTION_PORTS = {8005, 18005}


class CheckFailed(Exception):
    """Only fixed, non-payload diagnostics may be printed."""


def args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="dedicated test listener")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--padding-words", nargs=2, type=int, default=[0, 0], metavar=("A", "B"))
    parser.add_argument("--timeout", type=float, default=600, help="socket timeout in seconds")
    cfg = parser.parse_args(argv)
    if not 1 <= cfg.port <= 65535 or cfg.port in PRODUCTION_PORTS:
        parser.error("use a dedicated test port, excluding 8005 and 18005")
    if cfg.pairs < 1 or not 8 <= cfg.max_tokens <= 262144:
        parser.error("require positive pairs and 8 to 262144 output tokens")
    if not 0 <= cfg.temperature <= 2 or not math.isfinite(cfg.timeout) or cfg.timeout <= 0:
        parser.error("require a temperature from 0 to 2 and a positive finite timeout")
    if any(not 0 <= n <= 262144 for n in cfg.padding_words):
        parser.error("use 0 to 262144 padding words per prompt")
    return cfg


def payload(cfg, lane, tag):
    name, key = TOOLS[lane], VALUES[lane]
    schema = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    prompt = (f"Trial {tag}. Background:" + " note" * cfg.padding_words[lane] +
              f'\nWrite a short explanation, then call {name} once with key "{key}".')
    return {"model": "deepseek-v4.1-flash", "stream": True, "seed": 902 + lane,
            "temperature": cfg.temperature, "top_p": .95, "max_tokens": cfg.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"type": "function", "function": {"name": name, "parameters": schema}}]}


@dataclass
class Stream:
    output: tuple
    prompt: int
    tokens: int
    first_s: float
    wall_s: float


def parse_stream(lines, lane, start):
    text, thought, arguments = [], [], []
    name = finish = usage = first = None
    done = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        if done or not line.startswith(b"data:"):
            raise CheckFailed("unexpected SSE data")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        event = json.loads(data)
        if "error" in event or finish or len(event.get("choices", [])) != 1:
            raise CheckFailed("stream error or unexpected choices")
        choice = event["choices"][0]
        delta = choice["delta"]
        if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
            first = time.perf_counter() - start
        text.append(delta.get("content") or "")
        thought.append(delta.get("reasoning_content") or "")
        for call in delta.get("tool_calls", []):
            fn = call["function"]
            if call.get("index", 0) != 0 or (name and fn.get("name")):
                raise CheckFailed("expected one tool call")
            name = fn.get("name") or name
            arguments.append(fn.get("arguments", ""))
        finish = choice.get("finish_reason")
        usage = event.get("usage") or usage
    if not done or finish != "tool_calls" or first is None or not usage:
        raise CheckFailed("incomplete stream or missing tool finish")
    if name != TOOLS[lane] or json.loads("".join(arguments)) != {"key": VALUES[lane]}:
        raise CheckFailed("unexpected tool or arguments")
    output = ("".join(text), "".join(thought))
    if any(TOOLS[1-lane] in s for s in output):
        raise CheckFailed("other stream's tool appeared in the reply")
    prompt, tokens = usage["prompt_tokens"], usage["completion_tokens"]
    if any(type(n) is not int or n <= 0 for n in (prompt, tokens)):
        raise CheckFailed("invalid token counts")
    return Stream(output, prompt, tokens, first, time.perf_counter()-start)


def request(cfg, lane=None, body=None):
    # Direct connections ignore proxy environment variables and never redirect.
    conn = HTTPConnection("127.0.0.1", cfg.port, timeout=cfg.timeout)
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("HTTP_PAIR_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    start = time.perf_counter()
    try:
        if lane is None:
            conn.request("GET", "/v1/capacity", headers=headers)
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise CheckFailed(f"unexpected HTTP status {response.status}")
            if lane is None:
                return json.load(response)
            return parse_stream(response, lane, start)
    finally:
        conn.close()


def capacity(cfg):
    cap = request(cfg)
    keys = ("active", "paused", "queued", "finishing", "completed", "errors", "cancelled",
            "dual_paired", "dual_declined")
    if any(type(cap.get(k)) is not int or cap[k] < 0 for k in keys):
        raise CheckFailed("missing or invalid capacity counters")
    if cap["active"] or cap["paused"] or cap["queued"] or cap["finishing"]:
        raise CheckFailed("test listener is busy")
    return cap


def check_completions(before, after):
    if (after["completed"]-before["completed"] != 2 or
            any(after[k] != before[k] for k in ("errors", "cancelled"))):
        raise CheckFailed("expected exactly two successful completions")


def trial(cfg):
    tag = uuid.uuid4().hex
    bodies = [payload(cfg, lane, tag) for lane in range(2)]
    before = capacity(cfg)
    with ThreadPoolExecutor(max_workers=2) as pool:
        start = time.perf_counter()
        jobs = [pool.submit(request, cfg, i, body) for i, body in enumerate(bodies)]
        streams = [job.result() for job in jobs]
        seconds = time.perf_counter()-start
    after = capacity(cfg)
    paired = after["dual_paired"]-before["dual_paired"]
    declined = after["dual_declined"]-before["dual_declined"]
    if paired < 1 or declined < 0:
        raise CheckFailed("no shared verification or counters reset")
    check_completions(before, after)
    for lane, concurrent in enumerate(streams):
        control = request(cfg, lane, bodies[lane])
        if (control.output, control.prompt, control.tokens) != (
                concurrent.output, concurrent.prompt, concurrent.tokens):
            raise CheckFailed("concurrent reply differs from serial replay")
    replayed = capacity(cfg)
    check_completions(after, replayed)
    if replayed["dual_paired"] != after["dual_paired"]:
        raise CheckFailed("serial controls overlapped with another request")
    return {"paired_steps": paired, "declined_steps": declined,
            "prompt_tokens": [s.prompt for s in streams],
            "completion_tokens": [s.tokens for s in streams],
            "first_delta_s": [s.first_s for s in streams],
            "stream_wall_s": [s.wall_s for s in streams], "wall_s": seconds,
            "aggregate_tokens_per_s": sum(s.tokens for s in streams)/seconds}


def main(argv=None):
    cfg = args(argv)
    try:
        for i in range(cfg.pairs):
            print(json.dumps({"trial": i+1, **trial(cfg)}), flush=True)
    except CheckFailed as exc:
        raise SystemExit(str(exc)) from None
    except (KeyError, TypeError, ValueError, AttributeError, HTTPException, OSError) as exc:
        raise SystemExit(f"request or response failed ({type(exc).__name__})") from None


if __name__ == "__main__":
    main()

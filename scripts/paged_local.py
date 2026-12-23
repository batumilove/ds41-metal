"""Foreground, authenticated loopback launcher and private 1214 API check.

Only the check mode generates requests, exclusively to a child it starts.
No permanent service, API key, disk KV, proxy, or remote endpoint.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
ALIAS = "deepseek-1214"
GIB = 1 << 30
TEXT = "Explain how an operating system schedules processes in 600 words."
CODE = "Implement an LRU cache in Python with type hints, docstrings and ten unit tests."
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Read weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
PRICE = {"type": "function", "function": {
    "name": "lookup_price", "description": "Read stock price",
    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
                   "required": ["ticker"]}}}


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def report(stage, **data):
    print(json.dumps(dict(stage=stage, **data), sort_keys=True, allow_nan=False), flush=True)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def resources():
    total = int(command("/usr/sbin/sysctl", "-n", "hw.memsize"))
    pct = re.search(r"free percentage:\s*(\d+)%", command("/usr/bin/memory_pressure", "-Q"))
    require(pct, "Cannot read memory pressure")
    swap = command("/usr/sbin/sysctl", "-n", "vm.swapusage")
    return dict(available_gib=round(total / GIB * int(pct[1]) / 100, 2), swap=swap)


def preflight(weights, port):
    require(1024 <= port <= 65535, "Use an unprivileged loopback port")
    require("DS41_RAW_SCALES" not in os.environ, "Unset DS41_RAW_SCALES")
    require(os.access(ROOT / "build/ds41-server", os.X_OK), "Build ds41-server first")
    for name in ("model.safetensors.index.json", "tokenizer.bin", "engram_tables.bin",
                 "derived.bin", "derived.bin.view"):
        require((weights / name).is_file(), "Missing " + name)
    blocked = 0
    for i in range(1, 83):
        name = f"model-{i:05d}-of-00082.safetensors"
        require((weights / (name + ".view")).is_file(), "Missing offset view for " + name)
        if not (weights / name).is_file():
            require(i <= 2 and (weights / (name + ".ds41z")).is_file(), "Missing " + name)
            blocked += 1
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((HOST, port))
    free = shutil.disk_usage(weights).free / GIB
    mem = resources()
    report("preflight", free_gib=round(free, 2), compressed_shards=blocked, **mem)
    require(free >= 32, "Less than 32 GiB physical disk space available")
    require(mem["available_gib"] >= 144, "Insufficient memory for the 12-bank trial")
    return blocked


def owned_listener(pid, port):
    rows = command("/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), f"-iTCP:{port}",
                   "-sTCP:LISTEN", "-Fn").splitlines()
    require([s for s in rows if s.startswith("n")] == [f"n{HOST}:{port}"],
            "Child does not own the expected loopback listener")


@contextmanager
def exclusive_model(weights):
    # A different choice of port must not allow a second 100+ GiB load.
    # Lock the directory itself so the verified checkpoint stays unchanged.
    fd = os.open(weights, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another local launcher is using these weights") from exc
        yield fd
    finally:
        os.close(fd)


def drained(status):
    return not any(status[k] for k in ("active", "paused", "queued", "finishing"))


@contextmanager
def child(weights, port, directory):
    with exclusive_model(weights) as lock_fd, tempfile.TemporaryDirectory(prefix="ds41-local-") as tmp:
        blocked = preflight(weights, port)
        folder = directory or Path(tmp)
        token = secrets.token_hex(32)
        key = Path(tmp) / "api.key"
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(token + "\n")
        args = [str(ROOT / "build/ds41-server"), "--model-dir", str(weights),
                "--tokenizer-bin", str(weights / "tokenizer.bin"),
                "--engram-bin", str(weights / "engram_tables.bin"),
                "--host", HOST, "--port", str(port), "--model-alias", ALIAS,
                "--api-key-file", str(key), "--expert-banks", "12",
                "--max-seq-len", "8192", "--dual-decode"]
        log = folder / "server.log"
        start = time.monotonic()
        with log.open("xb") as output:
            proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(lock_fd,))
        try:
            report("loading", pid=proc.pid, log=str(log))
            while True:
                status = proc.poll()
                text = log.read_text(errors="replace")
                require(status is None, f"Engine exit {status}: " + text[-500:])
                if "ds41-metal server ready on " in text:
                    break
                require(time.monotonic() - start < 600, "Server startup timeout")
                time.sleep(0.5)
            owned_listener(proc.pid, port)
            require("Paged experts: 12 banks," in text and
                    "layers=40, mtp=1, ced=1, max_seq=8192, auth=1, dual_primitive=1, dual_scheduler=paired-compatible" in text,
                    "Unexpected configuration")
            if blocked:
                require(f"Lossless Engram blocks: {blocked} shards, memory-only KV." in text,
                        "Unexpected Engram mode")
            pinned = re.search(r"Pinned \d+ Metal buffers \(([\d.]+) GiB / ([\d.]+) GiB", text)
            require(pinned, "Missing Metal residency record")
            report("ready", seconds=round(time.monotonic()-start, 3), pid=proc.pid,
                   endpoint=f"http://{HOST}:{port}/v1", pinned_gib=float(pinned[1]),
                   budget_gib=float(pinned[2]), key_file=str(key) if not directory else None,
                   **resources())
            yield proc, token
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=120 if directory else None)
                except subprocess.TimeoutExpired:
                    # This process belongs to the private check alone.
                    proc.kill()
                    proc.wait()
                    raise
            report("stopped", code=proc.returncode, **resources())
        require(proc.returncode == 0, f"Unexpected server exit {proc.returncode}")


def stream(lines, start):
    output, calls = [], []
    finish = usage = first = None
    done = False
    for line in lines:
        if not line.strip():
            continue
        require(line.startswith(b"data: ") and not done, "Malformed SSE")
        raw = line[6:].strip()
        if raw == b"[DONE]":
            done = True
            continue
        msg = json.loads(raw)
        require("error" not in msg and len(msg["choices"]) == 1, "Request failed")
        choice, = msg["choices"]
        delta = choice["delta"]
        require(not delta.get("reasoning_content"), "Unexpected reasoning")
        output.append(delta.get("content") or "")
        calls.extend(delta.get("tool_calls") or [])
        if first is None and (output[-1] or calls):
            first = time.monotonic() - start
        if choice.get("finish_reason"):
            require(finish is None, "Duplicate finish record")
            finish, usage = choice["finish_reason"], msg["usage"]
    require(done and first is not None and finish and usage, "Incomplete response")
    n = usage["completion_tokens"]
    require(n > 0 and usage["prompt_tokens"] + n == usage["total_tokens"], "Bad token count")
    require(usage["prompt_tokens_details"]["cached_tokens"] == 0, "Unexpected prefix reuse")
    content = "".join(output)
    return dict(content=content, calls=calls, finish=finish, n=n, usage=usage,
                sha256=hashlib.sha256(content.encode()).hexdigest(), first_s=round(first, 3),
                elapsed_s=round(time.monotonic()-start, 3))


def check_tool(result, name, args):
    require(result["finish"] == "tool_calls" and len(result["calls"]) == 1, "Bad tool count")
    call = result["calls"][0]["function"]
    require(call["name"] == name and json.loads(call["arguments"]) == args, "Tool mismatch")
    # The server generates a new call ID for every response.
    return call["name"], call["arguments"]


def verify_session(weights, port, folder, paired, tool_pair=False):
    folder.mkdir(mode=0o700)
    with child(weights, port, folder) as (proc, token):
        def http(path, body=None):
            require(proc.poll() is None, "Child exited")
            conn = HTTPConnection(HOST, port, timeout=600)
            try:
                start = time.monotonic()
                conn.request("GET" if body is None else "POST", "/v1/" + path,
                             None if body is None else json.dumps(body).encode(),
                             {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
                resp = conn.getresponse()
                require(resp.status == 200, f"HTTP {resp.status}")
                if body is None:
                    return json.loads(resp.read())
                require(resp.getheader("Content-Type", "").startswith("text/event-stream"),
                        "Expected streaming chat")
                return stream(resp, start)
            finally:
                conn.close()

        def ask(name, prompt, n, tools=None, barrier=None):
            payload = dict(model=ALIAS, messages=[dict(role="user", content=prompt)],
                           temperature=0.2, seed=1214, stream=True, max_tokens=n,
                           stream_options=dict(include_usage=True),
                           chat_template_kwargs=dict(enable_thinking=False))
            if tools:
                payload["tools"] = tools
            if barrier:
                barrier.wait(timeout=15)
            r = http("chat/completions", payload)
            report(name, paired=paired, **{k: v for k, v in r.items() if k not in ("content","calls")})
            return r

        require(ALIAS in {item["id"] for item in http("models")["data"]}, "Model not advertised")
        initial = http("capacity")
        require(initial["completed"] == 0 and drained(initial), "Server busy")
        require(initial["session_limit"] == 2 and initial["dual_paired"] == 0, "Bad initial counters")
        weather = ("weather", "Call get_weather once for Tbilisi.", 128, [WEATHER])
        price = ("price", "Call lookup_price once for AAPL.", 128, [PRICE])
        panel = [weather, price] if tool_pair else [("text", TEXT, 48), ("code", CODE, 48)]
        start = time.monotonic()
        if paired:
            barrier = threading.Barrier(2)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(ask, *args, barrier=barrier) for args in panel]
                results = [job.result() for job in jobs]
        else:
            results = [ask(*args) for args in panel]
        elapsed = time.monotonic() - start
        if tool_pair:
            actions = [check_tool(results[0], "get_weather", {"city": "Tbilisi"}),
                       check_tool(results[1], "lookup_price", {"ticker": "AAPL"})]
        else:
            require(all(r["finish"] == "length" and r["n"] == 48 and not r["calls"] and
                        r["content"].strip() for r in results), "Short or invalid panel completion")
            require(results[0]["content"] != results[1]["content"], "Identical unrelated responses")
            actions = [None, None]
        total = sum(r["n"] for r in results)
        report("panel", paired=paired, tools=tool_pair, wall_s=round(elapsed,3),
               total_tokens=total, wall_tokens_per_second=round(total / elapsed,3))
        if not paired and not tool_pair:
            ok = ask("short", "Reply with only OK.", 32)
            require(ok["finish"] == "stop" and ok["content"].strip()=="OK" and not ok["calls"],
                    "Short answer mismatch")
            check_tool(ask(*weather), "get_weather", {"city": "Tbilisi"})
        deadline = time.monotonic() + 10
        while True:
            snapshot = http("capacity")
            if drained(snapshot):
                break
            require(time.monotonic() < deadline, "Requests did not drain")
            time.sleep(0.1)
        report("capacity", paired=paired, **snapshot)
        require(snapshot["completed"] == (2 if paired or tool_pair else 4) and
                not any(snapshot[k] for k in ("errors","cancelled","refused")), "Bad final counters")
        # Ordinary text pairs require a joint target step. Tool-schema drafts
        # may consume a step as a copy proposal, so pairing is informational
        # for the tool comparison and is not a correctness requirement.
        if paired and not tool_pair:
            require(snapshot["dual_paired"] > 0, "Missing paired target step")
        elif not paired:
            require(snapshot["dual_paired"] == 0, "Unexpected serial pair")
        return [(r["content"], r["finish"], r["n"], r["usage"]["prompt_tokens"], action)
                for r, action in zip(results, actions)]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18088)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--serve", action="store_true", help="serve in the foreground")
    action.add_argument("--preflight", action="store_true", help="check prerequisites only")
    action.add_argument("--verify", type=Path, metavar="DIR", help="run two cold starts in a new directory")
    action.add_argument("--verify-tools", type=Path, metavar="DIR",
                        help="compare two different tool schemas serially and concurrently")
    args = parser.parse_args()
    weights = args.model_dir.resolve(strict=True)
    if args.preflight:
        with exclusive_model(weights):
            preflight(weights, args.port)
        return
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if args.serve:
        try:
            with child(weights, args.port, None) as (proc, _):
                proc.wait()
        except KeyboardInterrupt:
            pass
        return
    directory = args.verify or args.verify_tools
    tools = args.verify_tools is not None
    directory.mkdir(mode=0o700)
    a = verify_session(weights, args.port, directory / "serial", False, tools)
    b = verify_session(weights, args.port, directory / "paired", True, tools)
    require(a == b, "Serial and concurrent responses differ")
    report("verified", calls=4 if tools else 6, tools=tools, fresh_pairs=1,
           identical_output_tokens=sum(v[2] for v in a))


if __name__ == "__main__":
    main()

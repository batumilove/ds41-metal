"""Run an archived resident comparison or the API suites on a private child."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paged_local as local
import test_api


# The independent 40-layer, resident 1214 control used a cold cache, a
# deterministic greedy request and an unmodified 1,024-token completion.
PROMPT = ("River project. Write a detailed multiyear floodplain restoration proposal with 25 "
          "numbered work packages. Include a schedule and monitoring methodology. "
          "Provide at least 3000 words of continuous prose.")
EXPECTED = dict(digest="686c94da8433ca4d950c96cb2d689580598d9d9f533755d461e4bf0d5b553e86",
                n=1024, prompt=41, cache=0, finish="length")


def receipt(result):
    # Match the reference's canonical two-field JSON serialization exactly.
    body = json.dumps(dict(reasoning_content="", content=result["content"]), sort_keys=True)
    usage = result["usage"]
    return dict(digest=hashlib.sha256(body.encode()).hexdigest(), n=result["n"],
                prompt=usage["prompt_tokens"], cache=usage["prompt_tokens_details"]["cached_tokens"],
                finish=result["finish"])


def compare(port, headers):
    request = dict(model=local.ALIAS, messages=[dict(role="user", content=PROMPT)],
                   seed=465181, chat_template_kwargs=dict(enable_thinking=False),
                   temperature=0.0, max_tokens=1024, stream=True,
                   stream_options=dict(include_usage=True))
    conn = HTTPConnection(local.HOST, port, timeout=900)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(request).encode(), headers)
        response = conn.getresponse()
        local.require(response.status == 200, "Reference chat failed")
        local.require(response.getheader("Content-Type", "").startswith("text/event-stream"),
                      "Expected a streamed reference")
        result = local.stream(response, start)
    finally:
        conn.close()
    got = receipt(result)
    local.report("reference", receipt=got, seconds=result["elapsed_s"], first_s=result["first_s"],
                 generation_tps=result["usage"]["generation_tokens_per_second"])
    local.require(not result["calls"] and got == EXPECTED, "Resident receipt mismatch")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def integration(port, headers):
    # The shared suites normally take their settings from the shell. This
    # runner only allows the authenticated child and never uses a proxy.
    base = f"http://{local.HOST}:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def direct(req, timeout):
        local.require(req.full_url.startswith(base + "/"), "Unexpected API destination")
        return opener.open(req, timeout=max(timeout, 900))

    with patch.object(test_api, "BASE", base, create=True), \
         patch.object(test_api, "HDRS", headers, create=True), \
         patch.object(urllib.request, "urlopen", direct):
        local.require(test_api.run_suites(), "API verification failed")


def check_drained(port, headers, count):
    deadline = time.monotonic() + 10
    while True:
        conn = HTTPConnection(local.HOST, port, timeout=10)
        try:
            conn.request("GET", "/v1/capacity", headers=headers)
            response = conn.getresponse()
            local.require(response.status == 200, "Cannot read private capacity")
            status = json.loads(response.read())
        finally:
            conn.close()
        if not any(status[k] for k in ("active", "paused", "queued")):
            break
        local.require(time.monotonic() < deadline, "Private requests are still running")
        time.sleep(0.1)
    local.report("capacity", **status)
    local.require(status["completed"] == count and not any(
        status[k] for k in ("cancelled", "refused", "errors")), "Unexpected request counts")


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization so test assertions are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18088)
    parser.add_argument("mode", choices=["resident", "api"])
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700)

    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with local.child(args.model_dir.resolve(strict=True), args.port, args.evidence) as (_, token):
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
        check_drained(args.port, headers, 0)
        if args.mode == "resident":
            compare(args.port, headers)
            count = 1
        else:
            integration(args.port, headers)
            count = 2 + 1 + 3 + 1 + 2 + 1 + 2 + 1
        check_drained(args.port, headers, count)
    local.report("verified", mode=args.mode, calls=count)


if __name__ == "__main__":
    main()

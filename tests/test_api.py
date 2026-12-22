#!/usr/bin/env python3
"""End-to-end verification suite for ds41-metal (:18088).
Tests: health, auth, models, chat (non-stream, stream, no-think, temp>0, stop),
prefix KV cache, DSML tool calling (non-stream, stream, multi-turn),
vision images (chat image_url + responses input_image), and Responses API
(non-stream, stream, previous_response_id, flat tools + function_call_output).
"""
import base64, json, os, sys, time, urllib.error, urllib.request

def req_json(method, path, payload=None, headers=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    use_hdrs = HDRS if headers is None else headers
    r = urllib.request.Request(BASE + path, data=data, headers=use_hdrs, method=method)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())

def req_sse(path, payload, timeout=180):
    r = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers=HDRS, method="POST")
    events = []
    cur_event = None
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event: "):
                cur_event = line[7:]
            elif line.startswith("data: "):
                d = line[6:]
                if d == "[DONE]":
                    events.append((cur_event, "[DONE]"))
                else:
                    events.append((cur_event, json.loads(d)))
                cur_event = None
    return events

def b64_data_url(path, mime="image/png"):
    raw = open(path, "rb").read()
    return f"data:{mime};base64," + base64.b64encode(raw).decode()

def check(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        dt = time.perf_counter() - t0
        print(f"[PASS] {name:42s} ({dt:5.2f}s) | {detail}", flush=True)
        return True
    except Exception as e:
        dt = time.perf_counter() - t0
        print(f"[FAIL] {name:42s} ({dt:5.2f}s) | {e}", flush=True)
        return False


# 1. Health, Auth, Models
def t_health_auth_models():
    st, h = req_json("GET", "/health", headers={})
    assert st == 200 and h.get("status") == "ok", h
    try:
        req_json("GET", "/v1/models", headers={})
        raise AssertionError("expected 401 without key")
    except urllib.error.HTTPError as e:
        assert e.code == 401, e.code
    st, m = req_json("GET", "/v1/models")
    assert st == 200 and m["data"][0]["id"] == "deepseek-v4.1-flash", m
    return f"health=ok, auth=401/200, model={m['data'][0]['id']}"

# 2. Chat Completions (non-stream, no-think, stop, temp>0)
def t_chat_basic():
    _, r = req_json("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "max_tokens": 64, "temperature": 0.0, "enable_thinking": False
    })
    txt = r["choices"][0]["message"]["content"].strip()
    assert "391" in txt, f"got: {txt!r}"
    _, r2 = req_json("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
        "max_tokens": 64, "temperature": 0.6, "top_p": 0.95, "stop": ["5"], "enable_thinking": False
    })
    txt2 = r2["choices"][0]["message"]["content"]
    assert "5" not in txt2 and "4" in txt2, f"stop failed: {txt2!r}"
    return f"17*23={txt!r}, stop@5={txt2.strip()!r}"

# 3. Chat Completions SSE Streaming (thinking + content)
def t_chat_stream():
    evs = req_sse("/v1/chat/completions", {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "What is the capital of Switzerland? One word."}],
        "max_tokens": 128, "temperature": 0.0, "stream": True
    })
    assert evs[-1][1] == "[DONE]", "missing [DONE]"
    content = "".join(e[1]["choices"][0]["delta"].get("content", "") for e in evs if isinstance(e[1], dict))
    reasoning = "".join(e[1]["choices"][0]["delta"].get("reasoning_content", "") for e in evs if isinstance(e[1], dict))
    assert "Bern" in content, f"content={content!r}"
    return f"chunks={len(evs)}, reasoning={len(reasoning)}ch, content={content.strip()!r}"

# 4. DSML Tool Calling (non-stream + stream + Turn-2 Prefix KV Cache)
TOOLS_CHAT = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}
    }
}]
def t_chat_tools():
    msgs1 = [{"role": "user", "content": "Check the weather in Zurich in Celsius."}]
    _, r1 = req_json("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash", "messages": msgs1, "tools": TOOLS_CHAT,
        "max_tokens": 256, "temperature": 0.0
    })
    msg1 = r1["choices"][0]["message"]
    tcs = msg1.get("tool_calls") or []
    assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather", msg1
    args = json.loads(tcs[0]["function"]["arguments"])
    assert "zurich" in args.get("city", "").lower(), args

    msgs2 = msgs1 + [msg1, {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "{\"temp_c\":18,\"condition\":\"clear\"}"}]
    _, r2 = req_json("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash", "messages": msgs2, "tools": TOOLS_CHAT,
        "max_tokens": 128, "temperature": 0.0
    })
    c2 = r2["choices"][0]["message"]["content"]
    cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert "18" in c2 and cached > 0, f"c2={c2!r}, cached={cached}"

    evs = req_sse("/v1/chat/completions", {
        "model": "deepseek-v4.1-flash", "messages": msgs1, "tools": TOOLS_CHAT,
        "max_tokens": 256, "temperature": 0.0, "stream": True
    })
    stream_tcs = []
    for _, d in evs:
        if isinstance(d, dict):
            delta_tc = d["choices"][0]["delta"].get("tool_calls")
            if delta_tc: stream_tcs.extend(delta_tc)
    assert len(stream_tcs) >= 1 and stream_tcs[0]["function"]["name"] == "get_weather", stream_tcs
    return f"tool={tcs[0]['function']['name']}({args}), turn2_cached={cached}, stream_tcs={len(stream_tcs)}"

# 5. Vision in /v1/chat/completions (read real numbers off our benchmark card PNG!)
CARD_PNG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "benchmark_card.png")
def t_chat_vision():
    url = b64_data_url(CARD_PNG, "image/png")
    _, r = req_json("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Read the exact C1 TOOLS number and the PREFILL number shown in this benchmark card image. Reply concisely."}
            ]
        }],
        "max_tokens": 256, "temperature": 0.0, "enable_thinking": False
    })
    txt = r["choices"][0]["message"]["content"]
    assert "107.1" in txt and ("1,314" in txt or "1237" in txt), f"vision output: {txt!r}"
    return f"prompt_tok={r['usage']['prompt_tokens']} | read: {txt.strip()[:90]!r}"

# 6. Responses API: non-stream + previous_response_id chaining
def t_responses_chain():
    _, r1 = req_json("POST", "/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "instructions": "Be very concise.",
        "input": "Remember this secret code: ALPINE-4291. Acknowledge with OK.",
        "max_output_tokens": 64, "temperature": 0.0, "enable_thinking": False
    })
    assert r1["object"] == "response" and r1["status"] == "completed" and r1["id"].startswith("resp_"), r1
    assert r1["usage"]["input_tokens"] > 0 and r1["usage"]["output_tokens"] > 0, r1["usage"]

    _, r2 = req_json("POST", "/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "previous_response_id": r1["id"],
        "input": "What was the exact secret code I asked you to remember?",
        "max_output_tokens": 64, "temperature": 0.0, "enable_thinking": False
    })
    assert "ALPINE-4291" in r2["output_text"], f"chain failed: {r2['output_text']!r}"
    return f"id={r1['id']}, turn2={r2['output_text'].strip()!r}"

# 7. Responses API: SSE Streaming
def t_responses_stream():
    evs = req_sse("/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "input": "Name 3 primary colors, comma-separated.",
        "max_output_tokens": 64, "temperature": 0.0, "enable_thinking": False, "stream": True
    })
    ev_names = [e[0] for e in evs]
    assert "response.created" in ev_names and "response.output_text.delta" in ev_names and "response.completed" in ev_names, ev_names
    deltas = "".join(e[1]["delta"] for e in evs if e[0] == "response.output_text.delta")
    comp = [e[1]["response"] for e in evs if e[0] == "response.completed"][-1]
    assert comp["status"] == "completed" and len(deltas) > 0, comp
    return f"events={len(evs)}, text={deltas.strip()!r}"

# 8. Responses API: Flat Tools (function_call) + function_call_output
TOOLS_RESP = [{
    "type": "function",
    "name": "lookup_price",
    "description": "Look up current stock price for a ticker",
    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}
}]
def t_responses_tools():
    _, r1 = req_json("POST", "/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "input": "Look up the stock price for AAPL.",
        "tools": TOOLS_RESP,
        "max_output_tokens": 256, "temperature": 0.0
    })
    fcs = [o for o in r1["output"] if o["type"] == "function_call"]
    assert len(fcs) >= 1 and fcs[0]["name"] == "lookup_price", r1["output"]
    args = json.loads(fcs[0]["arguments"])
    assert args.get("ticker", "").upper() == "AAPL", args

    _, r2 = req_json("POST", "/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "previous_response_id": r1["id"],
        "input": [{"type": "function_call_output", "call_id": fcs[0]["call_id"], "output": "{\"ticker\":\"AAPL\",\"price\":242.50}"}],
        "tools": TOOLS_RESP,
        "max_output_tokens": 128, "temperature": 0.0
    })
    assert "242.5" in r2["output_text"], f"turn2: {r2['output_text']!r}"
    return f"fc={fcs[0]['name']}({args}), turn2={r2['output_text'].strip()[:60]!r}"

# 9. Responses API: Multimodal input_image
def t_responses_vision():
    url = b64_data_url(CARD_PNG, "image/png")
    _, r = req_json("POST", "/v1/responses", {
        "model": "deepseek-v4.1-flash",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": url},
                {"type": "input_text", "text": "What hardware and RAM size are underlined in green in this image? Reply in one short sentence."}
            ]
        }],
        "max_output_tokens": 128, "temperature": 0.0, "enable_thinking": False
    })
    txt = r["output_text"]
    assert "M3 Ultra" in txt and "512" in txt, f"responses vision: {txt!r}"
    return f"in_tok={r['usage']['input_tokens']} | read: {txt.strip()[:80]!r}"


def run_suites():
    ok_all = True
    ok_all &= check("1. Health / Auth / Models", t_health_auth_models)
    ok_all &= check("2. Chat Completions (no-think/t>0/stop)", t_chat_basic)
    ok_all &= check("3. Chat Completions SSE Stream (think)", t_chat_stream)
    ok_all &= check("4. Chat Tools (DSML + Stream + KV Hit)", t_chat_tools)
    ok_all &= check("5. Vision via Chat Completions (PNG OCR)", t_chat_vision)
    ok_all &= check("6. Responses API + previous_response_id", t_responses_chain)
    ok_all &= check("7. Responses API SSE Stream", t_responses_stream)
    ok_all &= check("8. Responses API Flat Tools + Output", t_responses_tools)
    ok_all &= check("9. Responses API Vision (input_image)", t_responses_vision)

    print("\n" + ("ALL 9 END-TO-END SUITES PASSED!" if ok_all else "SOME TESTS FAILED!"))
    return ok_all


# Importing tests during offline discovery must never issue API requests.
if __name__ == "__main__":
    BASE = os.environ.get("DS41_URL", "http://127.0.0.1:18088")
    KEY = os.environ.get("DS41_API_KEY", "").strip()
    if not KEY and os.environ.get("DS41_KEY_FILE"):
        KEY = open(os.environ["DS41_KEY_FILE"]).read().strip()
    HDRS = {"Content-Type": "application/json"}
    if KEY:
        HDRS["Authorization"] = f"Bearer {KEY}"
    sys.exit(0 if run_suites() else 1)

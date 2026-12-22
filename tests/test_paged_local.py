"""Check the paged launcher with synthetic data. Never load any model."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

script = Path(__file__).resolve().parents[1] / "scripts/paged_local.py"
spec = importlib.util.spec_from_file_location("paged_local", script)
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)

# This fixture never accepts a caller without the per-child key. Only the
# private launcher under test receives the file location.
FIXTURE = r'''#!/usr/bin/env python3
import json, signal, sys, stat, threading, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
args = sys.argv
def option(k):
    return args[args.index(k)+1]
assert option("--host") == "127.0.0.1"
assert "--dual-decode" in args and option("--expert-banks")=="12"
assert not any(x.startswith("--kv-") for x in args)
key = Path(option("--api-key-file"))
assert stat.S_IMODE(key.stat().st_mode)==0o600
auth = "Bearer " + key.read_text().strip()
lock = threading.Lock()
gate = threading.Barrier(2)
paired = bool(os.getenv("TEST_PAGED_PAIR"))
completed = 0
class Stub(BaseHTTPRequestHandler):
    def reply(self, body, content="application/json"):
        assert self.headers.get("Authorization")==auth
        self.send_response(200)
        self.send_header("Content-Type",content)
        self.end_headers()
        self.wfile.write(body.encode())
    def do_GET(self):
        if self.path=="/v1/models":
            self.reply(json.dumps(dict(data=[dict(id="deepseek-1214")])))
        else:
            assert self.path=="/v1/capacity"
            self.reply(json.dumps(dict(completed=completed, active=0, queued=0, paused=0, finishing=0,
                session_limit=2, dual_paired=int(paired and completed>0), refused=0, cancelled=0, errors=0)))
    def do_POST(self):
        global completed
        assert self.path=="/v1/chat/completions"
        q=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert q["stream"] and q["model"]=="deepseek-1214"
        if paired:
            gate.wait(timeout=10)
        tokens, finish = 48, "length"
        d={"content":q["messages"][0]["content"][:10]}
        if "tools" in q:
            tokens,finish=40,"tool_calls"
            name=q["tools"][0]["function"]["name"]
            args={"city":"Tbilisi"} if name=="get_weather" else {"ticker":"AAPL"}
            d={"tool_calls":[{"id":str(completed),"function":dict(name=name,arguments=json.dumps(args))}]}
        elif q["max_tokens"]==32:
            tokens,finish=1,"stop"
            d={"content":"OK"}
        usage=dict(completion_tokens=tokens, prompt_tokens=13, total_tokens=13+tokens,
                   prompt_tokens_details=dict(cached_tokens=0))
        obj=dict(choices=[dict(delta=d,finish_reason=finish)],usage=usage)
        with lock:
            completed+=1
        self.reply("data: "+json.dumps(obj)+"\n\ndata: [DONE]\n\n","text/event-stream")
server = ThreadingHTTPServer(("127.0.0.1",int(option("--port"))), Stub)
signal.signal(signal.SIGTERM, lambda *_:sys.exit(0))
print("Paged experts: 12 banks, fixture")
print("Lossless Engram blocks: 2 shards, memory-only KV.")
print("Pinned 1 Metal buffers (101.2 GiB / 222.7 GiB max working set)")
print("ds41-metal server ready on fixture (layers=40, mtp=1, ced=1, max_seq=8192, auth=1, dual_primitive=1, dual_scheduler=paired-compatible)",flush=True)
server.serve_forever()
'''


class PagedLocal(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "build").mkdir()
        exe = self.root / "build/ds41-server"
        exe.write_text(FIXTURE)
        exe.chmod(0o700)
        self.weights = self.root / "weights"
        self.weights.mkdir()
        for name in ("model.safetensors.index.json", "tokenizer.bin", "engram_tables.bin",
                     "derived.bin", "derived.bin.view"):
            (self.weights / name).touch()
        for i in range(1,83):
            name = f"model-{i:05d}-of-00082.safetensors"
            (self.weights / (name + ".view")).touch()
            (self.weights / (name + (".ds41z" if i<=2 else ""))).touch()
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            self.port=s.getsockname()[1]
        for p in (patch.object(local,"ROOT",self.root),
                  patch.object(local,"resources",return_value={"available_gib":180,"swap":"none"}),
                  patch.object(local.shutil,"disk_usage",return_value=type("Space",(),{"free":64<<30})),
                  patch.dict(os.environ,{})):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("TEST_PAGED_PAIR",None)

    @unittest.skipUnless(sys.platform=="darwin","uses macOS listener ownership checks")
    def test_cold_restarts(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            a=local.verify_session(self.weights,self.port,self.root/"serial",False)
            os.environ["TEST_PAGED_PAIR"]="1"
            b=local.verify_session(self.weights,self.port,self.root/"paired",True)
        self.assertEqual(a,b)
        events=[json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual([e["code"] for e in events if e["stage"]=="stopped"],[0,0])
        self.assertEqual([e["dual_paired"] for e in events if e["stage"]=="capacity"],[0,1])
        self.assertNotIn("Bearer",buf.getvalue())

    @unittest.skipUnless(sys.platform=="darwin","uses macOS listener ownership checks")
    def test_two_tool_schemas(self):
        with contextlib.redirect_stdout(io.StringIO()):
            a=local.verify_session(self.weights,self.port,self.root/"serial",False,True)
            os.environ["TEST_PAGED_PAIR"]="1"
            b=local.verify_session(self.weights,self.port,self.root/"paired",True,True)
        self.assertEqual(a,b)
        self.assertEqual([r[-1][0] for r in a], ["get_weather","lookup_price"])
        mismatch = dict(finish="tool_calls",calls=[dict(function=dict(name="get_weather",
                                                                      arguments='{"ticker":"AAPL"}'))])
        with self.assertRaisesRegex(RuntimeError,"Tool mismatch"):
            local.check_tool(mismatch,"get_weather",{"city":"Tbilisi"})

    def test_guards(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1",self.port))
            s.listen()
            with self.assertRaises(OSError):
                local.preflight(self.weights,self.port)
        with patch.object(local,"resources",return_value={"available_gib":110}):
            with self.assertRaisesRegex(RuntimeError,"memory"):
                local.preflight(self.weights,self.port)
        (self.weights/"model-00003-of-00082.safetensors").unlink()
        with self.assertRaisesRegex(RuntimeError,"Missing model-00003"):
            local.preflight(self.weights,self.port)

    def test_one_copy(self):
        initial = set(self.weights.iterdir())
        with local.exclusive_model(self.weights):
            with self.assertRaisesRegex(RuntimeError, "Another local launcher"):
                with local.child(self.weights, self.port, None):
                    self.fail("duplicated the load")
        with local.exclusive_model(self.weights):
            self.assertEqual(initial, set(self.weights.iterdir()))

    def test_wait_for_output(self):
        idle = dict(active=0, queued=0, paused=0, finishing=0)
        self.assertTrue(local.drained(idle))
        for key in idle:
            self.assertFalse(local.drained(dict(idle, **{key:1})))

    def test_stream_guards(self):
        item={"choices":[dict(delta={"content":"a"},finish_reason="stop")],
              "usage":dict(prompt_tokens=2,completion_tokens=1,total_tokens=3,
                           prompt_tokens_details={"cached_tokens":1})}
        event=b"data: "+json.dumps(item).encode()
        for lines in ([event], [event,b"data: [DONE]"], [event,event], [b"bad"], []):
            with self.assertRaises(RuntimeError):
                local.stream(lines,time.monotonic())


if __name__=="__main__":
    unittest.main()

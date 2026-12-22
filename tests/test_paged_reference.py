"""Offline controls for the private reference and API runner."""
import contextlib
from hashlib import sha256
import io
import json
import unittest
from unittest.mock import patch
from urllib.request import Request

import paged_reference as ref


class Reference(unittest.TestCase):
    def test_serialization(self):
        result = {"content": "Hello, 世界\n", "n": 2, "finish": "stop", "usage": {
            "prompt_tokens": 41, "prompt_tokens_details": {"cached_tokens": 0}}}
        expected = b'{"content": "Hello, \\u4e16\\u754c\\n", "reasoning_content": ""}'
        self.assertEqual(ref.receipt(result), dict(digest=sha256(expected).hexdigest(),
                         n=2, prompt=41, finish="stop", cache=0))

    def test_match_and_rejection(self):
        result = dict(content="Fixture", calls=[], n=1024, finish="length",
                      elapsed_s=2, first_s=1, usage=dict(prompt_tokens=41,
                          prompt_tokens_details={"cached_tokens": 0},
                          generation_tokens_per_second=1))
        with patch.object(ref, "HTTPConnection") as connect, \
             patch.object(ref, "EXPECTED", ref.receipt(result)), \
             patch.object(ref.local, "stream", return_value=result), \
             contextlib.redirect_stdout(io.StringIO()):
            server = connect.return_value
            reply = server.getresponse.return_value
            reply.status = 200
            reply.getheader.return_value = "text/event-stream"
            ref.compare(18777, {})
            self.assertEqual(connect.call_args.args, ("127.0.0.1", 18777))
            verb, path, request, _ = server.request.call_args.args
            self.assertEqual((verb, path), ("POST", "/v1/chat/completions"))
            q = json.loads(request)
            self.assertEqual((q["max_tokens"], q["seed"], q["temperature"]), (1024,465181,0))
            for change in (dict(content="Changed"), dict(n=1023), dict(finish="stop"),
                           dict(calls=[{}])):
                with patch.dict(result, change), self.assertRaisesRegex(RuntimeError, "mismatch"):
                    ref.compare(18777, {})
            self.assertEqual(server.close.call_count, 5)

    def test_api_transport_scope(self):
        def suites():
            self.assertEqual(ref.test_api.BASE, "http://127.0.0.1:18778")
            for bad in ("http://127.0.0.1:18779/", "https://example.invalid/"):
                with self.assertRaisesRegex(RuntimeError, "destination"):
                    ref.urllib.request.urlopen(Request(bad), timeout=5)
            ref.urllib.request.urlopen(Request(ref.test_api.BASE + "/health"), timeout=180)
            return True
        with patch.object(ref.urllib.request, "build_opener") as new, \
             patch.object(ref.test_api, "run_suites", suites):
            ref.integration(18778, {})
            new.return_value.open.assert_called_once()
            self.assertEqual(new.return_value.open.call_args.kwargs["timeout"], 900)
            self.assertEqual(new.call_args.args[0].proxies, {})
            self.assertIsNone(new.call_args.args[1].redirect_request(None))

    def test_capacity(self):
        counters = dict(active=0, queued=0, paused=0, finishing=0, completed=13,
                        cancelled=0, errors=0, refused=0)
        with patch.object(ref, "HTTPConnection") as connect, contextlib.redirect_stdout(io.StringIO()):
            reply = connect.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = json.dumps(counters)
            ref.check_drained(18778, {}, 13)
            for key in ("completed", "cancelled", "errors", "refused"):
                reply.read.return_value = json.dumps(dict(counters, **{key:1}))
                with self.assertRaisesRegex(RuntimeError, "request counts"):
                    ref.check_drained(18778, {}, 13)


if __name__ == "__main__":
    unittest.main()

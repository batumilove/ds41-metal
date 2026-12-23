"""Offline checks for the optional two-client verifier. No model or network."""
from contextlib import redirect_stderr
import io
import json
import time
import unittest
from unittest.mock import patch

import http_pair as client


def lines(lane=0, text="ok", thought="thinking", arg=None):
    def event(delta, finish=None):
        obj = {"choices": [{"delta": delta, "finish_reason": finish}]}
        if finish:
            obj["usage"] = {"prompt_tokens": 65, "completion_tokens": 12}
        return b"data: " + json.dumps(obj).encode() + b"\n\n"
    arg = arg or client.VALUES[lane]
    call = {"name": client.TOOLS[lane], "arguments": '{"key":'}
    last = {"arguments": json.dumps(arg)+'}'}
    return [b": comment", b"\n", event({"reasoning_content": thought}), event({"content": text}),
            event({"tool_calls": [{"index": 0, "id": "id", "function": call}]}),
            event({"tool_calls": [{"index": 0, "function": last}]}),
            event({}, "tool_calls"), b"data: [DONE]"]


def parse(events, lane=0):
    return client.parse_stream(events, lane, time.perf_counter())


CAP = dict(active=0, paused=0, queued=0, finishing=0, completed=4, cancelled=0, errors=0,
           dual_paired=2, dual_declined=0)


class Harness(unittest.TestCase):
    def setUp(self):
        self.cfg = client.args(["--port", "18099"])

    def test_target_and_argument_guards(self):
        for bad in ([], ["--port", "8005"], ["--port", "18005"], ["--port", "65536"],
                    ["--port", "0"], ["--port", "18099", "--host", "example.org"],
                    ["--port", "18099", "--max-tokens", "7"],
                    ["--port", "18099", "--temperature", "nan"],
                    ["--port", "18099", "--padding-words", "1", "-1"]):
            with self.subTest(bad=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                client.args(bad)

    def test_no_redirect_or_response_dump(self):
        with patch.object(client, "HTTPConnection") as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 302
            with self.assertRaisesRegex(client.CheckFailed, "302"):
                client.request(self.cfg)
            connect.assert_called_once_with("127.0.0.1", 18099, timeout=600)
            connection.request.assert_called_once()
            connection.close.assert_called_once()
            response.read.assert_not_called()

    def test_split_arguments_and_independent_content(self):
        for i in range(2):
            result = parse(lines(i), i)
            self.assertEqual(result.output, ("ok", "thinking"))
            self.assertEqual((result.prompt, result.tokens), (65, 12))
            self.assertLessEqual(result.first_s, result.wall_s)

    def test_incomplete_mixed_or_malformed_stream(self):
        events = lines()
        for bad in (events[:-1], events[:-2]+events[-1:], events+[b"data: [DONE]"],
                    [b'data: {"error":{}}'], [b"data: invalid"], lines(1), lines(arg="Beta"),
                    lines(thought="lookup_beta"), lines(text="lookup_beta"),
                    events[:4]+events[-2:], events[:5]+events[4:]):
            with self.assertRaises((client.CheckFailed, ValueError)):
                parse(bad)

    def test_capacity_requires_idle_dedicated_listener(self):
        for cap in ({}, dict(CAP, active=1), dict(CAP, queued=1), dict(CAP, paused=1),
                    dict(CAP, finishing=1), dict(CAP, dual_paired=None), dict(CAP, completed=-1)):
            with patch.object(client, "request", return_value=cap), self.assertRaises(client.CheckFailed):
                client.capacity(self.cfg)

    def run_trial(self, paired=5, count=6, change=False, overlap=False):
        caps = iter([CAP, dict(CAP, completed=count, dual_paired=paired),
                     dict(CAP, completed=count+2, dual_paired=paired+int(overlap))])
        seen = [[], []]

        def fake_request(cfg, lane=None, body=None):
            if lane is None:
                return next(caps)
            seen[lane].append(body)
            thought = "other" if change and len(seen[lane])>1 else "thinking"
            return parse(lines(lane, thought=thought), lane)

        with patch.object(client, "request", side_effect=fake_request):
            result = client.trial(self.cfg)
        self.assertEqual((result["paired_steps"], result["completion_tokens"]), (3, [12, 12]))
        self.assertAlmostEqual(result["aggregate_tokens_per_s"]*result["wall_s"], 24)
        self.assertNotIn("thinking", json.dumps(result))
        for requests in seen:
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0], requests[1])
        a, b = seen[0][0], seen[1][0]
        self.assertNotEqual(a["tools"], b["tools"])
        self.assertNotEqual(a["seed"], b["seed"])
        self.assertEqual(a["temperature"], b["temperature"])
        return a["messages"]

    def test_fresh_pairs_and_exact_replay(self):
        self.assertNotEqual(self.run_trial(), self.run_trial())

    def test_silent_serial_fallback_or_unrelated_work_fails(self):
        for kw in ({"paired": 2}, {"paired": 1}, {"count": 7}, {"change": True}, {"overlap": True}):
            with self.assertRaises(client.CheckFailed):
                self.run_trial(**kw)


if __name__ == "__main__":
    unittest.main()

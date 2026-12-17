from importlib.util import find_spec, module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from transport import record, reconcile_pair, phases


def manifest():
    return dict(messages=["hidden input"], revisions=["hidden first", "hidden next"],
                tools=["read"], template="hidden format", positions=[0, 1, 2],
                tokens=[5, 8, 2], sampling={"seed": 1})


def stream(start=0, cached=2, reason="stop"):
    def data(t, **event):
        return start+t, b"data: " + json.dumps(event).encode() + b"\n"

    usage = dict(prompt_tokens=3, completion_tokens=4, total_tokens=7)
    if cached is not None:
        usage["prompt_tokens_details"] = dict(cached_tokens=cached)
    return [
        data(1, choices=[dict(delta=dict(role="assistant"))]),
        data(3, choices=[dict(delta=dict(reasoning_content="hidden thought"))]),
        data(4, choices=[dict(delta=dict(content="hidden answer"))]),
        data(6, choices=[dict(delta={}, finish_reason=reason)]),
        data(7, choices=[], usage=usage),
        (start+8, b"data: [DONE]\n"),
    ]


def interval(c, d):
    def snapshot(n, fresh, cached):
        return dict(requests_admitted_total=n, requests_completed_total=n,
                    prefill_tokens_total=fresh, cache_reused_tokens_total=cached,
                    generated_tokens_total=4*n)
    return dict(start=0, end=20, phase="chat", before=snapshot(0, 0, 0),
                after=snapshot(2, 4, 2), request_ids=[c["request_id"], d["request_id"]])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.c = record("C", "hidden left", manifest(), 0, stream(cached=0))
        self.d = record("D", "hidden right", manifest(), 10, stream(10))
        self.span = interval(self.c, self.d)

    def test_receipts(self):
        self.assertEqual(self.c["fresh"], 3)
        self.assertEqual(self.d["fresh"], 1)
        self.assertEqual(self.d["finish_reason"], "stop")
        self.assertEqual((self.d["ttft"], self.d["elapsed"]), (3, 8))
        result = reconcile_pair(self.c, self.d, [self.span])
        self.assertEqual(result[0]["counts"], dict(logical=6, generated=8,
                         fresh=4, cached=2, admitted=2, completed=2))
        self.assertNotIn("hidden", json.dumps([self.c, self.d, result]))

    def test_missing_split(self):
        d = record("D", "hidden right", manifest(), 10, stream(10, None))
        self.assertIsNone(d["fresh"])
        self.assertIsNone(d["cached"])
        self.assertEqual(d["generated"], 4)
        with self.assertRaises(ValueError):
            reconcile_pair(self.c, d, [self.span])

    def test_identity(self):
        for field, value in [("revisions", manifest()["revisions"][::-1]),
                             ("template", "other"), ("positions", [1, 2, 3])]:
            evidence = manifest()
            evidence[field] = value
            d = record("D", "hidden right", evidence, 10, stream(10))
            self.assertNotEqual(d["evidence"], self.c["evidence"])
            with self.assertRaises(ValueError):
                reconcile_pair(self.c, d, [self.span])

    def test_incomplete_and_corrupt(self):
        lines = stream()
        for bad in (lines[:-1], lines[:-2]+lines[-1:], lines[:3]+lines[4:],
                    lines[:3]+lines[1:], lines[:-1]+lines[-2:], stream(cached=4),
                    stream(reason="hidden"), lines[:1]+[(0, b":")]+lines[1:]):
            with self.assertRaises(ValueError):
                record("C", "sample", manifest(), 0, bad)

    def test_cutoff(self):
        d = record("D", "hidden right", manifest(), 10, stream(10, reason="length"))
        self.assertTrue(d["cutoff"])
        with self.assertRaises(ValueError):
            reconcile_pair(self.c, d, [self.span])

    def test_wrong_split(self):
        self.span["after"].update(prefill_tokens_total=3, cache_reused_tokens_total=3)
        with self.assertRaises(phases.Unattributable):
            reconcile_pair(self.c, self.d, [self.span])

    def test_studio_parsers_when_available(self):
        package = find_spec("kvlink")
        if not package or not package.submodule_search_locations:
            self.skipTest("optional Studio checkout absent")
        source = Path(next(iter(package.submodule_search_locations))) / "studio" / "adapters.py"
        if not source.is_file():
            self.skipTest("optional adapter source absent")
        spec = spec_from_file_location("studio_local", source)
        studio = module_from_spec(spec)
        sys.modules["studio_local"] = studio
        try:
            spec.loader.exec_module(studio)
        finally:
            sys.modules.pop("studio_local", None)
        stub = SimpleNamespace(base_url="", api_key="", dpo_scale=1,
                               loop_breaker_mode="off", _dpo_scale_mode="live",
                               build_completion_payload=lambda **kw: dict(max_tokens=65536))
        for adapter in (studio.HeliosAdapter, studio.OpenAIFallbackAdapter):
            wire = BytesIO(b"".join(line+b"\n" for _, line in stream()))
            with patch.object(studio.urllib.request, "Request"), patch.object(
                    studio.urllib.request, "urlopen", return_value=wire):
                events = list(adapter.stream_completion(stub, "sample", []))
            done = events[-1]
            self.assertEqual(done["type"], "done")
            self.assertEqual(done["completion_tokens"], self.d["generated"])
            self.assertEqual(done["prompt_tokens"], self.d["logical"])
            self.assertEqual(done["finish_reason"], self.d["finish_reason"])
            self.assertTrue(any(event["type"] == "ttft" for event in events))

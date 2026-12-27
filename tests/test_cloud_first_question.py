"""A person has a key for Claude or Gemini, asks one question and gets an answer from it.

In the terminal; over the daemon, which asks them only as the oracle; and over the chat route of Studio's server. The chat
box on Studio's page does not use that route for a cloud model yet, so this says nothing about the page.
A small HTTP server on this computer stands in for the official addresses and refuses what the services refuse: a model
that does not exist, more output than the model allows, empty text. No network, no key, no GPU.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

from test_cloud_tool_calls import CloudCase

from kvlink.os_core import cli, kvdeckd
from kvlink.studio import cloud_models
from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, OpenAIFallbackAdapter
from kvlink.studio.cloud_providers import CloudProviderManager, build_anthropic_messages_payload
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO = Path(__file__).resolve().parents[1]
CLAUDE, GEMINI = "claude-sonnet-5-6", "gemini-3.8-flash"
RETIRED = ("claude-sonnet-4-5", "claude-3-7-sonnet-latest", "gemini-2.5-pro")


def post(url: str, body: dict[str, Any], **headers: str) -> str:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.read().decode()


class OneQuestion(CloudCase):
    def setUp(self) -> None:
        super().setUp()
        keys = {k: "none" for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY")}
        patched = mock.patch.dict(os.environ, keys)
        patched.start()
        self.addCleanup(patched.stop)
        for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
            os.environ.pop(name, None)
        official = mock.patch.dict(cloud_models.OFFICIAL_ADDRESSES, dict.fromkeys(("anthropic", "gemini"), self.service.url))
        official.start()
        self.addCleanup(official.stop)
        self.service.replies = [["Four."] for _ in range(4)]

    def asked(self) -> list[tuple[str, int]]:
        """(model, output tokens) of each request that has reached the service."""
        return [(b["model"], b["max_tokens"] if "max_tokens" in b else b["generationConfig"]["maxOutputTokens"]) for _, b in self.service.requests]

    def terminal(self, *args: str) -> tuple[int, str]:
        """The exit code and what stands on the screen: the answer, and behind it what went to standard error."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.main(["--workspace", str(self.ws), "--backend", self.service.url, "--no-session", *args, "-p", "What is 2 + 2?"],
                            stdin=io.StringIO(""), stdout=out)
        if code:
            self.assertEqual(out.getvalue(), "", "a script would take this for the answer")
        return code, out.getvalue() + err.getvalue()


class TestTerminal(OneQuestion):
    def test_a_new_person_gets_an_answer(self) -> None:
        for adapter, model, most in (("anthropic", CLAUDE, 128_000), ("gemini", GEMINI, 65_536)):
            with self.subTest(adapter):
                self.service.requests.clear()
                code, out = self.terminal("--adapter", adapter, "--mode", "json")
                self.assertEqual((code, self.service.refused), (0, []), out)
                self.assertIn("Four.", out)
                self.assertEqual(self.asked(), [(model, most)])
                done = next(e for e in map(json.loads, out.splitlines()) if e.get("type") == "done")
                self.assertEqual(done["max_tokens"], most)  # what the person is shown

    def test_a_model_that_is_gone(self) -> None:
        for adapter, old, new in (("anthropic", "claude-sonnet-4-5", CLAUDE), ("gemini", "gemini-2.5-pro", GEMINI)):
            with self.subTest(old):
                code, out = self.terminal("--adapter", adapter, "--model", old)
                self.assertEqual(code, 2)
                self.assertIn(f"does not offer the model {old} any more", out)
                self.assertIn(f"Enter {new} instead", out)
                self.assertIn(f"/model {adapter}/{new}", out)
                self.assertNotIn("llama.cpp", out)
                code, out = self.terminal("--adapter", adapter, "--model", f"{adapter}/{new}")  # as it was told
                self.assertEqual((code, self.asked()[-1][0]), (0, new), out)

    def test_other_refusals_in_the_words_of_the_service(self) -> None:
        self.service.object_to = lambda body: "Your credit balance is too low"
        self.assertIn("Your credit balance is too low", self.terminal("--adapter", "anthropic")[1])

    def test_help_names_a_model_that_exists(self) -> None:
        for parser in (cli.build_arg_parser(), kvdeckd.build_kvdeckd_arg_parser()):
            self.assertIn(CLAUDE, re.sub(r"\s+", "", parser.format_help()))


class DaemonWay(OneQuestion):
    def oracle(self, spec: str) -> dict[str, Any]:
        args = kvdeckd.build_kvdeckd_arg_parser().parse_args(
            ["--workspace", str(self.ws), "--backend", "http://127.0.0.1:9", "--tier", "text_api", "--port", "0", "--no-session", "--oracle-model", spec])
        _, daemon = kvdeckd.build_daemon_from_args(args)
        daemon.start(background=True)
        try:
            return json.loads(post(f"{daemon.url}/v1/kvdeck/oracle", {"question": "What is 2 + 2?"}))
        finally:
            daemon.stop()


class TestDaemon(DaemonWay):
    def test_a_new_person_gets_an_answer(self) -> None:
        for spec, model, most in (("anthropic", CLAUDE, 128_000), ("gemini", GEMINI, 65_536)):
            with self.subTest(spec):
                self.service.requests.clear()
                res = self.oracle(spec)
                self.assertEqual((res.get("answer"), res.get("max_tokens")), ("Four.", most), res)
                self.assertEqual(self.asked(), [(model, most)])

    def test_a_model_that_is_gone(self) -> None:
        res = self.oracle("anthropic/claude-sonnet-4-5")
        self.assertIs(res["ok"], False)
        self.assertIn("does not offer the model claude-sonnet-4-5 any more", res["error"])
        self.assertIn(f"--oracle-model anthropic/{CLAUDE}", res["error"])


class StudioWay(OneQuestion):
    def setUp(self) -> None:
        super().setUp()
        os.environ.pop("ANTHROPIC_API_KEY")
        self.config = self.state / "config"

    def saved(self, **settings: Any) -> None:
        self.config.mkdir(parents=True, exist_ok=True)
        (self.config / "cloud_settings.json").write_text(json.dumps(settings), encoding="utf-8")

    def manager(self) -> CloudProviderManager:
        return CloudProviderManager(config_dir=self.config, store_mode="file")

    def studio(self) -> tuple[str, dict[str, str]]:
        guard = GuardrailsEngine(workspace_root=self.ws, audit_path=self.state / "audit.jsonl")
        kernel = StudioKernel(workspace_root=self.ws, guardrails=guard, state_dir=self.state / "s", auto_persist=False)
        self.addCleanup(kernel.time_machine.close)
        server = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo", cloud_manager=self.manager())
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url, who = f"http://127.0.0.1:{server.server_address[1]}", {"X-Studio-Human-Token": guard.human_token}
        post(f"{url}/api/studio/cloud/providers",
             {"enable_cloud_models": True, "provider": "anthropic", "base_url": f"{self.service.url}/v1/messages", "api_key": "none"}, **who)
        return url, who

    def ask_studio(self, at: tuple[str, dict[str, str]], text: str = "What is 2 + 2?", **more: Any) -> dict[str, Any]:
        rows = post(f"{at[0]}/api/studio/chat", {"message": text, "cloud_provider": "anthropic", "max_tokens": 262144, **more}, **at[1])
        return {m[1]: json.loads(m[2]) for m in re.finditer(r"event: (\w+)\ndata: (.*)", rows)}


class TestStudio(StudioWay):
    def test_a_new_person_gets_an_answer(self) -> None:
        got = self.ask_studio(self.studio())
        self.assertEqual(got.get("content"), {"delta": "Four."}, got)
        self.assertEqual(self.asked(), [(CLAUDE, 128_000)])
        self.assertEqual(got["done"]["receipt"]["config_receipt"]["effective"]["default_max_tokens"], 128_000)  # shown on the page

    def test_the_default_that_kvdeck_had_saved(self) -> None:
        old = "claude-3-7-sonnet-latest"
        self.saved(orchestrator_model=f"anthropic:{old}", executor_model="local:default", providers={"anthropic": {"default_model": old}})
        self.assertIn("content", self.ask_studio(self.studio()))
        self.assertEqual(self.asked(), [(CLAUDE, 128_000)])
        state = self.manager().get_public_state()
        self.assertEqual((state["orchestrator_model"], state["executor_model"]), (f"anthropic:{CLAUDE}", "local:default"))

    def test_a_name_that_the_person_chose_stays(self) -> None:
        for name in ("claude-haiku-4-5", "claude-sonnet-4-5", "claude-3-7-sonnet-20250219"):
            self.saved(providers={"anthropic": {"default_model": name}})
            self.assertEqual(self.manager().get_public_state()["providers"]["anthropic"]["default_model"], name)
        self.manager().update_config({"provider": "anthropic", "default_model": "claude-3-7-sonnet-latest"})
        self.assertEqual(self.manager().get_public_state()["providers"]["anthropic"]["default_model"], "claude-3-7-sonnet-latest")

    def test_a_model_that_is_gone(self) -> None:
        got = self.ask_studio(self.studio(), model="claude-sonnet-4-5")
        self.assertIn("does not offer the model claude-sonnet-4-5 any more", got["error"]["error"])
        self.assertIn(f"Enter {CLAUDE} instead", got["error"]["error"])

    def test_a_limit_that_the_service_names(self) -> None:
        self.service.claude.models[CLAUDE] = 100_000
        at = self.studio()
        for _ in range(2):
            got = self.ask_studio(at)
            self.assertEqual(got["done"]["receipt"]["max_tokens"], 100_000, got)
        self.assertEqual([n for _, n in self.asked()], [128_000, 100_000, 100_000])

    def test_an_answer_that_is_none(self) -> None:
        at = self.studio()
        for stop, parts, want in (
            ({"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}}, [], "Claude declined to answer this (cyber)"),
            ({"stop_reason": "max_tokens"}, [], "128,000 output tokens that it may use while thinking and wrote no answer"),
        ):
            with self.subTest(stop["stop_reason"]):
                self.service.claude.stop, self.service.replies = stop, [parts]
                got = self.ask_studio(at)
                self.assertIn(want, got["error"]["error"])
                self.assertIs(got["done"]["ok"], False)
        self.service.claude.stop, self.service.replies = {"stop_reason": "max_tokens"}, [["Four and"]]
        got = self.ask_studio(at)
        self.assertEqual(got["content"], {"delta": "Four and"})
        self.assertIn("The answer stops here", got["card_full"]["text"])
        self.service.claude.stop, self.service.replies = {}, [["Four."]]
        self.assertIn("content", self.ask_studio(at))  # and the conversation goes on
        self.assertEqual(self.service.refused, [])

    def test_an_empty_answer_long_ago(self) -> None:
        history = [{"user": "Hi", "assistant": " "}, {"user": "Are you there?", "assistant": "Yes."}]
        self.assertIn("content", self.ask_studio(self.studio(), history=history))
        self.assertEqual(self.service.refused, [])


class TestLimits(OneQuestion):
    def test_the_table(self) -> None:
        for model, most in {
            "claude-opus-5-6": 128_000, "claude-sonnet-4-6": 128_000, "claude-opus-4-8": 128_000, "claude-haiku-5-5": 128_000,
            "claude-haiku-4-5-20251001": 64_000, "claude-opus-4-5": 64_000, "anthropic.claude-opus-4-5-20251101-v1:0": 64_000,
            "claude-sonnet-4-20250514": 64_000, "claude-opus-4-1-20250805": 32_000, "claude-opus-4-20250514": 32_000,
            "claude-nova-7": 128_000, "gemini-3.8-flash": 65_536, "gemini-4-carbon": 65_536, "gemini-9": 65_536,
        }.items():
            with self.subTest(model):
                adapter = (GeminiAdapter if "gemini" in model else AnthropicAdapter)(api_key="none", default_model=model)
                self.assertEqual(adapter.capability().default_max_tokens, most)
                self.assertEqual(adapter.capabilities()["default_max_tokens"], most)
                build = adapter.build_generate_payload if "gemini" in model else adapter.build_messages_payload
                for wanted in (262_144, 1024):  # little is raised to the floor, but not above what the model allows
                    body = build(model, [{"role": "user", "content": "Hi"}], max_tokens=wanted)
                    self.assertEqual(body.get("max_tokens") or body["generationConfig"]["maxOutputTokens"], min(most, max(wanted, 65_536)))
                if "claude" in model:
                    payload, receipt = build_anthropic_messages_payload([{"role": "user", "content": "Hi"}], model=model)
                    self.assertEqual((payload["max_tokens"], receipt["provider_ceiling"]), (most, most))

    def test_a_limit_that_the_service_names_is_kept(self) -> None:
        for model, service in ((CLAUDE, self.service.claude), (GEMINI, self.service.gemini)):
            with self.subTest(model):
                service.models[model] = 50_000
                self.service.requests.clear()
                adapter = self.adapter(model)
                for _ in range(2):
                    done = list(adapter.stream_completion(model, [{"role": "user", "content": "Hi"}]))[-1]
                    self.assertEqual(done["max_tokens"], 50_000)
                self.assertEqual([n for _, n in self.asked()][1:], [50_000, 50_000])
                self.assertEqual(adapter.capability().default_max_tokens, 50_000)

    def test_asked_again_only_once(self) -> None:
        self.service.object_to = lambda b: f"max_tokens: {b['max_tokens']} > {b['max_tokens'] - 1000}, which is the maximum allowed number of output tokens"
        with self.assertRaises(urllib.error.HTTPError):
            list(self.adapter(CLAUDE).stream_completion(CLAUDE, [{"role": "user", "content": "Hi"}]))
        self.assertEqual(len(self.service.requests), 2)

    def test_what_names_a_maximum(self) -> None:
        for text, want in {
            "max_tokens: 262144 > 64000, which is the maximum allowed number of output tokens for claude-haiku-4-5-20251001": 64_000,
            "max_tokens must be at most 128,000.": 128_000,
            "maxOutputTokens value of 262144 but the supported range is from 1 (inclusive) to 65537 (exclusive).": 65_536,
            "input length and `max_tokens` exceed context limit: 188240 + 128000 > 200000, decrease input length": None,
            "max_tokens: Field required": None,
            "This request would exceed 30,000 input tokens per minute": None,
        }.items():
            self.assertEqual(cloud_models.maximum_in(text, 262_144), want, text)


class TestTheRest(OneQuestion):
    def test_the_names_stand_in_one_place(self) -> None:
        found = [
            f"{path.relative_to(REPO)}: {name}"
            for folder in ("kvlink", "studio", "studio_v2") for path in (REPO / folder).rglob("*")
            if path.suffix in (".py", ".js", ".html", ".md") and path.name != "cloud_models.py"
            for name in (CLAUDE, GEMINI, *RETIRED) if name in path.read_text(encoding="utf-8", errors="replace")
        ]
        self.assertEqual(found, [])

    def test_other_adapters_ask_for_as_much_as_before(self) -> None:
        adapter = OpenAIFallbackAdapter(base_url=self.service.url, default_model="claude-haiku-4-5")
        self.assertEqual(adapter.build_completion_payload("claude-haiku-4-5", [])["max_tokens"], 262_144)
        self.assertEqual(adapter.capability().default_max_tokens, 262_144)

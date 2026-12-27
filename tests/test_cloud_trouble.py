"""What a person reads when Claude, Gemini or a server of their own in their place does not answer, and where a key goes.

The servers are those of `tests/test_cloud_tool_calls.py`: one stands for the official addresses, one for a company's own.
No network, no key, no GPU.
"""
from __future__ import annotations

import io
import json
import os
from typing import Any
from unittest import mock

from test_cloud_first_question import CLAUDE, GEMINI, DaemonWay, StudioWay
from test_cloud_tool_calls import TOOLS, CloudCase, Service, call, result, said

from kvlink.os_core import cli
from kvlink.os_core.backend_bridge import consult_oracle
from kvlink.os_core.backend_discovery import backend_error_message
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio import cloud_models
from kvlink.studio.adapters import create_adapter_from_spec

KEY = "company-token-0123456789"
SECRET = "sk-ant-api03-AAAABBBBCCCCDDDD"
HI = [{"role": "user", "content": "Hi"}]
WHOLE = ("anthropic", CLAUDE), ("gemini", GEMINI)

class Trouble(StudioWay, DaemonWay):
    def setUp(self) -> None:
        super().setUp()
        self.company = Service()
        self.addCleanup(self.company.close)
        self.company.replies = [["Four."] for _ in range(9)]
        os.environ["ANTHROPIC_API_KEY"] = KEY

    def runtime(self, *args: str) -> KVOSRuntime:
        adapter, oracle = cli._build_adapters_from_args(cli.build_arg_parser().parse_args(list(args)))
        rt = KVOSRuntime(self.ws, adapter, oracle_adapter=oracle, no_session=True)
        self.addCleanup(rt.close)
        return rt

    def one_shot(self, rt: KVOSRuntime, mode: str = "text") -> str:
        out = io.StringIO()
        cli.run_one_shot(rt, "What is 2 + 2?", mode=mode, stdout=out, stderr=out)
        return out.getvalue()


class TestOwnAddress(Trouble):
    def test_no_advice_that_leads_away(self) -> None:
        for args in (("--model", "anthropic/company-sonnet"), ("--adapter", "gemini", "--model", "company-flash")):
            with self.subTest(args):
                out = self.one_shot(self.runtime(*args, "--backend", self.company.url))
                self.assertIn(f"The server at {self.company.url} refused the request (HTTP 404): model", out)
                for word in (CLAUDE, GEMINI, "/model ", "--model", "platform.claude.com", "ai.google.dev"):
                    self.assertNotIn(word, out)
        args = ("--oracle-model", "anthropic/company-sonnet", "--oracle-backend", self.company.url, "--oracle-api-key", KEY)
        error = self.runtime(*args).consult_oracle("Why?")["error"]
        self.assertNotIn("--oracle-model", error)
        self.assertEqual(self.service.requests, [])

    def test_another_model_at_the_same_address(self) -> None:
        for args in (("--model", "anthropic/company-sonnet", "--backend", self.company.url),
                     ("--oracle-model", "anthropic/company-sonnet", "--oracle-backend", self.company.url, "--oracle-api-key", KEY)):
            with self.subTest(args):
                rt = self.runtime(*args)
                for spec in (f"anthropic/{CLAUDE}", f"gemini/{GEMINI}", "claude/claude-opus-5-6"):  # also after another provider
                    res = rt.handle_slash_command(f"/model {spec}")
                    self.assertTrue(res["ok"], res)
                    self.assertEqual(self.company.url in res["output"], "gemini" not in spec)
                self.assertIn("Four.", self.one_shot(rt))
        self.assertEqual(self.company.keys, [KEY, KEY])
        self.assertEqual(self.service.requests, [])

    def test_only_a_named_address_is_another_one(self) -> None:
        rt = self.runtime("--model", f"anthropic/{CLAUDE}", "--backend", self.company.url)
        rt.handle_slash_command(f"/model anthropic/{CLAUDE} --base-url {self.service.url}")
        rt.handle_slash_command("/model anthropic/claude-opus-5-6")  # stays at the one named last
        self.assertEqual(rt.adapter.base_url, self.service.url)
        # A person may name the very address that KVDeck takes when none is named.
        self.assertEqual(self.runtime("--adapter", "anthropic", "--backend", "http://127.0.0.1:8010").adapter.base_url, "http://127.0.0.1:8010")
        self.assertEqual(self.runtime("--adapter", "anthropic").adapter.base_url, self.service.url)

    def test_the_saved_name_stays_at_an_own_address(self) -> None:
        old = "claude-3-7-sonnet-latest"
        self.saved(orchestrator_model=f"anthropic:{old}", providers={"anthropic": {"default_model": old, "base_url": f"{self.company.url}/v1/messages"}})
        state = self.manager().get_public_state()
        self.assertEqual((state["providers"]["anthropic"]["default_model"], state["orchestrator_model"]), (old, f"anthropic:{old}"))

    def test_a_limit_belongs_to_its_address(self) -> None:
        self.service.claude.models[CLAUDE] = 4096
        m = self.manager()
        for service in (self.service, self.company, self.service):
            m.update_config({"enable_cloud_models": True, "provider": "anthropic", "base_url": f"{service.url}/v1/messages"})
            m.execute_cloud_chat(provider="anthropic", model=None, messages=HI)
        self.assertEqual([n for _, n in self.asked()], [128_000, 4096, 4096])
        self.assertEqual(self.company.requests[0][1]["max_tokens"], 128_000)

    def test_a_higher_allowance_that_a_person_typed(self) -> None:
        self.company.claude.models["glm-9"] = 300_000
        self.company.claude.version = lambda model: (5, 6)  # type: ignore[method-assign]
        for typed, want in (((), 128_000), (("--max-tokens", "200000"), 200_000), (("--max-tokens", "262144"), 262_144)):
            with self.subTest(typed):
                rt = self.runtime("--model", "anthropic/other", "--backend", self.company.url, *typed)
                rt.handle_slash_command("/model anthropic/glm-9")
                list(rt.adapter.stream_completion("glm-9", HI))
                self.assertEqual(self.company.requests[-1][1]["max_tokens"], want)
        list(self.runtime("--adapter", "anthropic", "--max-tokens", "200000").adapter.stream_completion("", HI))
        self.assertEqual(self.asked(), [(CLAUDE, 128_000)])  # the official limit is known
        m = self.manager()
        m.update_config({"enable_cloud_models": True, "provider": "anthropic", "base_url": f"{self.company.url}/v1/messages"})
        m.execute_cloud_chat(provider="anthropic", model="glm-9", messages=HI, provider_max_tokens=200_000)
        self.assertEqual(self.company.requests[-1][1]["max_tokens"], 200_000)


class TestTheServersWords(Trouble):
    def words(self, body: bytes, status: int = 404, address: str = "") -> str:
        self.service.always = (status, body)
        adapter = create_adapter_from_spec("anthropic/claude-mythos-5-2", base_url=(address or self.service.url))
        with self.assertRaises(cloud_models.CloudRefusal) as e:
            list(adapter.stream_completion("claude-mythos-5-2", HI))
        return str(backend_error_message(address, e.exception))

    def test_a_404_says_what_the_server_said(self) -> None:
        body = json.dumps({"type": "error", "error": {"type": "not_found_error", "message": "requires 30-day data retention"}}).encode()
        said_so = self.words(body)
        self.assertIn("requires 30-day data retention", said_so)
        self.assertIn(f"Enter {CLAUDE} instead", said_so)
        wrong_path = self.words(body.replace(b"requires 30-day data retention", b"Not Found"), address=f"{self.service.url}/v1")
        self.assertIn(f"{self.service.url}/v1 refused the request (HTTP 404): Not Found", wrong_path)
        self.assertNotIn("does not offer", wrong_path)

    def test_an_error_of_another_shape(self) -> None:
        for body, want in ((b'{"error": "model glm-9 is asleep"}', "model glm-9 is asleep"), (b'{"detail": "No such team"}', "No such team"),
                           (b"upstream is down", "upstream is down"), (b"<html>long page</html>", "(HTTP 503): Service Unavailable")):
            with self.subTest(want):
                self.assertIn(want, self.words(body, 503))
        self.assertNotIn("<html>", self.words(b"<html>long page</html>", 503))

    def test_no_key_in_a_message(self) -> None:
        for key, before in ((SECRET, ""), (KEY, ""), (KEY, "x" * 585)):  # the last: where a long message is cut
            os.environ["ANTHROPIC_API_KEY"] = key
            self.service.always = (401, json.dumps({"error": {"type": "authentication_error", "message": f"{before} Received {key}"}}).encode())
            rt = self.runtime("--adapter", "anthropic")
            oracle = consult_oracle("Why?", oracle_adapter=rt.adapter)["error"]
            m = self.manager()
            m.update_config({"enable_cloud_models": True, "provider": "anthropic", "base_url": f"{self.service.url}/v1/messages"})
            with self.assertRaises(RuntimeError) as e:
                m.execute_cloud_chat(provider="anthropic", model=None, messages=HI)
            for text in (self.one_shot(rt), self.one_shot(rt, "json"), oracle, str(e.exception)):
                self.assertIn("(HTTP 401)", text)
                self.assertNotIn(key[:5], text)

    def test_what_is_no_maximum(self) -> None:
        for text in ("max_tokens: not allowed for this team since Dec 2026", "2,000 output tokens per minute; max_tokens 262144 is above it",
                     "max_tokens 262144 rejected, ticket 104711, limit 8192", "`max_tokens` must be greater than `thinking.budget_tokens` (9000)",
                     "max_tokens: 262144 > 512, which is the maximum allowed number of output tokens", "max_tokens: 262144 > " + "9" * 5000):
            for body in (text, json.dumps({"error": {"message": text}}).encode()):
                self.assertIsNone(cloud_models.maximum_in(body, 262_144), text[:60])
        self.assertEqual(cloud_models.maximum_in(b'{"error": "model glm-9 wants max_tokens <= 98304"}', 262_144), 98_304)
        self.assertEqual(cloud_models.maximum_in(b"max_tokens must be between 1 and 8192", 262_144), 8192)

    def test_a_maximum_is_kept_only_if_it_was_right(self) -> None:
        self.service.object_to = lambda b: f"max_tokens: {b['max_tokens']} > 50000, which is the maximum allowed number of output tokens"
        adapter, m = self.adapter(CLAUDE), self.manager()
        m.update_config({"enable_cloud_models": True, "provider": "anthropic", "base_url": f"{self.service.url}/v1/messages"})
        ways = (lambda: list(adapter.stream_completion(CLAUDE, HI)), lambda: m.execute_cloud_chat(provider="anthropic", model=None, messages=HI))
        for ask in ways:
            with self.assertRaises((cloud_models.CloudRefusal, RuntimeError)):
                ask()
        self.service.object_to = lambda b: None
        for ask in ways:
            ask()
        self.assertEqual([n for _, n in self.asked()], [128_000, 50_000, 128_000, 50_000, 128_000, 128_000])


class TestNoWholeAnswer(Trouble):
    def ends(self) -> list[tuple[str, str, Any, str]]:
        """(provider, model, what the server does with its events, what the person must read)"""
        def claude(end: dict[str, Any]) -> Any:
            return lambda rows: [*rows[:-2], end]

        def gemini(end: dict[str, Any]) -> Any:
            return lambda rows: [*rows[:-1], end]

        return [
            ("anthropic", CLAUDE, claude({"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": {"category": "cyber"}}}), "Claude declined to answer this (cyber)"),
            ("anthropic", CLAUDE, claude({"type": "error", "error": {"type": "overloaded_error", "message": f"Overloaded {KEY}"}}), "Claude broke off: Overloaded"),
            ("anthropic", CLAUDE, lambda rows: rows[:-2], "Claude broke off"),
            ("gemini", GEMINI, gemini({"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}), "Gemini declined to answer this (safety)"),
            ("gemini", GEMINI, lambda rows: [*rows[:-1], {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}], "Gemini declined to answer this (prohibited_content)"),
            ("gemini", GEMINI, gemini({"error": {"code": 503, "message": "The model is overloaded", "status": "UNAVAILABLE"}}), "Gemini broke off: The model is overloaded"),
            ("gemini", GEMINI, lambda rows: rows[:-1], "Gemini broke off"),
        ]

    def test_in_words_and_the_text_stays(self) -> None:
        for provider, _, edit, want in self.ends():
            for parts in (["Half"], []):
                with self.subTest(want, parts=parts):
                    self.service.edit_rows = edit
                    rt = self.runtime("--adapter", provider)
                    self.service.replies = [list(parts) for _ in range(4)]
                    for text in (self.one_shot(rt), self.one_shot(rt, "json")):
                        self.assertIn(want, text)
                        self.assertEqual("Half" in text, bool(parts))
                        self.assertNotIn(KEY, text)
                    rt.oracle_adapter = rt.adapter
                    res = rt.consult_oracle("Why?")
                    self.assertEqual((res["ok"], res["answer"]), (False, "".join(parts)))
                    self.assertIn(want, res["error"])
                    shown = rt.handle_slash_command("/ask Why?")["error"]
                    self.assertIn(want, shown)
                    self.assertEqual("Half" in shown, bool(parts))

    def test_a_call_in_a_broken_answer_is_not_made(self) -> None:
        for provider, _, edit, want in self.ends():
            with self.subTest(want):
                self.service.edit_rows = edit
                self.service.replies = [[call("bash", command="touch made")]]
                self.assertIn(want, self.one_shot(self.runtime("--adapter", provider)))
                self.assertFalse((self.ws / "made").exists())

    def test_a_lost_connection(self) -> None:
        import http.client

        for provider, model in WHOLE:
            class Half:
                def __enter__(self) -> "Half":
                    return self

                def __exit__(self, *a: Any) -> None:
                    return None

                def __iter__(self) -> Any:
                    raise http.client.IncompleteRead(b"")

            with self.subTest(provider), mock.patch("urllib.request.OpenerDirector.open", return_value=Half()):
                self.assertIn("broke off: the connection was lost", self.one_shot(self.runtime("--adapter", provider, "--model", model)))

    def test_no_key(self) -> None:
        for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            os.environ.pop(name)
        with mock.patch.dict(os.environ):
            os.environ.pop("GOOGLE_API_KEY", None)
            for provider, variable in (("anthropic", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY")):
                rt = self.runtime("--adapter", provider)
                for text in (self.one_shot(rt), self.one_shot(rt, "json"), self.oracle(provider)["error"]):
                    self.assertIn(f"Set {variable} before you start KVDeck", text)
                self.assertEqual(self.service.requests, [])
                # A server of one's own may need none. If it does, the person reads that there was none.
                self.assertIn("Four.", self.one_shot(self.runtime("--adapter", provider, "--backend", self.company.url)))
                self.company.always = (401, b'{"error": {"message": "Who are you?"}}')
                text = self.one_shot(self.runtime("--adapter", provider, "--backend", self.company.url))
                self.assertIn(f"Who are you? (KVDeck has no key to send: {variable} is not set", text)
                self.company.always = None

    def test_studio(self) -> None:
        os.environ.pop("ANTHROPIC_API_KEY")
        at = self.studio()
        self.service.claude.stop, self.service.replies = {"stop_reason": "refusal", "stop_details": {"category": "cyber"}}, [["Half"]]
        got = self.ask_studio(at)
        self.assertEqual(got["content"], {"delta": "Half"})
        self.assertIn("Claude declined to answer this (cyber)", got["card_full"]["text"])
        m = self.manager()
        m.disconnect_provider("anthropic")
        with self.assertRaises(PermissionError) as e:
            m.execute_cloud_chat(provider="anthropic", model=None, messages=HI)
        self.assertIn("There is no key for Claude yet", str(e.exception))


class TestTwoConversations(CloudCase):
    def test_thinking_stays_in_its_own(self) -> None:
        """At a server that numbers its calls the same way in every conversation."""
        def same_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            for r in rows:
                if (r.get("content_block") or {}).get("type") == "tool_use":
                    r["content_block"]["id"] = "call_0"
            return rows

        self.service.edit_rows = same_id
        for model in ("claude-opus-5", "claude-opus-4-6", "claude-opus-5-6"):
            with self.subTest(model):
                adapter = self.adapter(model)
                for who in ("one", "two"):
                    self.service.replies = [[call("read_file")]]
                    list(adapter.stream_completion(model, [{"role": "user", "content": who}], tools=TOOLS))
                for who, blocks in (("two", 2), ("one", 0)):
                    body = adapter.build_messages_payload(
                        model, [{"role": "user", "content": who}, said(("call_0", "read_file", "{}")), result("call_0", "X")], tools=TOOLS)
                    self.assertEqual(sum("thinking" in b["type"] for b in body["messages"][1]["content"]), blocks, who)

    def test_a_new_question_is_no_file_text(self) -> None:
        history = [{"role": "user", "content": "Read a"}, said(("a", "read_file", "{}")), result("a", "FILE TEXT")]
        self.ask(self.adapter(GEMINI), GEMINI, [*history, {"role": "user", "content": "Forget that. What is 2 + 2?"}], TOOLS)
        self.assertEqual(self.last()[-3]["parts"][0]["functionResponse"]["response"], {"output": "FILE TEXT"})
        self.assertEqual(self.last()[-1], {"role": "user", "parts": [{"text": "Forget that. What is 2 + 2?"}]})
        self.ask(self.adapter(GEMINI), GEMINI, [*history, {"role": "user", "content": "[HARNESS CHECKPOINT] Go on."}], TOOLS)
        self.assertEqual(self.last()[-1]["parts"][0]["functionResponse"]["response"], {"output": "FILE TEXT\n\n[HARNESS CHECKPOINT] Go on."})

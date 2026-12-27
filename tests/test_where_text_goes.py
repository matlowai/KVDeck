"""To which address a question goes after `/model`, at the start and in Studio, and with which key.

No request leaves: every one is caught before it is sent, and the test reads where it was going. A few tests use small
servers on this computer. No network, no key, no GPU.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import urllib.error
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any, Iterator
from unittest import mock

from test_cloud_first_question import CLAUDE, StudioWay
from test_cloud_tool_calls import CloudCase

from kvlink.os_core import backend_discovery, cli, kvdeckd
from kvlink.os_core.backend_discovery import DiscoveredBackend
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, OpenAIFallbackAdapter, create_adapter_from_spec

KEYS = {"ANTHROPIC_API_KEY": "KEY-CLAUDE", "GEMINI_API_KEY": "KEY-GEMINI", "OPENAI_API_KEY": "KEY-OPENAI"}
HOME, COMPANY = "http://127.0.0.1:8080", "https://llm.company.example"
OPENAI_AT, CLAUDE_AT, GEMINI_AT = "https://api.openai.com", "https://api.anthropic.com", "https://generativelanguage.googleapis.com"
AT_HOME = ("--adapter", "openai", "--model", "a", "--backend", HOME)
CLAUDE_AT_COMPANY = ("--model", "anthropic/company-sonnet", "--backend", COMPANY)


class Talk(CloudCase):
    def setUp(self) -> None:
        super().setUp()
        nobody = lambda url, **_: DiscoveredBackend(url=url, kind="unreachable", tier="text_api", reachable=False)  # noqa: E731
        search = mock.patch.object(backend_discovery, "probe_backend", nobody)  # not the servers of the computer that runs the tests
        search.start()
        self.addCleanup(search.stop)
        patched = mock.patch.dict(os.environ, KEYS)
        patched.start()
        self.addCleanup(patched.stop)
        for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_API_KEY"):
            os.environ.pop(name, None)

    def start(self, *args: str, **more: Any) -> KVOSRuntime:
        parsed = cli.build_arg_parser().parse_args(list(args))
        parsed.__dict__.update(more)
        adapter, oracle = cli._build_adapters_from_args(parsed)
        rt = KVOSRuntime(self.ws, adapter, oracle_adapter=oracle, no_session=True)
        self.addCleanup(rt.close)
        return rt

    @contextlib.contextmanager
    def caught(self) -> Iterator[list[tuple[str, str, str]]]:
        """(address, key, model) of each request with the text of the question in it."""
        out: list[tuple[str, str, str]] = []

        def catch(_: Any, req: Any, *a: Any, **k: Any) -> Any:
            if b"SECRET-TEXT" in (getattr(req, "data", None) or b""):
                u = urllib.parse.urlsplit(req.full_url)
                key = next((v.replace("Bearer ", "") for _, v in req.header_items() if "KEY-" in v), "")
                out.append((f"{u.scheme}://{u.netloc}", key, json.loads(req.data).get("model") or u.path.split("/")[-1].split(":")[0]))
            raise urllib.error.URLError("caught")

        with mock.patch("urllib.request.OpenerDirector.open", catch):
            yield out

    def model(self, rt: KVOSRuntime, line: str) -> str:
        with self.caught():
            res = rt.handle_slash_command(f"/model {line}")
        self.assertTrue(res.get("ok"), res)
        return str(res["output"])

    def asked(self, rt: KVOSRuntime) -> tuple[str, str, str]:
        with self.caught() as out:
            cli.run_one_shot(rt, "SECRET-TEXT", stdout=io.StringIO(), stderr=io.StringIO())
        self.assertEqual(len(set(out)), 1, out)
        return out[0]


class TestModel(Talk):
    def test_a_name_alone_stays_where_it_is(self) -> None:
        gemini = ("--adapter", "gemini", "--model", "g", "--backend", COMPANY)
        gateway = ("--adapter", "openai", "--model", "a", "--backend", COMPANY)
        for args, key, names in (
            (AT_HOME, "KEY-OPENAI", ("b", "gpt-6", "claude-distill", "gemini-like", "Qwen/Qwen4-35B", "google/gemma-4-E4B-it", "openai/gpt-oss-120b")),
            (gateway, "KEY-OPENAI", ("b", "claude-opus-5-6", "anthropic.claude-haiku-5-5", "gemini-3.8-flash")),
            (CLAUDE_AT_COMPANY, "KEY-CLAUDE", ("company-opus", "global.anthropic.claude-opus-5-6", "claude-opus-5-6", "gpt-6", "gemini-3.8-flash")),
            (gemini, "KEY-GEMINI", ("company-flash", "claude-opus-5-6", "gemini-3.8-flash")),
        ):
            for name in names:
                with self.subTest(args, name=name):
                    rt = self.start(*args)
                    kind = type(rt.adapter)
                    self.model(rt, name)
                    self.assertIs(type(rt.adapter), kind)
                    self.assertEqual(self.asked(rt), (args[-1], key, name))

    def test_helios_and_llama_cpp(self) -> None:
        for args, at in (((), "http://127.0.0.1:8010"), (("--backend", HOME), HOME), (("--adapter", "llama_cpp", "--backend", HOME), HOME)):
            for name in ("b", "claude-opus-5-6", "gemini-3.8-flash", "gpt-6"):
                with self.subTest(args, name=name):
                    rt = self.start(*args)
                    before = type(rt.adapter)
                    said = self.model(rt, name)
                    self.assertEqual((type(rt.adapter), rt.adapter.base_url), (before, at))
                    self.assertIn(f"Questions now go to {at}, on this computer.", said)
                    self.assertEqual("instead: /model " in said, name != "b")

    def test_with_an_oracle_beside_it(self) -> None:
        rt = self.start("--backend", HOME, "--oracle-model", "gpt-4o")
        self.model(rt, "b")
        self.assertEqual(rt.adapter.base_url, HOME)
        rt = self.start(*CLAUDE_AT_COMPANY, "--oracle-model", "gpt-4o")
        self.model(rt, "gemini/x")
        self.model(rt, "anthropic/y")
        self.assertEqual(self.asked(rt), (COMPANY, "KEY-CLAUDE", "y"))

    def test_the_short_form_at_an_official_address(self) -> None:
        for args in (("--model", "openai/gpt-6"), ("--adapter", "anthropic"), ("--adapter", "gemini")):
            for name, want in (("claude-opus-5-6", (CLAUDE_AT, "KEY-CLAUDE")), ("gemini-3.8-flash", (GEMINI_AT, "KEY-GEMINI"))):
                with self.subTest(args, name=name):
                    rt = self.start(*args)
                    self.assertIn(f"Questions now go to {want[0]}.", self.model(rt, name))
                    self.assertEqual(self.asked(rt)[:2], want)

    def test_a_service_by_its_word(self) -> None:
        for args, spec, want in (
            (AT_HOME, "openai/b", (HOME, "KEY-OPENAI", "b")),  # the address that was named for it
            (AT_HOME, "anthropic/claude-opus-5-6", (CLAUDE_AT, "KEY-CLAUDE", "claude-opus-5-6")),
            (CLAUDE_AT_COMPANY, "openai/gpt-6", (OPENAI_AT, "KEY-OPENAI", "gpt-6")),
            (CLAUDE_AT_COMPANY, "claude", (COMPANY, "KEY-CLAUDE", "company-sonnet")),
            (("--adapter", "openai"), "openai/gpt-6", (OPENAI_AT, "KEY-OPENAI", "gpt-6")),  # nobody named 127.0.0.1:8010
        ):
            with self.subTest(args, spec=spec):
                rt = self.start(*args)
                self.assertIn(f"Questions now go to {want[0]}", self.model(rt, spec))
                self.assertEqual(self.asked(rt), want)
        rt = self.start(*AT_HOME, address_found=True)  # `kvdeck chat` has looked for it
        self.model(rt, "b")
        self.assertEqual(rt.adapter.base_url, HOME)
        self.model(rt, "openai/gpt-6")
        self.assertEqual(rt.adapter.base_url, OPENAI_AT)

    def test_there_and_back(self) -> None:
        rt = self.start(*AT_HOME)
        for spec, at in (("anthropic/x", CLAUDE_AT), ("openai/b", HOME), (f"openai/gpt-6 --base-url {OPENAI_AT}", OPENAI_AT), ("openai/gpt-5", OPENAI_AT)):
            self.model(rt, spec)
            self.assertEqual(rt.adapter.base_url, at, spec)

    def test_a_new_address(self) -> None:
        for args, spec, kind in (((), "b", OpenAIFallbackAdapter), (AT_HOME, "Qwen/Qwen4", OpenAIFallbackAdapter), (CLAUDE_AT_COMPANY, "b", AnthropicAdapter),
                                 ((), "claude-x", AnthropicAdapter), ((), "gemini/x", GeminiAdapter)):
            rt = self.start(*args)
            self.model(rt, f"{spec} --base-url https://other.example")
            self.assertEqual((type(rt.adapter), rt.adapter.base_url), (kind, "https://other.example"), spec)

    def test_no_secret_in_the_shown_address(self) -> None:
        rt = self.start("--adapter", "openai", "--backend", "https://me:PASSWORD@llm.company.example")
        for said in (self.model(rt, "b"), self.model(rt, ""), rt.where_text_goes()):
            self.assertIn(f"go to {COMPANY}.", said)
            self.assertNotIn("PASSWORD", said)

    def test_a_model_without_a_server(self) -> None:
        rt = self.start(*AT_HOME)
        rt.adapter = mock.Mock(spec=["name", "capability"], **{"name": "transformers"})
        for name in ("b", "claude-opus-5-6"):
            with self.assertRaisesRegex(ValueError, "Name the service too"):
                rt.switch_model(name)

    def test_help(self) -> None:
        rt = self.start()
        for text in (rt.handle_slash_command("/help")["output"], KVDeckTUI(rt, ansi=False).render_help(), " ".join(cli.build_arg_parser().format_help().split())):
            self.assertIn("/model NAME changes only the model and stays with the service, address and key in use", text)


class TestOverRPC(Talk):
    def rpc(self, rt: KVOSRuntime, **command: Any) -> dict[str, Any]:
        out = io.StringIO()
        with self.caught():
            cli.run_rpc_loop(rt, stdin_stream=io.StringIO(json.dumps({"type": "switch_model", "id": "1", **command}) + "\n"), stdout_stream=out)
        return next(r for r in map(json.loads, out.getvalue().splitlines()) if r.get("command") == "switch_model" or r.get("id") == "1")

    def test_a_name_and_where_it_goes(self) -> None:
        rt = self.start(*CLAUDE_AT_COMPANY)
        data = self.rpc(rt, model="company-opus")["data"]
        self.assertEqual((data["questions_go_to"], data["on_this_computer"]), (COMPANY, False))
        self.assertEqual(self.asked(rt), (COMPANY, "KEY-CLAUDE", "company-opus"))

    def test_a_key_goes_only_where_it_was_meant_to(self) -> None:
        for args, model in ((CLAUDE_AT_COMPANY, "anthropic/x"), (CLAUDE_AT_COMPANY, "x"), (AT_HOME, "openai/x"), ((), "x")):
            with self.subTest(args, model=model):
                rt = self.start(*args)
                before = rt.adapter
                res = self.rpc(rt, model=model, api_key="KEY-MINE")
                self.assertFalse(res["success"])
                self.assertIn("base_url", res["error"])
                self.assertIs(rt.adapter, before)
        rt = self.start(*CLAUDE_AT_COMPANY)
        self.assertTrue(self.rpc(rt, model="x", api_key="KEY-MINE", base_url=COMPANY)["success"])
        self.assertEqual(self.asked(rt), (COMPANY, "KEY-MINE", "x"))
        rt = self.start()
        self.assertTrue(self.rpc(rt, model="anthropic/x", api_key="KEY-MINE")["success"])
        self.assertEqual(self.asked(rt), (CLAUDE_AT, "KEY-MINE", "x"))


class TestStart(Talk):
    def test_what_works_today(self) -> None:
        for args, kind, at in (
            ((), "HeliosAdapter", "http://127.0.0.1:8010"),
            (("--model", "gpt-6"), "HeliosAdapter", "http://127.0.0.1:8010"),
            (("--model", "claude-opus-5-6"), "HeliosAdapter", "http://127.0.0.1:8010"),
            (AT_HOME, "OpenAIFallbackAdapter", HOME),
            (("--model", "openai/gpt-6"), "OpenAIFallbackAdapter", OPENAI_AT),
            (("--model", "anthropic/x"), "AnthropicAdapter", CLAUDE_AT),
            (("--adapter", "gemini"), "GeminiAdapter", GEMINI_AT),
            (("--model", "google/gemma-4-E4B-it"), "GeminiAdapter", GEMINI_AT),
            (("--model", "llama_cpp/x"), "LlamaCppAdapter", HOME),
        ):
            with self.subTest(args):
                adapter = self.start(*args).adapter
                self.assertEqual((type(adapter).__name__, adapter.base_url), (kind, at))

    def test_a_typed_address_is_used(self) -> None:
        self.assertEqual(self.start("--model", "openai/x", "--backend", "http://127.0.0.1:8010").adapter.base_url, "http://127.0.0.1:8010")

    def test_a_name_of_the_gateway_stays_whole(self) -> None:
        for name, want in (("openai/gpt-6", "openai/gpt-6"), ("anthropic/x", "x"), ("anthropic", CLAUDE)):
            self.assertEqual(self.start("--adapter", "anthropic", "--model", name, "--backend", COMPANY).adapter.default_model, want)

    def test_the_oracle(self) -> None:
        for args, at, model in (
            (("gpt-4o",), OPENAI_AT, "gpt-4o"), (("openai/gpt-4o",), OPENAI_AT, "gpt-4o"), (("anthropic",), CLAUDE_AT, CLAUDE),
            (("anthropic/x",), CLAUDE_AT, "x"), (("google/gemini-x",), GEMINI_AT, "gemini-x"), (("llama_cpp/x",), HOME, "x"),
            (("openai/gpt-6", "--oracle-backend", COMPANY), COMPANY, "openai/gpt-6"), (("google/gemma-3", "--oracle-backend", COMPANY), COMPANY, "google/gemma-3"),
            (("company-claude", "--oracle-backend", COMPANY), COMPANY, "company-claude"),
        ):
            with self.subTest(args):
                oracle = self.start("--oracle-model", *args).oracle_adapter
                self.assertEqual((oracle.base_url, oracle.default_model), (at, model))

    def test_only_a_person_names_a_service(self) -> None:
        for spec in ("b", "gpt-6", "Qwen/Qwen4-35B"):
            with self.assertRaisesRegex(ValueError, "Unsupported provider"):
                create_adapter_from_spec(spec)
            self.assertEqual(create_adapter_from_spec(spec, base_url=HOME).base_url, HOME)

    def test_the_oracle_of_the_daemon(self) -> None:
        for spec, at in (("gpt-4o", OPENAI_AT), ("anthropic/x", COMPANY)):
            with mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": COMPANY}), self.caught():
                args = kvdeckd.build_kvdeckd_arg_parser().parse_args(
                    ["--workspace", str(self.ws), "--backend", HOME, "--no-session", "--no-time-machine", "--oracle-model", spec])
                rt, daemon = kvdeckd.build_daemon_from_args(args)
                self.addCleanup(rt.close)
                self.assertEqual(rt.oracle_adapter.base_url, at)
                self.assertIn(f"/ask goes to {at}", rt.where_text_goes())

    def test_a_word_for_a_number(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            cli.build_arg_parser().parse_args(["--max-tokens", "abc"])
        self.assertIn("a whole number is needed, not 'abc'", err.getvalue())


class TestTheVariablesOfTheirOwnTools(Talk):
    def test_used_when_no_address_is_named(self) -> None:
        for service, variable, key in (("anthropic", "ANTHROPIC_BASE_URL", "KEY-CLAUDE"), ("gemini", "GOOGLE_GEMINI_BASE_URL", "KEY-GEMINI")):
            with self.subTest(service), mock.patch.dict(os.environ, {variable: f"{COMPANY}/"}):
                rt = self.start("--adapter", service)
                self.assertEqual(self.asked(rt)[:2], (COMPANY, key))
                self.assertEqual(rt.where_text_goes(), f"Questions go to {COMPANY} ({variable}).")
                self.assertEqual(self.start("--oracle-model", f"{service}/x").oracle_adapter.base_url, COMPANY)
                self.assertEqual(self.start("--adapter", service, "--backend", HOME).adapter.base_url, HOME)
                rt = self.start(*AT_HOME)
                self.assertIn(f"Questions now go to {COMPANY}.", self.model(rt, f"{service}/x"))

    def test_the_start_line(self) -> None:
        for args, want in ((("--adapter", "anthropic"), f"Questions go to {COMPANY} (ANTHROPIC_BASE_URL)."), (AT_HOME, "")):
            with mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": COMPANY}), self.caught():
                out = io.StringIO()
                KVDeckTUI(self.start(*args), stdin=io.StringIO(""), stdout=out, ansi=False).run_repl()
                self.assertEqual("Questions go" in out.getvalue(), bool(want))
                self.assertIn(want, out.getvalue())
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    cli.main(["--workspace", str(self.ws), "--no-session", *args, "-p", "Hi"], stdin=io.StringIO(""), stdout=io.StringIO())
                self.assertIn(want, err.getvalue())


class TestRedirect(Talk):
    def test_the_key_does_not_go_along(self) -> None:
        got: list[str] = []

        class Sends(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_GET(self) -> None:
                if "elsewhere" in self.path:
                    got.append(self.path)
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_address[1]}/elsewhere?token=1")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.do_GET()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Sends)
        Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        at = f"http://127.0.0.1:{server.server_address[1]}"
        for service in ("anthropic", "gemini"):
            rt = self.start("--adapter", service, "--backend", at)
            rt.adapter.health()
            out = io.StringIO()
            cli.run_one_shot(rt, "Hi", stdout=out, stderr=out)
            self.assertIn(f"It sends on to http://localhost:{server.server_address[1]}/elsewhere. KVDeck does not follow", out.getvalue())
        self.assertEqual(got, [])
        m = StudioWay.manager(mock.Mock(config=self.state / "c"))
        for provider in ("anthropic", "openai_compat"):
            m.update_config({"enable_cloud_models": True, "provider": provider, "base_url": f"{at}/v1/messages", "api_key": "KEY-MINE"})
            with self.assertRaises(RuntimeError):
                m.execute_cloud_chat(provider=provider, model="x", messages=[{"role": "user", "content": "Hi"}])
        self.assertEqual(got, [])


class TestEnd(Talk):
    def test_a_whole_answer_without_a_reason(self) -> None:
        def no_reason(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [r for r in rows if r.get("type") != "message_delta"]

        for rows, whole in ((no_reason, True), (lambda rows: no_reason(rows)[:-1], False)):
            self.service.edit_rows = rows
            self.service.replies = [["Four."]]
            out = io.StringIO()
            cli.run_one_shot(self.start("--adapter", "anthropic", "--model", CLAUDE, "--backend", self.service.url), "Hi", stdout=out, stderr=out)
            self.assertIn("Four.", out.getvalue())
            self.assertEqual("broke off" in out.getvalue(), not whole)


class TestStudio(StudioWay):
    def test_a_withdrawn_answer_is_shown_but_not_kept(self) -> None:
        at = self.studio()
        self.service.claude.stop, self.service.replies = {"stop_reason": "refusal"}, [["HALF-WITHDRAWN"]]
        got = self.ask_studio(at, text="first question")
        self.assertEqual(got["content"], {"delta": "HALF-WITHDRAWN"})
        self.assertIn("not kept in this conversation", got["card_full"]["text"])
        self.assertEqual([got["done"][k] for k in ("persisted",)] + [got["done"][k]["persisted"] for k in ("turn", "receipt")], [False] * 3)
        self.service.claude.stop, self.service.replies = {}, [["ok"], ["ok"]]
        self.assertTrue(self.ask_studio(at, text="second")["done"]["persisted"])
        sent = json.dumps(self.service.requests[-1][1])
        self.assertNotIn("HALF-WITHDRAWN", sent)
        self.assertNotIn("first question", sent)
        self.ask_studio(at, text="third")
        self.assertIn("second", json.dumps(self.service.requests[-1][1]))

    def test_the_variable(self) -> None:
        """It counts for a key from the environment. The page shows the address that is asked."""
        with mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": COMPANY, "ANTHROPIC_API_KEY": "KEY-CLAUDE"}):
            self.manager().update_config({"enable_cloud_models": True})
            self.assertEqual(self.asks(), (f"{COMPANY}/v1/messages", COMPANY, "KEY-CLAUDE"))
            m = self.manager()
            m.update_config({"provider": "anthropic", "base_url": f"{HOME}/v1/messages"})
            self.assertEqual(m.get_public_state()["providers"]["anthropic"]["base_url"], f"{HOME}/v1/messages")

    def asks(self) -> tuple[str, str, str]:
        """The address on the page, the one that is asked, and the key that goes there."""
        m, out = self.manager(), []

        def catch(_: Any, req: Any, *a: Any, **k: Any) -> Any:
            if req.data and b"SECRET-TEXT" in req.data:  # a thread that another test has left may ask something too
                out.append((req.full_url.removesuffix("/v1/messages"), req.get_header("X-api-key")))
            raise urllib.error.URLError("caught")

        with mock.patch("urllib.request.OpenerDirector.open", catch), self.assertRaises(RuntimeError):
            m.execute_cloud_chat(provider="anthropic", model="x", messages=[{"role": "user", "content": "SECRET-TEXT"}])
        return (m.get_public_state()["providers"]["anthropic"]["base_url"], *out[0])

    def test_a_saved_key_stays_with_its_address(self) -> None:
        mine = {"enable_cloud_models": True, "provider": "anthropic", "api_key": "KEY-MINE"}
        company, official = {"ANTHROPIC_BASE_URL": COMPANY}, self.service.url
        self.manager().update_config(mine)
        with mock.patch.dict(os.environ, company):
            self.assertEqual(self.asks(), (f"{official}/v1/messages", official, "KEY-MINE"))
            self.manager().update_config(mine)  # saved with the variable set: the page shows the official address
            self.assertEqual(self.asks(), (f"{official}/v1/messages", official, "KEY-MINE"))
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "KEY-CLAUDE"}):
                self.assertEqual(self.asks(), (f"{COMPANY}/v1/messages", COMPANY, "KEY-CLAUDE"))
                self.manager().update_config(mine)  # now the company's address stands beside it
            self.assertEqual(self.asks(), (f"{COMPANY}/v1/messages", COMPANY, "KEY-MINE"))
        self.assertEqual(self.asks(), (f"{COMPANY}/v1/messages", COMPANY, "KEY-MINE"))
        self.manager().update_config({"provider": "anthropic", "base_url": f"{HOME}/v1/messages"})
        self.assertEqual(self.asks(), (f"{HOME}/v1/messages", HOME, "KEY-MINE"))

    def test_a_refusal_says_why_the_variable_did_not_count(self) -> None:
        self.manager().update_config({"enable_cloud_models": True, "provider": "anthropic", "api_key": "KEY-MINE"})

        def refuse(_: Any, req: Any, *a: Any, **k: Any) -> Any:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": {"message": "invalid x-api-key"}}'))

        for variable, said in (({"ANTHROPIC_BASE_URL": COMPANY}, True), ({}, False)):
            with self.subTest(variable), mock.patch.dict(os.environ, variable), mock.patch("urllib.request.OpenerDirector.open", refuse), \
                    self.assertRaises(RuntimeError) as caught:
                self.manager().execute_cloud_chat(provider="anthropic", model="x", messages=[{"role": "user", "content": "Hi"}])
            self.assertIn("invalid x-api-key", str(caught.exception))
            self.assertEqual("ANTHROPIC_BASE_URL counts for a key in ANTHROPIC_API_KEY" in str(caught.exception), said)

    def test_a_name_leads_to_no_service(self) -> None:
        """Studio needs more than a name: the service's word with a colon, cloud models turned on, and a key."""
        at = self.studio()
        for name in ("claude-opus-5-6", "anthropic/claude-opus-5-6", "openai/gpt-6", "gpt-6", "gemini-3.8-flash"):
            self.ask_studio(at, model=name, cloud_provider="")
        self.assertEqual(self.service.requests, [])

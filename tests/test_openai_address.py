"""Where OpenAI's key goes: not along with a redirect, to the address in OPENAI_BASE_URL, and `kvdeck chat` asks the service that is typed.

No request leaves this computer: it is caught, or goes to a small server here. No network, no key, no GPU.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any
from unittest import mock

from test_where_text_goes import AT_HOME, CLAUDE_AT, COMPANY, GEMINI_AT, HOME, OPENAI_AT, Talk

from kvlink.os_core import backend_discovery, cli, kvdeckd
from kvlink.os_core.backend_discovery import DiscoveredBackend
from kvlink.studio import cloud_models
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.cloud_providers import CloudProviderManager

VARIABLE = {"OPENAI_BASE_URL": f"{COMPANY}/v1"}


class Case(Talk):
    def setUp(self) -> None:
        super().setUp()
        for name in ("OPENAI_BASE_URL", "KVDECK_BACKEND_URL"):
            os.environ.pop(name, None)


class TestRedirect(Case):
    def test_only_a_key_stays(self) -> None:
        got: list[tuple[str, Any]] = []

        class Sends(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_GET(self) -> None:
                name = self.headers["Host"].split(":")[0]
                got.append((f"{name}{self.path}", self.headers["Authorization"]))
                if self.path.startswith("/there"):
                    body = b'{"data": [{"id": "m"}]}\n\ndata: {"choices": [{"delta": {"content": "Four."}, "finish_reason": "stop"}]}\n\n'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body) if "chat" in self.path else body.index(b"\n")))
                    self.end_headers()
                    self.wfile.write(body if "chat" in self.path else body.split(b"\n")[0])
                    return
                self.send_response(302)
                self.send_header("Location", f"{where}/there{self.path}")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.do_GET()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Sends)
        Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        at, other = f"http://127.0.0.1:{port}", f"http://localhost:{port}"
        os.environ.pop("OPENAI_API_KEY")
        for where, key, follows in ((other, "KEY-MINE", False), ("", "KEY-MINE", True), (other, "", True)):
            with self.subTest(where, key=key):
                got.clear()
                adapter = OpenAIFallbackAdapter(base_url=at, api_key=key)
                health = adapter.health()
                self.assertEqual(health["live"], follows)
                out = io.StringIO()
                rt = self.start(*AT_HOME)
                rt.adapter.base_url, rt.adapter.api_key = at, key
                cli.run_one_shot(rt, "Hi", stdout=out, stderr=out)
                self.assertEqual("Four." in out.getvalue(), follows, out.getvalue())
                self.assertEqual(any("there" in path for path, _ in got), follows)
                self.assertFalse([1 for path, sent in got if path.startswith("localhost") and sent])
                if not follows:
                    for said in (health["error"], out.getvalue()):
                        self.assertIn(f"It sends on to {other}/there/v1/", said)
                        self.assertIn("KVDeck does not follow", said)


    def test_the_same_server_means_scheme_and_port_too(self) -> None:
        at = "https://llm.company.example/v1/models"
        req = urllib.request.Request(at, headers={"Authorization": "Bearer KEY-MINE"})
        for to, follows in (
            ("https://llm.company.example/v1/models/", True), ("http://llm.company.example/v1/models", False),
            ("https://llm.company.example:8443/v1/models", False), ("https://llm.company.example@other.example/", False),
            ("https://other.example/v1/models", False),
        ):
            with self.subTest(to):
                self.assertEqual(cloud_models._SameServer().redirect_request(req, None, 302, "Found", {}, to) is not None, follows)


class TestVariable(Case):
    def test_where_nothing_else_is_named(self) -> None:
        with mock.patch.dict(os.environ, VARIABLE):
            for args, want in (
                (("--model", "openai/gpt-6"), COMPANY),
                (("--model", "openai/gpt-6", "--backend", OPENAI_AT), OPENAI_AT),
                (("--model", "openai/gpt-6", "--backend", HOME), HOME),
                (AT_HOME, HOME),
                (("--adapter", "openai", "--model", "a"), "http://127.0.0.1:8010"),
            ):
                with self.subTest(args):
                    rt = self.start(*args)
                    self.assertEqual(self.asked(rt)[:2], (want, "KEY-OPENAI"))
                    by_it = f"Questions go to {COMPANY} (OPENAI_BASE_URL)." if want == COMPANY else ""
                    self.assertEqual(rt.where_text_goes(only_by_variable=True), by_it)
            rt = self.start(*AT_HOME)
            self.model(rt, "anthropic/x")
            self.model(rt, "openai/b")
            self.assertEqual(self.asked(rt)[0], HOME)  # the address that was named for it
            rt = self.start("--adapter", "anthropic")
            self.assertIn(f"Questions now go to {COMPANY}.", self.model(rt, "openai/b"))

    def test_the_usual_address_in_it(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": f"{OPENAI_AT}/v1/"}):
            rt = self.start("--model", "openai/gpt-6")
            self.assertEqual((self.asked(rt)[0], rt.where_text_goes(only_by_variable=True)), (OPENAI_AT, ""))

    def test_a_server_at_home_in_it(self) -> None:
        """Said when the variable has decided it, and only then."""
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": f"{HOME}/v1"}):
            self.assertEqual(self.start(*AT_HOME).where_text_goes(), "")
            self.assertEqual(self.start("--model", "openai/a").where_text_goes(), f"Questions go to {HOME} (OPENAI_BASE_URL).")

    def test_the_oracle(self) -> None:
        for name in ("gpt-6", "openai/gpt-6"):
            for more, variable, want in (((), VARIABLE, COMPANY), ((), {}, OPENAI_AT), (("--oracle-backend", OPENAI_AT), VARIABLE, OPENAI_AT)):
                with self.subTest(name, more=more), mock.patch.dict(os.environ, variable):
                    rt = self.start("--backend", HOME, "--oracle-model", name, *more)
                    self.assertEqual((rt.oracle_adapter.base_url, rt.oracle_adapter.default_model), (want, "gpt-6"))
            with mock.patch.dict(os.environ, VARIABLE), self.caught():
                args = kvdeckd.build_kvdeckd_arg_parser().parse_args(
                    ["--workspace", str(self.ws), "--backend", HOME, "--no-session", "--no-time-machine", "--oracle-model", name])
                rt, _ = kvdeckd.build_daemon_from_args(args)
                self.addCleanup(rt.close)
                self.assertIn(f"/ask goes to {COMPANY} (OPENAI_BASE_URL).", rt.where_text_goes())

    def test_a_key_typed_for_ask(self) -> None:
        """It goes where the help says, not to an address that another program's variable names."""
        for name in ("gpt-6", "openai/gpt-6"):
            for more, want in (((), OPENAI_AT), (("--oracle-backend", COMPANY), COMPANY)):
                with self.subTest(name, more=more), mock.patch.dict(os.environ, VARIABLE):
                    oracle = self.start("--backend", HOME, "--oracle-model", name, "--oracle-api-key", "KEY-MINE", *more).oracle_adapter
                    self.assertEqual((oracle.base_url, oracle.api_key), (want, "KEY-MINE"))

    def test_studio_asks_the_address_that_it_shows(self) -> None:
        """Its page has a field for the address. A key saved beside the official one stays there when a variable turns up later."""
        at = lambda m: m.get_public_state()["providers"]["openai_compat"]["base_url"]  # noqa: E731
        m = CloudProviderManager(config_dir=self.state / "c", store_mode="file")
        m.update_config({"enable_cloud_models": True, "provider": "openai_compat", "api_key": "KEY-MINE", "base_url": at(m)})
        with mock.patch.dict(os.environ, VARIABLE):
            for env in ("KEY-OPENAI", ""):
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": env}):
                    m = CloudProviderManager(config_dir=self.state / "c", store_mode="file")
                    self.assertEqual(at(m), f"{OPENAI_AT}/v1/chat/completions")
                    with self.caught() as out, self.assertRaises(RuntimeError):
                        m.execute_cloud_chat(provider="openai_compat", model="x", messages=[{"role": "user", "content": "SECRET-TEXT"}])
                    self.assertEqual(out, [(OPENAI_AT, env or "KEY-MINE", "x")])
            m.update_config({"provider": "openai_compat", "base_url": f"{HOME}/v1/chat/completions"})
            self.assertEqual(at(m), f"{HOME}/v1/chat/completions")


class TestChat(Case):
    def chat(self, *args: str, models: Any = ("at-home",), command: Any = ("chat",)) -> tuple[list[tuple[str, str, str]], str]:
        """`kvdeck chat` beside a server at home that the search finds (`models=None`: it finds none): where the question went, and
        what was said about it. (That nobody answers there is said too, and left out here.) `--dry-run` must name the same address and the same model."""
        found = DiscoveredBackend(url=HOME, kind="openai_compat", tier="text_api", reachable=models is not None, models=tuple(models or ()),
                                  default_model=models[0] if models else None, source="auto_probe" if models is not None else "fallback")
        real, err = cli.discover_backend, io.StringIO()
        look = lambda backend, **k: found if (backend or "auto") == "auto" and not os.environ.get("KVDECK_BACKEND_URL") else DiscoveredBackend(  # noqa: E731
            url=os.environ.get("KVDECK_BACKEND_URL") or backend, kind="openai_compat", tier="text_api", reachable=True)
        assert real is backend_discovery.discover_backend
        with mock.patch.object(cli, "discover_backend", look), self.caught() as out, contextlib.redirect_stderr(err):
            cli.main([*command, "--workspace", str(self.ws), "--no-session", *args, "-p", "SECRET-TEXT"], stdin=io.StringIO(""), stdout=io.StringIO())
            if command and out:
                plan = io.StringIO()
                with contextlib.redirect_stderr(io.StringIO()):
                    cli.main(["chat", *args, "--dry-run", "--json", "-p", "SECRET-TEXT"], stdout=plan)
                told = json.loads(plan.getvalue())
                self.assertEqual(told["backend"]["url"], out[0][0])
                if told["model"].startswith("the newest in the list of"):  # a dry run asks nobody
                    self.assertNotIn("--model", args)
                else:
                    self.assertTrue(told["model"].endswith(out[0][2]), told["model"])
                if out[0][0] == HOME and any(a.startswith("openai/") for a in args):
                    self.assertEqual(told["model"], out[0][2])
        return list(dict.fromkeys(out)), err.getvalue().partition("Tried ")[0]

    def test_a_typed_service_wins_over_the_search(self) -> None:
        for args, want in (
            (("--model", "anthropic/claude-sonnet-5-6"), (CLAUDE_AT, "KEY-CLAUDE", "claude-sonnet-5-6")),
            (("--model", "claude/x", "--backend", "auto"), (CLAUDE_AT, "KEY-CLAUDE", "x")),
            (("--model", "gemini/gemini-3.8-flash"), (GEMINI_AT, "KEY-GEMINI", "gemini-3.8-flash")),
            (("--adapter", "anthropic", "--model", "claude-x"), (CLAUDE_AT, "KEY-CLAUDE", "claude-x")),
        ):
            with self.subTest(args):
                went, said = self.chat(*args)
                self.assertEqual(went, [want])
                self.assertIn(f"Questions go to {want[0]}.", said)
        with mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": COMPANY}):
            went, said = self.chat("--model", "anthropic/x")
            self.assertEqual((went[0][0], said), (COMPANY, f"Questions go to {COMPANY} (ANTHROPIC_BASE_URL).\n"))

    def test_openai_in_front_of_a_name(self) -> None:
        """Often only "a server that speaks OpenAI's language": a server at home keeps the question, with the name that it has."""
        both = 'To ask OpenAI: kvdeck --model openai/NAME, without "chat" and without --backend.'
        for command, more in ((("chat",), ()), ((), ("--backend", "auto"))):
            for name, models, asked, said in (
                ("qwen", ("a", "qwen"), "qwen", ""),
                ("qwen", ("a", "openai/qwen", "qwen"), "openai/qwen", ""),
                ("qwen", ("qwen:latest",), "qwen", ""),
                ("gpt-6", ("gpt-6",), "gpt-6", ""),
                ("gpt-oss-20b", ("openai/gpt-oss-20b",), "openai/gpt-oss-20b", ""),
                ("gpt-6", ("a",), "gpt-6", f"The server at {HOME} on this computer is asked; its list of models does not have gpt-6. {both}\n"),
                ("qwen", (), "qwen", f"The server at {HOME} on this computer is asked; its list of models does not have qwen. {both}\n"),
                ("qwen", None, "qwen", f"Nothing goes to OpenAI. {both}\n"),
            ):
                for variable in ({}, VARIABLE) if models is not None else ({},):
                    with self.subTest(name, models=models, command=command, variable=variable), mock.patch.dict(os.environ, variable):
                        went, told = self.chat(*more, "--model", f"openai/{name}", models=models, command=command)
                        self.assertEqual((went, told), ([(HOME, "KEY-OPENAI", asked)], said.replace("NAME", name)))

    def test_openai_without_a_server_at_home(self) -> None:
        for command, more in ((("chat",), ()), ((), ("--backend", "auto"))):
            for name, variable, want in (
                ("gpt-6", {}, OPENAI_AT), ("o4-mini", {}, OPENAI_AT), ("ft:gpt-4o:me", {}, OPENAI_AT),
                ("gpt-6", VARIABLE, COMPANY), ("qwen", VARIABLE, COMPANY),
            ):
                with self.subTest(name, command=command, variable=variable), mock.patch.dict(os.environ, variable):
                    went, told = self.chat(*more, "--model", f"openai/{name}", models=None, command=command)
                    self.assertEqual(went, [(want, "KEY-OPENAI", name)])
                    self.assertIn(f"Questions go to {want}", told)

    def test_an_adapter_alone_is_only_a_language(self) -> None:
        """Several servers for one's own computer speak Claude's language too."""
        for args, models, want in (
            ((), ("at-home",), (HOME, "at-home")), (("--model", "qwen"), ("at-home",), (HOME, "qwen")), (("--model", "qwen"), None, (HOME, "qwen")),
        ):
            with self.subTest(args, models=models):
                went, told = self.chat("--adapter", "anthropic", *args, models=models)
                self.assertEqual((went, told), ([(want[0], "KEY-CLAUDE", want[1])], ""))
        self.assertEqual(self.chat("--adapter", "anthropic", models=None)[0][0][0], CLAUDE_AT)

    def test_everything_else_stays_at_home(self) -> None:
        for name in ("", "at-home", "claude", "claude-sonnet-5-6", "gemini-3.8-flash", "gpt-6", "Qwen/Qwen4-35B", "openai/gpt-oss-20b", "google/gemma-4-E4B-it", "helios/x"):
            with self.subTest(name):
                went, said = self.chat(*(("--model", name) if name else ()))
                self.assertEqual((went[0][0] if went else HOME, said), (HOME, ""))

    def test_a_named_address_stays(self) -> None:
        for name in ("anthropic/x", "openai/x"):
            self.assertEqual(self.chat("--model", name, "--backend", COMPANY)[0][0][0], COMPANY)
            with mock.patch.dict(os.environ, {"KVDECK_BACKEND_URL": COMPANY}):
                self.assertEqual(self.chat("--model", name)[0][0][0], COMPANY)

    def test_the_limit_of_the_model_stays(self) -> None:
        for args, most in (((), 128_000), (("--max-tokens", "70000"), 70_000)):
            sent: list[Any] = []

            def catch(_: Any, req: Any, *a: Any, **k: Any) -> Any:
                sent.append(json.loads(req.data)["max_tokens"])
                raise OSError("caught")

            with mock.patch("urllib.request.OpenerDirector.open", catch), contextlib.redirect_stderr(io.StringIO()), contextlib.suppress(OSError):
                cli.main(["chat", "--workspace", str(self.ws), "--no-session", "--model", "anthropic/claude-sonnet-5-6", *args, "-p", "Hi"],
                         stdin=io.StringIO(""), stdout=io.StringIO())
            self.assertEqual(sent, [most])

    def test_the_plan(self) -> None:
        with mock.patch.object(cli, "discover_backend", side_effect=AssertionError("searched")):
            out = io.StringIO()
            self.assertEqual(cli.main(["chat", "--model", "anthropic/x", "--dry-run", "--json"], stdout=out), 0)
        plan = json.loads(out.getvalue())
        self.assertEqual((plan["backend"]["url"], plan["backend"]["source"], plan["model"]), (CLAUDE_AT, "service", "anthropic/x"))

    def test_auto_without_chat(self) -> None:
        self.assertEqual(self.asked(self.start("--backend", "auto", "--model", "anthropic/x"))[0], CLAUDE_AT)
        with mock.patch.dict(os.environ, {"KVDECK_BACKEND_URL": COMPANY}):
            for model in ("anthropic/x", "openai/gpt-6"):
                self.assertEqual(self.chat("--backend", "auto", "--model", model, command=())[0][0][0], COMPANY)

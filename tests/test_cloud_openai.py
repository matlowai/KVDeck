"""OpenAI's preset model, and what goes to OpenAI's official address and to a server of one's own.

A small HTTP server on this computer stands in for both. It refuses what OpenAI's pages say it refuses. No network, no key.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from kvlink.studio import cloud_models
from kvlink.studio.adapters import OpenAIFallbackAdapter, create_adapter_from_spec
from kvlink.studio.cloud_providers import CloudProviderManager

NEW = "gpt-6-luna"
MODELS = {NEW: 128_000, "gpt-4o-mini": 16_384, "gpt-4-turbo": 4_096}
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}}}]
ASK = [{"role": "user", "content": "What is 2 + 2?"}]


class Pretend(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def answer(self, status: int, kind: str, data: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data.encode())))
        self.end_headers()
        self.wfile.write(data.encode())

    def refuse(self, status: int, message: str, code: str = "") -> None:
        self.answer(status, "application/json", json.dumps({"error": {"message": message, "type": "invalid_request_error", "code": code or None}}))

    def do_GET(self) -> None:
        self.refuse(404, "no list")

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        self.server.raw.append(raw)  # type: ignore[attr-defined]
        self.server.bodies.append(body)  # type: ignore[attr-defined]
        if self.server.official:  # type: ignore[attr-defined]
            model = body["model"]
            if model not in MODELS:
                return self.refuse(404, f"The model `{model}` does not exist or you do not have access to it.", "model_not_found")
            for field in ("max_tokens", "top_k", "min_p", "repetition_penalty", "dpo_scale"):
                if field in body:
                    return self.refuse(400, f"Unsupported parameter: '{field}'")
            if model == NEW:
                if body.get("tools") and body.get("reasoning_effort") != "none":
                    return self.refuse(400, "Function tools need reasoning_effort 'none' here")
                for field in ("temperature", "top_p"):
                    if field in body:
                        return self.refuse(400, f"Unsupported parameter: '{field}'")
            if body["max_completion_tokens"] > MODELS[model]:
                return self.refuse(400, f"max_tokens is too large. This model supports at most {MODELS[model]} completion tokens.")
        if body.get("stream"):
            chunk = {"choices": [{"index": 0, "delta": {"content": "Four."}, "finish_reason": "stop"}]}
            return self.answer(200, "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        self.answer(200, "application/json", json.dumps({"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]}))


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Pretend)
        self.server.bodies, self.server.raw, self.server.official = [], [], True  # type: ignore[attr-defined]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        patched = mock.patch.dict(cloud_models.OFFICIAL_ADDRESSES, {"openai": self.url})
        patched.start()
        self.addCleanup(patched.stop)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY"):
            os.environ.pop(name, None)

    def own_server(self) -> None:
        self.server.official = False  # type: ignore[attr-defined]
        cloud_models.OFFICIAL_ADDRESSES["openai"] = "https://api.openai.com"

    def ask(self, adapter: Any, **more: Any) -> dict[str, Any]:
        events = list(adapter.stream_completion(model_id="auto", messages=ASK, **more))
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "content"), "Four.")
        return events[-1]


class TestAdapter(Case):
    def test_the_preset(self) -> None:
        self.assertEqual(create_adapter_from_spec("openai/", api_key="none").default_model, NEW)
        self.assertEqual(cloud_models.DEFAULT_MODELS["openai"], NEW)

    def test_fields_for_openai(self) -> None:
        done = self.ask(create_adapter_from_spec("openai/", api_key="none"), tools=TOOLS, dpo_scale=0.5)
        self.assertEqual(len(self.server.bodies), 1, "asked more than once")
        body = self.server.bodies[0]
        self.assertEqual(sorted(body), sorted(["model", "messages", "max_completion_tokens", "stream", "stream_options", "tools", "tool_choice", "reasoning_effort"]))
        self.assertEqual((body["max_completion_tokens"], done["max_tokens"], done["dpo_scale_applied"]), (128_000, 128_000, False))

    def test_without_tools_the_model_keeps_its_reasoning(self) -> None:
        self.ask(create_adapter_from_spec("openai/", api_key="none"))
        self.assertNotIn("reasoning_effort", self.server.bodies[-1])

    def test_a_saved_old_name_still_works_until_it_ends(self) -> None:
        done = self.ask(create_adapter_from_spec("openai/gpt-4o-mini", api_key="none"))
        self.assertEqual((done["model"], done["max_tokens"], len(self.server.bodies)), ("gpt-4o-mini", 16_384, 1))
        self.assertNotIn("temperature", self.server.bodies[0])  # no settings of another maker

    def test_a_maximum_that_openai_names(self) -> None:
        adapter = create_adapter_from_spec("openai/gpt-4-turbo", api_key="none")
        self.assertEqual(self.ask(adapter)["max_tokens"], 4_096)
        self.ask(adapter)
        self.assertEqual([b["max_completion_tokens"] for b in self.server.bodies], [128_000, 4_096, 4_096])

    def test_a_retired_model(self) -> None:
        with self.assertRaises(cloud_models.CloudRefusal) as caught:
            list(create_adapter_from_spec("openai/gpt-4o", api_key="none").stream_completion(model_id="auto", messages=ASK))
        self.assertIn("OpenAI does not offer the model gpt-4o any more", str(caught.exception))
        self.assertIn(f"Enter {NEW} instead", str(caught.exception))
        self.assertEqual(caught.exception.instead, f"openai/{NEW}")
        self.assertEqual(len(self.server.bodies), 1)

    def test_a_server_of_ones_own_gets_the_same_bytes(self) -> None:
        self.own_server()
        adapter = OpenAIFallbackAdapter(base_url=self.url, default_model=NEW)
        done = self.ask(adapter, tools=TOOLS, dpo_scale=0.5)
        today = adapter.build_completion_payload("auto", ASK, tools=TOOLS, dpo_scale=0.5)
        self.assertEqual(self.server.raw, [json.dumps(today).encode()])
        self.assertEqual((today["max_tokens"], done["max_tokens"]), (262_144, 262_144))


class TestStudio(Case):
    def setUp(self) -> None:
        super().setUp()
        td = tempfile.TemporaryDirectory(prefix="kvdeck_openai_")
        self.addCleanup(td.cleanup)
        self.config = Path(td.name)

    def manager(self, model: str = "") -> CloudProviderManager:
        if not (self.config / "cloud_settings.json").exists():
            saved = {"version": 2, "enable_cloud_models": True}
            saved["providers"] = {"openai_compat": {"base_url": f"{self.url}/v1/chat/completions", **({"default_model": model} if model else {})}}
            (self.config / "cloud_settings.json").write_text(json.dumps(saved), encoding="utf-8")
        manager = CloudProviderManager(config_dir=self.config, store_mode="file")
        manager.secret_store.set_secret("openai_compat", "none")
        return manager

    def chat(self, manager: CloudProviderManager) -> dict[str, Any]:
        return manager.execute_cloud_chat(provider="openai_compat", model=None, messages=ASK)

    def test_nothing_saved(self) -> None:
        got = self.chat(self.manager())
        self.assertEqual((got["content"], got["model"], got["receipt"]["max_tokens"]), ("Four.", NEW, 128_000))
        self.assertEqual(sorted(self.server.bodies[-1]), ["max_completion_tokens", "messages", "model", "stream"])

    def test_a_saved_name_is_not_changed_and_the_refusal_says_what_to_do(self) -> None:
        manager = self.manager("gpt-4o")
        self.assertEqual(manager.get_public_state()["providers"]["openai_compat"]["default_model"], "gpt-4o")
        with self.assertRaises(RuntimeError) as caught:
            self.chat(manager)
        self.assertIn(f"Enter {NEW} instead", str(caught.exception))
        self.assertIn("OpenAI-Compatible Endpoint", str(caught.exception))
        self.assertEqual(self.server.bodies[-1]["model"], "gpt-4o")

    def test_a_server_of_ones_own_gets_the_same_bytes(self) -> None:
        manager = self.manager("gpt-4o")
        self.own_server()
        self.chat(manager)
        self.assertEqual(self.server.raw, [json.dumps({"model": "gpt-4o", "messages": ASK, "max_tokens": 262_144, "stream": False}).encode()])

    def written(self, version: int = 0, model: str = "gpt-4o-mini", address: str = "", **more: Any) -> None:
        """The file as an older Studio writes it: every preset in it, chosen or not."""
        openai = {"base_url": address or f"{self.url}/v1/chat/completions", "default_model": model}
        saved = {**({"version": version} if version else {}), "enable_cloud_models": True, "providers": {"openai_compat": openai}, **more}
        (self.config / "cloud_settings.json").write_text(json.dumps(saved), encoding="utf-8")

    def loaded(self) -> CloudProviderManager:
        return CloudProviderManager(config_dir=self.config, store_mode="file")

    def name(self, manager: CloudProviderManager, provider: str = "openai_compat") -> str:
        return manager.get_public_state()["providers"][provider]["default_model"]

    def test_the_preset_that_studio_had_saved_is_moved(self) -> None:
        for version in (0, 2):
            with self.subTest(version=version):
                self.written(version, orchestrator_model="openai_compat:gpt-4o-mini", executor_model="openai_compat:gpt-4o")
                state = self.loaded().get_public_state()
                self.assertEqual(state["providers"]["openai_compat"]["default_model"], "")  # nobody has chosen it
                self.assertEqual((state["orchestrator_model"], state["executor_model"]), (f"openai_compat:{NEW}", "openai_compat:gpt-4o"))

    def test_typed_again_after_the_move_it_stays(self) -> None:
        self.written(2)
        self.loaded().update_config({"provider": "openai_compat", "default_model": "gpt-4o-mini"})
        self.assertEqual(self.name(self.loaded()), "gpt-4o-mini")

    def test_an_address_of_ones_own_is_never_touched(self) -> None:
        self.written(2, address="http://127.0.0.1:9/v1/chat/completions")
        manager = self.loaded()
        self.assertEqual(self.name(manager), "gpt-4o-mini")
        manager.update_config({"provider": "openai_compat", "base_url": f"{self.url}/v1/chat/completions"})
        self.assertEqual(self.name(self.loaded()), "gpt-4o-mini")  # the one time has passed

    def test_claudes_move_does_not_run_again(self) -> None:
        old = "claude-3-7-sonnet-latest"
        anthropic = {"default_model": old}
        self.written(2, providers={"anthropic": anthropic, "openai_compat": {"default_model": "gpt-4o-mini"}})
        cloud_models.OFFICIAL_ADDRESSES["openai"] = "https://api.openai.com"
        manager = self.loaded()
        self.assertEqual((self.name(manager, "anthropic"), self.name(manager)), (old, ""))

    def test_a_file_that_an_older_studio_writes_after_the_move(self) -> None:
        # It drops the new version number. The new name stays; its own old preset, written anew, is moved again.
        for model, after in ((NEW, NEW), ("gpt-4o", "gpt-4o"), ("gpt-4o-mini", "")):
            with self.subTest(model):
                self.written(2, model=model)
                self.assertEqual(self.name(self.loaded()), after)

    def test_the_page_has_no_name_of_its_own(self) -> None:
        page = Path(__file__).resolve().parents[1] / "studio_v2" / "modules" / "cloud_providers_ui.js"
        self.assertNotIn("gpt-", page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

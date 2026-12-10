"""Wave 3 Unit & HTTP Tests: Companion KB (`docs_kb`), `.kvb3` Pin & Split-Authority MCP Bridge.

Runs 100% CPU-only (`0 MiB` GPU VRAM) against an ephemeral workspace & state dir.
"""
from __future__ import annotations

import base64
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.docs_kb import CANON_DOCS_PRIMER_ID, CompanionKBIndex
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.mcp_bridge import check_args, translate_data_urls_to_mcp_content
from kvlink.studio.server import StudioHTTPServer


class TestCompanionKBAndMCPHelpers(unittest.TestCase):
    def test_docs_kb_search_sections_pin_and_instruction_stack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb = CompanionKBIndex(db_path=Path(td) / "docs_kb.db")
            try:
                secs = kb.list_sections()
                self.assertGreaterEqual(len(secs), 6)

                res_webmcp = kb.search("chrome://flags/#enable-webmcp-testing")
                self.assertTrue(res_webmcp["ok"])
                self.assertEqual(res_webmcp["scope"], "docs_kb")
                self.assertGreaterEqual(len(res_webmcp["hits"]), 1)

                res_altd = kb.search("Alt+D Screen-Reader")
                self.assertGreaterEqual(len(res_altd["hits"]), 1)

                guide = kb.get_webmcp_guide()
                self.assertEqual(guide["flag_url"], "chrome://flags/#enable-webmcp-testing")
                self.assertTrue(guide["loopback_qualifies"])

                pin = kb.build_kvb3_pin_payload()
                self.assertEqual(pin["primer_id"], CANON_DOCS_PRIMER_ID)
                self.assertEqual(pin["ssd_wear_bytes"], 0)
                self.assertTrue(pin["read_only"])

                stack = kb.build_7layer_instruction_stack({"skinId": "code_ide", "busRevision": 3, "activeBricks": []})
                self.assertEqual(stack["count"], 7)
            finally:
                kb.close()

    def test_self_correcting_check_args_and_data_url_translation(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "tier": {"type": "string", "enum": ["T1", "T2"]},
            },
            "required": ["query"],
        }
        ok, err = check_args(schema, {})
        self.assertFalse(ok)
        self.assertIn("query", err["missing"])
        self.assertIn("hint", err)

        ok2, err2 = check_args(schema, {"query": "hi", "tier": "T9"})
        self.assertFalse(ok2)
        self.assertIn("T1", err2["error"])

        ok3, err3 = check_args(schema, {"query": "webmcp", "tier": "T1"})
        self.assertTrue(ok3)
        self.assertIsNone(err3)

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        blocks = translate_data_urls_to_mcp_content({"ok": True, "dataUrls": [f"data:image/png;base64,{png_b64}"]})
        self.assertEqual(blocks[0]["type"], "text")
        self.assertEqual(blocks[1]["type"], "image")
        self.assertEqual(blocks[1]["mimeType"], "image/png")
        self.assertEqual(blocks[1]["data"], png_b64)


class TestWave3SplitAuthorityMCPAndHTTPRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        (self.ws / "app.py").write_text("def run(): return 42\n", encoding="utf-8")
        (self.ws / ".env").write_text("SECRET_KEY=topsecret\n", encoding="utf-8")
        self.state_dir = Path(self._tmp.name) / "state"
        self.kernel = StudioKernel(
            workspace_root=self.ws,
            adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:1"),
            state_dir=self.state_dir,
        )
        self.srv = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        if self.kernel._docs_kb is not None:
            self.kernel._docs_kb.close()
        self._tmp.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        human: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict | str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if human:
            headers["X-Studio-Human-Token"] = self.kernel.guardrails.human_token
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        if extra_headers:
            headers.update(extra_headers)
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw

    def test_llms_txt_and_kb_http_endpoints(self) -> None:
        code, txt = self._req("GET", "/llms.txt", human=False)
        self.assertEqual(code, 200)
        self.assertIn("studio_help_kb.md", txt)

        code_f, full = self._req("GET", "/llms-full.txt", human=False)
        self.assertEqual(code_f, 200)
        self.assertIn("chrome://flags/#enable-webmcp-testing", full)

        code_s, hits = self._req("GET", "/api/studio/kb/search?q=Thought%20Arcs", human=True)
        self.assertEqual(code_s, 200)
        self.assertTrue(hits["ok"])
        self.assertGreaterEqual(len(hits["hits"]), 1)

        # Agent cannot pin KB brick; human succeeds with 0 B SSD wear
        code_a, _ = self._req("POST", "/api/studio/kb/pin_brick?actor=agent", {}, human=True)
        self.assertEqual(code_a, 403)

        code_h, pinned = self._req("POST", "/api/studio/kb/pin_brick", {}, human=True)
        self.assertEqual(code_h, 200)
        self.assertEqual(pinned["primer_id"], CANON_DOCS_PRIMER_ID)
        self.assertEqual(pinned["ssd_wear_bytes"], 0)

    def test_split_authority_mcp_kb_default_vs_workspace_opt_in(self) -> None:
        # 1. Default read-only kvlink-kb-mcp
        code, init_r = self._req("POST", "/api/studio/mcp", {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(code, 200)
        self.assertEqual(init_r["result"]["serverInfo"]["name"], "kvlink-kb-mcp")

        _, tools_r = self._req("POST", "/api/studio/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_r["result"]["tools"]]
        self.assertIn("kvlink_kb_search", tool_names)
        self.assertNotIn("kvlink_workspace_mount_brick", tool_names)

        # Attempting workspace tool in read-only mode fails cleanly
        _, denied_ws = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": "app.py"}}},
        )
        self.assertTrue(denied_ws["result"]["isError"])
        self.assertIn("WORKSPACE_AUTHORITY_REQUIRED", denied_ws["result"]["content"][0]["text"])

        # Resources include dual HTML + plain-text ui://kvlink/inspector
        _, res_read = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "ui://kvlink/inspector"}},
        )
        mimes = [c["mimeType"] for c in res_read["result"]["contents"]]
        self.assertIn("text/html", mimes)
        self.assertIn("text/plain", mimes)

        # Prompts list & get
        _, p_list = self._req("POST", "/api/studio/mcp", {"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})
        self.assertGreaterEqual(len(p_list["result"]["prompts"]), 4)
        _, p_get = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 6, "method": "prompts/get", "params": {"name": "kvlink-webmcp-setup"}},
        )
        self.assertIn("chrome://flags/#enable-webmcp-testing", p_get["result"]["messages"][0]["content"]["text"])

        # 2. Opt-in kvlink-workspace-mcp (human principal + mode=workspace)
        ws_hdr = {"X-KVLink-MCP-Mode": "workspace"}
        _, init_ws = self._req("POST", "/api/studio/mcp", {"jsonrpc": "2.0", "id": 10, "method": "initialize"}, extra_headers=ws_hdr)
        self.assertEqual(init_ws["result"]["serverInfo"]["name"], "kvlink-workspace-mcp")

        # Denied secret .env is invisible even in workspace mode (Layer-1 Guardrails!)
        _, env_try = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": ".env", "propose": True}}},
            extra_headers=ws_hdr,
        )
        self.assertTrue(env_try["result"]["isError"])

        # if_revision mismatch returns REVISION_CONFLICT
        _, rev_bad = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": "app.py", "if_revision": 999, "dry_run": True}}},
            extra_headers=ws_hdr,
        )
        self.assertTrue(rev_bad["result"]["isError"])
        self.assertIn("REVISION_CONFLICT", rev_bad["result"]["content"][0]["text"])

        # propose / dry_run succeeds with Idempotency-Key replay
        idem_hdr = {**ws_hdr, "Idempotency-Key": "mount-dry-1"}
        _, dry_1 = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": "app.py", "dry_run": True}}},
            extra_headers=idem_hdr,
        )
        self.assertFalse(dry_1["result"]["isError"])
        self.assertTrue(dry_1["result"]["structuredContent"]["proposal_only"])

        _, dry_2 = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "kvlink_workspace_mount_brick", "arguments": {"path": "app.py", "dry_run": True}}},
            extra_headers=idem_hdr,
        )
        self.assertTrue(dry_2["result"].get("replayed"))

        # Single-driver use_page tab lease claim / contention / release
        _, claim_a = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "kvlink_use_page", "arguments": {"action": "claim", "driver_id": "agent_A"}}},
            extra_headers=ws_hdr,
        )
        self.assertTrue(claim_a["result"]["structuredContent"]["ok"])

        _, claim_b = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "kvlink_use_page", "arguments": {"action": "claim", "driver_id": "agent_B"}}},
            extra_headers=ws_hdr,
        )
        self.assertFalse(claim_b["result"]["structuredContent"]["ok"])
        self.assertEqual(claim_b["result"]["structuredContent"]["code"], "TAB_LEASE_HELD")

        _, rel_a = self._req(
            "POST",
            "/api/studio/mcp",
            {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "kvlink_use_page", "arguments": {"action": "release", "driver_id": "agent_A"}}},
            extra_headers=ws_hdr,
        )
        self.assertTrue(rel_a["result"]["structuredContent"]["ok"])


if __name__ == "__main__":
    unittest.main()

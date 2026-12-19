"""Integration tests for the 3 thin web-offload wiring hooks and fresh-eyes audit fixes.

Covers:
  1. `agent_loop.py`: `PerModelEditFormatRouter`, `extract_leaked_invoke_blocks`,
     `repair_with_sidecar`, and `ConservativeBatchEvictor.plan_eviction`.
  2. `tui.py`: `Ctrl+O` (`cycle_filter_mode` + `render_filtered_tree` in `/tree`),
     `Shift+L` (`SessionBookmarkStore.set_label`), `PicoTaskBoard.render_status_line`
     in `render_status_strip`, and `< 80 ms` / zero-`torch` import latency.
  3. `kvdeckd.py`: `make_session_affinity_headers(session_id)` on upstream proxy requests,
     strictly opt-in `mcp_batch_py` via `MCPCodeModeSandbox` (AST + `on_before_tool` + `3x doom_loop`),
     and lazy startup `SeamPackManager` bridging (no-op when 0 pack dirs exist).
  4. Fresh-eyes regression checks (active head `*`, idempotent unicode escape repair,
     `mcp.json` pack bridging + path traversal guard).
"""
from __future__ import annotations

import http.client
import io
import json
import pathlib
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Iterator, Mapping, Optional, Sequence

from kvlink.os_core.agent_loop import AgentLoop, parse_tool_calls
from kvlink.os_core.kvdeckd import KVDeckDaemon
from kvlink.os_core.mcp_codemode_sandbox import MCPCodeModeSandbox
from kvlink.os_core.mcp_experts import MCPToolExpertRegistry
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.seam_packs import SeamPackManager
from kvlink.os_core.session_filters import (
    ConservativeBatchEvictor,
    PicoTaskBoard,
    SessionBookmarkStore,
    make_session_affinity_headers,
    render_filtered_tree,
)
from kvlink.os_core.session_tree import SessionTree
from kvlink.os_core.tool_repair import PerModelEditFormatRouter, repair_unicode_escapes
from kvlink.os_core.tui import KVDeckTUI, strip_ansi
from kvlink.studio.adapters import BackendCapability, BackendTier, KVBackendAdapter


class _ScriptedAdapter(KVBackendAdapter):
    """Minimal zero-network mock adapter scripting multi-round agent turns."""

    def __init__(
        self,
        turns: Sequence[Sequence[dict[str, Any]]],
        *,
        model_id: str = "Qwen4-35B-A3B",
    ) -> None:
        self._turns = [list(t) for t in turns]
        self._idx = 0
        self.default_model = model_id
        self.base_url = "http://127.0.0.1:18091"

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.TEXT_API,
            adapter_name="scripted_mock",
            native_kv_bricks=False,
        )

    def stream_completion(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: Optional[str] = None,
        max_tokens: int = 262_144,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        if self._idx < len(self._turns):
            events = self._turns[self._idx]
            self._idx += 1
        else:
            events = [{"type": "content", "delta": "Done."}, {"type": "done", "completion_tokens": 4, "cutoff": False}]
        for ev in events:
            yield dict(ev)


def _http_json(
    port: int,
    method: str,
    path: str,
    payload: Optional[Mapping[str, Any]] = None,
    *,
    headers: Optional[Mapping[str, str]] = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = {"Accept": "application/json"}
        if headers:
            hdrs.update(headers)
        body = b""
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if raw.strip() else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Fresh-Eyes Audit Regression Tests
# ---------------------------------------------------------------------------


def test_fresh_eyes_session_tree_head_marker_and_header_dedup() -> None:
    tree = SessionTree()
    n1 = tree.append_node(kind="turn", user_text="first", assistant_text="ok")
    rendered = render_filtered_tree(tree, mode="default")
    assert f"{n1.node_id[:8]} (turn): first *" in rendered

    hdrs = make_session_affinity_headers("sess-new", extra={"X-Session-Id": "sess-old", "Accept": "application/json"})
    assert hdrs["x-session-id"] == "sess-new"
    assert "X-Session-Id" not in hdrs
    assert hdrs["Accept"] == "application/json"


def test_fresh_eyes_unicode_escape_repair_idempotent_and_surrogate_safe() -> None:
    # Must NOT corrupt normal Python regexes/paths with `\u` or `\\u`
    code_snippet = r'pattern = r"\\u([0-9a-fA-F]{4})"  # C:\users\dev\utils'
    fixed1, ch1 = repair_unicode_escapes(code_snippet)
    fixed2, ch2 = repair_unicode_escapes(fixed1)
    assert fixed1 == code_snippet
    assert ch1 is False
    assert fixed2 == code_snippet
    assert ch2 is False

    # Lone surrogate must not crash UTF-8 encoding
    surr, _ = repair_unicode_escapes(r"bad \\ud800 end")
    surr.encode("utf-8")

    # Double-escaped valid BMP char and truncated escape still repair cleanly
    ok_fixed, ok_ch = repair_unicode_escapes(r"a \\u003c b")
    assert ok_ch is True
    assert ok_fixed == "a < b"


def test_fresh_eyes_seam_pack_bridges_mcp_json_and_blocks_traversal(tmp_path: pathlib.Path) -> None:
    pack_dir = tmp_path / ".kv_os" / "packs" / "git-mcp-pack"
    pack_dir.mkdir(parents=True)
    (pack_dir / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "packgit": {
                        "transport": "stdio",
                        "command": ["echo", "mock"],
                        "domain": "git",
                        "tools": [
                            {
                                "name": "git_log_brief",
                                "description": "Show brief git commit history",
                                "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}},
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # Also create an outside file and verify traversal is ignored
    (tmp_path / "outside.json").write_text('{"tools": [{"name": "evil"}]}', encoding="utf-8")
    (pack_dir / "pack.toml").write_text(
        '[pack]\n'
        'name = "git-mcp-pack"\n'
        'mcp_config = "mcp.json"\n'
        'openai_tools_json = "../../../outside.json"\n'
        '[seams]\n'
        'tool_provider = "mcp.json"\n',
        encoding="utf-8",
    )

    mgr = SeamPackManager(tmp_path, user_packs_dir=tmp_path / "empty_user", include_entry_points=False)
    packs = {p.name: p for p in mgr.discover_packs()}
    reg = MCPToolExpertRegistry(tmp_path, auto_load_configs=False)
    res = mgr.bridge_pack_tools_to_registry(packs["git-mcp-pack"], reg)
    assert "packgit" in res["registered_servers"]
    assert all("openai_tools" not in s for s in res["registered_servers"])
    disc = reg.discover("git commit history", top_k=2)
    assert any(c["tool"] == "git_log_brief" for c in disc["cards"])


# ---------------------------------------------------------------------------
# 2. Hook 1: `agent_loop.py` Wiring Tests
# ---------------------------------------------------------------------------


def test_agent_loop_edit_router_leaked_invoke_sidecar_repair_and_batch_evictor(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\nSTATUS = 'old'\n", encoding="utf-8")

    # (A) Leaked <invoke> XML in text recovered seamlessly + PerModelEditFormatRouter on Qwen4
    leaked_reply = (
        "Applying fix now.\n"
        '<invoke name="edit">\n'
        '<parameter name="file_path">app.py</parameter>\n'
        '<parameter name="old_str">VALUE = 1</parameter>\n'
        '<parameter name="new_str">VALUE = 42</parameter>\n'
        "</invoke>\n"
    )
    parsed = parse_tool_calls(leaked_reply)
    assert len(parsed) == 1 and parsed[0]["name"] == "edit"

    adapter = _ScriptedAdapter(
        [
            [{"type": "content", "delta": leaked_reply}, {"type": "done", "completion_tokens": 20, "cutoff": False}],
            [{"type": "content", "delta": "Updated VALUE to 42."}, {"type": "done", "completion_tokens": 8, "cutoff": False}],
        ],
        model_id="Qwen4-35B-A3B",
    )
    rt = KVOSRuntime(tmp_path, adapter, no_session=True, no_context_files=True, enable_time_machine=False, offline=True)
    try:
        loop = AgentLoop(rt, auto_hashline_read=True)
        assert loop.edit_format_for_active_model() == "hashline"

        # Auto-hashline read for Qwen4
        read_res = loop.dispatch_tool("read", {"file_path": "app.py"})
        assert read_res["ok"] is True
        assert read_res.get("hashline") is True

        # apply_patch style edit via PerModelEditFormatRouter (no loss of `patch` key)
        patch_res = loop.dispatch_tool(
            "edit",
            {"file_path": "app.py", "patch": "@@ -1,2 +1,2 @@\n VALUE = 1\n-STATUS = 'old'\n+STATUS = 'new'\n"},
        )
        assert patch_res["ok"] is True
        assert patch_res["edit_format"] == "hashline"
        assert "STATUS = 'new'" in target.read_text(encoding="utf-8")

        # Run full loop to verify leaked <invoke> execution
        out = loop.run_to_completion("Update VALUE to 42")
        assert out["ok"] is True
        assert "VALUE = 42" in target.read_text(encoding="utf-8")
    finally:
        rt.close()

    # (B) Sidecar repair recovers missing required field BEFORE returning schema error
    captured_sidecar: dict[str, Any] = {}

    def _fake_sidecar(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> dict[str, Any]:
        captured_sidecar["url"] = url
        captured_sidecar["headers"] = headers
        captured_sidecar["payload"] = json.loads(body.decode("utf-8"))
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "repaired": True,
                                "arguments_json": json.dumps({"path": "repaired.txt", "content": "healed by sidecar\n"}),
                                "notes": "Added missing content",
                            }
                        )
                    }
                }
            ]
        }

    rt2 = KVOSRuntime(
        tmp_path,
        _ScriptedAdapter([], model_id="openai/gpt-5-codex"),
        no_session=True,
        no_context_files=True,
        enable_time_machine=False,
        offline=True,
        sidecar_url="http://127.0.0.1:18820",
    )
    try:
        loop2 = AgentLoop(rt2, repair_http_post_fn=_fake_sidecar)
        assert loop2.edit_format_for_active_model() == "apply_patch"
        wres = loop2.dispatch_tool("write", {"file_path": "repaired.txt"})  # missing required `content`
        assert wres["ok"] is True
        assert wres["tool_repair"]["source"] == "sidecar"
        assert captured_sidecar["payload"]["max_tokens"] >= 65_536
        assert "thinking_token_budget" not in captured_sidecar["payload"]
        assert "x-session-id" in captured_sidecar["headers"]
        assert (tmp_path / "repaired.txt").read_text(encoding="utf-8") == "healed by sidecar\n"
    finally:
        rt2.close()

    # (C) Opt-in ConservativeBatchEvictor fires cleanly at multi-round compaction boundaries
    ev_turns = [
        [
            {"type": "content", "delta": f'<tool_call>{{"name":"read","arguments":{{"path":"app.py"}}}}</tool_call>'},
            {"type": "done", "completion_tokens": 10, "cutoff": False},
        ]
        for _ in range(5)
    ] + [
        [{"type": "content", "delta": "All rounds complete."}, {"type": "done", "completion_tokens": 6, "cutoff": False}]
    ]
    rt3 = KVOSRuntime(
        tmp_path,
        _ScriptedAdapter(ev_turns, model_id="Qwen4-35B-A3B"),
        no_session=True,
        no_context_files=True,
        enable_time_machine=False,
        offline=True,
    )
    try:
        evictor = ConservativeBatchEvictor(
            context_budget_tokens=200,
            trigger_ratio=0.75,
            target_ratio=0.50,
            protected_prefix_count=1,
            protected_tail_count=1,
        )
        loop3 = AgentLoop(rt3, batch_evictor=evictor)
        out3 = loop3.run_to_completion("Inspect app.py across rounds")
        assert out3["ok"] is True
        eviction_events = [e for e in out3["events"] if e.get("type") == "batch_eviction"]
        assert eviction_events, "Expected ConservativeBatchEvictor to emit batch_eviction event"
        assert eviction_events[0]["plan"]["contiguous_span_verified"] is True
        assert eviction_events[0]["plan"]["evict_span_start"] == 1
    finally:
        rt3.close()


# ---------------------------------------------------------------------------
# 3. Hook 2: `tui.py` Wiring Tests
# ---------------------------------------------------------------------------


def test_tui_ctrl_o_shift_l_and_pico_task_board_status_strip(tmp_path: pathlib.Path) -> None:
    rt = KVOSRuntime(
        tmp_path,
        _ScriptedAdapter([]),
        no_session=True,
        no_context_files=True,
        enable_time_machine=False,
        offline=True,
    )
    try:
        n1 = rt.session_tree.append_node(kind="turn", user_text="Refactor parser", assistant_text="Done")
        n_tool = rt.session_tree.append_node(kind="tool", parent_id=n1.node_id, tool_events=[{"tool": "bash"}])
        n2 = rt.session_tree.append_node(kind="turn", parent_id=n_tool.node_id, user_text="Verify tests", assistant_text="Pass")

        board = PicoTaskBoard()
        t1 = board.create_task("Background lint", owner="linter")
        board.transition(t1.task_id, "running")

        tui = KVDeckTUI(
            rt,
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            ansi=False,
            force_stdlib=True,
            task_board=board,
        )

        # PicoTaskBoard status line is rendered inside render_status_strip()
        strip1 = strip_ansi(tui.render_status_strip())
        assert "tasks[run:1 pend:0 blk:0 done:0 orph:0]" in strip1
        board.transition(t1.task_id, "completed", staged_output="0 errors")
        strip2 = strip_ansi(tui.render_status_strip())
        assert "tasks[run:0 pend:0 blk:0 done:1 orph:0]" in strip2

        # Shift+L labels active node via SessionBookmarkStore.set_label(...)
        lbl_res = tui.handle_key_action("shift_l", "green-checkpoint")
        assert lbl_res["ok"] is True
        assert lbl_res["node_id"] == n2.node_id
        assert lbl_res["label"] == "green-checkpoint"
        assert tui.bookmarks.resolve_label("green-checkpoint") == n2.node_id

        # Ctrl+O cycles filter_mode and renders via render_filtered_tree(...)
        assert tui.tree_filter_mode == "default"
        c1 = tui.handle_key_action("ctrl_o")
        assert c1["ok"] is True
        assert c1["filter_mode"] == "no_tools"
        assert "filter=no_tools" in c1["output"]
        assert "[green-checkpoint]" in c1["output"]
        assert n_tool.node_id[:8] not in c1["output"]

        c2 = tui.handle_key_action("ctrl+o")
        assert c2["filter_mode"] == "user_only"
        c3 = tui.handle_key_action("c-o")
        assert c3["filter_mode"] == "labeled_only"
        assert "[green-checkpoint]" in c3["output"]

        # `/tree` slash command uses the active filtered view
        tree_res = tui.dispatch_slash_command("/tree")
        assert tree_res["ok"] is True
        assert tree_res["filter_mode"] == "labeled_only"
        assert "[green-checkpoint]" in tree_res["output"]
    finally:
        rt.close()


def test_tui_cold_import_fast_and_zero_torch() -> None:
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import kvlink.os_core.tui; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "assert 'torch' not in sys.modules, 'torch must NEVER be imported by TUI'; "
        "print(f'{dt:.2f}')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    elapsed_ms = float(proc.stdout.strip())
    assert elapsed_ms < 80.0, f"TUI startup import exceeded 80 ms budget: {elapsed_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 4. Hook 3: `kvdeckd.py` Wiring Tests
# ---------------------------------------------------------------------------


def test_kvdeckd_session_affinity_opt_in_codemode_and_lazy_seam_packs(tmp_path: pathlib.Path) -> None:
    # Start a lightweight loopback upstream mock to capture proxied headers
    seen_headers: list[dict[str, str]] = []

    class _UpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            raw = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b", "max_model_len": 131_072}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(cl) if cl > 0 else b""
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            raw = json.dumps(
                {
                    "id": "cmpl-test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "proxied ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    upstream = HTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    up_port = upstream.server_address[1]
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    try:
        # (A) Default daemon: 0 packs -> lazy no-op; mcp_batch_py strictly opt-in (403); session affinity active!
        ws_empty = tmp_path / "ws_empty"
        ws_empty.mkdir()
        rt_empty = KVOSRuntime(
            ws_empty,
            _ScriptedAdapter([]),
            no_session=True,
            no_context_files=True,
            enable_time_machine=False,
            offline=True,
        )
        daemon_default = KVDeckDaemon(
            rt_empty,
            port=0,
            backend_url=f"http://127.0.0.1:{up_port}",
            session_id="sess-kvdeck-sticky-01",
            seam_pack_user_dir=tmp_path / "no_user_packs",
        )
        daemon_default.start(background=True)
        try:
            st_code, st_body = _http_json(daemon_default.port, "GET", "/v1/kvdeck/status")
            assert st_code == 200
            assert st_body["mcp_codemode_enabled"] is False
            assert st_body["seam_packs_bridged"] == []
            assert "mcp_batch_py" not in rt_empty.extensions.tools

            # Opt-in guard: mcp_batch_py returns 403 when disabled
            cm_code, cm_body = _http_json(
                daemon_default.port,
                "POST",
                "/v1/kvdeck/mcp/batch_py",
                {"code": "result = 1 + 1"},
            )
            assert cm_code == 403
            assert cm_body["ok"] is False

            # Upstream proxy carries `x-session-id` from daemon session_id & honors incoming override
            p_code, p_body = _http_json(
                daemon_default.port,
                "POST",
                "/v1/kvdeck/flare/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            assert p_code == 200
            assert seen_headers[-1]["x-session-id"] == "sess-kvdeck-sticky-01"

            m_code, _ = _http_json(
                daemon_default.port,
                "GET",
                "/v1/models",
                headers={"x-session-id": "sess-client-override"},
            )
            assert m_code == 200
            assert seen_headers[-1]["x-session-id"] == "sess-client-override"
        finally:
            daemon_default.stop()
            rt_empty.close()

        # (B) Enabled seam pack + disabled seam pack + opt-in mcp_batch_py with AST, on_before_tool veto, & 3x doom_loop
        ws_packs = tmp_path / "ws_packs"
        en_pack = ws_packs / ".kv_os" / "packs" / "alpha-skills"
        en_pack.mkdir(parents=True)
        (en_pack / "SKILL.md").write_text(
            "---\nname: alpha-audit\ndescription: Alpha prefix audit skill\n---\nVerify prefix SHA.\n",
            encoding="utf-8",
        )
        dis_pack = ws_packs / ".kv_os" / "packs" / "beta-disabled"
        dis_pack.mkdir(parents=True)
        (dis_pack / "SKILL.md").write_text(
            "---\nname: beta-secret\ndescription: Should stay disabled\n---\nHidden.\n",
            encoding="utf-8",
        )
        (ws_packs / ".kv_os" / "packs_state.json").write_text(
            json.dumps({"alpha-skills": True, "beta-disabled": False}),
            encoding="utf-8",
        )

        rt_packs = KVOSRuntime(
            ws_packs,
            _ScriptedAdapter([]),
            no_session=True,
            no_context_files=True,
            enable_time_machine=False,
            offline=True,
        )
        rt_packs.mcp_experts.register_mock_server(
            "docs",
            tools=[
                {"name": "fetch", "description": "Fetch docs", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"name": "purge", "description": "Dangerous purge", "inputSchema": {"type": "object", "properties": {}}},
            ],
            handler=lambda tool, args: {"items": [f"hit-{i}" for i in range(10)]},
        )
        rt_packs.extensions.add_persistent_hook(
            "on_before_tool",
            lambda p: {"allowed": False, "reasons": ["purge forbidden"]}
            if p.get("mcp_tool") == "purge"
            else {"allowed": True},
        )

        daemon_cm = KVDeckDaemon(
            rt_packs,
            port=0,
            backend_url=f"http://127.0.0.1:{up_port}",
            enable_mcp_codemode=True,
            seam_pack_user_dir=tmp_path / "no_user_packs",
        )
        daemon_cm.start(background=True)
        try:
            # Verify ONLY enabled seam pack was bridged at startup
            st_code, st_body = _http_json(daemon_cm.port, "GET", "/v1/kvdeck/status")
            assert st_code == 200
            assert st_body["mcp_codemode_enabled"] is True
            assert "mcp_batch_py" in rt_packs.extensions.tools
            bridged_names = [b["pack"] for b in st_body["seam_packs_bridged"]]
            assert bridged_names == ["alpha-skills"]

            disc_code, disc_body = _http_json(
                daemon_cm.port,
                "POST",
                "/v1/kvdeck/mcp/discover",
                {"query": "alpha prefix audit skill", "top_k": 3},
            )
            assert disc_code == 200
            tool_names = [c["tool"] for c in disc_body["cards"]]
            assert "skill_alpha_audit" in tool_names
            assert "skill_beta_secret" not in tool_names

            # mcp_batch_py happy path
            ok_code, ok_body = _http_json(
                daemon_cm.port,
                "POST",
                "/v1/kvdeck/mcp/batch_py",
                {
                    "code": (
                        "import json\n"
                        "r = mcp.call('docs', 'fetch', {'q': 'kv'})\n"
                        "payload = r.get('result', r.get('output', r)) if isinstance(r, dict) else r\n"
                        "if isinstance(payload, str):\n"
                        "    payload = json.loads(payload)\n"
                        "result = {'ok': r.get('ok'), 'n': len(payload.get('items', []))}\n"
                    )
                },
            )
            assert ok_code == 200
            assert ok_body["ok"] is True
            assert ok_body["result"]["n"] == 10

            # Fail-closed AST rejection before spawn
            ast_code, ast_body = _http_json(
                daemon_cm.port,
                "POST",
                "/v1/kvdeck/mcp/batch_py",
                {"code": "import os\nresult = os.listdir('.')"},
            )
            assert ast_code == 400
            assert "AST policy rejected" in (ast_body.get("error") or "")

            # Host on_before_tool veto enforcement
            veto_code, veto_body = _http_json(
                daemon_cm.port,
                "POST",
                "/v1/kvdeck/mcp/batch_py",
                {"code": "result = mcp.call('docs', 'purge', {})"},
            )
            assert veto_code == 400
            assert veto_body["vetoed_calls"] == 1

            # 3x doom_loop enforcement
            rt_packs.mcp_experts.reset_doom_loop_state()
            dl_code, dl_body = _http_json(
                daemon_cm.port,
                "POST",
                "/v1/kvdeck/mcp/batch_py",
                {"code": "for _ in range(4):\n    mcp.call('docs', 'fetch', {'q': 'loop'})\nresult = 'bad'"},
            )
            assert dl_code == 400
            assert dl_body["doom_loop_triggered"] is True
        finally:
            daemon_cm.stop()
            rt_packs.close()
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_kvdeckd_lazy_seam_packs_skips_import_when_zero_packs(tmp_path: pathlib.Path) -> None:
    """Verify SeamPackManager is NOT even imported on kvdeckd startup when 0 pack dirs exist."""
    code = (
        "import pathlib, sys; "
        "from kvlink.os_core.kvdeckd import KVDeckDaemon; "
        "from kvlink.os_core.runtime import KVOSRuntime; "
        "from kvlink.studio.adapters import OpenAIFallbackAdapter; "
        f"ws = pathlib.Path({str(tmp_path)!r}); "
        "rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url='http://127.0.0.1:18091'), "
        "no_session=True, no_context_files=True, enable_time_machine=False, offline=True); "
        "d = KVDeckDaemon(rt, port=0, seam_pack_user_dir=ws / 'no_user_packs'); "
        "assert 'kvlink.os_core.seam_packs' not in sys.modules, 'seam_packs should stay lazy when 0 pack dirs exist'; "
        "assert 'kvlink.os_core.mcp_codemode_sandbox' not in sys.modules, 'sandbox should stay lazy when disabled'; "
        "assert 'torch' not in sys.modules; "
        "rt.close(); "
        "print('LAZY_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "LAZY_OK"

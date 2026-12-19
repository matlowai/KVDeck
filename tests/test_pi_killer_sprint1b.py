"""Sprint 1B: Progressive-Disclosure MCP Tool Experts + Fast Lightweight Interactive TUI + Dogfood Harness.

Strictly CPU-only, zero GPU touch, zero network calls:
  1. Progressive-Disclosure MCP (`MCPToolExpertRegistry`, `AgentLoop`, `WorkspaceKVTools`, `kvdeckd`):
     - 50 mock MCP tools across 5 domains (`git`, `database`, `browser`, `docs`, `ops`) produce
       EXACT 0-byte `T0` prefix growth vs 0 MCP tools and > 90% token savings vs flat schema dump.
     - Explicit `T0` SHA-256 invariance across turns even as timestamps, workspace git status,
       and active volatile `T2` MCP Tool Experts change.
     - `mcp_discover` returns top-`k` relevant `ToolExpertCard`s in `< 5 ms` with realistic
       `example_call` payloads (never generic placeholder `"string"`) and deterministic
       `sort_keys=True` serialization.
     - `mcp_call` enforces JSON-schema validation, `ExtensionManager` `on_before_tool` veto gate,
       deterministic `3x` identical-call `doom_loop` detection, head+tail clipping & latency telemetry.
     - `GET /v1/kvdeck/mcp/experts` & `POST /v1/kvdeck/mcp/discover` over loopback `KVDeckDaemon`.
  2. Surgical Workspace Tool Enhancements (`tools.py` + `agent_loop.py`):
     - Silent cosmetic alias normalization (`old_str` -> `old_string`, `path` -> `file_path`, unknown-key stripping).
     - Self-healing multi-match collision errors reporting exact line numbers + surrounding snippets.
     - Opt-in `hashline` (`line:hash| text`) read/edit mode with stale-hash fail-closed diagnostics.
  3. Fast Lightweight Interactive TUI (`KVDeckTUI` + `cli.py`):
     - Subprocess import latency `< 150 ms` with ZERO `torch` import.
     - Live status strip, collapsible `<think>` chunk-safe streaming & `/think` toggle,
       rendered ANSI block cache, strictly inline rendering (zero alt-screen), DEC Mode 2026
       `\\x1b[?2026h`...`\\x1b[?2026l` repaint framing + guaranteed cleanup on exception/interrupt,
       dual-queue steering (`Enter`, `Alt+Enter`, `Escape` restore), mid-turn `Ctrl-C` steer,
       ASCII `/tree`, `/mcp`, `/soul`, `/check`, `/canary`, `/reload`, graceful stdlib fallback,
       and 100% pure non-ANSI `-p` / `--mode json` output.
  4. Dogfood Comparison Harness (`dogfood_compare.py --mock`).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import urllib.request
from typing import Any, Iterator, Mapping, Optional

from kvlink.os_core import (
    DEC_SYNC_END,
    DEC_SYNC_START,
    GateDecision,
    KVDeckDaemon,
    KVOSRuntime,
    KVDeckTUI,
    MCPToolExpertRegistry,
    RenderedBlockCache,
    TIER0_MCP_META_TOOLS,
    ThinkStreamSplitter,
    build_benchmark_mock_mcp_registry,
    compute_line_hash,
    format_ansi_diff_preview,
    format_status_strip,
    normalize_cosmetic_aliases,
    run_dogfood_comparison,
    strip_ansi,
    synchronized_frame,
)
from kvlink.os_core.cli import format_compact_diff_summary, main as os_cli_main
from kvlink.os_core.dogfood_compare import main as dogfood_cli_main
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class _ScriptedMockAdapter:
    """Zero-GPU scripted adapter for deterministic CPU Sprint 1B tests."""

    name = "mock_sprint1b"
    default_model = "mock-qwen4-thinking"
    is_thinking_model = True

    def __init__(self, turns: Optional[list[list[dict[str, Any]]]] = None) -> None:
        self._turns = list(turns or [])
        self.calls: list[dict[str, Any]] = []

    def capabilities(self) -> dict[str, Any]:
        return {"adapter": self.name, "native_kv_bricks": False, "ram_warm_supported": False}

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[list[dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append({"model_id": model_id, "messages": messages or [], "max_tokens": max_tokens, "tools": tools, **kwargs})
        if self._turns:
            events = self._turns.pop(0)
        else:
            events = [
                {"type": "content", "delta": "<think>Quick check.</think>Done."},
                {"type": "done", "prompt_tokens": 64, "completion_tokens": 10, "cutoff": False},
            ]
        for ev in events:
            yield ev


def _populate_50_mcp_tools(
    reg: MCPToolExpertRegistry,
    *,
    call_log: Optional[list[tuple[str, str, dict[str, Any]]]] = None,
) -> None:
    """Register 50 realistic MCP tools across 5 domains (10 tools each) with zero network."""
    domain_defs = [
        ("git_srv", "git", [
            ("git_diff_branch", "Compute unified git diff between branches or commits", ["base_ref", "head_ref"]),
            ("git_create_pr", "Open a pull request on a git repository with title and branch", ["repo", "branch", "title"]),
            ("git_blame_lines", "Inspect git commit blame authorship for a file range", ["path", "start_line"]),
            ("git_log_search", "Search git commit history by author or message regex", ["query"]),
            ("git_stash_list", "List active git stashes in the repository", ["repo"]),
            ("git_tag_release", "Create an annotated git release tag", ["repo", "tag"]),
            ("git_branch_list", "List local and remote git branches", ["repo"]),
            ("git_merge_check", "Dry-run merge conflict check for a git branch", ["branch"]),
            ("git_cherry_pick", "Preview cherry-pick of a commit onto current branch", ["commit"]),
            ("git_issue_triage", "Fetch and label open repository issues", ["repo", "query"]),
        ]),
        ("db_srv", "database", [
            ("postgres_query", "Execute read-only SQL SELECT query against PostgreSQL tables", ["sql", "limit"]),
            ("postgres_explain", "Run EXPLAIN ANALYZE on a PostgreSQL SQL query plan", ["sql"]),
            ("sqlite_inspect_schema", "Inspect SQLite database tables, columns, and indexes", ["database", "table"]),
            ("db_list_migrations", "List applied and pending database schema migrations", ["database"]),
            ("db_table_stats", "Collect row counts and index bloat statistics for a SQL table", ["table"]),
            ("redis_scan_keys", "Scan Redis keyspace prefix patterns safely", ["query", "limit"]),
            ("mysql_slow_queries", "Fetch slowest recent MySQL queries by latency", ["limit"]),
            ("warehouse_partition_info", "Inspect analytical warehouse table partitions", ["table"]),
            ("sql_validate_ddl", "Validate SQL migration DDL statements before apply", ["sql"]),
            ("db_connection_health", "Check database pool latency and active connections", ["database"]),
        ]),
        ("browser_srv", "browser", [
            ("browser_navigate", "Navigate headless Chromium page to a target URL", ["url"]),
            ("browser_click_selector", "Click a DOM element matching a CSS selector", ["selector"]),
            ("browser_screenshot", "Capture full-page or viewport screenshot of current web page", ["url"]),
            ("browser_extract_dom", "Extract structured DOM text and links via CSS selector", ["selector"]),
            ("browser_fill_form", "Populate HTML form input fields on the active page", ["selector", "value"]),
            ("browser_console_logs", "Read browser console errors and warnings", ["limit"]),
            ("browser_network_trace", "Inspect recent HTTP requests made by the browser tab", ["limit"]),
            ("browser_set_viewport", "Resize browser viewport dimensions", ["width", "height"]),
            ("browser_list_tabs", "List open browser tabs and active page URLs", []),
            ("browser_wait_selector", "Wait for a CSS selector to become visible on the page", ["selector"]),
        ]),
        ("docs_srv", "docs", [
            ("docs_search_wiki", "Full-text search across internal markdown wiki and RFC docs", ["query", "limit"]),
            ("docs_read_spec", "Fetch a pinned architecture specification document by path", ["path"]),
            ("docs_list_adrs", "List Architecture Decision Records and status metadata", ["query"]),
            ("docs_changelog_entry", "Inspect release changelog entries and migration notes", ["query"]),
            ("docs_api_reference", "Look up API endpoint reference documentation", ["query"]),
            ("docs_notion_fetch", "Read a Notion knowledge base handbook page", ["id"]),
            ("docs_pdf_outline", "Extract section headings from a technical manual PDF", ["path"]),
            ("docs_readme_lint", "Verify README markdown links and code snippets", ["path"]),
            ("docs_glossary_lookup", "Look up canonical project nomenclature definitions", ["query"]),
            ("docs_confluence_search", "Search Confluence engineering runbooks", ["query"]),
        ]),
        ("ops_srv", "ops", [
            ("ops_k8s_pod_logs", "Fetch tail logs from a Kubernetes pod container", ["pod", "namespace"]),
            ("ops_systemd_status", "Inspect systemd service unit health and uptime", ["service"]),
            ("ops_docker_ps", "List running Docker containers and resource limits", ["limit"]),
            ("ops_prom_query", "Query Prometheus operational latency and memory metrics", ["query"]),
            ("ops_deploy_rollout", "Check Kubernetes deployment rollout status", ["service", "namespace"]),
            ("ops_alertmanager_list", "List active Alertmanager operational alerts", ["limit"]),
            ("ops_ci_pipeline_status", "Inspect CI/CD workflow build and test status", ["branch"]),
            ("ops_terraform_plan", "Inspect Terraform infrastructure drift plan summary", ["path"]),
            ("ops_helm_releases", "List installed Helm chart releases in a cluster", ["namespace"]),
            ("ops_health_probe", "Run HTTP health endpoint probe on a local service", ["url"]),
        ]),
    ]

    for srv_id, dom, items in domain_defs:
        tools: list[dict[str, Any]] = []
        for tname, desc, req_args in items:
            props: dict[str, Any] = {}
            for arg in req_args:
                if arg in ("limit", "start_line", "width", "height"):
                    props[arg] = {"type": "integer", "minimum": 1, "description": f"Numeric {arg}"}
                else:
                    props[arg] = {"type": "string", "description": f"Target {arg} for {tname}"}
            props["verbose"] = {"type": "boolean", "description": "Enable verbose output"}
            tools.append({
                "name": tname,
                "description": desc,
                "domain": dom,
                "inputSchema": {
                    "type": "object",
                    "properties": props,
                    "required": list(req_args),
                    "additionalProperties": False,
                },
            })

        def _make_handler(server_key: str):
            def _handler(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                if call_log is not None:
                    call_log.append((server_key, tool_name, dict(arguments)))
                return {"ok": True, "server": server_key, "tool": tool_name, "arguments": dict(arguments)}
            return _handler

        reg.register_mock_server(srv_id, tools, handler=_make_handler(srv_id), domain=dom)


class TestSprint1BProgressiveMCP(unittest.TestCase):
    """Deliverable 1 + Tweak 1: 3-tier Progressive-Disclosure MCP Tool Experts."""

    def test_50_tools_zero_t0_prefix_growth_and_t0_sha256_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "app.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")

            adapter = _ScriptedMockAdapter()
            rt = KVOSRuntime(ws, adapter, no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)

            # Baseline with 0 MCP tools
            self.assertEqual(rt.mcp_experts.tool_count, 0)
            p_zero = rt.build_two_plane_prompt("Inspect app.py")
            t0_bytes_zero = p_zero.t0_prefix_text.encode("utf-8")
            t0_sha_zero = p_zero.t0_prefix_sha256

            # Register 50 mock MCP tools across 5 domains
            _populate_50_mcp_tools(rt.mcp_experts)
            self.assertEqual(rt.mcp_experts.tool_count, 50)
            self.assertEqual(len(rt.mcp_experts.list_experts()), 5)

            # EXACT 0-byte T0 prefix growth vs 0 MCP tools!
            p_fifty = rt.build_two_plane_prompt("Inspect app.py")
            self.assertEqual(p_fifty.t0_prefix_text.encode("utf-8"), t0_bytes_zero)
            self.assertEqual(p_fifty.t0_prefix_sha256, t0_sha_zero)

            # AgentLoop exposes ONLY the 2 lean Tier-0 meta-tools alongside the 4 core tools (NEVER 54 tools!)
            tool_names = [t["name"] for t in rt.agent_loop.list_tools()]
            self.assertEqual(tool_names, ["read", "write", "edit", "bash", "mcp_discover", "mcp_call"])
            sav = rt.mcp_experts.token_savings_report()
            self.assertEqual(sav["tool_count"], 50)
            self.assertEqual(sav["t0_prefix_growth_bytes"], 0)
            self.assertLessEqual(sav["progressive_tier0_tokens"], 160)
            self.assertGreater(sav["flat_t0_tokens"], 2000)
            self.assertGreater(sav["saved_pct"], 90.0)

            # T0 SHA-256 invariance across turns even as time passes, git status/files change,
            # and different volatile T2 MCP Tool Experts are activated!
            time.sleep(0.01)
            (ws / "untracked_temp_artifact.txt").write_text("dirty workspace file\n", encoding="utf-8")
            disc_db = rt.mcp_experts.discover("postgres sql query explain table", top_k=4)
            self.assertTrue(disc_db["ok"])
            self.assertFalse(disc_db["t0_prefix_invalidated"])
            p_turn2 = rt.build_two_plane_prompt("Run SQL query on jobs table")
            self.assertEqual(p_turn2.t0_prefix_sha256, t0_sha_zero)

            disc_ops = rt.mcp_experts.discover("kubernetes pod logs systemd service", top_k=4)
            self.assertTrue(disc_ops["ok"])
            p_turn3 = rt.build_two_plane_prompt("Check kvdeckd service logs")
            self.assertEqual(p_turn3.t0_prefix_sha256, t0_sha_zero)

    def test_discover_under_5ms_realistic_example_call_and_deterministic_sort_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = MCPToolExpertRegistry(Path(td), auto_load_configs=False)
            _populate_50_mcp_tools(reg)

            # Warm index once, then verify sub-5ms discovery across 50 tools
            res1 = reg.discover("postgres sql select query table", top_k=4)
            res2 = reg.discover("postgres sql select query table", top_k=4)
            self.assertTrue(res1["ok"])
            self.assertEqual(len(res1["cards"]), 4)
            self.assertLess(res2["latency_ms"], 5.0, f"mcp_discover took {res2['latency_ms']} ms (>= 5 ms)")
            self.assertEqual(res1["cards"][0]["domain"], "database")
            self.assertIn("postgres", res1["cards"][0]["tool"])

            # Deterministic sort_keys=True T2 card serialization
            self.assertEqual(res1["t2_card_block"], res2["t2_card_block"])

            # Every card has a realistic example_call — NEVER placeholder "string"!
            for card in res1["cards"]:
                ex = card["example_call"]
                self.assertEqual(ex["server"], card["server"])
                self.assertEqual(ex["tool"], card["tool"])
                self.assertIsInstance(ex["arguments"], dict)
                for k, v in ex["arguments"].items():
                    self.assertNotEqual(v, "string", f"Placeholder 'string' leaked for {card['tool']}.{k}")
                self.assertIn("example_call:", res1["t2_card_block"])

            # Domain filter scopes cleanly
            git_res = reg.discover("branch diff", domain="git", top_k=3)
            self.assertEqual(len(git_res["cards"]), 3)
            self.assertTrue(all(c["domain"] == "git" for c in git_res["cards"]))

    def test_mcp_call_validation_veto_gate_doom_loop_and_head_tail_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            adapter = _ScriptedMockAdapter()
            rt = KVOSRuntime(ws, adapter, no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)

            call_log: list[tuple[str, str, dict[str, Any]]] = []
            _populate_50_mcp_tools(rt.mcp_experts, call_log=call_log)

            # 1) Schema validation blocks missing required arg & wrong type BEFORE invoking handler
            bad_missing = rt.agent_loop.dispatch_tool(
                "mcp_call",
                {"server": "db_srv", "tool": "postgres_query", "arguments": {"limit": 10}},
            )
            self.assertFalse(bad_missing["ok"])
            self.assertTrue(any("sql" in e for e in bad_missing["validation_errors"]))
            self.assertEqual(len(call_log), 0)

            bad_type = rt.agent_loop.dispatch_tool(
                "mcp_call",
                {"server": "db_srv", "tool": "postgres_query", "arguments": {"sql": "SELECT 1", "limit": True}},
            )
            self.assertFalse(bad_type["ok"])
            self.assertTrue(any("limit" in e for e in bad_type["validation_errors"]))
            self.assertEqual(len(call_log), 0)

            # 2) ExtensionManager `on_before_tool` veto gate blocks mcp_call BEFORE execution
            rt.extensions.add_persistent_hook(
                "on_before_tool",
                lambda payload: GateDecision(allowed=False, action="veto", reasons=["Blocked dangerous SQL"])
                if payload.get("qualified_name") == "mcp.db_srv.postgres_query"
                and "DROP" in str((payload.get("arguments") or {}).get("sql", ""))
                else GateDecision(allowed=True),
                source="sql_guard",
            )
            vetoed = rt.agent_loop.dispatch_tool(
                "mcp_call",
                {"server": "db_srv", "tool": "postgres_query", "arguments": {"sql": "DROP TABLE jobs", "limit": 5}},
            )
            self.assertFalse(vetoed["ok"])
            self.assertTrue(vetoed["vetoed"])
            self.assertIn("Blocked dangerous SQL", vetoed["reasons"])
            self.assertEqual(len(call_log), 0)

            # Direct WorkspaceKVTools.mcp_call ALSO enforces on_before_tool veto gate!
            vetoed_direct = rt.tools.mcp_call("db_srv", "postgres_query", {"sql": "DROP TABLE users", "limit": 5})
            self.assertFalse(vetoed_direct["ok"])
            self.assertTrue(vetoed_direct["vetoed"])
            self.assertEqual(len(call_log), 0)

            # 3) Deterministic 3x identical-call doom_loop detector
            args_same = {"sql": "SELECT 1", "limit": 5}
            r1 = rt.agent_loop.dispatch_tool("mcp_call", {"server": "db_srv", "tool": "postgres_query", "arguments": args_same})
            r2 = rt.agent_loop.dispatch_tool("mcp_call", {"server": "db_srv", "tool": "postgres_query", "arguments": args_same})
            r3 = rt.agent_loop.dispatch_tool("mcp_call", {"server": "db_srv", "tool": "postgres_query", "arguments": args_same})
            self.assertTrue(r1["ok"])
            self.assertTrue(r2["ok"])
            self.assertFalse(r3["ok"])
            self.assertTrue(r3["doom_loop"])
            self.assertTrue(r3["vetoed"])
            self.assertEqual(r3["consecutive_identical_calls"], 3)
            self.assertEqual(len(call_log), 2)  # 3rd identical call was blocked BEFORE hitting transport!

            # Changing arguments breaks the doom loop cleanly
            r4 = rt.agent_loop.dispatch_tool(
                "mcp_call",
                {"server": "db_srv", "tool": "postgres_query", "arguments": {"sql": "SELECT 2", "limit": 5}},
            )
            self.assertTrue(r4["ok"])
            self.assertEqual(len(call_log), 3)

            # 4) Head+tail output clipping & latency telemetry
            huge_body = "HEAD_MARKER_" + ("x" * 10_000) + "_TAIL_MARKER"
            rt.mcp_experts.register_mock_server(
                "huge_srv",
                [{"name": "dump_log", "description": "Dump large log", "inputSchema": {"type": "object", "properties": {}}}],
                handler=lambda _t, _a: {"ok": True, "raw_text": huge_body},
                domain="ops",
            )
            clipped_res = rt.tools.mcp_call("huge_srv", "dump_log", {}, max_output_chars=1200)
            self.assertTrue(clipped_res["ok"])
            self.assertTrue(clipped_res["clipped"])
            self.assertIn("HEAD_MARKER_", clipped_res["output"])
            self.assertIn("_TAIL_MARKER", clipped_res["output"])
            self.assertGreaterEqual(clipped_res["latency_ms"], 0.0)
            telem = rt.mcp_experts.telemetry()
            self.assertGreaterEqual(telem["calls_doom_loop"], 1)

    def test_mcp_json_loading_slash_command_and_kvdeckd_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            cfg_dir = ws / ".kv_os"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "mcp.json").write_text(
                json.dumps({
                    "mcpServers": {
                        "git_local": {
                            "command": "echo",
                            "args": ["noop"],
                            "domain": "git",
                            "tools": [
                                {
                                    "name": "git_status_fast",
                                    "description": "Read repository git status",
                                    "inputSchema": {"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]},
                                }
                            ],
                        }
                    }
                }),
                encoding="utf-8",
            )
            adapter = _ScriptedMockAdapter()
            rt = KVOSRuntime(ws, adapter, no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)

            # Loaded from .kv_os/mcp.json without spawning any subprocess
            self.assertEqual(rt.mcp_experts.tool_count, 1)
            cmd_list = rt.handle_slash_command("/mcp list")
            self.assertTrue(cmd_list["ok"])
            self.assertIn("git_local", cmd_list["output"])

            cmd_disc = rt.handle_slash_command("/mcp discover git status")
            self.assertTrue(cmd_disc["ok"])
            self.assertEqual(cmd_disc["matched"], 1)

            cmd_reload = rt.handle_slash_command("/mcp reload")
            self.assertTrue(cmd_reload["ok"])

            # Verify kvdeckd GET /v1/kvdeck/mcp/experts & POST /v1/kvdeck/mcp/discover over loopback HTTP
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0).start(background=True)
            self.addCleanup(daemon.stop)

            code_e, body_e = _http_json(f"{daemon.url}/v1/kvdeck/mcp/experts")
            self.assertEqual(code_e, 200)
            self.assertTrue(body_e["ok"])
            self.assertEqual(len(body_e["tier0_meta_tools"]), 2)
            self.assertEqual(body_e["token_savings"]["tool_count"], 1)

            code_d, body_d = _http_json(
                f"{daemon.url}/v1/kvdeck/mcp/discover",
                method="POST",
                payload={"query": "git status", "top_k": 3},
            )
            self.assertEqual(code_d, 200)
            self.assertTrue(body_d["ok"])
            self.assertEqual(body_d["cards"][0]["tool"], "git_status_fast")


class TestSprint1BToolEnhancements(unittest.TestCase):
    """Tweak 2: Alias normalization, self-healing edit collisions, opt-in hashline read/edit."""

    def test_silent_cosmetic_alias_normalization_and_unknown_key_stripping(self) -> None:
        pi_norm = normalize_cosmetic_aliases(
            "edit",
            {"path": "foo.py", "old_str": "x = 1", "new_str": "x = 2", "rogue_hint": "drop_me"},
            style="pi",
        )
        self.assertEqual(pi_norm, {"file_path": "foo.py", "old_string": "x = 1", "new_string": "x = 2"})

        kv_norm = normalize_cosmetic_aliases(
            "edit",
            {"file_path": "foo.py", "old_str": "x = 1", "new_string": "x = 2", "extra_noise": 99},
            style="kvdeck",
        )
        self.assertEqual(kv_norm, {"path": "foo.py", "old_text": "x = 1", "new_text": "x = 2"})

        # End-to-end via AgentLoop.dispatch_tool with alias keys + junk key
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "foo.py").write_text("x = 1\n", encoding="utf-8")
            rt = KVOSRuntime(ws, _ScriptedMockAdapter(), no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)

            res = rt.agent_loop.dispatch_tool(
                "edit",
                {"file_path": "foo.py", "old_str": "x = 1", "new_str": "x = 42", "unused_param": True},
            )
            self.assertTrue(res["ok"])
            self.assertEqual((ws / "foo.py").read_text(encoding="utf-8"), "x = 42\n")

    def test_self_healing_edit_collision_and_hashline_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src = (
                "def first():\n"
                "    return 0\n"
                "\n"
                "def second():\n"
                "    return 0\n"
            )
            (ws / "dup.py").write_text(src, encoding="utf-8")
            rt = KVOSRuntime(ws, _ScriptedMockAdapter(), no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)

            # Multi-match collision reports exact line numbers & surrounding snippets!
            with self.assertRaises(ValueError) as ctx:
                rt.tools.edit("dup.py", "return 0", "return 1")
            msg = str(ctx.exception)
            self.assertIn("lines 2-2", msg)
            self.assertIn("lines 5-5", msg)
            self.assertIn("def first():", msg)
            self.assertIn("def second():", msg)

            # Opt-in hashline read renders `line:hash| text`
            rd = rt.tools.read("dup.py", hashline=True)
            self.assertTrue(rd["ok"])
            self.assertTrue(rd["hashline"])
            h5 = compute_line_hash("    return 0")
            self.assertIn(f"5:{h5}|     return 0", rd["snippet"])

            # Valid hashline edit updates ONLY line 5
            ed = rt.tools.edit_hashline("dup.py", [{"anchor": f"5:{h5}", "new_text": "    return 99"}])
            self.assertTrue(ed["ok"])
            self.assertTrue(ed["hashline"])
            lines_after = (ws / "dup.py").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines_after[1], "    return 0")
            self.assertEqual(lines_after[4], "    return 99")

            # Stale hash fails closed with self-healing current `line:hash| text`
            with self.assertRaises(ValueError) as stale_ctx:
                rt.tools.edit_hashline("dup.py", [{"anchor": f"5:{h5}", "new_text": "    return 100"}])
            self.assertIn("hashline mismatch", str(stale_ctx.exception))
            self.assertIn("return 99", str(stale_ctx.exception))


class TestSprint1BLightweightTUI(unittest.TestCase):
    """Deliverable 2 + Tweak 3: Fast Lightweight Interactive TUI & Pure Non-ANSI Fast Paths."""

    def test_tui_subprocess_import_fast_and_zero_torch(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "8"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, kvlink.os_core.tui as t; assert 'torch' not in sys.modules; print(t.DEC_SYNC_END.encode())",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(proc.returncode, 0)
        self.assertLess(elapsed_ms, 150.0, f"TUI subprocess import took {elapsed_ms:.1f} ms (>= 150 ms)")

    def test_status_strip_collapsible_think_cache_ansi_diff_and_dec2026_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "demo.py").write_text("x = 1\n", encoding="utf-8")
            rt = KVOSRuntime(ws, _ScriptedMockAdapter(), no_session=True, no_context_files=True, enable_time_machine=False)
            self.addCleanup(rt.close)
            _populate_50_mcp_tools(rt.mcp_experts)

            # Live Top Status Strip
            strip_ansi_txt = format_status_strip(
                {**rt.status_summary(), "last_check_verdict": "PASS"},
                alert_level="GREEN",
                ansi=True,
            )
            plain_strip = strip_ansi(strip_ansi_txt)
            self.assertIn("KVDeck", plain_strip)
            self.assertIn("LCARS GREEN", plain_strip)
            self.assertIn("MCP Experts: 5", plain_strip)
            self.assertIn("chk:PASS", plain_strip)

            # Chunk-split <think>...</think> separation + collapsible rendering + /think toggle + block cache
            out = io.StringIO()
            tui = KVDeckTUI(rt, stdin=io.StringIO(), stdout=out, ansi=True, show_think=False, force_stdlib=True)
            self.assertEqual(tui.backend_mode, "stdlib_ansi")
            self.assertTrue(tui.inline_only)

            events = [
                {"type": "content", "delta": "<thi"},
                {"type": "content", "delta": "nk>Checking edge cases carefully."},
                {"type": "content", "delta": "</thi"},
                {"type": "content", "delta": "nk>Final answer: 42."},
                {"type": "done", "completion_tokens": 12, "cutoff": False},
            ]
            res = tui.render_stream_events(events)
            self.assertTrue(res["ok"])
            self.assertEqual(res["thinking_text"], "Checking edge cases carefully.")
            self.assertEqual(res["answer_text"], "Final answer: 42.")
            rendered = out.getvalue()
            self.assertNotIn("\x1b[?1049h", rendered)  # Strictly inline, NEVER alt-screen!
            self.assertIn("/think to expand", strip_ansi(rendered))
            self.assertIn("Final answer: 42.", strip_ansi(rendered))

            # Finished block cache hits on repeated render
            _ = tui.render_finished_block("message", "Final answer: 42.")
            self.assertGreaterEqual(tui.block_cache.stats()["hits"], 1)

            # `/think` toggles expanded and displays the last thinking trace
            t_res = tui.dispatch_slash_command("/think")
            self.assertTrue(t_res["ok"])
            self.assertTrue(t_res["show_think"])
            self.assertIn("Checking edge cases carefully.", strip_ansi(t_res["output"]))

            # ANSI Diff Preview (edit & write)
            diff_ansi = format_compact_diff_summary(
                "edit",
                {"path": "demo.py", "old_text": "x = 1", "new_text": "x = 2"},
                {"ok": True, "path": "demo.py"},
                color=True,
            )
            self.assertIn("\033[32m", diff_ansi)  # Green additions
            self.assertIn("\033[31m", diff_ansi)  # Red deletions
            self.assertIn("+x = 2", strip_ansi(diff_ansi))
            self.assertIn("-x = 1", strip_ansi(diff_ansi))

            # DEC Mode 2026 cleanup guaranteed even when exception / KeyboardInterrupt occurs!
            sync_buf = io.StringIO()
            with self.assertRaises(KeyboardInterrupt):
                with synchronized_frame(sync_buf, enabled=True):
                    sync_buf.write("partial repaint")
                    raise KeyboardInterrupt("simulated Ctrl-C")
            sync_out = sync_buf.getvalue()
            self.assertTrue(sync_out.startswith(DEC_SYNC_START))
            self.assertTrue(sync_out.endswith(DEC_SYNC_END))

    def test_dual_queue_steering_ctrl_c_interrupt_slash_commands_and_stdlib_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "hello.py").write_text("VALUE = 1\n", encoding="utf-8")
            adapter = _ScriptedMockAdapter([
                [{"type": "content", "delta": "Steered completion ok."}, {"type": "done", "completion_tokens": 6, "cutoff": False}],
            ])
            rt = KVOSRuntime(ws, adapter, no_session=True, no_context_files=True, enable_time_machine=False, offline=True)
            self.addCleanup(rt.close)
            _populate_50_mcp_tools(rt.mcp_experts)

            # Simulate absent rich/prompt_toolkit -> seamless stdlib fallback
            with mock.patch("kvlink.os_core.tui.detect_optional_tui_backends", return_value={"rich": False, "prompt_toolkit": False}):
                tui = KVDeckTUI(rt, stdin=io.StringIO(), stdout=io.StringIO(), ansi=True, force_stdlib=False)
                self.assertEqual(tui.backend_mode, "stdlib_ansi")

            # Dual-queue steering: Enter (steer), Alt+Enter (follow-up), Escape (abort + restore to input_buffer!)
            q1 = tui.handle_key_action("enter", "Focus on unit tests first")
            q2 = tui.handle_key_action("alt_enter", "Then run /check on diff")
            self.assertTrue(q1["ok"])
            self.assertEqual(q1["queue"], "steer")
            self.assertTrue(q2["ok"])
            self.assertEqual(q2["queue"], "follow_up")

            esc = tui.handle_key_action("escape")
            self.assertTrue(esc["ok"])
            self.assertTrue(esc["aborted"])
            self.assertEqual(esc["restored_count"], 2)
            self.assertIn("Focus on unit tests first", tui.input_buffer)
            self.assertIn("Then run /check on diff", tui.input_buffer)
            rt.reset_abort()

            # Non-destructive mid-turn Ctrl-C interrupt preserves SessionTree & .kvcore and executes steer correction
            core_sha_before = rt.memory_core.compute_core_sha256()
            head_before = rt.session_tree.head_id

            def _interrupting_stream() -> Iterator[dict[str, Any]]:
                yield {"type": "content", "delta": "Starting work..."}
                raise KeyboardInterrupt()

            inter_res = tui.render_stream_events(
                _interrupting_stream(),
                on_interrupt=lambda: "Use integer arithmetic instead",
            )
            self.assertTrue(inter_res["interrupted"])
            self.assertEqual(inter_res["steered_text"], "Use integer arithmetic instead")
            self.assertEqual(rt.memory_core.compute_core_sha256(), core_sha_before)
            self.assertEqual(rt.session_tree.head_id, head_before)

            # Slash commands: /soul, /mcp, /check, /canary, /tree (fork + ASCII rendering), /reload
            soul_res = tui.dispatch_slash_command("/soul")
            self.assertTrue(soul_res["ok"])
            self.assertIn("Active soul:", soul_res["output"])

            mcp_res = tui.dispatch_slash_command("/mcp discover postgres sql")
            self.assertTrue(mcp_res["ok"])
            self.assertGreaterEqual(mcp_res["matched"], 1)

            chk_res = tui.dispatch_slash_command("/check hello.py")
            self.assertTrue(chk_res["ok"])
            self.assertEqual(chk_res["verdict"], "PASS")

            can_res = tui.dispatch_slash_command("/canary")
            self.assertIn("report", can_res)

            fork_res = tui.dispatch_slash_command("/tree fork")
            self.assertTrue(fork_res["ok"])
            self.assertIn("`-- ", strip_ansi(fork_res["output"]))

            rel_res = tui.dispatch_slash_command("/reload")
            self.assertTrue(rel_res["ok"])
            self.assertIn("mcp_tools=", rel_res["output"])

    def test_print_and_json_modes_are_pure_non_ansi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "calc.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")

            # -p text mode: ZERO ANSI escape sequences!
            out_txt = io.StringIO()
            rc1 = os_cli_main(
                ["--workspace", str(ws), "--no-session", "--no-context-files", "-p", "Explain inc"],
                adapter=_ScriptedMockAdapter([
                    [{"type": "content", "delta": "inc increments x by 1."}, {"type": "done", "completion_tokens": 8, "cutoff": False}]
                ]),
                stdout=out_txt,
            )
            self.assertEqual(rc1, 0)
            self.assertNotIn("\x1b[", out_txt.getvalue())
            self.assertIn("inc increments x by 1.", out_txt.getvalue())

            # -p --mode json: strict NDJSON, ZERO ANSI escape sequences!
            out_json = io.StringIO()
            rc2 = os_cli_main(
                ["--workspace", str(ws), "--no-session", "--no-context-files", "-p", "--mode", "json", "Explain inc"],
                adapter=_ScriptedMockAdapter([
                    [{"type": "content", "delta": "inc increments x by 1."}, {"type": "done", "completion_tokens": 8, "cutoff": False}]
                ]),
                stdout=out_json,
            )
            self.assertEqual(rc2, 0)
            raw_json_out = out_json.getvalue()
            self.assertNotIn("\x1b[", raw_json_out)
            parsed = [json.loads(ln) for ln in raw_json_out.splitlines() if ln.strip()]
            self.assertTrue(any(ev.get("type") == "loop_done" for ev in parsed))


class TestSprint1BDogfoodCompare(unittest.TestCase):
    """Deliverable 3: Dogfood comparison harness (`dogfood_compare.py --mock`)."""

    def test_dogfood_compare_mock_end_to_end(self) -> None:
        report = run_dogfood_comparison(mock=True)
        self.assertTrue(report.ok)
        self.assertTrue(report.mock_mode)
        self.assertEqual(report.max_tokens, DEFAULT_THINKING_MAX_TOKENS)
        self.assertTrue(report.kvdeck.ok)
        self.assertTrue(report.kvdeck.prefix_cache_preserved)
        self.assertEqual(report.kvdeck.t0_prefix_sha256_before, report.kvdeck.t0_prefix_sha256_after)
        self.assertTrue(report.diff_match)
        self.assertGreater(report.mcp_t0_saved_tokens, 2000)
        self.assertGreater(report.mcp_t0_saved_pct, 90.0)
        self.assertEqual(report.kvdeck.cutoffs, 0)
        self.assertGreater(report.kvdeck.mean_gen, 0.0)

        # CLI --mock --json & table output
        buf_json = io.StringIO()
        rc = dogfood_cli_main(["--mock", "--json"], stdout=buf_json)
        self.assertEqual(rc, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertTrue(parsed["diff_match"])

        buf_tbl = io.StringIO()
        rc_tbl = dogfood_cli_main(["--mock"], stdout=buf_tbl)
        self.assertEqual(rc_tbl, 0)
        self.assertIn("KVDeck Dogfood Comparison (MOCK)", buf_tbl.getvalue())
        self.assertIn("MeanGen / MaxGen / Cut", buf_tbl.getvalue())


if __name__ == "__main__":
    unittest.main()

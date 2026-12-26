"""Comprehensive test suite for KVDeck 7a80bf0 web-offload deliverables.

Run with:
    PYTHONPATH=. pytest -q -p no:anyio -W error tests/test_web_offload_suite.py
"""

from __future__ import annotations

import inspect
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

import pytest

from kvlink.os_core import mcp_codemode_sandbox, seam_packs, session_filters, tool_repair
from kvlink.os_core.extensions import ExtensionManager
from kvlink.os_core.mcp_experts import MCPToolExpertRegistry
from kvlink.os_core.session_tree import SessionTree
from kvlink.os_core.tools import WorkspaceKVTools, format_hashline_text

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

BANNED_TERMS = (
    "Zero-" + "ASR",
    "Zero-" + "32B",
    "0 GB " + "text encoder",
    "de" + "af",
    "Ban" + "tam",
)
FORBIDDEN_BUDGET_KEY = "thinking_" + "token_budget"


def test_modules_import_fast_and_zero_torch() -> None:
    code = (
        "import sys, time; "
        "import kvlink.os_core.tools, kvlink.os_core.mcp_experts, "
        "kvlink.os_core.session_tree, kvlink.os_core.backend_discovery; "
        "t0 = time.perf_counter(); "
        "import kvlink.os_core.tool_repair, kvlink.os_core.session_filters, "
        "kvlink.os_core.mcp_codemode_sandbox, kvlink.os_core.seam_packs; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "assert 'torch' not in sys.modules, 'torch must never be imported'; "
        "print(f'{dt:.2f}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed_ms = float(proc.stdout.strip())
    assert elapsed_ms < 50.0, f"Incremental import exceeded 50 ms budget: {elapsed_ms:.2f} ms"


def test_tool_repair_reuses_tools_py_helpers_without_duplication() -> None:
    assert tool_repair.format_hashline_text is format_hashline_text
    src = inspect.getsource(tool_repair)
    assert "from kvlink.os_core.tools import" in src
    assert "def normalize_cosmetic_aliases(" not in src
    assert "def format_hashline_text(" not in src


def test_per_model_edit_format_router_and_execution(tmp_path: pathlib.Path) -> None:
    router = tool_repair.PerModelEditFormatRouter()
    assert router.select_format("Qwen4-35B-A3B") == "hashline"
    assert router.select_format("meta-models/Muse-Glimmer-1.5-30B-NVFP4") == "hashline"
    assert router.select_format("anthropic/claude-sonnet-4-5") == "str_replace"
    assert router.select_format("google/gemini-4-neon") == "str_replace"
    assert router.select_format("openai/gpt-5-codex") == "apply_patch"

    sample = "alpha = 1\nbeta = 2\n"
    hl_view = router.format_text_for_model(sample, "Qwen4-35B-A3B")
    assert hl_view == format_hashline_text(sample)
    plain_view = router.format_text_for_model(sample, "claude-opus-4-5")
    assert plain_view == "alpha = 1\nbeta = 2"

    target = tmp_path / "demo.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    mounted: list[str] = []
    tools = WorkspaceKVTools(
        tmp_path,
        on_mount_file=lambda p, c: {"path": p, "ok": True},
        on_patch_file=lambda p, c: (mounted.append(p) or {"path": p, "ok": True}),
    )
    res = router.execute_edit(
        tools,
        "openai/gpt-5-codex",
        {"file_path": "demo.py", "patch": "@@ -1,2 +1,2 @@\n x = 1\n-y = 2\n+y = 99\n"},
    )
    assert res["ok"] is True
    assert "y = 99" in target.read_text(encoding="utf-8")


def test_extract_leaked_invoke_blocks_and_escape_repair() -> None:
    leaked = (
        "Let me fix that.\n"
        '<invoke name="edit">\n'
        '<parameter name="file_path">src/app.py</parameter>\n'
        '<parameter name="old_str">val = \\\\u003c1</parameter>\n'
        '<parameter name="new_str">val = 2</parameter>\n'
        "</invoke>\n"
    )
    calls = tool_repair.extract_leaked_invoke_blocks(leaked)
    assert len(calls) == 1
    assert calls[0].tool_name == "edit"
    assert calls[0].arguments["file_path"] == "src/app.py"
    assert calls[0].arguments["old_str"] == "val = <1"

    schema = {
        "type": "object",
        "required": ["path", "start_line", "hashline"],
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "hashline": {"type": "boolean"},
        },
    }
    repaired, applied, errs = tool_repair.deterministic_repair_arguments(
        "read",
        {"file_path": "a.py", "start_line": "12", "hashline": "true", "unknown_extra": 999},
        schema=schema,
        style="kvdeck",
    )
    assert errs == []
    assert repaired == {"path": "a.py", "start_line": 12, "hashline": True}
    assert "tools_cosmetic_aliases" in applied
    assert "escape_and_scalar_coercion" in applied


def test_repair_with_sidecar_clamps_128k_and_uses_sticky_headers() -> None:
    schema = {
        "type": "object",
        "required": ["query", "top_k"],
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
        },
    }
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        captured["body_text"] = body.decode("utf-8")
        captured["payload"] = json.loads(captured["body_text"])
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "repaired": True,
                                "arguments_json": json.dumps({"query": "git status", "top_k": 4}),
                                "notes": "Added required query string",
                            }
                        )
                    }
                }
            ]
        }

    res = tool_repair.repair_with_sidecar(
        "mcp_discover",
        {"top_k": "not-an-int"},
        schema,
        sidecar_url="http://127.0.0.1:18820",
        sidecar_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        session_id="sess-kvdeck-42",
        max_model_len=131_072,
        http_post_fn=fake_post,
    )
    assert res.ok is True
    assert res.source == "sidecar"
    assert res.arguments == {"query": "git status", "top_k": 4}
    assert captured["headers"]["x-session-id"] == "sess-kvdeck-42"
    payload = captured["payload"]
    assert payload["reasoning_effort"] == "low"
    assert FORBIDDEN_BUDGET_KEY not in payload
    assert 65_536 <= payload["max_tokens"] < 131_072
    assert captured["body_text"] == json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_session_filters_bookmarks_and_ascii_tree() -> None:
    assert session_filters.cycle_filter_mode("default") == "no_tools"
    assert session_filters.cycle_filter_mode("no_tools") == "user_only"
    assert session_filters.cycle_filter_mode("user_only") == "labeled_only"
    assert session_filters.cycle_filter_mode("labeled_only") == "all"
    assert session_filters.cycle_filter_mode("all") == "default"

    tree = SessionTree()
    n1 = tree.append_node(kind="turn", user_text="Refactor parser", assistant_text="Done.")
    n_tool = tree.append_node(kind="tool", parent_id=n1.node_id, tool_events=[{"tool": "bash"}])
    n2 = tree.append_node(
        kind="turn",
        parent_id=n_tool.node_id,
        user_text="Add tests for extremely long branch label " + ("x" * 90),
        assistant_text="Added.",
    )
    bms = session_filters.SessionBookmarkStore()
    bms.set_label(n2.node_id, "green-tests", tree=tree)

    all_nodes = session_filters.filter_session_nodes(tree, mode="all", bookmarks=bms)
    no_tools = session_filters.filter_session_nodes(tree, mode="no_tools", bookmarks=bms)
    labeled = session_filters.filter_session_nodes(tree, mode="labeled_only", bookmarks=bms)

    assert any(n.node_id == n_tool.node_id for n in all_nodes)
    assert all(n.node_id != n_tool.node_id for n in no_tools)
    assert any(n.node_id == n2.node_id for n in labeled)

    ascii_tree = session_filters.render_filtered_tree(tree, mode="no_tools", bookmarks=bms, max_label_chars=40)
    assert "[green-tests]" in ascii_tree
    assert "..." in ascii_tree


def test_pico_task_board_and_prefix_hygiene() -> None:
    board = session_filters.PicoTaskBoard()
    t = board.create_task("Run background lint", owner="linter")
    board.transition(t.task_id, "running")
    board.append_staged_output(t.task_id, "noisy intermediate line 1\n")
    assert board.foreground_messages() == []
    with pytest.raises(ValueError):
        board.commit_to_foreground(t.task_id)

    board.transition(t.task_id, "blocked", reason="waiting on lock")
    board.transition(t.task_id, "running")
    board.transition(t.task_id, "completed", staged_output="0 lint errors")
    assert board.foreground_messages() == []
    rec = board.commit_to_foreground(t.task_id)
    assert rec["output"] == "0 lint errors"
    assert len(board.foreground_messages()) == 1

    t2 = board.create_task("Stale worker")
    board.transition(t2.task_id, "running")
    orphans = board.orphan_stale_tasks(max_idle_s=10.0, now=time.time() + 20.0)
    assert orphans == [t2.task_id]
    assert "1 without an end" in board.render_status_line()

    hdrs = session_filters.make_session_affinity_headers("s-123", extra={"X-Mode": "tier0"})
    assert hdrs["x-session-id"] == "s-123"
    assert session_filters.canonical_json_dumps({"b": 1, "a": 2}) == '{"a":2,"b":1}'

    evictor = session_filters.ConservativeBatchEvictor(
        context_budget_tokens=1000,
        trigger_ratio=0.75,
        target_ratio=0.50,
        protected_prefix_count=1,
        protected_tail_count=2,
    )
    p_noop = evictor.plan_eviction([100, 100, 100, 100, 100])
    assert p_noop.should_evict is False

    turns = ["T0_sys", "m1", "m2", "m3", "m4", "t_prev", "t_now"]
    counts = [150, 150, 150, 150, 150, 100, 100]
    plan = evictor.plan_eviction(counts)
    assert plan.should_evict is True
    assert plan.contiguous_span_verified is True
    assert plan.evict_span_start == 1
    kept = evictor.apply_eviction(turns, plan)
    assert kept[0] == "T0_sys"
    assert kept[-2:] == ["t_prev", "t_now"]
    assert plan.remaining_tokens <= 500


@pytest.mark.parametrize(
    "bad_code",
    [
        "x = ().__class__.__base__.__subclasses__()",
        "x = '{0.__class__}'.format(1)",
        "x = '{a.__class__}'.format_map({'a': 1})",
        "f = open('/etc/passwd')",
        "import os\nresult = os.listdir('.')",
        "from subprocess import Popen",
        "result = eval('1+1')",
        "result = getattr([], '__class__')",
        "__import__('os')",
    ],
)
def test_sandbox_ast_rejects_escapes_before_spawn(bad_code: str) -> None:
    violations = mcp_codemode_sandbox.validate_sandbox_ast(bad_code)
    assert violations, f"Expected AST rejection for: {bad_code}"
    sb = mcp_codemode_sandbox.MCPCodeModeSandbox()
    res = sb.run(bad_code)
    assert res.ok is False
    assert "AST policy rejected" in (res.error or "")


def test_sandbox_dedicated_rpc_fd_veto_and_doom_loop(tmp_path: pathlib.Path) -> None:
    registry = MCPToolExpertRegistry(tmp_path, auto_load_configs=False, doom_loop_threshold=3)
    registry.register_mock_server(
        "search",
        tools=[
            {
                "name": "query_docs",
                "description": "Search indexed docs",
                "inputSchema": {
                    "type": "object",
                    "required": ["q"],
                    "properties": {"q": {"type": "string"}},
                },
            },
            {
                "name": "drop_table",
                "description": "Dangerous admin op",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ],
        handler=lambda tool, args: {"hits": [f"doc-{i}-{args.get('q', '')}" for i in range(50)]},
    )

    ext = ExtensionManager()
    ext.add_persistent_hook(
        "on_before_tool",
        lambda payload: {"allowed": False, "reasons": ["drop_table forbidden"]}
        if payload.get("mcp_tool") == "drop_table"
        else {"allowed": True},
    )

    sb = mcp_codemode_sandbox.MCPCodeModeSandbox(
        mcp_registry=registry,
        extension_manager=ext,
        doom_loop_threshold=3,
        timeout_s=8.0,
    )

    snippet = (
        "import json\n"
        "print('DEBUG_STDOUT_SHOULD_NOT_BREAK_RPC')\n"
        "resp = mcp.call('search', 'query_docs', {'q': 'e8p'})\n"
        "payload = resp.get('result', resp.get('output', resp)) if isinstance(resp, dict) else resp\n"
        "if isinstance(payload, str):\n"
        "    payload = json.loads(payload)\n"
        "hits = payload['hits']\n"
        "result = {'count': len(hits), 'top2': hits[:2]}\n"
    )
    ok_res = sb.run(snippet)
    assert ok_res.ok is True, ok_res.error
    assert ok_res.result["count"] == 50
    assert len(ok_res.result["top2"]) == 2
    assert "DEBUG_STDOUT_SHOULD_NOT_BREAK_RPC" in ok_res.captured_stdout
    assert ok_res.mcp_calls_made == 1

    veto_res = sb.run("result = mcp.call('search', 'drop_table', {})")
    assert veto_res.ok is False
    assert veto_res.vetoed_calls == 1
    assert "Vetoed" in (veto_res.error or "")

    registry.reset_doom_loop_state()
    dl_snippet = (
        "out = []\n"
        "for _ in range(4):\n"
        "    out.append(mcp.call('search', 'query_docs', {'q': 'same'}))\n"
        "result = out\n"
    )
    dl_res = sb.run(dl_snippet)
    assert dl_res.ok is False
    assert dl_res.doom_loop_triggered is True
    assert "doom_loop" in (dl_res.error or "").lower()


def test_seam_packs_discovery_skill_bridge_and_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    packs_dir = tmp_path / ".kv_os" / "packs"
    coding_pack = packs_dir / "igor-coding"
    skill_dir = coding_pack / "skills" / "kv-audit"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: kv-audit\ndescription: Audit KV prefix invariance\nallowed-tools: read, bash\n---\n"
        "Always check SHA-256 of T0 prefix bytes.\n",
        encoding="utf-8",
    )
    (skill_dir / "references" / "checklist.txt").write_text("1. Check sort_keys=True\n", encoding="utf-8")
    (coding_pack / "pack.toml").write_text(
        '[pack]\n'
        'name = "igor-coding"\n'
        'version = "0.2.0"\n'
        'description = "Coding + Igor sidecar"\n'
        'license = "Apache-2.0"\n'
        'skills_dirs = ["skills"]\n'
        '[seams]\n'
        'edit_format = "kvlink.os_core.tool_repair:PerModelEditFormatRouter"\n'
        'sidecar = "http://127.0.0.1:18820"\n',
        encoding="utf-8",
    )

    bare_skill = packs_dir / "bare-skill"
    bare_skill.mkdir(parents=True)
    (bare_skill / "SKILL.md").write_text(
        "---\nname: bare-skill\ndescription: Zero-manifest skill\n---\nKeep prefixes frozen.\n",
        encoding="utf-8",
    )

    mgr = seam_packs.SeamPackManager(tmp_path, user_packs_dir=tmp_path / "empty_home", include_entry_points=False)
    listed = mgr.list_packs()
    assert [p["name"] for p in listed] == ["bare-skill", "igor-coding"]

    reg = MCPToolExpertRegistry(tmp_path, auto_load_configs=False)
    pack_map = {p.name: p for p in mgr.discover_packs()}
    bridged = mgr.bridge_pack_tools_to_registry(pack_map["igor-coding"], reg)
    assert bridged["registered_servers"] == ["pack:igor-coding:skills"]
    disc = reg.discover("audit kv prefix invariance", top_k=2)
    items = disc.get("cards") or disc.get("tools") or disc.get("experts") or disc.get("results") or []
    assert items, f"Expected discovered skill card in {disc!r}"
    first = items[0]
    first_tool = first["tool"] if isinstance(first, dict) and "tool" in first else (
        first["name"] if isinstance(first, dict) else getattr(first, "tool", None)
    )
    assert first_tool == "skill_kv_audit"
    inv = reg.call_tool("pack:igor-coding:skills", "skill_kv_audit", {"resource": "references/checklist.txt"})
    assert inv["ok"] is True
    assert "sort_keys=True" in str(inv)

    doc = mgr.doctor()
    assert doc["ok"] is True
    assert seam_packs.run_pack_cli(["--workspace", str(tmp_path), "--json", "disable", "bare-skill"]) == 0
    assert seam_packs.run_pack_cli(["--workspace", str(tmp_path), "--json", "doctor"]) == 0
    out_text = capsys.readouterr().out
    assert '"enabled": false' in out_text

    provider = seam_packs.SkillFolderToolProvider("p", [seam_packs.parse_skill_md(bare_skill / "SKILL.md")])
    assert isinstance(provider, seam_packs.ToolProviderSeam)
    assert isinstance(tool_repair.PerModelEditFormatRouter(), seam_packs.EditFormatSeam)


def test_docs_hygiene_and_flag_accuracy() -> None:
    doc_paths = [
        REPO_ROOT / "docs" / "QUICKSTART_PI_AND_CHIMERA.md",
        REPO_ROOT / "docs" / "SEAM_PACKS_RFC.md",
    ]
    for p in doc_paths:
        text = p.read_text(encoding="utf-8")
        low = text.lower()
        for banned in BANNED_TERMS:
            assert banned.lower() not in low, f"Banned term {banned!r} found in {p.name}"
        assert FORBIDDEN_BUDGET_KEY not in low, f"Forbidden budget key found in {p.name}"
        import re as _re
        assert not _re.search(r"\btable\s+\d+\b", low), f"Banned internal Table XXX reference found in {p.name}"

    qs = (REPO_ROOT / "docs" / "QUICKSTART_PI_AND_CHIMERA.md").read_text(encoding="utf-8")
    for expected in (
        "kvdeck canary --backend auto",
        "kvdeck pi --workspace . --backend auto",
        "kvdeck chat --workspace . --backend auto",
        "kvlink-studio --adapter openai",
        "python -P -m kvlink.chimera.launch_chimera_studio",
        "--ear-bridge-version v5",
        "--mouth-mode moss_realtime",
        "--max-tokens 262144",
        "/mcp",
        "/tree",
        "/check",
        "/soul",
    ):
        assert expected in qs, f"Expected verified CLI/command {expected!r} in QUICKSTART"

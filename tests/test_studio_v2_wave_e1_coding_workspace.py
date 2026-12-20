"""Wave E.1 verification tests for KVDeck Studio v2:
Dual-Layout (`Knowledge Work` | `Software Engineering`), Multi-Project Rail,
Overview Mission-Control HUD & Pre-Composer Bar, Multi-Tab Right Split Pane,
Thread Context Menu, and Read-Only Git / Overview / Customizations APIs.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio.coding_workspace_api import (
    get_git_file_diff,
    get_git_summary,
    resolve_safe_workspace_path,
    scan_project_customizations,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"


def _run_node_module(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout.strip())


def _init_temp_git_repo(ws: Path) -> None:
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "KVDeck Test"
    env["GIT_AUTHOR_EMAIL"] = "test@kvdeck.local"
    env["GIT_COMMITTER_NAME"] = "KVDeck Test"
    env["GIT_COMMITTER_EMAIL"] = "test@kvdeck.local"
    subprocess.run(["git", "init", "-b", "main"], cwd=str(ws), check=True, capture_output=True, env=env)
    (ws / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(ws), check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(ws), check=True, capture_output=True, env=env)


def test_wave_e1_js_syntax_loc_cap_and_hygiene():
    js_files = sorted(STUDIO_V2_DIR.glob("*.js")) + sorted((STUDIO_V2_DIR / "modules").glob("*.js"))
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    for name in (
        "layout_modes.js",
        "overview_hud.js",
        "right_split_stage.js",
        "thread_menu.js",
    ):
        src = (STUDIO_V2_DIR / "modules" / name).read_text(encoding="utf-8")
        loc = len(src.splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC modular cap ({loc} lines)"
        low = src.lower()
        for banned in ("zero-asr", "bantam", "deaf"):
            assert banned not in low, f"Banned term '{banned}' found in {name}"


def test_wave_e1_git_summary_diff_and_path_traversal_guard(tmp_path: Path):
    # 1. Graceful non-git fallback
    non_git = tmp_path / "plain_ws"
    non_git.mkdir()
    (non_git / "notes.md").write_text("plain workspace\n", encoding="utf-8")
    plain_sum = get_git_summary(non_git)
    assert plain_sum["ok"] is True
    assert plain_sum["is_git_repo"] is False
    assert plain_sum["files_changed"] == 0
    assert plain_sum["files"] == []

    # 2. Real git repo with modified tracked file + untracked new file
    ws = tmp_path / "git_ws"
    ws.mkdir()
    _init_temp_git_repo(ws)
    (ws / "app.py").write_text("def greet(name='world'):\n    return f'hi {name}'\n    # extra\n", encoding="utf-8")
    (ws / "new_util.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

    summary = get_git_summary(ws)
    assert summary["ok"] is True
    assert summary["is_git_repo"] is True
    assert summary["branch"] == "main"
    assert summary["files_changed"] == 2
    assert summary["insertions"] >= 4
    assert summary["deletions"] >= 2
    by_path = {f["path"]: f for f in summary["files"]}
    assert "app.py" in by_path and "new_util.py" in by_path
    assert by_path["new_util.py"]["status"] == "??"

    tracked_diff = get_git_file_diff(ws, "app.py")
    assert tracked_diff["ok"] is True
    assert "@@" in tracked_diff["diff"]
    assert "+def greet(name='world'):" in tracked_diff["diff"]

    untracked_diff = get_git_file_diff(ws, "new_util.py")
    assert untracked_diff["ok"] is True
    assert untracked_diff["is_untracked"] is True
    assert "+x = 1" in untracked_diff["diff"]

    # 3. Path-traversal guard (.., absolute, NUL, symlink escape)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (ws / "escape_link.txt").symlink_to(outside)

    for bad_path in ("", "../outside_secret.txt", "/etc/passwd", "sub/../../outside_secret.txt", "a\x00b", "escape_link.txt"):
        with pytest.raises(ValueError):
            resolve_safe_workspace_path(ws, bad_path)


def test_wave_e1_project_customizations_rules_vs_skills_budget(tmp_path: Path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("# Workspace Rules\nAlways test with -W error.\n" * 10, encoding="utf-8")
    kvcore = ws / ".kvcore"
    kvcore.mkdir()
    (kvcore / "00_core.json").write_text(json.dumps({"id": "core1", "rules": ["concise"]}), encoding="utf-8")

    proj_skill = ws / "skills" / "local_deploy"
    proj_skill.mkdir(parents=True)
    (proj_skill / "SKILL.md").write_text(
        "---\nname: local-deploy\ndescription: Local deploy helper\n---\nRun pytest before deploy.\n" * 8,
        encoding="utf-8",
    )

    global_skills = tmp_path / "global_skills"
    g_sk = global_skills / "research_audit"
    g_sk.mkdir(parents=True)
    (g_sk / "SKILL.md").write_text(
        "---\nname: research-audit\ndescription: Global audit checklist\n---\nVerify all claims.\n" * 12,
        encoding="utf-8",
    )

    res = scan_project_customizations(ws, extra_global_skill_dirs=[global_skills])
    assert res["ok"] is True
    assert res["budget"]["rules_tokens"] > 0
    assert res["budget"]["skills_total_tokens"] > 0
    assert res["budget"]["t0_savings_tokens"] == res["budget"]["skills_total_tokens"]
    assert res["budget"]["t0_savings_pct"] > 0

    scopes = {s["name"]: s["scope"] for s in res["skills"]}
    assert scopes["local-deploy"] == "Project"
    assert scopes["research-audit"] == "Global"


def test_wave_e1_frontend_modules_unit_logic():
    out = _run_node_module(
        """
        import {
          normalizeLayoutMode,
          normalizeChatWidth,
          normalizeChatSteps,
          groupThreadsByProject,
          formatRelativeTime,
        } from "./studio_v2/modules/layout_modes.js";
        import {
          formatDiffSummaryBadge,
          buildOverviewCardsModel,
          buildPreComposerBarState,
        } from "./studio_v2/modules/overview_hud.js";
        import {
          validateLocalPreviewUrl,
          renderUnifiedDiffHtml,
          createSplitTabStore,
        } from "./studio_v2/modules/right_split_stage.js";
        import {
          buildThreadMenuModel,
          formatThreadCopyMarkdown,
        } from "./studio_v2/modules/thread_menu.js";

        const now = 1700000000000;
        const grouped = groupThreadsByProject(
          [
            { id: "t1", title: "Fix parser", project: "KVLink", pinned: true, updated_at: now - 120_000 },
            { id: "t2", title: "Design UI", project: "Studio", updated_at: now - 7_200_000 },
            { id: "t3", title: "Old chat", project: "KVLink", archived: true, updated_at: now - 90_000_000 },
          ],
          { defaultProject: "KVLink", nowMs: now },
        );

        const ov = {
          git: { is_git_repo: true, files_changed: 3, insertions: 42, deletions: 7 },
          workspace: { file_count: 18, active_bricks: 2 },
          plugins: { count: 4, webmcp_count: 3, mcp_servers_count: 1 },
          subagents: { count: 2, active_count: 1, items: [{ name: "scout", status: "running" }] },
          background_tasks: { count: 1, running_count: 1, items: [{ label: "pytest", status: "running" }] },
          terminal: { recent_logs: [{ kind: "audit", message: "ok" }] },
        };
        const cards = buildOverviewCardsModel(ov);
        const barKnow = buildPreComposerBarState(ov, { layoutMode: "knowledge" });
        const barEng = buildPreComposerBarState(ov, { layoutMode: "engineering" });

        const store = createSplitTabStore();
        store.openTab({ id: "review", kind: "review", title: "Review" });
        store.openTab({ id: "file:app.py", kind: "file", title: "app.py" });
        const sAfterOpen = store.getState();
        store.toggleMaximized(true);
        const sMax = store.getState();
        store.closeTab("file:app.py");
        const sAfterClose = store.getState();

        const previewOk = validateLocalPreviewUrl("http://127.0.0.1:8770/v2/");
        const previewImg = validateLocalPreviewUrl("http://localhost:18790/frame.png");
        const previewBlocked = validateLocalPreviewUrl("https://evil.example.com/steal");
        const diffHtml = renderUnifiedDiffHtml("--- a/x.py\\n+++ b/x.py\\n@@ -1 +1 @@\\n-old\\n+new");

        const tmenu = buildThreadMenuModel({ threadId: "t1", title: "Fix parser", pinned: true });
        const copyMd = formatThreadCopyMarkdown([{ role: "user", content: "Hi" }, { role: "assistant", content: "Hello" }], "Demo");

        console.log(JSON.stringify({
          modes: [normalizeLayoutMode("engineering"), normalizeLayoutMode("knowledge"), normalizeLayoutMode("invalid")],
          width: normalizeChatWidth("wide"),
          steps: normalizeChatSteps("verbose"),
          relTime: formatRelativeTime(now - 3600_000, now),
          pinnedCount: grouped.pinned.length,
          projectNames: grouped.projects.map((p) => p.name),
          diffBadge: formatDiffSummaryBadge(ov.git).text,
          cardsSubagents: cards.subagents.count,
          barKnowShow: barKnow.show,
          barEngShow: barEng.show,
          sAfterOpenCount: sAfterOpen.tabs.length,
          sMaxVal: sMax.maximized,
          sAfterCloseActive: sAfterClose.activeId,
          previewOk,
          previewImg,
          previewBlocked,
          diffHtmlHasAdd: diffHtml.includes("diff-line-add"),
          forkChildren: tmenu.items.find((i) => i.id === "fork").children.map((c) => c.id),
          pinLabel: tmenu.items.find((i) => i.id === "pin").label,
          copyMdHasTitle: copyMd.startsWith("# Demo"),
        }));
        """
    )

    assert out["modes"] == ["engineering", "knowledge", "knowledge"]
    assert out["width"] == "wide"
    assert out["steps"] == "verbose"
    assert out["relTime"] == "1h"
    assert out["pinnedCount"] == 1
    assert out["projectNames"] == ["KVLink", "Studio"]
    assert out["diffBadge"] == "+42 -7"
    assert out["cardsSubagents"] == 2
    assert out["barKnowShow"] is False
    assert out["barEngShow"] is True
    assert out["sAfterOpenCount"] == 2
    assert out["sMaxVal"] is True
    assert out["sAfterCloseActive"] == "review"
    assert out["previewOk"]["ok"] is True and out["previewOk"]["mediaKind"] == "iframe"
    assert out["previewImg"]["ok"] is True and out["previewImg"]["mediaKind"] == "image"
    assert out["previewBlocked"]["ok"] is False
    assert out["diffHtmlHasAdd"] is True
    assert out["forkChildren"] == ["fork_folder", "fork_kvcore"]
    assert out["pinLabel"] == "Unpin Thread"
    assert out["copyMdHasTitle"] is True


def test_wave_e1_live_server_endpoints_and_v2_anchors(tmp_path: Path):
    ws = tmp_path / "ws_e1"
    ws.mkdir(parents=True, exist_ok=True)
    _init_temp_git_repo(ws)
    (ws / "app.py").write_text("def greet():\n    return 'wave_e1'\n", encoding="utf-8")
    (ws / "AGENTS.md").write_text("# Agents\nKeep modules <= 450 LOC.\n", encoding="utf-8")

    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        token = guardrails.human_token
        hdrs = {"X-Studio-Human-Token": token}

        # 1. Verify Wave E.1 HTML anchors in /v2/
        html = urllib.request.urlopen(f"{base}/v2/", timeout=5).read().decode("utf-8")
        for anchor in (
            'id="btn-layout-knowledge"',
            'id="btn-layout-engineering"',
            'id="sidebar-projects-tree"',
            'id="overview-hud-card"',
            'id="pre-composer-diff-bar"',
            'id="right-split-pane"',
            'id="btn-split-maximize"',
            'id="btn-thread-menu"',
            'id="thread-context-menu"',
        ):
            assert anchor in html, f"Missing Wave E.1 anchor {anchor} in /v2/"

        # 2. GET /api/studio/git/summary
        git_sum = json.loads(
            urllib.request.urlopen(urllib.request.Request(f"{base}/api/studio/git/summary", headers=hdrs), timeout=5)
            .read()
            .decode("utf-8")
        )
        assert git_sum["ok"] is True and git_sum["is_git_repo"] is True
        assert git_sum["files_changed"] >= 1

        # 3. GET /api/studio/git/diff (valid + traversal rejected with HTTP 400)
        diff_ok = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/studio/git/diff?path=app.py", headers=hdrs),
                timeout=5,
            )
            .read()
            .decode("utf-8")
        )
        assert diff_ok["ok"] is True and "wave_e1" in diff_ok["diff"]

        bad_q = urllib.parse.quote("../etc/passwd")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/studio/git/diff?path={bad_q}", headers=hdrs),
                timeout=5,
            )
        assert exc_info.value.code == 400

        # 4. GET /api/studio/overview
        ov = json.loads(
            urllib.request.urlopen(urllib.request.Request(f"{base}/api/studio/overview", headers=hdrs), timeout=5)
            .read()
            .decode("utf-8")
        )
        assert ov["ok"] is True
        assert ov["workspace"]["file_count"] >= 2
        assert "plugins" in ov and "subagents" in ov and "background_tasks" in ov

        # 5. GET /api/studio/projects/customizations
        cust = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/studio/projects/customizations", headers=hdrs),
                timeout=5,
            )
            .read()
            .decode("utf-8")
        )
        assert cust["ok"] is True
        assert cust["budget"]["rules_tokens"] > 0
        assert any(r["name"] == "AGENTS.md" for r in cust["rules"])
    finally:
        srv.shutdown()
        srv.server_close()

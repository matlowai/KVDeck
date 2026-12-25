"""Wave C verification tests for KVDeck Studio v2:
SKIN_CONTRACT.md Lazy Workspace Host, Sandbox Security Isolation, Spatial Lens 3D teardown,
Theme Broadcast, Always-Active WebMCP Bridge & Companion KB.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio import pilot_actions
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


def test_wave_c_js_syntax_and_loc_budget():
    js_files = sorted(STUDIO_V2_DIR.glob("*.js")) + sorted((STUDIO_V2_DIR / "modules").glob("*.js"))
    assert js_files
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    for name in ("skin_sdk_shim.js", "skin_iframe_bridge.js", "skin_host.js", "workspace_files.js", "webmcp.js"):
        loc = len((STUDIO_V2_DIR / "modules" / name).read_text(encoding="utf-8").splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC modular cap ({loc} lines)"


def test_wave_c_skin_host_security_isolation_and_spatial_lens_teardown():
    out = _run_node_module(
        """
        import {
          IFRAME_RESERVED_WEBMCP_NAMESPACES,
          resolveSkinTrustMode,
          sanitizeStateForIframe,
          validateIframeToolRegistration,
          buildIframeSandboxAttrs,
          buildSpatialLensFrameState,
        } from "./studio_v2/modules/skin_host.js";

        const wsForced = resolveSkinTrustMode({
          id: "evil_plugin",
          source: "workspace",
          runtime: "module",
          isolation: "module",
          base_url: "/ext_skins/evil_plugin",
        });
        const builtinIframe = resolveSkinTrustMode({
          id: "graph_explorer",
          runtime: "iframe",
          base_url: "/skins/graph_explorer",
        });
        const builtinMod = resolveSkinTrustMode({
          id: "chronicler",
          isolation: "module",
          base_url: "/skins/chronicler",
        });

        const sanitized = sanitizeStateForIframe({
          activeBricks: [{ id: "b1", tier: "T1" }],
          vaultBricks: [],
          lenses: [],
          activeLens: "code",
          busRevision: 7,
          skinId: "graph_explorer",
          perfSummary: { ttft_ms: 42 },
          adapter: { live: true, adapter: "sglang", model_id: "qwen4" },
          recentAudit: [{ secret: "never_leak" }],
          guardrails: { human_token: "TOP_SECRET_TOKEN" },
          pendingApprovals: [{ id: "a1" }],
          humanToken: "TOP_SECRET_TOKEN",
        });

        const graphManifest = { id: "graph_explorer", webmcp_namespace: "graph" };
        const okTool = validateIframeToolRegistration(graphManifest, { name: "graph.focus_node" });
        const blockedUi = validateIframeToolRegistration(graphManifest, { name: "ui.hijack" });
        const blockedKv = validateIframeToolRegistration(graphManifest, { name: "kv.evict" });
        const blockedFs = validateIframeToolRegistration(graphManifest, { name: "fs.read" });
        const blockedWrongNs = validateIframeToolRegistration(graphManifest, { name: "book.open_scene" });

        const sandboxAttrs = buildIframeSandboxAttrs();
        const lensOpen = buildSpatialLensFrameState(true);
        const lensClosed = buildSpatialLensFrameState(false);

        console.log(JSON.stringify({
          reserved: [...IFRAME_RESERVED_WEBMCP_NAMESPACES],
          wsForced,
          builtinIframe,
          builtinMod,
          sanitizedKeys: Object.keys(sanitized),
          sanitizedHasToken: JSON.stringify(sanitized).includes("TOP_SECRET_TOKEN"),
          okTool,
          blockedUi,
          blockedKv,
          blockedFs,
          blockedWrongNs,
          sandboxAttrs,
          lensOpen,
          lensClosed,
        }));
        """
    )

    assert out["wsForced"] == "iframe"
    assert out["builtinIframe"] == "iframe"
    assert out["builtinMod"] == "module"
    assert not out["sanitizedHasToken"]
    for forbidden in ("recentAudit", "guardrails", "pendingApprovals", "humanToken"):
        assert forbidden not in out["sanitizedKeys"]
    assert out["okTool"]["ok"] is True
    assert out["blockedUi"]["ok"] is False
    assert out["blockedKv"]["ok"] is False
    assert out["blockedFs"]["ok"] is False
    assert out["blockedWrongNs"]["ok"] is False
    assert out["sandboxAttrs"] == {"sandbox": "allow-scripts", "referrerpolicy": "no-referrer"}
    assert out["lensOpen"]["mounted"] is True
    assert out["lensOpen"]["src"] == "/tools/spatial_lens/index.html"
    assert out["lensClosed"]["mounted"] is False
    assert out["lensClosed"]["src"] == "about:blank"
    assert out["lensClosed"]["idleGpuPct"] == 0


def test_wave_c_webmcp_mirror_checkargs_and_skin_namespaces():
    out = _run_node_module(
        """
        import {
          checkArgs,
          normalizeToolResultForMCP,
          computeWebMCPPolicyCounts,
          createWebMCPController,
        } from "./studio_v2/modules/webmcp.js";

        // Mock secure browser with native document.modelContext
        const registered = new Map();
        globalThis.window = { isSecureContext: true };
        globalThis.document = {
          getElementById: () => null,
          modelContext: {
            registerTool(spec, opts) {
              registered.set(spec.name, spec);
              opts?.signal?.addEventListener("abort", () => registered.delete(spec.name));
            },
          },
        };

        const missing = checkArgs({ required: ["query"], properties: { query: { type: "string" } } }, {});
        const badEnum = checkArgs({ properties: { tier: { type: "string", enum: ["T1", "T2"] } } }, { tier: "T9" });
        const valid = checkArgs({ required: ["query"], properties: { query: { type: "string" } } }, { query: "webmcp" });
        const mcpImg = normalizeToolResultForMCP({ ok: true, dataUrls: ["data:image/png;base64,AAAA"] });

        const ctrl = createWebMCPController({
          state: { activeDoor: "chat", studioState: { busRevision: 3, activeBricks: [] } },
        });
        const tools = __TOOLS__;
        globalThis.fetch = async () => ({ ok: true, status: 200, text: async () => "{}", json: async () => ({ result: { tools } }) });
        await ctrl.loadActions();
        const beforeNames = [...registered.keys()];

        ctrl.setSkinTools([
          { name: "book.open_scene", description: "Open scene", risk: "read_ui", skinId: "chronicler", handler: async () => ({ ok: true }) },
          { name: "craft.set_focus_mode", description: "Focus mode", risk: "read_ui", skinId: "chronicler_craft", handler: async () => ({ ok: true }) },
          { name: "graph.focus_node", description: "Focus node", risk: "read_ui", skinId: "graph_explorer", handler: async () => ({ ok: true }) },
        ]);
        const afterNames = [...registered.keys()];
        const counts = computeWebMCPPolicyCounts(
          afterNames.map((n) => ({ name: n, risk: n === "load" ? "mutate" : "read_ui" })),
          { webmcp_policies: { "graph.focus_node": "deny" } }
        );
        ctrl.destroy();
        const afterDestroy = [...registered.keys()];

        console.log(JSON.stringify({
          missing,
          badEnum,
          valid,
          mcpImg,
          beforeNames,
          afterNames,
          counts,
          afterDestroy,
        }));
        """.replace("__TOOLS__", json.dumps(pilot_actions.tools()))
    )

    assert out["missing"]["ok"] is False and "query" in out["missing"]["missing"]
    assert out["badEnum"]["ok"] is False
    assert out["valid"]["ok"] is True
    assert out["mcpImg"]["content"][1]["type"] == "image"
    assert "kvlink_kb_search" in out["beforeNames"]
    assert "kvlink_switch_workspace" in out["beforeNames"]
    for ns_tool in ("book.open_scene", "craft.set_focus_mode", "graph.focus_node"):
        assert ns_tool in out["afterNames"]
    assert out["counts"]["deny"] == 1
    assert out["counts"]["confirm"] >= 1
    assert out["counts"]["auto"] >= 1
    assert out["afterDestroy"] == []


def test_wave_c_no_token_leak_and_no_banned_nomenclature():
    for rel in (
        "modules/skin_host.js",
        "modules/skin_sdk_shim.js",
        "modules/skin_iframe_bridge.js",
        "modules/webmcp.js",
        "index.html",
        "app.js",
    ):
        txt = (STUDIO_V2_DIR / rel).read_text(encoding="utf-8")
        if rel != "index.html":
            assert "__STUDIO_HUMAN_TOKEN__" not in txt, f"{rel} must not read window.__STUDIO_HUMAN_TOKEN__"
        lower = txt.lower()
        for banned in ("zero-asr", "bantam", "deaf"):
            assert banned not in lower, f"Banned term '{banned}' found in {rel}"

    # Verify theme_changed broadcast is wired from Settings -> skinHost
    app_txt = (STUDIO_V2_DIR / "app.js").read_text(encoding="utf-8")
    assert "skinHost?.broadcastTheme(themeId)" in app_txt
    assert "onThemeChanged(themeId)" in app_txt


def test_wave_c_default_skin_stylesheet_for_omitted_manifest_styles():
    out = _run_node_module(
        """
        import { resolveSkinStylesheetHref } from "./studio_v2/modules/skin_host.js";
        console.log(JSON.stringify({
          omitted: resolveSkinStylesheetHref({ id: "code_ide", base_url: "/skins/code_ide" }),
          explicit: resolveSkinStylesheetHref({ id: "chronicler", base_url: "/skins/chronicler", styles: "styles.css" }),
          disabled: resolveSkinStylesheetHref({ id: "plain", base_url: "/skins/plain", styles: false }),
        }));
        """
    )
    assert out["omitted"] == "/skins/code_ide/styles.css"
    assert out["explicit"] == "/skins/chronicler/styles.css"
    assert out["disabled"] is None


def test_wave_c_skin_host_switcher_rollback_and_workspace_files_truthful_badge():
    # Static contract guard: workspace_files.js must never fabricate "T1" when kv_tier is absent
    wf_src = (STUDIO_V2_DIR / "modules" / "workspace_files.js").read_text(encoding="utf-8")
    assert 'f.kv_tier || "T1"' not in wf_src
    assert "f.kv_tier || 'T1'" not in wf_src

    out = _run_node_module(
        """
        const elements = new Map();
        function makeEl(id, extra = {}) {
          const listeners = new Map();
          const el = {
            id,
            value: "",
            innerHTML: "",
            textContent: "",
            dataset: {},
            options: [],
            classList: {
              _set: new Set(),
              add(c) { this._set.add(c); },
              remove(c) { this._set.delete(c); },
              toggle(c, force) {
                if (force === undefined) {
                  if (this._set.has(c)) this._set.delete(c);
                  else this._set.add(c);
                } else if (force) this._set.add(c);
                else this._set.delete(c);
              },
            },
            setAttribute(k, v) { this[k] = v; },
            appendChild(child) {
              if (this.options && child.value !== undefined) this.options.push(child);
              this._lastChild = child;
              return child;
            },
            remove() {},
            addEventListener(type, fn) { listeners.set(type, fn); },
            dispatch(type, ev) { return listeners.get(type)?.(ev); },
            ...extra,
          };
          elements.set(id, el);
          return el;
        }

        const switcher = makeEl("workspace-stage-switcher");
        makeEl("workspace-skin-host");
        makeEl("workspace-companion-host");
        makeEl("workspace-stage-title");
        makeEl("workspace-stage-tabs");
        makeEl("workspace-files-list");
        makeEl("workspace-files-drawer");
        makeEl("btn-workspace-files-toggle");

        globalThis.document = {
          documentElement: { dataset: { theme: "obsidian-dark" } },
          getElementById: (id) => elements.get(id) || null,
          createElement: (tag) => makeEl(`_${tag}`),
          addEventListener() {},
        };
        globalThis.window = { addEventListener() {} };
        globalThis.fetch = async () => {
          const payload = {
            ok: true,
            skins: [],
            files: [
              { path: "mounted_no_tier.py", mounted: true },
              { path: "mounted_t2.py", mounted: true, kv_tier: "T2" },
              { path: "unmounted.py", mounted: false },
            ],
          };
          return {
            ok: true,
            status: 200,
            headers: { get: () => "application/json" },
            text: async () => JSON.stringify(payload),
            json: async () => payload,
          };
        };

        import { createSkinHostController } from "./studio_v2/modules/skin_host.js";
        import {
          createWorkspaceFilesDrawer,
          resolveWorkspaceFileTierLabel,
        } from "./studio_v2/modules/workspace_files.js";

        const host = createSkinHostController({ state: { studioState: {}, theme: "obsidian-dark" } });
        host.wire();

        // 1. Mount spatial_lens -> switcher syncs to "spatial_lens"
        const r1 = await host.mountWorkspace("spatial_lens");
        const afterMountValue = switcher.value;

        // 2. Simulate switcher change to an unknown workspace -> must roll back switcher.value to "spatial_lens"
        switcher.value = "nonexistent_skin";
        switcher.dispatch("change", { target: switcher });
        await new Promise((r) => setTimeout(r, 30));
        const afterFailedSwitchValue = switcher.value;

        // 3. unmountWorkspace() must cleanly reset switcher.value to ""
        host.unmountWorkspace();
        const afterUnmountValue = switcher.value;

        // 4. Workspace files drawer truthful badge (no fabricated "T1")
        const drawer = createWorkspaceFilesDrawer();
        await drawer.sync(true);
        const listHtml = elements.get("workspace-files-list").innerHTML;

        console.log(JSON.stringify({
          r1Ok: r1.ok,
          afterMountValue,
          afterFailedSwitchValue,
          afterUnmountValue,
          activeAfterUnmount: host.getActiveWorkspaceId(),
          tierMountedNoTier: resolveWorkspaceFileTierLabel({ path: "a.py", mounted: true }),
          tierExplicitT2: resolveWorkspaceFileTierLabel({ path: "b.py", mounted: true, kv_tier: "T2" }),
          tierUnmounted: resolveWorkspaceFileTierLabel({ path: "c.py", mounted: false }),
          listHtml,
        }));
        """
    )

    assert out["r1Ok"] is True
    assert out["afterMountValue"] == "spatial_lens"
    assert out["afterFailedSwitchValue"] == "spatial_lens"
    assert out["afterUnmountValue"] == ""
    assert out["activeAfterUnmount"] is None
    assert out["tierMountedNoTier"] == "Mounted"
    assert out["tierExplicitT2"] == "T2"
    assert out["tierUnmounted"] == "—"
    assert 'data-kv-tier="Mounted"' in out["listHtml"]
    assert 'title="The model has this file in its memory. Press to take it out."' in out["listHtml"]
    assert 'data-kv-tier="T2"' in out["listHtml"]
    assert 'title="The model has this file in its memory (T2). Press to take it out."' in out["listHtml"]
    assert "(T1)" not in out["listHtml"]
    assert 'data-kv-tier="T1"' not in out["listHtml"]


def test_wave_c_validate_all_builtin_skins():
    skin_dirs = sorted(p for p in (REPO_ROOT / "studio" / "skins").iterdir() if p.is_dir())
    proc = subprocess.run(
        ["python3", str(REPO_ROOT / "studio" / "validate_skin.py"), *[str(d) for d in skin_dirs]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"validate_skin.py failed:\n{proc.stdout}\n{proc.stderr}"


def test_wave_c_live_server_endpoints_and_v2_shell(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "README.md").write_text("# Workspace\nHello KVDeck Wave C.\n", encoding="utf-8")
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

        html = urllib.request.urlopen(f"{base}/v2/", timeout=5).read().decode("utf-8")
        for anchor in (
            'id="btn-mode-chat"',
            'id="btn-mode-code"',
            'id="nav-more"',
            'id="sidebar-more-flyout"',
            'data-open-workspace="chronicler"',
            'data-open-workspace="graph_explorer"',
            'data-open-workspace="spatial_lens"',
            'data-open-door="tools"',
            'id="door-workspace"',
            'id="workspace-skin-host"',
            'id="workspace-companion-host"',
            'id="door-tools"',
            'id="v2-kb-search-form"',
            'id="btn-v2-pin-kb"',
        ):
            assert anchor in html, f"Missing Wave C anchor {anchor} in /v2/index.html"

        for js_path in ("/v2/modules/skin_host.js", "/v2/modules/skin_sdk_shim.js", "/v2/modules/webmcp.js"):
            resp = urllib.request.urlopen(f"{base}{js_path}", timeout=5)
            assert resp.status == 200

        req_skins = urllib.request.Request(f"{base}/api/studio/skins", headers={"X-Studio-Human-Token": token})
        skins_data = json.loads(urllib.request.urlopen(req_skins, timeout=5).read().decode("utf-8"))
        skin_ids = {s["id"] for s in skins_data.get("skins", [])}
        assert {"chronicler", "chronicler_craft", "code_ide", "graph_explorer"}.issubset(skin_ids)

        req_kb = urllib.request.Request(
            f"{base}/api/studio/kb/search?q=webmcp&top_k=4",
            headers={"X-Studio-Human-Token": token},
        )
        kb_data = json.loads(urllib.request.urlopen(req_kb, timeout=5).read().decode("utf-8"))
        assert kb_data.get("ok") is True

        req_pin = urllib.request.Request(
            f"{base}/api/studio/kb/pin_brick",
            data=b"{}",
            method="POST",
            headers={"X-Studio-Human-Token": token, "Content-Type": "application/json"},
        )
        pin_data = json.loads(urllib.request.urlopen(req_pin, timeout=5).read().decode("utf-8"))
        assert pin_data.get("ok") is True
        assert pin_data.get("primer_id") == "canon:docs_md:v1"
    finally:
        srv.shutdown()
        srv.server_close()

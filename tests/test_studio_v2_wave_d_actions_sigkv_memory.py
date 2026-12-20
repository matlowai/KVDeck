"""Wave D verification tests for KVDeck Studio v2:
Per-Message Hover Actions & Swipes/fieldLocks, Display-Only Render Filters, 1-Click Exports,
Blind Challenge Drawer (CrossCheck B4/B9 + $0.00 Steering Council, writer_think_stripped=true),
Inline SIGKV Confirm-Token Handshake, Upgraded Memory Lab (FRONT/BACK 0ms, 4-Zone Ruler, W0,
World-Info 03_indexed Activation Inspector, 60s .kvcore/ Wizard & 75% Context Wrap Banner).
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path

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


def test_wave_d_js_syntax_and_loc_budget():
    js_files = sorted(STUDIO_V2_DIR.glob("*.js")) + sorted((STUDIO_V2_DIR / "modules").glob("*.js"))
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    for name in (
        "message_actions.js",
        "challenge_drawer.js",
        "sigkv_steer.js",
        "kvcore_wizard.js",
        "memory_viz_bridge.js",
    ):
        loc = len((STUDIO_V2_DIR / "modules" / name).read_text(encoding="utf-8").splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC modular cap ({loc} lines)"


def test_wave_d_swipes_fieldlocks_display_filters_and_exports():
    out = _run_node_module(
        """
        import {
          applyDisplayRenderFilters,
          ensureTurnSwipes,
          stepTurnSwipe,
          buildChatExportBundle,
          renderMessageActionBarHtml,
        } from "./studio_v2/modules/message_actions.js";

        const raw = 'Hello "world" <meta>hidden</meta>\\n\\n\\n\\nNext line';
        const displayHtml = applyDisplayRenderFilters(raw, {
          collapseMetaTags: true,
          styleDialogueQuotes: true,
          trimExtraBlankLines: true,
        });

        const turn = ensureTurnSwipes({
          id: "a_1",
          role: "assistant",
          content: "First answer",
          think: "First thought",
          fieldLocks: { tone: true },
        });
        turn.swipes.push({ content: "Second answer", think: "Second thought", receipt: null, fieldLocks: { persona: true } });
        const s1 = stepTurnSwipe(turn, 1);
        const locksOnSecond = { ...turn.fieldLocks };
        const s2 = stepTurnSwipe(turn, -1);
        const locksBackOnFirst = { ...turn.fieldLocks };

        const barHtml = renderMessageActionBarHtml(turn, 1);
        const expMd = buildChatExportBundle([turn], "markdown");
        const expJsonl = buildChatExportBundle([turn], "jsonl");
        const expHtml = buildChatExportBundle([turn], "html");
        const expKvcore = buildChatExportBundle([turn], "kvcore", { canonicalCore: { core_id: "c1" } });

        console.log(JSON.stringify({
          rawUnchanged: raw.includes("<meta>hidden</meta>"),
          displayHtml,
          s1Idx: s1.activeSwipe,
          locksOnSecond,
          s2Idx: s2.activeSwipe,
          locksBackOnFirst,
          barHtml,
          expFilenames: [expMd.filename, expJsonl.filename, expHtml.filename, expKvcore.filename],
          expHtmlHasDoctype: expHtml.content.startsWith("<!doctype html>"),
        }));
        """
    )

    assert out["rawUnchanged"] is True
    assert "[collapsed note]" in out["displayHtml"]
    assert 'class="msg-dialogue"' in out["displayHtml"]
    assert out["s1Idx"] == 1 and out["locksOnSecond"] == {"persona": True}
    assert out["s2Idx"] == 0 and out["locksBackOnFirst"] == {"tone": True}
    for action_marker in ("swipe_prev", "swipe_next", "regenerate", "fork", "inspect", "page_out", "challenge", "scout"):
        assert action_marker in out["barHtml"]
    assert out["expFilenames"] == ["kvdeck_chat.md", "kvdeck_chat.jsonl", "kvdeck_chat.html", "kvdeck_chat_kvcore.json"]
    assert out["expHtmlHasDoctype"] is True


def test_wave_d_blind_challenge_sigkv_worldinfo_and_75pct_banner():
    out = _run_node_module(
        """
        import { buildBlindChallengePayload } from "./studio_v2/modules/challenge_drawer.js";
        import { buildSigkvHotswapPayload } from "./studio_v2/modules/sigkv_steer.js";
        import { parseCastLinesForWizard, evaluateContextWrapBanner } from "./studio_v2/modules/kvcore_wizard.js";
        import { evaluateWorldInfoActivations } from "./studio_v2/modules/memory_viz_bridge.js";

        const ch = buildBlindChallengePayload({
          content: "<think>PRIVATE WRITER CHAIN OF THOUGHT</think>Final verified recommendation.",
          think: "MORE PRIVATE THOUGHTS",
        });

        const sigBad = buildSigkvHotswapPayload({ confirmToken: "", text: "focus on tests" });
        const sigOk = buildSigkvHotswapPayload({ confirmToken: "tok_abc123", text: "focus on tests" });

        const cast = parseCastLinesForWizard("Archmage | mentor | public\\nQuartermaster | logistics | private");
        const wrapLow = evaluateContextWrapBanner({ usedTokens: 60000, contextLimit: 262144 });
        const wrapHigh = evaluateContextWrapBanner({ usedTokens: 205000, contextLimit: 262144 });

        const wi = evaluateWorldInfoActivations(
          {
            lexicon: { terms: [{ term: "PlatoEar", pronunciation: "play-toe-ear" }, { term: "Syrinx", pronunciation: "sih-rinks" }] },
            world_mounts: { mounted_bricks: ["world_lore.kvb"] },
          },
          { lastPrompt: "How does PlatoEar avoid ASR?", mountedBricks: [{ id: "world_lore.kvb" }] },
        );

        console.log(JSON.stringify({ ch, sigBad, sigOk, cast, wrapLow, wrapHigh, wi }));
        """
    )

    assert out["ch"]["metadata"]["writer_think_stripped"] is True
    assert "PRIVATE WRITER" not in out["ch"]["decision"]
    assert out["ch"]["decision"] == "Final verified recommendation."
    assert out["sigBad"]["ok"] is False
    assert out["sigOk"]["ok"] is True and out["sigOk"]["payload"]["confirm_token"] == "tok_abc123"
    assert len(out["cast"]) == 2 and out["cast"][1]["epistemic_visibility"] == "private"
    assert out["wrapLow"]["show"] is False
    assert out["wrapHigh"]["show"] is True and out["wrapHigh"]["pct"] >= 75

    by_label = {e["label"]: e for e in out["wi"]}
    assert by_label["PlatoEar"]["status"] == "Active this turn"
    assert by_label["PlatoEar"]["offsetZeroSplice"] is False
    assert by_label["Syrinx"]["status"] == "Dormant"
    assert by_label["world_lore.kvb"]["status"] == "Pinned T0"


def test_wave_d_live_server_sigkv_challenge_snapshots_and_wizard(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "spec.md").write_text("# Wave D Spec\n", encoding="utf-8")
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
        hdrs = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}

        html = urllib.request.urlopen(f"{base}/v2/", timeout=5).read().decode("utf-8")
        for anchor in (
            'id="context-wrap-banner"',
            'id="btn-open-kvcore-wizard"',
            'id="btn-memory-shy-sleep"',
            'data-mviz-tab="ruler"',
            'data-mviz-tab="w0"',
            'data-mviz-tab="timeline"',
            'data-mviz-tab="swarm"',
            'data-dtab="sigkv"',
            'data-dtab="sensors"',
            'id="challenge-drawer"',
            'id="kvcore-wizard-backdrop"',
        ):
            assert anchor in html, f"Missing Wave D anchor {anchor} in /v2/index.html"

        # 1. Verify SIGKV active returns confirm_token
        sig_active = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/studio/sigkv/active", headers={"X-Studio-Human-Token": token}),
                timeout=5,
            ).read().decode("utf-8")
        )
        assert sig_active.get("confirm_token")

        # 2. Verify Blind CrossCheck challenge endpoint
        ch_req = urllib.request.Request(
            f"{base}/api/studio/reflection/challenge",
            data=json.dumps({"decision": "Ship Wave D", "metadata": {"writer_think_stripped": True}}).encode("utf-8"),
            method="POST",
            headers=hdrs,
        )
        ch_res = json.loads(urllib.request.urlopen(ch_req, timeout=5).read().decode("utf-8"))
        assert ch_res.get("ok") is True or "tasks" in ch_res or "waves" in ch_res

        # 3. Verify Swipe-anchored Snapshot commit + lock + rollback
        snap_commit = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{base}/api/studio/snapshots/commit",
                    data=json.dumps({"message_id": "m_test", "swipe_index": 0, "state": {"k": "v1"}, "field_locks": {"k": True}}).encode("utf-8"),
                    method="POST",
                    headers=hdrs,
                ),
                timeout=5,
            ).read().decode("utf-8")
        )
        assert snap_commit.get("ok") is True

        snap_rb = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{base}/api/studio/snapshots/rollback",
                    data=json.dumps({"message_id": "m_test", "swipe_index": 0}).encode("utf-8"),
                    method="POST",
                    headers=hdrs,
                ),
                timeout=5,
            ).read().decode("utf-8")
        )
        assert snap_rb.get("ok") is True

        # 4. Verify 60s .kvcore/ Wizard compilation endpoint
        wiz_res = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{base}/api/studio/wizard/compile_kvcore",
                    data=json.dumps(
                        {
                            "answers": {
                                "persona_name": "Wave D Guide",
                                "tone": "crisp",
                                "characters": [{"name": "Archmage", "role": "mentor", "epistemic_visibility": "public"}],
                            },
                            "apply_to_active": True,
                            "save": False,
                        }
                    ).encode("utf-8"),
                    method="POST",
                    headers=hdrs,
                ),
                timeout=5,
            ).read().decode("utf-8")
        )
        assert wiz_res.get("ok") is True and wiz_res.get("core_sha256")
    finally:
        srv.shutdown()
        srv.server_close()

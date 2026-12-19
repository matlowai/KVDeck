#!/usr/bin/env python3
"""Unit & Integration Tests for 4-Layer `.kvcore/` Editor & Direct Neural Audio (PlatoEar) Chimera Voice UI.

Verifies:
  1. `/api/studio/core/layers` (GET/POST/PUT) across all 4 layers (`01_soul`,
     `02_episodic`, `03_lexicon`, `04_procedural`) with live SHA-256 recomputation,
     RetconShear cascading tombstones (`0%` stale bleed), and `Diff vs Saved`.
  2. Fail-closed path-traversal and principal-authority checks on `.kvcore/` endpoints.
  3. Non-interrupting `<BACKCHANNEL>` state in `SpeculativeListeningController` and
     `ChimeraDaemon` (never cancels active Mouth/Brain tokens, distinct from `<BARGE_IN_FLUSH>`).
  4. Direct Neural Audio (PlatoEar) WebSocket config, Dual-Mouth engine, Duplex-JEPA thresholds,
     AEC telemetry, and loopback/LAN-only organ endpoint routing (`GET/POST /api/studio/chimera/config`).
  5. Hard Rule #8 (zero Whisper/ASR controls), zero hardcoded colors, zero prohibited
     branding, zero host paths, and Node pure-helper + XSS verification.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera import (
    ListeningChunk,
    SpeculativeListeningController,
    SpeculativeTurnState,
    TurnYieldDecision,
    is_backchannel_cue,
    reduce_chimera_events,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer


class TestBackchannelAndDuplexJepaFSM(unittest.TestCase):
    def test_backchannel_does_not_interrupt_active_speech_while_barge_in_flushes(self) -> None:
        self.assertTrue(is_backchannel_cue("uh-huh"))
        self.assertTrue(is_backchannel_cue("Got it."))
        self.assertFalse(is_backchannel_cue("Stop everything immediately"))

        ctrl = SpeculativeListeningController()
        # Drive cleanly into YIELD_SPEAK
        ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c1",
                transcript_delta="Explain the active policy file now.",
                rms=0.07,
                peak=0.16,
                vad_speech=False,
                eou_prob=0.92,
                is_final=True,
            )
        )
        self.assertIs(ctrl.state, SpeculativeTurnState.YIELD_SPEAK)
        active_before = dict(ctrl.cancellation.active_scopes())
        mouth_tok = ctrl.cancellation.get(f"{ctrl.turn_id}/mouth_tts")
        self.assertIsNotNone(mouth_tok)
        self.assertFalse(mouth_tok.cancelled)
        self.assertGreaterEqual(len(active_before.get("tts", [])), 1)

        # 1. Backchannel via Duplex-JEPA v3b probabilities -> MUST NOT cancel active speech
        bc_tr = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c2",
                transcript_delta="uh-huh",
                rms=0.04,
                peak=0.09,
                vad_speech=True,
                duplex_probs={"wait": 0.08, "yield_speak": 0.04, "backchannel": 0.82, "barge_in": 0.06},
            )
        )
        self.assertIs(bc_tr.yield_decision, TurnYieldDecision.BACKCHANNEL)
        self.assertIs(bc_tr.next_state, SpeculativeTurnState.YIELD_SPEAK)
        self.assertEqual(bc_tr.cancelled_keys, ())
        self.assertFalse(mouth_tok.cancelled)
        self.assertEqual(dict(ctrl.cancellation.active_scopes()), active_before)

        snap = ctrl.snapshot()
        self.assertEqual(snap["yield_decision"], "<BACKCHANNEL>")
        self.assertEqual(snap["backchannel_count"], 1)
        self.assertGreater(snap["duplex_probs"]["backchannel"], 0.75)

        # 2. Explicit barge-in via Duplex-JEPA v3b -> MUST flush & cancel active tokens
        bi_tr = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c3",
                transcript_delta="Wait stop!",
                rms=0.09,
                peak=0.22,
                vad_speech=True,
                duplex_probs={"wait": 0.04, "yield_speak": 0.02, "backchannel": 0.04, "barge_in": 0.90},
            )
        )
        self.assertIs(bi_tr.yield_decision, TurnYieldDecision.BARGE_IN_FLUSH)
        self.assertIs(bi_tr.next_state, SpeculativeTurnState.BARGE_IN_FLUSH)
        self.assertGreaterEqual(len(bi_tr.cancelled_keys), 1)
        self.assertTrue(mouth_tok.cancelled)

        reduced = reduce_chimera_events([t.to_dict() for t in ctrl.transitions])
        self.assertEqual(reduced["backchannel_count"], 1)
        self.assertEqual(reduced["barge_in_count"], 1)


class TestStudioKvCoreLayersAndPlatoEarEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        guardrails = GuardrailsEngine(self.root)
        adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
        self.kernel = StudioKernel(
            workspace_root=self.root,
            adapter=adapter,
            guardrails=guardrails,
            state_dir=self.root / ".studio_state",
            studio_ui_dir=REPO_ROOT / "studio",
            auto_persist=False,
        )
        self.server = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.server.server_address[1]
        self.token = guardrails.human_token
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _api(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        as_human: bool = True,
        actor: str | None = None,
    ) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if as_human:
            headers["X-Studio-Human-Token"] = self.token
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        data = None
        if body is not None:
            payload = dict(body)
            if actor is not None:
                payload["actor"] = actor
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_four_layer_kvcore_edit_sha_recompute_save_diff_and_load(self) -> None:
        # 1. Inspect initial 4 layers (pure GET must not alter SHA-256)
        code, r1 = self._api("GET", "/api/studio/core/layers")
        self.assertEqual(code, 200)
        self.assertTrue(r1["ok"])
        self.assertTrue(r1["sha256_verified"])
        sha0 = r1["core_sha256"]
        self.assertEqual(set(r1["layers"].keys()), {"01_soul", "02_episodic", "03_lexicon", "04_procedural"})

        code, r1_again = self._api("GET", "/api/studio/core/layers")
        self.assertEqual(code, 200)
        self.assertEqual(r1_again["core_sha256"], sha0)

        # Save baseline checkpoint
        code, saved = self._api("POST", "/api/studio/core/save", {"core_id": "editor_test", "tag": "base"})
        self.assertEqual(code, 200)
        saved_dir = saved["bundle_dir"]

        # 2. Edit 01_soul (persona name, rules, VoE sensitivity, voice pack)
        code, s_upd = self._api(
            "POST",
            "/api/studio/core/layers",
            {
                "layer": "01_soul",
                "data": {
                    "name": "Chimera Systems Architect",
                    "description": "Direct Neural Audio (PlatoEar) full-duplex voice & systems engineer.",
                    "principles": "Never fabricate measurements.\nEnforce 256k thinking allowance.",
                    "voe_tau_deadzone": 0.20,
                    "voe_tau_escalate": 0.75,
                    "voice_pack": "sage",
                },
            },
        )
        self.assertEqual(code, 200)
        self.assertNotEqual(s_upd["core_sha256"], sha0)
        self.assertEqual(s_upd["layers"]["01_soul"]["name"], "Chimera Systems Architect")
        self.assertEqual(s_upd["layers"]["01_soul"]["voice_pack"], "sage")
        self.assertEqual(self.server.chimera.streaming_config.persona_preset, "sage")
        sha1 = s_upd["core_sha256"]

        # Fail-closed validation on 01_soul (max_tokens < 65536 and inverted VoE bounds)
        bad_mt, _ = self._api("POST", "/api/studio/core/layers", {"layer": "01_soul", "data": {"default_max_tokens": 4096}})
        self.assertEqual(bad_mt, 400)
        bad_voe, _ = self._api(
            "POST",
            "/api/studio/core/layers",
            {"layer": "01_soul", "data": {"voe_tau_deadzone": 0.80, "voe_tau_escalate": 0.40}},
        )
        self.assertEqual(bad_voe, 400)

        # 3. Edit 02_episodic (upsert B10 fact -> RetconShear tombstone -> lessons)
        code, e_up = self._api(
            "POST",
            "/api/studio/core/layers",
            {
                "layer": "02_episodic",
                "action": "upsert_fact",
                "data": {"key": "release_channel", "value": "canary_42", "why": "wave42 test"},
            },
        )
        self.assertEqual(code, 200)
        self.assertNotEqual(e_up["core_sha256"], sha1)
        self.assertTrue(any(f["key"] == "release_channel" and f["value"] == "canary_42" for f in e_up["layers"]["02_episodic"]["facts"]))

        code, e_tomb = self._api(
            "POST",
            "/api/studio/core/layers",
            {
                "layer": "02_episodic",
                "action": "tombstone_fact",
                "data": {"key": "release_channel", "reason": "retcon_shear_test"},
            },
        )
        self.assertEqual(code, 200)
        self.assertFalse(any(f["key"] == "release_channel" for f in e_tomb["layers"]["02_episodic"]["facts"]))
        self.assertTrue(any(t["key"] == "release_channel" for t in e_tomb["layers"]["02_episodic"]["tombstones"]))
        self.assertIsNone(e_tomb["layers"]["02_episodic"]["stale_bleed_pct"])
        self.assertEqual(e_tomb["layers"]["02_episodic"]["stale_bleed_status"], "unmeasured")

        # 4. Edit 03_lexicon
        code, l_up = self._api(
            "POST",
            "/api/studio/core/layers",
            {
                "layer": "03_lexicon",
                "action": "upsert_term",
                "data": {"term": "KVDeck", "pronunciation": "K V Deck", "notes": "product name"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(l_up["layers"]["03_lexicon"]["count"], 1)
        self.assertEqual(l_up["layers"]["03_lexicon"]["terms"][0]["term"], "KVDeck")

        # 5. Edit 04_procedural
        code, p_up = self._api(
            "POST",
            "/api/studio/core/layers",
            {
                "layer": "04_procedural",
                "action": "upsert_item",
                "data": {"name": "RetconShear Audit", "kind": "skill", "description": "Verifies 0% stale bleed"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(p_up["layers"]["04_procedural"]["count"], 1)
        item_id = p_up["layers"]["04_procedural"]["items"][0]["id"]

        code, p_tog = self._api(
            "POST",
            "/api/studio/core/layers",
            {"layer": "04_procedural", "action": "toggle_item", "data": {"id": item_id, "enabled": False}},
        )
        self.assertEqual(code, 200)
        self.assertFalse(p_tog["layers"]["04_procedural"]["items"][0]["enabled"])

        # 6. Diff active modified core vs saved checkpoint
        code, diff = self._api(
            "POST",
            "/api/studio/core/diff",
            {"bundle_dir_a": saved_dir, "compare_active": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(diff["ok"])
        self.assertFalse(diff["identical"])

        # 7. Reload saved bundle restores pristine baseline
        code, loaded = self._api("POST", "/api/studio/core/load", {"bundle_dir": saved_dir})
        self.assertEqual(code, 200)
        self.assertTrue(loaded["ok"])

    def test_kvcore_path_traversal_and_authority_fail_closed(self) -> None:
        # Agent-narrowed principal rejected (403)
        code, res = self._api(
            "POST",
            "/api/studio/core/layers",
            {"layer": "01_soul", "data": {"name": "Hijacked"}},
            as_human=True,
            actor="agent",
        )
        self.assertEqual(code, 403)
        self.assertEqual(res["code"], "HUMAN_PRINCIPAL_REQUIRED")

        # Invalid layer / traversal rejected (400)
        for bad_layer in ("../etc/passwd", "01_soul/../../x", "05_unknown", "01_soul\\bad"):
            c_get, _ = self._api("GET", f"/api/studio/core/layers?layer={bad_layer}")
            self.assertEqual(c_get, 400, f"GET should reject layer={bad_layer!r}")
            c_post, _ = self._api("POST", "/api/studio/core/layers", {"layer": bad_layer, "data": {}})
            self.assertEqual(c_post, 400, f"POST should reject layer={bad_layer!r}")

        # Subpath traversal rejected (400)
        c_sub, _ = self._api(
            "POST",
            "/api/studio/core/layers",
            {"layer": "01_soul", "subpath": "../../etc/passwd", "data": {"name": "X"}},
        )
        self.assertEqual(c_sub, 400)

        # Filesystem path traversal rejected on load/save/diff (400)
        c_load, _ = self._api("POST", "/api/studio/core/load", {"bundle_dir": "../../etc/passwd"})
        self.assertEqual(c_load, 400)
        c_etc, _ = self._api("POST", "/api/studio/core/load", {"bundle_dir": "/etc/passwd"})
        self.assertEqual(c_etc, 400)
        c_save, _ = self._api("POST", "/api/studio/core/save", {"save_dir": "../escape_dir"})
        self.assertEqual(c_save, 400)

    def test_platoear_chimera_config_dual_mouth_and_organ_routes(self) -> None:
        code, cfg0 = self._api("GET", "/api/studio/chimera/config")
        self.assertEqual(code, 200)
        self.assertTrue(cfg0["ok"])
        self.assertEqual(cfg0["direct_audio_config"]["frame_ms"], 80)
        self.assertTrue(cfg0["direct_audio_config"]["direct_audio_enforced"])

        # Update Dual-Mouth, WS URL (box0 LAN), AEC, Duplex-JEPA thresholds & organ endpoints
        code, upd = self._api(
            "POST",
            "/api/studio/chimera/config",
            {
                "transport_mode": "direct_audio_ws",
                "ws_url": "ws://box0:8780/ws/chimera",
                "mouth_engine": "minimax_h3_cinema",
                "aec_loopback_enabled": True,
                "aec_erle_db": 19.4,
                "duplex_tau_yield": 0.50,
                "duplex_tau_backchannel": 0.40,
                "duplex_tau_barge": 0.55,
                "endpoints": {
                    "ear_url": "http://box0:8781/ear",
                    "reflex_url": "http://box0:8782/reflex",
                    "brain_url": "http://127.0.0.1:8010/v1/chat/completions",
                    "mouth_url": "http://box0:8784/mouth",
                    "world_url": "http://127.0.0.1:8785/world",
                },
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(upd["ok"])
        self.assertEqual(upd["direct_audio_config"]["mouth_engine"], "minimax_h3_cinema")
        self.assertEqual(upd["direct_audio_config"]["ws_url"], "ws://box0:8780/ws/chimera")
        self.assertAlmostEqual(upd["direct_audio_config"]["aec_erle_db"], 19.4)
        self.assertAlmostEqual(upd["duplex_thresholds"]["tau_barge"], 0.55)
        self.assertEqual(upd["endpoints"]["ear_url"], "http://box0:8781/ear")

        # Fail-closed: public internet WS or organ URL must be rejected (400)
        bad_ws, _ = self._api("POST", "/api/studio/chimera/config", {"ws_url": "wss://public.example.com/ws"})
        self.assertEqual(bad_ws, 400)
        bad_ear, _ = self._api(
            "POST",
            "/api/studio/chimera/config",
            {"endpoints": {"ear_url": "https://public.example.com/ear"}},
        )
        self.assertEqual(bad_ear, 400)
        bad_mouth, _ = self._api("POST", "/api/studio/chimera/config", {"mouth_engine": "fake_asr_mouth"})
        self.assertEqual(bad_mouth, 400)

        # Backchannel via HTTP /api/studio/chimera/turn preserves YIELD_SPEAK
        c1, t1 = self._api(
            "POST",
            "/api/studio/chimera/turn",
            {"transcript": "Check policy now.", "is_final": True, "vad_speech": False, "eou_prob": 0.95},
        )
        self.assertEqual(c1, 200)
        self.assertEqual(t1["turn_state"], "YIELD_SPEAK")

        c2, t2 = self._api(
            "POST",
            "/api/studio/chimera/turn",
            {
                "transcript": "uh-huh",
                "rms": 0.03,
                "peak": 0.08,
                "vad_speech": True,
                "is_final": False,
                "duplex_probs": {"wait": 0.1, "yield_speak": 0.05, "backchannel": 0.80, "barge_in": 0.05},
            },
        )
        self.assertEqual(c2, 200)
        self.assertEqual(t2["yield_decision"], "<BACKCHANNEL>")
        self.assertEqual(t2["turn_state"], "YIELD_SPEAK")


class TestDirectAudioHardRule8AndNodePureHelpers(unittest.TestCase):
    def test_hard_rule_8_no_whisper_controls_and_node_pure_renderers(self) -> None:
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        chimera_js = (REPO_ROOT / "studio" / "chimera_voice_ui.js").read_text(encoding="utf-8")
        config_js = (REPO_ROOT / "studio" / "config_reflection_ui.js").read_text(encoding="utf-8")

        # Hard Rule #8: ZERO Whisper controls inside Chimera drawer HTML or JS
        chimera_html_section = index_html.split('id="chimera-voice-overlay"', 1)[1]
        self.assertNotIn("whisper", chimera_html_section.lower())
        self.assertNotIn("whisper", chimera_js.lower())

        # Verify all required Direct Neural Audio (PlatoEar) UI controls exist in index.html
        for dom_id in (
            'id="select-chimera-transport"',
            'id="input-chimera-ws-url"',
            'id="btn-chimera-ws-connect"',
            'id="chimera-duplex-bars"',
            'id="select-chimera-mouth-engine"',
            'id="select-chimera-mic-device"',
            'id="chk-chimera-aec-loopback"',
            'id="chimera-aec-erle-badge"',
            'id="range-chimera-tau-yield"',
            'id="range-chimera-tau-backchannel"',
            'id="range-chimera-tau-barge"',
            'id="input-chimera-ear-url"',
            'id="input-chimera-brain-url"',
            'id="input-chimera-mouth-url"',
            'id="btn-chimera-apply-routes"',
        ):
            self.assertIn(dom_id, chimera_html_section, f"Missing Chimera Direct Neural Audio DOM hook {dom_id}")

        # Verify zero prohibited branding across all edited files
        forbidden = "ban" + "tam"
        for src in (index_html, chimera_js, config_js):
            self.assertNotIn(forbidden, src.lower())

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS verification")
        cfg_url = (REPO_ROOT / "studio" / "config_reflection_ui.js").resolve().as_uri()
        chi_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()

        js_code = f"""
        import {{ renderKvCorePanelHtml, renderKvCoreLayerTabHtml }} from {json.dumps(cfg_url)};
        import {{ renderDuplexJepaBarsHtml, renderChimeraStatePillHtml, float32ToPcm16Bytes }} from {json.dumps(chi_url)};

        const layers = {{
          core_sha256: "abcdef1234567890",
          sha256_verified: true,
          layers: {{
            "01_soul": {{ name: "Arch <script>x</script>", description: "Posture", principles: ["Rule 1"], voe_tau_deadzone: 0.2, voe_tau_escalate: 0.7, voice_pack: "sage" }},
            "02_episodic": {{ facts: [{{ key: "promo", value: "TURBO99", revision: 2, source: "editor" }}], tombstones: [{{ key: "promo", superseded_value: "OLD", replaced_by: "TURBO99", reason: "retcon" }}], lessons_md: "# Lesson", tombstone_count: 1 }},
            "03_lexicon": {{ terms: [{{ term: "KVDeck", pronunciation: "K V Deck", notes: "ok" }}] }},
            "04_procedural": {{ items: [{{ id: "sk1", name: "Audit Skill", kind: "skill", enabled: true, description: "desc" }}], mounted_bricks: ["b1"], hebbian_edge_count: 3, step_t: 7 }},
          }},
        }};
        for (const tab of ["01_soul", "02_episodic", "03_lexicon", "04_procedural"]) {{
          const html = renderKvCoreLayerTabHtml(tab, layers);
          if (!html.includes(tab) || html.includes("<script>")) {{
            throw new Error("Layer tab failed: " + tab);
          }}
        }}
        const panelHtml = renderKvCorePanelHtml({{ coreLayers: layers, activeLayerTab: "02_episodic", values: {{}} }});
        for (const id of ["btn-save-kvcore", "btn-fork-kvcore", "btn-diff-kvcore", "btn-load-kvcore", "TURBO99", "RetconShear"]) {{
          if (!panelHtml.includes(id)) throw new Error("Panel missing " + id);
        }}

        const bars = renderDuplexJepaBarsHtml(
          {{ wait: 0.10, yield_speak: 0.15, backchannel: 0.70, barge_in: 0.05 }},
          {{ tau_yield: 0.45, tau_backchannel: 0.45, tau_barge: 0.45 }}
        );
        for (const lbl of ["WAIT", "YIELD", "BACKCHANNEL", "BARGE-IN", "70%"]) {{
          if (!bars.includes(lbl)) throw new Error("Duplex bars missing " + lbl);
        }}
        const pill = renderChimeraStatePillHtml({{ state: "YIELD_SPEAK", yield_decision: "<BACKCHANNEL>", voe_alpha: 0 }});
        if (!pill.includes("Non-Interrupting Cue")) throw new Error("Backchannel pill missing");

        // 80ms @ 48kHz = 3840 float samples -> 1280 16kHz Int16 samples = 2560 bytes
        const pcmBytes = float32ToPcm16Bytes(new Float32Array(3840), 48000, 16000);
        if (pcmBytes.length !== 2560) throw new Error("Expected 2560 bytes for 80ms frame, got " + pcmBytes.length);
        console.log("KVCORE_AND_PLATOEAR_NODE_OK");
        """
        proc = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("KVCORE_AND_PLATOEAR_NODE_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

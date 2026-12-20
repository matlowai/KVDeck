#!/usr/bin/env python3
"""Verification Suite for KVDeck Studio v2 (`/v2/`) Multi-Door Web UI Prototype.

Covers (100% CPU-ONLY, `pytest -v -p no:anyio -W error` clean):
  1. Static asset serving at `/v2`, `/v2/`, `/v2/styles.css`, `/v2/api.js`, `/v2/app.js`
     with exact MIME types, CSP on `index.html`, human token injection ONLY in HTML,
     and fail-closed path-traversal blocking (`403`/`404`).
  2. Live end-to-end HTTP checks against `StudioHTTPServer` across all 3 Doors' backing
     Unified Portable Headless API endpoints:
       - `GET  /api/studio/capabilities` (`kvdeck.capabilities.v1`)
       - `GET  /api/studio/core/layers?format=canonical` (`kvdeck.kvcore.4layer.v1`)
       - `PUT  /api/studio/core/layers` (active fact upsert + RetconShear B10 tombstone)
       - `POST /api/studio/workspace/soul` (`episodic_preserved=True`, `generation_triggered=False`)
       - `GET  /api/studio/config/effective` (`kvdeck.config.effective.v1`)
       - `GET  /api/studio/events/replay` (`kvdeck.events.replay.v1`)
       - `POST /api/studio/compare/run` (`kvdeck.compare.result.v1`, `sequential_no_contention`)
       - `POST /api/studio/chat` (SSE streaming with real turn receipt)
  3. Zero banned nomenclature, zero legacy `studio/styles.css` imports, zero external CDNs,
     CSS line budget `< 1400`, zero dead `/api/studio/*` routes, `node --check` on all
     `studio_v2/*.js`, and Node.js verification of pure helpers & epoch-safe WS receiver.
"""
from __future__ import annotations

import http.client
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
from typing import Any, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.studio.adapters import (
    BackendCapability,
    BackendTier,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    OpenAIFallbackAdapter,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

STUDIO_V2_DIR = REPO_ROOT / "studio_v2"
SERVER_PY = REPO_ROOT / "kvlink" / "studio" / "server.py"


class _DeterministicAdapter(OpenAIFallbackAdapter):
    def __init__(self, *, tier: BackendTier = BackendTier.TEXT_API, native_kv: bool = False) -> None:
        super().__init__(base_url="http://127.0.0.1:18820", default_model="Qwen4-35B-A3B")
        self.name = f"det_{tier.value}"
        self._tier = tier
        self._native_kv = native_kv
        self.n_ctx = 131_072
        self.calls: list[dict[str, Any]] = []

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=self._tier,
            adapter_name=self.name,
            native_kv_bricks=self._native_kv,
            supports_kv_offload=self._native_kv,
            supports_cuda_gdn_ortho=self._native_kv,
            supports_inline_brick_ids=self._native_kv,
            supports_oracle_escalation=False,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": self._native_kv,
            "offload_bricks": self._native_kv,
            "sigkv": False,
            "n_ctx": self.n_ctx,
            "cached_tokens_observed": True,
        }

    def health(self) -> dict[str, Any]:
        return {
            "live": True,
            "adapter": self.name,
            "model_id": self.default_model,
            "n_ctx": self.n_ctx,
            "capabilities": self.capabilities(),
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        **_kw: Any,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append({"model_id": model_id, "checkpoint_id": checkpoint_id, "max_tokens": max_tokens})
        yield {"type": "ttft", "ttft_ms": 14.2}
        yield {"type": "think", "delta": "Verifying workspace context.", "tokens": 4}
        yield {"type": "content", "delta": f"reply:{'kv' if checkpoint_id else 'flat'}"}
        yield {
            "type": "done",
            "ttft_ms": 14.2,
            "wall_s": 0.05,
            "prompt_tokens": 256,
            "cached_tokens": 128 if checkpoint_id else 0,
            "completion_tokens": 16,
            "decode_tps": 95.0,
            "cutoff": False,
        }


def _start_server(tmp_dir: Path, adapter: Optional[_DeterministicAdapter] = None) -> tuple[StudioHTTPServer, int, str]:
    ws = tmp_dir / "ws"
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "main.py").write_text("def run():\n    return 'ok'\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_dir / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        adapter=adapter or _DeterministicAdapter(),
        guardrails=guardrails,
        state_dir=tmp_dir / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, guardrails.human_token


def _raw_get(port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        body = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, body
    finally:
        conn.close()


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
    headers: dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    if token:
        headers["X-Studio-Human-Token"] = token
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}


class TestStudioV2StaticAndSecurity(unittest.TestCase):
    def test_v2_assets_serve_200_mime_csp_and_block_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv, port, token = _start_server(Path(td))
            try:
                for html_path in ("/v2", "/v2/"):
                    st, hdrs, body = _raw_get(port, html_path)
                    self.assertEqual(st, 200, f"Expected 200 for {html_path}")
                    self.assertIn("text/html", hdrs.get("content-type", ""))
                    self.assertIn("content-security-policy", hdrs)
                    self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
                    html = body.decode("utf-8")
                    self.assertIn("window.__STUDIO_HUMAN_TOKEN__", html)
                    self.assertIn(token, html)

                expected_assets = {
                    "/v2/styles.css": "text/css",
                    "/v2/api.js": "application/javascript",
                    "/v2/app.js": "application/javascript",
                }
                for asset_path, mime in expected_assets.items():
                    st, hdrs, body = _raw_get(port, asset_path)
                    self.assertEqual(st, 200, f"Expected 200 for {asset_path}")
                    self.assertIn(mime, hdrs.get("content-type", ""))
                    self.assertNotIn(token, body.decode("utf-8"))

                # Path-traversal attempts MUST fail closed (403 or 404)
                for bad_path in (
                    "/v2/../pyproject.toml",
                    "/v2/%2e%2e/pyproject.toml",
                    "/v2/%2e%2e/kvlink/studio/server.py",
                    "/v2/..\\pyproject.toml",
                    "/v2/nonexistent.js",
                ):
                    st, _, _ = _raw_get(port, bad_path)
                    self.assertIn(st, (403, 404), f"Traversal/missing path {bad_path} returned {st}")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_clean_slate_hygiene_zero_banned_terms_zero_dead_routes_and_node_check(self) -> None:
        v2_files = [
            STUDIO_V2_DIR / "index.html",
            STUDIO_V2_DIR / "styles.css",
            STUDIO_V2_DIR / "api.js",
            STUDIO_V2_DIR / "app.js",
        ]
        for fp in v2_files:
            self.assertTrue(fp.is_file(), f"Missing {fp.name}")

        css_lines = (STUDIO_V2_DIR / "styles.css").read_text(encoding="utf-8").splitlines()
        self.assertLess(len(css_lines), 1400, f"studio_v2/styles.css exceeded 1400 lines ({len(css_lines)})")

        banned_patterns = [
            r"zero-asr",
            r"zero-32b",
            r"\bdeaf\b",
            r"\bbantam\b",
            r"\bdjango\b",
            r"studio/styles\.css",
            r"https?://cdn\.",
            r"fonts\.googleapis\.com",
            r"/mnt/",
        ]
        server_src = SERVER_PY.read_text(encoding="utf-8")
        exact_routes = set(re.findall(r'path\s*==\s*"(/api/studio/[^"]+)"', server_src))
        prefix_routes = re.findall(r'path\.startswith\("(/api/studio/[^"]+)"\)', server_src)

        for fp in v2_files:
            text = fp.read_text(encoding="utf-8")
            for pat in banned_patterns:
                self.assertIsNone(
                    re.search(pat, text, flags=re.IGNORECASE),
                    f"Banned pattern {pat!r} found in {fp.name}",
                )
            if fp.suffix == ".js":
                for m in re.finditer(r'["\'`](/api/studio/[^"\'`?#\s]+)', text):
                    route = m.group(1).split("${", 1)[0]
                    ok_route = route in exact_routes or any(
                        route.startswith(p) or p.startswith(route) for p in prefix_routes
                    )
                    self.assertTrue(ok_route, f"Dead API route {route!r} in {fp.name}")

        node = shutil.which("node")
        self.assertIsNotNone(node, "node binary is required for JS syntax verification")
        for js_file in (STUDIO_V2_DIR / "api.js", STUDIO_V2_DIR / "app.js"):
            proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"node --check failed on {js_file.name}:\n{proc.stderr}")

        # Verify pure ES module helpers, soft limiter, dBFS meter, 3-mode echo guard,
        # epoch-safe WS receiver, AudioContext gesture unlock, honest Tier-0 vs Tier-2 orb state
        # & 20 ms mic PCM16 streamer in Node.js
        api_uri = (STUDIO_V2_DIR / "api.js").resolve().as_uri()
        app_uri = (STUDIO_V2_DIR / "app.js").resolve().as_uri()
        app_src = (STUDIO_V2_DIR / "app.js").read_text(encoding="utf-8")
        html_src = (STUDIO_V2_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="voice-live-meter"', html_src)
        self.assertIn('id="btn-voice-send-turn"', html_src)
        self.assertIn('id="btn-voice-test-mouth"', html_src)
        # Verify enterVoiceMode unlocks speaker synchronously BEFORE any await!
        enter_m = re.search(r"async function enterVoiceMode\(\)\s*\{([\s\S]*?)await\s+", app_src)
        self.assertIsNotNone(enter_m, "enterVoiceMode() not found")
        self.assertIn("unlockSpeaker()", enter_m.group(1), "enterVoiceMode must call unlockSpeaker() synchronously before await")
        script = f"""
        import {{
          DEFAULT_MAX_TOKENS,
          MIN_THINKING_MAX_TOKENS,
          SOFT_LIMIT_CEILING,
          createEpochSafeAudioReceiver,
          createMicPcm16Streamer,
          evaluateEchoGuard,
          linearRmsToDbfs,
          resampleFloat32ToPcm16,
          softLimitSample,
        }} from {json.dumps(api_uri)};
        import {{
          TIER0_CHECK_SUBTITLE,
          resolveVoiceOrbPresentation,
        }} from {json.dumps(app_uri)};

        if (DEFAULT_MAX_TOKENS !== 262144 || MIN_THINKING_MAX_TOKENS !== 65536) {{
          throw new Error("Invalid max_tokens defaults");
        }}

        // 1. Soft limiter: monotonic, odd-symmetric, |y| <= 0.90, never hard-clips to +-32767
        const testPts = [-10, -2, -0.5, -0.1, 0, 0.1, 0.5, 2, 10];
        let prev = -Infinity;
        for (const x of testPts) {{
          const y = softLimitSample(x);
          if (Math.abs(y) > 0.90 || Math.abs(y) > SOFT_LIMIT_CEILING + 1e-9) {{
            throw new Error(`Soft limiter exceeded ceiling for x=${{x}}: y=${{y}}`);
          }}
          if (!(y > prev)) throw new Error(`Soft limiter not strictly monotonic at x=${{x}}`);
          prev = y;
        }}
        if (Math.abs(softLimitSample(0.5) + softLimitSample(-0.5)) > 1e-9) {{
          throw new Error("Soft limiter not odd-symmetric");
        }}
        // Verify loud shout buffer never hard-clips to +-32767 in Int16LE output
        const shout = new Float32Array(480).fill(4.0);
        const shoutRes = resampleFloat32ToPcm16(shout, 48000, 16000);
        const shoutView = new DataView(shoutRes.bytes.buffer);
        for (let i = 0; i < shoutRes.bytes.byteLength / 2; i += 1) {{
          const s = shoutView.getInt16(i * 2, true);
          if (Math.abs(s) >= 32767) throw new Error("Hard clip detected at sample " + s);
        }}

        // 2. Logarithmic dBFS meter (-54 dB -> 0 dB)
        const dbZero = linearRmsToDbfs(0);
        const dbHalf = linearRmsToDbfs(0.5);
        const dbFull = linearRmsToDbfs(1.0);
        if (dbZero.dbfs !== -54 || dbZero.normalized !== 0) throw new Error("Bad zero dBFS: " + JSON.stringify(dbZero));
        if (!(dbHalf.dbfs > -7 && dbHalf.dbfs < -5.5 && dbHalf.normalized > 0.85)) {{
          throw new Error("Bad half dBFS: " + JSON.stringify(dbHalf));
        }}
        if (Math.abs(dbFull.dbfs) > 0.01 || dbFull.normalized !== 1) {{
          throw new Error("Bad full dBFS: " + JSON.stringify(dbFull));
        }}

        // 3. 3-Mode Echo Guard (full_duplex_aec, half_duplex_mute, push_to_talk + 180 ms tail)
        const fdOpen = evaluateEchoGuard({{ mode: "full_duplex_aec", micRms: 0.04, speakerActive: false, nowMs: 1000 }});
        if (!fdOpen.transmit || fdOpen.triggerBargeIn) throw new Error("fdOpen failed");
        const fdBleed = evaluateEchoGuard({{ mode: "full_duplex_aec", micRms: 0.05, speakerActive: true, speakerRms: 0.2, nowMs: 1000 }});
        if (fdBleed.transmit || !fdBleed.suppressedBleed || fdBleed.triggerBargeIn) throw new Error("fdBleed not suppressed");
        const fdTail = evaluateEchoGuard({{ mode: "full_duplex_aec", micRms: 0.04, speakerActive: false, speakerRms: 0.05, nowMs: 1120, lastSpeakerActiveMs: 1000, echoTailMs: 180 }});
        if (!fdTail.inEchoTail || fdTail.transmit || !fdTail.suppressedBleed) throw new Error("fdTail 180ms guard failed");
        const fdAfterTail = evaluateEchoGuard({{ mode: "full_duplex_aec", micRms: 0.04, speakerActive: false, nowMs: 1250, lastSpeakerActiveMs: 1000, echoTailMs: 180 }});
        if (fdAfterTail.inEchoTail || !fdAfterTail.transmit) throw new Error("fdAfterTail should reopen");
        const fdDoubleTalk = evaluateEchoGuard({{ mode: "full_duplex_aec", micRms: 0.45, speakerActive: true, speakerRms: 0.15, nowMs: 1000 }});
        if (!fdDoubleTalk.transmit || !fdDoubleTalk.triggerBargeIn) throw new Error("fdDoubleTalk should barge-in");

        const hdMuted = evaluateEchoGuard({{ mode: "half_duplex_mute", micRms: 0.6, speakerActive: true, nowMs: 1000 }});
        if (hdMuted.transmit || hdMuted.triggerBargeIn) throw new Error("half_duplex_mute must mute during speaker");
        const hdTail = evaluateEchoGuard({{ mode: "half_duplex_mute", micRms: 0.6, speakerActive: false, nowMs: 1150, lastSpeakerActiveMs: 1000, echoTailMs: 180 }});
        if (hdTail.transmit || !hdTail.inEchoTail) throw new Error("half_duplex_mute must mute during 180ms tail");
        const hdOpen = evaluateEchoGuard({{ mode: "half_duplex_mute", micRms: 0.05, speakerActive: false, nowMs: 1220, lastSpeakerActiveMs: 1000, echoTailMs: 180 }});
        if (!hdOpen.transmit) throw new Error("half_duplex_mute should open after tail");

        const pttOff = evaluateEchoGuard({{ mode: "push_to_talk", micRms: 0.4, speakerActive: false, pttPressed: false }});
        if (pttOff.transmit || pttOff.triggerBargeIn) throw new Error("pttOff must not transmit");
        const pttOn = evaluateEchoGuard({{ mode: "push_to_talk", micRms: 0.02, speakerActive: true, pttPressed: true }});
        if (!pttOn.transmit || !pttOn.triggerBargeIn) throw new Error("pttOn must transmit and trigger barge-in");

        // 4. Epoch-safe binary WS receiver + speaker state tracking
        let played = 0;
        const rx = createEpochSafeAudioReceiver({{ onPlayPcm: () => {{ played += 1; }} }});
        rx.handleJson({{ type: "session_ready", session_id: "s1", epoch: 1 }});
        rx.handleJson({{ type: "speak_chunk", session_id: "s1", epoch: 1, sample_rate: 24000 }});
        const pcm = new Int16Array([1000, -1000, 500, -500]);
        if (!rx.handleBinary(pcm.buffer).accepted || played !== 1) throw new Error("Valid chunk rejected");
        const barge = rx.buildBargeIn("test");
        if (barge.type !== "barge_in" || barge.session_id !== "s1") throw new Error("Invalid barge-in frame");
        if (rx.handleBinary(pcm.buffer, {{ sessionId: "s1", epoch: 1 }}).accepted) throw new Error("Stale epoch accepted");
        if (rx.handleBinary(pcm.buffer, {{ sessionId: "foreign", epoch: 99 }}).accepted) throw new Error("Foreign session accepted");

        // 5. Verify 48 kHz -> 16 kHz / 20 ms (320 samples = 640 bytes) atomic PCM16 framing + dBFS callback
        const frames = [];
        let lastLevel = 0;
        let lastDbfs = -54;
        const mic = createMicPcm16Streamer({{
          targetSampleRate: 16000,
          frameMs: 20,
          onFrame: (buf, meta) => frames.push({{ len: buf.byteLength, meta }}),
          onLevel: (r, db) => {{ lastLevel = r; lastDbfs = db.dbfs; }},
        }});
        const sine = new Float32Array(2160);
        for (let i = 0; i < sine.length; i += 1) sine[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48000);
        const emitted = mic.pushFloat32Samples(sine, 48000);
        if (emitted !== 2 || frames.length !== 2) throw new Error("Expected 2 frames, got " + emitted);
        if (frames[0].len !== 640 || frames[1].len !== 640) throw new Error("Frame bytes != 640");
        if (!(lastLevel > 0.2 && lastLevel < 0.6 && lastDbfs > -20 && lastDbfs < -5)) {{
          throw new Error("Unexpected RMS/dBFS: " + lastLevel + " / " + lastDbfs);
        }}
        mic.stop();
        if (mic.getStats().pendingBytes !== 0 || lastLevel !== 0 || lastDbfs !== -54) {{
          throw new Error("mic.stop() did not reset state");
        }}

        // 6. AudioContext gesture unlock inside click handler (WebRTC AEC3 MediaStreamDestination -> <audio>)
        let ctxResumed = false;
        let audioElPlayed = false;
        const fakeStream = {{ id: "aec3-stream" }};
        const fakeNode = {{ connect() {{}} }};
        globalThis.window = {{
          AudioContext: class FakeAudioContext {{
            constructor() {{
              this.state = "suspended";
              this.currentTime = 0;
              this.destination = fakeNode;
            }}
            resume() {{
              ctxResumed = true;
              this.state = "running";
              return Promise.resolve();
            }}
            createDynamicsCompressor() {{
              return {{
                threshold: {{ value: 0 }},
                knee: {{ value: 0 }},
                ratio: {{ value: 0 }},
                attack: {{ value: 0 }},
                release: {{ value: 0 }},
                connect() {{}},
              }};
            }}
            createMediaStreamDestination() {{
              return {{ stream: fakeStream }};
            }}
            close() {{}}
          }},
        }};
        globalThis.document = {{
          body: {{ appendChild() {{}} }},
          createElement(tag) {{
            if (tag !== "audio") throw new Error("Expected audio element");
            return {{
              style: {{}},
              play() {{
                audioElPlayed = true;
                return Promise.resolve();
              }},
              pause() {{}},
              remove() {{}},
            }};
          }},
        }};
        const rxUnlock = createEpochSafeAudioReceiver({{ enableSpeakerOutput: true }});
        const unlockRes = rxUnlock.unlockSpeaker();
        if (!unlockRes.unlocked || !ctxResumed) {{
          throw new Error("AudioContext gesture unlock failed: " + JSON.stringify({{ unlockRes, ctxResumed }}));
        }}
        if (!rxUnlock.getSnapshot().speakerUnlocked) {{
          throw new Error("speakerUnlocked not reflected in snapshot");
        }}
        rxUnlock.disposeSpeakerOutput();
        delete globalThis.window;
        delete globalThis.document;

        // 7. Honest Tier-0 vs Live Direct Neural Audio / Tier-2 Voice Orb presentation
        const tier0View = resolveVoiceOrbPresentation({{
          capabilities: {{
            operational_tier: "tier_0_http",
            features: {{
              "audio.direct": {{ state: "simulated", verified: false }},
              "audio.duplex": {{ state: "simulated", verified: false }},
              "audio.gdn_restore": {{ state: "simulated", verified: false }},
            }},
          }},
          chimeraStatus: {{ per_organ_modes: {{ ear: "simulated", brain: "live_http", mouth: "simulated" }}, live_neural_verified: false }},
        }});
        if (tier0View.title !== "Mic & AEC3 Check" || tier0View.orbClass !== "check" || tier0View.showSendTurn || tier0View.showTestMouth) {{
          throw new Error("Tier-0 orb must show honest Mic & AEC3 Check: " + JSON.stringify(tier0View));
        }}
        if (tier0View.subtitle !== TIER0_CHECK_SUBTITLE) {{
          throw new Error("Tier-0 subtitle mismatch: " + tier0View.subtitle);
        }}

        const tier0WithLiveMouth = resolveVoiceOrbPresentation({{
          capabilities: {{ operational_tier: "tier_0_http", features: {{}} }},
          chimeraStatus: {{ per_organ_modes: {{ ear: "simulated", brain: "live_http", mouth: "live_neural" }}, live_neural_verified: false }},
        }});
        if (tier0WithLiveMouth.title !== "Mic & AEC3 Check" || !tier0WithLiveMouth.showTestMouth || tier0WithLiveMouth.showSendTurn) {{
          throw new Error("Tier-0 with live mouth should show Test Voice Output only: " + JSON.stringify(tier0WithLiveMouth));
        }}

        const liveIgorView = resolveVoiceOrbPresentation({{
          capabilities: {{
            operational_tier: "tier_0_http",
            deployment: {{ model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4" }},
            features: {{
              "audio.direct": {{ state: "enabled", verified: true }},
              "audio.duplex": {{ state: "enabled", verified: true }},
              "audio.gdn_restore": {{ state: "simulated", verified: false }},
            }},
          }},
          voiceSessionReady: {{
            direct_audio_brain_ready: true,
            mouth_ready: true,
            live_neural_verified: true,
            per_organ_modes: {{ ear: "live_neural", brain: "live_neural", mouth: "live_neural", reflex: "live_neural" }},
          }},
          orbState: "listening",
        }});
        if (liveIgorView.title !== "Listening" || !liveIgorView.isDirectAudioLive || liveIgorView.showSendTurn || !liveIgorView.showTestMouth) {{
          throw new Error("Live Igor Direct Neural Audio view mismatch (auto-duplex hides Send Turn): " + JSON.stringify(liveIgorView));
        }}
        const liveIgorPttView = resolveVoiceOrbPresentation({{
          capabilities: {{
            operational_tier: "tier_0_http",
            deployment: {{ model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4" }},
            features: {{ "audio.direct": {{ state: "enabled", verified: true }} }},
          }},
          voiceSessionReady: {{
            direct_audio_brain_ready: true,
            mouth_ready: true,
            live_neural_verified: true,
            per_organ_modes: {{ ear: "live_neural", brain: "live_neural", mouth: "live_neural" }},
          }},
          orbState: "listening",
          echoMode: "push_to_talk",
        }});
        if (!liveIgorPttView.showSendTurn) {{
          throw new Error("Live Igor PTT view must show Send Turn: " + JSON.stringify(liveIgorPttView));
        }}
        const thinkingView = resolveVoiceOrbPresentation({{
          capabilities: {{ features: {{ "audio.direct": {{ verified: true }} }} }},
          orbState: "thinking",
        }});
        if (thinkingView.title !== "Thinking" || thinkingView.orbClass !== "thinking") {{
          throw new Error("Thinking view mismatch: " + JSON.stringify(thinkingView));
        }}
        console.log("V2_NODE_HELPERS_OK");
        """
        proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, f"Node helper check failed:\n{proc.stderr}")
        self.assertIn("V2_NODE_HELPERS_OK", proc.stdout)


class TestStudioV2ThreeDoorsEndToEnd(unittest.TestCase):
    def test_all_three_doors_backing_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = _DeterministicAdapter(tier=BackendTier.TEXT_API, native_kv=False)
            srv, port, token = _start_server(Path(td), adapter=adapter)
            try:
                # 1. Capabilities (Tier 0 honest HTTP mode)
                c, caps = _http_json(port, "GET", "/api/studio/capabilities", token=token)
                self.assertEqual(c, 200)
                self.assertEqual(caps["schema"], "kvdeck.capabilities.v1")
                self.assertEqual(caps["operational_tier"], "tier_0_http")
                self.assertEqual(caps["limits"]["default_max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

                # 2. Door 1: Soul-only swap preserves 02_episodic & triggers 0 generation
                calls_before = len(adapter.calls)
                c, swap = _http_json(
                    port,
                    "POST",
                    "/api/studio/workspace/soul",
                    body={"soul_preset": "exploratory_architect"},
                    token=token,
                )
                self.assertEqual(c, 200)
                self.assertTrue(swap["ok"])
                self.assertTrue(swap["episodic_preserved"])
                self.assertFalse(swap["generation_triggered"])
                self.assertEqual(len(adapter.calls), calls_before)

                # 3. Door 1: Streaming chat SSE with 262,144 default max_tokens
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8.0)
                try:
                    chat_body = json.dumps({
                        "message": "Check workspace status",
                        "context_mode": "kv_os",
                        "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                        "enable_tools": False,
                    }).encode("utf-8")
                    conn.request(
                        "POST",
                        "/api/studio/chat",
                        body=chat_body,
                        headers={
                            "Host": f"127.0.0.1:{port}",
                            "Content-Type": "application/json",
                            "X-Studio-Human-Token": token,
                        },
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    sse_raw = resp.read().decode("utf-8")
                    self.assertIn("event: content", sse_raw)
                    self.assertIn("event: done", sse_raw)
                    self.assertIn("config_receipt", sse_raw)
                finally:
                    conn.close()

                # 4. Door 2: Canonical 4-layer .kvcore/ read + active fact + RetconShear tombstone
                c, core = _http_json(port, "GET", "/api/studio/core/layers?format=canonical", token=token)
                self.assertEqual(c, 200)
                self.assertEqual(core["canonical_schema"], "kvdeck.kvcore.4layer.v1")
                self.assertEqual(set(core["layers"].keys()), {"00_core", "01_soul", "02_episodic", "03_indexed"})

                c, up = _http_json(
                    port,
                    "PUT",
                    "/api/studio/core/layers",
                    body={"layer": "02_episodic", "action": "upsert_fact", "data": {"key": "api_port", "value": "18820"}},
                    token=token,
                )
                self.assertEqual(c, 200)
                self.assertTrue(any(f.get("key") == "api_port" for f in up["canonical_layers"]["02_episodic"]["facts"]))

                c, tb = _http_json(
                    port,
                    "PUT",
                    "/api/studio/core/layers",
                    body={"layer": "02_episodic", "action": "tombstone_fact", "data": {"key": "api_port", "reason": "retcon_shear_test"}},
                    token=token,
                )
                self.assertEqual(c, 200)
                self.assertFalse(any(f.get("key") == "api_port" for f in tb["canonical_layers"]["02_episodic"]["facts"]))
                self.assertTrue(any(t.get("key") == "api_port" for t in tb["canonical_layers"]["02_episodic"]["tombstones"]))

                # 5. Effective config + Unified event replay
                c, eff = _http_json(port, "GET", "/api/studio/config/effective?max_tokens=4096", token=token)
                self.assertEqual(c, 200)
                self.assertEqual(eff["schema"], "kvdeck.config.effective.v1")
                self.assertEqual(eff["fields"]["default_max_tokens"]["effective"], MIN_THINKING_MAX_TOKENS)
                self.assertEqual(eff["fields"]["default_max_tokens"]["status"], "overridden")

                c, rep = _http_json(port, "GET", "/api/studio/events/replay?after_cursor=0&limit=64", token=token)
                self.assertEqual(c, 200)
                self.assertEqual(rep["schema"], "kvdeck.events.replay.v1")
                self.assertGreater(rep["count"], 0)

                # 6. Door 3: Matched comparison (`sequential_no_contention`)
                c, cmp_res = _http_json(
                    port,
                    "POST",
                    "/api/studio/compare/run",
                    body={
                        "message": "Inspect src/main.py",
                        "mount_files": ["src/main.py"],
                        "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                        "execution_mode": "sequential",
                    },
                    token=token,
                )
                self.assertEqual(c, 200)
                self.assertTrue(cmp_res["ok"])
                self.assertEqual(cmp_res["schema"], "kvdeck.compare.result.v1")
                self.assertEqual(cmp_res["execution_order"], "sequential_no_contention")
                self.assertTrue(cmp_res["single_gpu_fairness"])
                self.assertTrue(cmp_res["isolation"]["manifests_matched"])
                self.assertTrue(cmp_res["isolation"]["cache_isolation"]["legacy_native_bricks_disabled"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit & Contract Tests for KVDeck Studio Web UI Wiring (Track B3).

Verifies:
  1. Static assets served by `StudioHTTPServer` load cleanly (`HTTP 200`),
     contain zero external CDN dependencies, and carry hardened CSP headers.
  2. Every `/api/studio/...` endpoint referenced by Studio UI assets
     (`studio-sdk.js`, `config_reflection_ui.js`, `shell.js`) maps to a valid
     live route in `kvlink/studio/server.py` (no dead routes).
  3. Runtime Config & Presets panel contract (`generation`, `engine`, `agent`,
     `router`, `reflection` groups + `blackforge_flare_c8_fast` &
     `blackforge_flare_c8_low_ram` presets) works end-to-end against a test
     `StudioHTTPServer`.
  4. 75% Context "Wrap & Reflect" soft-trigger banner & pill hooks + 4-step
     deliberate rehydrate plan work end-to-end.
  5. 1-Click "Challenge This Decision" (`4-core` & `16-full`) + Sensor #5
     Brick Health Lint (`/api/studio/kv/health_lint`) + Sensor #6 Envelope
     Drift (`/api/studio/reflection/drift`) work end-to-end.
  6. All modified/added JS modules pass `node --check` and pure HTML renderers
     execute cleanly in Node with proper XSS escaping.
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
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.studio.config_registry import CONFIG_GROUPS, CONFIG_PRESETS
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

STUDIO_DIR = REPO_ROOT / "studio"
SERVER_PY = REPO_ROOT / "kvlink" / "studio" / "server.py"


def _extract_server_api_routes(server_src: str) -> tuple[set[str], list[str]]:
    """Extract exact and prefix `/api/studio/...` routes handled by `server.py`."""
    exact: set[str] = set()
    prefixes: list[str] = []
    for m in re.finditer(r'path\s*==\s*"(/api/studio/[^"]+)"', server_src):
        exact.add(m.group(1))
    for m in re.finditer(r'path\.startswith\("(/api/studio/[^"]+)"\)', server_src):
        prefixes.append(m.group(1))
    return exact, prefixes


def _extract_ui_api_routes(js_src: str) -> set[str]:
    """Extract `/api/studio/...` paths referenced in a JS asset, stripping query strings."""
    routes: set[str] = set()
    # Match quoted strings and template literals containing `/api/studio/...`
    for m in re.finditer(r'["\'`](/api/studio/[^"\'`?#\s]+)', js_src):
        raw = m.group(1)
        # Drop template interpolation tails (e.g. `/api/studio/snapshots/${...}`)
        if "${" in raw:
            raw = raw.split("${", 1)[0]
        routes.add(raw)
    return routes


class TestStudioUIStaticContracts(unittest.TestCase):
    def test_no_dead_api_routes_in_studio_ui(self) -> None:
        server_src = SERVER_PY.read_text(encoding="utf-8")
        exact_routes, prefix_routes = _extract_server_api_routes(server_src)
        self.assertGreater(len(exact_routes), 20, "Expected Studio server routes to be discovered")

        ui_files = [
            STUDIO_DIR / "studio-sdk.js",
            STUDIO_DIR / "config_reflection_ui.js",
            STUDIO_DIR / "shell.js",
        ]
        all_referenced: set[str] = set()
        dead_routes: list[tuple[str, str]] = []

        for fpath in ui_files:
            self.assertTrue(fpath.is_file(), f"Missing Studio UI asset: {fpath.name}")
            refs = _extract_ui_api_routes(fpath.read_text(encoding="utf-8"))
            all_referenced |= refs
            for route in sorted(refs):
                if route in exact_routes:
                    continue
                if any(route.startswith(pref) or pref.startswith(route) for pref in prefix_routes):
                    continue
                dead_routes.append((fpath.name, route))

        self.assertEqual(dead_routes, [], f"Found dead Studio UI API routes: {dead_routes}")

        # Explicitly assert all Track B3 backend endpoints are wired in the UI SDK
        expected_b3_routes = {
            "/api/studio/config",
            "/api/studio/config/preset",
            "/api/studio/core/list_presets",
            "/api/studio/core/switch",
            "/api/studio/router/preview",
            "/api/studio/router/stats",
            "/api/studio/kv/health_lint",
            "/api/studio/reflection/modes",
            "/api/studio/reflection/checkpoint",
            "/api/studio/reflection/challenge",
            "/api/studio/reflection/micro_challenge",
            "/api/studio/reflection/session",
            "/api/studio/reflection/drift",
            "/api/studio/reflection/drift/sample",
        }
        self.assertTrue(
            expected_b3_routes.issubset(all_referenced),
            f"Missing Track B3 endpoints in UI assets: {sorted(expected_b3_routes - all_referenced)}",
        )

    def test_html_js_css_track_b3_hooks_and_zero_cdn(self) -> None:
        index_html = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
        shell_js = (STUDIO_DIR / "shell.js").read_text(encoding="utf-8")
        ui_js = (STUDIO_DIR / "config_reflection_ui.js").read_text(encoding="utf-8")
        styles_css = (STUDIO_DIR / "styles.css").read_text(encoding="utf-8")

        # Config & Presets drawer hooks
        for token in (
            'id="btn-config-drawer"',
            'id="config-drawer-overlay"',
            'id="config-preset-select"',
            'id="btn-apply-config-preset"',
            'id="config-group-tabs"',
            'id="config-groups-host"',
            'id="btn-save-config"',
        ):
            self.assertIn(token, index_html, f"Missing config hook {token} in index.html")

        # 75% Wrap & Reflect banner + pill hooks
        for token in (
            'id="wrap-reflect-pill"',
            'id="wrap-reflect-banner"',
            'id="wrap-reflect-title"',
            'id="wrap-reflect-plan-body"',
            'id="btn-wrap-challenge"',
            'id="btn-wrap-toggle-plan"',
            'id="btn-wrap-config"',
            'id="btn-wrap-dismiss"',
        ):
            self.assertIn(token, index_html, f"Missing wrap-reflect hook {token} in index.html")

        # 1-Click "Challenge This Decision" + Sensors #5/#6 hooks
        for token in (
            'id="btn-challenge-decision"',
            'id="challenge-drawer-overlay"',
            'id="challenge-mode-pack"',
            'value="4-core"',
            'value="16-full"',
            'id="challenge-decision-input"',
            'id="btn-run-challenge"',
            'id="challenge-results"',
            'id="challenge-sensors-panel"',
            'id="btn-refresh-sensors"',
        ):
            self.assertIn(token, index_html, f"Missing challenge/sensor hook {token} in index.html")

        # Shell & module wiring
        self.assertIn("/config_reflection_ui.js", shell_js)
        self.assertIn("initConfigAndReflectionUI", shell_js)
        self.assertIn("#config-drawer-overlay", shell_js)
        self.assertIn("#challenge-drawer-overlay", shell_js)

        # Config registry group & preset references inside UI controller
        for key in (
            "blackforge_flare_c8_fast",
            "router",
            "reflection",
            "wrap_reflect_threshold_pct",
            "checkpoint_plan",
            "preserved_brick_ids",
            "brick_health_lint",
            "envelope_drift",
            "sdk.config.get",
            "sdk.config.update",
            "sdk.config.applyPreset",
            "sdk.reflection.checkpoint",
            "sdk.reflection.challenge",
            "sdk.reflection.drift",
            "sdk.kv.healthLint",
        ):
            self.assertIn(key, ui_js, f"Missing '{key}' in config_reflection_ui.js")

        # Track B3 CSS block markers
        self.assertIn("/* === TRACK B3: RUNTIME CONFIG, 75% WRAP & REFLECT, CHALLENGE & SENSORS === */", styles_css)
        self.assertIn("/* === END TRACK B3 === */", styles_css)

        # Zero external CDN dependencies
        cdn_patterns = ("https://cdn.", "http://cdn.", "unpkg.com", "jsdelivr.net", "cdnjs.", "fonts.googleapis.com")
        for name, txt in (
            ("index.html", index_html),
            ("config_reflection_ui.js", ui_js),
            ("styles.css", styles_css),
        ):
            for pat in cdn_patterns:
                self.assertNotIn(pat, txt, f"External CDN dependency '{pat}' found in {name}")

        # Zero host-specific path leaks in Track B3 JS/test files
        mnt_prefix = "/" + "mnt/"
        home_prefix = "/" + "home/"
        for fpath in (STUDIO_DIR / "config_reflection_ui.js", Path(__file__)):
            txt = fpath.read_text(encoding="utf-8")
            self.assertNotIn(mnt_prefix, txt, f"Host path leak in {fpath.name}")
            self.assertNotIn(home_prefix, txt, f"Host path leak in {fpath.name}")

    def test_node_syntax_and_pure_renderers(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS syntax & renderer verification")
        for js_path in (
            STUDIO_DIR / "studio-sdk.js",
            STUDIO_DIR / "config_reflection_ui.js",
            STUDIO_DIR / "shell.js",
        ):
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"node --check failed on {js_path.name}: {proc.stderr}")

        # Exercise pure helper renderers in Node (including XSS escaping)
        mod_url = (STUDIO_DIR / "config_reflection_ui.js").resolve().as_uri()
        js_test = f"""
        import {{
          coerceConfigFieldValue,
          renderWrapReflectStepsHtml,
          renderSensorsHtml,
          renderChallengeBatchHtml,
        }} from {json.dumps(mod_url)};

        const coercedInt = coerceConfigFieldValue({{ key: "max_concurrency", type: "int" }}, "8");
        const coercedFloat = coerceConfigFieldValue({{ key: "wrap_reflect_threshold_pct", type: "float" }}, "0.75");
        const coercedBool = coerceConfigFieldValue({{ key: "router_confidence_gate_enabled", type: "bool" }}, true);
        if (coercedInt !== 8 || coercedFloat !== 0.75 || coercedBool !== true) {{
          throw new Error("Coercion failed");
        }}

        const wrapHtml = renderWrapReflectStepsHtml({{
          checkpoint_plan: {{
            preserved_brick_ids: ["brick_a", "<script>x</script>"],
            steps: [
              {{ step: 1, action_id: "dump_l3_concept_map", title: "Dump L3 Concept Map", description: "Serialize L3" }},
              {{ step: 2, action_id: "append_lessons_learned", title: "Append Lessons", description: "Append lessons" }},
              {{ step: 3, action_id: "run_reflection_challenge", title: "Run 4-core Reflection", description: "Clean-KV" }},
              {{ step: 4, action_id: "clear_conversation_keep_bricks", title: "Clear & Keep Bricks", description: "Hot CoW" }},
            ],
          }},
        }});
        if (!wrapHtml.includes("dump_l3_concept_map") || !wrapHtml.includes("brick_a") || wrapHtml.includes("<script>")) {{
          throw new Error("Wrap HTML invalid or unescaped");
        }}

        const sensorHtml = renderSensorsHtml({{
          lint: {{
            summary: {{
              total_extracted: 4,
              bricks_page_aligned_64: 4,
              bricks_unaligned_64: 0,
              bricks_with_promoter_header: 4,
              bricks_missing_promoter_header: 0,
              total_neutralized_special_tokens: 2,
              total_evicted: 1,
              total_post_evict_leaked_pages: 0,
            }},
            entries: [],
          }},
          drift: {{
            window_runs: 5,
            total_runs: 5,
            rehearsal_rate: 0.2,
            rehearsal_count: 1,
            parse_failure_rate: 0.0,
            parse_failure_count: 0,
            parse_attempts: 2,
            bare_path_fallback_count: 0,
            mean_think_visible_ratio: 4.5,
            max_think_visible_ratio: 6.0,
            cutoff_count: 0,
            alerts: [{{ code: "rehearsal_drift", severity: "warning", message: "Double think close detected" }}],
          }},
          routerStats: {{ total_bricks: 12, total_symbols: 94, methylated_bricks: 1 }},
        }});
        if (!sensorHtml.includes("Sensor #5") || !sensorHtml.includes("Sensor #6") || !sensorHtml.includes("rehearsal_drift")) {{
          throw new Error("Sensors HTML missing expected sections");
        }}

        const batchHtml = renderChallengeBatchHtml({{
          batch_id: "chg_4_core_abc123",
          mode_pack: "4-core",
          total_modes: 4,
          wave_count: 1,
          writer_think_stripped: true,
          decision_preview: "Use <b>CoW</b> bricks",
          waves: [{{
            wave_index: 0,
            slot_count: 1,
            prompts: [{{
              mode_id: "abductive",
              label: "Abductive",
              wave_index: 0,
              slot_index: 0,
              core_deliverable: "Two rival causes",
              mistake_check: "Check operational artifact",
              prompt: "Clean KV prompt",
              clean_kv: true,
              writer_think_stripped: true,
            }}],
          }}],
        }});
        if (!batchHtml.includes("chg_4_core_abc123") || !batchHtml.includes("Abductive") || batchHtml.includes("<b>CoW</b>")) {{
          throw new Error("Challenge HTML invalid or unescaped");
        }}
        console.log("NODE_RENDER_OK");
        """
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_test],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Node renderer test failed: {proc.stderr}")
        self.assertIn("NODE_RENDER_OK", proc.stdout)


class TestStudioUIEndToEndServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.ws = self.td / "ws"
        self.ws.mkdir(parents=True, exist_ok=True)
        (self.ws / "app.py").write_text("def compute_route():\n    return 42\n", encoding="utf-8")

        self.kernel = StudioKernel(self.ws, state_dir=self.td / "state", auto_persist=False)
        for i in range(6):
            self.kernel.hippocampal_index.register_brick(
                f"bg_{i}",
                file_paths=[f"pkg/bg_{i}.py"],
                symbols=[f"bg_fn_{i}"],
            )
        self.kernel.hippocampal_index.register_brick(
            "b_route",
            file_paths=["app.py"],
            symbols=["compute_route"],
        )

        self.srv = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.srv.server_address[1]
        self.token = self.kernel.guardrails.human_token
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._tmp.cleanup()

    def _raw_get(self, path: str) -> tuple[int, dict[str, str], str]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, headers={"Host": f"127.0.0.1:{self.port}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, headers, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            headers = {k.lower(): v for k, v in e.headers.items()}
            return e.code, headers, e.read().decode("utf-8")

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
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_studio_static_assets_serve_http_200(self) -> None:
        assets = [
            ("/", "text/html", 'id="config-drawer-overlay"'),
            ("/shell.js", "javascript", "initConfigAndReflectionUI"),
            ("/studio-sdk.js", "javascript", "/api/studio/config"),
            ("/config_reflection_ui.js", "javascript", "renderWrapReflectStepsHtml"),
            ("/styles.css", "text/css", ".wrap-reflect-banner"),
        ]
        for path, mime_sub, expected_marker in assets:
            code, hdrs, body = self._raw_get(path)
            self.assertEqual(code, 200, f"GET {path} returned {code}")
            self.assertIn(mime_sub, hdrs.get("content-type", "").lower(), f"Unexpected MIME for {path}")
            self.assertIn(expected_marker, body, f"Missing marker '{expected_marker}' in {path}")
            if path == "/":
                self.assertIn("content-security-policy", hdrs)
                self.assertIn("__STUDIO_HUMAN_TOKEN__", body)

    def test_config_presets_and_live_router_reflection_updates(self) -> None:
        code, cfg = self._api("GET", "/api/studio/config")
        self.assertEqual(code, 200)
        self.assertTrue(cfg["ok"])

        group_ids = [g["id"] for g in cfg["groups"]]
        expected_groups = [g["id"] for g in CONFIG_GROUPS]
        self.assertEqual(group_ids, expected_groups)
        self.assertIn("router", group_ids)
        self.assertIn("reflection", group_ids)

        for preset_id in ("blackforge_flare_c8_fast", "blackforge_flare_c8_low_ram", "blackforge_diagnostic_entropy"):
            self.assertIn(preset_id, cfg["presets"])
            self.assertIn(preset_id, CONFIG_PRESETS)

        # Apply low-RAM Flare preset (switches PLE storage from ram -> disk)
        code, low_ram = self._api("POST", "/api/studio/config/preset", {"preset_id": "blackforge_flare_c8_low_ram"})
        self.assertEqual(code, 200)
        self.assertEqual(low_ram["preset"], "blackforge_flare_c8_low_ram")
        self.assertEqual(low_ram["values"]["embedding_table_storage"], "disk")
        self.assertEqual(low_ram["values"]["max_concurrency"], 8)
        self.assertEqual(low_ram["values"]["mtp_draft_tokens"], 7)
        self.assertEqual(low_ram["values"]["default_max_tokens"], 262144)

        # Apply fast Flare preset (switches PLE storage back to ram)
        code, fast = self._api("POST", "/api/studio/config/preset", {"preset_id": "blackforge_flare_c8_fast"})
        self.assertEqual(code, 200)
        self.assertEqual(fast["values"]["embedding_table_storage"], "ram")

        # Agent-narrowed principal cannot apply preset
        code, denied = self._api(
            "POST",
            "/api/studio/config/preset",
            {"preset_id": "blackforge_flare_c8_fast"},
            as_human=True,
            actor="agent",
        )
        self.assertEqual(code, 403)
        self.assertEqual(denied["code"], "HUMAN_PRINCIPAL_REQUIRED")

        # Live-edit Router & Reflection settings via PUT /api/studio/config
        code, upd = self._api(
            "PUT",
            "/api/studio/config",
            {
                "values": {
                    "router_confidence_min_margin": 1.8,
                    "wrap_reflect_threshold_pct": 0.75,
                    "reflection_default_mode_pack": "16-full",
                }
            },
        )
        self.assertEqual(code, 200)
        self.assertAlmostEqual(upd["values"]["router_confidence_min_margin"], 1.8)
        self.assertAlmostEqual(upd["values"]["wrap_reflect_threshold_pct"], 0.75)
        self.assertEqual(upd["values"]["reflection_default_mode_pack"], "16-full")

    def test_wrap_reflect_75_checkpoint_and_rehydrate_plan(self) -> None:
        # Mount a brick so checkpoint preserves it in the 4-step plan
        code, mnt = self._api("POST", "/api/studio/kv/mount", {"path": "app.py", "tier": "T1"})
        self.assertEqual(code, 200)
        brick_id = mnt["brick"]["id"]

        # Below 75% -> ok
        code, cp_ok = self._api("GET", "/api/studio/reflection/checkpoint?active_tokens=50000&n_ctx=100000")
        self.assertEqual(code, 200)
        self.assertEqual(cp_ok["status"], "ok")
        self.assertFalse(cp_ok["should_wrap_reflect"])
        self.assertIsNone(cp_ok["checkpoint_plan"])

        # At 76% -> recommend_wrap_reflect with 4-step plan preserving hot CoW brick
        code, cp_rec = self._api("GET", "/api/studio/reflection/checkpoint?active_tokens=76000&n_ctx=100000")
        self.assertEqual(code, 200)
        self.assertEqual(cp_rec["status"], "recommend_wrap_reflect")
        self.assertTrue(cp_rec["should_wrap_reflect"])
        plan = cp_rec["checkpoint_plan"]
        self.assertIsNotNone(plan)
        self.assertEqual(
            [s["action_id"] for s in plan["steps"]],
            [
                "dump_l3_concept_map",
                "append_lessons_learned",
                "run_reflection_challenge",
                "clear_conversation_keep_bricks",
            ],
        )
        self.assertIn(brick_id, plan["preserved_brick_ids"])

        # At 90% -> urgent_wrap_reflect
        code, cp_urg = self._api("GET", "/api/studio/reflection/checkpoint?active_tokens=90000&n_ctx=100000")
        self.assertEqual(code, 200)
        self.assertEqual(cp_urg["status"], "urgent_wrap_reflect")
        self.assertTrue(cp_urg["should_wrap_reflect"])

    def test_challenge_decision_and_sensors_5_and_6(self) -> None:
        # Modes catalog
        code, modes = self._api("GET", "/api/studio/reflection/modes")
        self.assertEqual(code, 200)
        self.assertEqual(modes["count"], 16)

        # 4-core decision challenge (1 wave, zero <think> leakage)
        code, b4 = self._api(
            "POST",
            "/api/studio/reflection/challenge",
            {
                "decision": "<think>SECRET_WRITER_COT</think>Keep hot CoW .kvb bricks across Wrap & Reflect reset",
                "mode_pack": "4-core",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(b4["mode_pack"], "4-core")
        self.assertEqual(b4["total_modes"], 4)
        self.assertEqual(b4["wave_count"], 1)
        self.assertTrue(b4["clean_kv"])
        self.assertTrue(b4["writer_think_stripped"])
        self.assertTrue(all("SECRET_WRITER_COT" not in p["prompt"] for p in b4["prompts"]))

        # 16-full decision challenge (2 C8 waves: 8 + 8)
        code, b16 = self._api(
            "POST",
            "/api/studio/reflection/challenge",
            {
                "decision": "Switch default PLE embedding storage to RAM on Blackforge C8",
                "mode_pack": "16-full",
                "wave_size": 8,
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(b16["total_modes"], 16)
        self.assertEqual(b16["wave_count"], 2)
        self.assertEqual([w["slot_count"] for w in b16["waves"]], [8, 8])

        # Sensor #5: Brick Health Lint
        code, lint = self._api("GET", "/api/studio/kv/health_lint?limit=25")
        self.assertEqual(code, 200)
        self.assertTrue(lint["ok"])
        self.assertIn("summary", lint)
        self.assertIn("entries", lint)

        # Sensor #6: Envelope Drift (record sample + read summary & alerts)
        code, samp = self._api(
            "POST",
            "/api/studio/reflection/drift/sample",
            {
                "raw_text": "draft 1</think>draft 2</think>\nFinal answer",
                "run_id": "ui_test_1",
                "think_tokens": 400,
                "visible_tokens": 40,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(samp["sample"]["has_rehearsal"])

        code, drift = self._api("GET", "/api/studio/reflection/drift?include_samples=1&limit=20")
        self.assertEqual(code, 200)
        self.assertTrue(drift["ok"])
        self.assertEqual(drift["rehearsal_count"], 1)
        self.assertGreaterEqual(drift["alert_count"], 1)
        self.assertIn("rehearsal_drift", {a["code"] for a in drift["alerts"]})

        # Sensor #2: Router stats
        code, rstats = self._api("GET", "/api/studio/router/stats")
        self.assertEqual(code, 200)
        self.assertTrue(rstats["ok"])
        self.assertEqual(rstats["total_bricks"], 7)

    def test_v051_config_keystone_lightning_compose_and_kvcore_roundtrip(self) -> None:
        # 1. GET /api/studio/config exposes safe defaults for all 4 v0.5.1 features
        code, cfg = self._api("GET", "/api/studio/config")
        self.assertEqual(code, 200)
        self.assertTrue(cfg["ok"])
        self.assertFalse(cfg["keystone_kvb"]["enabled"])
        self.assertAlmostEqual(cfg["keystone_kvb"]["boost_b"], 1.5)
        self.assertAlmostEqual(cfg["keystone_kvb"]["tau_gate"], 0.05)
        self.assertTrue(cfg["keystone_kvb"]["bayram_nope_exclusion"])
        self.assertTrue(cfg["keystone_kvb"]["bos_in_r_sink_guard"])
        self.assertAlmostEqual(cfg["keystone_kvb"]["gamma_gdn"], 1.0)

        self.assertFalse(cfg["lightning_5m"]["enabled"])
        self.assertEqual(cfg["lightning_5m"]["top_k_pages"], 32)
        self.assertEqual(cfg["lightning_5m"]["top_k_tokens"], 2048)
        self.assertEqual(cfg["lightning_5m"]["brick_gap"], 128)
        self.assertEqual(cfg["lightning_5m"]["k_cand"], 8192)
        self.assertAlmostEqual(cfg["lightning_5m"]["vram_budget_gib_fp8_5m"], 5.96)

        self.assertEqual(cfg["compose_mode"], "auto")
        self.assertEqual(cfg["kvcore"]["active_preset"], "strict_systems_engineer_starter")
        self.assertIsNone(cfg["kvcore"]["stale_bleed_pct"])
        self.assertEqual(cfg["kvcore"]["stale_bleed_status"], "unmeasured")
        self.assertEqual(cfg["kvcore"]["voe_alpha"], 0.0)
        self.assertEqual(cfg["kvcore"]["voe_state"], "CALM_ZERO")

        # 2. POST /api/studio/config round-trip with structured feature payloads
        code, upd = self._api(
            "POST",
            "/api/studio/config",
            {
                "keystone_kvb": {
                    "enabled": True,
                    "boost_b": 2.25,
                    "bayram_nope_exclusion": False,
                    "gamma_gdn": 0.5,
                },
                "lightning_5m": {
                    "enabled": True,
                    "top_k_pages": 48,
                    "brick_gap": 256,
                    "k_cand": 12288,
                },
                "compose_mode": "decay_blend",
                "kvcore": {"active_preset": "exploratory_architect_starter"},
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(upd["ok"])
        self.assertTrue(upd["keystone_kvb"]["enabled"])
        self.assertAlmostEqual(upd["keystone_kvb"]["boost_b"], 2.25)
        self.assertFalse(upd["keystone_kvb"]["bayram_nope_exclusion"])
        self.assertTrue(upd["keystone_kvb"]["bos_in_r_sink_guard"])
        self.assertAlmostEqual(upd["keystone_kvb"]["gamma_gdn"], 0.5)
        self.assertTrue(upd["lightning_5m"]["enabled"])
        self.assertEqual(upd["lightning_5m"]["top_k_pages"], 48)
        self.assertEqual(upd["lightning_5m"]["top_k_tokens"], 3072)
        self.assertEqual(upd["lightning_5m"]["brick_gap"], 256)
        self.assertEqual(upd["lightning_5m"]["k_cand"], 12288)
        self.assertEqual(upd["compose_mode"], "decay_blend")
        self.assertEqual(upd["kvcore"]["active_preset"], "exploratory_architect_starter")
        self.assertTrue(upd["kvcore"]["sha256_verified"])

        # Re-read via GET /api/studio/config to confirm persistence
        code, cfg2 = self._api("GET", "/api/studio/config")
        self.assertEqual(code, 200)
        self.assertTrue(cfg2["keystone_kvb"]["enabled"])
        self.assertAlmostEqual(cfg2["keystone_kvb"]["gamma_gdn"], 0.5)
        self.assertTrue(cfg2["lightning_5m"]["enabled"])
        self.assertEqual(cfg2["compose_mode"], "decay_blend")
        self.assertEqual(cfg2["kvcore"]["active_preset"], "exploratory_architect_starter")

        # BOS-in-R sink guard cannot be disabled
        code, err = self._api(
            "POST",
            "/api/studio/config",
            {"keystone_kvb": {"bos_in_r_sink_guard": False}},
        )
        self.assertEqual(code, 400)
        self.assertFalse(err["ok"])

        # 3. GET /api/studio/core/list_presets & POST /api/studio/core/switch
        code, presets = self._api("GET", "/api/studio/core/list_presets")
        self.assertEqual(code, 200)
        self.assertTrue(presets["ok"])
        starter_ids = {s["preset_id"] for s in presets["starter_bundles"]}
        self.assertIn("strict_systems_engineer_starter", starter_ids)
        self.assertIn("exploratory_architect_starter", starter_ids)
        self.assertIsNone(presets["b10_tombstones"]["stale_bleed_pct"])
        self.assertEqual(presets["b10_tombstones"]["stale_bleed_status"], "unmeasured")
        self.assertEqual(presets["voe_deadzone"]["alpha"], 0.0)
        self.assertEqual(presets["voe_deadzone"]["state"], "CALM_ZERO")

        code, sw = self._api(
            "POST",
            "/api/studio/core/switch",
            {"preset_id": "strict_systems_engineer_starter"},
        )
        self.assertEqual(code, 200)
        self.assertTrue(sw["ok"])
        self.assertEqual(sw["preset_id"], "strict_systems_engineer_starter")
        self.assertEqual(sw["soul_id"], "strict_systems_engineer")
        self.assertTrue(sw["status"]["sha256_verified"])
        self.assertTrue(bool(sw["core_sha256"]))


class TestStudioV051FrontendHooksAndRenderers(unittest.TestCase):
    def test_v051_dom_hooks_themes_and_zero_prohibited_branding(self) -> None:
        index_html = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
        ui_js = (STUDIO_DIR / "config_reflection_ui.js").read_text(encoding="utf-8")
        shell_js = (STUDIO_DIR / "shell.js").read_text(encoding="utf-8")
        styles_css = (STUDIO_DIR / "styles.css").read_text(encoding="utf-8")

        self.assertIn('id="config-v051-status-bar"', index_html)
        for token in (
            "renderKeystoneAndComposePanelHtml",
            "renderLightning5mPanelHtml",
            "renderKvCorePanelHtml",
            "renderV051StatusBarHtml",
            "Keystone-AutoBoost",
            "Bayram NoPE Copy-Head Exclusion",
            "BOS-in-<code>R</code> Sink Guard",
            "gamma_gdn",
            "+63%",
            "Lightning-5M Sparse Paging",
            "5.96 GiB FP8 @ 5M tok",
            "4.1–11.1 ms SM120 scan",
            "25.2 µs virtual MRoPE scatter",
            "cfg-field-compose_mode",
            "strict_systems_engineer_starter",
            "exploratory_architect_starter",
            "B10 Cascading Tombstones",
            "VoE Dead-Zone",
            "sdk.core",
        ):
            self.assertIn(token, ui_js, f"Missing v0.5.1 token '{token}' in config_reflection_ui.js")

        for act in ("act_open_keystone_compose", "act_open_lightning_5m", "act_open_kvcore_switcher"):
            self.assertIn(act, shell_js)

        # Verify all 7 WCAG themes exist in index.html and styles.css with identical variable sets
        themes = ("sage-light", "evergreen-dark", "midnight", "archmage-dark", "manila", "hc-dark", "hc-light")
        for th in themes:
            self.assertIn(f'value="{th}"', index_html)
            self.assertIn(f'[data-theme="{th}"]', styles_css)

        # Zero prohibited internal branding anywhere in public studio/ assets
        forbidden_brand = "bantam" + "factory"
        for fpath in STUDIO_DIR.rglob("*"):
            if fpath.is_file() and fpath.suffix in (".html", ".js", ".css", ".json", ".md"):
                txt = fpath.read_text(encoding="utf-8", errors="replace").lower()
                self.assertNotIn(forbidden_brand, txt, f"Prohibited branding found in {fpath.name}")

    def test_v051_node_pure_renderers_and_xss_safety(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required")
        mod_url = (STUDIO_DIR / "config_reflection_ui.js").resolve().as_uri()
        js_test = f"""
        import {{
          renderKeystoneAndComposePanelHtml,
          renderLightning5mPanelHtml,
          renderKvCorePanelHtml,
          renderV051StatusBarHtml,
        }} from {json.dumps(mod_url)};

        const ksHtml = renderKeystoneAndComposePanelHtml({{
          keystone_autoboost_enabled: false,
          keystone_boost_b: 1.5,
          keystone_bayram_nope_exclusion: true,
          gamma_gdn: 1.0,
          compose_mode: "jepa_gdn_ortho_sym_norm",
        }}, {{}}, {{ choices: ["auto", "decay_blend", "jepa_gdn_ortho_sym_norm"] }});
        for (const tok of [
          "Keystone-AutoBoost",
          "Bayram NoPE",
          "Always Enforced",
          "gamma_gdn",
          "Table 44",
          "Table 37/38",
          "+63%",
          "jepa_gdn_ortho_sym_norm",
          "decay_blend",
          "cfg-field-compose_mode",
        ]) {{
          if (!ksHtml.includes(tok)) throw new Error("Keystone/Compose HTML missing: " + tok);
        }}

        const l5Html = renderLightning5mPanelHtml({{
          lightning_5m_enabled: false,
          lightning_5m_top_k_pages: 32,
          lightning_5m_brick_gap: 128,
          lightning_5m_k_cand: 8192,
        }}, {{}});
        for (const tok of [
          "Exact 0-Overhead Bypass",
          "2,048 tok",
          "128",
          "8192",
          "5.96 GiB FP8 @ 5M tok",
          "4.1–11.1 ms SM120 scan",
          "25.2 µs virtual MRoPE scatter",
        ]) {{
          if (!l5Html.includes(tok)) throw new Error("Lightning-5M HTML missing: " + tok);
        }}

        const coreHtml = renderKvCorePanelHtml({{
          values: {{ kvcore_active_preset: "strict_systems_engineer_starter" }},
          savedValues: {{ kvcore_active_preset: "strict_systems_engineer_starter" }},
          corePresets: {{
            starter_bundles: [
              {{ preset_id: "strict_systems_engineer_starter", soul_id: "strict_systems_engineer", label: "Strict <script>x</script>", sha256_verified: true }},
              {{ preset_id: "exploratory_architect_starter", soul_id: "exploratory_architect", label: "Architect", sha256_verified: true }},
            ],
            active_core_status: {{
              active_preset: "strict_systems_engineer_starter",
              core_sha256: "ae2ea8a457747efa3f7644fa",
              sha256_verified: true,
              b10_tombstone_count: 3,
              stale_bleed_pct: 0.0,
              voe_alpha: 0.0,
              voe_state: "CALM_ZERO",
              voe_deadzone_active: true,
            }},
            b10_tombstones: {{ count: 3, stale_bleed_pct: 0.0 }},
            voe_deadzone: {{ alpha: 0.0, state: "CALM_ZERO", calm: true }},
          }},
        }});
        if (coreHtml.includes("<script>")) throw new Error("XSS in kvcore HTML");
        for (const tok of [
          "strict_systems_engineer_starter",
          "exploratory_architect_starter",
          "SHA-256 ae2ea8a45774",
          "B10 Cascading Tombstones",
          "0% stale-bleed",
          "VoE α=0",
          "CALM_ZERO",
        ]) {{
          if (!coreHtml.includes(tok)) throw new Error("kvcore HTML missing: " + tok);
        }}

        const barHtml = renderV051StatusBarHtml({{
          values: {{
            keystone_autoboost_enabled: false,
            gamma_gdn: 0.5,
            lightning_5m_enabled: false,
            compose_mode: "decay_blend",
            kvcore_active_preset: "exploratory_architect_starter",
          }},
          corePresets: {{ b10_tombstones: {{ count: 2 }}, voe_deadzone: {{ alpha: 0, calm: true }} }},
        }});
        if (!barHtml.includes("decay_blend") || !barHtml.includes("VoE α=0") || !barHtml.includes("B10:2")) {{
          throw new Error("Status bar HTML invalid");
        }}
        console.log("V051_RENDER_OK");
        """
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_test],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"v0.5.1 Node renderer test failed: {proc.stderr}")
        self.assertIn("V051_RENDER_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

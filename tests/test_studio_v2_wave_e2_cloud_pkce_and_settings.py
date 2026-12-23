"""Wave E.2 verification tests for KVDeck Studio v2:
Opt-In Cloud Providers (`enable_cloud_models=False` fail-closed),
Tiered Local Secret Store (OS Keyring stdin-only + 0700/0600 Encrypt-then-MAC fallback),
Official OpenRouter OAuth PKCE S256 (RFC 7636) + Loopback Callback,
Live OpenRouter Model Browser (filter_and_sort_openrouter_models + /api/studio/cloud/openrouter/models),
Anthropic & OpenAI-Compat Payload Translation, and Upgraded Settings (Appearance, Shortcuts, Projects).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kvlink.studio.cloud_providers import (
    CloudProviderManager,
    TieredSecretStore,
    _atomic_write_0600,
    build_anthropic_messages_payload,
    build_openai_compat_payload,
    compute_pkce_s256_challenge,
    decrypt_vault_payload,
    encrypt_vault_payload,
    filter_and_sort_openrouter_models,
    mask_api_key,
    parse_anthropic_response,
    redact_secrets,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import (
    StudioHTTPServer,
    _build_cloud_chat_messages,
    _resolve_loopback_oauth_origin,
)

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


def test_wave_e2_js_syntax_loc_cap_and_no_localstorage_keys():
    js_files = sorted(STUDIO_V2_DIR.glob("*.js")) + sorted((STUDIO_V2_DIR / "modules").glob("*.js"))
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    for name in (
        "cloud_providers_ui.js",
        "openrouter_catalog_ui.js",
        "appearance_and_prefs.js",
        "projects_skills_ui.js",
    ):
        src = (STUDIO_V2_DIR / "modules" / name).read_text(encoding="utf-8")
        loc = len(src.splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC modular cap ({loc} lines)"
        low = src.lower()
        for banned in ("zero-asr", "bantam", "deaf"):
            assert banned not in low, f"Banned term '{banned}' found in {name}"

    cloud_ui_src = (STUDIO_V2_DIR / "modules" / "cloud_providers_ui.js").read_text(encoding="utf-8")
    assert "localStorage." not in cloud_ui_src and "sessionStorage." not in cloud_ui_src, (
        "Cloud provider keys/settings UI must never write secrets to browser storage"
    )


def test_wave_e2_pkce_rfc7636_and_secret_hygiene():
    # Official RFC 7636 Appendix B test vector
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    expected_challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert compute_pkce_s256_challenge(verifier) == expected_challenge

    assert mask_api_key("sk-or-v1-secret123456789") == "sk-or-v1-••••"
    assert mask_api_key("sk-ant-api03-abcdef12345") == "sk-ant-••••"
    assert mask_api_key("sk-proj-xyz987654321") == "sk-••••"

    leaked = "HTTP 401 Authorization: Bearer sk-or-v1-AAAABBBBCCCC1111 and sk-ant-ZZZ999888777"
    redacted = redact_secrets(leaked)
    assert "sk-or-v1-AAAABBBB" not in redacted
    assert "sk-ant-ZZZ999" not in redacted
    assert "[REDACTED]" in redacted


def test_wave_e2_tiered_secret_store_keyring_stdin_and_encrypted_file_0600(tmp_path: Path):
    # 1. Mocked secret-tool verifies secret passed STRICTLY via stdin (NEVER argv!)
    calls: list[dict] = []
    fake_keyring: dict[str, str] = {}

    class _FakeProc:
        def __init__(self, rc: int, stdout: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = ""

    def _fake_runner(cmd, **kwargs):
        calls.append({"cmd": list(cmd), "input": kwargs.get("input")})
        if "store" in cmd:
            prov = cmd[cmd.index("provider") + 1]
            fake_keyring[prov] = str(kwargs.get("input") or "")
            return _FakeProc(0)
        if "lookup" in cmd:
            prov = cmd[cmd.index("provider") + 1]
            if prov in fake_keyring:
                return _FakeProc(0, fake_keyring[prov] + "\n")
            return _FakeProc(1, "")
        if "clear" in cmd:
            prov = cmd[cmd.index("provider") + 1]
            fake_keyring.pop(prov, None)
            return _FakeProc(0)
        return _FakeProc(0)

    secret_val = "sk-or-v1-supersecretkeyringvalue999"
    kr_store = TieredSecretStore(
        config_dir=tmp_path / "kr_cfg",
        store_mode="keyring",
        subprocess_runner=_fake_runner,
    )
    backend = kr_store.set_secret("openrouter", secret_val)
    assert backend == "os_keyring"
    store_call = next(c for c in calls if "store" in c["cmd"])
    assert secret_val not in " ".join(store_call["cmd"]), "Secret MUST NEVER appear in subprocess argv!"
    assert store_call["input"] == secret_val
    got, got_backend = kr_store.get_secret("openrouter")
    assert got == secret_val and got_backend == "os_keyring"

    # 2. Encrypted 0700/0600 file fallback: NO plaintext secret on disk + HMAC tamper rejection
    enc_dir = tmp_path / "enc_cfg"
    file_store = TieredSecretStore(config_dir=enc_dir, store_mode="file")
    fb_secret = "sk-or-v1-neverplaintextondisk77777"
    fb_backend = file_store.set_secret("openrouter", fb_secret)
    assert fb_backend == "encrypted_file"

    assert stat.S_IMODE(os.stat(enc_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(file_store.cred_file).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(file_store.vault_key_file).st_mode) == 0o600

    disk_text = file_store.cred_file.read_text(encoding="utf-8")
    assert fb_secret not in disk_text
    assert "sk-or-v1-" not in disk_text

    got2, got2_backend = file_store.get_secret("openrouter")
    assert got2 == fb_secret and got2_backend == "encrypted_file"

    # Tampering with ciphertext must fail HMAC verification
    env = encrypt_vault_payload({"openrouter": fb_secret}, b"master_key_test")
    tampered = dict(env)
    tampered["ciphertext"] = ("B" if env["ciphertext"][0] == "A" else "A") + env["ciphertext"][1:]
    with pytest.raises(ValueError, match="HMAC"):
        decrypt_vault_payload(tampered, b"master_key_test")

    file_store.delete_secret("openrouter")
    got3, _ = file_store.get_secret("openrouter")
    assert got3 is None


def test_wave_e2_filter_and_sort_openrouter_models():
    raw = [
        {
            "id": "prime-intellect/intellect-4:free",
            "name": "Prime Intellect 4 (Free)",
            "created": 1765000000,
            "context_length": 131072,
            "top_provider": {"max_completion_tokens": 65536},
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "acme/zero-cost-zero-price",
            "name": "Zero Priced Model",
            "created": 1766000000,
            "context_length": 262144,
            "pricing": {"prompt": "0.0", "completion": "0.0"},
        },
        {
            "id": "anthropic/claude-sonnet-4",
            "name": "Claude Sonnet 4",
            "created": 1764000000,
            "context_length": 1000000,
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
        },
    ]

    newest = filter_and_sort_openrouter_models(raw, free_only=False, sort="newest", query="")
    assert [m["id"] for m in newest] == [
        "acme/zero-cost-zero-price",
        "prime-intellect/intellect-4:free",
        "anthropic/claude-sonnet-4",
    ]
    assert newest[0]["release_date"].startswith("2025-") or newest[0]["release_date"].startswith("2026-")
    assert newest[0]["is_free"] is True
    assert newest[1]["is_free"] is True
    assert newest[2]["is_free"] is False

    free_only = filter_and_sort_openrouter_models(raw, free_only=True, sort="newest", query="")
    assert len(free_only) == 2 and all(m["is_free"] for m in free_only)

    by_ctx = filter_and_sort_openrouter_models(raw, free_only=False, sort="context", query="")
    assert by_ctx[0]["id"] == "anthropic/claude-sonnet-4"

    by_query = filter_and_sort_openrouter_models(raw, free_only=False, sort="name", query="intellect")
    assert [m["id"] for m in by_query] == ["prime-intellect/intellect-4:free"]


def test_wave_e2_anthropic_and_openai_payload_translation():
    msgs = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Explain PKCE."},
    ]
    ant_payload, ant_rcpt = build_anthropic_messages_payload(
        msgs,
        model="claude-3-7-sonnet-latest",
        max_tokens=262144,
        provider_max_tokens=65536,
    )
    assert ant_payload["system"] == "You are concise."
    assert ant_payload["messages"] == [{"role": "user", "content": "Explain PKCE."}]
    assert ant_payload["max_tokens"] == 65536
    assert ant_rcpt["provider_clamped"] is True and ant_rcpt["requested_max_tokens"] == 262144

    parsed = parse_anthropic_response(
        {
            "content": [
                {"type": "thinking", "thinking": "check RFC 7636"},
                {"type": "text", "text": "PKCE uses S256."},
            ],
            "usage": {"input_tokens": 12, "output_tokens": 8},
            "stop_reason": "end_turn",
        }
    )
    assert parsed["think"] == "check RFC 7636"
    assert parsed["content"] == "PKCE uses S256."
    assert parsed["usage"]["completion_tokens"] == 8

    oai_payload, oai_rcpt = build_openai_compat_payload(msgs, model="prime-intellect/intellect-4:free", max_tokens=262144)
    assert oai_payload["max_tokens"] == 262144
    assert oai_rcpt["provider_clamped"] is False


def test_wave_e2_live_server_pkce_catalog_fail_closed_and_chat(tmp_path: Path):
    # Mock upstream cloud server (OpenRouter PKCE exchange + catalog + chat + Anthropic messages)
    upstream_hits: list[dict] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            upstream_hits.append({"method": "GET", "path": self.path})
            if self.path == "/api/v1/models":
                body = json.dumps(
                    {
                        "data": [
                            {
                                "id": "prime-intellect/intellect-4:free",
                                "name": "Intellect 4 Free",
                                "created": 1766100000,
                                "context_length": 131072,
                                "pricing": {"prompt": "0", "completion": "0"},
                            },
                            {
                                "id": "openai/gpt-5-preview",
                                "name": "GPT-5 Preview",
                                "created": 1765000000,
                                "context_length": 262144,
                                "pricing": {"prompt": "0.00001", "completion": "0.00003"},
                            },
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            upstream_hits.append({"method": "POST", "path": self.path, "body": raw})
            if self.path == "/api/v1/auth/keys":
                assert raw.get("code") == "or_auth_code_999"
                assert raw.get("code_challenge_method") == "S256"
                assert raw.get("code_verifier")
                body = json.dumps({"key": "sk-or-v1-mockedpkcekey1234567890"}).encode("utf-8")
            elif self.path == "/api/v1/chat/completions":
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": "Hello from mocked OpenRouter!"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 6},
                    }
                ).encode("utf-8")
            elif self.path == "/v1/messages":
                body = json.dumps(
                    {
                        "content": [{"type": "text", "text": "Hello from mocked Anthropic!"}],
                        "usage": {"input_tokens": 9, "output_tokens": 5},
                        "stop_reason": "end_turn",
                    }
                ).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    mock_port = mock_srv.server_address[1]
    mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_t.start()

    ws = tmp_path / "ws_e2"
    ws.mkdir(parents=True, exist_ok=True)
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    cloud_mgr = CloudProviderManager(
        config_dir=tmp_path / "cloud_cfg",
        store_mode="file",
        openrouter_keys_url=f"http://127.0.0.1:{mock_port}/api/v1/auth/keys",
        openrouter_models_url=f"http://127.0.0.1:{mock_port}/api/v1/models",
        openrouter_chat_url=f"http://127.0.0.1:{mock_port}/api/v1/chat/completions",
        anthropic_messages_url=f"http://127.0.0.1:{mock_port}/v1/messages",
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo", cloud_manager=cloud_mgr)
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        token = guardrails.human_token
        hdrs = {"X-Studio-Human-Token": token, "Content-Type": "application/json"}

        def _fetch_text(req_or_url):
            with urllib.request.urlopen(req_or_url, timeout=5) as resp:
                return resp.read().decode("utf-8")

        def _fetch_json(req_or_url):
            return json.loads(_fetch_text(req_or_url))

        # 0. Verify Wave E.2 settings tabs exist in /v2/ HTML
        html = _fetch_text(f"{base}/v2/")
        for anchor in (
            'data-stab="appearance"',
            'data-stab="models_cloud"',
            'data-stab="projects"',
            'data-stab="shortcuts"',
            'data-stab="notifications"',
        ):
            assert anchor in html, f"Missing Wave E.2 settings tab {anchor}"

        # 1. Fail-closed when enable_cloud_models == False (ZERO outbound hits!)
        for req in (
            urllib.request.Request(f"{base}/api/studio/auth/openrouter/start", data=b"{}", method="POST", headers=hdrs),
            urllib.request.Request(f"{base}/api/studio/cloud/openrouter/models?free_only=1", headers={"X-Studio-Human-Token": token}),
            urllib.request.Request(
                f"{base}/api/studio/chat",
                data=json.dumps({"message": "hi", "cloud_provider": "openrouter"}).encode("utf-8"),
                method="POST",
                headers=hdrs,
            ),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 403
            exc_info.value.close()
        assert upstream_hits == [], f"Outbound cloud traffic occurred while disabled: {upstream_hits}"

        # 2. Opt-in enable_cloud_models=True + point base_urls to mock server
        upd = _fetch_json(
            urllib.request.Request(
                f"{base}/api/studio/cloud/providers",
                data=json.dumps(
                    {
                        "enable_cloud_models": True,
                        "provider": "openrouter",
                        "base_url": f"http://127.0.0.1:{mock_port}/api/v1/chat/completions",
                        "default_model": "prime-intellect/intellect-4:free",
                    }
                ).encode("utf-8"),
                method="POST",
                headers=hdrs,
            )
        )
        assert upd["enable_cloud_models"] is True

        # 3. Start OpenRouter PKCE & complete loopback callback
        pkce_start = _fetch_json(
            urllib.request.Request(f"{base}/api/studio/auth/openrouter/start", data=b"{}", method="POST", headers=hdrs)
        )
        assert pkce_start["ok"] is True
        assert pkce_start["code_challenge_method"] == "S256"
        assert "code_challenge=" in pkce_start["auth_url"]
        qs_auth = urllib.parse.parse_qs(urllib.parse.urlparse(pkce_start["auth_url"]).query)
        challenge_sent = qs_auth["code_challenge"][0]

        cb_url = f"{base}/api/studio/auth/openrouter/callback?code=or_auth_code_999&state={urllib.parse.quote(pkce_start['state'])}"
        cb_html = _fetch_text(cb_url)
        assert "kvdeck_openrouter_connected" in cb_html
        assert "/v2/?openrouter_connected=1" in cb_html
        assert "sk-or-v1-mockedpkcekey" not in cb_html

        exch_hit = next(h for h in upstream_hits if h["path"] == "/api/v1/auth/keys")
        assert compute_pkce_s256_challenge(exch_hit["body"]["code_verifier"]) == challenge_sent

        # 4. GET /api/studio/cloud/providers masks key & reports storage_backend
        pub = _fetch_json(
            urllib.request.Request(f"{base}/api/studio/cloud/providers", headers={"X-Studio-Human-Token": token})
        )
        assert pub["providers"]["openrouter"]["connected"] is True
        assert pub["providers"]["openrouter"]["masked_key"] == "sk-or-v1-••••"
        assert pub["providers"]["openrouter"]["storage_backend"] == "encrypted_file"
        assert "sk-or-v1-mockedpkcekey" not in json.dumps(pub)

        # 5. Live OpenRouter model catalog endpoint with free_only & sort=newest
        cat = _fetch_json(
            urllib.request.Request(
                f"{base}/api/studio/cloud/openrouter/models?free_only=1&sort=newest&q=intellect",
                headers={"X-Studio-Human-Token": token},
            )
        )
        assert cat["ok"] is True and cat["filtered_count"] == 1
        assert cat["models"][0]["id"] == "prime-intellect/intellect-4:free"
        assert cat["models"][0]["is_free"] is True

        # 6. Chat route via OpenRouter returns SSE content + done receipt
        chat_sse = _fetch_text(
            urllib.request.Request(
                f"{base}/api/studio/chat",
                data=json.dumps({"message": "hello", "cloud_provider": "openrouter", "max_tokens": 262144}).encode("utf-8"),
                method="POST",
                headers=hdrs,
            )
        )
        assert "Hello from mocked OpenRouter!" in chat_sse
        assert "event: done" in chat_sse

        # 7. Disconnect wipes key cleanly
        disc = _fetch_json(
            urllib.request.Request(
                f"{base}/api/studio/cloud/providers/openrouter",
                method="DELETE",
                headers={"X-Studio-Human-Token": token},
            )
        )
        assert disc["providers"]["openrouter"]["connected"] is False
        assert disc["providers"]["openrouter"]["masked_key"] == ""
    finally:
        srv.shutdown()
        srv.server_close()
        srv_t.join(timeout=5)
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_t.join(timeout=5)


def test_wave_e2_frontend_appearance_shortcuts_cloud_ui_helpers():
    out = _run_node_module(
        """
        import {
          buildAppearanceCssVars,
          filterShortcuts,
          rebindShortcutList,
          computeProjectBudgetBars,
          DEFAULT_SHORTCUTS,
        } from "./studio_v2/modules/appearance_and_prefs.js";
        import {
          formatStorageBackendBadge,
          buildRoleModelOptions,
        } from "./studio_v2/modules/cloud_providers_ui.js";
        import {
          formatCatalogContext,
          renderOpenRouterCatalogHtml,
        } from "./studio_v2/modules/openrouter_catalog_ui.js";

        const css = buildAppearanceCssVars({
          bgHex: "#101218",
          fgHex: "#f4f6fa",
          accentHex: "#34d399",
          chatWidth: "wide",
          chatSteps: "verbose",
          contrast: "strong",
          fontSizePx: 16,
        });
        const scFiltered = filterShortcuts(DEFAULT_SHORTCUTS, "overview");
        const scRebound = rebindShortcutList(DEFAULT_SHORTCUTS, "overview_hud", "Ctrl+Shift+O");
        const bars = computeProjectBudgetBars({ rules_tokens: 1000, skills_total_tokens: 4000, skills_loaded_tokens: 500, t0_savings_tokens: 3500 });

        const localOpts = buildRoleModelOptions({ topology: { brain: { active: { model_id: "Qwen4-35B" } } }, cloudState: { enable_cloud_models: false } });
        const cloudOpts = buildRoleModelOptions({
          topology: { brain: { active: { model_id: "Qwen4-35B" } } },
          cloudState: { enable_cloud_models: true, providers: { openrouter: { default_model: "prime-intellect/intellect-4:free" } } },
        });
        const catHtml = renderOpenRouterCatalogHtml({
          models: [{ id: "prime-intellect/intellect-4:free", name: "Intellect 4", is_free: true, release_date: "2026-12-10", context_length: 131072 }],
          freeOnly: true,
          sort: "newest",
          totalCount: 1,
        });

        console.log(JSON.stringify({
          cssVars: css.vars,
          chatWidth: css.chatWidth,
          scFilteredIds: scFiltered.map((s) => s.id),
          scReboundKeys: scRebound.find((s) => s.id === "overview_hud").keys,
          bars,
          badges: [
            formatStorageBackendBadge("os_keyring"),
            formatStorageBackendBadge("encrypted_file"),
            formatStorageBackendBadge("env"),
          ],
          localCount: localOpts.length,
          cloudHasIntellect: cloudOpts.some((o) => o.value.includes("intellect-4:free")),
          ctxLabel: formatCatalogContext(1000000),
          catHasFree: catHtml.includes("FREE"),
          catHasDate: catHtml.includes("2026-12-10"),
        }));
        """
    )

    assert out["cssVars"]["--canvas"] == "#101218"
    assert out["cssVars"]["--text-1"] == "#f4f6fa"
    assert out["cssVars"]["--emerald-hi"] == "#34d399"
    assert out["chatWidth"] == "wide"
    assert out["scFilteredIds"] == ["overview_hud"]
    assert out["scReboundKeys"] == "Ctrl+Shift+O"
    assert out["bars"]["rulesPct"] == 20 and out["bars"]["savedPct"] == 70
    assert out["badges"] == [
        "Stored in: OS Keyring",
        "Stored in: Encrypted 0600 File",
        "Stored in: Env Var",
    ]
    assert out["localCount"] == 1
    assert out["cloudHasIntellect"] is True
    assert out["ctxLabel"] == "1M"
    assert out["catHasFree"] is True
    assert out["catHasDate"] is True


def test_regression_oauth_start_rejects_spoofed_host_header(tmp_path: Path):
    # Unit validation of canonical loopback Host allowlist
    assert _resolve_loopback_oauth_origin("127.0.0.1:8770", 8770) == "http://127.0.0.1:8770"
    assert _resolve_loopback_oauth_origin("localhost:8770", 8770) == "http://localhost:8770"
    assert _resolve_loopback_oauth_origin("LOCALHOST:8770", 8770) == "http://localhost:8770"
    assert _resolve_loopback_oauth_origin("[::1]:8770", 8770) == "http://[::1]:8770"
    # Spoofed, external, wrong-port, missing-port, userinfo, or path-injected hosts MUST fall back to bound loopback
    for bad_host in (
        "",
        None,
        "evil.example.com",
        "evil.example.com:8770",
        "127.0.0.1:9999",
        "localhost",
        "user@127.0.0.1:8770",
        "127.0.0.1:8770/evil",
        "127.0.0.1:8770?next=https://evil.example",
    ):
        assert _resolve_loopback_oauth_origin(bad_host, 8770) == "http://127.0.0.1:8770", f"Failed for {bad_host!r}"

    # End-to-end HTTP test even when extra_allowed_hosts permits an external Host header
    ws = tmp_path / "ws_oauth_host"
    ws.mkdir(parents=True, exist_ok=True)
    guardrails = GuardrailsEngine(
        workspace_root=ws,
        audit_path=tmp_path / "audit.jsonl",
        extra_allowed_hosts=("evil.example.com",),
    )
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    cloud_mgr = CloudProviderManager(config_dir=tmp_path / "cloud_cfg", store_mode="file")
    cloud_mgr.update_config({"enable_cloud_models": True})
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo", cloud_manager=cloud_mgr)
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(
            f"{base}/api/studio/auth/openrouter/start",
            data=b"{}",
            method="POST",
            headers={
                "Host": f"evil.example.com:{port}",
                "X-Studio-Human-Token": guardrails.human_token,
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["callback_url"].startswith(f"http://127.0.0.1:{port}/api/studio/auth/openrouter/callback?")
        assert "evil.example.com" not in data["callback_url"]
        assert "evil.example.com" not in data["auth_url"]

        # Valid localhost:<bound_port> Host header is preserved
        req_local = urllib.request.Request(
            f"{base}/api/studio/auth/openrouter/start",
            data=b"{}",
            method="POST",
            headers={
                "Host": f"localhost:{port}",
                "X-Studio-Human-Token": guardrails.human_token,
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req_local, timeout=5) as resp:
            data_local = json.loads(resp.read().decode("utf-8"))
        assert data_local["callback_url"].startswith(f"http://localhost:{port}/api/studio/auth/openrouter/callback?")
    finally:
        srv.shutdown()
        srv.server_close()
        srv_t.join(timeout=5)


def test_regression_cloud_chat_preserves_multiturn_history(tmp_path: Path):
    received_payloads: list[dict] = []

    class _MockChatUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            received_payloads.append(raw)
            turn_n = len(received_payloads)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": f"Cloud reply #{turn_n}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12 * turn_n, "completion_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockChatUpstream)
    mock_port = mock_srv.server_address[1]
    mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_t.start()

    ws = tmp_path / "ws_cloud_hist"
    ws.mkdir(parents=True, exist_ok=True)
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    cloud_mgr = CloudProviderManager(
        config_dir=tmp_path / "cloud_cfg",
        store_mode="file",
        openrouter_chat_url=f"http://127.0.0.1:{mock_port}/api/v1/chat/completions",
    )
    cloud_mgr.update_config(
        {
            "enable_cloud_models": True,
            "provider": "openrouter",
            "base_url": f"http://127.0.0.1:{mock_port}/api/v1/chat/completions",
            "default_model": "prime-intellect/intellect-4:free",
            "api_key": "sk-or-v1-testmultiturnkey999",
        }
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo", cloud_manager=cloud_mgr)
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        hdrs = {"X-Studio-Human-Token": guardrails.human_token, "Content-Type": "application/json"}

        def _post_chat(payload: dict) -> str:
            req = urllib.request.Request(
                f"{base}/api/studio/chat",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers=hdrs,
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.read().decode("utf-8")

        # Turn 1
        sse1 = _post_chat(
            {
                "thread_id": "cloud_mt_thread",
                "cloud_provider": "openrouter",
                "system_prompt_override": "Be concise.",
                "message": "My codename is Orion.",
            }
        )
        assert "Cloud reply #1" in sse1
        assert received_payloads[0]["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "My codename is Orion."},
        ]

        # Turn 2 on the same thread MUST include Turn 1 user+assistant history
        sse2 = _post_chat(
            {
                "thread_id": "cloud_mt_thread",
                "cloud_provider": "openrouter",
                "system_prompt_override": "Be concise.",
                "message": "What is my codename?",
            }
        )
        assert "Cloud reply #2" in sse2
        assert received_payloads[1]["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "My codename is Orion."},
            {"role": "assistant", "content": "Cloud reply #1"},
            {"role": "user", "content": "What is my codename?"},
        ]

        # Explicit history array avoids duplicating trailing user message & system prompt
        deduped = _build_cloud_chat_messages(
            kernel,
            {
                "system_prompt_override": "Stay exact.",
                "history": [
                    {"role": "system", "content": "Stay exact."},
                    {"role": "user", "content": "Step 1"},
                    {"role": "assistant", "content": "Done 1"},
                    {"role": "user", "content": "Step 2"},
                ],
                "message": "Step 2",
            },
            thread_id="cloud_mt_thread",
        )
        assert deduped == [
            {"role": "system", "content": "Stay exact."},
            {"role": "user", "content": "Step 1"},
            {"role": "assistant", "content": "Done 1"},
            {"role": "user", "content": "Step 2"},
        ]
    finally:
        srv.shutdown()
        srv.server_close()
        srv_t.join(timeout=5)
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_t.join(timeout=5)


def test_regression_atomic_write_0600_fails_closed_on_chmod_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if os.name != "posix":
        pytest.skip("POSIX-only 0600 chmod enforcement test")

    cfg_dir = tmp_path / "strict_0600"
    target = cfg_dir / "cloud_credentials.json"
    real_chmod = os.chmod

    def _failing_chmod(path, mode, *args, **kwargs):
        if mode == 0o600:
            raise PermissionError("simulated chmod 0600 failure")
        return real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", _failing_chmod)

    with pytest.raises(PermissionError, match="simulated chmod 0600 failure"):
        _atomic_write_0600(target, b'{"secret":"must-not-land-world-readable"}')

    # Target MUST NOT exist and temp file MUST be unlinked cleanly
    assert not target.exists()
    leftover = [p for p in cfg_dir.iterdir()] if cfg_dir.exists() else []
    assert leftover == [], f"Expected zero leftover temp files on chmod failure, found {leftover}"

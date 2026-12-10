"""Wave 2 Unit & HTTP Security Tests: Hardware Quick-Setup Wizard & Voice CSP.

Zero GPU VRAM required — runs 100% CPU-only against ephemeral workspaces and
mocked subprocess/port probes.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS, OpenAIFallbackAdapter
from kvlink.studio.hardware import (
    MODEL_TIER_CATALOG,
    build_hf_install_proposal,
    probe_hardware,
    probe_local_port,
    select_recommended_tier,
    validate_backend_url,
    verify_and_install_artifact,
)
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import SHELL_CSP, StudioHTTPServer


class TestHardwareProbeAndInstallProposals(unittest.TestCase):
    def test_tier_selection_across_blackwell_apple_and_cpu(self) -> None:
        t_bw = select_recommended_tier(max_single_gpu_vram_gib=96.0, total_vram_gib=192.0)
        self.assertEqual(t_bw["tier_id"], "blackwell_96g")
        self.assertGreaterEqual(t_bw["min_output_tokens"], MIN_THINKING_MAX_TOKENS)

        t_apple = select_recommended_tier(unified_ram_gib=64.0, is_apple_unified=True)
        self.assertEqual(t_apple["tier_id"], "workstation_48g")
        self.assertGreaterEqual(t_apple["min_output_tokens"], MIN_THINKING_MAX_TOKENS)

        t_cpu = select_recommended_tier(max_single_gpu_vram_gib=0.0, total_vram_gib=0.0)
        self.assertEqual(t_cpu["tier_id"], "cpu_compact")
        self.assertGreaterEqual(t_cpu["min_output_tokens"], MIN_THINKING_MAX_TOKENS)

        for t in MODEL_TIER_CATALOG:
            self.assertGreaterEqual(t["min_output_tokens"], 65536)

    def test_probe_hardware_mocked_nvidia_and_ports(self) -> None:
        def fake_runner(cmd: list[str], timeout_s: float) -> str | None:
            if cmd and cmd[0] == "nvidia-smi":
                return "0, NVIDIA RTX PRO 6000 Blackwell, 98304, 90000, 570.12\n1, NVIDIA RTX PRO 6000 Blackwell, 98304, 91000, 570.12"
            return None

        def fake_port_prober(spec: dict, timeout_s: float) -> dict:
            return {
                "id": spec["id"],
                "label": spec["label"],
                "adapter": spec["adapter"],
                "port": spec["port"],
                "base_url": spec["base_url"],
                "live": spec["port"] == 8010,
                "matched_path": "/health" if spec["port"] == 8010 else None,
                "models": ["Qwen4-35B-A3B"] if spec["port"] == 8010 else [],
                "latency_ms": 1.2,
            }

        res = probe_hardware(probe_ports=True, runner=fake_runner, port_prober=fake_port_prober)
        self.assertTrue(res["ok"])
        self.assertEqual(res["gpu_summary"]["count"], 2)
        self.assertEqual(res["recommended_tier"]["tier_id"], "blackwell_96g")
        self.assertEqual(res["live_backend_count"], 1)
        self.assertEqual(res["standing_orders"]["min_thinking_max_tokens"], 65536)
        self.assertTrue(res["standing_orders"]["zero_auto_download"])

    def test_probe_local_port_refuses_non_loopback_ssrf(self) -> None:
        with self.assertRaises(ValueError):
            probe_local_port({"id": "bad", "label": "bad", "adapter": "openai", "port": 80, "base_url": "http://169.254.169.254"})

    def test_hf_install_proposal_human_only_and_validation(self) -> None:
        prop = build_hf_install_proposal(tier_id="prosumer_24g")
        self.assertTrue(prop["proposal_only"])
        self.assertFalse(prop["executed"])
        self.assertTrue(prop["requires_human_action"])
        self.assertGreaterEqual(prop["min_output_tokens"], 65536)

        with self.assertRaises(ValueError):
            build_hf_install_proposal(repo_id="bad_repo_no_slash", filename="a.gguf")
        with self.assertRaises(ValueError):
            build_hf_install_proposal(repo_id="org/model", filename="../escape.gguf")

    def test_atomic_sha256_artifact_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src.bin"
            payload = b"kvlink-verified-weights-fixture-v1"
            src.write_bytes(payload)
            good_sha = hashlib.sha256(payload).hexdigest()
            dst = root / "weights" / "model.gguf"

            # Mismatch must fail cleanly and leave no .part or final file
            with self.assertRaises(ValueError):
                verify_and_install_artifact(src, dst, expected_sha256="0" * 64)
            self.assertFalse(dst.exists())
            self.assertFalse(dst.with_name(dst.name + ".part").exists())

            # Exact SHA match succeeds atomically
            ok = verify_and_install_artifact(src, dst, expected_sha256=good_sha)
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["sha256"], good_sha)
            self.assertEqual(dst.read_bytes(), payload)
            self.assertFalse(dst.with_name(dst.name + ".part").exists())

    def test_validate_backend_url(self) -> None:
        self.assertEqual(validate_backend_url("http://127.0.0.1:8010/"), "http://127.0.0.1:8010")
        with self.assertRaises(ValueError):
            validate_backend_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            validate_backend_url("javascript:alert(1)")


class TestWave2KernelAndServerRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        (self.ws / "app.py").write_text("print('hi')\n", encoding="utf-8")
        self.state_dir = Path(self._tmp.name) / "state"
        self.kernel = StudioKernel(
            workspace_root=self.ws,
            adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:1"),
            state_dir=self.state_dir,
        )
        self.srv = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, human: bool = True) -> tuple[int, dict, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if human:
            headers["X-Studio-Human-Token"] = self.kernel.guardrails.human_token
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return resp.status, parsed, hdrs

    def test_shell_csp_allows_local_media_and_workers_while_locking_connect_src(self) -> None:
        self.assertIn("media-src 'self' blob: data:", SHELL_CSP)
        self.assertIn("worker-src 'self' blob:", SHELL_CSP)
        self.assertIn("connect-src 'self';", SHELL_CSP)
        code, _, hdrs = self._req("GET", "/", human=False)
        self.assertEqual(code, 200)
        self.assertIn("media-src 'self' blob: data:", hdrs.get("content-security-policy", ""))
        self.assertIn("worker-src 'self' blob:", hdrs.get("content-security-policy", ""))

    def test_hardware_probe_and_reconfigure_enforces_64k_floor_and_human_only(self) -> None:
        code, probe, _ = self._req("GET", "/api/studio/hardware/probe?ports=0", human=True)
        self.assertEqual(code, 200)
        self.assertTrue(probe["ok"])
        self.assertEqual(probe["standing_orders"]["min_thinking_max_tokens"], 65536)

        # Agent/unauthenticated cannot reconfigure adapter (strictly 403)
        code_unauth, _, _ = self._req(
            "POST",
            "/api/studio/adapter/reconfigure",
            {"adapter_type": "helios", "base_url": "http://127.0.0.1:8010", "max_tokens": 4096},
            human=False,
        )
        self.assertEqual(code_unauth, 403)

        # Even with token, actor='agent' query param is rejected (403)
        code_agent, _, _ = self._req(
            "POST",
            "/api/studio/adapter/reconfigure?actor=agent",
            {"adapter_type": "helios", "base_url": "http://127.0.0.1:8010", "max_tokens": 4096},
            human=True,
        )
        self.assertEqual(code_agent, 403)

        # Human request succeeds AND clamps 4096 -> 65536 (hard 64k standing order!)
        code_ok, res, _ = self._req(
            "POST",
            "/api/studio/adapter/reconfigure",
            {"adapter_type": "llama_cpp", "base_url": "http://127.0.0.1:18095", "default_model": "Qwen4-35B-A3B", "max_tokens": 4096},
            human=True,
        )
        self.assertEqual(code_ok, 200)
        self.assertTrue(res["ok"])
        self.assertEqual(res["adapter"], "llama_cpp")
        self.assertEqual(res["max_tokens"], 65536)
        self.assertTrue(res["clamped_to_64k_floor"])

        # Human-press-only HF install proposal route
        code_prop, prop, _ = self._req(
            "POST",
            "/api/studio/hardware/install_proposal",
            {"tier_id": "consumer_12g"},
            human=True,
        )
        self.assertEqual(code_prop, 200)
        self.assertTrue(prop["proposal_only"])
        self.assertFalse(prop["executed"])
        self.assertGreaterEqual(prop["min_output_tokens"], 65536)


if __name__ == "__main__":
    unittest.main()

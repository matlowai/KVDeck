"""Regression tests for the Dec 15 KVLink core & agentic audit fixes."""
import threading
import time
import unittest
from pathlib import Path
import tempfile

from kvlink.os_core.agent_loop import AgentLoop, _clip_head_tail
from kvlink.os_core.backend_bridge import BackendBridge
from kvlink.os_core.compactor import KVCompactor
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter, _sanitize_brick_body_text


class _DummyHeliosAdapter:
    name = "helios"
    supports_kv_bricks = True

    def capabilities(self):
        return {"shared_vram_fork": True, "native_kv_bricks": True, "kvlink_compose_mode": True}

    def health(self):
        return {"live": True, "model_id": "WARMIND-Qwen4-35B-A3B-DUO"}


class TestAuditSandbagFixes(unittest.TestCase):
    def test_agent_loop_tool_schemas_and_clip_head_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt = KVOSRuntime(Path(td), _DummyHeliosAdapter())
            self.addCleanup(rt.close)
            loop = AgentLoop(rt)
            default_tools = {t["name"]: t for t in loop.list_tools()}
            self.assertEqual(set(default_tools.keys()), {"read", "write", "edit", "bash"})
            tools = {t["name"]: t for t in loop.list_tools(expose_kv_tools=True)}
            for name in ("read", "write", "edit", "bash", "mem.search", "ast.mount", "kv.yoink", "kv.reload", "kv.update_memory", "kv.commit_turn"):
                self.assertIn("parameters", tools[name])
                self.assertTrue(tools[name]["parameters"]["properties"])
            prompt = loop.format_tool_schema_prompt()
            self.assertIn("read(path*: string", prompt)
            self.assertIn("edit(path*: string, old_text*: string, new_text*: string", prompt)

        long_out = "HEAD_MARKER\n" + ("x" * 10000) + "\nPYTEST_FAILED_TAIL_LINE"
        clipped = _clip_head_tail(long_out)
        self.assertIn("HEAD_MARKER", clipped)
        self.assertIn("PYTEST_FAILED_TAIL_LINE", clipped)
        self.assertLess(len(clipped), 5000)

    def test_compactor_ingests_upsert_and_resolve_kv_commit(self) -> None:
        comp = KVCompactor()
        cleaned, diff = comp.ingest_assistant_output(
            'Done. <kv_commit>{"upsert": [{"key": "bug", "value": "off-by-one in parser"}], "resolve": []}</kv_commit>'
        )
        self.assertEqual(cleaned.strip(), "Done.")
        self.assertIsNotNone(diff)
        md = comp.render_w0_markdown()
        self.assertIn("bug: off-by-one in parser", md)

    def test_helios_adapter_opt_in_entropy_logprobs(self) -> None:
        adapter = HeliosAdapter(base_url="http://127.0.0.1:18091")
        p_default = adapter.build_completion_payload("m", [{"role": "user", "content": "hi"}])
        self.assertFalse(p_default["monitor_entropy"])
        self.assertNotIn("logprobs", p_default)
        self.assertNotIn("top_logprobs", p_default)

        p_on = adapter.build_completion_payload("m", [{"role": "user", "content": "hi"}], monitor_entropy=True)
        self.assertTrue(p_on["monitor_entropy"])
        self.assertTrue(p_on["logprobs"])
        self.assertEqual(p_on["top_logprobs"], 20)

    def test_backend_bridge_honors_c8_max_parallel_cap(self) -> None:
        bridge = BackendBridge(_DummyHeliosAdapter(), max_parallel_cap=8)
        self.assertEqual(bridge.max_parallel_lanes(), 8)

    def test_reader_plan_extract_does_not_serialize_http_calls(self) -> None:
        adapter = HeliosAdapter(base_url="http://127.0.0.1:18091")
        barrier = threading.Barrier(2, timeout=3.0)
        counter = [0]

        def fake_extract(**kwargs):
            barrier.wait()
            counter[0] += 1
            return {"helios_brick_id": f"h-{kwargs['brick_id']}", "tokens": 10, "pages": 1}

        adapter.extract_brick = fake_extract  # type: ignore[method-assign]
        p1 = adapter.begin_plan()
        p2 = adapter.begin_plan()
        errs: list[Exception] = []

        def run(plan, bid):
            try:
                plan.extract(brick_id=bid)
            except Exception as e:
                errs.append(e)

        t1 = threading.Thread(target=run, args=(p1, "a"))
        t2 = threading.Thread(target=run, args=(p2, "b"))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertEqual(errs, [])
        self.assertEqual(counter[0], 2)
        self.assertIn("h-a", p1.handles)
        self.assertIn("h-b", p2.handles)

    def test_centralized_runtime_config_registry_and_flare_cli(self) -> None:
        from kvlink.studio.config_registry import (
            CONFIG_PRESETS,
            RuntimeConfigStore,
            build_flare_cli_args,
        )
        from kvlink.studio.kernel import StudioKernel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = RuntimeConfigStore(root / "cfg.json")
            self.assertEqual(store.get("default_max_tokens"), 262144)
            self.assertEqual(store.get("mtp_draft_tokens"), 7)
            self.assertEqual(store.get("embedding_table_storage"), "ram")

            # Rejects < 64k output floor and unknown keys
            with self.assertRaises(ValueError):
                store.update({"default_max_tokens": 32768})
            with self.assertRaises(ValueError):
                store.update({"not_a_real_key": 1})

            # Persists & distinguishes live vs restart-required keys
            upd = store.update({"dws_enabled": True, "embedding_table_storage": "disk"})
            self.assertIn("dws_enabled", upd["applied_live"])
            self.assertIn("embedding_table_storage", upd["requires_restart"])
            reloaded = RuntimeConfigStore(root / "cfg.json")
            self.assertTrue(reloaded.get("dws_enabled"))
            self.assertEqual(reloaded.get("embedding_table_storage"), "disk")

            # Preset application & Flare CLI argv builder
            self.assertIn("blackforge_flare_c8_fast", CONFIG_PRESETS)
            reloaded.apply_preset("blackforge_flare_c8_fast")
            argv = build_flare_cli_args(
                reloaded.values(),
                bin_path="/bin/flare",
                model_path="/models/qwen4",
                trust_store="/trust.toml",
                publisher_keys="/pub.json",
                lora_peft="/lora",
            )
            self.assertIn("--mtp-draft-tokens", argv)
            self.assertEqual(argv[argv.index("--mtp-draft-tokens") + 1], "7")
            self.assertEqual(argv[argv.index("--embedding-table-storage") + 1], "ram")
            self.assertEqual(argv[argv.index("--max-concurrency") + 1], "8")
            self.assertIn("--memory-limit=84G", argv)

            # StudioKernel live wiring
            kernel = StudioKernel(root, state_dir=root / "state")
            snap = kernel.get_studio_config()
            self.assertTrue(snap["ok"])
            self.assertEqual(snap["values"]["default_max_tokens"], 262144)
            kres = kernel.update_studio_config({"default_max_tokens": 131072, "dws_enabled": True})
            self.assertTrue(kres["ok"])
            self.assertEqual(kernel.default_max_tokens, 131072)
            pres = kernel.apply_studio_config_preset("blackforge_flare_c8_fast")
            self.assertTrue(pres["ok"])
            self.assertEqual(kernel.default_max_tokens, 262144)

    def test_extract_brick_sanitizes_special_tokens_in_body_only(self) -> None:
        adapter = HeliosAdapter(base_url="http://127.0.0.1:18091")
        posted: list[tuple[str, dict]] = []

        def fake_post(path, payload, timeout=180):
            posted.append((path, dict(payload)))
            return 200, {"n_tokens": 128, "n_pages": 2, "extract_ms": 1.5}

        adapter._post = fake_post  # type: ignore[method-assign]

        raw_code = (
            'VISION_TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]\n'
            'CHAT_TOKENS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]\n'
            'FIM_TOKENS = ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]\n'
            'BOX_TOKENS = ["<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>"]\n'
            'CUSTOM = "<|reserved_special_token_42|>"\n'
        )
        system_prompt = "You are a coding assistant. Never emit raw <|im_end|>."
        adapter.extract_brick("tok_file", raw_code, system_prompt, model_id="qwen4")

        self.assertEqual(len(posted), 1)
        path, payload = posted[0]
        self.assertEqual(path, "/v1/kv/extract")
        sent_body = payload["body_text"]
        for tok in (
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|object_ref_start|>",
            "<|object_ref_end|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|quad_start|>",
            "<|quad_end|>",
            "<|reserved_special_token_42|>",
        ):
            self.assertNotIn(tok, sent_body)
        self.assertIn("< |vision_start|>", sent_body)
        self.assertIn("< |image_pad|>", sent_body)
        self.assertIn("< |im_end|>", sent_body)
        # system_prompt is passed through untouched
        self.assertEqual(payload["chat_prefix_system"], system_prompt)

        # Ordinary code (including comparison/bitwise/pipe operators with spaces) is untouched
        ordinary = "def calc(a: int, b: int) -> bool:\n    return (a < b) and ((a | b) > 0) # f <| x |> g\n"
        self.assertEqual(_sanitize_brick_body_text(ordinary), ordinary)
        adapter.extract_brick("ordinary_file", ordinary, "sys", model_id="qwen4")
        self.assertEqual(posted[1][1]["body_text"], ordinary)

        # Sensor #5 Brick Structural Health Lint tracks exact neutralized counts & alignment
        lint = adapter.brick_health_lint_summary()
        self.assertEqual(lint["total_extracted"], 2)
        self.assertEqual(lint["total_neutralized_special_tokens"], 17)
        self.assertEqual(lint["bricks_page_aligned_64"], 2)


if __name__ == "__main__":
    unittest.main()

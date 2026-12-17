"""Unit & integration tests for Pi-inspired `kvlink.os_core` v2.

Covers:
  - Minimalist KV tools (`read`, `write`, `edit`, `bash` with hash-diff auto-refresh)
  - `BackendBridge` (model ID resolution, GDN/Helios `decay_blend`, strip policy, inline `brick_ids`,
    parallel lanes, hard 64k thinking floor vs non-thinking classifier ceiling, `MeanGen`/`MaxGen`/`Cutoffs`)
  - True Copy-on-Write (CoW) `SessionTree` (non-destructive edits on shared handles, 0-prefill branch
    switches, verbatim `W0` restoration, `/bookmark`, `/diff-branch`, `/gc`)
  - Veto-capable `ExtensionManager` pre-action gates (`on_before_tool`, `on_before_edit`,
    `on_before_write`, `on_before_bash`, `on_switch`)
  - Two-layer `KVCompactor` (Layer-1 lossless LRU offload + Layer-2 `W0` `<kv_commit>` ingestion)
  - CLI v2 flags (`--watch-mode`, `--vram-budget`, `--rules-dir`, `--agent-loop`)
"""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import (
    BackendBridge,
    ExtensionManager,
    GateDecision,
    KVOSRuntime,
    SessionTree,
    WorkspaceSecurityError,
)
from kvlink.os_core.cli import build_arg_parser
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, KVBackendAdapter, MIN_THINKING_MAX_TOKENS


class _MockKVAdapter:
    """In-memory mock implementing the full 13-method KVBackendAdapter Protocol for zero-GPU OS testing."""

    name = "mock_kv"
    default_model = "mock-model"

    def __init__(
        self,
        *,
        shared_vram_fork: bool = False,
        is_thinking_model: Optional[bool] = None,
        canned_replies: Optional[list[str]] = None,
    ) -> None:
        self.bricks: dict[str, dict[str, Any]] = {}
        self.offloaded: set[str] = set()
        self.evicted: set[str] = set()
        self.events: list[tuple[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self._seq = 0
        self._shared_vram_fork = shared_vram_fork
        self._canned_replies = list(canned_replies or [])
        if is_thinking_model is not None:
            self.is_thinking_model = is_thinking_model

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "ram_warm_supported": True,
            "shared_vram_fork": self._shared_vram_fork,
        }

    def health(self) -> dict[str, Any]:
        self.events.append(("health", None))
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def vram_map(self) -> dict[str, Any]:
        return {"adapter": self.name}

    def list_engine_bricks(self) -> dict[str, Any]:
        return {"supported": True, "bricks": list(self.bricks.values())}

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        del immutable
        for bid in brick_ids:
            self.offloaded.add(bid)
        self.events.append(("offload", list(brick_ids), bool(strip_state)))
        return {"ok": True, "target": target, "offloaded": list(brick_ids), "strip_state": strip_state, "elapsed_ms": 0.4}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        for bid in brick_ids:
            if bid in self.evicted or bid not in self.bricks:
                raise RuntimeError(f"Cannot reload evicted/missing brick {bid}")
            self.offloaded.discard(bid)
        self.events.append(("reload", list(brick_ids)))
        return {"ok": True, "reloaded": list(brick_ids), "elapsed_ms": 0.3}

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]:
        del brick_id, kvb3_path, primer_hash_hex, state_stripped
        return {"ok": False, "status": 501}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        return {"dpo_scale": scale}

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        del system_prompt, model_id
        self._seq += 1
        hid = f"h_{brick_id}_{self._seq}"
        toks = max(1, len(body_text.split()))
        self.bricks[hid] = {
            "helios_brick_id": hid,
            "logical_id": brick_id,
            "body": body_text,
            "primer": primer_text,
            "tokens": toks,
        }
        self.offloaded.discard(hid)
        self.evicted.discard(hid)
        self.events.append(("extract", brick_id))
        return {"helios_brick_id": hid, "tokens": toks, "extract_ms": 1.0}

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        # Simulate destructive replacement of prior handles for `brick_id`
        stale = [hid for hid, meta in self.bricks.items() if meta.get("logical_id") == brick_id]
        for hid in stale:
            self.bricks.pop(hid, None)
            self.evicted.add(hid)
        self.events.append(("patch", brick_id))
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        del compose_mode, gamma
        for bid in brick_ids:
            if bid in self.offloaded:
                raise RuntimeError(f"Attempted to mount offloaded brick {bid}")
            if bid not in self.bricks:
                raise RuntimeError(f"Attempted to mount missing/evicted brick {bid}")
        self.events.append(("mount", list(brick_ids)))
        return {
            "checkpoint_id": f"cp_{len(brick_ids)}",
            "compose_ms": 0.2,
            "total_tokens": sum(self.bricks[b]["tokens"] for b in brick_ids if b in self.bricks),
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        removed = 0
        if brick_id in self.bricks:
            self.bricks.pop(brick_id, None)
            self.offloaded.discard(brick_id)
            self.evicted.add(brick_id)
            removed = 1
        else:
            stale = [hid for hid, meta in self.bricks.items() if meta.get("logical_id") == brick_id]
            for hid in stale:
                self.bricks.pop(hid, None)
                self.offloaded.discard(hid)
                self.evicted.add(hid)
                removed += 1
        self.events.append(("evict", brick_id))
        return {"ok": True, "evicted": removed}

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
    ) -> Iterator[dict[str, Any]]:
        for bid in brick_ids or []:
            if bid in self.offloaded:
                raise RuntimeError(f"Attempted to stream offloaded brick {bid}")
            if bid not in self.bricks:
                raise RuntimeError(f"Attempted to stream missing brick {bid}")
        self.stream_calls.append({
            "model_id": model_id,
            "max_tokens": max_tokens,
            "brick_ids": list(brick_ids or []),
            "compose_mode": compose_mode,
            "checkpoint_id": checkpoint_id,
            "tail_only": tail_only,
            "messages": list(messages or []),
        })
        self.events.append(("stream", list(brick_ids or [])))
        yield {"type": "ttft", "ttft_ms": 1.2}
        if self._canned_replies:
            reply = self._canned_replies.pop(0)
        else:
            reply = f"Seen {len(brick_ids or [])} bricks for: {(messages or [{}])[-1].get('content', '')[:32]}"
        yield {"type": "content", "delta": reply}
        yield {
            "type": "done",
            "ttft_ms": 1.2,
            "completion_tokens": max(1, len(reply.split())),
            "finish_reason": "stop",
            "cutoff": False,
        }


class _FakeHeliosAdapter(_MockKVAdapter):
    name = "helios"

    def __init__(self) -> None:
        super().__init__(shared_vram_fork=True)
        self.default_model = ""
        self._last_model_id = "unknown"
        self.health_calls = 0

    def health(self) -> dict[str, Any]:
        self.health_calls += 1
        self._last_model_id = "Qwen4-35B-A3B-FP8"
        return {"live": True, "adapter": self.name, "model_id": self._last_model_id}


@dataclass
class _FakeArchCaps:
    default_compose_mode: str = "decay_blend"
    state_strategy: str = "gdn_recurrent"


class _FakePyTorchAdapter(_MockKVAdapter):
    name = "transformers_pytorch"
    default_model = "olmicro-2.7b"

    def __init__(self, *, is_thinking_model: bool = False) -> None:
        super().__init__(shared_vram_fork=True, is_thinking_model=is_thinking_model)
        self.arch_capabilities = _FakeArchCaps(default_compose_mode="decay_blend", state_strategy="gdn_recurrent")
        self.arch_adapter = object()
        self._model = object()


class _CheckpointOnlyAdapter(_MockKVAdapter):
    name = "openai_fallback"
    default_model = "fallback-model"

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        self.stream_calls.append({
            "model_id": model_id,
            "checkpoint_id": checkpoint_id,
            "max_tokens": max_tokens,
            "tail_only": tail_only,
        })
        yield {"type": "content", "delta": f"ckpt={checkpoint_id}"}
        yield {"type": "done", "completion_tokens": 4, "finish_reason": "stop", "cutoff": False}


class TestKVOSCore(unittest.TestCase):
    def test_minimalist_tools_kv_hot_patch_and_secret_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.py").write_text("TOKEN_BUDGET = 32768\n", encoding="utf-8")
            (root / "alpha.py").write_text("PORT = 2350\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=nope\n", encoding="utf-8")

            adapter = _MockKVAdapter()
            self.assertIsInstance(adapter, KVBackendAdapter)
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)

            # Secret & traversal guardrails fail closed
            with self.assertRaises(WorkspaceSecurityError):
                rt.tools.read(".env")
            with self.assertRaises(WorkspaceSecurityError):
                rt.tools.read("../outside.txt")

            # read() mounts KV brick directly behind immutable T0
            r1 = rt.tools.read("alpha.py")
            r2 = rt.tools.read("config.py", start_line=1, end_line=1)
            self.assertTrue(r1["mounted_to_kv"])
            self.assertIn("1: TOKEN_BUDGET = 32768", r2["snippet"])
            self.assertEqual(rt.kv_manifest()["mounted_bricks"], ["alpha.py", "config.py"])

            # edit() patches disk AND hot-patches ONLY config.py (0 cascade on alpha.py or T0!)
            adapter.events.clear()
            ed = rt.tools.edit("config.py", "32768", "98304")
            self.assertTrue(ed["kv_patched"])
            self.assertIn("98304", (root / "config.py").read_text(encoding="utf-8"))
            patched_ids = [ev[1] for ev in adapter.events if ev[0] == "patch"]
            self.assertEqual(patched_ids, ["config.py"])
            self.assertNotIn(("extract", "alpha.py"), adapter.events)

            # bash() runs cleanly inside workspace
            b_res = rt.tools.bash("printf 'kv-os-ok'")
            self.assertTrue(b_res["ok"])
            self.assertEqual(b_res["stdout"], "kv-os-ok")

    def test_session_tree_fork_switch_reconciles_live_kv_memory_and_persists_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.py").write_text("A = 1\n", encoding="utf-8")
            (root / "b.py").write_text("B = 2\n", encoding="utf-8")
            (root / "c.py").write_text("C = 3\n", encoding="utf-8")

            adapter = _MockKVAdapter()
            sess_file = root / ".kv_os" / "session.jsonl"
            rt = KVOSRuntime(root, adapter, session_path=sess_file)
            self.addCleanup(rt.close)

            # Branch 1: mount a.py + b.py, run turn
            rt.tools.read("a.py")
            rt.tools.read("b.py")
            evs_1 = list(rt.run_turn("Inspect a and b"))
            n_branch1 = evs_1[-1]["node_id"]

            # Fork from Branch 1 -> Branch 2: yoink b.py to RAM, mount c.py, run turn
            fork_node = rt.fork_session(n_branch1, label="try-c-instead")
            rt.yoink_brick("b.py", keep_in_ram=True)
            rt.tools.read("c.py")
            evs_2 = list(rt.run_turn("Inspect a and c"))
            n_branch2 = evs_2[-1]["node_id"]
            self.assertEqual(rt.kv_manifest()["mounted_bricks"], ["a.py", "c.py"])
            self.assertEqual(rt.kv_manifest()["ram_warm_bricks"], ["b.py"])

            # Switch back to Branch 1 -> c.py offloads to RAM, b.py DMA-reloads from RAM (0 re-extract!)
            adapter.events.clear()
            sw = rt.switch_session(n_branch1)
            self.assertTrue(sw["ok"])
            self.assertEqual(sw["mounted_bricks"], ["a.py", "b.py"])
            self.assertEqual(sw["offloaded_count"], 1)
            self.assertEqual(sw["reloaded_count"], 1)
            self.assertEqual(sw["re_extracted"], [])

            # Tree rendering & JSONL reload persistence
            tree_txt = rt.handle_slash_command("/tree")["output"]
            self.assertIn(fork_node.node_id, tree_txt)
            self.assertIn(n_branch2, tree_txt)
            self.assertIn("[*]", tree_txt)

            reloaded_tree = SessionTree(sess_file)
            self.assertEqual(reloaded_tree.head_id, n_branch1)
            self.assertIn(n_branch2, reloaded_tree.nodes)

    def test_hot_reload_extensions_hooks_tools_and_slash_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "file1.py").write_text("X = 42\n", encoding="utf-8")
            ext_dir = root / ".kv_os" / "extensions"
            ext_dir.mkdir(parents=True, exist_ok=True)
            ext_file = ext_dir / "audit_hook.py"
            ext_file.write_text(
                "MOUNTED = []\n"
                "def register(api):\n"
                "    api.on('on_brick_mount', lambda ev: MOUNTED.append(ev['path']))\n"
                "    api.register_command('ping', 'Ping v1', lambda arg: f'pong-v1:{arg}')\n"
                "    api.register_tool('custom_count', 'Count mounts', lambda: len(MOUNTED))\n",
                encoding="utf-8",
            )

            rt = KVOSRuntime(root, _MockKVAdapter())
            self.addCleanup(rt.close)
            self.assertIn("ping", rt.extensions.commands)
            self.assertEqual(rt.handle_slash_command("/ping hi")["output"], "pong-v1:hi")

            rt.tools.read("file1.py")
            self.assertEqual(rt.extensions.tools["custom_count"].handler(), 1)

            # Live self-modification + /reload (Pi workflow!)
            ext_file.write_text(
                "def register(api):\n"
                "    api.register_command('ping', 'Ping v2', lambda arg: f'pong-v2:{arg}')\n",
                encoding="utf-8",
            )
            rel = rt.handle_slash_command("/reload")
            self.assertTrue(rel["ok"])
            self.assertEqual(rt.handle_slash_command("/ping hi")["output"], "pong-v2:hi")

    def test_backend_bridge_model_resolution_compose_strip_lanes_and_64k_floor(self) -> None:
        helios = _FakeHeliosAdapter()
        h_bridge = BackendBridge(helios)
        # Lazy health() probe runs ONCE when _last_model_id == "unknown"
        self.assertEqual(h_bridge.resolve_model_id(), "Qwen4-35B-A3B-FP8")
        self.assertEqual(h_bridge.resolve_model_id(), "Qwen4-35B-A3B-FP8")
        self.assertEqual(helios.health_calls, 1)
        # Helios/GDN defaults to decay_blend, allows 4 HTTP parallel lanes, inline brick_ids True
        self.assertEqual(h_bridge.select_compose_mode(), "decay_blend")
        self.assertEqual(h_bridge.max_parallel_lanes(), 4)
        self.assertTrue(h_bridge.supports_inline_brick_ids())
        # Offload strip policy: False on tail / sole-tail, True on non-final
        self.assertFalse(h_bridge.should_strip_on_offload(is_tail=True))
        self.assertFalse(h_bridge.should_strip_on_offload(is_sole_tail=True))
        self.assertTrue(h_bridge.should_strip_on_offload(is_tail=False))
        # Thinking model strictly enforces >= 65536 even for classifier calls!
        self.assertEqual(h_bridge.normalize_max_tokens(requested=2048), MIN_THINKING_MAX_TOKENS)
        self.assertEqual(h_bridge.normalize_max_tokens(requested=256, is_classifier=True), MIN_THINKING_MAX_TOKENS)
        self.assertEqual(h_bridge.normalize_max_tokens(requested=131072), 131072)

        # In-process PyTorch non-thinking classifier: 1 sequential lane, reads arch_capabilities, allows concise 256
        pt = _FakePyTorchAdapter(is_thinking_model=False)
        pt_bridge = BackendBridge(pt)
        self.assertEqual(pt_bridge.resolve_model_id(), "olmicro-2.7b")
        self.assertEqual(pt_bridge.select_compose_mode(), "decay_blend")
        self.assertEqual(pt_bridge.max_parallel_lanes(), 1)
        self.assertEqual(pt_bridge.normalize_max_tokens(requested=256, is_classifier=True), 256)

        # Checkpoint-only fallback adapter does NOT support inline brick_ids and uses mount_bus
        ckpt_only = _CheckpointOnlyAdapter()
        c_bridge = BackendBridge(ckpt_only)
        self.assertFalse(c_bridge.supports_inline_brick_ids())
        self.assertEqual(c_bridge.max_parallel_lanes(), 1)
        h1 = ckpt_only.extract_brick("t0", "anchor", "sys")["helios_brick_id"]
        list(c_bridge.stream_completion(messages=[{"role": "user", "content": "hi"}], brick_ids=[h1]))
        self.assertTrue(any(ev[0] == "mount" for ev in ckpt_only.events))
        self.assertEqual(ckpt_only.stream_calls[0]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
        telem = c_bridge.telemetry()
        self.assertEqual(telem["runs"], 1)
        self.assertEqual(telem["MeanGen"], 4.0)
        self.assertEqual(telem["MaxGen"], 4)
        self.assertEqual(telem["Cutoffs"], 0)

    def test_cow_session_tree_edit_preserves_shared_handle_restores_w0_bookmark_diff_and_gc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("VALUE = 100\n", encoding="utf-8")
            (root / "helper.py").write_text("HELPER = True\n", encoding="utf-8")

            adapter = _MockKVAdapter(
                canned_replies=[
                    'Branch A answer <kv_commit>{"turn_summary": "Verified v100", "keep_facts": ["VALUE is 100"]}</kv_commit>',
                    'Branch B answer <kv_commit>{"turn_summary": "Updated to v200", "keep_facts": ["VALUE is 200"]}</kv_commit>',
                ]
            )
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)

            # Inline brick_ids avoids synthetic /v1/kv/mount churn on read()
            rt.tools.read("app.py")
            rt.tools.read("helper.py")
            self.assertFalse(any(ev[0] == "mount" for ev in adapter.events))

            # Turn 1 on Branch A -> captures handles + content_shas + W0 snapshot
            evs_a = list(rt.run_turn("Inspect app v100"))
            node_a = evs_a[-1]["node_id"]
            h_app_v1 = rt.kv_manifest()["handles"]["app.py"]
            self.assertIn("VALUE is 100", rt.compactor.render_w0_markdown())
            bm_res = rt.handle_slash_command("/bookmark baseline")
            self.assertTrue(bm_res["ok"])

            # Fork Branch B and edit app.py -> True CoW MUST NOT destroy h_app_v1!
            rt.fork_session(node_a, label="branch-b")
            adapter.events.clear()
            ed = rt.tools.edit("app.py", "100", "200")
            self.assertTrue(ed["ok"])
            self.assertTrue(ed["kv"]["cow_preserved"])
            self.assertEqual(ed["kv"]["preserved_handle"], h_app_v1)
            self.assertIn(h_app_v1, adapter.bricks)
            self.assertIn(h_app_v1, adapter.offloaded)
            self.assertFalse(any(ev[0] == "patch" for ev in adapter.events))
            h_app_v2 = rt.kv_manifest()["handles"]["app.py"]
            self.assertNotEqual(h_app_v1, h_app_v2)

            evs_b = list(rt.run_turn("Inspect app v200"))
            node_b = evs_b[-1]["node_id"]
            self.assertIn("VALUE is 200", rt.compactor.render_w0_markdown())

            # /diff-branch shows diverged CoW handles for app.py and W0 revision delta
            diff = rt.handle_slash_command(f"/diff-branch baseline {node_b}")
            self.assertTrue(diff["ok"])
            self.assertEqual(len(diff["diverged_handles"]), 1)
            self.assertEqual(diff["diverged_handles"][0]["path"], "app.py")
            self.assertEqual(diff["diverged_handles"][0]["handle_a"], h_app_v1)
            self.assertEqual(diff["diverged_handles"][0]["handle_b"], h_app_v2)

            # Switch back to bookmark `baseline` -> DMA-reloads h_app_v1 at 0 prefill & restores W0 verbatim!
            adapter.events.clear()
            sw_a = rt.handle_slash_command("/switch baseline")
            self.assertTrue(sw_a["ok"])
            self.assertEqual(sw_a["re_extracted"], [])
            self.assertEqual(sw_a["reloaded_count"], 1)
            self.assertEqual(rt.kv_manifest()["handles"]["app.py"], h_app_v1)
            w0_after_a = rt.compactor.render_w0_markdown()
            self.assertIn("VALUE is 100", w0_after_a)
            self.assertNotIn("VALUE is 200", w0_after_a)

            # Switch forward to Branch B -> DMA-reloads h_app_v2 at 0 prefill & restores W0 verbatim!
            sw_b = rt.switch_session(node_b)
            self.assertEqual(sw_b["re_extracted"], [])
            self.assertEqual(rt.kv_manifest()["handles"]["app.py"], h_app_v2)
            self.assertIn("VALUE is 200", rt.compactor.render_w0_markdown())

            # Create an unreferenced scratch file brick, yoink it to RAM without committing a node, then run /gc
            (root / "scratch.py").write_text("TMP = 1\n", encoding="utf-8")
            rt.tools.read("scratch.py")
            h_scratch = rt.kv_manifest()["handles"]["scratch.py"]
            rt.yoink_brick("scratch.py", keep_in_ram=True)
            gc_res = rt.handle_slash_command("/gc")
            self.assertTrue(gc_res["ok"])
            self.assertIn(h_scratch, gc_res["evicted_handles"])
            # Referenced branch handles MUST survive /gc untouched!
            self.assertIn(h_app_v1, adapter.bricks)
            self.assertIn(h_app_v2, adapter.bricks)

    def test_bash_auto_refreshes_mutated_tracked_files_and_handles_deletes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mod.py").write_text("X = 1\n", encoding="utf-8")
            (root / "temp.py").write_text("Y = 2\n", encoding="utf-8")

            adapter = _MockKVAdapter()
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)
            rt.tools.read("mod.py")
            rt.tools.read("temp.py")
            old_h = rt.kv_manifest()["handles"]["mod.py"]

            # Mutate mod.py and delete temp.py via bash()
            res = rt.tools.bash("printf 'X = 999\\n' > mod.py && rm temp.py")
            self.assertTrue(res["ok"])
            self.assertEqual(res["refreshed_files"], ["mod.py"])
            self.assertEqual(res["deleted_files"], ["temp.py"])
            self.assertNotEqual(rt.kv_manifest()["handles"]["mod.py"], old_h)
            self.assertNotIn("temp.py", rt.kv_manifest()["mounted_bricks"])

    def test_extension_pre_action_gates_and_layer1_lru_auto_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "target.py").write_text("SAFE = True\n", encoding="utf-8")
            (root / "big1.py").write_text(("alpha " * 300) + "\n", encoding="utf-8")
            (root / "big2.py").write_text(("beta " * 300) + "\n", encoding="utf-8")
            (root / "big3.py").write_text(("gamma " * 300) + "\n", encoding="utf-8")

            ext_dir = root / ".kv_os" / "extensions"
            ext_dir.mkdir(parents=True, exist_ok=True)
            (ext_dir / "gate_ext.py").write_text(
                "def register(api):\n"
                "    def block_danger(ev):\n"
                "        if 'FORBIDDEN' in ev.get('new_text', '') or 'rm -rf' in ev.get('command', ''):\n"
                "            return {'allowed': False, 'action': 'veto', 'reason': 'Blocked by gate_ext'}\n"
                "    api.on('on_before_edit', block_danger)\n"
                "    api.on('on_before_bash', block_danger)\n",
                encoding="utf-8",
            )

            rt = KVOSRuntime(root, _MockKVAdapter(), vram_token_budget=650)
            self.addCleanup(rt.close)

            # Veto edit before touching disk
            vetoed_ed = rt.tools.edit("target.py", "SAFE = True", "FORBIDDEN = True")
            self.assertFalse(vetoed_ed["ok"])
            self.assertTrue(vetoed_ed["vetoed"])
            self.assertEqual((root / "target.py").read_text(encoding="utf-8"), "SAFE = True\n")

            # Veto bash before executing
            vetoed_sh = rt.tools.bash("rm -rf /tmp/fake_should_never_run")
            self.assertFalse(vetoed_sh["ok"])
            self.assertTrue(vetoed_sh["vetoed"])

            # Layer-1 LRU auto-compact offloads coldest non-pinned brick(s) to RAM_WARM
            rt.tools.read("big1.py")
            rt.tools.read("big2.py")
            rt.tools.read("big3.py")
            comp = rt.handle_slash_command("/compact-auto")
            self.assertTrue(comp["ok"])
            self.assertTrue(comp["triggered"])
            self.assertIn("big1.py", comp["offloaded"])
            self.assertIn("big1.py", rt.kv_manifest()["ram_warm_bricks"])
            self.assertNotIn("big1.py", rt.kv_manifest()["mounted_bricks"])

            # CLI parser includes v2 options
            parsed = build_arg_parser().parse_args([
                "--watch-mode", "enforce",
                "--vram-budget", "32768",
                "--rules-dir", "custom_rules",
                "--agent-loop",
            ])
            self.assertEqual(parsed.watch_mode, "enforce")
            self.assertEqual(parsed.vram_budget, 32768)
            self.assertEqual(parsed.rules_dir, "custom_rules")
            self.assertTrue(parsed.agent_loop)


if __name__ == "__main__":
    unittest.main()

"""Comprehensive CPU unit tests for Pi-Killer Runtime Unification (`kvlink.os_core` <-> `kvlink.studio`).

Verifies all 7 closed interface gaps with zero GPU and zero network access:
  1. Typed `BackendCapability` / `BackendTier` (`TEXT_API` | `HYBRID` | `KV_NATIVE`) + `262,144` default / `65,536` floor
  2. Two-Plane prefix-cache stability (mutating a workspace file NEVER mutates `t0` prefix SHA!) + Anthropic `cache_control`
  3. Unified 3-regime `select_compose_mode()` across `K=1..16` (auto_router, BackendBridge, HeliosAdapter parity)
  4. AST-CoW & 3-hash behavioral digest inside `KVOSRuntime.patch_file_text()` (`COSMETIC_SILENT` 0-GPU skip vs
     `SIGNATURE_BREAKING` Law #15 declarative AST-signature notice + cascading tombstones on `L3_events`)
  5. `.kvcore/` (`01_soul/`, `02_episodic/`, `03_world_mounts/`, `04_reflex/`) checkpoint/rewind, Obstruction->Pivot scars,
     and `/soul` hot-swap preserving 100% of `02_episodic/` & `03_world_mounts/`
  6. `75%` `ContextLifecycleManager` watchdog trigger inside `KVOSRuntime` and `AgentLoop` (`Δ_goodies`)
  7. `consult_oracle` surgical ~10k-token dossier + optional named templates (`prove_or_refute`, `hypothesis_drop`, `adversarial_cheater`)
  8. Minimalist 4-tool foreground (+ optional `consult_oracle`), native JSON `tool_calls`, `<patch>` fallback & `R4` repair
  9. CLI defaults (`--agent-loop` ON by default, `--tier`, `--soul`, `--core`, `--oracle-model`) and slash commands
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import (
    ORACLE_PROMPT_TEMPLATES,
    AgentLoop,
    BackendBridge,
    BackendCapability,
    BackendTier,
    HybridOracleAdapter,
    KVOSRuntime,
    TwoPlanePromptBuilder,
    build_oracle_dossier,
    build_oracle_prompt_template,
    consult_oracle,
    parse_patch_blocks,
    select_compose_mode as bridge_select_compose_mode,
)
from kvlink.os_core.cli import build_arg_parser
from kvlink.studio import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    HeliosAdapter,
    HippocampalIndex,
    OpenAIFallbackAdapter,
    WorkspaceCoWTracker,
    select_compose_mode as router_select_compose_mode,
)


class _MockKVNativeAdapter:
    """In-memory Ring 3 KV_NATIVE mock tracking every extract/patch/stream call."""

    name = "helios"
    default_model = "Qwen4-35B-A3B-FP8"

    def __init__(self, *, canned_events: Optional[list[list[dict[str, Any]]]] = None) -> None:
        self.bricks: dict[str, dict[str, Any]] = {}
        self.offloaded: set[str] = set()
        self.events: list[tuple[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self._seq = 0
        self._canned_events = list(canned_events or [])

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "tier": BackendTier.KV_NATIVE.value,
            "native_kv_bricks": True,
            "shared_vram_fork": True,
            "supports_kv_offload": True,
            "ram_warm_supported": True,
            "supports_cuda_gdn_ortho": True,
            "supports_inline_brick_ids": True,
        }

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def vram_map(self) -> dict[str, Any]:
        return {"adapter": self.name}

    def list_engine_bricks(self) -> dict[str, Any]:
        return {"supported": True, "bricks": list(self.bricks.values())}

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        del target, immutable
        for bid in brick_ids:
            self.offloaded.add(bid)
        self.events.append(("offload", list(brick_ids), strip_state))
        return {"ok": True, "offloaded": list(brick_ids)}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        for bid in brick_ids:
            self.offloaded.discard(bid)
        self.events.append(("reload", list(brick_ids)))
        return {"ok": True, "reloaded": list(brick_ids)}

    def register_kvb3(self, brick_id: str, kvb3_path: str, *, primer_hash_hex: str = "", state_stripped: bool = True) -> dict[str, Any]:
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
        del system_prompt, primer_text, model_id
        self._seq += 1
        hid = f"h_{brick_id}_{self._seq}"
        toks = max(16, len(body_text) // 4)
        self.bricks[hid] = {"helios_brick_id": hid, "logical_id": brick_id, "body": body_text, "tokens": toks}
        self.events.append(("extract", brick_id))
        return {"helios_brick_id": hid, "tokens": toks}

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        self.events.append(("patch", brick_id))
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        del gamma
        self.events.append(("mount", list(brick_ids), compose_mode))
        return {"checkpoint_id": f"cp_{len(brick_ids)}", "compose_mode": compose_mode}

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        self.bricks.pop(brick_id, None)
        self.events.append(("evict", brick_id))
        return {"ok": True}

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        self.stream_calls.append({
            "model_id": model_id,
            "messages": list(messages or []),
            "checkpoint_id": checkpoint_id,
            "tail_only": tail_only,
            "max_tokens": max_tokens,
            "brick_ids": list(brick_ids or []),
            "compose_mode": compose_mode,
            "tools": list(tools or []),
        })
        if self._canned_events:
            evs = self._canned_events.pop(0)
            for ev in evs:
                yield ev
            return
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "completion_tokens": 3, "finish_reason": "stop", "cutoff": False}


class _MockTextAPIAdapter:
    """In-memory Ring 1 TEXT_API mock (zero KV endpoints; fails loudly if any KV method is touched!)."""

    name = "openai_fallback"
    default_model = "claude-sonnet-4-6"

    def __init__(
        self,
        *,
        provider: str = "anthropic",
        canned_events: Optional[list[list[dict[str, Any]]]] = None,
    ) -> None:
        self.provider = provider
        self.stream_calls: list[dict[str, Any]] = []
        self._canned_events = list(canned_events or [])

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "tier": BackendTier.TEXT_API.value,
            "provider": self.provider,
            "native_kv_bricks": False,
            "supports_prefix_cache_control": True,
            "supports_native_tool_calls": True,
            "is_thinking_model": True,
        }

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def extract_brick(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("TEXT_API adapter must NEVER call extract_brick()!")

    def patch_brick(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("TEXT_API adapter must NEVER call patch_brick()!")

    def mount_bus(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("TEXT_API adapter must NEVER call mount_bus()!")

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        self.stream_calls.append({
            "model_id": model_id,
            "messages": list(messages or []),
            "tail_only": tail_only,
            "max_tokens": max_tokens,
            "tools": list(tools or []),
        })
        if self._canned_events:
            evs = self._canned_events.pop(0)
            for ev in evs:
                yield ev
            return
        yield {"type": "content", "delta": "cloud-answer"}
        yield {"type": "done", "completion_tokens": 5, "finish_reason": "stop", "cutoff": False}


class TestPiKillerUnification(unittest.TestCase):
    def test_three_backend_tiers_capabilities_and_256k_defaults(self) -> None:
        # Ring 1: TEXT_API
        text_api = OpenAIFallbackAdapter(base_url="https://api.anthropic.com", default_model="claude-opus", provider="anthropic")
        cap_r1 = BackendBridge(text_api).capability()
        self.assertIsInstance(cap_r1, BackendCapability)
        self.assertEqual(cap_r1.tier, BackendTier.TEXT_API)
        self.assertFalse(cap_r1.native_kv_bricks)
        self.assertTrue(cap_r1.supports_prefix_cache_control)
        self.assertEqual(cap_r1.default_max_tokens, DEFAULT_THINKING_MAX_TOKENS)
        self.assertEqual(cap_r1.min_max_tokens, MIN_THINKING_MAX_TOKENS)
        self.assertEqual(BackendBridge(text_api).normalize_max_tokens(requested=None), 262_144)
        self.assertEqual(BackendBridge(text_api).normalize_max_tokens(requested=4096), 65_536)

        # Ring 3: KV_NATIVE
        helios = HeliosAdapter(base_url="http://127.0.0.1:18091")
        cap_r3 = BackendBridge(helios).capability()
        self.assertEqual(cap_r3.tier, BackendTier.KV_NATIVE)
        self.assertTrue(cap_r3.native_kv_bricks)
        self.assertTrue(cap_r3.supports_cuda_gdn_ortho)
        self.assertFalse(cap_r3.supports_oracle_escalation)
        self.assertEqual(cap_r3.default_max_tokens, 262_144)

        # Ring 2: HYBRID (Local Flare KV Body + Cloud Oracle)
        hybrid = HybridOracleAdapter(helios, text_api)
        cap_r2 = BackendBridge(hybrid).capability()
        self.assertEqual(cap_r2.tier, BackendTier.HYBRID)
        self.assertTrue(cap_r2.native_kv_bricks)
        self.assertTrue(cap_r2.supports_oracle_escalation)
        self.assertTrue(cap_r2.supports_prefix_cache_control)

    def test_unified_three_regime_select_compose_mode_across_k1_to_k16(self) -> None:
        helios = HeliosAdapter(base_url="http://127.0.0.1:18091")
        text_api = OpenAIFallbackAdapter(base_url="https://api.openai.com")

        for k in range(1, 17):
            expected = "naive_last" if k <= 2 else ("decay_blend" if k <= 7 else "jepa_gdn_ortho_sym_norm")
            self.assertEqual(router_select_compose_mode(k), expected, f"auto_router failed at K={k}")
            self.assertEqual(bridge_select_compose_mode(helios, k_bricks=k), expected, f"BackendBridge failed at K={k}")
            payload = helios.build_completion_payload(
                model_id="qwen4",
                messages=[{"role": "user", "content": "hi"}],
                brick_ids=[f"b{i}" for i in range(k)],
            )
            self.assertEqual(payload["kvlink_compose_mode"], expected, f"HeliosAdapter payload failed at K={k}")

        # TEXT_API returns "none"
        self.assertEqual(bridge_select_compose_mode(text_api, k_bricks=8), "none")
        # Explicit override wins
        self.assertEqual(router_select_compose_mode(10, requested="decay_blend"), "decay_blend")

    def test_text_api_tier_prefix_cache_stability_across_file_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "math_ops.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            adapter = _MockTextAPIAdapter(provider="anthropic")
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)
            self.assertEqual(rt.tier, BackendTier.TEXT_API)
            rt.set_l3_concept_map("# Frozen L3 Map\n- math_ops handles arithmetic\n")

            # Read file + Turn 1 (zero KV calls!)
            rt.tools.read("math_ops.py")
            list(rt.run_turn("Explain math_ops.py"))
            p1 = rt._last_two_plane_prompt
            assert p1 is not None
            self.assertEqual(p1.provider_format, "anthropic")
            # Anthropic cache_control breakpoint present on Breakpoint 1
            sys_blocks = adapter.stream_calls[0]["messages"][0]["content"]
            self.assertIsInstance(sys_blocks, list)
            self.assertEqual(sys_blocks[0]["cache_control"], {"type": "ephemeral"})
            self.assertEqual(adapter.stream_calls[0]["max_tokens"], 262_144)
            self.assertFalse(adapter.stream_calls[0]["tail_only"])
            # Mutable file symbols MUST NOT be baked into immutable t0 prefix!
            self.assertNotIn("def add(a: int, b: int)", p1.t0_prefix_text)

            # Mutate math_ops.py semantically (change signature!) -> Turn 2
            ed = rt.tools.edit("math_ops.py", "def add(a: int, b: int) -> int:", "def add(a: int, b: int, c: int = 0) -> int:")
            self.assertTrue(ed["ok"])
            self.assertEqual(ed["kv"]["classification"], "SIGNATURE_BREAKING")
            list(rt.run_turn("Update callers of add"))
            p2 = rt._last_two_plane_prompt
            assert p2 is not None

            # CRITICAL: Immutable t0 prefix SHA MUST remain byte-identical after file mutation!
            self.assertEqual(p1.t0_prefix_sha256, p2.t0_prefix_sha256)
            self.assertEqual(p1.t0_prefix_text, p2.t0_prefix_text)
            # Law #15 declarative AST-signature notice appears strictly in the volatile tail!
            self.assertIn("def add(a: int, b: int, c: int=0) -> int", p2.volatile_tail_text)
            self.assertIn("[file_changed math_ops.py", p2.volatile_tail_text)

    def test_ast_cow_cosmetic_skip_vs_signature_breaking_and_cascading_tombstones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_v1 = (
                "def compute_tax(amount: float, rate: float) -> float:\n"
                "    return amount * rate\n"
            )
            src_cosmetic = (
                "def compute_tax(amount: float, rate: float) -> float:\n"
                "    # Added comment + extra whitespace only\n\n"
                "    return amount * rate  # inline note\n"
            )
            src_sig_break = (
                "def compute_tax(amount: float, rate: float, *, round_cents: bool = True) -> float:\n"
                "    return round(amount * rate, 2) if round_cents else amount * rate\n"
            )
            (root / "billing.py").write_text(src_v1, encoding="utf-8")
            (root / "other.py").write_text("OTHER = 1\n", encoding="utf-8")

            adapter = _MockKVNativeAdapter()
            rt = KVOSRuntime(root, adapter)
            self.addCleanup(rt.close)
            rt.tools.read("billing.py")
            rt.tools.read("other.py")
            h_before = rt.kv_manifest()["handles"]["billing.py"]

            # Seed dependent causal events to test cascading tombstones
            rt.memory_core.history.append_event(
                brick_id="billing.py",
                target="billing.py",
                change_summary="Initial tax formula verified",
                event_id="ev_root_tax",
                verification_tier="observed_test",
            )
            rt.memory_core.history.append_event(
                brick_id="invoice.py",
                target="invoice.py",
                change_summary="Invoice uses 2-arg compute_tax",
                event_id="ev_dep_invoice",
                parent_event_ids=["ev_root_tax"],
                verification_tier="hypothesis",
            )

            # 1) COSMETIC_SILENT edit -> 0 GPU patch/extract calls, 0 notices, brick handle preserved!
            adapter.events.clear()
            res_cos = rt.tools.write("billing.py", src_cosmetic)
            self.assertTrue(res_cos["ok"])
            self.assertTrue(res_cos["kv"]["skipped_cosmetic"])
            self.assertEqual(res_cos["kv"]["classification"], "COSMETIC_SILENT")
            self.assertIsNone(res_cos["kv"]["notice"])
            self.assertEqual(rt.kv_manifest()["handles"]["billing.py"], h_before)
            self.assertEqual([e for e in adapter.events if e[0] in ("extract", "patch")], [])
            self.assertEqual(rt._pending_notices, [])

            # 2) SIGNATURE_BREAKING edit -> single-brick GPU refresh ONLY + Law #15 notice + cascading tombstone!
            adapter.events.clear()
            res_sig = rt.tools.write("billing.py", src_sig_break)
            self.assertTrue(res_sig["ok"])
            self.assertFalse(res_sig["kv"]["skipped_cosmetic"])
            self.assertEqual(res_sig["kv"]["classification"], "SIGNATURE_BREAKING")
            self.assertIn("def compute_tax(amount: float, rate: float, *, round_cents: bool=True) -> float", res_sig["kv"]["new_signature"])
            self.assertIn("[file_changed billing.py", res_sig["kv"]["notice"])
            # Only billing.py touched on GPU, never other.py!
            gpu_touched = [e[1] for e in adapter.events if e[0] in ("extract", "patch")]
            self.assertEqual(set(gpu_touched), {"billing.py"})
            # Cascading tombstones tainted BOTH root and transitive dependent!
            self.assertIn("ev_root_tax", res_sig["kv"]["tainted_event_ids"])
            self.assertIn("ev_dep_invoice", res_sig["kv"]["tainted_event_ids"])
            ev_map = {e.event_id: e for e in rt.memory_core.history.events if e.event_id}
            self.assertTrue(ev_map["ev_root_tax"].tainted)
            self.assertTrue(ev_map["ev_dep_invoice"].tainted)

            # Also verify WorkspaceCoWTracker surfaces CONTRACT_BEHAVIORAL directly
            idx = HippocampalIndex()
            tracker = WorkspaceCoWTracker(idx)
            tracker.seed_source("logic.py", "def check(x):\n    return x <= 10\n")
            ev_cb = tracker.process_file_edit("logic.py", "def check(x):\n    return x < 10\n")
            self.assertEqual(ev_cb.classification, "CONTRACT_BEHAVIORAL")

    def test_kvcore_layout_checkpoint_rewind_scars_and_soul_hotswap_preserves_episodic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
            rt = KVOSRuntime(root, _MockKVNativeAdapter(), soul_preset="strict_systems_engineer")
            self.addCleanup(rt.close)

            rt.tools.read("app.py")
            rt.set_l3_concept_map("# Map\n- app.py defines VERSION\n")
            rt.memory_core.history.append_event(
                brick_id="app.py",
                target="app.py",
                change_summary="Verified VERSION=1 baseline",
                do_not_revert=["Keep VERSION integer"],
                event_id="ev_v1",
                verification_tier="observed_test",
            )
            rt.record_scar(
                attempt="Used regex replace for AST",
                obstruction="Broke multiline string literals",
                pivot="Use 3-hash behavioral_digest + AST",
                witness="test_ast_cow",
                target="app.py",
            )

            ckpt1 = rt.checkpoint_core(tag="v1_baseline")
            self.assertTrue(ckpt1["ok"])
            # Verify 4-folder `.kvcore/` layout exists on disk
            core_dir = root / ".kvcore"
            self.assertTrue((core_dir / "01_soul" / "basis.json").is_file())
            self.assertTrue((core_dir / "02_episodic" / "l3_concept_map.md").is_file())
            self.assertTrue((core_dir / "02_episodic" / "l3_events.jsonl").is_file())
            self.assertTrue((core_dir / "02_episodic" / "scars.jsonl").is_file())
            self.assertTrue((core_dir / "02_episodic" / "wrap_deltas.jsonl").is_file())
            self.assertTrue((core_dir / "03_world_mounts" / "world_mounts.json").is_file())
            self.assertTrue((core_dir / "04_reflex" / "reflexes.json").is_file())

            # Verify Obstruction->Pivot scar persisted cleanly
            scar_lines = (core_dir / "02_episodic" / "scars.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(scar_lines), 1)
            scar_obj = json.loads(scar_lines[0])
            self.assertEqual(scar_obj["pivot"], "Use 3-hash behavioral_digest + AST")

            hist_sha_before = rt.memory_core.layer_hashes()["history"]
            world_sha_before = rt.memory_core.layer_hashes()["world"]
            soul_sha_before = rt.memory_core.layer_hashes()["soul"]

            # Hot-swap `/soul exploratory_architect` -> ONLY 01_soul/ changes; 100% of 02_episodic & 03_world_mounts preserved!
            swap_res = rt.handle_slash_command("/soul exploratory_architect")
            self.assertTrue(swap_res["ok"])
            self.assertEqual(swap_res["old_soul_id"], "strict_systems_engineer")
            self.assertEqual(swap_res["new_soul_id"], "exploratory_architect")
            self.assertTrue(swap_res["history_preserved"])
            self.assertTrue(swap_res["world_preserved"])
            self.assertEqual(rt.memory_core.layer_hashes()["history"], hist_sha_before)
            self.assertEqual(rt.memory_core.layer_hashes()["world"], world_sha_before)
            self.assertNotEqual(rt.memory_core.layer_hashes()["soul"], soul_sha_before)

            # Rewind via `/rewind v1_baseline` restores original strict_systems_engineer Soul with SHA-256 verification!
            rw_res = rt.handle_slash_command("/rewind v1_baseline")
            self.assertTrue(rw_res["ok"])
            self.assertEqual(rt.memory_core.soul.soul_id, "strict_systems_engineer")
            self.assertEqual(rt.memory_core.layer_hashes()["history"], hist_sha_before)

    def test_75_percent_context_lifecycle_trigger_in_runtime_and_agent_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create a ~3,500-token file against a 4,096-token context window -> >75% fill!
            (root / "big.py").write_text("DATA = '" + ("abcdefg " * 1800) + "'\n", encoding="utf-8")
            adapter = _MockKVNativeAdapter(canned_events=[
                [
                    {"type": "content", "delta": "Wrapped and finished cleanly."},
                    {"type": "done", "completion_tokens": 6, "finish_reason": "stop", "cutoff": False},
                ]
            ])
            rt = KVOSRuntime(
                root,
                adapter,
                context_window_tokens=4096,
                reset_fill_threshold=0.75,
            )
            self.addCleanup(rt.close)
            rt.tools.read("big.py")

            dec = rt.check_context_lifecycle()
            self.assertTrue(dec.should_reset)
            self.assertGreaterEqual(dec.fill_ratio, 0.75)
            self.assertEqual(dec.max_tokens, 262_144)
            self.assertIsNotNone(dec.chrono_ledger_prompt)
            self.assertIsNotNone(dec.residual_delta_prompt)

            res = rt.agent_loop.run_to_completion("Summarize big.py")
            self.assertTrue(res["ok"])
            ev_types = [e["type"] for e in res["events"]]
            self.assertIn("context_wrap_triggered", ev_types)
            wrap_lines = (root / ".kvcore" / "02_episodic" / "wrap_deltas.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(wrap_lines), 1)

    def test_consult_oracle_surgical_packet_templates_and_hybrid_tool(self) -> None:
        # 1) Standalone dossier budget cap (~10k tokens) + optional named templates
        dossier = build_oracle_dossier(
            "Why does test_cache fail under concurrency?",
            l3_concept_map="A" * 20_000,
            l3_events="B" * 20_000,
            scars="C" * 20_000,
            ast_diffs=["def lock(key: str) -> None"],
            failing_traceback="Traceback...\nAssertionError: race detected",
            budget_tokens=10_000,
            template="prove_or_refute",
        )
        self.assertLessEqual(dossier.est_tokens, 10_500)
        self.assertIn("PROVE", dossier.prompt_text)
        self.assertIn("AssertionError: race detected", dossier.prompt_text)
        self.assertEqual(set(ORACLE_PROMPT_TEMPLATES.keys()), {"prove_or_refute", "hypothesis_drop", "adversarial_cheater"})
        self.assertIn("Hypothesis-Drop", build_oracle_prompt_template("hypothesis_drop"))

        # 2) Zero-network HYBRID runtime with mock oracle adapter
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "srv.py").write_text("def handle(x):\n    return x\n", encoding="utf-8")
            local_body = _MockKVNativeAdapter()
            cloud_oracle = _MockTextAPIAdapter(
                provider="anthropic",
                canned_events=[[
                    {"type": "content", "delta": "Refuted: add RLock around cache swap."},
                    {"type": "done", "completion_tokens": 9, "finish_reason": "stop", "cutoff": False},
                ]],
            )
            hybrid = HybridOracleAdapter(local_body, cloud_oracle)
            rt = KVOSRuntime(root, hybrid)
            self.addCleanup(rt.close)
            self.assertEqual(rt.tier, BackendTier.HYBRID)
            self.assertTrue(rt.has_oracle())

            # Default prompt does NOT contain prove_or_refute bloat!
            self.assertNotIn("Adversarial-Cheater", rt.system_prompt)
            # Tool surface has 4 core tools + consult_oracle = 5 tools
            tool_names = [t["name"] for t in rt.agent_loop.list_tools()]
            self.assertEqual(tool_names, ["read", "write", "edit", "bash", "consult_oracle"])

            ans = rt.handle_slash_command("/ask Why does handle race?")
            self.assertTrue(ans["ok"])
            self.assertIn("RLock", ans["output"])
            self.assertEqual(cloud_oracle.stream_calls[0]["max_tokens"], 262_144)
            # Oracle guidance harvested back into L3_events
            self.assertTrue(any(ev.target == "consult_oracle" for ev in rt.memory_core.history.events))

            # Direct mockable oracle_fn test
            direct = consult_oracle(
                "Check invariant",
                oracle_fn=lambda d, mt: f"verified:{d.template}:{mt}",
                template="adversarial_cheater",
            )
            self.assertTrue(direct["ok"])
            self.assertEqual(direct["answer"], "verified:adversarial_cheater:262144")

    def test_four_tool_foreground_native_json_tool_calls_patch_fallback_and_r4_repair(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "calc.py").write_text("def double(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

            # Verify default foreground = strictly 4 core Pi tools (no KV clutter!)
            adapter_native = _MockKVNativeAdapter(canned_events=[
                # Round 1: Native JSON tool_calls (OpenAI/Anthropic format)
                [
                    {
                        "type": "tool_calls",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "name": "edit",
                                "arguments": {
                                    "path": "calc.py",
                                    "old_text": "return x + 1",
                                    "new_text": "return x * 2",
                                },
                            }
                        ],
                    },
                    {"type": "done", "completion_tokens": 12, "finish_reason": "tool_calls", "cutoff": False},
                ],
                # Round 2: Final answer
                [
                    {"type": "content", "delta": "Fixed double(x) via native tool call."},
                    {"type": "done", "completion_tokens": 8, "finish_reason": "stop", "cutoff": False},
                ],
            ])
            rt = KVOSRuntime(root, adapter_native)
            self.addCleanup(rt.close)
            self.assertEqual([t["name"] for t in rt.agent_loop.list_tools()], ["read", "write", "edit", "bash"])
            # KV power tools still accessible via opt-in `expose_kv_tools=True`
            self.assertIn("kv.yoink", [t["name"] for t in rt.agent_loop.list_tools(expose_kv_tools=True)])

            res = rt.agent_loop.run_to_completion("Fix double(x) in calc.py")
            self.assertTrue(res["ok"])
            self.assertEqual(res["rounds"], 2)
            self.assertIn("return x * 2", (root / "calc.py").read_text(encoding="utf-8"))
            # Native tools[] schema was passed to adapter!
            self.assertEqual(len(adapter_native.stream_calls[0]["tools"]), 4)

            # Test <patch> unified diff fallback + R4 malformed-patch repair bounce-back
            patch_calls, errs = parse_patch_blocks(
                "<patch>\n--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def double(x: int) -> int:\n-    return x * 2\n+    return x * 3\n</patch>"
            )
            self.assertEqual(errs, [])
            self.assertEqual(patch_calls[0]["name"], "edit")
            self.assertEqual(patch_calls[0]["arguments"]["path"], "calc.py")

            adapter_r4 = _MockKVNativeAdapter(canned_events=[
                # Round 1: Malformed <patch> -> triggers R4 repair bounce-back (does NOT silently stop!)
                [
                    {"type": "content", "delta": "<patch>bare_path_without_hunk.py</patch>"},
                    {"type": "done", "completion_tokens": 5, "finish_reason": "stop", "cutoff": False},
                ],
                # Round 2: Self-corrected valid <patch> search/replace block
                [
                    {
                        "type": "content",
                        "delta": (
                            "<patch>\nPATH: calc.py\n<<<SEARCH\nreturn x * 2\n===\nreturn x * 4\n>>>REPLACE\n</patch>"
                        ),
                    },
                    {"type": "done", "completion_tokens": 10, "finish_reason": "stop", "cutoff": False},
                ],
                # Round 3: Final confirmation
                [
                    {"type": "content", "delta": "Patched calc.py to x * 4."},
                    {"type": "done", "completion_tokens": 6, "finish_reason": "stop", "cutoff": False},
                ],
            ])
            rt2 = KVOSRuntime(root, adapter_r4)
            self.addCleanup(rt2.close)
            res2 = rt2.agent_loop.run_to_completion("Multiply by 4")
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["rounds"], 3)
            self.assertIn("parse_error_r4", [e["type"] for e in res2["events"]])
            self.assertIn("return x * 4", (root / "calc.py").read_text(encoding="utf-8"))

    def test_cli_flags_defaults_and_slash_commands(self) -> None:
        ap = build_arg_parser()
        default_args = ap.parse_args([])
        self.assertTrue(default_args.agent_loop)  # ON by default!
        self.assertEqual(default_args.tier, "auto")
        self.assertEqual(default_args.soul, "strict_systems_engineer")
        self.assertEqual(default_args.max_tokens, 262_144)

        custom_args = ap.parse_args([
            "--no-agent-loop",
            "--tier", "hybrid",
            "--soul", "exploratory_architect",
            "--core", "/tmp/demo.kvcore",
            "--oracle-model", "claude-opus-4-7",
        ])
        self.assertFalse(custom_args.agent_loop)
        self.assertEqual(custom_args.tier, "hybrid")
        self.assertEqual(custom_args.soul, "exploratory_architect")
        self.assertEqual(custom_args.core, "/tmp/demo.kvcore")
        self.assertEqual(custom_args.oracle_model, "claude-opus-4-7")

        with tempfile.TemporaryDirectory() as td:
            rt = KVOSRuntime(Path(td), _MockKVNativeAdapter())
            self.addCleanup(rt.close)
            self.assertTrue(rt.handle_slash_command("/help")["ok"])
            st = rt.handle_slash_command("/status")
            self.assertTrue(st["ok"])
            self.assertIn("[KV_NATIVE]", st["output"])
            wr = rt.handle_slash_command("/wrap Checkpoint before refactor")
            self.assertTrue(wr["ok"])
            self.assertIn("Wrapped context", wr["output"])
            self.assertTrue(rt.handle_slash_command("/tree")["ok"])
            self.assertTrue(rt.handle_slash_command("/soul")["ok"])


if __name__ == "__main__":
    unittest.main()

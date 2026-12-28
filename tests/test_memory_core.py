"""Comprehensive unit & integration tests for Composable Memory Cores (`.kvcore/`)
and the Side-by-Side Dual-Session Runner (`DualCoreSessionRunner`).

Covers:
  - All 3 built-in Soul presets (`strict_systems_engineer`, `exploratory_architect`, `minimal_control`),
    16-mode validation, and 256k default / 64k hard-floor output allowance enforcement.
  - Append-only `EpisodicHistory` (`CausalEvent`, zero-truncation `render_ledger(max_events=None)`,
    canonical `extract_invariant_set()`).
  - Atomic content-addressed `save_checkpoint` / `load_checkpoint` + SHA-256 tamper detection
    across every layer file (`basis.json`, `l3_events.jsonl`, `l3_lessons.md`, `world_mounts.json`,
    `reflexes.json`, `manifest.json`).
  - `fork_core` Git-like lineage (`parent_sha256` + `lineage` + deep-copy mutation isolation).
  - `compose_cores` exact `2x2` Soul-vs-Memory cross-swaps.
  - `diff_cores` within-soul convergence vs cross-soul divergence scoring (`0.0..1.0`).
  - `DualCoreSessionRunner` side-by-side isolated `StudioKernel` execution with shared read-only
    world mounts, `broadcast_file_edit`, `broadcast_route_query`, `snapshot_pair`, and `compare_pair`.
  - Zero-`torch` subprocess import verification.
  - Studio HTTP REST endpoints (`/api/studio/core/*`) and MCP JSON-RPC 2.0 round-trips for
    all 4 new `.kvcore` MCP tools (total 9 MCP tools).

100% pure-stdlib `unittest` compatible (runs under both `python3 -m unittest` and `pytest`).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib import error as urlerror, request as urlrequest

from kvlink.studio import (
    CANONICAL_MODE_IDS,
    CausalEvent,
    CoreDiff,
    CoreIntegrityError,
    DEFAULT_CORE_MAX_TOKENS,
    DualCoreSessionRunner,
    EpisodicHistory,
    GrowthPolicy,
    HARD_FLOOR_CORE_MAX_TOKENS,
    MemoryCore,
    MemoryCoreStore,
    ReflexState,
    SOUL_PRESETS,
    SoulBasis,
    StudioKernel,
    VALID_EVENT_SOURCE_TAGS,
    WorldMountState,
    compose_cores,
    create_core,
    diff_cores,
    fork_core,
    load_checkpoint,
    save_checkpoint,
)
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer, TOOL_BY_NAME, TOOL_DEFINITIONS
from kvlink.studio.server import StudioHTTPServer


class TestMemoryCoreLayersAndPresets(unittest.TestCase):
    """Layer 1-4 primitives, Soul presets, 256k/64k floor, and zero-torch import."""

    def test_zero_torch_imported(self) -> None:
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import sys; "
            "import kvlink.studio, kvlink.studio.memory_core, kvlink.studio.kernel, "
            "kvlink.studio.mcp_server, kvlink.studio.server; "
            "assert 'torch' not in sys.modules, 'torch must not be imported at load time'"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")

    def test_three_builtin_soul_presets(self) -> None:
        self.assertEqual(
            set(SOUL_PRESETS.keys()),
            {"strict_systems_engineer", "exploratory_architect", "minimal_control"},
        )
        canonical_set = set(CANONICAL_MODE_IDS)

        strict = SOUL_PRESETS["strict_systems_engineer"]
        self.assertIn("deductive", strict.growth_policy.failure_reflection_modes)
        self.assertIn("adversarial", strict.growth_policy.failure_reflection_modes)
        self.assertIn("reductionist", strict.growth_policy.failure_reflection_modes)
        self.assertIn("systems_thinking", strict.growth_policy.failure_reflection_modes)
        self.assertIn("exact_numeric_bounds", strict.growth_policy.delta_harvest_focus)

        arch = SOUL_PRESETS["exploratory_architect"]
        self.assertIn("analogical", arch.growth_policy.failure_reflection_modes)
        self.assertIn("inductive", arch.growth_policy.failure_reflection_modes)
        self.assertIn("design_fiction", arch.growth_policy.consolidation_reflection_modes)
        self.assertIn("first_principles", arch.growth_policy.consolidation_reflection_modes)
        self.assertIn("structural_patterns", arch.growth_policy.delta_harvest_focus)

        ctrl = SOUL_PRESETS["minimal_control"]
        self.assertEqual(ctrl.growth_policy.lora_anchor, None)

        for sid, soul in SOUL_PRESETS.items():
            self.assertEqual(soul.soul_id, sid)
            self.assertTrue(len(soul.principles) >= 2)
            self.assertTrue(set(soul.growth_policy.failure_reflection_modes).issubset(canonical_set))
            self.assertTrue(set(soul.growth_policy.consolidation_reflection_modes).issubset(canonical_set))
            self.assertEqual(soul.growth_policy.default_max_tokens, DEFAULT_CORE_MAX_TOKENS)
            self.assertEqual(soul.growth_policy.default_max_tokens, 262_144)
            req_cfg = soul.build_request_config(purpose="unit_test")
            self.assertEqual(req_cfg["max_tokens"], 262_144)

    def test_max_tokens_hard_floor_and_mode_validation(self) -> None:
        with self.assertRaises(ValueError):
            GrowthPolicy(default_max_tokens=32_768)
        with self.assertRaises(ValueError):
            GrowthPolicy(router_overrides={"default_max_tokens": 8192})
        with self.assertRaises(ValueError):
            GrowthPolicy(failure_reflection_modes=["not_a_real_reflection_mode"])

        soul = SOUL_PRESETS["strict_systems_engineer"]
        self.assertEqual(soul.build_request_config(max_tokens=HARD_FLOOR_CORE_MAX_TOKENS)["max_tokens"], 65_536)
        with self.assertRaises(ValueError):
            soul.build_request_config(max_tokens=16_384)

    def test_episodic_history_never_silently_truncates_and_extracts_invariants(self) -> None:
        hist = EpisodicHistory()
        for idx, tag in enumerate(VALID_EVENT_SOURCE_TAGS * 10, start=1):
            hist.append_event(
                brick_id=f"b_{idx % 4}",
                target=f"src/mod_{idx}.py",
                change_summary=f"Step {idx} applied",
                why=f"Reason {idx}",
                do_not_revert=[f"keep_bound_{idx}"] if idx <= 3 else [],
                dead_ends_rejected=[f"dead_end_{idx}"] if idx <= 2 else [],
                source_tag=tag,
            )
        self.assertEqual(len(hist.events), 40)

        # Default render_ledger(max_events=None) MUST contain every single event (1..40)
        full_md = hist.render_ledger()
        self.assertIn("[Turn 1 |", full_md)
        self.assertIn("[Turn 40 |", full_md)
        self.assertNotIn("earlier events explicitly omitted", full_md)

        # Explicit max_events slices cleanly AND explicitly annotates omission
        clipped_md = hist.render_ledger(max_events=5)
        self.assertNotIn("[Turn 1 |", clipped_md)
        self.assertIn("[Turn 36 |", clipped_md)
        self.assertIn("[Turn 40 |", clipped_md)
        self.assertIn("35 earlier events explicitly omitted", clipped_md)

        # Invariant set extraction includes both do_not_revert and dead_ends_rejected
        inv_set = hist.extract_invariant_set()
        self.assertEqual(
            inv_set,
            {
                "dnr:keep_bound_1",
                "dnr:keep_bound_2",
                "dnr:keep_bound_3",
                "dead_end:dead_end_1",
                "dead_end:dead_end_2",
            },
        )

        # Invalid source_tag raises ValueError
        with self.assertRaises(ValueError):
            hist.append_event(target="x.py", change_summary="bad", source_tag="unknown_source")


class TestBundlePersistenceForkComposeDiff(unittest.TestCase):
    """SHA-256 save/load/tamper detection, fork lineage, 2x2 cross-swap, and convergence diff."""

    def _make_rich_core(self, core_id: str, preset: str, ws: Path) -> MemoryCore:
        core = create_core(
            core_id,
            soul_preset=preset,
            workspace_root=ws,
            brick_ids=["b_router", "b_kernel"],
            ast_hashes={"kvlink/studio/auto_router.py": "abc123", "kvlink/studio/kernel.py": "def456"},
            sigreg_checkpoint_path="/srv/example/sigreg.npz",
        )
        core.history.append_event(
            brick_id="b_router",
            target="kvlink/studio/auto_router.py",
            change_summary="Enforced K>=8 JEPA-GDN-Ortho threshold",
            why="Prevent 0.65^7 early-brick decay in K=8 hives",
            do_not_revert=["k_threshold >= 8 -> jepa_gdn_ortho_sym_norm"],
            dead_ends_rejected=["decay_blend at K=8 causes 4.9% attenuation"],
            source_tag="file_edit",
        )
        core.history.append_lesson("INVARIANT: Never drop thinking tokens below 65536 floor.")
        core.reflexes.update_hebbian_edge("b_router", "b_kernel", 0.75)
        core.reflexes.record_route("l3_plus_ch1_idf", "idf")
        core.reflexes.record_cow("skip_cosmetic")
        return core

    def test_atomic_save_load_and_sha256_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cores"
            core = self._make_rich_core("alpha_core", "strict_systems_engineer", Path(tmp))
            bundle_dir = save_checkpoint(core, root, tag="v1")
            self.assertTrue(bundle_dir.is_dir())
            self.assertTrue(bundle_dir.name.endswith(".kvcore"))

            # All 6 bundle files exist
            for fname in (
                "manifest.json",
                "basis.json",
                "l3_events.jsonl",
                "l3_lessons.md",
                "world_mounts.json",
                "reflexes.json",
            ):
                self.assertTrue((bundle_dir / fname).is_file(), f"missing {fname}")

            loaded = load_checkpoint(bundle_dir)
            self.assertEqual(loaded.core_id, core.core_id)
            self.assertEqual(loaded.compute_core_sha256(), core.compute_core_sha256())
            self.assertEqual(loaded.soul.to_dict(), core.soul.to_dict())
            self.assertEqual(len(loaded.history.events), 1)
            self.assertEqual(loaded.history.events[0].do_not_revert, core.history.events[0].do_not_revert)
            self.assertEqual(loaded.reflexes.hebbian_edges, {"b_kernel<->b_router": 0.75})
            self.assertEqual(loaded.reflexes.step_t, 2)

            # Tamper with EVERY single layer file one by one -> MUST raise CoreIntegrityError!
            for fname in ("basis.json", "l3_events.jsonl", "l3_lessons.md", "world_mounts.json", "reflexes.json"):
                tampered_dir = save_checkpoint(core, root, tag=f"tamper_{fname.replace('.', '_')}")
                fpath = tampered_dir / fname
                fpath.write_bytes(fpath.read_bytes() + b"\n# tampered\n")
                with self.assertRaises(CoreIntegrityError, msg=f"Failed to detect tamper in {fname}"):
                    load_checkpoint(tampered_dir)

            # Tamper with manifest core_sha256 -> MUST raise CoreIntegrityError!
            m_tamper_dir = save_checkpoint(core, root, tag="tamper_manifest")
            mpath = m_tamper_dir / "manifest.json"
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            mdata["core_sha256"] = "0" * 64
            mpath.write_text(json.dumps(mdata), encoding="utf-8")
            with self.assertRaises(CoreIntegrityError):
                load_checkpoint(m_tamper_dir)

            # Missing layer file -> MUST raise CoreIntegrityError!
            miss_dir = save_checkpoint(core, root, tag="missing_layer")
            (miss_dir / "reflexes.json").unlink()
            with self.assertRaises(CoreIntegrityError):
                load_checkpoint(miss_dir)

    def test_fork_core_lineage_and_deep_copy_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cores"
            parent = self._make_rich_core("parent_core", "strict_systems_engineer", Path(tmp))
            parent_sha = parent.compute_core_sha256()

            child = fork_core(parent, "child_arch", soul_override="exploratory_architect")
            self.assertEqual(child.parent_sha256, parent_sha)
            self.assertEqual(child.lineage, [parent_sha])
            self.assertEqual(child.soul.soul_id, "exploratory_architect")
            # Inherited layers match parent initially
            self.assertEqual(child.history.sha256(), parent.history.sha256())
            self.assertEqual(child.world.sha256(), parent.world.sha256())
            self.assertEqual(child.reflexes.sha256(), parent.reflexes.sha256())
            # Soul layer differs
            self.assertNotEqual(child.soul.sha256(), parent.soul.sha256())

            # Mutating child MUST NOT mutate parent!
            child.history.append_event(
                brick_id="b_router",
                target="kvlink/studio/memory_core.py",
                change_summary="Child exploratory mutation",
                source_tag="reflection",
            )
            child.reflexes.update_hebbian_edge("b_router", "b_kernel", 1.5)
            child.world.brick_ids.append("b_new")
            self.assertEqual(len(parent.history.events), 1)
            self.assertEqual(len(child.history.events), 2)
            self.assertEqual(parent.reflexes.hebbian_edges["b_kernel<->b_router"], 0.75)
            self.assertNotIn("b_new", parent.world.brick_ids)

            # Grandchild retains 2-step Git-like lineage through save/load!
            child_sha = child.compute_core_sha256()
            grandchild = fork_core(child, "grandchild_core")
            self.assertEqual(grandchild.parent_sha256, child_sha)
            self.assertEqual(grandchild.lineage, [parent_sha, child_sha])

            saved_gc = save_checkpoint(grandchild, root, tag="gen2")
            reloaded_gc = load_checkpoint(saved_gc)
            self.assertEqual(reloaded_gc.parent_sha256, child_sha)
            self.assertEqual(reloaded_gc.lineage, [parent_sha, child_sha])

    def test_compose_cores_2x2_soul_vs_memory_cross_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core_a = self._make_rich_core("core_strict", "strict_systems_engineer", Path(tmp))
            core_b = create_core(
                "core_arch",
                soul_preset="exploratory_architect",
                workspace_root=tmp,
                brick_ids=["b_design"],
            )
            core_b.history.append_event(
                brick_id="b_design",
                target="docs/arch.md",
                change_summary="Proposed modular 4-layer bus",
                do_not_revert=["decouple world mounts from episodic ledger"],
                source_tag="wrap_75",
            )
            core_b.reflexes.record_route("k4_exemplar", "exemplar_k4")

            # Build full 2x2 matrix: (Soul_A|Soul_B) x (History_A|History_B)
            aa = compose_cores(core_a, core_a, core_a, core_a, "swap_AA")
            ab = compose_cores(core_a, core_b, core_a, core_b, "swap_AB")
            ba = compose_cores(core_b, core_a, core_a, core_a, "swap_BA")
            bb = compose_cores(core_b, core_b, core_b, core_b, "swap_BB")

            # Exact layer SHA preservation
            self.assertEqual(aa.soul.sha256(), core_a.soul.sha256())
            self.assertEqual(aa.history.sha256(), core_a.history.sha256())

            self.assertEqual(ab.soul.sha256(), core_a.soul.sha256())
            self.assertEqual(ab.history.sha256(), core_b.history.sha256())
            self.assertEqual(ab.world.sha256(), core_a.world.sha256())
            self.assertEqual(ab.reflexes.sha256(), core_b.reflexes.sha256())
            self.assertIsNotNone(ab.composition)

            self.assertEqual(ba.soul.sha256(), core_b.soul.sha256())
            self.assertEqual(ba.history.sha256(), core_a.history.sha256())

            self.assertEqual(bb.soul.sha256(), core_b.soul.sha256())
            self.assertEqual(bb.history.sha256(), core_b.history.sha256())

            # Diffing AB vs AA: same soul, different history/reflexes
            d_ab_aa = diff_cores(ab, aa)
            self.assertTrue(d_ab_aa.same_soul)
            self.assertTrue(d_ab_aa.same_world)
            self.assertFalse(d_ab_aa.layer_diffs["history"]["identical"])

            # Diffing BA vs AA: different soul, identical history/world/reflexes
            d_ba_aa = diff_cores(ba, aa)
            self.assertFalse(d_ba_aa.same_soul)
            self.assertTrue(d_ba_aa.layer_diffs["history"]["identical"])
            self.assertTrue(d_ba_aa.layer_diffs["world"]["identical"])
            self.assertTrue(d_ba_aa.layer_diffs["reflexes"]["identical"])

    def test_diff_cores_within_soul_convergence_vs_cross_soul_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Two independent runs with SAME soul (`strict_systems_engineer`) converging on shared invariants
            s1 = create_core("strict_run1", soul_preset="strict_systems_engineer", workspace_root=tmp)
            s2 = create_core("strict_run2", soul_preset="strict_systems_engineer", workspace_root=tmp)
            for c in (s1, s2):
                c.history.append_event(
                    brick_id="b1",
                    target="kvlink/studio/auto_router.py",
                    change_summary="Verified prose guard",
                    do_not_revert=["prose_guard rare_hits >= 3", "max_tokens >= 65536"],
                    dead_ends_rejected=["unfiltered ch1 idf on prose"],
                    source_tag="file_edit",
                )
                c.reflexes.record_route("l3_plus_ch1_idf", "idf")
                c.reflexes.record_route("l3_plus_ch1_idf", "idf")
                c.reflexes.update_hebbian_edge("b1", "b2", 0.8)
            # Minor single extra invariant in s2
            s2.history.append_event(
                brick_id="b2",
                target="kvlink/studio/kernel.py",
                change_summary="Added extra check",
                do_not_revert=["ast_cow_skip_cosmetic=true"],
                source_tag="reflection",
            )

            # Independent run with DIFFERENT soul (`exploratory_architect`) diverging in invariants, routing & edges
            a1 = create_core("arch_run1", soul_preset="exploratory_architect", workspace_root=tmp)
            a1.history.append_event(
                brick_id="b9",
                target="docs/rfc.md",
                change_summary="Sketched cross-domain graph memory abstraction",
                do_not_revert=["composable 4-layer trait interface"],
                dead_ends_rejected=["monolithic serialized blob"],
                source_tag="wrap_75",
            )
            a1.reflexes.record_route("k4_exemplar", "exemplar_k4")
            a1.reflexes.record_route("k8_superscout_hive", "superscout_k8")
            a1.reflexes.update_hebbian_edge("b8", "b9", 1.2)

            d_self = diff_cores(s1, s1)
            self.assertTrue(d_self.identical)
            self.assertEqual(d_self.convergence_score, 1.0)
            self.assertEqual(d_self.invariant_jaccard, 1.0)
            self.assertEqual(d_self.routing_divergence, 0.0)

            d_within = diff_cores(s1, s2)
            d_cross = diff_cores(s1, a1)
            self.assertIsInstance(d_within, CoreDiff)
            self.assertTrue(d_within.same_soul)
            self.assertFalse(d_cross.same_soul)
            self.assertGreater(d_within.invariant_jaccard, 0.7)
            self.assertEqual(d_cross.invariant_jaccard, 0.0)
            self.assertEqual(d_within.routing_divergence, 0.0)
            self.assertEqual(d_cross.routing_divergence, 1.0)
            self.assertGreater(d_within.convergence_score, 0.85)
            self.assertLess(d_cross.convergence_score, 0.25)
            self.assertGreater(d_within.convergence_score, d_cross.convergence_score + 0.50)

    def test_memory_core_store_crud_and_listing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryCoreStore(Path(tmp) / "store")
            c1 = create_core("seed_core", soul_preset="strict_systems_engineer", workspace_root=tmp)
            p1 = store.save(c1, tag="t0")
            c2, p2 = store.fork(p1, "forked_core", soul_override="minimal_control", tag="t1")
            self.assertEqual(c2.soul.soul_id, "minimal_control")
            self.assertEqual(c2.parent_sha256, c1.compute_core_sha256())

            items = store.list_checkpoints()
            self.assertEqual(len(items), 2)
            diff = store.diff(p1, p2)
            self.assertFalse(diff.same_soul)
            self.assertTrue(diff.same_world)


class TestDualCoreSessionRunner(unittest.TestCase):
    """Side-by-side dual-session runner sharing read-only world mounts with isolated cores."""

    def test_dual_session_edit_route_divergence_snapshot_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "repo"
            ws.mkdir(parents=True, exist_ok=True)
            shared_world = WorldMountState(
                workspace_root=str(ws),
                l3_concept_map_path=str(ws / ".kvbrain" / "concept_map.json"),
                read_only_shared=True,
            )
            core_strict = create_core("sess_strict", soul_preset="strict_systems_engineer", workspace_root=ws)
            core_arch = create_core("sess_arch", soul_preset="exploratory_architect", workspace_root=ws)

            runner = DualCoreSessionRunner(core_strict, core_arch, shared_world=shared_world, workspace_root=ws)
            try:
                # Verify isolated kernels & soul-specific router overrides applied independently
                self.assertIsNot(runner.kernel_a, runner.kernel_b)
                self.assertIsNot(runner.kernel_a.hippocampal_index, runner.kernel_b.hippocampal_index)
                self.assertIsNot(runner.kernel_a.agent_telemetry, runner.kernel_b.agent_telemetry)
                self.assertAlmostEqual(runner.kernel_a.auto_router.sigreg_margin_threshold, 0.055)
                self.assertAlmostEqual(runner.kernel_b.auto_router.sigreg_margin_threshold, 0.038)
                # How files are joined is the workspace's own setting, whichever soul is there
                self.assertEqual(runner.kernel_a.auto_router.compose_mode_k_threshold, 0)
                self.assertEqual(runner.kernel_b.auto_router.compose_mode_k_threshold, 0)

                # Mount identical read-only world bricks into both kernels (with SIGReg vectors for margin test)
                old_src = "def compute_bound(x):\n    tmp = x * 2\n    return tmp\n"
                runner.register_shared_brick(
                    "b_math",
                    body_text=old_src,
                    file_paths=["src/math_ops.py"],
                    sigreg_embedding=[1.0, 0.0, 0.0, 0.0],
                    lang="python",
                )
                runner.register_shared_brick(
                    "b_other",
                    body_text="def helper_other(z):\n    return z - 1\n",
                    file_paths=["src/other_ops.py"],
                    sigreg_embedding=[0.955, 0.2966, 0.0, 0.0],  # cosine diff vs [1,0,0,0] = 0.045!
                    lang="python",
                )

                # 1. Cosmetic edit (comment + docstring + local variable alpha-rename) -> BOTH skip invalidation
                cosmetic_src = (
                    "def compute_bound(x):\n"
                    '    """Docstring added cosmetically."""\n'
                    "    # pure comment + local variable rename\n"
                    "    out = x * 2\n"
                    "    return out\n"
                )
                r_cos = runner.broadcast_file_edit(
                    "b_math",
                    "src/math_ops.py",
                    old_src,
                    cosmetic_src,
                    lang="python",
                    why="Rename local param + add comment",
                )
                self.assertTrue(r_cos["cow_action_match"])
                self.assertEqual(r_cos["session_a"]["cow_event"]["action"], "skip_cosmetic")
                self.assertEqual(r_cos["session_b"]["cow_event"]["action"], "skip_cosmetic")
                self.assertFalse(runner.kernel_a.hippocampal_index.get_brick("b_math").methylated)
                self.assertFalse(runner.kernel_b.hippocampal_index.get_brick("b_math").methylated)

                # 2. Semantic edit -> BOTH refresh single brick (`b_math` methylated, `b_other` preserved),
                #    while `strict_systems_engineer` auto-locks AST hash invariant in its isolated ledger!
                semantic_src = "def compute_bound(x):\n    return x * 4 + 1\n"
                r_sem = runner.broadcast_file_edit(
                    "b_math",
                    "src/math_ops.py",
                    cosmetic_src,
                    semantic_src,
                    lang="python",
                    why="Tighten safety factor to 4x+1",
                    do_not_revert=["safety_factor == 4"],
                    dead_ends_rejected=["2x factor overflowed under load"],
                )
                self.assertTrue(r_sem["cow_action_match"])
                self.assertEqual(r_sem["session_a"]["cow_event"]["action"], "refresh_single_brick")
                self.assertTrue(runner.kernel_a.hippocampal_index.get_brick("b_math").methylated)
                self.assertFalse(runner.kernel_a.hippocampal_index.get_brick("b_other").methylated)
                self.assertEqual(r_sem["ledger_lengths"], (2, 2))
                # Strict core captured extra AST hash invariant that exploratory core did not
                self.assertGreater(
                    len(runner.core_a.history.extract_do_not_revert_set()),
                    len(runner.core_b.history.extract_do_not_revert_set()),
                )

                # Re-register fresh (unmethylated) b_math for clean SIGReg routing margin test
                runner.register_shared_brick(
                    "b_math",
                    body_text=semantic_src,
                    file_paths=["src/math_ops.py"],
                    sigreg_embedding=[1.0, 0.0, 0.0, 0.0],
                    lang="python",
                )

                # 3. Broadcast prose query with SIGReg margin = 0.045:
                #    - strict_systems_engineer (threshold 0.055) -> ABSTAINS (`l3_only_abstain`)
                #    - exploratory_architect (threshold 0.038) -> MOUNTS (`l3_plus_ch2_sigreg`)!
                r_route = runner.broadcast_route_query(
                    "General architectural overview of the computation module without code tokens.",
                    est_tokens=20_000,
                    query="explain the overall computation strategy",
                    query_embedding=[1.0, 0.0, 0.0, 0.0],
                )
                self.assertTrue(r_route["branch_diverged"])
                self.assertTrue(r_route["channel_diverged"])
                self.assertEqual(r_route["session_a"]["final_branch"], "l3_only_abstain")
                self.assertEqual(r_route["session_b"]["final_branch"], "l3_plus_ch2_sigreg")
                self.assertEqual(r_route["session_b"]["selected_brick_ids"], ["b_math"])

                # 4. Snapshot pair atomically & reload both with full SHA-256 verification
                snap_root = Path(tmp) / "snapshots"
                snap = runner.snapshot_pair(snap_root, step_tag="step_03")
                loaded_a = load_checkpoint(snap["bundle_a"])
                loaded_b = load_checkpoint(snap["bundle_b"])
                self.assertEqual(loaded_a.compute_core_sha256(), snap["core_sha_a"])
                self.assertEqual(loaded_b.compute_core_sha256(), snap["core_sha_b"])
                self.assertTrue(loaded_a.world.read_only_shared)
                self.assertTrue(loaded_b.world.read_only_shared)
                self.assertEqual(loaded_a.world.sha256(), loaded_b.world.sha256())

                # 5. Compare pair -> diff + telemetry delta + convergence score
                cmp = runner.compare_pair()
                self.assertTrue(cmp["ok"])
                self.assertIn("diff", cmp)
                self.assertIn("convergence_score", cmp)
                self.assertGreaterEqual(cmp["convergence_score"], 0.0)
                self.assertLessEqual(cmp["convergence_score"], 1.0)
                self.assertEqual(cmp["telemetry_delta"]["route_divergences"], 1)
                self.assertEqual(cmp["telemetry_delta"]["total_routes_broadcast"], 1)
                self.assertEqual(cmp["telemetry_delta"]["total_edits_broadcast"], 2)
            finally:
                runner.close()


class TestStudioHTTPAndMCPCoreEndpoints(unittest.TestCase):
    """End-to-end HTTP REST (`/api/studio/core/*`) and MCP JSON-RPC 2.0 (9 tools) tests."""

    def test_http_rest_and_mcp_jsonrpc_core_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir(parents=True, exist_ok=True)
            cores_dir = Path(tmp) / "saved_cores"
            kernel = StudioKernel(workspace_root=ws, auto_persist=False)

            httpd = StudioHTTPServer(("127.0.0.1", 0), kernel)
            port = int(httpd.server_address[1])
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()

            token = kernel.guardrails.human_token

            def _http(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
                url = f"http://127.0.0.1:{port}{path}"
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                headers = {"Host": f"127.0.0.1:{port}"}
                if data is not None:
                    headers["Content-Type"] = "application/json"
                    headers["Origin"] = f"http://127.0.0.1:{port}"
                    headers["X-Studio-Human-Token"] = token
                req = urlrequest.Request(url, data=data, headers=headers, method=method)
                try:
                    with urlrequest.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urlerror.HTTPError as exc:
                    return exc.code, json.loads(exc.read().decode("utf-8"))

            try:
                # 1. GET /api/studio/core/list_presets
                code, r_presets = _http("GET", "/api/studio/core/list_presets")
                self.assertEqual(code, 200)
                self.assertTrue(r_presets["ok"])
                self.assertEqual(r_presets["count"], 3)
                self.assertEqual(
                    set(r_presets["preset_ids"]),
                    {"strict_systems_engineer", "exploratory_architect", "minimal_control"},
                )

                # 2. POST /api/studio/core/save
                code, r_save = _http("POST", "/api/studio/core/save", {
                    "core_id": "http_core_a",
                    "tag": "checkpoint_1",
                    "soul_preset": "strict_systems_engineer",
                    "save_dir": str(cores_dir),
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_save["ok"])
                bundle_a = r_save["bundle_dir"]
                self.assertTrue(Path(bundle_a).is_dir())
                self.assertEqual(r_save["manifest"]["default_max_tokens"], 262_144)

                # 3. POST /api/studio/core/fork (swap soul to exploratory_architect)
                code, r_fork = _http("POST", "/api/studio/core/fork", {
                    "src_bundle_dir": bundle_a,
                    "new_core_id": "http_core_b",
                    "soul_preset_override": "exploratory_architect",
                    "save_dir": str(cores_dir),
                    "tag": "fork_1",
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_fork["ok"])
                bundle_b = r_fork["bundle_dir"]
                self.assertEqual(r_fork["parent_sha256"], r_save["core_sha256"])
                self.assertEqual(r_fork["soul_id"], "exploratory_architect")

                # 4. POST /api/studio/core/load (loads bundle_b onto kernel & applies overrides!)
                code, r_load = _http("POST", "/api/studio/core/load", {
                    "bundle_dir": bundle_b,
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_load["ok"])
                self.assertEqual(r_load["core_id"], "http_core_b")
                self.assertEqual(kernel.active_memory_core.soul.soul_id, "exploratory_architect")
                self.assertAlmostEqual(kernel.auto_router.sigreg_margin_threshold, 0.038)
                self.assertEqual(kernel.auto_router.compose_mode_k_threshold, 0)

                # 5. POST /api/studio/core/diff
                code, r_diff = _http("POST", "/api/studio/core/diff", {
                    "bundle_dir_a": bundle_a,
                    "bundle_dir_b": bundle_b,
                })
                self.assertEqual(code, 200)
                self.assertTrue(r_diff["ok"])
                self.assertFalse(r_diff["same_soul"])
                self.assertTrue(r_diff["same_world"])
                self.assertIn("convergence_score", r_diff)

                # 6. MCP JSON-RPC 2.0 stdio round-trips for ALL 4 new core tools (9 total MCP tools!)
                mcp = KVDeckMemoryMCPServer(kernel, actor="human")  # an agent may save only in the state folder
                self.assertEqual(len(TOOL_DEFINITIONS), 9)
                for tool_name in (
                    "kvdeck_core_save",
                    "kvdeck_core_load",
                    "kvdeck_core_fork",
                    "kvdeck_core_diff",
                ):
                    self.assertIn(tool_name, TOOL_BY_NAME)

                rpc_requests = [
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_core_save",
                            "arguments": {
                                "core_id": "mcp_core_1",
                                "tag": "mcp_v1",
                                "soul_preset": "strict_systems_engineer",
                                "save_dir": str(cores_dir),
                            },
                        },
                    },
                ]
                in_buf = io.StringIO("\n".join(json.dumps(r) for r in rpc_requests) + "\n")
                out_buf = io.StringIO()
                mcp.serve_stdio(in_stream=in_buf, out_stream=out_buf)
                resps = {r["id"]: r for r in (json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip())}

                self.assertEqual(len(resps[1]["result"]["tools"]), 9)
                self.assertFalse(resps[2]["result"]["isError"])
                mcp_bundle_1 = resps[2]["result"]["structuredContent"]["bundle_dir"]
                mcp_sha_1 = resps[2]["result"]["structuredContent"]["core_sha256"]

                # Now fork -> load -> diff via MCP JSON-RPC!
                rpc_requests_2 = [
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_core_fork",
                            "arguments": {
                                "src_bundle_dir": mcp_bundle_1,
                                "new_core_id": "mcp_core_2",
                                "soul_preset_override": "minimal_control",
                                "save_dir": str(cores_dir),
                            },
                        },
                    },
                ]
                in_buf2 = io.StringIO("\n".join(json.dumps(r) for r in rpc_requests_2) + "\n")
                out_buf2 = io.StringIO()
                mcp.serve_stdio(in_stream=in_buf2, out_stream=out_buf2)
                resp3 = json.loads(out_buf2.getvalue().strip())
                self.assertFalse(resp3["result"]["isError"])
                mcp_bundle_2 = resp3["result"]["structuredContent"]["bundle_dir"]
                self.assertEqual(resp3["result"]["structuredContent"]["parent_sha256"], mcp_sha_1)

                rpc_requests_3 = [
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_core_load",
                            "arguments": {"bundle_dir": mcp_bundle_2},
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "kvdeck_core_diff",
                            "arguments": {
                                "bundle_dir_a": mcp_bundle_1,
                                "bundle_dir_b": mcp_bundle_2,
                            },
                        },
                    },
                ]
                in_buf3 = io.StringIO("\n".join(json.dumps(r) for r in rpc_requests_3) + "\n")
                out_buf3 = io.StringIO()
                mcp.serve_stdio(in_stream=in_buf3, out_stream=out_buf3)
                resps3 = {r["id"]: r for r in (json.loads(ln) for ln in out_buf3.getvalue().splitlines() if ln.strip())}

                self.assertFalse(resps3[4]["result"]["isError"])
                self.assertEqual(resps3[4]["result"]["structuredContent"]["soul_id"], "minimal_control")
                self.assertEqual(kernel.active_memory_core.core_id, "mcp_core_2")

                self.assertFalse(resps3[5]["result"]["isError"])
                diff_out = resps3[5]["result"]["structuredContent"]
                self.assertFalse(diff_out["same_soul"])
                self.assertTrue(diff_out["same_world"])
                self.assertIn("convergence_score", diff_out)

                # Tampered bundle rejected cleanly via HTTP 400 + MCP isError=True
                (Path(mcp_bundle_2) / "basis.json").write_text("CORRUPTED", encoding="utf-8")
                code, r_bad = _http("POST", "/api/studio/core/load", {"bundle_dir": mcp_bundle_2})
                self.assertEqual(code, 400)
                self.assertFalse(r_bad["ok"])

                bad_mcp = mcp.handle_message({
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "kvdeck_core_load", "arguments": {"bundle_dir": mcp_bundle_2}},
                })
                self.assertTrue(bad_mcp["result"]["isError"])
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()

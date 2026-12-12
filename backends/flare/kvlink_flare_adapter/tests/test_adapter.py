"""Comprehensive zero-GPU unit test suite for kvlink_flare_adapter.

Covers:
  - All 9 KVLink Engine Laws (#1-#9) + 3 Guards (page-64/kpool=4, hard 64k floor, parse_special=False)
  - Official Qwen4 Thinking Mode sampling defaults
  - Pluggable CuratorPolicy abstract interface + HeuristicCuratorPolicy + custom neural mock
  - KVB2-FP8 split-precision binary codec round-trip, STATE_ROWS, core_parameters mismatch rejection,
    model_arch_id mismatch rejection, integrity corruption rejection, and BF16/FP8 E4M3FN math
  - FlareClient & AsyncFlareClient: core_parameters canonicalization, SSE telemetry (TTFT, tok/s,
    MeanGen, MaxGen, Cutoffs), 64-token message_boundaries, mock HTTP server round-trip, and
    Warm-KV 1-retry edit_file mismatch bounce-back (`extract_local_mismatch_window`).
"""
from __future__ import annotations

import asyncio
import json
import math
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from kvlink_flare_adapter import (
    AsyncFlareClient,
    BatchTelemetrySummary,
    CuratorCandidate,
    CuratorDecision,
    CuratorPolicy,
    FlareClient,
    FlareClientConfig,
    HARD_MIN_MAX_TOKENS,
    HeuristicCuratorPolicy,
    KVB2Brick,
    KVB2CompatibilityError,
    KVB2CoreParameterMismatchError,
    KVB2FormatError,
    KVB2GdnLayerState,
    KVB2Header,
    KVB2IntegrityError,
    KVB2QsaLayerData,
    KVB2StateRows,
    KVB2_MAGIC,
    MIN_BRICK_TOKENS,
    PAGE_TOKENS,
    QWEN4_THINKING_SAMPLING_DEFAULTS,
    Qwen4SamplingConfig,
    Slot0RepoMap,
    WARM_MANIFOLD_MIN_TOKENS,
    align_to_page64,
    assemble_kvlink_context,
    bf16_u16_to_f32,
    build_balanced_brick0,
    build_rich_join_table,
    build_schema_in_tail,
    canonicalize_f32,
    compute_message_boundaries,
    core_parameters_fp32_digest,
    dumps_kvb2,
    enforce_max_tokens_floor,
    ensure_warm_manifold_floor,
    estimate_tokens,
    evaluate_single_file_guard,
    extract_local_mismatch_window,
    f32_to_bf16_u16,
    f32_to_fp8_e4m3fn_u8,
    fp8_e4m3fn_u8_to_f32,
    has_off_domain_primer,
    is_kpool4_aligned,
    is_page64_aligned,
    load_kvb2,
    loads_kvb2,
    normalize_core_parameters,
    pack_bf16_list,
    pack_cohesive_files,
    pack_fp8_e4m3_list,
    parse_sse_stream,
    partition_bricks_and_inline_tail,
    rank_files_by_prompt_overlap,
    sanitize_recently_done,
    save_kvb2,
    unpack_bf16_list,
    unpack_fp8_e4m3_list,
    validate_context_sizing,
    validate_parse_special,
    verify_referential_integrity,
)


def _make_sample_repo(n_files: int = 12) -> List[Tuple[str, str]]:
    """Build a deterministic multi-file Python repository with distinct symbols & cross-file imports."""
    files: List[Tuple[str, str]] = []
    for i in range(n_files):
        prev_mod = f"mod_{i - 1:02d}" if i > 0 else "mod_00"
        cls_name = f"EngineNode{i:02d}"
        fn_name = f"compute_stage_{i:02d}"
        const_name = f"LIMIT_STAGE_{i:02d}"
        # Make each file comfortably > 256 tokens (> 1024 chars)
        body_lines = [
            f'"""Module {i:02d} implementing {cls_name} pipeline stage."""',
            f"from pkg.{prev_mod} import EngineNode{max(0, i - 1):02d}" if i > 0 else "import math",
            "",
            f"{const_name} = {100 + i * 7}",
            "",
            f"class {cls_name}:",
            f'    """Handles stage {i:02d} transformations and validation."""',
            "",
            f"    def prepare_{i:02d}(self, payload, scale=1.0):",
            "        result = []",
            "        for idx, item in enumerate(payload):",
            f"            result.append((idx + {i}) * scale + item)",
            "        return result",
            "",
            f"    def finalize_{i:02d}(self, values, threshold={const_name}):",
            "        total = sum(values)",
            "        return total if total <= threshold else threshold",
            "",
            f"def {fn_name}(items, factor=2.0):",
            f'    """Top-level helper for stage {i:02d}."""',
            f"    node = {cls_name}()",
            f"    prepped = node.prepare_{i:02d}(items, scale=factor)",
            f"    return node.finalize_{i:02d}(prepped)",
            "",
        ]
        # Add extra realistic helper methods so every file exceeds Law #5 threshold (~350t)
        for m in range(6):
            body_lines.extend([
                f"def helper_{i:02d}_{m}(x, y, offset={m}):",
                f"    acc = (x + y + offset) * {i + 1}",
                "    return acc if acc >= 0 else -acc",
                "",
            ])
        path = f"pkg/sub_{i // 4}/mod_{i:02d}.py"
        files.append((path, "\n".join(body_lines)))
    return files


class TestEngineLawsAndGuards(unittest.TestCase):
    def test_hard_64k_floor_and_official_qwen4_defaults(self) -> None:
        # Official Qwen4 Thinking Mode defaults
        d = QWEN4_THINKING_SAMPLING_DEFAULTS
        self.assertEqual(d.temperature, 1.0)
        self.assertEqual(d.top_p, 0.95)
        self.assertEqual(d.top_k, 20)
        self.assertEqual(d.min_p, 0.0)
        self.assertEqual(d.presence_penalty, 0.0)
        self.assertEqual(d.max_tokens, HARD_MIN_MAX_TOKENS)
        self.assertEqual(HARD_MIN_MAX_TOKENS, 65536)

        # Reject any sub-64k ceiling
        for bad in (0, 1024, 2048, 4096, 8192, 16384, 32768, 65535, True):
            with self.assertRaises(ValueError):
                enforce_max_tokens_floor(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                Qwen4SamplingConfig(max_tokens=bad)  # type: ignore[arg-type]

        self.assertEqual(enforce_max_tokens_floor(65536), 65536)
        self.assertEqual(enforce_max_tokens_floor(131072), 131072)
        self.assertEqual(validate_context_sizing(100000, 196608, 65536), 196608)
        with self.assertRaises(ValueError):
            validate_context_sizing(100000, 131072, 65536)

    def test_guards_page64_kpool4_and_parse_special(self) -> None:
        self.assertEqual(align_to_page64(0), 0)
        self.assertEqual(align_to_page64(1), 64)
        self.assertEqual(align_to_page64(64), 64)
        self.assertEqual(align_to_page64(65), 128)
        self.assertTrue(is_page64_aligned(128))
        self.assertTrue(is_kpool4_aligned(128))
        self.assertFalse(is_page64_aligned(68))
        self.assertTrue(is_kpool4_aligned(68))

        padded, pad_count = align_to_page64([10, 20, 30], pad_token_id=999)
        self.assertEqual(len(padded), PAGE_TOKENS)
        self.assertEqual(pad_count, 61)
        self.assertEqual(padded[:3], [10, 20, 30])
        self.assertTrue(all(x == 999 for x in padded[3:]))

        self.assertFalse(validate_parse_special(False))
        with self.assertRaises(ValueError):
            validate_parse_special(True)

    def test_law1_warm_manifold_floor_in_domain_only(self) -> None:
        tiny_files = [
            ("pkg/a.py", "def alpha(x):\n    return x + 1\n" * 15),
            ("pkg/b.py", "class Beta:\n    def run(self, y):\n        return y * 2\n" * 15),
        ]
        # Off-domain calibration prose MUST be stripped and replaced with in-domain excerpts
        polluted = (
            "### [T0_WARM_ANCHOR]\n"
            "Calibration Anchor 01: Mid-latitude baroclinic wave dynamics balance thermal wind shear.\n"
            "## pkg/a.py\n"
        )
        self.assertTrue(has_off_domain_primer(polluted))
        warm = ensure_warm_manifold_floor(polluted, tiny_files, min_tokens=WARM_MANIFOLD_MIN_TOKENS)
        self.assertFalse(has_off_domain_primer(warm))
        self.assertGreaterEqual(estimate_tokens(warm), WARM_MANIFOLD_MIN_TOKENS)
        self.assertIn("pkg/a.py", warm)
        self.assertIn("pkg/b.py", warm)

    def test_law2_cohesive_4k_8k_directory_packing(self) -> None:
        files = [
            ("pkg/alpha/a.py", "x = 1\n" * 400),  # 2400 chars
            ("pkg/alpha/b.py", "y = 2\n" * 400),  # 2400 chars
            ("pkg/beta/c.py", "z = 3\n" * 400),   # 2400 chars
            ("pkg/alpha/huge.py", "w = 4\n" * 4000),  # 24000 chars (>= target_chars)
        ]
        packed = pack_cohesive_files(files, target_chars=18000, max_chars=32000)
        # pkg/alpha/a.py + b.py should pack together; huge.py intact; pkg/beta/c.py separate dir
        self.assertEqual(len(packed), 3)
        members_sets = [set(b["members"]) for b in packed]  # type: ignore[arg-type]
        self.assertIn({"pkg/alpha/a.py", "pkg/alpha/b.py"}, members_sets)
        self.assertIn({"pkg/alpha/huge.py"}, members_sets)
        self.assertIn({"pkg/beta/c.py"}, members_sets)

    def test_law3_rich_back_join_table_and_stale_flags(self) -> None:
        files = _make_sample_repo(4)
        binder = build_rich_join_table(
            files,
            stale_flags={"pkg/sub_0/mod_01.py": "caller signature edited at rev=5"},
            ruled_out=["Tried monkeypatching mod_00 -> broke test_stage"],
        )
        self.assertIn("LIVE LINKAGE JOIN-TABLE (4 mounted files)", binder)
        self.assertIn("EngineNode00", binder)
        self.assertIn("imports: mod_00", binder)
        self.assertIn("[STALE: caller signature edited at rev=5]", binder)
        self.assertIn("[RULED_OUT_DEAD_ENDS]", binder)
        # Single file returns empty string (Law #7)
        self.assertEqual(build_rich_join_table(files[:1]), "")

    def test_law4_schema_in_tail_positive_phrasing(self) -> None:
        tail = build_schema_in_tail(
            contract="Return a valid JSON object containing file_path and verbatim SEARCH/REPLACE blocks.",
            tool_names=("edit_file", "run_tests"),
            output_format="JSON",
        )
        self.assertIn("OUTPUT & TOOL CONTRACT", tail)
        self.assertIn("edit_file, run_tests", tail)
        # Negative phrasing rejected when strict_positive=True
        with self.assertRaises(ValueError):
            build_schema_in_tail("Do not emit markdown fences and never invent paths.")

    def test_law5_inline_tail_routing_and_canary_hygiene(self) -> None:
        files = [
            ("pkg/small.py", "SHORT_CONST = 1\n"),
            ("pkg/large.py", "def big_fn(x):\n    return x + 1\n" * 120),
        ]
        bricks, inline = partition_bricks_and_inline_tail(files, min_brick_tokens=MIN_BRICK_TOKENS)
        self.assertEqual([f for f, _ in bricks], ["pkg/large.py"])
        self.assertEqual([f for f, _ in inline], ["pkg/small.py"])

        done = [
            "Updated router timeout to 30s",
            "Removed old canary SECRET_CANARY_991 from config.py",
            "Verified pytest green",
        ]
        cleaned = sanitize_recently_done(done, deleted_canaries=["SECRET_CANARY_991"])
        self.assertEqual(len(cleaned), 2)
        self.assertTrue(all("SECRET_CANARY_991" not in item for item in cleaned))

    def test_law6_patchable_slot0_repo_map(self) -> None:
        files = [
            ("a.py", "CONST_ALPHA = 1\ndef foo():\n    pass\n"),
            ("b.py", "CONST_BETA = 2\ndef bar():\n    pass\n"),
        ]
        slot0 = Slot0RepoMap(files)
        self.assertTrue(slot0.active)
        init_slots = slot0.initial_slots()
        self.assertEqual(init_slots[0]["id"], "__repo_map__")
        self.assertIn("foo", init_slots[0]["text"])

        # Patch b.py -> Slot-0 __repo_map__ must refresh dynamically with new symbol
        patches = slot0.apply_patch([{"id": "b.py", "text": "CONST_GAMMA = 9\ndef baz_updated():\n    pass\n"}])
        self.assertEqual(patches[0]["id"], "__repo_map__")
        self.assertIn("baz_updated", patches[0]["text"])
        self.assertIn("CONST_GAMMA", patches[0]["text"])
        self.assertNotIn("CONST_BETA", patches[0]["text"])

        # Single-file Slot0RepoMap honors Law #7 (inactive)
        single = Slot0RepoMap(files[:1])
        self.assertFalse(single.active)
        self.assertEqual([s["id"] for s in single.initial_slots()], ["a.py"])

    def test_law7_single_file_guard(self) -> None:
        single = _make_sample_repo(1)
        decision = evaluate_single_file_guard(single)
        self.assertTrue(decision.is_single_file)
        self.assertFalse(decision.include_slot0_repo_map)
        self.assertFalse(decision.include_brick0)
        self.assertFalse(decision.include_back_binder)
        self.assertEqual(decision.gdn_compose_mode, "NAIVE_LAST")
        self.assertEqual(decision.pos_delta, 0)

        ctx = assemble_kvlink_context(single, prompt="Fix compute_stage_00 in mod_00.py")
        self.assertEqual(ctx.brick0, "")
        self.assertEqual(ctx.back_binder, "")
        self.assertTrue(ctx.single_file_guard.is_single_file)
        self.assertTrue(ctx.integrity.ok)

    def test_law8_open_tab_last_ranking_zero_oracle(self) -> None:
        files = _make_sample_repo(8)
        prompt = "Bug in pkg/sub_0/mod_02.py inside EngineNode02.finalize_02 when threshold overflows."
        ordered, hot_last = rank_files_by_prompt_overlap(
            prompt,
            files,
            open_tabs=["pkg/sub_1/mod_05.py"],
        )
        # Hottest two files (open tab mod_05 + prompt-named mod_02) MUST appear LAST
        last_two = {ordered[-1][0], ordered[-2][0]}
        self.assertEqual(last_two, {"pkg/sub_0/mod_02.py", "pkg/sub_1/mod_05.py"})
        self.assertEqual(set(hot_last), last_two)

    def test_law9_balanced_tight_brick0_never_starves_late_files(self) -> None:
        # 15-file repo: classic greedy Brick-0 starves files 10..14; Law #9 round-robin MUST include all 15!
        files = _make_sample_repo(15)
        brick0 = build_balanced_brick0(files, repo="testrepo")
        binder = build_rich_join_table(files)

        tok_est = estimate_tokens(brick0)
        self.assertGreaterEqual(tok_est, WARM_MANIFOLD_MIN_TOKENS)
        self.assertLessEqual(tok_est, 950)  # stays tight (~580-750t even with 15 files)
        self.assertFalse(has_off_domain_primer(brick0))

        # Every single late file (including mod_14.py!) MUST be present with at least one AST symbol
        for fid, _ in files:
            self.assertIn(f"## {fid}", brick0)
            self.assertIn(f"- [{fid}]", binder)
        self.assertIn("EngineNode14", brick0)

        report = verify_referential_integrity(brick0, binder, files)
        self.assertTrue(report.ok, f"Unexpected integrity failure: {report}")

        # Phantom file injection must be caught
        bad_brick0 = brick0 + "\n## pkg/phantom/nonexistent.py\n  class GhostClass\n"
        bad_report = verify_referential_integrity(bad_brick0, binder, files)
        self.assertFalse(bad_report.ok)
        self.assertIn("pkg/phantom/nonexistent.py", bad_report.phantom_files)

        # Phantom symbol injection must be caught
        bad_sym_b0 = brick0.replace("EngineNode00", "TotallyFabricatedClass")
        sym_report = verify_referential_integrity(bad_sym_b0, binder, files)
        self.assertFalse(sym_report.ok)
        self.assertTrue(any("TotallyFabricatedClass" in s for s in sym_report.phantom_symbols))

    def test_curator_policy_interface_and_custom_swap(self) -> None:
        files = _make_sample_repo(5)
        policy = HeuristicCuratorPolicy()
        cands = [CuratorCandidate(file_id=fid, content=src) for fid, src in files]
        dec = policy.rank_and_select("Fix compute_stage_03", cands, token_budget=50000)
        self.assertEqual(dec.policy_name, "heuristic_laws58_v1")
        self.assertEqual(dec.mounted_files[-1][0], "pkg/sub_0/mod_03.py")

        # Live signals check (Discovery #3 triggers)
        self.assertEqual(
            policy.should_fetch_or_evict({"dflash2_survival": 0.2, "qsa_jaccard_churn": 0.8}, [])["action"],
            "dead_branch_rewind",
        )
        self.assertEqual(
            policy.should_fetch_or_evict({"qsa_score_margin": 0.01, "h_top20": 3.1}, [])["action"],
            "kv_fetch",
        )

        # Verify custom neural CuratorPolicy subclass plugs cleanly into assemble_kvlink_context
        class MockMicroCurator(CuratorPolicy):
            @property
            def name(self) -> str:
                return "mock_micro_curator_1b"

            def rank_and_select(self, prompt, candidates, token_budget, open_tabs=(), min_brick_tokens=256):
                # Force mod_04 last regardless of prompt
                ordered = sorted(candidates, key=lambda c: c.file_id == "pkg/sub_1/mod_04.py")
                return CuratorDecision(
                    mounted_files=[(c.file_id, c.content) for c in ordered],
                    inline_tail_files=[],
                    evicted_ids=[],
                    hot_last_ids=["pkg/sub_1/mod_04.py"],
                    policy_name=self.name,
                )

            def should_fetch_or_evict(self, live_signals, mounted_ids):
                return {"action": "continue"}

        ctx = assemble_kvlink_context(
            files,
            prompt="Inspect mod_00",
            curator=MockMicroCurator(),
            schema_contract="Return valid JSON with exact file paths.",
        )
        self.assertEqual(ctx.ordered_bricks[-1][0], "pkg/sub_1/mod_04.py")
        self.assertTrue(ctx.integrity.ok)


class TestKVB2FP8Codec(unittest.TestCase):
    def _build_sample_brick(self, steering_scale: float = 0.0, with_state_rows: bool = True) -> KVB2Brick:
        n_tokens = 64
        n_kv_heads = 2
        head_dim = 256
        rotary_dim = 64
        nope_dim = head_dim - rotary_dim
        comp_recs = 16
        comp_dim = 128

        header = KVB2Header(
            orig_pos_offset=512,
            n_tokens=n_tokens,
            page_tokens=64,
            align_kpool4=True,
            n_qsa_layers=2,
            n_gdn_layers=2 if with_state_rows else 0,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            compressed_records_per_page=comp_recs,
            compressed_head_dim=comp_dim,
            k_descale=0.125,
            v_descale=0.25,
            model_arch_id="WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202",
            core_parameters={"steering_scale": steering_scale},
            extra_meta={"brick_id": "pkg/mod_01.py"},
        )

        qsa_layers: List[KVB2QsaLayerData] = []
        for l_idx, layer_id in enumerate((3, 7)):
            k_rot_vals = [math.sin(i * 0.01 + l_idx) for i in range(n_tokens * n_kv_heads * rotary_dim)]
            k_nope_vals = [((i % 17) - 8) * 0.125 for i in range(n_tokens * n_kv_heads * nope_dim)]
            v_vals = [((i % 13) - 6) * 0.25 for i in range(n_tokens * n_kv_heads * head_dim)]
            comp_vals = [math.cos(i * 0.02 + l_idx) for i in range(1 * comp_recs * comp_dim)]
            qsa_layers.append(
                KVB2QsaLayerData(
                    layer_id=layer_id,
                    k_rotary_bf16=pack_bf16_list(k_rot_vals),
                    k_nope_fp8=pack_fp8_e4m3_list(k_nope_vals, descale=header.k_descale),
                    v_fp8=pack_fp8_e4m3_list(v_vals, descale=header.v_descale),
                    compressed_k_bf16=pack_bf16_list(comp_vals),
                    k_descale=header.k_descale,
                    v_descale=header.v_descale,
                )
            )

        state_rows = None
        if with_state_rows:
            gdn_layers = [
                KVB2GdnLayerState(
                    layer_id=lid,
                    recurrent_fp32=struct.pack("<64f", *[float(i + lid) * 0.01 for i in range(64)]),
                    conv1d_bf16=pack_bf16_list([0.25 * (i % 5) for i in range(32)]),
                )
                for lid in (0, 1)
            ]
            state_rows = KVB2StateRows(
                gdn_layers=gdn_layers,
                ple_history=(1024, 2048),
                consumed_tokens=576,
                rope_delta=0,
                ple_conv_bf16=pack_bf16_list([0.5, -0.5, 1.0, -1.0]),
                last_hidden_bf16=pack_bf16_list([0.1, 0.2, 0.3, 0.4]),
                gdn_shape_meta={"recurrent_shape": [2, 4, 8]},
            )

        return KVB2Brick(header=header, qsa_layers=qsa_layers, state_rows=state_rows)

    def test_bf16_and_fp8_e4m3fn_reference_math(self) -> None:
        vals = [-448.0, -3.5, -0.25, 0.0, 0.125, 1.5, 16.0, 448.0]
        raw_bf16 = pack_bf16_list(vals)
        back_bf16 = unpack_bf16_list(raw_bf16)
        for a, b in zip(vals, back_bf16):
            self.assertAlmostEqual(a, b, places=2)

        raw_fp8 = pack_fp8_e4m3_list(vals, descale=1.0)
        back_fp8 = unpack_fp8_e4m3_list(raw_fp8, descale=1.0)
        for a, b in zip(vals, back_fp8):
            self.assertAlmostEqual(a, b, delta=max(0.05, abs(a) * 0.07))
        # Clamp saturation above 448
        self.assertEqual(fp8_e4m3fn_u8_to_f32(f32_to_fp8_e4m3fn_u8(9999.0)), 448.0)
        self.assertEqual(bf16_u16_to_f32(f32_to_bf16_u16(1.0)), 1.0)

    def test_kvb2_binary_round_trip_and_file_io(self) -> None:
        brick = self._build_sample_brick(steering_scale=0.0, with_state_rows=True)
        blob = dumps_kvb2(brick)
        self.assertTrue(blob.startswith(KVB2_MAGIC))
        self.assertEqual(len(brick.sha256_hex), 64)

        loaded = loads_kvb2(
            blob,
            expected_model_arch_id="WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202",
            expected_core_parameters={"steering_scale": -0.0},  # -0.0 canonicalizes to +0.0!
        )
        self.assertEqual(loaded.header.orig_pos_offset, 512)
        self.assertEqual(loaded.header.page_tokens, 64)
        self.assertTrue(loaded.header.align_kpool4)
        self.assertEqual(loaded.header.core_parameters, {"steering_scale": 0.0})
        self.assertEqual(len(loaded.qsa_layers), 2)
        self.assertEqual(loaded.qsa_layers[0].k_rotary_bf16, brick.qsa_layers[0].k_rotary_bf16)
        self.assertEqual(loaded.qsa_layers[0].k_nope_fp8, brick.qsa_layers[0].k_nope_fp8)
        self.assertEqual(loaded.qsa_layers[0].v_fp8, brick.qsa_layers[0].v_fp8)
        self.assertEqual(loaded.qsa_layers[0].compressed_k_bf16, brick.qsa_layers[0].compressed_k_bf16)
        assert loaded.state_rows is not None
        self.assertEqual(loaded.state_rows.ple_history, (1024, 2048))
        self.assertEqual(loaded.state_rows.consumed_tokens, 576)
        self.assertEqual(len(loaded.state_rows.gdn_layers), 2)
        self.assertEqual(loaded.state_rows.gdn_layers[1].recurrent_fp32, brick.state_rows.gdn_layers[1].recurrent_fp32)  # type: ignore[union-attr]

        with tempfile.TemporaryDirectory() as td:
            p = save_kvb2(Path(td) / "sample.kvb2", brick)
            from_disk = load_kvb2(p, expected_core_parameters={"steering_scale": 0.0})
            self.assertEqual(from_disk.sha256_hex, brick.sha256_hex)

    def test_kvb2_core_parameters_mismatch_and_integrity_rejection(self) -> None:
        brick_s0 = self._build_sample_brick(steering_scale=0.0, with_state_rows=False)
        blob_s0 = dumps_kvb2(brick_s0)

        # Cross-scale manifold leak MUST be rejected (steering_scale 0.0 vs 1.0)
        self.assertNotEqual(
            core_parameters_fp32_digest({"steering_scale": 0.0}),
            core_parameters_fp32_digest({"steering_scale": 1.0}),
        )
        with self.assertRaises(KVB2CoreParameterMismatchError):
            loads_kvb2(blob_s0, expected_core_parameters={"steering_scale": 1.0})

        # Model architecture mismatch MUST be rejected
        with self.assertRaises(KVB2CompatibilityError):
            loads_kvb2(blob_s0, expected_model_arch_id="OTHER-MODEL-ARCH")

        # 1-bit payload corruption MUST be rejected
        corrupted = bytearray(blob_s0)
        corrupted[len(corrupted) // 2] ^= 0x01
        with self.assertRaises(KVB2IntegrityError):
            loads_kvb2(bytes(corrupted))

        # Bad magic MUST be rejected
        with self.assertRaises(KVB2FormatError):
            loads_kvb2(b"KVB1" + blob_s0[4:])


class TestFlareClientAndBounceBack(unittest.TestCase):
    def test_core_parameters_canonicalization_and_validation(self) -> None:
        self.assertEqual(canonicalize_f32(-0.0), 0.0)
        self.assertEqual(math.copysign(1.0, canonicalize_f32(-0.0)), 1.0)
        self.assertEqual(normalize_core_parameters({"steering_scale": -0.0, "dpo_scale": 0.5}), {
            "dpo_scale": 0.5,
            "steering_scale": 0.0,
        })
        for bad in (True, float("nan"), float("inf"), 1e300, 1e-60, "0.5"):
            with self.assertRaises(ValueError):
                normalize_core_parameters({"steering_scale": bad})  # type: ignore[dict-item]

    def test_message_boundaries_64_token_alignment(self) -> None:
        info = compute_message_boundaries([520, 100, 64, 130], page_tokens=64, align_each_slot=True)
        self.assertTrue(info["all_page_aligned"])
        self.assertEqual(info["aligned_lengths"], [576, 128, 64, 192])
        self.assertEqual(info["pad_counts"], [56, 28, 0, 62])
        self.assertEqual(info["boundaries"], [576, 704, 768, 960])
        self.assertEqual(info["total_tokens"], 960)

    def test_sse_stream_parsing_and_batch_telemetry(self) -> None:
        sse_lines = [
            'data: {"model":"warmind-qwen4","choices":[{"delta":{"reasoning_content":"Checking mod_02..."}}]}',
            'data: {"model":"warmind-qwen4","choices":[{"delta":{"reasoning_content":" Found bug."}}]}',
            'data: {"model":"warmind-qwen4","choices":[{"delta":{"content":"Patched safely."},"finish_reason":"stop"}],"usage":{"prompt_tokens":4096,"completion_tokens":420}}',
            "data: [DONE]",
        ]
        ticks = iter([10.0, 10.050, 10.550])  # 50 ms TTFT, 500 ms decode -> 840 tok/s
        res = parse_sse_stream(
            sse_lines,
            max_tokens=65536,
            core_parameters={"steering_scale": 0.0},
            loop_breaker_mode="monitor",
            clock=lambda: next(ticks),
        )
        self.assertEqual(res.prompt_tokens, 4096)
        self.assertEqual(res.completion_tokens, 420)
        self.assertAlmostEqual(res.ttft_ms, 50.0, places=2)
        self.assertAlmostEqual(res.gen_ms, 500.0, places=2)
        self.assertAlmostEqual(res.gen_tps, 840.0, places=1)
        self.assertTrue(res.closed_think)
        self.assertFalse(res.cutoff)
        self.assertEqual(res.final_ans, "Patched safely.")
        self.assertIn("Found bug.", res.reasoning_text)

        # Cutoff detection when finish_reason == "length"
        cutoff_lines = [
            'data: {"choices":[{"delta":{"reasoning_content":"infinite loop..."},"finish_reason":"length"}],"usage":{"prompt_tokens":1024,"completion_tokens":65536}}',
            "data: [DONE]",
        ]
        res_cut = parse_sse_stream(
            cutoff_lines,
            max_tokens=65536,
            core_parameters={"steering_scale": 0.0},
            loop_breaker_mode="active",
        )
        self.assertTrue(res_cut.cutoff)
        self.assertFalse(res_cut.closed_think)

        summary = BatchTelemetrySummary.from_results([res, res_cut])
        self.assertEqual(summary.count, 2)
        self.assertEqual(summary.max_gen, 65536)
        self.assertEqual(summary.cutoffs, 1)
        self.assertEqual(summary.closed_think_count, 1)

    def test_edit_file_mismatch_bounce_back_window(self) -> None:
        lines = [f"def fn_{i}(val):" for i in range(1, 80)]
        source_lines = []
        for i in range(1, 60):
            source_lines.append(f"def handler_{i}(req, timeout=30):")
            source_lines.append(f"    token = req.get('tok_{i}')")
            source_lines.append(f"    return token or 'default_{i}'")
            source_lines.append("")
        file_content = "\n".join(source_lines)

        # Exact match check
        exact_search = "def handler_25(req, timeout=30):\n    token = req.get('tok_25')"
        exact_res = extract_local_mismatch_window(file_content, exact_search, file_path="pkg/handlers.py")
        self.assertTrue(exact_res["matched_exact"])
        self.assertEqual(exact_res["similarity"], 1.0)

        # Near-miss search block (typo in timeout=60 instead of 30)
        bad_search = "def handler_25(req, timeout=60):\n    token = req.get('tok_25')\n    return token or 'default_25'"
        win = extract_local_mismatch_window(file_content, bad_search, file_path="pkg/handlers.py", context_lines=4)
        self.assertFalse(win["matched_exact"])
        self.assertGreater(win["similarity"], 0.85)
        self.assertIn("def handler_25(req, timeout=30):", win["best_match_excerpt"])
        self.assertIn("pkg/handlers.py", win["retry_prompt"])
        self.assertLessEqual(win["end_line"] - win["start_line"] + 1, 40)

    def test_sync_and_async_client_against_mock_helios_http_server(self) -> None:
        captured: List[Dict[str, Any]] = []

        class MockHeliosHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "WARMIND-Qwen4-35B-A3B"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(n).decode("utf-8"))
                captured.append({"path": self.path, "body": req_json})
                if self.path == "/v1/kv/patch":
                    body = json.dumps({"ok": True, "patched": len(req_json.get("patches", []))}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/chat/completions":
                    sse = (
                        'data: {"model":"WARMIND-Qwen4-35B-A3B","choices":[{"delta":{"reasoning_content":"Plan..."}}]}\n\n'
                        'data: {"model":"WARMIND-Qwen4-35B-A3B","choices":[{"delta":{"content":"OK_RESULT"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1280,"completion_tokens":64}}\n\n'
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                self.send_response(404)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHeliosHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cfg = FlareClientConfig(
                base_url=f"http://127.0.0.1:{port}",
                core_parameters={"steering_scale": -0.0},
                loop_breaker_mode="monitor",
            )
            client = FlareClient(cfg)

            # Hard 64k floor rejection happens BEFORE hitting HTTP
            with self.assertRaises(ValueError):
                client.chat_completion([{"role": "user", "content": "hi"}], max_tokens=8192)

            bounds = compute_message_boundaries([128, 256])["boundaries"]
            res = client.chat_completion(
                [{"role": "user", "content": "Analyze"}],
                message_boundaries=bounds,
            )
            self.assertEqual(res.final_ans, "OK_RESULT")
            self.assertEqual(res.core_parameters, {"steering_scale": 0.0})
            self.assertEqual(res.loop_breaker_mode, "monitor")
            self.assertEqual(captured[-1]["body"]["max_tokens"], 65536)
            self.assertEqual(captured[-1]["body"]["message_boundaries"], [128, 384])

            patch_res = client.kv_patch([{"id": "a.py", "text": "x = 1"}], slot_boundaries=bounds)
            self.assertTrue(patch_res["ok"])

            # Async client parity + 64k rejection
            aclient = AsyncFlareClient(cfg)

            async def _run_async() -> None:
                with self.assertRaises(ValueError):
                    await aclient.chat_completion([{"role": "user", "content": "hi"}], max_tokens=16384)
                ares = await aclient.chat_completion([{"role": "user", "content": "Async check"}])
                self.assertEqual(ares.final_ans, "OK_RESULT")

            asyncio.run(_run_async())
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

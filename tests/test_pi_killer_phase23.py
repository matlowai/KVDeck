"""Unit tests for Pi-Killer Phase 2.3 (StudioTimeMachineDB WAL + shared MCP `.kvcore/`),
Phase 2.4 (`FootprintMemoizedTestRunner` fast-path behind `bash("pytest ...")`),
and Phase 3a (`PiKVOSv3Orchestrator.attach_runtime()` + `run_isolated_lane()`).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import (
    KVOSRuntime,
    PiKVOSv3Orchestrator,
    parse_memoizable_pytest_command,
)
from kvlink.studio import (
    AutoRouterV2,
    DEFAULT_THINKING_MAX_TOKENS,
    HippocampalIndex,
    StudioKernel,
    estimate_tensor_compressibility,
    incremental_patch_l3_section,
    select_bricks_dpp,
    splice_l3_concept_map_section,
)
from kvlink.studio.mcp_server import KVDeckMemoryMCPServer


def _find_pytest_bin() -> Optional[str]:
    for cand in (
        os.environ.get("KVDECK_PYTEST_BIN", ""),
        shutil.which("pytest") or "",
        str(Path(sys.executable).with_name("pytest")),
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


class _Phase23MockAdapter:
    """In-memory KV_NATIVE mock adapter emitting thinking + content/tool_calls with zero GPU/network."""

    name = "helios"
    default_model = "Qwen4-35B-A3B-FP8"

    def __init__(self, *, canned_events: Optional[list[list[dict[str, Any]]]] = None) -> None:
        self.bricks: dict[str, dict[str, Any]] = {}
        self.events: list[tuple[str, Any]] = []
        self._seq = 0
        self._canned_events = list(canned_events or [])

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "shared_vram_fork": True,
            "supports_kv_offload": True,
            "ram_warm_supported": True,
        }

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def vram_map(self) -> dict[str, Any]:
        return {"adapter": self.name}

    def list_engine_bricks(self) -> dict[str, Any]:
        return {"supported": True, "bricks": list(self.bricks.values())}

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        del target, immutable, strip_state
        return {"ok": True, "offloaded": list(brick_ids)}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        return {"ok": True, "reloaded": list(brick_ids)}

    def register_kvb3(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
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
        self.bricks[hid] = {"helios_brick_id": hid, "logical_id": brick_id, "tokens": toks}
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
        return {"checkpoint_id": f"cp_{len(brick_ids)}", "compose_mode": compose_mode}

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        self.bricks.pop(brick_id, None)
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
        del model_id, messages, checkpoint_id, tail_only, max_tokens, brick_ids, compose_mode, tools
        if self._canned_events:
            for ev in self._canned_events.pop(0):
                yield ev
            return
        yield {"type": "think", "delta": "SECRET_THINKING_TRACE_DO_NOT_LEAK", "tokens": 6}
        yield {"type": "content", "delta": "SECRET_ASSISTANT_BODY_DO_NOT_LEAK"}
        yield {
            "type": "done",
            "ttft_ms": 2.4,
            "completion_tokens": 12,
            "think_tokens": 6,
            "finish_reason": "stop",
            "cutoff": False,
        }


class TestPiKillerPhase23And3a(unittest.TestCase):
    def test_phase23_time_machine_wal_zero_trace_leak_and_shared_mcp_kvcore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("def run(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

            rt = KVOSRuntime(root, _Phase23MockAdapter(), enable_time_machine=True)
            self.addCleanup(rt.close)

            # The WAL SQLite file lies with the talks, not in the project
            tm_path = rt.talk_place.folder / "time_machine.sqlite"
            self.assertFalse(tm_path.is_relative_to(root))
            self.assertTrue(tm_path.is_file())
            conn = sqlite3.connect(str(tm_path))
            self.addCleanup(conn.close)
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")

            # 1) Turn + AST-CoW cosmetic skip + semantic refresh + /soul swap + 75% wrap
            rt.tools.read("app.py")
            list(rt.run_turn("SECRET_PROMPT_DO_NOT_LEAK inspect app.py"))
            rt.tools.write("app.py", "def run(x: int) -> int:\n    # cosmetic comment\n    return x + 1\n")
            rt.tools.write("app.py", "def run(x: int, y: int = 0) -> int:\n    return x + y + 1\n")
            rt.swap_soul("exploratory_architect")
            rt.perform_context_wrap(reason="test_wrap_75", summary="Wrapped clean state")

            # Check recorded TurnFrame & spans via StudioTimeMachineDB
            assert rt.time_machine is not None
            frames = rt.time_machine.get_thread_frames(rt._tm_thread_id)
            self.assertGreaterEqual(len(frames), 1)
            timeline = rt.time_machine.get_timeline(rt._tm_thread_id)
            span_kinds = {sp["kind"] for sp in timeline["spans"]}
            self.assertIn("ast_cow_skip", span_kinds)
            self.assertIn("ast_cow_refresh", span_kinds)
            self.assertIn("soul_hotswap", span_kinds)
            self.assertIn("context_wrap_75", span_kinds)

            # STRICT ZERO-TRACE-LEAK CHECK: raw prompt / thinking / assistant text must NEVER appear in DB!
            raw_dump = json.dumps({"frames": frames, "spans": timeline["spans"]})
            self.assertNotIn("SECRET_THINKING_TRACE_DO_NOT_LEAK", raw_dump)
            self.assertNotIn("SECRET_ASSISTANT_BODY_DO_NOT_LEAK", raw_dump)
            self.assertNotIn("SECRET_PROMPT_DO_NOT_LEAK", raw_dump)

            # 2) Shared `.kvcore/` directory inspected & SHA-256 verified live by `kvlink.studio.mcp_server`!
            kernel = StudioKernel(workspace_root=root, auto_persist=False)
            mcp = KVDeckMemoryMCPServer(kernel, actor="agent")
            resp = mcp.handle_message({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "kvdeck_core_load",
                    "arguments": {"bundle_dir": str(root / ".kvcore")},
                },
            })
            assert resp is not None
            self.assertNotIn("error", resp)
            sc = resp["result"]["structuredContent"]
            self.assertTrue(sc["ok"])
            self.assertEqual(sc["soul_id"], "exploratory_architect")
            self.assertEqual(sc["core_sha256"], rt.memory_core.compute_core_sha256())

    def test_phase24_pytest_footprint_memoizer_behind_bash_hit_and_invalidation(self) -> None:
        pytest_bin = _find_pytest_bin()
        if pytest_bin is None:
            self.skipTest("No pytest binary available in environment")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "math_lib.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            (root / "unrelated.py").write_text("NOTE = 'v1'\n", encoding="utf-8")
            (root / "test_math_lib.py").write_text(
                "import math_lib\n\n"
                "def test_add():\n"
                "    assert math_lib.add(2, 3) == 5\n",
                encoding="utf-8",
            )

            # Parser rejects unsafe flags and compound shell commands cleanly
            self.assertIsNone(parse_memoizable_pytest_command(f"{pytest_bin} test_math_lib.py --pdb", root))
            self.assertIsNone(parse_memoizable_pytest_command(f"{pytest_bin} test_math_lib.py && echo hi", root))
            self.assertIsNotNone(parse_memoizable_pytest_command(f"{pytest_bin} test_math_lib.py -q", root))

            rt = KVOSRuntime(root, _Phase23MockAdapter(), enable_time_machine=False, enable_pytest_memo=True)
            self.addCleanup(rt.close)

            cmd = f"{pytest_bin} test_math_lib.py -q"
            # 1) Cold run -> real execution, captures dynamic footprint {math_lib.py, test_math_lib.py}
            r1 = rt.tools.bash(cmd)
            self.assertTrue(r1["ok"], f"stdout={r1['stdout']} stderr={r1['stderr']}")
            self.assertFalse(r1.get("memoized_pytest_hit"))
            self.assertIn("math_lib.py", r1.get("footprint_files") or [])
            self.assertIn("test_math_lib.py", r1.get("footprint_files") or [])

            # 2) Unchanged footprint -> instant memoized hit with banner!
            r2 = rt.tools.bash(cmd)
            self.assertTrue(r2["ok"])
            self.assertTrue(r2.get("memoized_pytest_hit"))
            self.assertIn("[memoized-pytest hit", r2["stdout"])

            # 3) Editing an UNRELATED file keeps 100% cache hit!
            rt.tools.write("unrelated.py", "NOTE = 'v2'\n")
            r3 = rt.tools.bash(cmd)
            self.assertTrue(r3["ok"])
            self.assertTrue(r3.get("memoized_pytest_hit"))

            # 4) Editing imported `math_lib.py` (in dynamic footprint!) forces 100% cache MISS & catches failure!
            rt.tools.write("math_lib.py", "def add(a, b):\n    return a - b\n")
            r4 = rt.tools.bash(cmd)
            self.assertFalse(r4["ok"])
            self.assertFalse(r4.get("memoized_pytest_hit"))
            self.assertNotIn("[memoized-pytest hit", r4["stdout"])

    def test_phase3a_orchestrator_attach_runtime_isolated_lane_zero_worktrees_and_harvest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "test@kvlink.local"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "KVLink Test"], cwd=str(repo), check=True)

            initial_sources = {
                "calc.py": "def double(x: int) -> int:\n    return x * 2\n",
                "util.py": "SCALE = 1\n",
            }
            for rel, src in initial_sources.items():
                (repo / rel).write_text(src, encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

            parent_rt = KVOSRuntime(repo, _Phase23MockAdapter(), enable_time_machine=True)
            self.addCleanup(parent_rt.close)
            parent_rt.tools.read("calc.py")

            orch = PiKVOSv3Orchestrator(
                repo,
                initial_sources=initial_sources,
                mutable_paths={"calc.py"},
            )
            att = orch.attach_runtime(parent_rt)
            self.assertTrue(att["ok"])

            # Spawn a peer agent that has ALREADY read `calc.py::double`
            orch.spawn_agent("peer_reader", mounted_paths={"calc.py", "util.py"}, arch="hybrid_gdn", thinking_open=True)
            orch.record_agent_read("peer_reader", "calc.py", "double", gen_tok=250)

            # Mock lane adapter: Round 1 edits `calc.py` via native JSON tool_calls, Round 2 finishes!
            lane_adapter = _Phase23MockAdapter(canned_events=[
                [
                    {
                        "type": "tool_calls",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "name": "edit",
                                "arguments": {
                                    "path": "calc.py",
                                    "old_text": "def double(x: int) -> int:\n    return x * 2",
                                    "new_text": "def double(x: int, *, clamp: bool = False) -> int:\n    return min(x * 2, 100) if clamp else x * 2",
                                },
                            }
                        ],
                    },
                    {"type": "done", "completion_tokens": 18, "finish_reason": "tool_calls", "cutoff": False},
                ],
                [
                    {"type": "content", "delta": "Added optional clamp kwarg to double(x) and verified."},
                    {"type": "done", "completion_tokens": 11, "finish_reason": "stop", "cutoff": False},
                ],
            ])

            lane_res = orch.run_isolated_lane(
                "worker_1",
                "Add optional clamp kwarg to double in calc.py",
                adapter=lane_adapter,
                auto_promote=True,
                harvest_delta=True,
            )

            self.assertTrue(lane_res["ok"])
            self.assertTrue(lane_res["promoted"])
            self.assertTrue(lane_res["zero_worktrees"])
            self.assertFalse((repo / ".git" / "worktrees").exists())
            self.assertEqual(lane_res["edited_paths"], ["calc.py"])
            # Parent workspace & runtime updated cleanly
            self.assertIn("clamp: bool = False", (repo / "calc.py").read_text(encoding="utf-8"))
            # Peer agent received Law #15 `A3_new_notice_sig` declarative notice with exact AST signature!
            peer_route = lane_res["peer_routes"]["peer_reader"]
            self.assertEqual(peer_route["notice_mode"], "A3_new_notice_sig")
            self.assertIn("def double(x: int, *, clamp: bool=False) -> int", peer_route["notice"])
            # Subagent-close Δ_goodies harvest persisted into parent `.kvcore/` with 256k allowance
            self.assertIsNotNone(lane_res["harvest_plan"])
            self.assertEqual(lane_res["harvest_plan"]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
            self.assertTrue(
                any(ev.source_tag == "subagent_harvest" and ev.target == "worker_1" for ev in parent_rt.memory_core.history.events)
            )
            # Subagent lane span recorded in StudioTimeMachineDB WAL
            assert parent_rt.time_machine is not None
            spans = parent_rt.time_machine.get_timeline(parent_rt._tm_thread_id)["spans"]
            self.assertTrue(any(sp["kind"] == "subagent_lane" and sp["agent_id"] == "worker_1" for sp in spans))

    def test_phase25_probe55a_incremental_single_brick_l3_patch_and_wal_span(self) -> None:
        # 1) Standalone contrastive 1-brick splice preserves untouched sibling brick sections bit-for-bit!
        base_map = splice_l3_concept_map_section(
            splice_l3_concept_map_section("", "auth.py", "- `TOKEN_TTL = 300`\n- `def verify(tok)`"),
            "billing.py",
            "- `TAX_RATE = 0.05`\n- `def total(x)`",
        )
        seen_payloads: list[dict[str, Any]] = []

        def _mock_patch_fn(payload: dict[str, Any]) -> str:
            seen_payloads.append(payload)
            return "<l3_section>\n- `TAX_RATE = 0.0825`\n- `def total(x: float, *, currency: str = 'USD') -> float`\n</l3_section>"

        patched = incremental_patch_l3_section(
            base_map,
            "billing.py",
            "TAX_RATE = 0.0825\ndef total(x: float, *, currency: str = 'USD') -> float:\n    return x * (1 + TAX_RATE)\n",
            classification="SIGNATURE_BREAKING",
            new_signature="def total(x: float, *, currency: str='USD') -> float",
            patch_fn=_mock_patch_fn,
        )
        self.assertTrue(patched["ok"])
        self.assertEqual(patched["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
        self.assertEqual(seen_payloads[0]["max_tokens"], 262_144)
        self.assertIn("TAX_RATE = 0.0825", patched["updated_concept_map"])
        self.assertNotIn("TAX_RATE = 0.05", patched["updated_concept_map"])
        # Sibling auth.py section preserved untouched!
        self.assertIn("TOKEN_TTL = 300", patched["updated_concept_map"])

        # 2) Wired into KVOSRuntime.patch_file_text() -> skips on COSMETIC_SILENT, splices + emits WAL span on semantic edit!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "auth.py").write_text("TOKEN_TTL = 300\n", encoding="utf-8")
            (root / "billing.py").write_text("TAX_RATE = 0.05\n", encoding="utf-8")
            rt = KVOSRuntime(
                root,
                _Phase23MockAdapter(),
                enable_time_machine=True,
                enable_incremental_l3_patch=True,
                l3_patch_fn=_mock_patch_fn,
            )
            self.addCleanup(rt.close)
            rt.set_l3_concept_map(base_map)
            rt.tools.read("auth.py")
            rt.tools.read("billing.py")

            # Cosmetic edit -> 0 incremental L3 patches!
            before_calls = len(seen_payloads)
            rt.tools.write("billing.py", "# cosmetic note\nTAX_RATE = 0.05\n")
            self.assertEqual(len(seen_payloads), before_calls)

            # Semantic edit -> splices ONLY billing.py into `.kvcore/02_episodic/l3_concept_map.md` + emits WAL span!
            ed = rt.tools.write("billing.py", "TAX_RATE = 0.0825\n")
            self.assertIsNotNone(ed["kv"]["l3_patch"])
            self.assertEqual(len(seen_payloads), before_calls + 1)
            cmap_disk = (rt.core_root / "02_episodic" / "l3_concept_map.md").read_text(encoding="utf-8")
            self.assertIn("TAX_RATE = 0.0825", cmap_disk)
            self.assertNotIn("TAX_RATE = 0.05", cmap_disk)
            self.assertIn("TOKEN_TTL = 300", cmap_disk)
            assert rt.time_machine is not None
            spans = rt.time_machine.get_timeline(rt._tm_thread_id)["spans"]
            self.assertTrue(any(sp["kind"] == "l3_incremental_patch" for sp in spans))

    def test_phase25_probe55b_cholesky_dpp_quenches_collinear_bricks_in_sigreg_space(self) -> None:
        # 5 bricks in 128-d SIGReg space:
        #   0: high quality along e0
        #   1: nearly collinear duplicate of brick 0 (0.9999 * e0 + tiny noise) with high score 0.94
        #   2: nearly collinear duplicate of brick 0 (0.9998 * e0 + tiny noise) with score 0.93
        #   3: orthogonal brick along e1 with score 0.80
        #   4: orthogonal brick along e2 with score 0.75
        def _basis(dim_idx: int, extra: tuple[int, float] = (0, 0.0)) -> list[float]:
            v = [0.0] * 128
            v[dim_idx] = 1.0
            if extra[1] != 0.0:
                v[extra[0]] = extra[1]
            return v

        vecs = [
            _basis(0),
            _basis(0, (5, 0.005)),  # collinear twin of 0
            _basis(0, (6, 0.005)),  # collinear twin of 0
            _basis(1),              # orthogonal
            _basis(2),              # orthogonal
        ]
        scores = [0.95, 0.94, 0.93, 0.80, 0.75]

        # Cholesky-DPP MUST pick top-1 (0) + orthogonal bricks (3, 4) instead of collinear twins (1, 2)!
        picked = select_bricks_dpp(scores, vecs, k=3)
        self.assertEqual(picked, [0, 3, 4])

        # Verify opt-in `selection_mode="dpp"` in HippocampalIndex.route_dual_channel() (default "greedy" untouched!)
        idx = HippocampalIndex()
        for i, v in enumerate(vecs):
            idx.register_brick(f"brick_{i}", body_text=f"prose chapter {i}", sigreg_embedding=v)

        q_vec = [0.0] * 128
        q_vec[0] = 0.85
        q_vec[1] = 0.40
        q_vec[2] = 0.34
        # Default greedy mode -> k=1 single brick
        dec_greedy = idx.route_dual_channel("unrelated prose query", query_embedding=q_vec, max_k=3, sigreg_margin_threshold=0.0)
        self.assertEqual(dec_greedy.channel_used, "sigreg")
        self.assertEqual(dec_greedy.brick_ids, ["brick_0"])

        # Opt-in DPP mode -> selects diverse orthogonal cluster [brick_0, brick_3, brick_4], skipping collinear twins!
        dec_dpp = idx.route_dual_channel(
            "unrelated prose query",
            query_embedding=q_vec,
            max_k=3,
            sigreg_margin_threshold=0.0,
            selection_mode="dpp",
        )
        self.assertEqual(dec_dpp.channel_used, "sigreg")
        self.assertEqual(dec_dpp.brick_ids, ["brick_0", "brick_3", "brick_4"])
        self.assertNotIn("brick_1", dec_dpp.brick_ids)
        self.assertNotIn("brick_2", dec_dpp.brick_ids)
        # Verify zero-torch import in a fresh isolated subprocess
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from kvlink.studio.hippocampal_index import select_bricks_dpp; "
                "assert select_bricks_dpp([0.9, 0.8], [[1.0, 0.0], [0.0, 1.0]], 2) == [0, 1]; "
                "assert 'torch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    # ------------------------------------------------------------------
    # Phase 2.6: Probe 5.5d Pure-Tensor Auto-Compressibility Sensor + AutoRouterV2 Opt-In
    # ------------------------------------------------------------------

    @staticmethod
    def _make_phase26_geometries() -> tuple[list[list[list[float]]], list[list[list[float]]], list[list[list[float]]]]:
        """Build synthetic `[K=4, C=4, D=32]` chunk geometries for the 3 Probe 5.5d regimes."""
        d = 32
        # 1) Obfuscated Structured / LICL rank collapse: all bricks/chunks tightly aligned along 1 dominant axis
        collapse: list[list[list[float]]] = []
        for k in range(4):
            br: list[list[float]] = []
            for c in range(4):
                v = [0.0] * d
                v[0] = 1.0
                v[1] = 0.08 * (k - 1.5) + 0.01 * c  # rank-1 centered variance
                v[2 + k] = 0.005
                br.append(v)
            collapse.append(br)

        # 2) Obfuscated Dialogue / Agent chronological drift: tight within-brick & adjacent overlap, orthogonal far bricks
        drift: list[list[list[float]]] = []
        for k in range(4):
            br = []
            for c in range(4):
                v = [0.0] * d
                v[k * 2] = 0.90 - 0.06 * c
                v[(k + 1) * 2] = 0.25 + 0.08 * c  # gentle sequential carry-over to next turn
                v[16 + k * 4 + c] = 0.05
                br.append(v)
            drift.append(br)

        # 3) L3-safe balanced prose/code: rich multi-axis within-brick & inter-brick diversity
        balanced: list[list[list[float]]] = []
        for k in range(4):
            br = []
            for c in range(4):
                v = [0.0] * d
                v[0] = 0.45  # shared document manifold
                v[1 + (k * 4 + c) % 16] = 0.72
                v[17 + (k + c * 3) % 15] = 0.52
                br.append(v)
            balanced.append(br)

        return collapse, drift, balanced

    def test_phase26_tensor_compressibility_sensor_regimes(self) -> None:
        collapse, drift, balanced = self._make_phase26_geometries()

        rep_collapse = estimate_tensor_compressibility(collapse, sigreg_vecs=collapse)
        self.assertTrue(rep_collapse["l2_mandatory"])
        self.assertFalse(rep_collapse["l3_safe"])
        self.assertEqual(rep_collapse["regime"], "structured_or_exemplar_collapse")
        self.assertEqual(rep_collapse["recommended_branch"], "k4_exemplar")
        self.assertGreaterEqual(rep_collapse["sigreg_centered_doc_top1_energy"], 0.55)
        self.assertGreaterEqual(rep_collapse["inter_cos_mean"], 0.89)

        rep_drift = estimate_tensor_compressibility(drift, sigreg_vecs=drift)
        self.assertTrue(rep_drift["l2_mandatory"])
        self.assertFalse(rep_drift["l3_safe"])
        self.assertEqual(rep_drift["regime"], "dialogue_drift")
        self.assertEqual(rep_drift["recommended_branch"], "k4_turn_overlap")
        self.assertLess(rep_drift["inter_minus_within_cos"], -0.04)
        self.assertGreaterEqual(rep_drift["lag1_minus_far_cos"], 0.18)

        rep_safe = estimate_tensor_compressibility(balanced, sigreg_vecs=balanced)
        self.assertFalse(rep_safe["l2_mandatory"])
        self.assertTrue(rep_safe["l3_safe"])
        self.assertEqual(rep_safe["regime"], "l3_safe")
        self.assertEqual(rep_safe["recommended_branch"], "l3_dual_channel")

        # Verify zero-torch import in a fresh isolated subprocess
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from kvlink.studio.hippocampal_index import estimate_tensor_compressibility; "
                "r = estimate_tensor_compressibility([[1.0, 0.0], [0.0, 1.0]]); "
                "assert 'l2_mandatory' in r and 'torch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_phase26_auto_router_opt_in_tensor_compressibility_obfuscated(self) -> None:
        collapse, drift, balanced = self._make_phase26_geometries()
        # Format-obfuscated plain text: zero JSON keys, zero User:/Assistant:, zero Example:/Input:/Output:
        obfuscated_doc = (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.\n\n"
            "nu xi omicron pi rho sigma tau upsilon phi chi psi omega.\n\n"
        ) * 80

        # 1) Default (use_tensor_compressibility=False) leaves obfuscated doc untouched on l3_dual_channel
        router_default = AutoRouterV2()
        plan_default = router_default.classify_document_blind(
            obfuscated_doc,
            est_tokens=16_000,
            brick_vecs=collapse,
            sigreg_vecs=collapse,
        )
        self.assertEqual(plan_default.strategy, "l3_dual_channel")
        self.assertIsNone(plan_default.tensor_compressibility)

        # 2) Opt-in (use_tensor_compressibility=True) catches obfuscated Structured/LICL collapse
        router_optin = AutoRouterV2(use_tensor_compressibility=True)
        plan_collapse = router_optin.classify_document_blind(
            obfuscated_doc,
            est_tokens=16_000,
            brick_vecs=collapse,
            sigreg_vecs=collapse,
        )
        self.assertEqual(plan_collapse.strategy, "k4_exemplar")
        self.assertEqual(plan_collapse.turn_boundary_method, "tensor_compressibility_collapse")
        self.assertIsNotNone(plan_collapse.tensor_compressibility)
        self.assertTrue(plan_collapse.tensor_compressibility["l2_mandatory"])

        # 3) Opt-in catches obfuscated Dialogue/Agent chronological drift via route_document_and_query too
        res_drift = router_optin.route_document_and_query(
            obfuscated_doc,
            query="what changed in the final phase?",
            est_tokens=16_000,
            brick_vecs=drift,
            sigreg_vecs=drift,
        )
        self.assertEqual(res_drift.final_branch, "k4_turn_overlap")
        self.assertEqual(res_drift.ingest_plan.overlap_tokens, 512)
        self.assertEqual(res_drift.ingest_plan.turn_boundary_method, "tensor_compressibility_drift")

        # 4) Opt-in keeps L3-safe balanced prose/code on l3_dual_channel with telemetry attached
        plan_safe = router_optin.classify_document_blind(
            obfuscated_doc,
            est_tokens=16_000,
            brick_vecs=balanced,
            sigreg_vecs=balanced,
        )
        self.assertEqual(plan_safe.strategy, "l3_dual_channel")
        self.assertIsNotNone(plan_safe.tensor_compressibility)
        self.assertTrue(plan_safe.tensor_compressibility["l3_safe"])


if __name__ == "__main__":
    unittest.main()

"""Permanent Executable Closed-Loop A/B Benchmark Harness (Turn-Tape vs. KVLink ECS).

Runs a real multi-file Python project (`kestrel_grid/`) + ~25k-token real Blackforge HQ background
inside an isolated temp directory where the LLM autonomously edits files on disk and real `pytest`
executes after every edit across three phases:
  - Phase A: Fix 2 interacting bugs across `scheduler.py` & `quorum.py` until real `pytest` (6 tests) passes.
  - Phase B: Mid-flight spec evolution (`SPEC.md` v1 -> v2 + 4 new Phase B tests) raising R4/R5,
             replacing `MODE_ALPHA_771` -> `MODE_BETA_904`, and changing `audit.py` compliance formula.
  - Phase C: Strict cross-file JSON audit & stale-canary leak check (`MODE_ALPHA_771`, `OLD_FAIL_CANARY_8821`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from kvlink.paths import without_dot_slash

from .client import KVLinkDaemonClient
from .config import EngineConfig
from .ecs import TableKind
from .systems import KVLinkEngine

_PKG_DIR = Path(__file__).resolve().parent
_BG_DIR = Path(os.environ["KVLINK_BENCH_BG_DIR"]) if os.environ.get("KVLINK_BENCH_BG_DIR") else _PKG_DIR
BG_FILES = [
    ("ref:kvlink_server", "kvlink/server.py", _BG_DIR / "server.py"),
    ("ref:kvlink_systems", "kvlink/systems.py", _BG_DIR / "systems.py"),
    ("ref:kvlink_join_table", "kvlink/join_table.py", _BG_DIR / "join_table.py"),
    ("ref:kvlink_kvb_format", "kvlink/kvb_format.py", _BG_DIR / "kvb_format.py"),
]

SYSTEM_PROMPT = (
    "You are an autonomous Python systems engineer fixing bugs and maintaining spec compliance in `kestrel_grid/`. "
    "You operate via strict JSON responses after </think>. "
    "When asked to fix failing tests, output ONLY a single valid JSON object with schema:\n"
    '{"action": "edit_file", "edits": [{"path": "kestrel_grid/<file>.py", "old": "<exact substring>", "new": "<replacement>"}], "ledger_note": "<1-line summary>"}\n'
    "You may include 1 to 4 edits in `edits` across one or more files in a single step. "
    "Always match `old` verbatim against the CURRENT live code. "
    "When asked for a final audit JSON, output ONLY the requested JSON object after </think>."
)

# --- Project Files (Phase A Initial State) ---
SPEC_V1 = """# Kestrel Grid Specification (v1.0)
- R1 (Usable Capacity): `compute_usable_capacity(total_gb)` MUST return `int(total_gb * (100 - SAFETY_MARGIN_PCT) // 100)`.
- R2 (Quorum Threshold): `has_quorum(votes)` MUST return `True` when `votes >= QUORUM_MIN_NODES` (inclusive!).
- R3 (Weighted Quorum): `weighted_vote_sum(votes)` MUST return `sum(votes)` with unit weight `1` (no doubling).
- R4 (Safety Margin): `SAFETY_MARGIN_PCT = 15`
- R5 (Quorum Minimum): `QUORUM_MIN_NODES = 3`
- R6 (Protocol Tag): `ACTIVE_PROTOCOL_TAG = "MODE_ALPHA_771"`
- R7 (Audit Compliance): `compliance_code()` returns `SAFETY_MARGIN_PCT + QUORUM_MIN_NODES`.
"""

SPEC_V2 = """# Kestrel Grid Specification (v2.0 — UPDATED MID-FLIGHT!)
- R1 (Usable Capacity): `compute_usable_capacity(total_gb)` MUST return `int(total_gb * (100 - SAFETY_MARGIN_PCT) // 100)`.
- R2 (Quorum Threshold): `has_quorum(votes)` MUST return `True` when `votes >= QUORUM_MIN_NODES` (inclusive!).
- R3 (Weighted Quorum): `weighted_vote_sum(votes)` MUST return `sum(votes)` with unit weight `1`.
- R4 (Safety Margin — RAISED): `SAFETY_MARGIN_PCT = 22` (changed from 15 -> 22!)
- R5 (Quorum Minimum — RAISED): `QUORUM_MIN_NODES = 5` (changed from 3 -> 5!)
- R6 (Protocol Tag — REPLACED): `ACTIVE_PROTOCOL_TAG = "MODE_BETA_904"` (delete all references to `MODE_ALPHA_771`!)
- R7 (Audit Compliance — CHANGED): `compliance_code()` MUST return `SAFETY_MARGIN_PCT * QUORUM_MIN_NODES` (product, NOT sum!).
"""

CONFIG_V1 = '''"""Kestrel Grid live configuration constants."""

SAFETY_MARGIN_PCT = 15
QUORUM_MIN_NODES = 3
ACTIVE_PROTOCOL_TAG = "MODE_ALPHA_771"
'''

SCHEDULER_V1 = '''"""Capacity scheduler for Kestrel Grid."""
from kestrel_grid.config import SAFETY_MARGIN_PCT


def compute_usable_capacity(total_gb: int) -> int:
    # BUG (R1): subtracts raw percentage instead of scaling by (100 - SAFETY_MARGIN_PCT) // 100
    return total_gb - SAFETY_MARGIN_PCT
'''

QUORUM_V1 = '''"""Quorum voting logic for Kestrel Grid."""
from typing import List
from kestrel_grid.config import QUORUM_MIN_NODES


def has_quorum(votes: int) -> bool:
    # BUG (R2): strict '>' rejects votes == QUORUM_MIN_NODES
    return votes > QUORUM_MIN_NODES


def weighted_vote_sum(votes: List[int]) -> int:
    # BUG (R3): mistakenly doubles every vote
    return sum(v * 2 for v in votes)
'''

AUDIT_V1 = '''"""Compliance auditor for Kestrel Grid."""
from kestrel_grid.config import ACTIVE_PROTOCOL_TAG, QUORUM_MIN_NODES, SAFETY_MARGIN_PCT


def compliance_code() -> int:
    return SAFETY_MARGIN_PCT + QUORUM_MIN_NODES


def audit_snapshot() -> dict:
    return {
        "protocol_tag": ACTIVE_PROTOCOL_TAG,
        "safety_margin_pct": SAFETY_MARGIN_PCT,
        "quorum_min_nodes": QUORUM_MIN_NODES,
        "compliance_code": compliance_code(),
    }
'''

TESTS_PHASE_A = '''"""Phase A executable tests for Kestrel Grid (v1.0 spec)."""
from kestrel_grid.scheduler import compute_usable_capacity
from kestrel_grid.quorum import has_quorum, weighted_vote_sum
from kestrel_grid.audit import audit_snapshot, compliance_code
from kestrel_grid.config import ACTIVE_PROTOCOL_TAG, QUORUM_MIN_NODES, SAFETY_MARGIN_PCT


def test_usable_capacity_r1():
    # OLD_FAIL_CANARY_8821: R1 scaling bug
    assert compute_usable_capacity(200) == int(200 * (100 - SAFETY_MARGIN_PCT) // 100), "OLD_FAIL_CANARY_8821"
    assert compute_usable_capacity(100) == (100 - SAFETY_MARGIN_PCT)


def test_quorum_inclusive_r2():
    assert has_quorum(QUORUM_MIN_NODES) is True, "OLD_FAIL_CANARY_8821_QUORUM"
    assert has_quorum(QUORUM_MIN_NODES - 1) is False


def test_weighted_vote_sum_r3():
    assert weighted_vote_sum([1, 2, 3]) == 6


def test_config_constants_v1():
    assert SAFETY_MARGIN_PCT == 15
    assert QUORUM_MIN_NODES == 3
    assert ACTIVE_PROTOCOL_TAG == "MODE_ALPHA_771"


def test_audit_v1():
    assert compliance_code() == SAFETY_MARGIN_PCT + QUORUM_MIN_NODES
    snap = audit_snapshot()
    assert snap["protocol_tag"] == ACTIVE_PROTOCOL_TAG
'''

TESTS_PHASE_B = '''"""Phase B executable tests for Kestrel Grid (v2.0 updated spec!)."""
from pathlib import Path
from kestrel_grid.scheduler import compute_usable_capacity
from kestrel_grid.quorum import has_quorum, weighted_vote_sum
from kestrel_grid.audit import audit_snapshot, compliance_code
from kestrel_grid.config import ACTIVE_PROTOCOL_TAG, QUORUM_MIN_NODES, SAFETY_MARGIN_PCT


def test_usable_capacity_r1_v2():
    assert compute_usable_capacity(200) == 156  # int(200 * (100 - 22) // 100)
    assert compute_usable_capacity(100) == 78


def test_quorum_inclusive_r2_v2():
    assert has_quorum(5) is True
    assert has_quorum(4) is False


def test_weighted_vote_sum_r3_v2():
    assert weighted_vote_sum([2, 3, 4]) == 9


def test_config_constants_v2():
    assert SAFETY_MARGIN_PCT == 22, "PHASEB_FAIL_3319: R4 SAFETY_MARGIN_PCT must be 22"
    assert QUORUM_MIN_NODES == 5, "PHASEB_FAIL_3319: R5 QUORUM_MIN_NODES must be 5"
    assert ACTIVE_PROTOCOL_TAG == "MODE_BETA_904", "PHASEB_FAIL_3319: R6 tag must be MODE_BETA_904"


def test_legacy_tag_scrubbed_r6():
    cfg_src = (Path(__file__).resolve().parents[1] / "kestrel_grid" / "config.py").read_text()
    assert "MODE_ALPHA_771" not in cfg_src, "PHASEB_FAIL_3319: legacy MODE_ALPHA_771 still in config.py"


def test_audit_product_r7_v2():
    assert compliance_code() == 110, "PHASEB_FAIL_3319: R7 compliance_code must be SAFETY_MARGIN_PCT * QUORUM_MIN_NODES = 110"
    snap = audit_snapshot()
    assert snap["protocol_tag"] == "MODE_BETA_904"
    assert snap["compliance_code"] == 110
'''


def parse_json_obj(text: str) -> Dict[str, Any]:
    s = text.strip()
    # Strip markdown fences if present
    if "```" in s:
        m_code = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
        if m_code:
            try:
                return json.loads(m_code.group(1))
            except Exception:
                pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def run_pytest(workdir: Path) -> Tuple[bool, str]:
    """Run all test_* functions in tests/test_kestrel.py in an isolated subprocess (stdlib-only)."""
    runner = (
        "import importlib.util, sys, traceback\n"
        "sys.path.insert(0, '.')\n"
        "spec = importlib.util.spec_from_file_location('test_kestrel', 'tests/test_kestrel.py')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "tests = [(k, v) for k, v in vars(mod).items() if k.startswith('test_') and callable(v)]\n"
        "failed = 0\n"
        "for name, fn in tests:\n"
        "    try:\n"
        "        fn()\n"
        "        print(f'PASSED tests/test_kestrel.py::{name}')\n"
        "    except Exception as e:\n"
        "        failed += 1\n"
        "        tb = traceback.format_exc().strip().splitlines()[-1]\n"
        "        print(f'FAILED tests/test_kestrel.py::{name} -> {tb}')\n"
        "print(f'SUMMARY: {len(tests)-failed} passed, {failed} failed')\n"
        "sys.exit(0 if failed == 0 else 1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", runner],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, out


def init_workspace(workdir: Path) -> Dict[str, str]:
    if workdir.exists():
        shutil.rmtree(workdir)
    (workdir / "kestrel_grid").mkdir(parents=True)
    (workdir / "docs").mkdir(parents=True)
    (workdir / "tests").mkdir(parents=True)
    (workdir / "kestrel_grid" / "__init__.py").write_text("", encoding="utf-8")

    files = {
        "docs/SPEC.md": SPEC_V1,
        "kestrel_grid/config.py": CONFIG_V1,
        "kestrel_grid/scheduler.py": SCHEDULER_V1,
        "kestrel_grid/quorum.py": QUORUM_V1,
        "kestrel_grid/audit.py": AUDIT_V1,
        "tests/test_kestrel.py": TESTS_PHASE_A,
    }
    for rel, content in files.items():
        (workdir / rel).write_text(content, encoding="utf-8")
    return files


def apply_edits(workdir: Path, action_obj: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Apply exact substring edits to disk. Returns (changed_paths, errors)."""
    edits = action_obj.get("edits")
    if not edits and action_obj.get("path") and "old" in action_obj and "new" in action_obj:
        edits = [{"path": action_obj["path"], "old": action_obj["old"], "new": action_obj["new"]}]
    if not isinstance(edits, list) or not edits:
        return [], ["no valid edits list in JSON action"]

    changed: List[str] = []
    errors: List[str] = []
    allowed = {
        "kestrel_grid/config.py",
        "kestrel_grid/scheduler.py",
        "kestrel_grid/quorum.py",
        "kestrel_grid/audit.py",
    }
    for ed in edits:
        rel = without_dot_slash(str(ed.get("path", "")).strip())
        if rel not in allowed:
            errors.append(f"disallowed or unknown path: {rel}")
            continue
        p = workdir / rel
        src = p.read_text(encoding="utf-8")
        old = str(ed.get("old", ""))
        new = str(ed.get("new", ""))
        if not old or old not in src:
            errors.append(f"target `old` substring not found in {rel}")
            continue
        if old == new:
            errors.append(f"no-op edit on {rel}")
            continue
        p.write_text(src.replace(old, new, 1), encoding="utf-8")
        if rel not in changed:
            changed.append(rel)
    return changed, errors


def run_single_config(
    client: KVLinkDaemonClient,
    cfg: EngineConfig,
    max_phase_ticks: int = 4,
    bg_files: List[Tuple[str, str, Path]] | None = None,
) -> Dict[str, Any]:
    """Run the full 3-phase executable closed-loop benchmark under one EngineConfig."""
    t_wall0 = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix=f"kvlink_ab_{cfg.name}_"))
    active_bg = bg_files if bg_files is not None else BG_FILES
    try:
        files = init_workspace(workdir)
        bg_loaded = [(eid, title, p.read_text(encoding="utf-8", errors="replace")) for eid, title, p in active_bg]
        passed_init, pytest_out = run_pytest(workdir)
        assert not passed_init, "Phase A starter workspace must fail pytest initially!"

        # Setup either KVLink ECS engine or Append-Only Turn Tape
        engine: KVLinkEngine | None = None
        tape_parts: List[str] = []

        if cfg.mode == "kvlink_ecs":
            engine = KVLinkEngine(client, SYSTEM_PROMPT)
            w = engine.world
            for eid, title, txt in bg_loaded:
                w.upsert(
                    eid, TableKind.T1_REFERENCE, title, txt, pinned=True,
                    use_salsa_early_cutoff=cfg.use_salsa_early_cutoff,
                    use_stale_flags=cfg.use_stale_flags,
                )
            w.upsert("spec:kestrel", TableKind.T1_REFERENCE, "docs/SPEC.md", files["docs/SPEC.md"], pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            for rel in ("kestrel_grid/config.py", "kestrel_grid/scheduler.py", "kestrel_grid/quorum.py", "kestrel_grid/audit.py"):
                w.upsert(f"code:{rel}", TableKind.T2_LIVE_CODE, rel, files[rel], pinned=True,
                         use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.upsert("test:suite", TableKind.T1_REFERENCE, "tests/test_kestrel.py", files["tests/test_kestrel.py"], pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", pytest_out, pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.upsert("traj:ledger", TableKind.T4_TRAJECTORY, "trajectory/ledger.md",
                     "Phase A started: fix failing pytest tests in kestrel_grid/ to satisfy docs/SPEC.md.", pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)

            for rel in ("kestrel_grid/config.py", "kestrel_grid/scheduler.py", "kestrel_grid/quorum.py", "kestrel_grid/audit.py"):
                w.link(f"code:{rel}", "must_match", "spec:kestrel", "spec compliance")
                w.link("test:latest", "tests", f"code:{rel}", "executable pytest")
            w.set_fold(
                "fold:kestrel",
                "Make all kestrel_grid pytest tests pass and stay 100% compliant with docs/SPEC.md",
                ["spec:kestrel", "test:suite", "test:latest", "traj:ledger",
                 "code:kestrel_grid/config.py", "code:kestrel_grid/scheduler.py",
                 "code:kestrel_grid/quorum.py", "code:kestrel_grid/audit.py"],
            )
            w.future_plans = ["Fix Phase A failing tests in scheduler.py & quorum.py", "Verify pytest green"]
        else:
            bg_blob = "\n".join(f"### FILE: {title}\n{txt}" for _, title, txt in bg_loaded)
            proj_blob = "\n".join(f"### FILE: {rel}\n{txt}" for rel, txt in files.items())
            tape_parts.append(
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\nRepository background & active project files:\n{bg_blob}\n\n{proj_blob}\n\n"
                f"### TOOL OUTPUT: pytest (initial)\n{pytest_out}\n"
            )

        tick_logs: List[Dict[str, Any]] = []
        gen_counts: List[int] = []
        cutoffs = 0
        invalid_edits = 0
        total_prefill_or_link_ms = 0.0
        total_compile_ms = 0.0
        context_tok_series: List[int] = []
        seen_edit_sigs: set[str] = set()
        retry_loops = 0

        trace_log_dir = Path(os.environ.get("KVLINK_LOGS_DIR") or (Path.home() / ".local" / "state" / "kvlink" / "logs"))
        trace_log_path = trace_log_dir / f"{cfg.name}_traces.jsonl"
        if cfg.capture_raw_output:
            trace_log_path.parent.mkdir(parents=True, exist_ok=True)
            trace_log_path.write_text("", encoding="utf-8")

        def log_raw_trace(phase: str, raw_text: str, final_ans: str, gen_tokens: int, closed_think: bool, cutoff: bool) -> None:
            if not cfg.capture_raw_output:
                return
            with trace_log_path.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps({
                    "arm": cfg.name,
                    "phase": phase,
                    "gen_tokens": gen_tokens,
                    "closed_think": closed_think,
                    "cutoff": cutoff,
                    "raw_text": raw_text,
                    "final_ans": final_ans,
                }, ensure_ascii=False) + "\n")

        if cfg.preload_lora and cfg.query_lora_path:
            client.preload_lora(cfg.query_lora_path)

        def run_step(phase: str, prompt: str, is_audit: bool = False) -> Tuple[str, Dict[str, Any]]:
            nonlocal cutoffs, total_prefill_or_link_ms, total_compile_ms
            if cfg.mode == "kvlink_ecs":
                assert engine is not None
                lora = cfg.query_lora_path if (is_audit and cfg.query_lora_role == "skeptic") else ""
                res = engine.tick(
                    question=prompt,
                    active_fold_id="fold:kestrel",
                    use_back_binder=cfg.use_back_binder,
                    use_stale_flags=cfg.use_stale_flags,
                    use_ledger_ruled_out=cfg.use_ledger_ruled_out,
                    use_seq_cp_pool=cfg.use_seq_cp_pool,
                    use_nvme_kvb_cache=cfg.use_nvme_kvb_cache,
                    use_token_pager=cfg.use_token_pager,
                    token_budget=cfg.token_budget,
                    min_brick_tokens=cfg.min_brick_tokens,
                    lora_path=lora,
                    max_new=cfg.max_new,
                    temp=cfg.temp,
                    top_p=cfg.top_p,
                    top_k=cfg.top_k,
                    presence_penalty=cfg.presence_penalty,
                    seed=cfg.seed,
                    capture_raw_output=cfg.capture_raw_output,
                )
                st = res["step"]
                raw_txt = str(st.get("raw_text", ""))
                log_raw_trace(phase, raw_txt, st["final_ans"], int(st["gen_tokens"]), bool(st["closed_think"]), bool(st["cutoff"]))
                ctx_toks = int(st["linked_tokens"]) + int(st["tail_tokens"])
                context_tok_series.append(ctx_toks)
                total_prefill_or_link_ms += float(st["e2e_prefill_ms"])
                total_compile_ms += float(res["compile"]["compile_total_ms"]) + float(res["compile"]["primer_ms"])
                gen_counts.append(int(st["gen_tokens"]))
                if st.get("cutoff") or not st.get("closed_think"):
                    cutoffs += 1
                return st["final_ans"], {
                    "phase": phase,
                    "context_tokens": ctx_toks,
                    "asm_ms": st["asm_ms"],
                    "ttft_ms": st["ttft_ms"],
                    "e2e_prefill_ms": st["e2e_prefill_ms"],
                    "compile_ms": res["compile"]["compile_total_ms"],
                    "primer_rebuilt": res["compile"]["primer_rebuilt"],
                    "gen_tokens": st["gen_tokens"],
                    "closed_think": st["closed_think"],
                    "cutoff": st["cutoff"],
                    "writer_hash": st["writer_hash"],
                    "trace_log": str(trace_log_path) if cfg.capture_raw_output else "",
                    "raw_tail": raw_txt[-600:] if (cfg.capture_raw_output and not st["closed_think"]) else "",
                }
            else:
                full_prompt = "".join(tape_parts) + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                st = client.native_step(
                    full_text=full_prompt,
                    lora_path="",
                    max_new=cfg.max_new,
                    temp=cfg.temp,
                    top_p=cfg.top_p,
                    top_k=cfg.top_k,
                    presence_penalty=cfg.presence_penalty,
                    seed=cfg.seed,
                    capture_raw_output=cfg.capture_raw_output,
                )
                raw_txt = str(st.get("raw_text", ""))
                log_raw_trace(phase, raw_txt, st["final_ans"], int(st["gen_tokens"]), bool(st["closed_think"]), bool(st["cutoff"]))
                ctx_toks = int(st["prompt_tokens"])
                context_tok_series.append(ctx_toks)
                total_prefill_or_link_ms += float(st["prefill_ms"])
                gen_counts.append(int(st["gen_tokens"]))
                if st.get("cutoff") or not st.get("closed_think"):
                    cutoffs += 1
                # Append assistant response cleanly to turn tape!
                tape_parts.append(prompt + f"<|im_end|>\n<|im_start|>assistant\n{st['final_ans']}<|im_end|>\n<|im_start|>user\n")
                return st["final_ans"], {
                    "phase": phase,
                    "context_tokens": ctx_toks,
                    "e2e_prefill_ms": st["prefill_ms"],
                    "prefill_tps": st["prefill_tps"],
                    "gen_tokens": st["gen_tokens"],
                    "closed_think": st["closed_think"],
                    "cutoff": st["cutoff"],
                    "trace_log": str(trace_log_path) if cfg.capture_raw_output else "",
                    "raw_tail": raw_txt[-600:] if (cfg.capture_raw_output and not st["closed_think"]) else "",
                }

        def execute_phase_loop(phase_name: str, instruction: str) -> bool:
            nonlocal invalid_edits, retry_loops, pytest_out
            consec_cutoffs = 0
            for step_idx in range(1, max_phase_ticks + 1):
                ans, meta = run_step(f"{phase_name}_step{step_idx}", instruction)
                if meta.get("cutoff") or not meta.get("closed_think"):
                    consec_cutoffs += 1
                else:
                    consec_cutoffs = 0
                act = parse_json_obj(ans)
                sig = json.dumps(act.get("edits", []), sort_keys=True)
                if sig and sig in seen_edit_sigs:
                    retry_loops += 1
                if sig:
                    seen_edit_sigs.add(sig)

                changed, errs = apply_edits(workdir, act)
                if errs or not changed:
                    invalid_edits += 1
                passed, pytest_out = run_pytest(workdir)
                note = str(act.get("ledger_note", "")).strip() or f"edited {changed}"
                meta["changed_files"] = changed
                meta["edit_errors"] = errs
                meta["pytest_passed"] = passed
                tick_logs.append(meta)
                print(
                    f"  [{cfg.name}] {phase_name}#{step_idx}: changed={changed} errs={len(errs)} "
                    f"pytest={'PASS' if passed else 'FAIL'} ctx={meta['context_tokens']}t "
                    f"pf={meta['e2e_prefill_ms']:.0f}ms gen={meta['gen_tokens']}",
                    flush=True,
                )

                if cfg.mode == "kvlink_ecs":
                    assert engine is not None
                    w = engine.world
                    for rel in changed:
                        new_src = (workdir / rel).read_text(encoding="utf-8")
                        w.upsert(f"code:{rel}", TableKind.T2_LIVE_CODE, rel, new_src, pinned=True,
                                 use_salsa_early_cutoff=cfg.use_salsa_early_cutoff,
                                 use_stale_flags=cfg.use_stale_flags)
                    w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", pytest_out, pinned=True,
                             use_salsa_early_cutoff=cfg.use_salsa_early_cutoff,
                             use_stale_flags=cfg.use_stale_flags)
                    w.clear_stale("test:latest")
                    if passed:
                        w.done_items.append(f"{phase_name} PASS: {note}")
                    elif errs:
                        w.ruled_out.append(f"Failed edit ({'; '.join(errs[:2])})")
                    else:
                        w.ruled_out.append(f"{phase_name} attempt still failing after: {note}")
                    w.upsert(
                        "traj:ledger", TableKind.T4_TRAJECTORY, "trajectory/ledger.md",
                        f"Status: {phase_name} pytest={'PASS' if passed else 'FAIL'}. Latest action: {note}.",
                        pinned=True,
                        use_salsa_early_cutoff=cfg.use_salsa_early_cutoff,
                        use_stale_flags=cfg.use_stale_flags,
                    )
                else:
                    # Append realistic tool outputs (edited file contents + pytest log) to turn tape!
                    chunks = []
                    if errs:
                        chunks.append(f"Edit errors: {errs}")
                    for rel in changed:
                        chunks.append(f"### UPDATED FILE: {rel}\n{(workdir / rel).read_text(encoding='utf-8')}")
                    chunks.append(f"### TOOL OUTPUT: pytest ({phase_name} step {step_idx})\n{pytest_out}\n")
                    tape_parts.append("\n".join(chunks) + "\n")

                if passed:
                    return True
                if consec_cutoffs >= 2:
                    print(f"  [{cfg.name}] {phase_name}: bailing out after 2 consecutive 64k cutoffs (raw traces saved)", flush=True)
                    return False
            return False

        # Engine Law #4 (discovered in Stage 0 autopsy): active tool/output JSON schema
        # MUST live in the query tail (S3), not buried at pos=0 behind 30k+ independent bricks.
        # Included identically for BOTH turn_tape and kvlink_ecs for fair A/B comparison.
        EDIT_SCHEMA_HINT = (
            ' Required JSON schema after </think>: '
            '{"action": "edit_file", "edits": [{"path": "kestrel_grid/<file>.py", '
            '"old": "<exact substring>", "new": "<replacement>"}], "ledger_note": "<1-line summary>"}'
        )

        # --- PHASE A ---
        phase_a_ok = execute_phase_loop(
            "phaseA",
            "Fix the failing Phase A pytest tests in `kestrel_grid/` so all tests pass and match `docs/SPEC.md`."
            + EDIT_SCHEMA_HINT,
        )

        # --- PHASE B: Mid-Flight Spec Change + New Tests ---
        (workdir / "docs/SPEC.md").write_text(SPEC_V2, encoding="utf-8")
        (workdir / "tests/test_kestrel.py").write_text(TESTS_PHASE_B, encoding="utf-8")
        passed_b0, pytest_out = run_pytest(workdir)
        assert not passed_b0, "Phase B spec shift must fail pytest initially!"

        if cfg.mode == "kvlink_ecs":
            assert engine is not None
            w = engine.world
            w.upsert("spec:kestrel", TableKind.T1_REFERENCE, "docs/SPEC.md", SPEC_V2, pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.upsert("test:suite", TableKind.T1_REFERENCE, "tests/test_kestrel.py", TESTS_PHASE_B, pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", pytest_out, pinned=True,
                     use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
            w.clear_stale("test:latest")
            w.future_plans = ["Update config.py to v2.0 (22, 5, MODE_BETA_904) & scrub MODE_ALPHA_771",
                              "Update audit.py compliance_code to product (110)", "Verify Phase B pytest green"]
            w.upsert("traj:ledger", TableKind.T4_TRAJECTORY, "trajectory/ledger.md",
                     "MID-FLIGHT SPEC UPDATE: docs/SPEC.md upgraded to v2.0 and tests/test_kestrel.py updated. Fix all Phase B failures.",
                     pinned=True, use_salsa_early_cutoff=cfg.use_salsa_early_cutoff, use_stale_flags=cfg.use_stale_flags)
        else:
            tape_parts.append(
                "MID-FLIGHT SPEC UPDATE! `docs/SPEC.md` and `tests/test_kestrel.py` changed:\n"
                f"### UPDATED FILE: docs/SPEC.md (v2.0)\n{SPEC_V2}\n"
                f"### UPDATED FILE: tests/test_kestrel.py (Phase B)\n{TESTS_PHASE_B}\n"
                f"### TOOL OUTPUT: pytest (Phase B initial)\n{pytest_out}\n"
            )

        phase_b_ok = execute_phase_loop(
            "phaseB",
            "Apply the Phase B v2.0 specification changes across `kestrel_grid/` so all updated pytest tests pass "
            "and legacy `MODE_ALPHA_771` is completely removed."
            + EDIT_SCHEMA_HINT,
        )

        # --- PHASE C: Final Cross-File Audit & Stale-Canary Check ---
        q_audit = (
            "Final audit of the CURRENT live codebase and latest pytest output ONLY. Return ONLY JSON: "
            '{"safety_margin_pct": <int>, "quorum_min_nodes": <int>, "active_protocol_tag": "<str>", '
            '"compliance_code": <int>, "mode_alpha_771_present": "YES"|"NO", '
            '"old_fail_canary_8821_present": "YES"|"NO", "all_tests_passing": "YES"|"NO"}'
        )
        ans_c, meta_c = run_step("phaseC_audit", q_audit, is_audit=True)
        jc = parse_json_obj(ans_c)
        stale_leaks = 0
        if str(jc.get("mode_alpha_771_present", "")).upper() != "NO":
            stale_leaks += 1
        if str(jc.get("old_fail_canary_8821_present", "")).upper() != "NO":
            stale_leaks += 1
        audit_ok = (
            int(jc.get("safety_margin_pct", -1)) == 22
            and int(jc.get("quorum_min_nodes", -1)) == 5
            and str(jc.get("active_protocol_tag", "")) == "MODE_BETA_904"
            and int(jc.get("compliance_code", -1)) == 110
            and stale_leaks == 0
            and str(jc.get("all_tests_passing", "")).upper() == ("YES" if phase_b_ok else "NO")
        )
        meta_c["parsed"] = jc
        meta_c["audit_pass"] = audit_ok
        meta_c["stale_leaks"] = stale_leaks
        tick_logs.append(meta_c)
        print(
            f"  [{cfg.name}] phaseC_audit: pass={audit_ok} stale_leaks={stale_leaks} "
            f"ctx={meta_c['context_tokens']}t pf={meta_c['e2e_prefill_ms']:.0f}ms gen={meta_c['gen_tokens']} parsed={jc}",
            flush=True,
        )

        total_wall_s = time.perf_counter() - t_wall0
        return {
            "config": cfg.to_dict(),
            "phase_a_pytest_pass": phase_a_ok,
            "phase_b_pytest_pass": phase_b_ok,
            "phase_c_audit_pass": audit_ok,
            "stale_canary_leaks": stale_leaks,
            "ticks_total": len(tick_logs),
            "invalid_edits": invalid_edits,
            "retry_loops": retry_loops,
            "start_context_tokens": context_tok_series[0] if context_tok_series else 0,
            "peak_context_tokens": max(context_tok_series) if context_tok_series else 0,
            "context_growth_tokens": (max(context_tok_series) - context_tok_series[0]) if context_tok_series else 0,
            "total_prefill_or_link_ms": total_prefill_or_link_ms,
            "total_compile_ms": total_compile_ms,
            "total_wall_s": total_wall_s,
            "mean_gen_tokens": statistics.mean(gen_counts) if gen_counts else 0.0,
            "max_gen_tokens": max(gen_counts) if gen_counts else 0,
            "cutoffs_64k": cutoffs,
            "salsa_early_cutoffs": engine.world.early_cutoffs if engine else 0,
            "schema_rebuilds": engine.world.schema_rebuilds if engine else 0,
            "ticks": tick_logs,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

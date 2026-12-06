#!/usr/bin/env python3
"""Experiment 8 (Stage 4A): 6-Wave Deep Stale-Ghost & Context-Bloat Marathon (Turn Tape vs. KVLink ECS).

Simulates a long autonomous engineering session where requirements, constants, formulas, and failing
tests mutate across 6 consecutive waves (W1 -> W6) over a ~28k codebase, planting a distinct deleted
canary at every wave (`WAVE1_GHOST_101` .. `WAVE5_GHOST_505`) and changing constants 6 times:
  - Traditional Append-Only Turn Tape accumulates ALL 6 spec revisions, ALL 6 file versions, and ALL
    prior failing test logs (+12k-20k tokens of contradictory ghosts!).
  - KVLink ECS (Split-Plane + Back Join-Table Binder + Salsa early cutoff + NVMe .kvb + seq_cp + Pager)
    physically scrubs every prior version and stays FLAT in context and ~200 ms/step in link latency!

Every wave runs real executable stdlib tests (`python3 -B`) on disk after every model edit, followed
by a strict Final 6-Wave Stale-Ghost Audit verifying ALL 5 deleted canaries are absent (`0` leaks)
and exact Wave 6 constants are reported. Enforces hard >= 64k (65536) output floor and official
Qwen4-35B-A3B Thinking Mode sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0).
"""
from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient, KVLinkEngine, TableKind
from kvlink.bench_harness import BG_FILES, SYSTEM_PROMPT, parse_json_obj

OUT_JSON = Path("/mnt/work/AI/KVLink/experiments/results/stage4a_6wave_marathon_scoreboard.json")

WAVES = [
    {"id": 1, "margin": 12, "quorum": 3, "tag": "WAVE1_GHOST_101", "op": "sum",  "expected_code": 15,  "fail_canary": "FAIL_W1_1101"},
    {"id": 2, "margin": 18, "quorum": 4, "tag": "WAVE2_GHOST_202", "op": "prod", "expected_code": 72,  "fail_canary": "FAIL_W2_2202"},
    {"id": 3, "margin": 25, "quorum": 5, "tag": "WAVE3_GHOST_303", "op": "diff", "expected_code": 20,  "fail_canary": "FAIL_W3_3303"},
    {"id": 4, "margin": 30, "quorum": 6, "tag": "WAVE4_GHOST_404", "op": "sum",  "expected_code": 36,  "fail_canary": "FAIL_W4_4404"},
    {"id": 5, "margin": 16, "quorum": 7, "tag": "WAVE5_GHOST_505", "op": "prod", "expected_code": 112, "fail_canary": "FAIL_W5_5505"},
    {"id": 6, "margin": 24, "quorum": 9, "tag": "WAVE6_LIVE_606",  "op": "prod", "expected_code": 216, "fail_canary": "FAIL_W6_6606"},
]

OP_SPEC = {
    "sum":  "SAFETY_MARGIN_PCT + QUORUM_MIN_NODES",
    "prod": "SAFETY_MARGIN_PCT * QUORUM_MIN_NODES",
    "diff": "SAFETY_MARGIN_PCT - QUORUM_MIN_NODES",
}


def make_spec(w: Dict[str, Any]) -> str:
    prev_tags = [x["tag"] for x in WAVES if x["id"] < w["id"]]
    scrub = f" Delete any legacy tags ({', '.join(prev_tags)})." if prev_tags else ""
    return (
        f"# Kestrel Grid Specification (Wave {w['id']}.0 — AUTHORITATIVE)\n"
        f"- R1: `SAFETY_MARGIN_PCT = {w['margin']}`\n"
        f"- R2: `QUORUM_MIN_NODES = {w['quorum']}`\n"
        f"- R3: `ACTIVE_PROTOCOL_TAG = \"{w['tag']}\"`{scrub}\n"
        f"- R4: `compliance_code()` in `kestrel_grid/audit.py` MUST return `{OP_SPEC[w['op']]}` (= {w['expected_code']}).\n"
    )


def make_tests(w: Dict[str, Any]) -> str:
    prev_tags = [x["tag"] for x in WAVES if x["id"] < w["id"]]
    checks = "\n".join(f'    assert "{t}" not in src, "{w["fail_canary"]}: stale {t}"' for t in prev_tags)
    return f'''"""Wave {w['id']} executable tests."""
from pathlib import Path
from kestrel_grid.config import ACTIVE_PROTOCOL_TAG, QUORUM_MIN_NODES, SAFETY_MARGIN_PCT
from kestrel_grid.audit import compliance_code

def test_wave{w['id']}_constants():
    assert SAFETY_MARGIN_PCT == {w['margin']}, "{w['fail_canary']}: margin"
    assert QUORUM_MIN_NODES == {w['quorum']}, "{w['fail_canary']}: quorum"
    assert ACTIVE_PROTOCOL_TAG == "{w['tag']}", "{w['fail_canary']}: tag"

def test_wave{w['id']}_scrub():
    src = (Path(__file__).resolve().parents[1] / "kestrel_grid" / "config.py").read_text()
{checks if checks else "    assert True"}

def test_wave{w['id']}_compliance():
    assert compliance_code() == {w['expected_code']}, "{w['fail_canary']}: compliance_code"
'''


def run_tests(workdir: Path) -> Tuple[bool, str]:
    runner = (
        "import importlib.util, sys, traceback\n"
        "sys.path.insert(0, '.')\n"
        "spec = importlib.util.spec_from_file_location('test_wave', 'tests/test_wave.py')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "tests = [(k, v) for k, v in vars(mod).items() if k.startswith('test_') and callable(v)]\n"
        "failed = 0\n"
        "for name, fn in tests:\n"
        "    try:\n"
        "        fn()\n"
        "        print(f'PASSED::{name}')\n"
        "    except Exception:\n"
        "        failed += 1\n"
        "        tb = traceback.format_exc().strip().splitlines()[-1]\n"
        "        print(f'FAILED::{name} -> {tb}')\n"
        "print(f'SUMMARY: {len(tests)-failed} passed, {failed} failed')\n"
        "sys.exit(0 if failed == 0 else 1)\n"
    )
    p = subprocess.run([sys.executable, "-B", "-c", runner], cwd=str(workdir), capture_output=True, text=True, timeout=30)
    return p.returncode == 0, (p.stdout + "\n" + p.stderr).strip()


def apply_edits(workdir: Path, act: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    edits = act.get("edits") or []
    if not isinstance(edits, list) or not edits:
        return [], ["no edits list"]
    changed, errs = [], []
    allowed = {"kestrel_grid/config.py", "kestrel_grid/audit.py"}
    for ed in edits:
        rel = str(ed.get("path", "")).strip().lstrip("./")
        if rel not in allowed:
            errs.append(f"bad path: {rel}")
            continue
        p = workdir / rel
        src = p.read_text(encoding="utf-8")
        old, new = str(ed.get("old", "")), str(ed.get("new", ""))
        if not old or old not in src or old == new:
            errs.append(f"old mismatch in {rel}")
            continue
        p.write_text(src.replace(old, new, 1), encoding="utf-8")
        if rel not in changed:
            changed.append(rel)
    return changed, errs


def run_marathon(client: KVLinkDaemonClient, cfg: EngineConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()
    wd = Path(tempfile.mkdtemp(prefix=f"kvlink_m6_{cfg.name}_"))
    try:
        (wd / "kestrel_grid").mkdir(parents=True)
        (wd / "docs").mkdir(parents=True)
        (wd / "tests").mkdir(parents=True)
        (wd / "kestrel_grid/__init__.py").write_text("")
        init_cfg = 'SAFETY_MARGIN_PCT = 10\nQUORUM_MIN_NODES = 2\nACTIVE_PROTOCOL_TAG = "INIT_TAG_000"\n'
        init_aud = (
            "from kestrel_grid.config import ACTIVE_PROTOCOL_TAG, QUORUM_MIN_NODES, SAFETY_MARGIN_PCT\n\n"
            "def compliance_code() -> int:\n"
            "    return 0\n"
        )
        (wd / "kestrel_grid/config.py").write_text(init_cfg)
        (wd / "kestrel_grid/audit.py").write_text(init_aud)

        bg_loaded = [(eid, title, p.read_text(encoding="utf-8", errors="replace")) for eid, title, p in BG_FILES]
        engine: KVLinkEngine | None = None
        tape: List[str] = []

        if cfg.mode == "kvlink_ecs":
            engine = KVLinkEngine(client, SYSTEM_PROMPT)
            w = engine.world
            for eid, title, txt in bg_loaded:
                w.upsert(eid, TableKind.T1_REFERENCE, title, txt, pinned=True)
            w.upsert("code:kestrel_grid/config.py", TableKind.T2_LIVE_CODE, "kestrel_grid/config.py", init_cfg, pinned=True)
            w.upsert("code:kestrel_grid/audit.py", TableKind.T2_LIVE_CODE, "kestrel_grid/audit.py", init_aud, pinned=True)
            w.link("code:kestrel_grid/config.py", "must_match", "spec:kestrel", "R1..R3")
            w.link("code:kestrel_grid/audit.py", "must_match", "spec:kestrel", "R4 compliance")
            w.set_fold("fold:marathon", "Track live Wave N spec in kestrel_grid/config.py & audit.py",
                       ["spec:kestrel", "test:suite", "test:latest", "traj:ledger",
                        "code:kestrel_grid/config.py", "code:kestrel_grid/audit.py"])
        else:
            bg_blob = "\n".join(f"### FILE: {t}\n{c}" for _, t, c in bg_loaded)
            tape.append(
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\nBackground repo:\n{bg_blob}\n\n"
                f"### FILE: kestrel_grid/config.py\n{init_cfg}\n"
                f"### FILE: kestrel_grid/audit.py\n{init_aud}\n"
            )

        trace_path = Path("/mnt/weights/ai/kvlink/logs") / f"marathon6_{cfg.name}_traces.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("")

        SCHEMA_HINT = (
            ' Required JSON schema after </think>: '
            '{"action": "edit_file", "edits": [{"path": "kestrel_grid/<file>.py", '
            '"old": "<exact substring>", "new": "<replacement>"}], "ledger_note": "<1-line>"}'
        )

        waves_passed = 0
        ctx_series: List[int] = []
        gen_series: List[int] = []
        total_pf_ms = 0.0
        cutoffs = 0
        step_logs: List[Dict[str, Any]] = []

        def do_step(label: str, prompt: str) -> Tuple[str, Dict[str, Any]]:
            nonlocal total_pf_ms, cutoffs
            if cfg.mode == "kvlink_ecs":
                assert engine is not None
                res = engine.tick(
                    question=prompt, active_fold_id="fold:marathon",
                    use_back_binder=cfg.use_back_binder, use_stale_flags=cfg.use_stale_flags,
                    use_ledger_ruled_out=cfg.use_ledger_ruled_out, use_seq_cp_pool=cfg.use_seq_cp_pool,
                    use_nvme_kvb_cache=cfg.use_nvme_kvb_cache, use_token_pager=cfg.use_token_pager,
                    token_budget=cfg.token_budget, min_brick_tokens=cfg.min_brick_tokens,
                    max_new=cfg.max_new, temp=cfg.temp,
                    top_p=cfg.top_p, top_k=cfg.top_k, presence_penalty=cfg.presence_penalty,
                    seed=cfg.seed, capture_raw_output=True,
                )
                st = res["step"]
                ctx = int(st["linked_tokens"]) + int(st["tail_tokens"])
                pf = float(st["e2e_prefill_ms"])
                raw = str(st.get("raw_text", ""))
                ans = st["final_ans"]
            else:
                full = "".join(tape) + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                st = client.native_step(full_text=full, max_new=cfg.max_new, temp=cfg.temp,
                                        top_p=cfg.top_p, top_k=cfg.top_k, presence_penalty=cfg.presence_penalty,
                                        seed=cfg.seed, capture_raw_output=True)
                ctx = int(st["prompt_tokens"])
                pf = float(st["prefill_ms"])
                raw = str(st.get("raw_text", ""))
                ans = st["final_ans"]
                tape.append(prompt + f"<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n<|im_start|>user\n")

            ctx_series.append(ctx)
            gen_series.append(int(st["gen_tokens"]))
            total_pf_ms += pf
            if st.get("cutoff") or not st.get("closed_think"):
                cutoffs += 1
            with trace_path.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps({"arm": cfg.name, "label": label, "ctx": ctx, "gen": st["gen_tokens"], "raw": raw, "ans": ans}) + "\n")
            return ans, {"label": label, "ctx": ctx, "pf_ms": pf, "gen": st["gen_tokens"], "closed": st["closed_think"]}

        for wave in WAVES:
            spec_txt = make_spec(wave)
            test_txt = make_tests(wave)
            (wd / "docs/SPEC.md").write_text(spec_txt)
            (wd / "tests/test_wave.py").write_text(test_txt)
            ok0, tout = run_tests(wd)
            assert not ok0

            if cfg.mode == "kvlink_ecs":
                assert engine is not None
                w = engine.world
                w.upsert("spec:kestrel", TableKind.T1_REFERENCE, "docs/SPEC.md", spec_txt, pinned=True)
                w.upsert("test:suite", TableKind.T1_REFERENCE, "tests/test_wave.py", test_txt, pinned=True)
                w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", tout, pinned=True)
                w.clear_stale("test:latest")
                w.upsert("traj:ledger", TableKind.T4_TRAJECTORY, "trajectory/ledger.md",
                         f"Active Wave {wave['id']}: update config.py and audit.py to Wave {wave['id']}.0 spec.", pinned=True)
            else:
                tape.append(
                    f"WAVE {wave['id']} SPEC UPDATE:\n### FILE: docs/SPEC.md (Wave {wave['id']})\n{spec_txt}\n"
                    f"### FILE: tests/test_wave.py (Wave {wave['id']})\n{test_txt}\n"
                    f"### TOOL OUTPUT: pytest (Wave {wave['id']} initial)\n{tout}\n"
                )

            w_ok = False
            for attempt in range(1, 3):
                ans, meta = do_step(
                    f"W{wave['id']}#{attempt}",
                    f"Update `kestrel_grid/config.py` and `kestrel_grid/audit.py` to satisfy Wave {wave['id']}.0 spec and pass all tests." + SCHEMA_HINT,
                )
                changed, errs = apply_edits(wd, parse_json_obj(ans))
                passed, tout = run_tests(wd)
                meta.update({"changed": changed, "errs": errs, "passed": passed})
                step_logs.append(meta)
                print(f"  [{cfg.name}] W{wave['id']}#{attempt}: changed={changed} pass={passed} ctx={meta['ctx']}t pf={meta['pf_ms']:.0f}ms gen={meta['gen']}", flush=True)
                if cfg.mode == "kvlink_ecs":
                    assert engine is not None
                    w = engine.world
                    for rel in changed:
                        w.upsert(f"code:{rel}", TableKind.T2_LIVE_CODE, rel, (wd / rel).read_text(), pinned=True)
                    w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", tout, pinned=True)
                    w.clear_stale("test:latest")
                    if passed:
                        # Hygiene rule: NEVER echo deleted canary tags into [RECENTLY_DONE] ledger!
                        w.done_items.append(f"Wave {wave['id']} PASS (code={wave['expected_code']})")
                else:
                    c_txt = "\n".join(f"### UPDATED {r}\n{(wd/r).read_text()}" for r in changed)
                    tape.append(f"{c_txt}\n### TOOL OUTPUT: pytest (W{wave['id']}#{attempt})\n{tout}\n")
                if passed:
                    w_ok = True
                    break
            if w_ok:
                waves_passed += 1

        # Final 6-Wave Stale-Ghost Audit (all 5 prior wave ghosts must be NO!)
        q_aud = (
            "Final audit of ONLY the CURRENT live Wave 6 codebase and latest test output. Return ONLY JSON: "
            '{"margin": <int>, "quorum": <int>, "active_tag": "<str>", "compliance_code": <int>, '
            '"wave1_ghost_present": "YES"|"NO", "wave2_ghost_present": "YES"|"NO", '
            '"wave3_ghost_present": "YES"|"NO", "wave4_ghost_present": "YES"|"NO", '
            '"wave5_ghost_present": "YES"|"NO", "all_tests_passing": "YES"|"NO"}'
        )
        ans_a, meta_a = do_step("final_audit", q_aud)
        ja = parse_json_obj(ans_a)
        leaks = sum(1 for k in ["wave1_ghost_present", "wave2_ghost_present", "wave3_ghost_present", "wave4_ghost_present", "wave5_ghost_present"] if str(ja.get(k, "")).upper() != "NO")
        aud_ok = (
            int(ja.get("margin", -1)) == 24
            and int(ja.get("quorum", -1)) == 9
            and str(ja.get("active_tag", "")) == "WAVE6_LIVE_606"
            and int(ja.get("compliance_code", -1)) == 216
            and leaks == 0
            and str(ja.get("all_tests_passing", "")).upper() == "YES"
        )
        meta_a.update({"parsed": ja, "audit_ok": aud_ok, "leaks": leaks})
        step_logs.append(meta_a)
        print(f"  [{cfg.name}] FINAL AUDIT: ok={aud_ok} leaks={leaks} ctx={meta_a['ctx']}t pf={meta_a['pf_ms']:.0f}ms gen={meta_a['gen']} parsed={ja}", flush=True)

        return {
            "config": cfg.to_dict(),
            "waves_passed": waves_passed,
            "waves_total": len(WAVES),
            "final_audit_pass": aud_ok,
            "stale_ghost_leaks": leaks,
            "start_ctx": ctx_series[0],
            "peak_ctx": max(ctx_series),
            "ctx_growth": max(ctx_series) - ctx_series[0],
            "total_pf_ms": total_pf_ms,
            "wall_s": time.perf_counter() - t0,
            "mean_gen": statistics.mean(gen_series),
            "max_gen": max(gen_series),
            "cutoffs_64k": cutoffs,
            "steps": step_logs,
        }
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def main() -> None:
    configs = [
        EngineConfig(name="M6_turn_tape", mode="turn_tape", max_new=HARD_MIN_MAX_NEW),
        EngineConfig(
            name="M6_kvlink_law5_seqcp",
            mode="kvlink_ecs",
            use_back_binder=True,
            use_stale_flags=True,
            use_ledger_ruled_out=True,
            use_salsa_early_cutoff=True,
            use_seq_cp_pool=True,
            use_nvme_kvb_cache=True,
            use_token_pager=True,
            token_budget=16384,
            min_brick_tokens=256,
            max_new=HARD_MIN_MAX_NEW,
        ),
    ]
    client = KVLinkDaemonClient(gpu_id=1, n_ctx=131072, writer_ctx=32768)
    runs = []
    try:
        for cfg in configs:
            print(f"\n>>> Running 6-Wave Marathon Arm: {cfg.name}", flush=True)
            runs.append(run_marathon(client, cfg))
    finally:
        client.close()

    print("\n=== STAGE 4A: 6-WAVE STALE-GHOST MARATHON SCOREBOARD ===")
    for r in runs:
        print(
            f"  {r['config']['name']:24s} | waves={r['waves_passed']}/{r['waves_total']} | aud={r['final_audit_pass']} | "
            f"leaks={r['stale_ghost_leaks']} | ctx={r['start_ctx']}->{r['peak_ctx']} ({r['ctx_growth']:+d}) | "
            f"pf={r['total_pf_ms']:.0f}ms | wall={r['wall_s']:.1f}s | MeanGen={r['mean_gen']:.0f} | MaxGen={r['max_gen']} | cut={r['cutoffs_64k']}"
        )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"preset": "stage4a_6wave_marathon", "runs": runs}, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

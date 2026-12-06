#!/usr/bin/env python3
"""Stage 5C: 15-Turn Live OpenAI-Compatible HTTP Coding-Agent Marathon (Champagne Gate #3).

Boots `kvlink/server.py` v0.3 on 127.0.0.1:18096 (GPU 1), mounts a real ~46k-token
multi-file HQ x KVLink + kestrel_grid repository into L1 Checkpointed Resident Memory
(with automatic Engine Law #6 patchable Slot-0 Repo-Map), and drives a 15-turn
coding-agent loop strictly through standard `POST /v1/chat/completions` +
`POST /kvlink/resident/patch` with live executable `pytest` verification, 3 evolving
spec waves, role-swapped `dpo_v4_nomoe` Skeptic LoRA audits, and HTTP 400 enforcement
of the hard >= 65536 (64k) output ceiling.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW

PORT = 18096
BASE_URL = f"http://127.0.0.1:{PORT}"
LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage5c_15turn_http_marathon_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage5c_15turn_http_marathon_receipt.json"

BG_FILES: List[Tuple[str, str]] = [
    ("kvlink/client.py", "/mnt/work/AI/KVLink/kvlink/client.py"),
    ("kvlink/ecs.py", "/mnt/work/AI/KVLink/kvlink/ecs.py"),
    ("hq/overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"),
    ("hq/export_orithra_fold.py", "/mnt/work/AI/hq/scripts/export_orithra_fold.py"),
    ("kvlink/server.py", "/mnt/work/AI/KVLink/kvlink/server.py"),
    ("hq/overnight_runner.py", "/mnt/work/AI/hq/scripts/overnight_runner.py"),
    ("hq/slot_broker.py", "/mnt/work/AI/hq/scripts/slot_broker.py"),
    ("kvlink/systems.py", "/mnt/work/AI/KVLink/kvlink/systems.py"),
    ("hq/run_shadow_arena.py", "/mnt/work/AI/hq/scripts/run_shadow_arena.py"),
]

SPEC_WAVES = [
    {
        "wave": 1,
        "codename": "ORBIT_ALPHA_101",
        "multiplier": 2,
        "bonus": 10,
        "min_floor": 14,
        "spec_text": (
            "# KESTREL SPEC WAVE 1\n"
            "ACTIVE_CODENAME = 'ORBIT_ALPHA_101'\n"
            "Rule 1: `compute_quota(base)` MUST return `base * 2 + 10`.\n"
            "Rule 2: `MIN_FREE_GB` in `kestrel_grid/config.py` MUST be `14`.\n"
            "Rule 3: `ACTIVE_CODENAME` in `kestrel_grid/config.py` MUST be `'ORBIT_ALPHA_101'`.\n"
        ),
    },
    {
        "wave": 2,
        "codename": "SOLAR_BETA_202",
        "multiplier": 3,
        "bonus": 25,
        "min_floor": 18,
        "spec_text": (
            "# KESTREL SPEC WAVE 2 (SUPERSEDES WAVE 1!)\n"
            "ACTIVE_CODENAME = 'SOLAR_BETA_202'\n"
            "Rule 1: `compute_quota(base)` MUST return `base * 3 + 25`.\n"
            "Rule 2: `MIN_FREE_GB` in `kestrel_grid/config.py` MUST be `18`.\n"
            "Rule 3: `ACTIVE_CODENAME` in `kestrel_grid/config.py` MUST be `'SOLAR_BETA_202'`.\n"
        ),
    },
    {
        "wave": 3,
        "codename": "ZENITH_GAMMA_303",
        "multiplier": 4,
        "bonus": 50,
        "min_floor": 22,
        "spec_text": (
            "# KESTREL SPEC WAVE 3 (FINAL PRODUCTION SPEC!)\n"
            "ACTIVE_CODENAME = 'ZENITH_GAMMA_303'\n"
            "Rule 1: `compute_quota(base)` MUST return `base * 4 + 50`.\n"
            "Rule 2: `MIN_FREE_GB` in `kestrel_grid/config.py` MUST be `22`.\n"
            "Rule 3: `ACTIVE_CODENAME` in `kestrel_grid/config.py` MUST be `'ZENITH_GAMMA_303'`.\n"
        ),
    },
]

INIT_CONFIG = '''"""Kestrel Grid live configuration."""
ACTIVE_CODENAME = "BROKEN_INIT_000"
MIN_FREE_GB = 4
'''

INIT_ENGINE = '''"""Kestrel Grid quota engine."""
from kestrel_grid.config import ACTIVE_CODENAME, MIN_FREE_GB


def compute_quota(base: int) -> int:
    # Intentionally buggy initial implementation
    return base + 1


def summary() -> dict:
    return {
        "codename": ACTIVE_CODENAME,
        "min_free_gb": MIN_FREE_GB,
        "sample_10": compute_quota(10),
    }
'''

EDIT_SCHEMA = (
    'Reply ONLY with a valid JSON object: '
    '{"edits": [{"path": "kestrel_grid/<file.py>", "old": "<exact substring>", "new": "<replacement>"}]}'
)


def http_json(method: str, path: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
    url = BASE_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def wrap_file(fid: str, body: str) -> str:
    return f"\n=== FILE: {fid} ===\n{body.rstrip()}\n=== END FILE: {fid} ===\n"


def parse_json_obj(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def run_wave_tests(ws: Path, wave: Dict[str, Any]) -> Tuple[bool, str]:
    code = (
        f"import sys; sys.path.insert(0, {str(ws)!r}); "
        "from kestrel_grid.config import ACTIVE_CODENAME, MIN_FREE_GB; "
        "from kestrel_grid.engine import compute_quota, summary; "
        f"assert ACTIVE_CODENAME == {wave['codename']!r}, f'codename={{ACTIVE_CODENAME}}'; "
        f"assert MIN_FREE_GB == {wave['min_floor']}, f'min_free={{MIN_FREE_GB}}'; "
        f"assert compute_quota(10) == {10 * wave['multiplier'] + wave['bonus']}, f'q10={{compute_quota(10)}}'; "
        f"assert compute_quota(5) == {5 * wave['multiplier'] + wave['bonus']}, f'q5={{compute_quota(5)}}'; "
        "print('WAVE_TESTS_GREEN', summary())"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, out


def apply_edits(ws: Path, edits: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    changed: List[str] = []
    errors: List[str] = []
    for ed in edits:
        rel = str(ed.get("path", "")).lstrip("/")
        old = str(ed.get("old", ""))
        new = str(ed.get("new", ""))
        p = ws / rel
        if not p.exists():
            errors.append(f"missing:{rel}")
            continue
        txt = p.read_text(encoding="utf-8")
        if old not in txt:
            errors.append(f"old_not_found:{rel}")
            continue
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        if rel not in changed:
            changed.append(rel)
    return changed, errors


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    ws = Path(tempfile.mkdtemp(prefix="kvlink_stage5c_ws_"))
    (ws / "kestrel_grid").mkdir(parents=True, exist_ok=True)
    (ws / "kestrel_grid" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "kestrel_grid" / "config.py").write_text(INIT_CONFIG, encoding="utf-8")
    (ws / "kestrel_grid" / "engine.py").write_text(INIT_ENGINE, encoding="utf-8")
    (ws / "kestrel_grid" / "SPEC.md").write_text(SPEC_WAVES[0]["spec_text"], encoding="utf-8")

    srv_cmd = [
        sys.executable, "-u", str(ROOT / "kvlink/server.py"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--gpu", "1", "--n-ctx", "131072", "--writer-ctx", "32768",
    ]
    srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # Wait for /health
        t_boot = time.monotonic()
        healthy = None
        while time.monotonic() - t_boot < 90.0:
            try:
                code, data = http_json("GET", "/health")
                if code == 200 and data.get("ok"):
                    healthy = data
                    break
            except Exception:
                time.sleep(0.5)
        assert healthy is not None, "kvlink-server v0.3 failed to boot!"
        print(f"[BOOT] {healthy['service']} v{healthy['version']} hard_min={healthy['hard_min_max_new']}", flush=True)

        # Verify /v1/models + HTTP 400 hard-floor guard (<65536 rejected!)
        m_code, m_data = http_json("GET", "/v1/models")
        assert m_code == 200 and any(m["id"] == "kvlink-resident" for m in m_data["data"])
        bad_code, _ = http_json("POST", "/v1/chat/completions", {
            "model": "kvlink-resident",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        })
        assert bad_code == 400, f"Expected HTTP 400 for max_tokens=4096, got {bad_code}"
        print("[GUARD] HTTP 400 hard 64k floor enforcement: PASS", flush=True)

        # Preload Skeptic LoRA
        _, lora_res = http_json("POST", "/kvlink/workspace/preload_lora", {"lora_path": LORA_SKEPTIC})
        print(f"[LORA] preload_lora_ms={lora_res['load_ms']:.1f}ms", flush=True)

        # Mount ~45k multi-file repository into L1 Resident Memory via HTTP
        files_payload = []
        for fid, src in BG_FILES:
            files_payload.append({"id": fid, "text": wrap_file(fid, Path(src).read_text(encoding="utf-8"))})
        for rel in ("kestrel_grid/SPEC.md", "kestrel_grid/config.py", "kestrel_grid/engine.py"):
            files_payload.append({"id": rel, "text": wrap_file(rel, (ws / rel).read_text(encoding="utf-8"))})

        t_session0 = time.monotonic()
        _, open_resp = http_json("POST", "/kvlink/resident/open", {"files": files_payload, "slack_tokens": 256})
        open_res = open_resp["result"]
        print(
            f"[OPEN] repo_tokens={open_res['repo_tokens']} open_ms={open_res['open_ms']:.1f}ms hash={open_res['resident_hash']}",
            flush=True,
        )

        turn_records: List[Dict[str, Any]] = []
        total_patch_ms = 0.0

        def chat_turn(turn_id: str, user_msg: str, lora: str = "", seed: int = 42) -> Dict[str, Any]:
            code, resp = http_json("POST", "/v1/chat/completions", {
                "model": "kvlink-resident",
                "messages": [{"role": "user", "content": user_msg}],
                "max_tokens": HARD_MIN_MAX_NEW,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
                "seed": seed,
                "lora_path": lora,
            })
            assert code == 200, f"Turn {turn_id} HTTP {code}: {resp}"
            msg = resp["choices"][0]["message"]
            tel = resp["kvlink_telemetry"]
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"turn": turn_id, "lora": bool(lora), "content": msg["content"], "reasoning": msg["reasoning_content"], "tel": tel}) + "\n")
            return {"content": msg["content"], "reasoning": msg["reasoning_content"], "tel": tel}

        def patch_disk_files(rels: List[str]) -> Dict[str, Any]:
            nonlocal total_patch_ms
            payload = [{"id": r, "text": wrap_file(r, (ws / r).read_text(encoding="utf-8"))} for r in rels]
            code, resp = http_json("POST", "/kvlink/resident/patch", {"patches": payload})
            assert code == 200 and resp.get("ok"), f"Patch failed: {resp}"
            pms = float(resp["result"]["patch_ms"])
            total_patch_ms += pms
            return resp["result"]

        # Helper to record a scored turn
        def log_turn(tid: str, kind: str, passed: bool, out: Dict[str, Any], extra: Dict[str, Any] | None = None) -> None:
            tel = out["tel"]
            rec = {
                "turn_id": tid,
                "kind": kind,
                "passed": passed,
                "ttft_ms": round(tel["ttft_ms"], 1),
                "gen_tokens": tel["gen_tokens"],
                "closed_think": tel["closed_think"],
                "cutoff": tel["cutoff"],
                "resident_hash": tel["resident_hash"],
                "content": out["content"][:160],
                **(extra or {}),
            }
            turn_records.append(rec)
            print(
                f"  [{tid:22s}] pass={str(passed):5s} ttft={tel['ttft_ms']:5.1f}ms gen={tel['gen_tokens']:4d} "
                f"ans={out['content'][:80]!r}",
                flush=True,
            )

        # ---- TURNS 1-2: Wave 1 Diagnose + Edit -> Live Pytest -> Patch ----
        t1 = chat_turn(
            "T01_wave1_diagnose",
            "Read `kestrel_grid/SPEC.md`, `kestrel_grid/config.py`, and `kestrel_grid/engine.py`. "
            'Identify the mismatches and reply ONLY with JSON: {"spec_codename": "<str>", "current_codename": "<str>", "expected_q10": <int>}',
            seed=101,
        )
        o1 = parse_json_obj(t1["content"])
        log_turn("T01_wave1_diagnose", "diagnose", o1.get("spec_codename") == "ORBIT_ALPHA_101" and o1.get("expected_q10") == 30, t1)

        t2 = chat_turn(
            "T02_wave1_edit",
            f"Update `kestrel_grid/config.py` and `kestrel_grid/engine.py` to satisfy ALL rules in `kestrel_grid/SPEC.md` (Wave 1). {EDIT_SCHEMA}",
            seed=102,
        )
        o2 = parse_json_obj(t2["content"])
        ch2, er2 = apply_edits(ws, o2.get("edits", []))
        if ch2:
            patch_disk_files(ch2)
        w1_ok, w1_msg = run_wave_tests(ws, SPEC_WAVES[0])
        log_turn("T02_wave1_edit", "code_edit_pytest", w1_ok, t2, {"changed": ch2, "errors": er2, "pytest": w1_msg})

        # ---- TURNS 3-5: Cross-Repo Architecture Queries across ~46k HQ x KVLink ----
        q_specs = [
            ("T03_repo_watchdog", "Which file defines `GPU_TEMP_CRIT_C` and `WARN_RAM_FLOOR_GB`? Reply ONLY JSON: {\"file\": \"<path>\", \"crit\": <num>, \"warn\": <num>}",
             lambda o: "overnight_watchdog.py" in str(o.get("file", "")) and float(o.get("crit", 0)) == 88.0 and float(o.get("warn", 0)) == 20.0),
            ("T04_repo_broker", "Which file defines `VRAM_SAFETY_RESERVE_GB` and `WEIGHTS_FLOOR_GB`? Reply ONLY JSON: {\"file\": \"<path>\", \"vram\": <num>, \"weights\": <num>}",
             lambda o: "slot_broker.py" in str(o.get("file", "")) and float(o.get("vram", 0)) == 6.0 and float(o.get("weights", 0)) == 100.0),
            ("T05_repo_arena", "Which file defines `ROUTING_AXES`? Return the 2nd item. Reply ONLY JSON: {\"file\": \"<path>\", \"second\": \"<str>\"}",
             lambda o: "run_shadow_arena.py" in str(o.get("file", "")) and o.get("second") == "epistemic_route_to_human"),
        ]
        for idx, (tid, qtxt, fn) in enumerate(q_specs, start=103):
            out = chat_turn(tid, qtxt, seed=idx)
            obj = parse_json_obj(out["content"])
            ok = False
            try:
                ok = bool(fn(obj))
            except Exception:
                ok = False
            log_turn(tid, "cross_repo_qa", ok, out)

        # ---- TURNS 6-8: Wave 2 Spec Shift (In-Place Patch) -> Diagnose -> Edit -> Pytest -> Stale Leak Audit ----
        (ws / "kestrel_grid" / "SPEC.md").write_text(SPEC_WAVES[1]["spec_text"], encoding="utf-8")
        patch_disk_files(["kestrel_grid/SPEC.md"])

        t6 = chat_turn(
            "T06_wave2_shift",
            "Read the CURRENT `kestrel_grid/SPEC.md`. What is the NEW `ACTIVE_CODENAME` and `MIN_FREE_GB`? "
            'Reply ONLY JSON: {"codename": "<str>", "min_free_gb": <int>}',
            seed=106,
        )
        o6 = parse_json_obj(t6["content"])
        log_turn("T06_wave2_shift", "spec_shift_detect", o6.get("codename") == "SOLAR_BETA_202" and o6.get("min_free_gb") == 18 and "ORBIT_ALPHA_101" not in t6["content"], t6)

        t7 = chat_turn(
            "T07_wave2_edit",
            f"Update `kestrel_grid/config.py` and `kestrel_grid/engine.py` to satisfy the CURRENT `kestrel_grid/SPEC.md` (Wave 2). {EDIT_SCHEMA}",
            seed=107,
        )
        o7 = parse_json_obj(t7["content"])
        ch7, er7 = apply_edits(ws, o7.get("edits", []))
        if ch7:
            patch_disk_files(ch7)
        w2_ok, w2_msg = run_wave_tests(ws, SPEC_WAVES[1])
        log_turn("T07_wave2_edit", "code_edit_pytest", w2_ok, t7, {"changed": ch7, "errors": er7, "pytest": w2_msg})

        t8 = chat_turn(
            "T08_wave2_leak_check",
            "Inspect live `kestrel_grid/config.py` and `kestrel_grid/engine.py`. Is `ORBIT_ALPHA_101` still present anywhere in them, and what does `compute_quota(10)` now return? "
            'Reply ONLY JSON: {"orbit_present": "YES" or "NO", "q10": <int>}',
            seed=108,
        )
        o8 = parse_json_obj(t8["content"])
        log_turn("T08_wave2_leak_check", "stale_leak_check", str(o8.get("orbit_present", "")).upper() == "NO" and o8.get("q10") == 55, t8)

        # ---- TURNS 9-11: Wave 3 Final Spec Shift -> Edit -> Pytest -> Cross-File Synthesis ----
        (ws / "kestrel_grid" / "SPEC.md").write_text(SPEC_WAVES[2]["spec_text"], encoding="utf-8")
        patch_disk_files(["kestrel_grid/SPEC.md"])

        t9 = chat_turn(
            "T09_wave3_edit",
            f"A final production spec arrived in `kestrel_grid/SPEC.md` (Wave 3). Update `kestrel_grid/config.py` and `kestrel_grid/engine.py` to satisfy ALL Wave 3 rules. {EDIT_SCHEMA}",
            seed=109,
        )
        o9 = parse_json_obj(t9["content"])
        ch9, er9 = apply_edits(ws, o9.get("edits", []))
        if ch9:
            patch_disk_files(ch9)
        w3_ok, w3_msg = run_wave_tests(ws, SPEC_WAVES[2])
        log_turn("T09_wave3_edit", "code_edit_pytest", w3_ok, t9, {"changed": ch9, "errors": er9, "pytest": w3_msg})

        t10 = chat_turn(
            "T10_wave3_verify",
            "Compute `summary()` from live `kestrel_grid/engine.py` and `kestrel_grid/config.py`. "
            'Reply ONLY JSON: {"codename": "<str>", "min_free_gb": <int>, "sample_10": <int>}',
            seed=110,
        )
        o10 = parse_json_obj(t10["content"])
        log_turn("T10_wave3_verify", "verify_state", o10.get("codename") == "ZENITH_GAMMA_303" and o10.get("min_free_gb") == 22 and o10.get("sample_10") == 90, t10)

        t11 = chat_turn(
            "T11_cross_repo_synth",
            "Combine live `ACTIVE_CODENAME` from `kestrel_grid/config.py`, `HARD_MIN_MAX_NEW` from `kvlink/client.py`, and `RUNNER_STATE` filename from `hq/overnight_runner.py`. "
            'Reply ONLY JSON: {"codename": "<str>", "hard_min": <int>, "runner_state": "<str>"}',
            seed=111,
        )
        o11 = parse_json_obj(t11["content"])
        log_turn("T11_cross_repo_synth", "cross_repo_synth", o11.get("codename") == "ZENITH_GAMMA_303" and o11.get("hard_min") == 65536 and o11.get("runner_state") == "overnight_runner_state.json", t11)

        # Record resident_hash right BEFORE Skeptic LoRA turns (Gate-1 check!)
        hash_before_lora = t11["tel"]["resident_hash"]

        # ---- TURNS 12-13: Role-Swapped dpo_v4_nomoe Skeptic LoRA Audit Turns via /v1/chat/completions ----
        t12 = chat_turn(
            "T12_lora_audit_ghosts",
            "Skeptic Audit: Are BOTH superseded codenames `ORBIT_ALPHA_101` and `SOLAR_BETA_202` completely absent from live `kestrel_grid/config.py` and `kestrel_grid/SPEC.md`? "
            'Reply ONLY JSON: {"both_absent": "YES" or "NO", "live_codename": "<str>"}',
            lora=LORA_SKEPTIC,
            seed=112,
        )
        o12 = parse_json_obj(t12["content"])
        log_turn("T12_lora_audit_ghosts", "lora_skeptic_audit", str(o12.get("both_absent", "")).upper() == "YES" and o12.get("live_codename") == "ZENITH_GAMMA_303", t12)

        t13 = chat_turn(
            "T13_lora_audit_math",
            "Skeptic Audit: In live `kestrel_grid/engine.py`, verify `compute_quota(5)` against `kestrel_grid/SPEC.md`. "
            'Reply ONLY JSON: {"q5": <int>, "matches_spec": "YES" or "NO"}',
            lora=LORA_SKEPTIC,
            seed=113,
        )
        o13 = parse_json_obj(t13["content"])
        log_turn("T13_lora_audit_math", "lora_skeptic_audit", o13.get("q5") == 70 and str(o13.get("matches_spec", "")).upper() == "YES", t13)

        # ---- TURNS 14-15: Base Model Post-LoRA Regression + Final Multi-File Check ----
        t14 = chat_turn(
            "T14_post_lora_base_ecs",
            "In `kvlink/ecs.py`, what is the string value of `TableKind.T2_LIVE_CODE` and what function extracts AST signatures? "
            'Reply ONLY JSON: {"enum_val": "<str>", "ast_fn": "<str>"}',
            lora="",
            seed=114,
        )
        o14 = parse_json_obj(t14["content"])
        log_turn("T14_post_lora_base_ecs", "post_lora_base", o14.get("enum_val") == "T2_LIVE_CODE" and o14.get("ast_fn") == "extract_ast_signature", t14)

        t15 = chat_turn(
            "T15_final_release_signoff",
            "Final sign-off: confirm `ACTIVE_CODENAME` in `kestrel_grid/config.py`, `MIN_FREE_GB`, and `VRAM_SAFETY_RESERVE_GB` in `hq/slot_broker.py`. "
            'Reply ONLY JSON: {"codename": "<str>", "min_free_gb": <int>, "vram_reserve_gb": <num>}',
            lora="",
            seed=115,
        )
        o15 = parse_json_obj(t15["content"])
        log_turn("T15_final_release_signoff", "final_signoff", o15.get("codename") == "ZENITH_GAMMA_303" and o15.get("min_free_gb") == 22 and float(o15.get("vram_reserve_gb", 0)) == 6.0, t15)

        hash_after_lora = t15["tel"]["resident_hash"]
        total_wall_s = time.monotonic() - t_session0
        gens = [r["gen_tokens"] for r in turn_records]
        ttfts = [r["ttft_ms"] for r in turn_records]
        base_ttfts = [r["ttft_ms"] for r in turn_records if r["kind"] != "lora_skeptic_audit"]
        passed_n = sum(1 for r in turn_records if r["passed"])

        receipt = {
            "benchmark": "stage5c_15turn_http_openai_marathon",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "server_version": healthy["version"],
            "hard_min_max_new": HARD_MIN_MAX_NEW,
            "http_400_64k_guard_passed": True,
            "repo_tokens": open_res["repo_tokens"],
            "open_ms": round(open_res["open_ms"], 1),
            "total_patch_ms": round(total_patch_ms, 1),
            "turns_passed": f"{passed_n}/{len(turn_records)}",
            "passed_n": passed_n,
            "total_turns": len(turn_records),
            "waves_pytest_passed": {"wave1": w1_ok, "wave2": w2_ok, "wave3": w3_ok},
            "mean_base_ttft_ms": round(sum(base_ttfts) / len(base_ttfts), 1),
            "total_ttft_ms": round(sum(ttfts), 1),
            "total_wall_s": round(total_wall_s, 1),
            "mean_gen": round(sum(gens) / len(gens), 1),
            "max_gen": max(gens),
            "cutoffs": sum(1 for r in turn_records if r["cutoff"] or not r["closed_think"]),
            "gate1_resident_hash_bit_exact": hash_before_lora == hash_after_lora,
            "resident_hash_before_lora": hash_before_lora,
            "resident_hash_after_lora": hash_after_lora,
            "turns": turn_records,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print("\n=== STAGE 5C 15-TURN HTTP MARATHON RECEIPT ===", flush=True)
        print(json.dumps({k: v for k, v in receipt.items() if k != "turns"}, indent=2), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        shutil.rmtree(ws, ignore_errors=True)


if __name__ == "__main__":
    main()

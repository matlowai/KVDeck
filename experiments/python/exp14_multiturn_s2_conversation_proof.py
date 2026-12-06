#!/usr/bin/env python3
"""Stage 7B: Stateful Multi-Turn S2 Conversation Ring + Mid-Conversation L1 Repo Patch A/B.

Proves the complete Split-Plane Workspace Engine end-to-end:
  - Segment 1 (L1 Resident Repo, ~45k tokens): pinned in GPU VRAM, patched in-place mid-chat!
  - Segment 2 (Rolling OpenAI `messages[]` conversation history): grows naturally across 8 turns
    and re-prefills in milliseconds while preserving conversational decisions from earlier turns!

Compares KVLink v0.3 HTTP `/v1/chat/completions` (L1 Resident + S2 Conversation Tail) directly
against Traditional Full Native Prefill on the EXACT same 8-turn growing `messages[]` transcript
with a mid-conversation live code edit on Turn 4 and a `dpo_v4_nomoe` Skeptic LoRA audit on Turn 8.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.server import DEFAULT_RESIDENT_SYSTEM, RESIDENT_TAIL_ANCHOR, _build_resident_repo_map

PORT = 18098
BASE_URL = f"http://127.0.0.1:{PORT}"
LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage7b_multiturn_s2_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage7b_multiturn_s2_receipt.json"

CORPUS: List[Tuple[str, str]] = [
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


def http_json(method: str, path: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(BASE_URL + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def wrap(fid: str, body: str) -> str:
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


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    base_texts = {fid: Path(p).read_text(encoding="utf-8") for fid, p in CORPUS}
    target_fid = "hq/export_orithra_fold.py"
    mutated_fold_body = (
        base_texts[target_fid].replace(
            'OUT_DIR = HQ_ROOT / "state" / "orithra_folds"',
            'OUT_DIR = HQ_ROOT / "state" / "orithra_folds_s2_live"',
            1,
        )
        + '\n# Mid-conversation live patch (Turn 4)\nMID_CHAT_TOKEN = "S2_PATCHED_LIVE_774"\n'
    )

    # 8-turn stateful multi-turn conversation script (messages[] accumulates across turns!)
    script = [
        {
            "id": "M1_set_session_codename",
            "patch_before": False,
            "lora": "",
            "user": (
                "We are starting a live design review session. Remember two session-only parameters for our entire conversation: "
                "`SESSION_BUDGET_GB = 24` and `SESSION_CODENAME = 'AURORA_S2_42'`. "
                'Confirm both in JSON: {"budget_gb": <int>, "session_codename": "<str>"}'
            ),
            "check": lambda o: o.get("budget_gb") == 24 and o.get("session_codename") == "AURORA_S2_42",
        },
        {
            "id": "M2_read_repo_broker",
            "patch_before": False,
            "lora": "",
            "user": (
                "Now read `hq/slot_broker.py` from the mounted repository and compute `SESSION_BUDGET_GB - VRAM_SAFETY_RESERVE_GB` "
                "(using `SESSION_BUDGET_GB` from Turn 1). Reply ONLY JSON: "
                '{"vram_reserve_gb": <num>, "net_budget_gb": <num>}'
            ),
            "check": lambda o: float(o.get("vram_reserve_gb", -1)) == 6.0 and float(o.get("net_budget_gb", -1)) == 18.0,
        },
        {
            "id": "M3_read_initial_out_dir",
            "patch_before": False,
            "lora": "",
            "user": (
                "What is the CURRENT subdirectory name in `OUT_DIR` inside `hq/export_orithra_fold.py` before any edit, "
                "and remind me of our `SESSION_CODENAME`? Reply ONLY JSON: "
                '{"out_dir": "<str>", "session_codename": "<str>"}'
            ),
            "check": lambda o: o.get("out_dir") == "orithra_folds" and o.get("session_codename") == "AURORA_S2_42",
        },
        {
            "id": "M4_post_patch_detect",
            "patch_before": True,  # Live in-place L1 patch of hq/export_orithra_fold.py happens right before Turn 4!
            "lora": "",
            "user": (
                "I just edited and saved `hq/export_orithra_fold.py` in the workspace! "
                "Read the UPDATED `OUT_DIR` subdirectory and the newly added `MID_CHAT_TOKEN` from `hq/export_orithra_fold.py`. "
                'Reply ONLY JSON: {"out_dir": "<str>", "mid_chat_token": "<str>"}'
            ),
            "check": lambda o: o.get("out_dir") == "orithra_folds_s2_live" and o.get("mid_chat_token") == "S2_PATCHED_LIVE_774",
        },
        {
            "id": "M5_combine_chat_and_patch",
            "patch_before": False,
            "lora": "",
            "user": (
                "Combine our Turn 1 `SESSION_CODENAME`, our Turn 2 `net_budget_gb`, and the Turn 4 patched `MID_CHAT_TOKEN` "
                "into one deployment tag JSON: "
                '{"session_codename": "<str>", "net_budget_gb": <num>, "mid_chat_token": "<str>"}'
            ),
            "check": lambda o: o.get("session_codename") == "AURORA_S2_42" and float(o.get("net_budget_gb", -1)) == 18.0 and o.get("mid_chat_token") == "S2_PATCHED_LIVE_774",
        },
        {
            "id": "M6_cross_repo_watchdog",
            "patch_before": False,
            "lora": "",
            "user": (
                "Check `GPU_TEMP_CRIT_C` in `hq/overnight_watchdog.py` and `HARD_MIN_MAX_NEW` in `kvlink/client.py`, "
                "and attach our `SESSION_CODENAME`. Reply ONLY JSON: "
                '{"gpu_temp_crit_c": <num>, "hard_min_max_new": <int>, "session_codename": "<str>"}'
            ),
            "check": lambda o: float(o.get("gpu_temp_crit_c", -1)) == 88.0 and int(o.get("hard_min_max_new", 0)) == 65536 and o.get("session_codename") == "AURORA_S2_42",
        },
        {
            "id": "M7_set_second_session_rule",
            "patch_before": False,
            "lora": "",
            "user": (
                "Update our session plan: add `RELEASE_CHANNEL = 'canary_ring_7'` (keeping `SESSION_CODENAME` from Turn 1). "
                'Acknowledge with JSON: {"release_channel": "<str>", "session_codename": "<str>"}'
            ),
            "check": lambda o: o.get("release_channel") == "canary_ring_7" and o.get("session_codename") == "AURORA_S2_42",
        },
        {
            "id": "M8_lora_skeptic_full_synthesis",
            "patch_before": False,
            "lora": LORA_SKEPTIC,
            "user": (
                "Final Skeptic Audit across BOTH our 8-turn conversation AND the live patched repository: "
                "return `SESSION_CODENAME` (Turn 1), `RELEASE_CHANNEL` (Turn 7), `MID_CHAT_TOKEN` (Turn 4 live code patch), "
                "and `OUT_DIR` subdirectory (live `hq/export_orithra_fold.py`). Reply ONLY JSON: "
                '{"session_codename": "<str>", "release_channel": "<str>", "mid_chat_token": "<str>", "out_dir": "<str>"}'
            ),
            "check": lambda o: (
                o.get("session_codename") == "AURORA_S2_42"
                and o.get("release_channel") == "canary_ring_7"
                and o.get("mid_chat_token") == "S2_PATCHED_LIVE_774"
                and o.get("out_dir") == "orithra_folds_s2_live"
            ),
        },
    ]

    only_native = "--only-native" in sys.argv
    if only_native and OUT_JSON.exists():
        prev_receipt = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        kv_rows = prev_receipt["kvlink_s2"]["turns"]
        kv_open_ms = prev_receipt["kvlink_s2"]["open_ms"]
        kv_patch_ms = prev_receipt["kvlink_s2"]["mid_chat_patch_ms"]
        kv_wall_s = prev_receipt["kvlink_s2"]["total_wall_s"]
        kv_repo_toks = prev_receipt["kvlink_s2"]["repo_tokens"]
        h_before_lora = prev_receipt["kvlink_s2"]["hash_before_lora"]
        h_after_lora = prev_receipt["kvlink_s2"]["hash_after_lora"]
    else:
        # --- ARM 1: KVLink v0.3 HTTP Server (L1 Resident + Rolling S2 messages[]) ---
        srv_cmd = [
            sys.executable, "-u", str(ROOT / "kvlink/server.py"),
            "--host", "127.0.0.1", "--port", str(PORT),
            "--gpu", "1", "--n-ctx", "131072", "--writer-ctx", "32768",
        ]
        srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        kv_rows = []
        kv_open_ms = 0.0
        kv_patch_ms = 0.0
        kv_wall_s = 0.0
        kv_repo_toks = 0
        h_before_lora = ""
        h_after_lora = ""
        try:
            t_boot = time.monotonic()
            while time.monotonic() - t_boot < 90.0:
                try:
                    c, d = http_json("GET", "/health")
                    if c == 200 and d.get("ok"):
                        break
                except Exception:
                    time.sleep(0.5)
            http_json("POST", "/kvlink/workspace/preload_lora", {"lora_path": LORA_SKEPTIC})

            files_payload = [{"id": fid, "text": wrap(fid, base_texts[fid])} for fid, _ in CORPUS]
            t_kv0 = time.monotonic()
            _, oresp = http_json("POST", "/kvlink/resident/open", {"files": files_payload, "slack_tokens": 256})
            kv_open_ms = float(oresp["result"]["open_ms"])
            kv_repo_toks = int(oresp["result"]["repo_tokens"])
            print(f"[KVLink OPEN] repo_tokens={kv_repo_toks} open_ms={kv_open_ms:.1f}ms", flush=True)

            messages: List[Dict[str, str]] = []
            for idx, step in enumerate(script):
                if step["patch_before"]:
                    _, presp = http_json("POST", "/kvlink/resident/patch", {
                        "patches": [{"id": target_fid, "text": wrap(target_fid, mutated_fold_body)}]
                    })
                    kv_patch_ms = float(presp["result"]["patch_ms"])
                    print(f"  [LIVE MID-CHAT L1 PATCH] patch_ms={kv_patch_ms:.1f}ms", flush=True)
                messages.append({"role": "user", "content": step["user"]})
                code, resp = http_json("POST", "/v1/chat/completions", {
                    "model": "kvlink-resident",
                    "messages": messages,
                    "max_tokens": HARD_MIN_MAX_NEW,
                    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0,
                    "seed": 800 + idx,
                    "lora_path": step["lora"],
                })
                assert code == 200, f"Step {step['id']} failed: {resp}"
                msg = resp["choices"][0]["message"]
                tel = resp["kvlink_telemetry"]
                messages.append({"role": "assistant", "content": msg["content"]})
                obj = parse_json_obj(msg["content"])
                ok = False
                try:
                    ok = bool(step["check"](obj))
                except Exception:
                    ok = False
                if idx == 6:
                    h_before_lora = tel["resident_hash"]
                if idx == 7:
                    h_after_lora = tel["resident_hash"]
                with LOG_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"arm": "kvlink_s2", "turn": step["id"], "passed": ok, "content": msg["content"], "reasoning": msg["reasoning_content"], "tel": tel}) + "\n")
                kv_rows.append({
                    "id": step["id"], "passed": ok, "tail_tokens": tel["tail_tokens"],
                    "ttft_ms": round(tel["ttft_ms"], 1), "gen_tokens": tel["gen_tokens"],
                    "closed_think": tel["closed_think"], "cutoff": tel["cutoff"],
                    "content": msg["content"],
                })
                print(
                    f"  [KVLink {step['id']:30s}] pass={str(ok):5s} s2_tok={tel['tail_tokens']:4d} "
                    f"ttft={tel['ttft_ms']:5.1f}ms gen={tel['gen_tokens']:4d} ans={msg['content'][:70]!r}",
                    flush=True,
                )
            kv_wall_s = time.monotonic() - t_kv0
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except Exception:
                srv.kill()

    # --- ARM 2: Traditional Append-Only Native Prefill (EXACT SAME system + repo_map + anchor!) ---
    print("\n=== ARM 2: Traditional Append-Only Native Prefill (8-turn transcript, apples-to-apples) ===", flush=True)
    client = KVLinkDaemonClient(n_ctx=131072, writer_ctx=32768, gpu_id=1)
    nat_rows: List[Dict[str, Any]] = []
    nat_wall_s = 0.0
    try:
        client.preload_lora(LORA_SKEPTIC)
        order = [fid for fid, _ in CORPUS]
        map_before = _build_resident_repo_map({fid: wrap(fid, base_texts[fid]) for fid in order}, order)
        map_after = _build_resident_repo_map(
            {fid: wrap(fid, mutated_fold_body if fid == target_fid else base_texts[fid]) for fid in order}, order
        )
        repo_before = map_before + "".join(wrap(fid, base_texts[fid]) for fid in order) + RESIDENT_TAIL_ANCHOR
        repo_after = map_after + "".join(
            wrap(fid, mutated_fold_body if fid == target_fid else base_texts[fid]) for fid in order
        ) + RESIDENT_TAIL_ANCHOR
        t_nat0 = time.monotonic()
        conv_hist: List[str] = []
        active_repo = repo_before
        for idx, step in enumerate(script):
            if step["patch_before"]:
                active_repo = repo_after
            conv_hist.append(f"<|im_end|>\n<|im_start|>user\n{step['user']}")
            full_text = (
                DEFAULT_RESIDENT_SYSTEM
                + active_repo
                + "\n".join(conv_hist)
                + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
            res = client.native_step(
                full_text=full_text,
                lora_path=step["lora"],
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=800 + idx, capture_raw_output=True,
            )
            conv_hist.append(f"<|im_end|>\n<|im_start|>assistant\n{res['final_ans']}")
            obj = parse_json_obj(res["final_ans"])
            ok = False
            try:
                ok = bool(step["check"](obj))
            except Exception:
                ok = False
            nat_rows.append({
                "id": step["id"], "passed": ok, "prompt_tokens": res["prompt_tokens"],
                "prefill_ms": round(res["prefill_ms"], 1), "gen_tokens": res["gen_tokens"],
                "closed_think": res["closed_think"], "cutoff": res["cutoff"],
                "content": res["final_ans"],
            })
            print(
                f"  [Native {step['id']:30s}] pass={str(ok):5s} ctx={res['prompt_tokens']:5d} "
                f"pf={res['prefill_ms']:6.1f}ms gen={res['gen_tokens']:4d} ans={res['final_ans'][:70]!r}",
                flush=True,
            )
        nat_wall_s = time.monotonic() - t_nat0
    finally:
        client.close()

    kv_gens = [r["gen_tokens"] for r in kv_rows]
    nat_gens = [r["gen_tokens"] for r in nat_rows]
    kv_qpf = sum(r["ttft_ms"] for r in kv_rows)
    nat_qpf = sum(r["prefill_ms"] for r in nat_rows)
    receipt = {
        "benchmark": "stage7b_multiturn_s2_conversation_proof",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_new": HARD_MIN_MAX_NEW,
        "kvlink_s2": {
            "passed": f"{sum(1 for r in kv_rows if r['passed'])}/{len(kv_rows)}",
            "repo_tokens": kv_repo_toks,
            "open_ms": round(kv_open_ms, 1),
            "mid_chat_patch_ms": round(kv_patch_ms, 1),
            "total_ttft_ms": round(kv_qpf, 1),
            "s2_tail_tokens_range": [kv_rows[0]["tail_tokens"], kv_rows[-1]["tail_tokens"]],
            "total_wall_s": round(kv_wall_s, 1),
            "mean_gen": round(sum(kv_gens) / len(kv_gens), 1),
            "max_gen": max(kv_gens),
            "cutoffs": sum(1 for r in kv_rows if r["cutoff"] or not r["closed_think"]),
            "gate1_resident_hash_bit_exact": h_before_lora == h_after_lora,
            "hash_before_lora": h_before_lora,
            "hash_after_lora": h_after_lora,
            "turns": kv_rows,
        },
        "native_append_only": {
            "passed": f"{sum(1 for r in nat_rows if r['passed'])}/{len(nat_rows)}",
            "total_prefill_ms": round(nat_qpf, 1),
            "total_wall_s": round(nat_wall_s, 1),
            "mean_gen": round(sum(nat_gens) / len(nat_gens), 1),
            "max_gen": max(nat_gens),
            "cutoffs": sum(1 for r in nat_rows if r["cutoff"] or not r["closed_think"]),
            "turns": nat_rows,
        },
        "query_prefill_speedup_x": round(nat_qpf / max(1.0, kv_qpf), 1),
        "total_wall_speedup_x": round(nat_wall_s / max(0.1, kv_wall_s), 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n================ STAGE 7B 8-TURN S2 CONVERSATION SHOWDOWN ================", flush=True)
    print(f"Native Append-Only : pass={receipt['native_append_only']['passed']} pf={nat_qpf:.1f}ms wall={nat_wall_s:.1f}s MeanGen={receipt['native_append_only']['mean_gen']} Cut={receipt['native_append_only']['cutoffs']}", flush=True)
    print(f"KVLink L1 + S2 Ring: pass={receipt['kvlink_s2']['passed']} open={kv_open_ms:.1f}ms patch={kv_patch_ms:.1f}ms ttft={kv_qpf:.1f}ms ({receipt['query_prefill_speedup_x']}x!) wall={kv_wall_s:.1f}s ({receipt['total_wall_speedup_x']}x!) MeanGen={receipt['kvlink_s2']['mean_gen']} Cut={receipt['kvlink_s2']['cutoffs']} Gate1={receipt['kvlink_s2']['gate1_resident_hash_bit_exact']}", flush=True)


if __name__ == "__main__":
    main()

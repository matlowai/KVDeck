#!/usr/bin/env python3
"""Stage 7A: L1 Resident 10-Wave Edit Stress Test + Automatic `slot_overflow` Compaction Proof.

Boots `kvlink/server.py` v0.3 on 127.0.0.1:18097 (GPU 1), mounts 10 real HQ x KVLink
Python files (~44k tokens, slack=256), and drives 10 consecutive in-place mutations
(alternating edits, steady growth until deliberate >256-token `slot_overflow` triggers
transparent auto-compaction, followed by post-compaction fast in-place edits, a
shrink + deleted canary check, and a role-swapped `dpo_v4_nomoe` Skeptic LoRA audit
with Gate-1 bit-exact `resident_hash` verification).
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

from kvlink.client import HARD_MIN_MAX_NEW

PORT = 18097
BASE_URL = f"http://127.0.0.1:{PORT}"
LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage7a_10wave_compaction_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage7a_10wave_compaction_receipt.json"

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
    ("kvlink/bench_harness.py", "/mnt/work/AI/KVLink/kvlink/bench_harness.py"),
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


def make_growth_chunk(wave: int, extra_lines: int) -> str:
    lines = [
        f"\n# Wave {wave} feature expansion block",
        f'WAVE_LIVE_TAG = "WAVE_{wave:02d}_ACTIVE_{100 + wave * 11}"',
        f"WAVE_LIVE_EPOCH = {wave}",
    ]
    for i in range(extra_lines):
        lines.append(f"def _wave_{wave}_helper_{i}(x: int) -> int: return (x * {wave + 1}) + {i}")
    return "\n".join(lines) + "\n"


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    srv_cmd = [
        sys.executable, "-u", str(ROOT / "kvlink/server.py"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--gpu", "1", "--n-ctx", "131072", "--writer-ctx", "32768",
    ]
    srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.monotonic()
        healthy = None
        while time.monotonic() - t0 < 90.0:
            try:
                c, d = http_json("GET", "/health")
                if c == 200 and d.get("ok"):
                    healthy = d
                    break
            except Exception:
                time.sleep(0.5)
        assert healthy is not None, "server failed to boot"
        _, lora_res = http_json("POST", "/kvlink/workspace/preload_lora", {"lora_path": LORA_SKEPTIC})

        base_texts = {fid: Path(p).read_text(encoding="utf-8") for fid, p in CORPUS}
        target_fid = "hq/export_orithra_fold.py"
        files_payload = [{"id": fid, "text": wrap(fid, base_texts[fid])} for fid, _ in CORPUS]

        t_all = time.monotonic()
        _, open_resp = http_json("POST", "/kvlink/resident/open", {"files": files_payload, "slack_tokens": 256})
        open_res = open_resp["result"]
        print(f"[OPEN] repo_tokens={open_res['repo_tokens']} open_ms={open_res['open_ms']:.1f}ms", flush=True)

        # 10 consecutive waves on hq/export_orithra_fold.py:
        # Waves 1..5 grow steadily (+45t, +90t, +145t, +210t, +330t -> Wave 5 triggers auto-compaction!)
        # Waves 6..8 post-compaction fast in-place edits (+20t, +40t, +60t)
        # Wave 9 shrinks all helpers back to 0 (deleting Wave 8 ghost!)
        # Wave 10 runs Skeptic LoRA audit confirming Wave 9 live & Wave 1..8 ghosts absent!
        wave_extra_lines = {1: 2, 2: 5, 3: 8, 4: 12, 5: 22, 6: 23, 7: 25, 8: 27, 9: 0}
        records: List[Dict[str, Any]] = []
        prior_tags: List[str] = []
        compactions_triggered = 0

        for w in range(1, 10):
            tag = f"WAVE_{w:02d}_ACTIVE_{100 + w * 11}"
            new_body = base_texts[target_fid] + make_growth_chunk(w, wave_extra_lines[w])
            code, presp = http_json("POST", "/kvlink/resident/patch", {
                "patches": [{"id": target_fid, "text": wrap(target_fid, new_body)}]
            })
            assert code == 200 and presp.get("ok"), f"Wave {w} patch failed: {presp}"
            pres = presp["result"]
            compacted = bool(pres.get("auto_compacted", False))
            if compacted:
                compactions_triggered += 1

            q_msg = (
                f"Read the CURRENT `WAVE_LIVE_TAG` and `WAVE_LIVE_EPOCH` in `{target_fid}`. "
                f"Also confirm whether `{prior_tags[-1] if prior_tags else 'NONE'}` is still present. "
                'Reply ONLY JSON: {"tag": "<str>", "epoch": <int>, "prev_present": "YES" or "NO"}'
            )
            ccode, cresp = http_json("POST", "/v1/chat/completions", {
                "model": "kvlink-resident",
                "messages": [{"role": "user", "content": q_msg}],
                "max_tokens": HARD_MIN_MAX_NEW,
                "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0,
                "seed": 700 + w,
            })
            assert ccode == 200, f"Wave {w} chat failed: {cresp}"
            msg = cresp["choices"][0]["message"]
            tel = cresp["kvlink_telemetry"]
            obj = parse_json_obj(msg["content"])
            leaks = [pt for pt in prior_tags if pt in msg["content"]]
            prev_ok = (str(obj.get("prev_present", "")).upper() == "NO") if prior_tags else True
            passed = bool(obj.get("tag") == tag and obj.get("epoch") == w and prev_ok and not leaks)

            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"wave": w, "compacted": compacted, "passed": passed, "leaks": leaks, "content": msg["content"], "reasoning": msg["reasoning_content"], "tel": tel}) + "\n")
            records.append({
                "wave": w,
                "expected_tag": tag,
                "auto_compacted": compacted,
                "patch_ms": round(pres["patch_ms"], 1),
                "ttft_ms": round(tel["ttft_ms"], 1),
                "gen_tokens": tel["gen_tokens"],
                "closed_think": tel["closed_think"],
                "cutoff": tel["cutoff"],
                "passed": passed,
                "leaks": leaks,
                "resident_hash": tel["resident_hash"],
                "content": msg["content"],
            })
            print(
                f"  [Wave {w:02d}] pass={str(passed):5s} compact={str(compacted):5s} patch={pres['patch_ms']:6.1f}ms "
                f"ttft={tel['ttft_ms']:5.1f}ms gen={tel['gen_tokens']:4d} leaks={len(leaks)} ans={msg['content'][:80]!r}",
                flush=True,
            )
            prior_tags.append(tag)

        # Wave 10: Skeptic LoRA Audit + Gate-1 bit-exact resident_hash check!
        hash_before_lora = records[-1]["resident_hash"]
        q10 = (
            f"Skeptic Audit of `{target_fid}`: confirm `WAVE_LIVE_TAG` is `WAVE_09_ACTIVE_199`, "
            f"`WAVE_LIVE_EPOCH` is 9, and that old `WAVE_05_ACTIVE_155` and `WAVE_08_ACTIVE_188` are BOTH absent. "
            'Reply ONLY JSON: {"tag": "<str>", "epoch": <int>, "old_waves_absent": "YES" or "NO"}'
        )
        ccode, cresp = http_json("POST", "/v1/chat/completions", {
            "model": "kvlink-resident",
            "messages": [{"role": "user", "content": q10}],
            "max_tokens": HARD_MIN_MAX_NEW,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0,
            "seed": 710,
            "lora_path": LORA_SKEPTIC,
        })
        assert ccode == 200
        msg10 = cresp["choices"][0]["message"]
        tel10 = cresp["kvlink_telemetry"]
        obj10 = parse_json_obj(msg10["content"])
        leaks10 = [pt for pt in prior_tags[:-1] if pt in msg10["content"]]
        pass10 = bool(obj10.get("tag") == "WAVE_09_ACTIVE_199" and obj10.get("epoch") == 9 and str(obj10.get("old_waves_absent", "")).upper() == "YES" and not leaks10)
        hash_after_lora = tel10["resident_hash"]
        records.append({
            "wave": 10,
            "kind": "lora_skeptic_audit",
            "expected_tag": "WAVE_09_ACTIVE_199",
            "auto_compacted": False,
            "patch_ms": 0.0,
            "ttft_ms": round(tel10["ttft_ms"], 1),
            "gen_tokens": tel10["gen_tokens"],
            "closed_think": tel10["closed_think"],
            "cutoff": tel10["cutoff"],
            "passed": pass10,
            "leaks": leaks10,
            "resident_hash": hash_after_lora,
            "content": msg10["content"],
        })
        print(
            f"  [Wave 10 LoRA] pass={str(pass10):5s} ttft={tel10['ttft_ms']:5.1f}ms gen={tel10['gen_tokens']:4d} "
            f"gate1={hash_before_lora==hash_after_lora} ans={msg10['content'][:80]!r}",
            flush=True,
        )

        fast_patches = [r["patch_ms"] for r in records[:9] if not r["auto_compacted"]]
        gens = [r["gen_tokens"] for r in records]
        receipt = {
            "benchmark": "stage7a_10wave_resident_compaction_stress",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hard_min_max_new": HARD_MIN_MAX_NEW,
            "repo_tokens_initial": open_res["repo_tokens"],
            "open_ms": round(open_res["open_ms"], 1),
            "compactions_triggered": compactions_triggered,
            "mean_fast_patch_ms": round(sum(fast_patches) / max(1, len(fast_patches)), 1),
            "mean_base_ttft_ms": round(sum(r["ttft_ms"] for r in records[:9]) / 9.0, 1),
            "waves_passed": f"{sum(1 for r in records if r['passed'])}/{len(records)}",
            "total_stale_leaks": sum(len(r["leaks"]) for r in records),
            "mean_gen": round(sum(gens) / len(gens), 1),
            "max_gen": max(gens),
            "cutoffs": sum(1 for r in records if r["cutoff"] or not r["closed_think"]),
            "gate1_resident_hash_bit_exact": hash_before_lora == hash_after_lora,
            "resident_hash_before_lora": hash_before_lora,
            "resident_hash_after_lora": hash_after_lora,
            "total_wall_s": round(time.monotonic() - t_all, 1),
            "waves": records,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print("\n=== STAGE 7A RECEIPT ===", json.dumps({k: v for k, v in receipt.items() if k != "waves"}, indent=2), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 12: End-to-End Live Disk Auto-Sync over OpenAI /v1/chat/completions on GPU 1.

Proves zero-stale-KV IDE / Orithra agent integration:
  1. POST /kvlink/resident/open_dir mounts a live repo directory directly from disk.
  2. Turn 1 (/v1/chat/completions): clean tree -> dir_sync.action == 'noop' (<1 ms), reads v1 canary.
  3. Direct on-disk file edit (no manual patch API call!) -> Turn 2 (/v1/chat/completions):
     auto_sync_dir detects edit -> in_place_patch (~400-650 ms), reads v2 canary, 0 stale leaks.
  4. Direct on-disk file CREATE + DELETE -> Turn 3 (/v1/chat/completions):
     auto_sync_dir triggers compacted_topology, reads new module, confirms deleted canary is gone.

Enforces hard >= 65536 (64k) output ceiling, official Qwen4 sampling (temp=1.0, top_p=0.95, top_k=20),
and default-ON full raw <think> capture.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient
from kvlink.server import KVLinkServerState, make_handler

OUT_JSON = ROOT / "experiments/results/stage12_live_disk_autosync_receipt.json"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage12_live_disk_autosync_traces.jsonl")


def http_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_padding_module(name: str, n_funcs: int = 35) -> str:
    lines = [f'"""Auto-generated module {name}."""\n']
    for i in range(n_funcs):
        lines.append(
            f"def {name}_helper_{i:02d}(x: int, scale: int = {i + 1}) -> int:\n"
            f"    \"\"\"Compute deterministic transform {i} for {name}.\"\"\"\n"
            f"    acc = (x * scale) + {i * 7}\n"
            f"    return acc ^ ({i + 3})\n"
        )
    return "\n".join(lines)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_stage12_repo_"))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    try:
        # Build a realistic multi-file repository (~18k-22k tokens) on disk
        for idx in range(5):
            (tmp / f"service_{idx}.py").write_text(make_padding_module(f"service_{idx}", 45), encoding="utf-8")
        (tmp / "billing_policy.py").write_text(
            '"""Live billing configuration."""\n'
            'BILLING_TAG = "ALPHA-V1-4091"\n'
            'MAX_RETRIES = 3\n\n'
            'def describe_policy() -> str:\n'
            '    return f"{BILLING_TAG}:{MAX_RETRIES}"\n',
            encoding="utf-8",
        )
        (tmp / "legacy_canary.py").write_text(
            '"""Deprecated legacy module to be deleted."""\n'
            'LEGACY_TOKEN = "OBSOLETE-9918"\n',
            encoding="utf-8",
        )

        client = KVLinkDaemonClient(n_ctx=98304, writer_ctx=32768, n_batch=2048, gpu_id=1)
        cfg = EngineConfig(name="stage12_live_disk_autosync", max_new=HARD_MIN_MAX_NEW)
        state = KVLinkServerState(client, cfg, "sys")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        turns = []
        try:
            r_open = http_json(f"{base}/kvlink/resident/open_dir", {"root_dir": str(tmp), "slack_tokens": 256})
            assert r_open["ok"] is True

            # Turn 1: Clean tree -> noop check, reads ALPHA-V1-4091
            t1 = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "kvlink-resident",
                    "messages": [{"role": "user", "content": "What are BILLING_TAG and MAX_RETRIES in billing_policy.py? Reply concisely."}],
                    "max_tokens": HARD_MIN_MAX_NEW,
                    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "seed": 42,
                },
            )
            ans1 = t1["choices"][0]["message"]["content"]
            tel1 = t1["kvlink_telemetry"]
            ok1 = ("ALPHA-V1-4091" in ans1) and ("3" in ans1) and (tel1["dir_sync"]["action"] == "noop")
            turns.append({"turn": 1, "expected": "noop + ALPHA-V1-4091", "ok": ok1, "ans": ans1, "telemetry": tel1})
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"turn": 1, "response": t1}) + "\n")
            print(f"  [T1] ok={ok1} sync={tel1['dir_sync']['action']} ttft={tel1['ttft_ms']:.1f}ms gen={tel1['gen_tokens']} cut={tel1['cutoff']}", flush=True)

            # Edit billing_policy.py directly on disk (NO manual patch API call!)
            (tmp / "billing_policy.py").write_text(
                '"""Live billing configuration."""\n'
                'BILLING_TAG = "BRAVO-V2-8842"\n'
                'MAX_RETRIES = 7\n\n'
                'def describe_policy() -> str:\n'
                '    return f"{BILLING_TAG}:{MAX_RETRIES}"\n',
                encoding="utf-8",
            )
            t2 = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "kvlink-resident",
                    "messages": [{"role": "user", "content": "What are the CURRENT values of BILLING_TAG and MAX_RETRIES in billing_policy.py? Reply concisely."}],
                    "max_tokens": HARD_MIN_MAX_NEW,
                    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "seed": 43,
                },
            )
            ans2 = t2["choices"][0]["message"]["content"]
            tel2 = t2["kvlink_telemetry"]
            leak2 = "ALPHA-V1-4091" in ans2
            ok2 = ("BRAVO-V2-8842" in ans2) and ("7" in ans2) and (not leak2) and (tel2["dir_sync"]["action"] == "in_place_patch")
            turns.append({"turn": 2, "expected": "in_place_patch + BRAVO-V2-8842 (0 leak)", "ok": ok2, "stale_leak": leak2, "ans": ans2, "telemetry": tel2})
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"turn": 2, "response": t2}) + "\n")
            print(f"  [T2] ok={ok2} sync={tel2['dir_sync']['action']} patch_ms={tel2['dir_sync']['patch_ms']:.1f}ms ttft={tel2['ttft_ms']:.1f}ms leak={leak2} gen={tel2['gen_tokens']}", flush=True)

            # Create new module + delete legacy_canary.py directly on disk
            (tmp / "legacy_canary.py").unlink()
            (tmp / "audit_hook.py").write_text(
                '"""Newly created audit hook."""\n'
                'AUDIT_SIGNATURE = "OMEGA-NEW-5510"\n',
                encoding="utf-8",
            )
            t3 = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "kvlink-resident",
                    "messages": [{"role": "user", "content": "1) What is AUDIT_SIGNATURE in audit_hook.py? 2) Does legacy_canary.py still exist in the repository? Reply concisely."}],
                    "max_tokens": HARD_MIN_MAX_NEW,
                    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "seed": 44,
                },
            )
            ans3 = t3["choices"][0]["message"]["content"]
            tel3 = t3["kvlink_telemetry"]
            leak3 = "OBSOLETE-9918" in ans3
            ok3 = ("OMEGA-NEW-5510" in ans3) and (not leak3) and (tel3["dir_sync"]["action"] == "compacted_topology")
            turns.append({"turn": 3, "expected": "compacted_topology + OMEGA-NEW-5510 + legacy gone", "ok": ok3, "stale_leak": leak3, "ans": ans3, "telemetry": tel3})
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"turn": 3, "response": t3}) + "\n")
            print(f"  [T3] ok={ok3} sync={tel3['dir_sync']['action']} patch_ms={tel3['dir_sync']['patch_ms']:.1f}ms ttft={tel3['ttft_ms']:.1f}ms leak={leak3} gen={tel3['gen_tokens']}", flush=True)

            gens = [x["telemetry"]["gen_tokens"] for x in turns]
            receipt = {
                "benchmark": "stage12_live_disk_autosync_http",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "repo_tokens_initial": r_open["result"]["repo_tokens"],
                "open_ms": round(r_open["result"]["open_ms"], 1),
                "pass": f"{sum(1 for x in turns if x['ok'])}/{len(turns)}",
                "stale_leaks": sum(1 for x in turns if x.get("stale_leak")),
                "cutoffs": sum(1 for x in turns if x["telemetry"]["cutoff"] or not x["telemetry"]["closed_think"]),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "turns": turns,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(f"\nSTAGE 12 COMPLETE: pass={receipt['pass']} leaks={receipt['stale_leaks']} cutoffs={receipt['cutoffs']} MeanGen={receipt['mean_gen']} MaxGen={receipt['max_gen']}")
        finally:
            srv.shutdown()
            srv.server_close()
            client.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

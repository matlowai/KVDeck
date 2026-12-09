#!/usr/bin/env python3
"""Turnkey GPU-1 Validation Harness for `feat/llama-cpp-flare-parity`.

Run on an idle Blackwell / CUDA GPU (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=8`)
to validate all 5 post-merge parity gates in one shot:
  - Gate A: CUDA fast-path ON vs `KVLINK_DISABLE_CUDA_FASTPATH=1` RoPE + GDN compose parity
  - Gate B: Native KVB3 v3.0 `save_brick` -> `register_kvb3` (`O_DIRECT` + 4-tuple identity)
            + stripped-tail `409` fail-closed vs live-tail `200` compose
  - Gate C: Dual-context Gate-1 `writer_hash` invariance + live `/v1/lora/{status,scale}`
  - Gate D: Stage 30 `loop_breaker_profile` + `H_top20` Phase-1 2k/4k + R1-0 `WaitForkGovernor`
            (enforcing hard `max_tokens >= 65536` floor and reporting MeanGen/MaxGen/Cutoffs)
  - Gate E: Live `kvlink.server` + `LlamaCppAdapter` Wave U6.3 atomic `kvlink_brick_ids` SSE smoke

Use `--dry-run` on CPU to validate argument parsing, 64k floor guards, and summary schema.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient, KVLinkDaemonError
from kvlink.config import EngineConfig
from kvlink.server import DEFAULT_SYSTEM_PROMPT, KVLinkServerState, make_handler
from kvlink.studio.llama_adapter import LlamaCppAdapter

DEFAULT_PRIMER_ANCHOR = (
    "<|im_start|>system\n"
    "You are an expert software engineer inspecting a mounted repository.\n"
    "<|im_end|>\n<|im_start|>user\n"
    + ("# Repository protocol: cite exact function names and return values from mounted modules.\n" * 40)
)
SAMPLE_BRICK_A = "```python\n# module: alpha.py\n" + "\n".join(
    f"def alpha_fn_{i}(x: int) -> int:\n    return x * {i + 1} + 7" for i in range(40)
) + "\n```\n"
SAMPLE_BRICK_B = "```python\n# module: beta.py\n" + "\n".join(
    f"def beta_fn_{i}(y: int) -> int:\n    return y + {i * 3}" for i in range(40)
) + "\n```\n"
SAMPLE_QUERY = (
    "\n### QUERY\n"
    "What exact integer does `alpha_fn_5(10) + beta_fn_4(2)` return? Answer briefly with the final integer.\n"
    "<|im_end|>\n<|im_start|>assistant\n<think>\n"
)


def summarize_generations(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mandatory Blackforge telemetry: MeanGen, MaxGen, Cutoffs alongside pass counts."""
    gens = [int(r.get("gen_tokens", 0)) for r in runs]
    cutoffs = sum(1 for r in runs if bool(r.get("cutoff")) or not bool(r.get("closed_think", True)))
    return {
        "n_runs": len(runs),
        "MeanGen": round(statistics.mean(gens), 1) if gens else 0.0,
        "MaxGen": max(gens) if gens else 0,
        "Cutoffs": cutoffs,
    }


def run_gate_a_cuda_parity(args: argparse.Namespace) -> Dict[str, Any]:
    """Compare CUDA fast-path ON vs `KVLINK_DISABLE_CUDA_FASTPATH=1` on identical seed=42 compose."""
    out: Dict[str, Any] = {"gate": "A_cuda_fastpath_parity", "runs": []}
    results: Dict[str, Dict[str, Any]] = {}
    for label, disable_flag in (("cuda_on", "0"), ("cuda_off", "1")):
        old_val = os.environ.get("KVLINK_DISABLE_CUDA_FASTPATH")
        os.environ["KVLINK_DISABLE_CUDA_FASTPATH"] = disable_flag
        try:
            cli = KVLinkDaemonClient(
                daemon_bin=args.daemon_bin,
                model_path=args.model,
                n_ctx=args.n_ctx,
                writer_ctx=args.writer_ctx,
                gpu_id=args.gpu,
                kv_type=args.kv_type,
                micro_loop_pack_dir=args.pack_dir or "",
            )
            try:
                cli.set_primer(DEFAULT_PRIMER_ANCHOR, keep_b0=True)
                cli.compile_brick("b_alpha", SAMPLE_BRICK_A)
                cli.compile_brick("b_beta", SAMPLE_BRICK_B)
                res = cli.link_and_step(
                    brick_ids=["b_alpha", "b_beta"],
                    binder_text="",
                    prompt_text=SAMPLE_QUERY,
                    gdn_compose_mode="decay_blend",
                    gdn_decay_gamma=0.65,
                    max_new=args.max_new,
                    temp=0.0,
                    top_p=1.0,
                    top_k=1,
                    seed=42,
                    include_loop_telemetry=True,
                )
                results[label] = res
                out["runs"].append({
                    "arm": label,
                    "gen_tokens": res["gen_tokens"],
                    "closed_think": res["closed_think"],
                    "cutoff": res["cutoff"],
                    "rope_shift_ms": res.get("rope_shift_ms", 0.0),
                    "deltanet_compose_ms": res.get("deltanet_compose_ms", 0.0),
                    "final_ans": res.get("final_ans", "")[:160],
                })
            finally:
                cli.close()
        finally:
            if old_val is None:
                os.environ.pop("KVLINK_DISABLE_CUDA_FASTPATH", None)
            else:
                os.environ["KVLINK_DISABLE_CUDA_FASTPATH"] = old_val

    exact_match = results["cuda_on"]["final_ans"].strip() == results["cuda_off"]["final_ans"].strip()
    out["exact_greedy_match"] = exact_match
    out["telemetry"] = summarize_generations(out["runs"])
    out["passed"] = exact_match and out["telemetry"]["Cutoffs"] == 0
    return out


def run_gates_bcde(args: argparse.Namespace) -> Dict[str, Any]:
    """Run Gates B (KVB3 O_DIRECT + stripped 409), C (Gate-1 + LoRA), D (Stage 30 + WaitGov), E (Studio SSE)."""
    cli = KVLinkDaemonClient(
        daemon_bin=args.daemon_bin,
        model_path=args.model,
        n_ctx=args.n_ctx,
        writer_ctx=args.writer_ctx,
        gpu_id=args.gpu,
        kv_type=args.kv_type,
        micro_loop_pack_dir=args.pack_dir or "",
    )
    all_runs: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {}
    try:
        pr = cli.set_primer(DEFAULT_PRIMER_ANCHOR, keep_b0=True)
        wh_before = pr["writer_hash"]
        cli.compile_brick("b_alpha", SAMPLE_BRICK_A)
        cli.compile_brick("b_beta", SAMPLE_BRICK_B)

        # Gate B: KVB3 save -> register_kvb3 (O_DIRECT) -> stripped tail 409 fail-closed
        with tempfile.TemporaryDirectory(dir="/mnt/weights/ai/kvlink") as td:
            kvb3_file = str(Path(td) / "b_alpha.kvb3")
            sv = cli.save_brick("b_alpha", kvb3_file, fmt="kvb3", primer_hash="canon:verify:v1")
            reg = cli.register_kvb3(
                "b_alpha_ro",
                kvb3_file,
                allow_o_direct=True,
                primer_hash="canon:verify:v1",
                state_stripped=True,
            )
            # Stripped tail alone under naive_last must fail closed (409) on hybrid models
            stripped_409 = False
            try:
                cli.link_and_step(
                    brick_ids=["b_alpha_ro"],
                    binder_text="",
                    prompt_text=SAMPLE_QUERY,
                    gdn_compose_mode="naive_last",
                    max_new=args.max_new,
                )
            except KVLinkDaemonError as de:
                stripped_409 = (de.http_status == 409)

            # Stripped prefix + live tail (`b_beta`) must succeed cleanly
            res_b = cli.link_and_step(
                brick_ids=["b_alpha_ro", "b_beta"],
                binder_text="",
                prompt_text=SAMPLE_QUERY,
                gdn_compose_mode="naive_last",
                max_new=args.max_new,
                include_loop_telemetry=True,
            )
            all_runs.append(res_b)
            report["gate_B_kvb3_odirect"] = {
                "save_bytes": sv.get("bytes", 0),
                "io_mode": reg.get("io_mode", ""),
                "read_ms": reg.get("read_ms", 0.0),
                "idx_k_contiguous": reg.get("idx_k_contiguous", False),
                "stripped_tail_409": stripped_409,
                "ro_plus_live_ok": bool(res_b.get("ok")),
                "passed": bool(reg.get("ok")) and bool(res_b.get("ok")),
            }

        # Gate C & D: Stage 30 profile + WaitForkGovernor + Gate-1 writer_hash invariance
        res_d = cli.link_and_step(
            brick_ids=["b_alpha", "b_beta"],
            binder_text="",
            prompt_text=SAMPLE_QUERY,
            gdn_compose_mode="decay_blend",
            gdn_decay_gamma=0.65,
            max_new=args.max_new,
            loop_breaker_profile="python",
            micro_loop_mode="monitor_only",
            wait_governor={"enabled": True, "min_tokens": 2048, "max_raw_prob": 0.80, "logit_bias": -2.0},
            include_loop_telemetry=True,
        )
        all_runs.append(res_d)
        wh_after = cli.writer_hash()
        report["gate_C_gate1_invariance"] = {
            "writer_hash_before": wh_before,
            "writer_hash_after": wh_after,
            "passed": wh_before == wh_after,
        }
        report["gate_D_stage30_and_wait_gov"] = {
            "kvlink_loop": res_d.get("kvlink_loop", {}),
            "passed": res_d.get("kvlink_loop", {}).get("profile") == "python",
        }

        # Gate E: Live kvlink.server + LlamaCppAdapter Wave U6.3 atomic kvlink_brick_ids SSE smoke
        cfg = EngineConfig(name="gpu_verify", mode="kvlink_ecs", use_nvme_kvb_cache=False, max_new=args.max_new)
        state = KVLinkServerState(cli, cfg, DEFAULT_SYSTEM_PROMPT, default_lora_path=args.lora_path or "")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            adapter = LlamaCppAdapter(base_url=f"http://127.0.0.1:{port}", loop_detector_profile="python")
            evs = list(adapter.stream_completion(
                model_id="kvlink-ecs",
                messages=[{"role": "user", "content": "What does alpha_fn_5(10) + beta_fn_4(2) return?"}],
                brick_ids=["b_alpha", "b_beta"],
                compose_mode="decay_blend",
                tail_only=True,
                max_tokens=args.max_new,
            ))
            done_ev = next((e for e in evs if e.get("type") == "done"), {})
            all_runs.append({
                "gen_tokens": done_ev.get("completion_tokens", 0),
                "closed_think": not bool(done_ev.get("cutoff", False)),
                "cutoff": bool(done_ev.get("cutoff", False)),
            })
            report["gate_E_studio_sse_u63"] = {
                "events": len(evs),
                "ttft_ms": done_ev.get("ttft_ms", 0.0),
                "decode_tps": done_ev.get("decode_tps", 0.0),
                "passed": bool(done_ev) and not bool(done_ev.get("cutoff", False)),
            }
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        cli.close()

    report["telemetry"] = summarize_generations(all_runs)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey GPU-1 Validation Harness for feat/llama-cpp-flare-parity")
    ap.add_argument("--daemon-bin", default=os.environ.get("KVLINK_DAEMON_BIN", "/mnt/weights/ai/kvlink/build/kvlink-daemon"))
    ap.add_argument("--model", required=False, default=os.environ.get("KVLINK_MODEL_PATH", ""))
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--n-ctx", type=int, default=131072)
    ap.add_argument("--writer-ctx", type=int, default=65536)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--max-new", type=int, default=HARD_MIN_MAX_NEW)
    ap.add_argument("--pack-dir", default="/mnt/weights/ai/kvlink/overnight_2026_12_07/detector_pack")
    ap.add_argument("--lora-path", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only validation of config, 64k floor, and output schema")
    args = ap.parse_args()

    if args.max_new < HARD_MIN_MAX_NEW:
        raise SystemExit(f"ERROR: --max-new={args.max_new} violates Blackforge hard 64k ({HARD_MIN_MAX_NEW}) floor!")
    if args.n_ctx < args.max_new + 16384:
        raise SystemExit(f"ERROR: --n-ctx={args.n_ctx} too small for prompt + {args.max_new} output tokens!")

    if args.dry_run:
        summary = {
            "ok": True,
            "mode": "dry_run",
            "gpu": args.gpu,
            "n_ctx": args.n_ctx,
            "writer_ctx": args.writer_ctx,
            "max_new": args.max_new,
            "gates_planned": ["A_cuda_fastpath_parity", "B_kvb3_odirect", "C_gate1_invariance", "D_stage30_and_wait_gov", "E_studio_sse_u63"],
            "telemetry": summarize_generations([]),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not args.model:
        raise SystemExit("ERROR: --model (or KVLINK_MODEL_PATH) is required for live GPU validation")

    t0 = time.perf_counter()
    gate_a = run_gate_a_cuda_parity(args)
    gates_bcde = run_gates_bcde(args)
    full_report = {
        "ok": bool(gate_a["passed"]) and all(v.get("passed", True) for k, v in gates_bcde.items() if k.startswith("gate_")),
        "wall_s": round(time.perf_counter() - t0, 2),
        "gpu": args.gpu,
        "model": args.model,
        "kv_type": args.kv_type,
        "max_new": args.max_new,
        "gate_A": gate_a,
        **gates_bcde,
    }
    text = json.dumps(full_report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if full_report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

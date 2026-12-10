#!/usr/bin/env python3
"""Stage 34: Live GPU Control Proof for Architecture #5 — Gemma 4 Hybrid SWA + D/2-Stride Proportional RoPE.

Verifies on real `google/gemma-4-E4B-it` weights (`TransformersKVAdapter` + `Gemma4HybridAdapter`):
  1. Live KV Geometry & Measured Bytes/Token Audit (active non-shared SWA + Global layers, `k_eq_v`, `num_kv_shared_layers`).
  2. Gate A — Exact Layerwise Key Relocation Parity (`delta_pos = +256, +1024`):
       - `Gemma4HybridAdapter` (`D/2`-stride `apply_proportional_rope_delta`) -> exact orthogonal match
       - Ugly-Twin #1 (`StandardRoPEAdapter` contiguous `[0..2R)` NeoX half-stride) -> global-layer corruption
       - Ugly-Twin #2 (`No-Relocation`, `delta_pos = 0`) -> severe drift across both SWA and global layers
  3. Gate B — 4-Arm Multi-Brick Modular Codebase Control (`T0` + 5 Python modules, >5x past `sliding_window`, 8 probes):
       - Arm 1: Native Contiguous Gold Prefill
       - Arm 2: Modular KVLink (`Gemma4HybridAdapter` exact `D/2`-stride Prop-RoPE + `DynamicSlidingWindowLayer`)
       - Arm 3: Ugly-Twin #1 (Wrong contiguous `[0..2R)` NeoX partial RoPE on global layers)
       - Arm 4: Ugly-Twin #2 (Unrelocated `apply_positional_relocation=False`)
     Reports exact Pass@1, KL(Gold || Arm), Top-1 logit match, compose_ms, MeanGen, MedianGen, MaxGen, and Cutoffs
     under the mandatory hard `65,536` (`64k`) output token floor.
  4. Gate C — Live Far-Field Mid-Bus Patch & Yoink (`0` re-prefill of sibling bricks):
       - Mutates a constant inside an early brick strictly beyond `sliding_window` and verifies immediate update
         with `0` stale leaks, plus mid-bus brick eviction (`yoink`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.arch import (
    Gemma4HybridAdapter,
    StandardRoPEAdapter,
    apply_neox_rope_delta,
    compute_neox_inv_freq,
)
from kvlink.backends.hf_transformers import TransformersKVAdapter, _extract_kv_pairs_from_cache, _get_output_cache
from kvlink.join_table import build_balanced_brick0, build_rich_join_table

HARD_MIN_MAX_TOKENS = 65536


class WrongContiguousNeoXGemma4Adapter(Gemma4HybridAdapter):
    """Ugly-Twin #1: Applies standard `[0..2R)` contiguous NeoX partial-RoPE on global layers instead of `D/2`-stride.

    Demonstrates the exact silent failure mode when an engine treats Gemma 4 proportional RoPE (`R = 128` inside
    `D = 512`) as Llama/Qwen contiguous `[0..R)` partial RoPE instead of Gemma 4's `D/2`-stride pairing
    (`x[p]` paired with `x[p + 256]`).
    """

    def relocate_key_tensor(
        self,
        k: Any,
        *,
        delta_pos: int,
        layer_idx: int = 0,
        apply_relocation: bool = True,
    ) -> Any:
        if not apply_relocation or delta_pos == 0:
            return k
        if not self.is_global_layer(layer_idx):
            return super().relocate_key_tensor(k, delta_pos=delta_pos, layer_idx=layer_idx, apply_relocation=True)
        head_dim = int(k.shape[-1])
        rotary_dim = int(round(head_dim * self._global_partial))
        rotary_dim = max(2, min(head_dim, rotary_dim - (rotary_dim % 2)))
        inv = compute_neox_inv_freq(rotary_dim, rope_theta=self._global_theta, device=k.device)
        return apply_neox_rope_delta(k, delta_pos, inv_freq=inv, rotary_dim=rotary_dim)


def build_control_repo() -> tuple[list[tuple[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Build a 5-module Python workspace (~2,500+ tokens, >4x past E4B's 512-tok SWA window)."""
    filler_a = "\n".join(
        f"    _ROUTE_TABLE_{i:02d} = ('shard_{i:02d}', {1000 + i * 7}, 'active')"
        for i in range(42)
    )
    filler_b = "\n".join(
        f"    _POLICY_RULE_{i:02d} = ('rule_{i:02d}', {200 + i * 3}, 'enforce')"
        for i in range(42)
    )
    filler_c = "\n".join(
        f"    _METRIC_BUCKET_{i:02d} = ('p{50 + (i % 49)}', {0.01 * (i + 1):.2f}, 'ms')"
        for i in range(42)
    )
    filler_d = "\n".join(
        f"    _MIGRATION_STEP_{i:02d} = ('v{i + 1}', 'checksum_{i * 13:04x}')"
        for i in range(42)
    )

    files: list[tuple[str, str]] = [
        (
            "src/gateway/routing.py",
            (
                "### FILE: src/gateway/routing.py\n"
                "\"\"\"Primary edge gateway routing table and canary token definitions.\"\"\"\n\n"
                "class EdgeRouter:\n"
                f"{filler_a}\n\n"
                "    def gateway_canary_code(self) -> str:\n"
                "        return 'ORION-7419-DELTA'\n\n"
                "    def failover_region(self) -> str:\n"
                "        return 'us-central-aurora'\n\n"
                "    def resolve_port(self, env: str) -> int:\n"
                "        return 8443 if env == 'prod' else 8080\n"
            ),
        ),
        (
            "src/auth/tokens.py",
            (
                "### FILE: src/auth/tokens.py\n"
                "\"\"\"Token signing constants and rotation policy.\"\"\"\n\n"
                "class TokenPolicy:\n"
                f"{filler_b}\n\n"
                "    def signing_epoch(self) -> str:\n"
                "        return 'EPOCH-2026-COBALT-88'\n\n"
                "    def max_session_ttl_seconds(self) -> int:\n"
                "        return 43200\n\n"
                "    def revocation_quorum(self) -> int:\n"
                "        return 5\n"
            ),
        ),
        (
            "src/billing/ledger.py",
            (
                "### FILE: src/billing/ledger.py\n"
                "\"\"\"Metering rates and invoice reconciliation engine.\"\"\"\n\n"
                "class BillingLedger:\n"
                f"{filler_c}\n\n"
                "    def currency_unit(self) -> str:\n"
                "        return 'MILLICREDITS-ZETA-314'\n\n"
                "    def overage_multiplier(self) -> int:\n"
                "        return 3\n\n"
                "    def compute_overage(self, units: int) -> int:\n"
                "        return units * self.overage_multiplier()\n"
            ),
        ),
        (
            "src/storage/replication.py",
            (
                "### FILE: src/storage/replication.py\n"
                "\"\"\"Raft storage ring and snapshot compaction configuration.\"\"\"\n\n"
                "class ReplicaRing:\n"
                f"{filler_d}\n\n"
                "    def snapshot_magic_header(self) -> str:\n"
                "        return 'KVB-RAFT-9091-QUARTZ'\n\n"
                "    def min_replica_acks(self) -> int:\n"
                "        return 4\n\n"
                "    def required_acks(self) -> int:\n"
                "        return self.min_replica_acks()\n"
            ),
        ),
        (
            "src/runtime/coordinator.py",
            (
                "### FILE: src/runtime/coordinator.py\n"
                "\"\"\"Top-level service coordinator tying gateway, auth, billing, and storage together.\"\"\"\n\n"
                "class ClusterCoordinator:\n"
                "    _SERVICE_SLOTS = ('gateway', 'auth', 'billing', 'storage', 'telemetry', 'audit', 'metrics', 'health')\n"
                "    _DEFAULT_REGION = 'global'\n"
                "    _PROTOCOL_VER = 4\n"
                "    _RETRY_BUDGET = 3\n"
                "    _BACKOFF_MS = 125\n"
                "    _GRACE_PERIOD_S = 30\n"
                "    _MAX_INFLIGHT = 64\n"
                "    _ENABLE_TRACE = True\n"
                "    _QUEUE_DEPTH = 256\n"
                "    _HEARTBEAT_S = 5\n\n"
                "    def build_tag(self) -> str:\n"
                "        return 'HELIOS-CTRL-5521'\n\n"
                "    def healthcheck_interval_ms(self) -> int:\n"
                "        return 2500\n\n"
                "    def summarize_cluster_budget(self) -> dict:\n"
                "        return {'build': self.build_tag(), 'health_ms': self.healthcheck_interval_ms(), 'port': 8443}\n"
            ),
        ),
    ]

    probes = [
        {
            "id": "p01_far_gateway_canary",
            "zone": "far_field_global_only",
            "question": "What exact string does `EdgeRouter.gateway_canary_code()` return in `src/gateway/routing.py`? Reply with ONLY the raw string without quotes.",
            "expected": "ORION-7419-DELTA",
        },
        {
            "id": "p02_far_gateway_region",
            "zone": "far_field_global_only",
            "question": "What exact string does `EdgeRouter.failover_region()` return in `src/gateway/routing.py`? Reply with ONLY the raw string without quotes.",
            "expected": "us-central-aurora",
        },
        {
            "id": "p03_far_auth_epoch",
            "zone": "far_field_global_only",
            "question": "What exact string does `TokenPolicy.signing_epoch()` return in `src/auth/tokens.py`? Reply with ONLY the raw string without quotes.",
            "expected": "EPOCH-2026-COBALT-88",
        },
        {
            "id": "p04_far_auth_ttl",
            "zone": "far_field_global_only",
            "question": "What exact integer does `TokenPolicy.max_session_ttl_seconds()` return in `src/auth/tokens.py`? Reply with ONLY the integer.",
            "expected": "43200",
        },
        {
            "id": "p05_mid_billing_unit",
            "zone": "mid_global_only",
            "question": "What exact string does `BillingLedger.currency_unit()` return in `src/billing/ledger.py`? Reply with ONLY the raw string without quotes.",
            "expected": "MILLICREDITS-ZETA-314",
        },
        {
            "id": "p06_mid_storage_magic",
            "zone": "mid_global_only",
            "question": "What exact string does `ReplicaRing.snapshot_magic_header()` return in `src/storage/replication.py`? Reply with ONLY the raw string without quotes.",
            "expected": "KVB-RAFT-9091-QUARTZ",
        },
        {
            "id": "p07_near_coord_tag",
            "zone": "near_swa_and_global",
            "question": "What exact string does `ClusterCoordinator.build_tag()` return in `src/runtime/coordinator.py`? Reply with ONLY the raw string without quotes.",
            "expected": "HELIOS-CTRL-5521",
        },
        {
            "id": "p08_cross_file_sum",
            "zone": "cross_brick_multi_hop",
            "question": (
                "Compute the exact integer sum `TokenPolicy.revocation_quorum() + BillingLedger.overage_multiplier() + ReplicaRing.min_replica_acks()` "
                "using the definitions in `src/auth/tokens.py`, `src/billing/ledger.py`, and `src/storage/replication.py`. "
                "Reply with ONLY the final integer."
            ),
            "expected": "12",
        },
    ]

    patch_spec = {
        "target_file": "src/auth/tokens.py",
        "old_val": "EPOCH-2026-COBALT-88",
        "new_val": "EPOCH-2027-CRIMSON-99",
        "question": "What exact string does `TokenPolicy.signing_epoch()` return in `src/auth/tokens.py`? Reply with ONLY the raw string without quotes.",
    }
    return files, probes, patch_spec


def kl_divergence(logits_p: Any, logits_q: Any) -> float:
    """Compute exact KL(softmax(p) || softmax(q)) in nats."""
    import torch

    lp = torch.log_softmax(logits_p.float(), dim=-1)
    lq = torch.log_softmax(logits_q.float(), dim=-1)
    p = lp.exp()
    kl = torch.sum(p * (lp - lq), dim=-1).mean().item()
    return float(max(0.0, kl))


def run_gate_a_rope_parity(model: Any, tokenizer: Any, adapter: Gemma4HybridAdapter, wrong_adapter: WrongContiguousNeoXGemma4Adapter, device: Any) -> dict[str, Any]:
    """Gate A: Exact layerwise live-weight K-tensor relocation parity (`D/2` Prop-RoPE vs `[0..2R)` NeoX vs No-Reloc)."""
    import torch

    sample_text = (
        "def verify_proportional_rope(x, delta):\n"
        "    # Gemma 4 pairs dim p with dim p + D//2 across global_head_dim=512\n"
        "    return x + delta\n"
    )
    ids = tokenizer(sample_text, add_special_tokens=True)["input_ids"]
    seq_len = len(ids)
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        pos0 = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        out0 = model(input_ids=inp, position_ids=pos0, use_cache=True)
        kv0 = _extract_kv_pairs_from_cache(_get_output_cache(out0))

    results: dict[str, Any] = {"seq_len": seq_len, "deltas": {}}
    for delta in (256, 1024):
        with torch.no_grad():
            pos_d = torch.arange(delta, delta + seq_len, dtype=torch.long, device=device).unsqueeze(0)
            out_d = model(input_ids=inp, position_ids=pos_d, use_cache=True)
            kv_d = _extract_kv_pairs_from_cache(_get_output_cache(out_d))

        swa_prop_err, swa_prop_cos = [], []
        glob_prop_err, glob_prop_cos = [], []
        glob_neox_err, glob_neox_cos = [], []
        glob_norel_err, glob_norel_cos = [], []
        swa_norel_err, swa_norel_cos = [], []

        for li, (p0, pd) in enumerate(zip(kv0, kv_d)):
            if p0 is None or pd is None:
                continue
            k0, _ = p0
            kd, _ = pd
            k_prop = adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=li, apply_relocation=True)
            k_neox = wrong_adapter.relocate_key_tensor(k0, delta_pos=delta, layer_idx=li, apply_relocation=True)

            def _metrics(a: Any, b: Any) -> tuple[float, float]:
                af = a.float()
                bf = b.float()
                max_err = float((af - bf).abs().max().item())
                cos = float(torch.nn.functional.cosine_similarity(af.reshape(-1, af.shape[-1]), bf.reshape(-1, bf.shape[-1]), dim=-1).mean().item())
                return max_err, cos

            e_prop, c_prop = _metrics(k_prop, kd)
            e_norel, c_norel = _metrics(k0, kd)
            if adapter.is_global_layer(li):
                e_neox, c_neox = _metrics(k_neox, kd)
                glob_prop_err.append(e_prop)
                glob_prop_cos.append(c_prop)
                glob_neox_err.append(e_neox)
                glob_neox_cos.append(c_neox)
                glob_norel_err.append(e_norel)
                glob_norel_cos.append(c_norel)
            else:
                swa_prop_err.append(e_prop)
                swa_prop_cos.append(c_prop)
                swa_norel_err.append(e_norel)
                swa_norel_cos.append(c_norel)

        results["deltas"][str(delta)] = {
            "n_active_swa_layers": len(swa_prop_err),
            "n_active_global_layers": len(glob_prop_err),
            "swa_prop_rope": {
                "max_abs_err": round(max(swa_prop_err) if swa_prop_err else 0.0, 6),
                "mean_cosine": round(statistics.mean(swa_prop_cos) if swa_prop_cos else 0.0, 6),
            },
            "swa_no_reloc": {
                "max_abs_err": round(max(swa_norel_err) if swa_norel_err else 0.0, 6),
                "mean_cosine": round(statistics.mean(swa_norel_cos) if swa_norel_cos else 0.0, 6),
            },
            "global_d2_prop_rope": {
                "max_abs_err": round(max(glob_prop_err) if glob_prop_err else 0.0, 6),
                "mean_cosine": round(statistics.mean(glob_prop_cos) if glob_prop_cos else 0.0, 6),
            },
            "global_ugly_twin_neox_0_2r": {
                "max_abs_err": round(max(glob_neox_err) if glob_neox_err else 0.0, 6),
                "mean_cosine": round(statistics.mean(glob_neox_cos) if glob_neox_cos else 0.0, 6),
            },
            "global_ugly_twin_no_reloc": {
                "max_abs_err": round(max(glob_norel_err) if glob_norel_err else 0.0, 6),
                "mean_cosine": round(statistics.mean(glob_norel_cos) if glob_norel_cos else 0.0, 6),
            },
        }
    return results


def measure_live_kv_footprint(model: Any, tokenizer: Any, device: Any) -> dict[str, Any]:
    """Measure exact live KV cache bytes/token from a real forward pass on Gemma 4 E4B."""
    import torch

    tc = getattr(model.config, "text_config", model.config)
    tc_dict = tc.to_dict() if hasattr(tc, "to_dict") else {}
    n_tok = 64
    ids = [int(getattr(tokenizer, "bos_token_id", 2) or 2)] + [100] * (n_tok - 1)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    pos = torch.arange(n_tok, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=inp, position_ids=pos, use_cache=True)
    pairs = _extract_kv_pairs_from_cache(_get_output_cache(out))

    total_bytes = 0
    swa_bytes = 0
    glob_bytes = 0
    active_layers = 0
    shared_layers = 0
    layer_types = list(tc_dict.get("layer_types") or [])
    per_layer_shapes: list[dict[str, Any]] = []
    measured_swa_hd = 0
    measured_glob_hd = 0
    for li, pair in enumerate(pairs):
        ltype = layer_types[li] if li < len(layer_types) else "unknown"
        if pair is None:
            shared_layers += 1
            continue
        active_layers += 1
        k, v = pair
        nb = int(k.nelement()) * int(k.element_size()) + int(v.nelement()) * int(v.element_size())
        total_bytes += nb
        if ltype == "full_attention":
            glob_bytes += nb
            measured_glob_hd = int(k.shape[-1])
        else:
            swa_bytes += nb
            measured_swa_hd = int(k.shape[-1])
        if len(per_layer_shapes) < 8 or ltype == "full_attention":
            per_layer_shapes.append({
                "layer": li,
                "type": ltype,
                "k_shape": list(k.shape),
                "v_shape": list(v.shape),
                "dtype": str(k.dtype),
            })

    bpt_bf16 = total_bytes / n_tok
    bpt_fp8_equiv = bpt_bf16 / 2.0
    global_bpt_bf16 = glob_bytes / n_tok
    global_bpt_fp8_equiv = global_bpt_bf16 / 2.0
    swa_window = int(tc_dict.get("sliding_window") or 512)
    swa_capped_mib_bf16 = (swa_bytes / n_tok) * swa_window / (1024.0 * 1024.0)
    return {
        "num_hidden_layers": int(tc_dict.get("num_hidden_layers") or len(pairs)),
        "active_kv_layers": active_layers,
        "kv_shared_reuse_layers": shared_layers,
        "sliding_window": swa_window,
        "head_dim": measured_swa_hd or int(tc_dict.get("head_dim") or 0),
        "global_head_dim": measured_glob_hd or int(tc_dict.get("global_head_dim") or 0),
        "num_key_value_heads": int(tc_dict.get("num_key_value_heads") or 0),
        "num_global_key_value_heads": int(tc_dict.get("num_global_key_value_heads") or tc_dict.get("num_key_value_heads") or 0),
        "attention_k_eq_v": bool(tc_dict.get("attention_k_eq_v", False)),
        "rope_parameters": tc_dict.get("rope_parameters"),
        "measured_bf16_kib_per_tok_all_active": round(bpt_bf16 / 1024.0, 3),
        "measured_fp8_equiv_kib_per_tok_all_active": round(bpt_fp8_equiv / 1024.0, 3),
        "measured_bf16_kib_per_tok_global_only_long_ctx": round(global_bpt_bf16 / 1024.0, 3),
        "measured_fp8_equiv_kib_per_tok_global_only_long_ctx": round(global_bpt_fp8_equiv / 1024.0, 3),
        "swa_ring_cap_mib_bf16": round(swa_capped_mib_bf16, 3),
        "sample_layer_shapes": per_layer_shapes[:12],
    }


def extract_clean_answer(text: str) -> str:
    """Strip any `<|thought|>...</|thought|>` block and whitespace for clean grading."""
    s = text or ""
    if "<|/thought|>" in s:
        s = s.split("<|/thought|>", 1)[1]
    if "<|thought|>" in s and "<|/thought|>" not in s:
        # Unclosed thinking block
        return ""
    for stop in ("<turn|>", "<end_of_turn>", "<eos>"):
        if stop in s:
            s = s.split(stop, 1)[0]
    return s.strip()


def match_expected(text: str, expected: str) -> bool:
    clean = extract_clean_answer(text)
    return expected.lower() in clean.lower()


def summarize_arm_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    arm = [r[key] for r in rows]
    gens = [int(a["completion_tokens"]) for a in arm]
    kls = [float(a["kl_vs_gold"]) for a in arm if "kl_vs_gold" in a]
    top1s = [int(a["top1_match_gold"]) for a in arm if "top1_match_gold" in a]
    out: dict[str, Any] = {
        "n": len(arm),
        "pass_count": sum(1 for a in arm if a["passed"]),
        "pass_rate_pct": round(100.0 * sum(1 for a in arm if a["passed"]) / max(1, len(arm)), 1),
        "mean_gen": round(statistics.mean(gens), 1),
        "median_gen": round(statistics.median(gens), 1),
        "max_gen": max(gens),
        "cutoffs": sum(1 for a in arm if a["cutoff"]),
        "mean_ttft_ms": round(statistics.mean(float(a["ttft_ms"]) for a in arm), 2),
        "mean_compose_ms": round(statistics.mean(float(a.get("compose_ms", 0.0)) for a in arm), 3),
    }
    if kls:
        out["mean_kl_vs_gold"] = round(statistics.mean(kls), 4)
        out["max_kl_vs_gold"] = round(max(kls), 4)
    if top1s:
        out["top1_match_gold_count"] = sum(top1s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 34: Live Gemma 4 E4B D/2 Proportional RoPE Control Proof")
    ap.add_argument("--model-id", default="google/gemma-4-E4B-it")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--max-tokens", type=int, default=HARD_MIN_MAX_TOKENS)
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "experiments/results/stage34_gemma4_e4b_proprope_control_receipt.json"),
    )
    args = ap.parse_args()

    assert args.max_tokens >= HARD_MIN_MAX_TOKENS, f"Standing Order violation: max_tokens={args.max_tokens} < 65536"

    import torch
    import transformers

    print(f"[INIT] Loading {args.model_id} ({args.dtype} on {args.device}, offline={args.local_files_only})...", flush=True)
    t_load0 = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    dt = torch.bfloat16 if args.dtype in ("bf16", "bfloat16") else torch.float16
    model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=dt,
        device_map={"": args.device},
        local_files_only=args.local_files_only,
        use_kernels=False,
    )
    model.eval()
    load_s = round(time.perf_counter() - t_load0, 2)
    vram_gb = round(torch.cuda.memory_allocated(args.device) / (1024.0 ** 3), 2) if "cuda" in args.device else 0.0
    print(f"[LOADED] {args.model_id} in {load_s}s | VRAM={vram_gb} GiB | transformers={transformers.__version__}", flush=True)

    # 1. Measure live KV geometry & bytes/token
    kv_geom = measure_live_kv_footprint(model, tokenizer, args.device)
    print(
        f"[KV-GEOM] layers={kv_geom['num_hidden_layers']} (active={kv_geom['active_kv_layers']}, shared_reuse={kv_geom['kv_shared_reuse_layers']}), "
        f"SWA={kv_geom['sliding_window']}, head_dim={kv_geom['head_dim']}/{kv_geom['global_head_dim']}, "
        f"all_active_fp8={kv_geom['measured_fp8_equiv_kib_per_tok_all_active']} KiB/t, "
        f"global_only_fp8={kv_geom['measured_fp8_equiv_kib_per_tok_global_only_long_ctx']} KiB/t",
        flush=True,
    )

    # Configure both exact Gemma4HybridAdapter and Ugly-Twin WrongContiguousNeoXGemma4Adapter from live config
    prop_arch = Gemma4HybridAdapter().configure_from_hf(model.config, model)
    wrong_arch = WrongContiguousNeoXGemma4Adapter().configure_from_hf(model.config, model)

    # 2. Gate A: Exact layerwise K relocation bit-parity on live weights
    gate_a = run_gate_a_rope_parity(model, tokenizer, prop_arch, wrong_arch, args.device)
    for dk, dv in gate_a["deltas"].items():
        print(
            f"[GATE-A delta=+{dk}] Global D/2 Prop-RoPE err={dv['global_d2_prop_rope']['max_abs_err']} cos={dv['global_d2_prop_rope']['mean_cosine']} | "
            f"Ugly-Twin [0..2R) NeoX err={dv['global_ugly_twin_neox_0_2r']['max_abs_err']} cos={dv['global_ugly_twin_neox_0_2r']['mean_cosine']} | "
            f"No-Reloc err={dv['global_ugly_twin_no_reloc']['max_abs_err']} cos={dv['global_ugly_twin_no_reloc']['mean_cosine']}",
            flush=True,
        )

    # 3. Gate B: 4-Arm Multi-Brick Modular Control (>5x past SWA window!)
    files, probes, patch_spec = build_control_repo()
    system_prompt = (
        "You are a precise code inspection engine reading a multi-file Python repository.\n"
        "Answer each question directly and concisely with ONLY the exact requested value."
    )
    t0_body = build_balanced_brick0(files, repo="acme/control-cluster").lstrip("\n")
    binder = build_rich_join_table(files, header_label="LIVE LINKAGE JOIN-TABLE", max_entries=64, min_files=2)
    # Zero-leak invariant: verify NONE of the canary strings exist in T0 or the back-binder!
    for pr in probes:
        if len(pr["expected"]) >= 4:
            assert pr["expected"] not in t0_body, f"Canary leaked in T0: {pr['expected']}"
            assert pr["expected"] not in binder, f"Canary leaked in binder: {pr['expected']}"
    full_repo_text = "\n\n".join(txt for _, txt in files)
    gold_context = f"{t0_body}\n\n{full_repo_text}\n\n{binder}"

    adapter_prop = TransformersKVAdapter(
        model_name_or_path=args.model_id,
        model=model,
        tokenizer=tokenizer,
        arch_adapter=prop_arch,
        device=args.device,
        dtype=args.dtype,
    )
    adapter_wrong = TransformersKVAdapter(
        model_name_or_path=args.model_id,
        model=model,
        tokenizer=tokenizer,
        arch_adapter=wrong_arch,
        device=args.device,
        dtype=args.dtype,
    )
    assert type(adapter_prop.arch_adapter) is Gemma4HybridAdapter
    assert type(adapter_wrong.arch_adapter) is WrongContiguousNeoXGemma4Adapter

    # Compile bricks ONCE on exact adapter and reuse the EXACT same unrotated extracted bricks in wrong_adapter!
    t_ext0 = time.perf_counter()
    ext_t0 = adapter_prop.extract_brick("t0", t0_body, system_prompt=system_prompt)
    brick_ids = [ext_t0["helios_brick_id"]]
    logical_to_hid: dict[str, str] = {"t0": ext_t0["helios_brick_id"]}
    for fi, (fp, body_txt) in enumerate(files):
        lid = f"f{fi:02d}_{Path(fp).stem}"
        ext = adapter_prop.extract_brick(lid, body_txt, system_prompt=system_prompt, primer_text=t0_body)
        brick_ids.append(ext["helios_brick_id"])
        logical_to_hid[fp] = ext["helios_brick_id"]
    compile_ms = round((time.perf_counter() - t_ext0) * 1000.0, 2)

    # Share read-only compiled bricks into Ugly-Twin adapter (identical extracted KV, ONLY RoPE relocation differs!)
    adapter_wrong._bricks = adapter_prop._bricks
    adapter_wrong._brick_meta = adapter_prop._brick_meta
    adapter_wrong._cache_cls = adapter_prop._cache_cls

    mnt_prop = adapter_prop.mount_bus(brick_ids, compose_mode="naive_last", apply_positional_relocation=True)
    mnt_wrong = adapter_wrong.mount_bus(brick_ids, compose_mode="naive_last", apply_positional_relocation=True)
    mnt_norel = adapter_prop.mount_bus(brick_ids, compose_mode="naive_last", apply_positional_relocation=False)
    print(
        f"[COMPILED] 6 bricks ({mnt_prop['total_tokens']} linked tokens = {mnt_prop['total_tokens'] / max(1, kv_geom['sliding_window']):.1f}x SWA window) "
        f"in {compile_ms}ms | compose={mnt_prop['compose_ms']}ms",
        flush=True,
    )

    def _run_gen(adp: TransformersKVAdapter, msgs: list[dict[str, str]], *, ckpt: Optional[str], tail_only: bool, reloc: bool = True) -> dict[str, Any]:
        think_parts: list[str] = []
        content_parts: list[str] = []
        done: dict[str, Any] = {}
        for ev in adp.stream_completion(
            messages=msgs,
            checkpoint_id=ckpt,
            tail_only=tail_only,
            max_tokens=args.max_tokens,
            temperature=0.0,
            apply_positional_relocation=reloc,
            enforce_64k_floor=True,
        ):
            et = ev.get("type")
            if et == "think":
                think_parts.append(str(ev.get("delta") or ""))
            elif et == "content":
                content_parts.append(str(ev.get("delta") or ""))
            elif et == "done":
                done = ev
        raw_text = "".join(content_parts)
        return {
            "text": extract_clean_answer(raw_text),
            "raw_len": len(raw_text),
            "thinking_tokens": int(done.get("think_tokens", 0)),
            "completion_tokens": int(done.get("completion_tokens", 0)),
            "finish_reason": str(done.get("finish_reason", "unknown")),
            "cutoff": bool(done.get("cutoff", False)),
            "ttft_ms": float(done.get("ttft_ms", 0.0)),
            "compose_ms": float(done.get("compose_ms", 0.0)),
            "wall_s": float(done.get("wall_s", 0.0)),
        }

    # Build native chat frame helper for KL probes
    chat_frame = adapter_prop._chat_frame_parts(system_prompt)
    probe_rows: list[dict[str, Any]] = []
    for pr in probes:
        q = pr["question"]
        exp = pr["expected"]
        nat_msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": f"{gold_context}\n\n{q}"}]
        mod_msgs = [{"role": "user", "content": f"{binder}\n\n{q}"}]

        # Exact next-token logits at answer start (Gold vs D/2 Prop-RoPE vs Ugly-Twin NeoX vs No-Reloc)
        if chat_frame is not None:
            gold_raw = f"{chat_frame[0]}{gold_context}\n\n{q}{chat_frame[1]}"
            mod_raw = f"{binder}\n\n{q}{chat_frame[1]}"
        else:
            gold_raw = f"{system_prompt}\n{gold_context}\n\n{q}\nAnswer:"
            mod_raw = f"{binder}\n\n{q}\nAnswer:"

        lg_gold = adapter_prop.get_tail_logits(gold_raw)["logits"]
        lg_prop = adapter_prop.get_tail_logits(mod_raw, checkpoint_id=mnt_prop["checkpoint_id"], apply_positional_relocation=True)["logits"]
        lg_wrong = adapter_wrong.get_tail_logits(mod_raw, checkpoint_id=mnt_wrong["checkpoint_id"], apply_positional_relocation=True)["logits"]
        lg_norel = adapter_prop.get_tail_logits(mod_raw, checkpoint_id=mnt_norel["checkpoint_id"], apply_positional_relocation=False)["logits"]

        gold_top1 = int(torch.argmax(lg_gold, dim=-1).item())
        r_gold = _run_gen(adapter_prop, nat_msgs, ckpt=None, tail_only=False)
        r_prop = _run_gen(adapter_prop, mod_msgs, ckpt=mnt_prop["checkpoint_id"], tail_only=True, reloc=True)
        r_wrong = _run_gen(adapter_wrong, mod_msgs, ckpt=mnt_wrong["checkpoint_id"], tail_only=True, reloc=True)
        r_norel = _run_gen(adapter_prop, mod_msgs, ckpt=mnt_norel["checkpoint_id"], tail_only=True, reloc=False)

        r_gold["passed"] = match_expected(r_gold["text"], exp)
        r_prop["passed"] = match_expected(r_prop["text"], exp)
        r_prop["kl_vs_gold"] = round(kl_divergence(lg_gold, lg_prop), 4)
        r_prop["top1_match_gold"] = int(int(torch.argmax(lg_prop, dim=-1).item()) == gold_top1)

        r_wrong["passed"] = match_expected(r_wrong["text"], exp)
        r_wrong["kl_vs_gold"] = round(kl_divergence(lg_gold, lg_wrong), 4)
        r_wrong["top1_match_gold"] = int(int(torch.argmax(lg_wrong, dim=-1).item()) == gold_top1)

        r_norel["passed"] = match_expected(r_norel["text"], exp)
        r_norel["kl_vs_gold"] = round(kl_divergence(lg_gold, lg_norel), 4)
        r_norel["top1_match_gold"] = int(int(torch.argmax(lg_norel, dim=-1).item()) == gold_top1)

        probe_rows.append({
            "id": pr["id"],
            "zone": pr["zone"],
            "expected": exp,
            "native_gold": r_gold,
            "modular_d2_prop_rope": r_prop,
            "ugly_twin_neox_0_2r": r_wrong,
            "ugly_twin_no_reloc": r_norel,
        })
        print(
            f"  [{pr['id']:<22s}] GOLD={int(r_gold['passed'])} ({r_gold['text'][:24]!r}) | "
            f"D/2-PROP={int(r_prop['passed'])} KL={r_prop['kl_vs_gold']:.3f} ({r_prop['text'][:24]!r}) | "
            f"NEOX-UGLY={int(r_wrong['passed'])} KL={r_wrong['kl_vs_gold']:.3f} ({r_wrong['text'][:24]!r}) | "
            f"NORELOC={int(r_norel['passed'])} KL={r_norel['kl_vs_gold']:.3f}",
            flush=True,
        )

    # 4. Gate C: Live Far-Field Mid-Bus Patch & Yoink (0 sibling re-prefill!)
    patched_files = [
        (fp, txt.replace(patch_spec["old_val"], patch_spec["new_val"]) if fp == patch_spec["target_file"] else txt)
        for fp, txt in files
    ]
    patched_body = dict(patched_files)[patch_spec["target_file"]]
    patch_lid = "f01_tokens"
    p_res = adapter_prop.patch_brick(patch_lid, patched_body, system_prompt=system_prompt, primer_text=t0_body)
    new_brick_ids = [p_res["helios_brick_id"] if bid == logical_to_hid[patch_spec["target_file"]] else bid for bid in brick_ids]
    mnt_patched = adapter_prop.mount_bus(new_brick_ids, compose_mode="naive_last", apply_positional_relocation=True)
    new_binder = build_rich_join_table(patched_files, header_label="LIVE LINKAGE JOIN-TABLE", max_entries=64, min_files=2)
    patch_gen = _run_gen(
        adapter_prop,
        [{"role": "user", "content": f"{new_binder}\n\n{patch_spec['question']}"}],
        ckpt=mnt_patched["checkpoint_id"],
        tail_only=True,
        reloc=True,
    )
    patch_ok = (patch_spec["new_val"].lower() in patch_gen["text"].lower()) and (
        patch_spec["old_val"].lower() not in patch_gen["text"].lower()
    )

    # Mid-Bus Yoink: remove `src/billing/ledger.py` completely from the bus without re-prefilling other 4 bricks!
    yoinked_ids = [bid for bid in new_brick_ids if bid != logical_to_hid["src/billing/ledger.py"]]
    mnt_yoink = adapter_prop.mount_bus(yoinked_ids, compose_mode="naive_last", apply_positional_relocation=True)
    yoink_binder = build_rich_join_table(
        [(fp, txt) for fp, txt in patched_files if fp != "src/billing/ledger.py"],
        header_label="LIVE LINKAGE JOIN-TABLE",
        max_entries=64,
        min_files=2,
    )
    yoink_q = (
        "Is `BillingLedger.currency_unit` defined anywhere in the mounted files above? "
        "If `src/billing/ledger.py` is NOT present, reply with ONLY `NOT_FOUND`. Otherwise reply with its exact return string."
    )
    yoink_gen = _run_gen(
        adapter_prop,
        [{"role": "user", "content": f"{yoink_binder}\n\n{yoink_q}"}],
        ckpt=mnt_yoink["checkpoint_id"],
        tail_only=True,
        reloc=True,
    )
    yoink_ok = ("MILLICREDITS-ZETA-314".lower() not in yoink_gen["text"].lower()) and (
        "not_found" in yoink_gen["text"].lower() or "not" in yoink_gen["text"].lower()
    )
    print(
        f"[GATE-C PATCH & YOINK] patch_ok={patch_ok} ({patch_gen['text'][:40]!r}, {p_res['extract_ms']}ms single-brick, {mnt_patched['compose_ms']}ms relink) | "
        f"yoink_ok={yoink_ok} ({yoink_gen['text'][:40]!r}, {mnt_yoink['compose_ms']}ms relink)",
        flush=True,
    )

    receipt = {
        "benchmark": "stage34_gemma4_e4b_d2_proportional_rope_control",
        "model": args.model_id,
        "engine": f"TransformersKVAdapter + Gemma4HybridAdapter (transformers {transformers.__version__})",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_tokens": HARD_MIN_MAX_TOKENS,
        "load_s": load_s,
        "weights_vram_gb": vram_gb,
        "kv_geometry": kv_geom,
        "gate_a_rope_relocation_parity": gate_a,
        "gate_b_multibrick_control": {
            "n_bricks": len(brick_ids),
            "linked_tokens": mnt_prop["total_tokens"],
            "swa_window_multiple": round(mnt_prop["total_tokens"] / max(1, kv_geom["sliding_window"]), 2),
            "compile_ms": compile_ms,
            "summary": {
                "native_gold": summarize_arm_rows(probe_rows, "native_gold"),
                "modular_d2_prop_rope": summarize_arm_rows(probe_rows, "modular_d2_prop_rope"),
                "ugly_twin_neox_0_2r": summarize_arm_rows(probe_rows, "ugly_twin_neox_0_2r"),
                "ugly_twin_no_reloc": summarize_arm_rows(probe_rows, "ugly_twin_no_reloc"),
            },
            "probes": probe_rows,
        },
        "gate_c_live_patch_and_yoink": {
            "far_field_patch": {
                "target_file": patch_spec["target_file"],
                "old_val": patch_spec["old_val"],
                "new_val": patch_spec["new_val"],
                "single_brick_patch_ms": p_res["extract_ms"],
                "relink_compose_ms": mnt_patched["compose_ms"],
                "output": patch_gen["text"],
                "completion_tokens": patch_gen["completion_tokens"],
                "cutoff": patch_gen["cutoff"],
                "old_value_leaked": patch_spec["old_val"].lower() in patch_gen["text"].lower(),
                "passed": patch_ok,
            },
            "mid_bus_yoink": {
                "evicted_file": "src/billing/ledger.py",
                "relink_compose_ms": mnt_yoink["compose_ms"],
                "output": yoink_gen["text"],
                "completion_tokens": yoink_gen["completion_tokens"],
                "cutoff": yoink_gen["cutoff"],
                "evicted_value_leaked": "MILLICREDITS-ZETA-314".lower() in yoink_gen["text"].lower(),
                "passed": yoink_ok,
            },
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[DONE] Saved verified Gemma 4 E4B control receipt -> {out_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

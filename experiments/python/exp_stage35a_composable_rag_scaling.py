#!/usr/bin/env python3
"""Stage 35A-2 (Mythos-Hardened): Composable RAG Prior-Art Head-to-Head & `8k -> 64k` Scaling Curve.

Benchmarks 8 arms on identical pure-attention weights (`Meta-Llama-3-8B-Instruct` at 6k full-attn home turf, and
`google/gemma-4-E4B-it` across `8k -> 16k -> 32k -> 64k` tokens) with strict Mythos anti-confound controls:
  - Join-Table Parity Control: ALL prior-art baselines receive the EXACT SAME AST Back Join-Table tail (`binder`),
    plus an explicit `A5_kvlink_no_join_table` ablation isolating `T0 + BPE seam` from the join-table!
  - Accurate Prior-Art Nomenclature:
      * `A0_gold_full_prefill`:       Native contiguous prefix-cache-miss full prefill (`O(N^2)` ceiling)
      * `A2_prompt_cache_cold`:       Cold independently compiled chunks (no `T0`, no sink, no recompute) + RoPE + `binder`
      * `A3a_naive_pic_0pct`:         0% recompute BOS-sink + RoPE (no `T0`, no BPE seam padder) + `binder`
      * `A3b_epic_boundary_k`:        `EPIC` / `LegoLink`-style (`arXiv:2410.15332`): BOS-sink + RoPE + real layerwise
                                      recompute of first `k=32` boundary tokens per chunk + `binder`
      * `A4a_cacheblend_15pct`:       True `CacheBlend` (`EuroSys '25`, `r=15%`): Check-Layer 0/1 HKVD (`||V_new-V_old||_2`)
                                      top-15% token selection + tiled sparse (`q_tile=512`) layerwise Q/K/V/MLP recompute + `binder`
      * `A4b_cacheblend_5pct`:        True `CacheBlend` (`r=5%`) tiled sparse layerwise recompute + `binder`
      * `A5_kvlink_full`:             KVLink (`Law #10` immutable `T0` + two-sided `BpeValidPagePadder` + RoPE + `binder`)
      * `A5_kvlink_no_join_table`:    KVLink without `binder` (join-table ablation control)
  - Pareto Telemetry at Every Scale:
      Measured GPU wall-clock TTFT (`compose_ms + recompute_ms + tail_ms`), hardware-agnostic `token_layers`,
      measured `glue_tokens`, Pass@1 (`n=6`, zero canary leak in `T0`/`binder`), `Mean KL(Gold || Arm)`,
      `Top-1 Match`, `MeanGen`, `MedianGen`, `MaxGen`, and `Cutoffs` under the hard `65,536` ceiling.

Zero hardcoded host paths; saves incremental JSON receipt after every scale point.
"""
from __future__ import annotations

import argparse
import gc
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

from kvlink.arch import resolve_arch_adapter
from kvlink.backends.hf_transformers import (
    TransformersKVAdapter,
    _build_dynamic_cache,
    _extract_kv_pairs_from_cache,
    _get_output_cache,
)
from kvlink.bpe_seam import BpeValidPagePadder
from kvlink.join_table import build_balanced_brick0, build_rich_join_table

HARD_MIN_MAX_TOKENS = 65536


def kl_divergence(logits_p: Any, logits_q: Any) -> float:
    import torch

    lp = torch.log_softmax(logits_p.float(), dim=-1)
    lq = torch.log_softmax(logits_q.float(), dim=-1)
    p = lp.exp()
    return float(max(0.0, torch.sum(p * (lp - lq), dim=-1).mean().item()))


def extract_clean_answer(text: str) -> str:
    s = text or ""
    for tag in ("<|/thought|>", "</think>"):
        if tag in s:
            s = s.split(tag, 1)[1]
    for open_t, close_t in (("<|thought|>", "<|/thought|>"), ("<think>", "</think>")):
        if open_t in s and close_t not in s:
            return ""
    for stop in ("<turn|>", "<end_of_turn>", "<|eot_id|>", "<eos>", "<|im_end|>"):
        if stop in s:
            s = s.split(stop, 1)[0]
    return s.strip()


def build_scaled_repo(target_tokens: int, tokenizer: Any) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Generate a realistic multi-file Python repository scaled cleanly to `target_tokens` (~8k..64k).

    Uses 8 cohesive modules mounted in a REORDERED subset (simulating Composable RAG / multi-agent remix where
    prefix-cache hit rate is 0%). All canary return values sit deep inside each module (after the filler tables)
    so ZERO canaries ever leak into `T0` or the AST Back Join-Table!
    """
    n_modules = 8
    # Measure exact tokens per filler line with the live tokenizer so `actual_gold_tokens` matches `target_tokens`!
    sample_line = "    _SLOT_0_0042 = ('node_0_0042', 1042, 'ready', 0.43)\n"
    toks_per_line = max(1.0, float(len(tokenizer(sample_line, add_special_tokens=False)["input_ids"])))
    base_overhead_per_mod = 90.0
    t0_overhead = 700.0
    target_per_mod = max(220.0, (float(target_tokens) - t0_overhead) / n_modules)
    lines_per_mod = max(6, int((target_per_mod - base_overhead_per_mod) / toks_per_line))

    specs = [
        ("src/edge/gateway.py", "EdgeGateway", "canary_token", "ORION-8821-DELTA", "port_weight", 11),
        ("src/auth/verifier.py", "TokenVerifier", "signing_epoch", "COBALT-4419-SIGMA", "quorum_seats", 7),
        ("src/billing/meter.py", "UsageMeter", "currency_code", "ZETA-3141-MCR", "tier_factor", 5),
        ("src/storage/wal.py", "WalJournal", "magic_header", "QUARTZ-9092-WAL", "replica_min", 4),
        ("src/scheduler/queue.py", "WorkQueue", "scheduler_tag", "POLARIS-5520-Q", "max_retries", 6),
        ("src/telemetry/sink.py", "MetricSink", "export_bucket", "AURORA-7734-OTEL", "flush_batch", 9),
        ("src/policy/guard.py", "PolicyGuard", "audit_profile", "BASALT-6618-SEC", "strict_level", 3),
        ("src/runtime/cluster.py", "ClusterKernel", "build_stamp", "HELIOS-2026-KRN", "worker_slots", 8),
    ]

    files: list[tuple[str, str]] = []
    for mi, (fpath, cls_name, str_fn, str_val, int_fn, int_val) in enumerate(specs):
        filler = "\n".join(
            f"    _SLOT_{mi}_{li:04d} = ('node_{mi}_{li:04d}', {1000 + mi * 100 + li}, 'ready', {0.01 * ((li % 97) + 1):.2f})"
            for li in range(lines_per_mod)
        )
        body = (
            f"### FILE: {fpath}\n"
            f"\"\"\"Production module {cls_name} for distributed service workspace.\"\"\"\n\n"
            f"class {cls_name}:\n"
            f"{filler}\n\n"
            f"    def {str_fn}(self) -> str:\n"
            f"        return '{str_val}'\n\n"
            f"    def {int_fn}(self) -> int:\n"
            f"        return {int_val}\n"
        )
        files.append((fpath, body))

    # Reorder modules intentionally (`[3, 0, 5, 1, 6, 2, 7, 4]`) to simulate Composable RAG / multi-agent remix!
    perm = [3, 0, 5, 1, 6, 2, 7, 4]
    reordered = [files[i] for i in perm]

    probes = [
        {
            "id": "q01_early_wal",
            "question": "What exact string does `WalJournal.magic_header()` return in `src/storage/wal.py`? Reply with ONLY the raw string without quotes.",
            "expected": "QUARTZ-9092-WAL",
        },
        {
            "id": "q02_early_gateway",
            "question": "What exact string does `EdgeGateway.canary_token()` return in `src/edge/gateway.py`? Reply with ONLY the raw string without quotes.",
            "expected": "ORION-8821-DELTA",
        },
        {
            "id": "q03_mid_auth",
            "question": "What exact string does `TokenVerifier.signing_epoch()` return in `src/auth/verifier.py`? Reply with ONLY the raw string without quotes.",
            "expected": "COBALT-4419-SIGMA",
        },
        {
            "id": "q04_mid_billing",
            "question": "What exact string does `UsageMeter.currency_code()` return in `src/billing/meter.py`? Reply with ONLY the raw string without quotes.",
            "expected": "ZETA-3141-MCR",
        },
        {
            "id": "q05_late_policy",
            "question": "What exact string does `PolicyGuard.audit_profile()` return in `src/policy/guard.py`? Reply with ONLY the raw string without quotes.",
            "expected": "BASALT-6618-SEC",
        },
        {
            "id": "q06_cross_file_sum",
            "question": (
                "Compute the exact integer sum `TokenVerifier.quorum_seats() + UsageMeter.tier_factor() + WalJournal.replica_min()` "
                "using the definitions in `src/auth/verifier.py`, `src/billing/meter.py`, and `src/storage/wal.py`. "
                "Reply with ONLY the final integer."
            ),
            "expected": "16",  # 7 + 5 + 4 = 16
        },
    ]
    return reordered, probes


def forward_full_kv(model: Any, ids: list[int], device: Any) -> tuple[list[Optional[tuple[Any, Any]]], float]:
    """Run full forward pass preserving ALL pre-window KV tokens and return `(kv_pairs, ms)`."""
    import torch

    eff_cfg = getattr(model.config, "text_config", model.config)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    pos = torch.arange(len(ids), dtype=torch.long, device=device).unsqueeze(0)
    kwargs: dict[str, Any] = {"input_ids": inp, "position_ids": pos, "use_cache": True, "logits_to_keep": 1}
    ltypes = getattr(eff_cfg, "layer_types", None)
    if ltypes and any(t == "sliding_attention" for t in ltypes):
        from transformers.cache_utils import DynamicCache

        ext_cache = DynamicCache(config=eff_cfg)
        for lyr in getattr(ext_cache, "layers", ()):
            if hasattr(lyr, "activate_past_recording"):
                lyr.activate_past_recording()
        kwargs["past_key_values"] = ext_cache
    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(**kwargs)
    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0
    pairs = _extract_kv_pairs_from_cache(_get_output_cache(out))
    return [(p[0].detach().contiguous(), p[1].detach().contiguous()) if p is not None else None for p in pairs], ms


def slice_kv(pairs: list[Optional[tuple[Any, Any]]], start: int, end: int) -> list[Optional[tuple[Any, Any]]]:
    return [
        None if p is None else (p[0][:, :, start:end, :].contiguous(), p[1][:, :, start:end, :].contiguous())
        for p in pairs
    ]


def relocate_and_concat(
    segments: list[tuple[list[Optional[tuple[Any, Any]]], int]],
    arch_adapter: Any,
    device: Any,
) -> tuple[list[Optional[tuple[Any, Any]]], int, float]:
    """Exact RoPE relocation + concatenation returning `(kv_pairs, total_tokens, compose_ms)`."""
    import torch

    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_layers = len(segments[0][0])
    cur_pos = 0
    seg_deltas: list[int] = []
    for seg_kv, orig_off in segments:
        first_valid = next(p for p in seg_kv if p is not None)
        seg_len = int(first_valid[0].shape[-2])
        seg_deltas.append(cur_pos - orig_off)
        cur_pos += seg_len

    composed: list[Optional[tuple[Any, Any]]] = []
    for li in range(n_layers):
        ks, vs = [], []
        for (seg_kv, _), delta in zip(segments, seg_deltas):
            p = seg_kv[li]
            if p is None:
                continue
            k, v = p
            if delta != 0:
                k = arch_adapter.relocate_key_tensor(k, delta_pos=delta, layer_idx=li, apply_relocation=True)
            ks.append(k)
            vs.append(v)
        if not ks:
            composed.append(None)
        else:
            composed.append((torch.cat(ks, dim=-2).contiguous(), torch.cat(vs, dim=-2).contiguous()))
    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0
    return composed, cur_pos, ms


def _tiled_sparse_sdpa(
    q_sel: Any,
    k_full: Any,
    v_full: Any,
    sel_idx: Any,
    *,
    scale: float,
    sliding_window: Optional[int] = None,
    q_tile: int = 512,
) -> Any:
    """Memory-safe tiled sparse causal attention (`Q[m] x K[N]`) with zero `[M, N]` dense mask OOM up to 64k+!"""
    import torch
    import torch.nn.functional as F

    bsz, n_qh, m, hd = q_sel.shape
    n_k = int(k_full.shape[-2])
    out = torch.empty_like(q_sel)
    all_k_pos = torch.arange(n_k, device=q_sel.device)

    for s in range(0, m, q_tile):
        e = min(m, s + q_tile)
        q_c = q_sel[:, :, s:e, :]
        q_pos = sel_idx[s:e]  # sorted ascending!
        if sliding_window is not None and sliding_window > 0:
            k_lo = max(0, int(q_pos[0].item()) - (sliding_window - 1))
            k_hi = min(n_k, int(q_pos[-1].item()) + 1)
            k_c = k_full[:, :, k_lo:k_hi, :]
            v_c = v_full[:, :, k_lo:k_hi, :]
            k_pos = all_k_pos[k_lo:k_hi]
            mask = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)) & (
                k_pos.unsqueeze(0) > (q_pos.unsqueeze(1) - sliding_window)
            )
        else:
            k_hi = min(n_k, int(q_pos[-1].item()) + 1)
            k_c = k_full[:, :, :k_hi, :]
            v_c = v_full[:, :, :k_hi, :]
            k_pos = all_k_pos[:k_hi]
            mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
        out[:, :, s:e, :] = F.scaled_dot_product_attention(
            q_c,
            k_c,
            v_c,
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            scale=scale,
            enable_gqa=True,
        )
    return out


def selective_layerwise_recompute(
    model: Any,
    full_ids: list[int],
    base_kv: list[Optional[tuple[Any, Any]]],
    *,
    mode: str,
    ratio: float = 0.15,
    boundary_indices: Optional[list[int]] = None,
    device: Any,
    q_tile: int = 512,
) -> tuple[list[Optional[tuple[Any, Any]]], float, int, int]:
    """True layerwise sparse selective KV recomputation supporting BOTH `Llama` and `Gemma 4`!

    Modes:
      - `"cacheblend"` (`EuroSys '25`): Full Layer 0 + HKVD Check Layer 1 (`||V_new - V_stored||_2` -> top-`ratio`%
        selected tokens `sel_idx`) + sparse `[1, m, H]` tiled SDPA layerwise Q/K/V/MLP recompute for `l = 2..L_kv-1`.
      - `"epic"` (`arXiv:2410.15332`): Recomputes fixed `boundary_indices` (`first-k` tokens of each non-initial chunk)
        across all active KV layers `l = 0..L_kv-1` with sparse `[1, m, H]` tiled SDPA!

    Returns `(updated_kv, recompute_ms, n_selected_tokens, token_layers_executed)`.
    """
    import torch
    import torch.nn.functional as F

    # Clone KV buffers so base_kv stays pristine
    kv_buf: list[Optional[tuple[Any, Any]]] = [
        None if p is None else (p[0].clone(), p[1].clone()) for p in base_kv
    ]
    n_seq = len(full_ids)
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    is_gemma4 = hasattr(model, "model") and hasattr(model.model, "language_model")

    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    with torch.no_grad():
        if is_gemma4:
            from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as g4_rope

            lm = model.model.language_model
            n_active_kv_layers = int(lm.first_kv_shared_layer_idx)
            h = lm.embed_tokens(inp)
            pli = None
            if lm.hidden_size_per_layer_input:
                pli = lm.project_per_layer_inputs(h, lm.get_per_layer_inputs(inp, h))

            def _g4_layer_step(li: int, h_in: Any, idx_t: Optional[Any], *, check_hkvd: bool = False):
                lyr = lm.layers[li]
                attn = lyr.self_attn
                ltype = lm.config.layer_types[li]
                pos_t = (
                    torch.arange(n_seq, dtype=torch.long, device=device).unsqueeze(0)
                    if idx_t is None
                    else idx_t.unsqueeze(0)
                )
                cos, sin = lm.rotary_emb(h_in, pos_t, ltype)
                res = h_in
                xn = lyr.input_layernorm(h_in)
                inp_shape = xn.shape[:-1]
                h_shape = (*inp_shape, -1, attn.head_dim)
                q = attn.q_norm(attn.q_proj(xn).view(h_shape))
                q = g4_rope(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                k = attn.k_proj(xn).view(h_shape)
                v = attn.v_proj(xn).view(h_shape) if attn.v_proj is not None else k
                k = g4_rope(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                v = attn.v_norm(v).transpose(1, 2)

                chosen_idx = idx_t
                if check_hkvd:
                    # CacheBlend Layer 1 HKVD score: ||V_new - V_cached||_2 per token!
                    old_v = kv_buf[li][1]
                    hkvd = ((v.float() - old_v.float()) ** 2).sum(dim=(0, 1, 3))
                    m_sel = max(1, min(n_seq, int(math.ceil(ratio * n_seq))))
                    chosen_idx = torch.topk(hkvd, k=m_sel, largest=True).indices.sort().values
                    kv_buf[li] = (k.contiguous(), v.contiguous())
                    q = q[:, :, chosen_idx, :]
                    res = res[:, chosen_idx, :]
                    inp_shape = res.shape[:-1]
                elif idx_t is None:
                    kv_buf[li] = (k.contiguous(), v.contiguous())
                else:
                    kv_buf[li][0][:, :, idx_t, :] = k
                    kv_buf[li][1][:, :, idx_t, :] = v

                k_all, v_all = kv_buf[li]
                sw = attn.sliding_window if attn.is_sliding else None
                if chosen_idx is None:
                    # Full causal attention on Layer 0 (chunked for low VRAM at 64k!)
                    full_idx = torch.arange(n_seq, dtype=torch.long, device=device)
                    attn_out = _tiled_sparse_sdpa(q, k_all, v_all, full_idx, scale=attn.scaling, sliding_window=sw, q_tile=q_tile)
                else:
                    attn_out = _tiled_sparse_sdpa(q, k_all, v_all, chosen_idx, scale=attn.scaling, sliding_window=sw, q_tile=q_tile)

                attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
                attn_out = lyr.post_attention_layernorm(attn.o_proj(attn_out))
                h_mid = res + attn_out

                res2 = h_mid
                ff = lyr.mlp(lyr.pre_feedforward_layernorm(h_mid))
                h_out = res2 + lyr.post_feedforward_layernorm(ff)
                if lyr.hidden_size_per_layer_input and pli is not None:
                    p_in = pli[:, :, li, :] if chosen_idx is None else pli[:, chosen_idx, li, :]
                    res3 = h_out
                    h_out = res3 + lyr.post_per_layer_input_norm(
                        lyr.per_layer_projection(lyr.act_fn(lyr.per_layer_input_gate(h_out)) * p_in)
                    )
                h_out = h_out * lyr.layer_scalar
                return h_out, chosen_idx

            if mode == "cacheblend":
                h, _ = _g4_layer_step(0, h, None, check_hkvd=False)
                h_sel, sel_idx = _g4_layer_step(1, h, None, check_hkvd=True)
                del h
                m_selected = int(sel_idx.numel())
                for li in range(2, n_active_kv_layers):
                    h_sel, _ = _g4_layer_step(li, h_sel, sel_idx, check_hkvd=False)
                tok_layers = 2 * n_seq + max(0, n_active_kv_layers - 2) * m_selected
            elif mode == "epic":
                assert boundary_indices is not None
                sel_idx = torch.tensor(sorted(set(boundary_indices)), dtype=torch.long, device=device)
                m_selected = int(sel_idx.numel())
                h_sel = h[:, sel_idx, :]
                del h
                for li in range(0, n_active_kv_layers):
                    h_sel, _ = _g4_layer_step(li, h_sel, sel_idx, check_hkvd=False)
                tok_layers = n_active_kv_layers * m_selected
            else:
                raise ValueError(f"Unknown selective recompute mode={mode!r}")

        else:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope

            lm = model.model
            n_active_kv_layers = len(lm.layers)
            h = lm.embed_tokens(inp)

            def _llama_layer_step(li: int, h_in: Any, idx_t: Optional[Any], *, check_hkvd: bool = False):
                lyr = lm.layers[li]
                attn = lyr.self_attn
                pos_t = (
                    torch.arange(n_seq, dtype=torch.long, device=device).unsqueeze(0)
                    if idx_t is None
                    else idx_t.unsqueeze(0)
                )
                cos, sin = lm.rotary_emb(h_in, pos_t)
                res = h_in
                xn = lyr.input_layernorm(h_in)
                inp_shape = xn.shape[:-1]
                h_shape = (*inp_shape, -1, attn.head_dim)
                q = attn.q_proj(xn).view(h_shape).transpose(1, 2)
                k = attn.k_proj(xn).view(h_shape).transpose(1, 2)
                v = attn.v_proj(xn).view(h_shape).transpose(1, 2)
                q, k = llama_rope(q, k, cos, sin)

                chosen_idx = idx_t
                if check_hkvd:
                    old_v = kv_buf[li][1]
                    hkvd = ((v.float() - old_v.float()) ** 2).sum(dim=(0, 1, 3))
                    m_sel = max(1, min(n_seq, int(math.ceil(ratio * n_seq))))
                    chosen_idx = torch.topk(hkvd, k=m_sel, largest=True).indices.sort().values
                    kv_buf[li] = (k.contiguous(), v.contiguous())
                    q = q[:, :, chosen_idx, :]
                    res = res[:, chosen_idx, :]
                    inp_shape = res.shape[:-1]
                elif idx_t is None:
                    kv_buf[li] = (k.contiguous(), v.contiguous())
                else:
                    kv_buf[li][0][:, :, idx_t, :] = k
                    kv_buf[li][1][:, :, idx_t, :] = v

                k_all, v_all = kv_buf[li]
                if chosen_idx is None:
                    full_idx = torch.arange(n_seq, dtype=torch.long, device=device)
                    attn_out = _tiled_sparse_sdpa(q, k_all, v_all, full_idx, scale=attn.scaling, sliding_window=None, q_tile=q_tile)
                else:
                    attn_out = _tiled_sparse_sdpa(q, k_all, v_all, chosen_idx, scale=attn.scaling, sliding_window=None, q_tile=q_tile)

                attn_out = attn_out.transpose(1, 2).reshape(*inp_shape, -1).contiguous()
                h_mid = res + attn.o_proj(attn_out)
                h_out = h_mid + lyr.mlp(lyr.post_attention_layernorm(h_mid))
                return h_out, chosen_idx

            if mode == "cacheblend":
                h, _ = _llama_layer_step(0, h, None, check_hkvd=False)
                h_sel, sel_idx = _llama_layer_step(1, h, None, check_hkvd=True)
                del h
                m_selected = int(sel_idx.numel())
                for li in range(2, n_active_kv_layers):
                    h_sel, _ = _llama_layer_step(li, h_sel, sel_idx, check_hkvd=False)
                tok_layers = 2 * n_seq + max(0, n_active_kv_layers - 2) * m_selected
            elif mode == "epic":
                assert boundary_indices is not None
                sel_idx = torch.tensor(sorted(set(boundary_indices)), dtype=torch.long, device=device)
                m_selected = int(sel_idx.numel())
                h_sel = h[:, sel_idx, :]
                del h
                for li in range(0, n_active_kv_layers):
                    h_sel, _ = _llama_layer_step(li, h_sel, sel_idx, check_hkvd=False)
                tok_layers = n_active_kv_layers * m_selected
            else:
                raise ValueError(f"Unknown selective recompute mode={mode!r}")

    if "cuda" in str(device):
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0
    return kv_buf, ms, m_selected, tok_layers


def eval_arm_on_probes(
    model: Any,
    tokenizer: Any,
    kv_pairs: list[Optional[tuple[Any, Any]]],
    n_linked: int,
    probes: list[dict[str, Any]],
    *,
    binder_text: str,
    close_suffix: str,
    device: Any,
    eos_ids: set[int],
    max_new_tokens: int,
    gold_logits_list: Optional[list[Any]] = None,
    setup_ms: float = 0.0,
    setup_token_layers: int = 0,
    n_active_kv_layers: int = 24,
) -> tuple[dict[str, Any], list[Any]]:
    """Evaluate all 6 probes over `kv_pairs`, returning `(arm_summary, first_logits_list)`."""
    import torch

    eff_cfg = getattr(model.config, "text_config", model.config)
    max_pos = int(getattr(eff_cfg, "max_position_embeddings", 8192) or 8192)

    def enc(txt: str) -> list[int]:
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]

    logits_out: list[Any] = []
    rows: list[dict[str, Any]] = []
    for qi, pr in enumerate(probes):
        tail_str = f"\n\n{binder_text}\n\n{pr['question']}{close_suffix}" if binder_text else f"\n\n{pr['question']}{close_suffix}"
        tail_ids = enc(tail_str)
        n_tail = len(tail_ids)
        eff_max = max(1, min(int(max_new_tokens), max_pos - n_linked - n_tail))

        cache = _build_dynamic_cache(kv_pairs, model_config=model.config, total_tokens=n_linked)
        inp = torch.tensor([tail_ids], dtype=torch.long, device=device)
        pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=device).unsqueeze(0)
        attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=device)

        if "cuda" in str(device):
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(
                input_ids=inp,
                position_ids=pos,
                attention_mask=attn_mask,
                past_key_values=cache,
                cache_position=pos[0],
                use_cache=True,
            )
        if "cuda" in str(device):
            torch.cuda.synchronize(device)
        tail_ms = (time.perf_counter() - t0) * 1000.0
        first_logits = out.logits[:, -1, :].detach().float().cpu()
        logits_out.append(first_logits)
        live_cache = _get_output_cache(out)
        cur_len = n_linked + n_tail

        gen_ids: list[int] = []
        finish_reason = "length"
        next_logits = out.logits[:, -1, :]
        for _ in range(eff_max):
            nxt = int(torch.argmax(next_logits[0], dim=-1).item())
            if nxt in eos_ids:
                finish_reason = "stop"
                break
            gen_ids.append(nxt)
            step_inp = torch.tensor([[nxt]], dtype=torch.long, device=device)
            step_pos = torch.tensor([[cur_len]], dtype=torch.long, device=device)
            step_mask = torch.ones((1, cur_len + 1), dtype=torch.long, device=device)
            with torch.no_grad():
                out = model(
                    input_ids=step_inp,
                    position_ids=step_pos,
                    attention_mask=step_mask,
                    past_key_values=live_cache,
                    cache_position=step_pos[0],
                    use_cache=True,
                )
            live_cache = _get_output_cache(out)
            next_logits = out.logits[:, -1, :]
            cur_len += 1

        del live_cache
        clean = extract_clean_answer(tokenizer.decode(gen_ids, skip_special_tokens=False))
        passed = pr["expected"].lower() in clean.lower()
        kl_val = 0.0
        top1_match = 1
        if gold_logits_list is not None:
            kl_val = round(kl_divergence(gold_logits_list[qi], first_logits), 4)
            top1_match = int(int(torch.argmax(first_logits, dim=-1).item()) == int(torch.argmax(gold_logits_list[qi], dim=-1).item()))

        rows.append({
            "id": pr["id"],
            "passed": passed,
            "output": clean[:80],
            "tail_tokens": n_tail,
            "tail_prefill_ms": round(tail_ms, 2),
            "total_ttft_ms": round(setup_ms + tail_ms, 2),
            "total_token_layers": setup_token_layers + n_active_kv_layers * n_tail,
            "kl_vs_gold": kl_val,
            "top1_match_gold": top1_match,
            "completion_tokens": len(gen_ids),
            "cutoff": finish_reason == "length",
        })

    gens = [r["completion_tokens"] for r in rows]
    summary = {
        "n": len(rows),
        "pass_count": sum(1 for r in rows if r["passed"]),
        "pass_rate_pct": round(100.0 * sum(1 for r in rows if r["passed"]) / max(1, len(rows)), 1),
        "mean_kl_vs_gold": round(statistics.mean(r["kl_vs_gold"] for r in rows), 4),
        "max_kl_vs_gold": round(max(r["kl_vs_gold"] for r in rows), 4),
        "top1_match_gold_count": sum(r["top1_match_gold"] for r in rows),
        "setup_ms": round(setup_ms, 2),
        "mean_tail_ms": round(statistics.mean(r["tail_prefill_ms"] for r in rows), 2),
        "mean_ttft_ms": round(statistics.mean(r["total_ttft_ms"] for r in rows), 2),
        "mean_tail_tokens": round(statistics.mean(r["tail_tokens"] for r in rows), 1),
        "mean_token_layers": round(statistics.mean(r["total_token_layers"] for r in rows), 1),
        "mean_gen": round(statistics.mean(gens), 1),
        "median_gen": round(statistics.median(gens), 1),
        "max_gen": max(gens),
        "cutoffs": sum(1 for r in rows if r["cutoff"]),
        "probes": rows,
    }
    return summary, logits_out


def run_scale_point(
    model: Any,
    tokenizer: Any,
    arch_adapter: Any,
    *,
    model_id: str,
    target_tokens: int,
    open_prefix: str,
    close_suffix: str,
    eos_ids: set[int],
    device: str,
    max_tokens: int,
    epic_boundary_k: int = 32,
) -> dict[str, Any]:
    import torch

    def enc(txt: str) -> list[int]:
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]

    files, probes = build_scaled_repo(target_tokens, tokenizer)
    t0_body = build_balanced_brick0(files, repo="acme/composable-rag").lstrip("\n")
    binder_text = build_rich_join_table(files, header_label="LIVE LINKAGE JOIN-TABLE", max_entries=128, min_files=2)
    # Zero-leak invariant: verify NONE of the canary strings appear in T0 or binder!
    for pr in probes:
        if len(pr["expected"]) >= 4:
            assert pr["expected"] not in t0_body, f"Canary leaked in T0: {pr['expected']}"
            assert pr["expected"] not in binder_text, f"Canary leaked in binder: {pr['expected']}"

    glue_tokens = len(enc(f"\n\n{binder_text}\n\n"))
    is_gemma4 = hasattr(model, "model") and hasattr(model.model, "language_model")
    n_active_kv_layers = (
        int(model.model.language_model.first_kv_shared_layer_idx)
        if is_gemma4
        else len(model.model.layers)
    )

    # BPE Seam Padder for KVLink A5 (`page_tokens=128` for Gemma 4, `64` for Llama-3)
    page_tokens = int(arch_adapter.capabilities().page_tokens)
    padder = BpeValidPagePadder(enc, lambda ids: tokenizer.decode(ids, skip_special_tokens=False))

    def _pad_to_page(toks: list[int], right_toks: list[int]) -> list[int]:
        rem = (-len(toks)) % page_tokens
        if rem == 0:
            return list(toks)
        pad = padder.build_pad_tokens(toks, rem, right_tokens=right_toks)
        return list(toks) + list(pad)

    # Encode T0 + each module cleanly
    t0_ids = enc(open_prefix + t0_body + "\n\n")
    sink_ids = enc(open_prefix)
    mod_ids_raw: list[list[int]] = [enc(body + "\n\n") for _, body in files]

    # KVLink padded bricks (two-sided BPE-valid page alignment on every module!)
    t0_ids_padded = _pad_to_page(t0_ids, mod_ids_raw[0][:8])
    mod_ids_padded: list[list[int]] = []
    for mi, mids in enumerate(mod_ids_raw):
        nxt_peek = mod_ids_raw[mi + 1][:8] if mi + 1 < len(mod_ids_raw) else enc("\n\n" + binder_text[:32])
        mod_ids_padded.append(_pad_to_page(mids, nxt_peek))

    full_gold_ids = t0_ids + [tok for mids in mod_ids_raw for tok in mids]
    full_pic_ids = sink_ids + [tok for mids in mod_ids_raw for tok in mids]
    full_kvl_ids = t0_ids_padded + [tok for mids in mod_ids_padded for tok in mids]
    print(
        f"\n--- SCALE {target_tokens}t ({model_id}): actual_gold={len(full_gold_ids)}t, actual_kvl={len(full_kvl_ids)}t, "
        f"glue_tokens={glue_tokens}t, active_kv_layers={n_active_kv_layers} ---",
        flush=True,
    )

    arms_out: dict[str, Any] = {}

    # 1. A0: Native Contiguous Gold (Prefix-Cache Miss -> full O(N^2) prefill!)
    kv_gold, gold_prefill_ms = forward_full_kv(model, full_gold_ids, device)
    a0_res, gold_logits = eval_arm_on_probes(
        model, tokenizer, kv_gold, len(full_gold_ids), probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=None,
        setup_ms=gold_prefill_ms, setup_token_layers=n_active_kv_layers * len(full_gold_ids),
        n_active_kv_layers=n_active_kv_layers,
    )
    arms_out["A0_gold_full_prefill"] = a0_res
    del kv_gold
    torch.cuda.empty_cache()
    print(f"  [A0 Gold      ] pass={a0_res['pass_count']}/{a0_res['n']} | TTFT={a0_res['mean_ttft_ms']:8.1f}ms (prefill={gold_prefill_ms:7.1f}ms) | tokL={a0_res['mean_token_layers']:.0f}", flush=True)

    # Precompute cold chunks (`A2`: zero sink, zero T0) and BOS-sink chunks (`A3a/A3b/A4`: sink-only, NO T0!)
    cold_segs: list[tuple[list[Optional[tuple[Any, Any]]], int]] = []
    for mids in mod_ids_raw:
        kv_m, _ = forward_full_kv(model, mids, device)
        cold_segs.append((kv_m, 0))
    kv_a2, n_a2, a2_comp_ms = relocate_and_concat(cold_segs, arch_adapter, device)
    del cold_segs
    torch.cuda.empty_cache()

    a2_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_a2, n_a2, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=a2_comp_ms, setup_token_layers=0, n_active_kv_layers=n_active_kv_layers,
    )
    arms_out["A2_prompt_cache_cold"] = a2_res
    del kv_a2
    torch.cuda.empty_cache()
    print(f"  [A2 ColdChunk ] pass={a2_res['pass_count']}/{a2_res['n']} | KL={a2_res['mean_kl_vs_gold']:6.4f} | TTFT={a2_res['mean_ttft_ms']:8.1f}ms | tokL={a2_res['mean_token_layers']:.0f}", flush=True)

    # Build BOS-sink independently compiled chunks (`[sink | chunk_i]` -> slice chunk_i) shared by A3a, A3b, A4a, A4b!
    kv_sink, _ = forward_full_kv(model, sink_ids, device)
    pic_segs: list[tuple[list[Optional[tuple[Any, Any]]], int]] = [(kv_sink, 0)]
    chunk_starts: list[int] = []
    cur = len(sink_ids)
    for mids in mod_ids_raw:
        chunk_starts.append(cur)
        kv_sm, _ = forward_full_kv(model, sink_ids + mids, device)
        pic_segs.append((slice_kv(kv_sm, len(sink_ids), len(sink_ids) + len(mids)), len(sink_ids)))
        cur += len(mids)
        del kv_sm
    kv_pic_base, n_pic, pic_comp_ms = relocate_and_concat(pic_segs, arch_adapter, device)
    del pic_segs, kv_sink
    torch.cuda.empty_cache()

    # 3. A3a: Naive PIC (0% Recompute: BOS-sink + RoPE, no T0, no BPE seam padder) + binder
    a3a_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_pic_base, n_pic, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=pic_comp_ms, setup_token_layers=0, n_active_kv_layers=n_active_kv_layers,
    )
    arms_out["A3a_naive_pic_0pct"] = a3a_res
    print(f"  [A3a NaivePIC ] pass={a3a_res['pass_count']}/{a3a_res['n']} | KL={a3a_res['mean_kl_vs_gold']:6.4f} | TTFT={a3a_res['mean_ttft_ms']:8.1f}ms | tokL={a3a_res['mean_token_layers']:.0f}", flush=True)

    # 4. A3b: EPIC-Style (Boundary-k=32 tokens per non-initial chunk recomputed across all active KV layers) + binder
    epic_indices: list[int] = []
    for cs, mids in zip(chunk_starts[1:], mod_ids_raw[1:]):
        epic_indices.extend(range(cs, min(cs + epic_boundary_k, cs + len(mids))))
    kv_epic, epic_recomp_ms, epic_m, epic_tokL = selective_layerwise_recompute(
        model, full_pic_ids, kv_pic_base, mode="epic", boundary_indices=epic_indices, device=device
    )
    a3b_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_epic, n_pic, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=pic_comp_ms + epic_recomp_ms, setup_token_layers=epic_tokL, n_active_kv_layers=n_active_kv_layers,
    )
    a3b_res["recomputed_tokens"] = epic_m
    a3b_res["recompute_ms"] = round(epic_recomp_ms, 2)
    arms_out["A3b_epic_boundary_k32"] = a3b_res
    del kv_epic
    torch.cuda.empty_cache()
    print(f"  [A3b EPIC-k32 ] pass={a3b_res['pass_count']}/{a3b_res['n']} | KL={a3b_res['mean_kl_vs_gold']:6.4f} | TTFT={a3b_res['mean_ttft_ms']:8.1f}ms (recomp={epic_recomp_ms:6.1f}ms, m={epic_m}) | tokL={a3b_res['mean_token_layers']:.0f}", flush=True)

    # 5. A4a: CacheBlend-15% (True Check-Layer HKVD top-15% sparse layerwise recompute) + binder
    kv_cb15, cb15_recomp_ms, cb15_m, cb15_tokL = selective_layerwise_recompute(
        model, full_pic_ids, kv_pic_base, mode="cacheblend", ratio=0.15, device=device
    )
    a4a_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_cb15, n_pic, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=pic_comp_ms + cb15_recomp_ms, setup_token_layers=cb15_tokL, n_active_kv_layers=n_active_kv_layers,
    )
    a4a_res["recomputed_tokens"] = cb15_m
    a4a_res["recompute_ms"] = round(cb15_recomp_ms, 2)
    arms_out["A4a_cacheblend_15pct"] = a4a_res
    del kv_cb15
    torch.cuda.empty_cache()
    print(f"  [A4a CB-15%   ] pass={a4a_res['pass_count']}/{a4a_res['n']} | KL={a4a_res['mean_kl_vs_gold']:6.4f} | TTFT={a4a_res['mean_ttft_ms']:8.1f}ms (recomp={cb15_recomp_ms:6.1f}ms, m={cb15_m}) | tokL={a4a_res['mean_token_layers']:.0f}", flush=True)

    # 6. A4b: CacheBlend-5% (True Check-Layer HKVD top-5% sparse layerwise recompute) + binder
    kv_cb05, cb05_recomp_ms, cb05_m, cb05_tokL = selective_layerwise_recompute(
        model, full_pic_ids, kv_pic_base, mode="cacheblend", ratio=0.05, device=device
    )
    a4b_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_cb05, n_pic, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=pic_comp_ms + cb05_recomp_ms, setup_token_layers=cb05_tokL, n_active_kv_layers=n_active_kv_layers,
    )
    a4b_res["recomputed_tokens"] = cb05_m
    a4b_res["recompute_ms"] = round(cb05_recomp_ms, 2)
    arms_out["A4b_cacheblend_5pct"] = a4b_res
    del kv_cb05, kv_pic_base
    torch.cuda.empty_cache()
    print(f"  [A4b CB-5%    ] pass={a4b_res['pass_count']}/{a4b_res['n']} | KL={a4b_res['mean_kl_vs_gold']:6.4f} | TTFT={a4b_res['mean_ttft_ms']:8.1f}ms (recomp={cb05_recomp_ms:6.1f}ms, m={cb05_m}) | tokL={a4b_res['mean_token_layers']:.0f}", flush=True)

    # 7. A5: KVLink (`Law #10` immutable T0 + two-sided BPE seam padder + RoPE) — BOTH `+ join_table` AND `- join_table` ablation!
    kv_t0, _ = forward_full_kv(model, t0_ids_padded, device)
    kvl_segs: list[tuple[list[Optional[tuple[Any, Any]]], int]] = [(kv_t0, 0)]
    for mids_pad in mod_ids_padded:
        kv_tm, _ = forward_full_kv(model, t0_ids_padded + mids_pad, device)
        kvl_segs.append((slice_kv(kv_tm, len(t0_ids_padded), len(t0_ids_padded) + len(mids_pad)), len(t0_ids_padded)))
        del kv_tm
    kv_a5, n_a5, kvl_comp_ms = relocate_and_concat(kvl_segs, arch_adapter, device)
    del kvl_segs, kv_t0
    torch.cuda.empty_cache()

    a5_res, _ = eval_arm_on_probes(
        model, tokenizer, kv_a5, n_a5, probes,
        binder_text=binder_text, close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=kvl_comp_ms, setup_token_layers=0, n_active_kv_layers=n_active_kv_layers,
    )
    a5_res["compose_ms"] = round(kvl_comp_ms, 2)
    a5_res["speedup_vs_gold_x"] = round(a0_res["mean_ttft_ms"] / max(0.1, a5_res["mean_ttft_ms"]), 2)
    a5_res["speedup_vs_cb15_x"] = round(a4a_res["mean_ttft_ms"] / max(0.1, a5_res["mean_ttft_ms"]), 2)
    arms_out["A5_kvlink_full"] = a5_res
    print(
        f"  [A5 KVLink    ] pass={a5_res['pass_count']}/{a5_res['n']} | KL={a5_res['mean_kl_vs_gold']:6.4f} | "
        f"TTFT={a5_res['mean_ttft_ms']:8.1f}ms ({a5_res['speedup_vs_gold_x']:.1f}x vs Gold, {a5_res['speedup_vs_cb15_x']:.1f}x vs CB-15%) | tokL={a5_res['mean_token_layers']:.0f}",
        flush=True,
    )

    a5_no_jt, _ = eval_arm_on_probes(
        model, tokenizer, kv_a5, n_a5, probes,
        binder_text="", close_suffix=close_suffix, device=device, eos_ids=eos_ids,
        max_new_tokens=max_tokens, gold_logits_list=gold_logits,
        setup_ms=kvl_comp_ms, setup_token_layers=0, n_active_kv_layers=n_active_kv_layers,
    )
    a5_no_jt["compose_ms"] = round(kvl_comp_ms, 2)
    arms_out["A5_kvlink_no_join_table"] = a5_no_jt
    print(f"  [A5 No-JT Abl ] pass={a5_no_jt['pass_count']}/{a5_no_jt['n']} | KL={a5_no_jt['mean_kl_vs_gold']:6.4f} | TTFT={a5_no_jt['mean_ttft_ms']:8.1f}ms | tokL={a5_no_jt['mean_token_layers']:.0f}", flush=True)

    del kv_a5
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "target_tokens": target_tokens,
        "actual_gold_tokens": len(full_gold_ids),
        "actual_kvlink_tokens": n_a5,
        "glue_tokens": glue_tokens,
        "active_kv_layers": n_active_kv_layers,
        "gold_quality_gate_passed": a0_res["pass_count"] >= 5,
        "arms": arms_out,
    }


def run_model_track(
    model_id: str,
    scales: list[int],
    *,
    device: str,
    dtype_str: str,
    local_files_only: bool,
    max_tokens: int,
    out_json: Path,
    receipt_root: dict[str, Any],
) -> dict[str, Any]:
    import torch
    import transformers

    print(f"\n================ STAGE 35A-2 COMPOSABLE RAG SCALING: {model_id} ({scales}) ================", flush=True)
    t_l0 = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    cfg = transformers.AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
    archs = getattr(cfg, "architectures", None) or []
    loader = (
        getattr(transformers, archs[0])
        if (archs and hasattr(transformers, archs[0]) and "ForConditionalGeneration" in archs[0])
        else transformers.AutoModelForCausalLM
    )
    dt = torch.bfloat16 if dtype_str in ("bf16", "bfloat16") else torch.float16
    model = loader.from_pretrained(
        model_id,
        dtype=dt,
        device_map={"": device},
        local_files_only=local_files_only,
        use_kernels=False,
    )
    model.eval()
    load_s = round(time.perf_counter() - t_l0, 2)
    vram_gb = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 2) if "cuda" in device else 0.0

    arch_adapter = resolve_arch_adapter(model_id=model_id, config=model.config, model=model)
    helper = TransformersKVAdapter(
        model_name_or_path=model_id,
        model=model,
        tokenizer=tokenizer,
        arch_adapter=arch_adapter,
        device=device,
        dtype=dtype_str,
    )
    sys_prompt = "You are a precise code inspection engine reading a multi-file Python repository. Reply concisely with ONLY the requested value."
    chat_frame = helper._chat_frame_parts(sys_prompt)
    assert chat_frame is not None
    open_prefix, close_suffix = chat_frame

    eos_ids: set[int] = set()
    eff_cfg = getattr(model.config, "text_config", model.config)
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(eff_cfg, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw, int):
            eos_ids.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw if x is not None)

    track = {
        "model": model_id,
        "arch_id": arch_adapter.capabilities().arch_id,
        "load_s": load_s,
        "weights_vram_gb": vram_gb,
        "scales": [],
    }
    receipt_root["tracks"].append(track)

    for sc in scales:
        res = run_scale_point(
            model,
            tokenizer,
            arch_adapter,
            model_id=model_id,
            target_tokens=sc,
            open_prefix=open_prefix,
            close_suffix=close_suffix,
            eos_ids=eos_ids,
            device=device,
            max_tokens=max_tokens,
        )
        track["scales"].append(res)
        receipt_root["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt_root, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return track


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 35A-2: Composable RAG Prior-Art & 8k->64k Scaling Curve")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=HARD_MIN_MAX_TOKENS)
    ap.add_argument("--skip-llama", action="store_true")
    ap.add_argument("--gemma-scales", nargs="+", type=int, default=[8192, 16384, 32768, 65536])
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "experiments/results/stage35a_composable_rag_scaling_receipt.json"),
    )
    args = ap.parse_args()
    assert args.max_tokens >= HARD_MIN_MAX_TOKENS, f"Standing Order violation: max_tokens={args.max_tokens} < 65536"

    out_path = Path(args.out)
    receipt: dict[str, Any] = {
        "benchmark": "stage35a_2_composable_rag_prior_art_and_scaling_curve",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_tokens": HARD_MIN_MAX_TOKENS,
        "methodology": {
            "join_table_parity": "All arms (A0, A2, A3a, A3b, A4a, A4b, A5) receive identical AST Back Join-Table tail (`binder`), plus explicit `A5_kvlink_no_join_table` ablation.",
            "cacheblend_implementation": "True EuroSys '25 Check-Layer 0/1 HKVD (`||V_new - V_stored||_2`) top-r% selection + tiled sparse (`q_tile=512`) layerwise Q/K/V/MLP recomputation across active KV layers.",
            "epic_implementation": "True arXiv:2410.15332 boundary-k (`k=32` tokens per non-initial chunk) layerwise recomputation.",
            "note_max_pos_clamp": "Meta-Llama-3-8B-Instruct max_position_embeddings=8192 (run at 6k full-attn home turf); Gemma 4 E4B (131k native) runs full 8k->64k at hard 65,536 floor.",
        },
        "tracks": [],
    }

    if not args.skip_llama:
        run_model_track(
            "meta-llama/Meta-Llama-3-8B-Instruct",
            [6144],
            device=args.device,
            dtype_str=args.dtype,
            local_files_only=args.local_files_only,
            max_tokens=args.max_tokens,
            out_json=out_path,
            receipt_root=receipt,
        )

    run_model_track(
        "google/gemma-4-E4B-it",
        args.gemma_scales,
        device=args.device,
        dtype_str=args.dtype,
        local_files_only=args.local_files_only,
        max_tokens=args.max_tokens,
        out_json=out_path,
        receipt_root=receipt,
    )

    print(f"\n[DONE] Saved Stage 35A-2 Composable RAG Scaling receipt -> {out_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

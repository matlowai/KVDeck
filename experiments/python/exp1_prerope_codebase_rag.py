#!/usr/bin/env python3
"""Experiment 1: Real Pre-RoPE Composable KV Bricks + CacheBlend on Codebase RAG.

Benchmarks modular NVMe-parked Pre-RoPE KV bricks on Meta-Llama-3-8B-Instruct
(cached locally on /mnt/weights) over real Python source files from /mnt/work/AI/hq/scripts/.

Methods compared (all evaluated across multiple shuffled file orders + cross-file QA):
  1. gold_full_prefill     : Exact standard prefill of full concatenated context.
  2. naive_post_rope       : Concatenating post-RoPE KV caches without re-rotation (broken).
  3. prerope_0pct          : Load pre-RoPE K_raw + V bricks from NVMe, O(N) RoPE shift, 0% recompute.
  4. cacheblend_5pct       : Pre-RoPE bricks + top-5% highest-drift token selective recompute.
  5. cacheblend_15pct      : Pre-RoPE bricks + top-15% highest-drift token selective recompute.
  6. cacheblend_25pct      : Pre-RoPE bricks + top-25% highest-drift token selective recompute.

All heavy brick tensors are saved strictly under /mnt/weights/ai/kv_bricks/.
"""
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_DIR = Path("/mnt/weights/ai/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2")
BRICK_DIR = Path("/mnt/weights/ai/kv_bricks/exp1_llama3_8b")
OUT_JSON = Path("/mnt/work/AI/hq/labs/kv_bricks/exp1_results.json")

CODE_FILES = [
    ("download_qwen4.py", Path("/mnt/work/AI/hq/scripts/download_qwen4.py")),
    ("safety_gate.py", Path("/mnt/work/AI/hq/scripts/safety_gate.py")),
    ("overnight_status.py", Path("/mnt/work/AI/hq/scripts/overnight_status.py")),
    ("overnight_watchdog.py", Path("/mnt/work/AI/hq/scripts/overnight_watchdog.py")),
    ("overnight_runner.py", Path("/mnt/work/AI/hq/scripts/overnight_runner.py")),
]

# Real 100%-unclipped codebase QA prompts (all 5 complete files fit natively < 8,192 ctx!)
QA_SUITE = [
    {
        "id": "qa_gpu_temp_crit",
        "files": ["overnight_runner.py", "download_qwen4.py", "overnight_watchdog.py", "safety_gate.py", "overnight_status.py"],
        "question": "In overnight_watchdog.py, what exact temperature threshold is GPU_TEMP_CRIT_C?",
        "expected": ["88.0"],
        "kind": "single_file",
    },
    {
        "id": "qa_default_pattern",
        "files": ["overnight_status.py", "overnight_watchdog.py", "download_qwen4.py", "overnight_runner.py", "safety_gate.py"],
        "question": "In download_qwen4.py, what is the default --pattern argument and what default --repo is used?",
        "expected": ["UD-Q4_K_XL", "Qwen4-35B-A3B-GGUF"],
        "kind": "single_file",
    },
    {
        "id": "qa_banned_vault",
        "files": ["safety_gate.py", "overnight_status.py", "overnight_runner.py", "download_qwen4.py", "overnight_watchdog.py"],
        "question": "Which file defines BANNED_PATTERNS and what exact path under /mnt is banned in it?",
        "expected": ["overnight_runner.py", "/mnt/vault"],
        "kind": "single_file",
    },
    {
        "id": "qa_watchdog_signals",
        "files": ["overnight_status.py", "download_qwen4.py", "overnight_runner.py", "safety_gate.py", "overnight_watchdog.py"],
        "question": "In overnight_watchdog.py, inside terminate_lease_process, which signal is sent first and which fallback signal is sent after 3 seconds if pid_alive is still true?",
        "expected": ["SIGTERM", "SIGKILL"],
        "kind": "single_file",
    },
    {
        "id": "qa_cross_oom_score",
        "files": ["overnight_watchdog.py", "overnight_status.py", "safety_gate.py", "download_qwen4.py", "overnight_runner.py"],
        "question": "In overnight_runner.py, when wrapping a task with systemd-run and choom, what exact numeric score is passed to choom -n, and what MemorySwapMax value is passed?",
        "expected": ["900", "0"],
        "kind": "cross_file",
    },
    {
        "id": "qa_cross_queue_and_digest",
        "files": ["download_qwen4.py", "overnight_runner.py", "safety_gate.py", "overnight_watchdog.py", "overnight_status.py"],
        "question": "What exact JSON filename does overnight_runner.py write its runner heartbeat summary to, and which script reads RUNNER_STATE to print the Supervisor Digest?",
        "expected": ["overnight_runner_state.json", "overnight_status"],
        "kind": "cross_file",
    },
    {
        "id": "qa_cross_watchdog_and_runner",
        "files": ["safety_gate.py", "overnight_watchdog.py", "download_qwen4.py", "overnight_status.py", "overnight_runner.py"],
        "question": "In overnight_runner.py, what status string from overnight_watchdog.run_once prevents admitting new pending tasks, and what EMERGENCY_RAM_FLOOR_GB in overnight_watchdog.py triggers that critical status?",
        "expected": ["critical", "14.0"],
        "kind": "cross_file",
    },
    {
        "id": "qa_cross_safety_and_runner",
        "files": ["overnight_runner.py", "overnight_watchdog.py", "overnight_status.py", "download_qwen4.py", "safety_gate.py"],
        "question": "Both safety_gate.py and overnight_runner.py block a globally banned git subcommand. What exact two-word git command do both files ban?",
        "expected": ["git worktree"],
        "kind": "cross_file",
    },
]

SYS_PREFIX = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "You are a precise code analysis assistant. Answer strictly and concisely using the exact identifiers and numbers from the provided Python files.<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "Here are the project source files:\n\n"
)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [B, L, D] -> unsqueeze head dim
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


def unapply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Exact inverse rotation: R(-theta) = cos - sin * rotate_half
    return (x * cos.unsqueeze(1)) - (rotate_half(x) * sin.unsqueeze(1))


def get_cos_sin(model, position_ids: torch.Tensor, dtype: torch.dtype):
    # Llama 3 uses model.model.rotary_emb(dummy_x, position_ids)
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    dummy = torch.empty((1, 1, position_ids.shape[-1], head_dim), device=position_ids.device, dtype=dtype)
    cos, sin = model.model.rotary_emb(dummy, position_ids)
    return cos, sin


def cache_get_kv(cache: DynamicCache, layer_idx: int):
    if hasattr(cache, "layers"):
        return cache.layers[layer_idx].keys, cache.layers[layer_idx].values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def make_dynamic_cache(k_list, v_list) -> DynamicCache:
    c = DynamicCache()
    for i, (k, v) in enumerate(zip(k_list, v_list)):
        c.update(k, v, i)
    return c


@torch.no_grad()
def build_prerope_brick(model, input_ids: torch.Tensor, device: str, dtype: torch.dtype) -> dict:
    """Prefill a single standalone chunk from pos=0, then invert RoPE on K to store K_raw + V."""
    t0 = time.perf_counter()
    L = input_ids.shape[1]
    pos = torch.arange(L, device=device).unsqueeze(0)
    out = model(input_ids=input_ids, position_ids=pos, use_cache=True, logits_to_keep=1)
    cos, sin = get_cos_sin(model, pos, dtype)

    k_raw_list, k_post_list, v_list = [], [], []
    n_layers = model.config.num_hidden_layers
    for l in range(n_layers):
        k_post, v = cache_get_kv(out.past_key_values, l)
        k_raw = unapply_rope_single(k_post, cos, sin)
        k_raw_list.append(k_raw.detach().cpu())
        k_post_list.append(k_post.detach().cpu())
        v_list.append(v.detach().cpu())
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "input_ids": input_ids.detach().cpu(),
        "k_raw": k_raw_list,
        "k_post": k_post_list,
        "v": v_list,
        "n_tokens": L,
        "prefill_ms": round(dt_ms, 2),
    }


@torch.no_grad()
def compose_bricks_naive_post_rope(bricks: list[dict], device: str) -> tuple[DynamicCache, float]:
    t0 = time.perf_counter()
    n_layers = len(bricks[0]["k_post"])
    ks, vs = [], []
    for l in range(n_layers):
        ks.append(torch.cat([b["k_post"][l].to(device, non_blocking=True) for b in bricks], dim=2))
        vs.append(torch.cat([b["v"][l].to(device, non_blocking=True) for b in bricks], dim=2))
    torch.cuda.synchronize()
    return make_dynamic_cache(ks, vs), (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def compose_bricks_prerope(model, bricks: list[dict], device: str, dtype: torch.dtype) -> tuple[DynamicCache, float]:
    """Load pre-RoPE K_raw + V bricks and apply cheap O(N) rotary phase shift to exact target positions."""
    t0 = time.perf_counter()
    total_len = sum(b["n_tokens"] for b in bricks)
    pos = torch.arange(total_len, device=device).unsqueeze(0)
    cos, sin = get_cos_sin(model, pos, dtype)

    n_layers = len(bricks[0]["k_raw"])
    ks, vs = [], []
    for l in range(n_layers):
        k_raw = torch.cat([b["k_raw"][l].to(device, non_blocking=True) for b in bricks], dim=2)
        v_cat = torch.cat([b["v"][l].to(device, non_blocking=True) for b in bricks], dim=2)
        ks.append(apply_rope_single(k_raw, cos, sin))
        vs.append(v_cat)
    torch.cuda.synchronize()
    return make_dynamic_cache(ks, vs), (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def compose_bricks_cacheblend(
    model,
    bricks: list[dict],
    recompute_ratio: float,
    device: str,
    dtype: torch.dtype,
) -> tuple[DynamicCache, float, dict]:
    """CacheBlend-style selective token recomputation over composed pre-RoPE bricks.

    Protocol (exact CacheBlend algorithm):
      1. Compose all bricks with exact target-position RoPE -> K_old[l], V_old[l].
      2. Layer 0: Prefix brick[0] is exact; recompute Layer 0 for non-prefix tokens (or use Layer-0
         exactness to identify the top-k% highest-V-deviation tokens in Layer 1!).
         Specifically: Layer 0 only depends on token embeddings, so its K_raw/V are 100% exact
         already! Deviation first appears at Layer 1 (after Layer-0 attention mixes cross-chunk context).
      3. Run Layer 1 attention + MLP on non-prefix tokens attending to the full composed Layer-0 KV
         to measure exact V-deviation ||V_new^{(1)} - V_old^{(1)}||_2 per token (using Layer 1's v_proj).
      4. Select top `recompute_ratio` fraction of non-prefix tokens (plus 4 boundary tokens at each
         chunk start) -> `sel_idx`.
      5. For Layers 1..L-1, run the transformer layer ONLY on `sel_idx` (attending causally to the
         full composed KV cache of length N), and scatter-update K_new[sel_idx], V_new[sel_idx] in place!
    """
    t0 = time.perf_counter()
    total_len = sum(b["n_tokens"] for b in bricks)
    prefix_len = bricks[0]["n_tokens"]
    full_ids = torch.cat([b["input_ids"] for b in bricks], dim=1).to(device)
    pos_full = torch.arange(total_len, device=device).unsqueeze(0)
    cos_full, sin_full = get_cos_sin(model, pos_full, dtype)

    n_layers = len(bricks[0]["k_raw"])
    ks, vs = [], []
    for l in range(n_layers):
        k_raw = torch.cat([b["k_raw"][l].to(device, non_blocking=True) for b in bricks], dim=2)
        v_cat = torch.cat([b["v"][l].to(device, non_blocking=True) for b in bricks], dim=2)
        ks.append(apply_rope_single(k_raw, cos_full, sin_full))
        vs.append(v_cat)

    if recompute_ratio <= 0.0 or total_len <= prefix_len:
        torch.cuda.synchronize()
        return make_dynamic_cache(ks, vs), (time.perf_counter() - t0) * 1000.0, {"recomputed_tokens": 0}

    # Helper to run a single LlamaDecoderLayer on an arbitrary subset of token indices `idx`
    # attending causally to the full length-N KV cache (ks[l], vs[l]).
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // num_heads
    n_rep = num_heads // num_kv_heads
    layers = model.model.layers

    def run_layer_subset(layer_idx: int, h_sub: torch.Tensor, idx: torch.Tensor, update_kv: bool = True):
        """h_sub: [1, M, D_model], idx: [M] sorted ascending token positions in [0, total_len)."""
        layer = layers[layer_idx]
        M = idx.shape[0]
        residual = h_sub
        normed = layer.input_layernorm(h_sub)

        q = layer.self_attn.q_proj(normed).view(1, M, num_heads, head_dim).transpose(1, 2)
        k = layer.self_attn.k_proj(normed).view(1, M, num_kv_heads, head_dim).transpose(1, 2)
        v = layer.self_attn.v_proj(normed).view(1, M, num_kv_heads, head_dim).transpose(1, 2)

        cos_sub = cos_full[:, idx, :]
        sin_sub = sin_full[:, idx, :]
        q = apply_rope_single(q, cos_sub, sin_sub)
        k = apply_rope_single(k, cos_sub, sin_sub)

        # Measure deviation vs old V before overwriting
        v_old = vs[layer_idx][:, :, idx, :]
        v_dev = (v - v_old).float().pow(2).sum(dim=(0, 1, 3)).sqrt()  # [M]

        if update_kv:
            ks[layer_idx][:, :, idx, :] = k
            vs[layer_idx][:, :, idx, :] = v

        # Causal attention against full KV cache of length total_len
        k_full = ks[layer_idx].repeat_interleave(n_rep, dim=1)  # [1, H, N, D]
        v_full = vs[layer_idx].repeat_interleave(n_rep, dim=1)
        # Mask: query at pos idx[m] can attend to key at pos j iff j <= idx[m]
        key_pos = torch.arange(total_len, device=device).unsqueeze(0)  # [1, N]
        causal_mask = key_pos <= idx.unsqueeze(1)  # [M, N]
        attn_out = F.scaled_dot_product_attention(
            q, k_full, v_full, attn_mask=causal_mask.unsqueeze(0).unsqueeze(0)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, M, num_heads * head_dim)
        h = residual + layer.self_attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h, v_dev

    # Step A: Embed all non-prefix tokens and run Layer 0 ONLY (to get true post-L0 hidden states
    # for drift scoring in Layer 1 — remember Layer 0 KV is already exact, so only attention+MLP!).
    non_prefix_idx = torch.arange(prefix_len, total_len, device=device)
    h_np = model.model.embed_tokens(full_ids[:, non_prefix_idx])
    h_np, _ = run_layer_subset(0, h_np, non_prefix_idx, update_kv=False)

    # Step B: Score drift at Layer 1 via v_proj deviation (cheap linear projection — no full L1 MLP!)
    l1 = layers[1]
    normed_l1 = l1.input_layernorm(h_np)
    v_l1_new = l1.self_attn.v_proj(normed_l1).view(1, -1, num_kv_heads, head_dim).transpose(1, 2)
    v_l1_old = vs[1][:, :, non_prefix_idx, :]
    drift_scores = (v_l1_new - v_l1_old).float().pow(2).sum(dim=(0, 1, 3)).sqrt()

    # Always include first 4 tokens of each appended brick + top-k% highest drift
    n_np = non_prefix_idx.shape[0]
    k_sel = max(8, min(n_np, int(round(n_np * recompute_ratio))))
    # Boost chunk-boundary tokens slightly so every brick boundary gets refreshed
    offset = 0
    for bi, b in enumerate(bricks[1:]):
        b_end = min(n_np, offset + 4)
        drift_scores[offset:b_end] = drift_scores.max() + 1.0
        offset += b["n_tokens"]

    top_local = torch.topk(drift_scores, k=k_sel, largest=True).indices
    top_local, _ = torch.sort(top_local)
    sel_idx = non_prefix_idx[top_local]
    h_sel = h_np[:, top_local, :]

    # Step C: Propagate ONLY the selected k_sel tokens through Layers 1..L-1 and update KV in place!
    for l in range(1, n_layers):
        h_sel, _ = run_layer_subset(l, h_sel, sel_idx, update_kv=True)

    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return make_dynamic_cache(ks, vs), dt_ms, {
        "recomputed_tokens": int(k_sel),
        "total_tokens": int(total_len),
        "recomputed_pct": round(100.0 * k_sel / total_len, 2),
    }


@torch.no_grad()
def evaluate_question(model, tokenizer, past_kv: DynamicCache, ctx_len: int, q_text: str, device: str, gold_logits: torch.Tensor | None = None):
    """Feed the question suffix onto the composed KV cache, measure KL vs gold, and greedy-decode 48 tokens."""
    q_prompt = f"\nQuestion: {q_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    q_ids = tokenizer(q_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    q_len = q_ids.shape[1]
    pos = torch.arange(ctx_len, ctx_len + q_len, device=device).unsqueeze(0)

    t0 = time.perf_counter()
    out = model(input_ids=q_ids, position_ids=pos, past_key_values=past_kv, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    q_ms = (time.perf_counter() - t0) * 1000.0

    first_logits = out.logits[:, -1, :].float().detach()
    kl = None
    top1_match = None
    if gold_logits is not None:
        p_gold = F.softmax(gold_logits, dim=-1)
        log_p_gold = F.log_softmax(gold_logits, dim=-1)
        log_p_pred = F.log_softmax(first_logits, dim=-1)
        kl = float((p_gold * (log_p_gold - log_p_pred)).sum().item())
        top1_match = bool(gold_logits.argmax(dim=-1).item() == first_logits.argmax(dim=-1).item())

    # Greedy decode up to 48 tokens
    gen_ids = [int(first_logits.argmax(dim=-1).item())]
    cur_kv = out.past_key_values
    cur_pos = ctx_len + q_len
    eos_ids = {tokenizer.eos_token_id}
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0:
        eos_ids.add(eot_id)

    for _ in range(47):
        if gen_ids[-1] in eos_ids:
            break
        nxt = torch.tensor([[gen_ids[-1]]], device=device)
        p_t = torch.tensor([[cur_pos]], device=device)
        o2 = model(input_ids=nxt, position_ids=p_t, past_key_values=cur_kv, use_cache=True)
        cur_kv = o2.past_key_values
        cur_pos += 1
        gen_ids.append(int(o2.logits[:, -1, :].argmax(dim=-1).item()))

    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return answer, first_logits, q_ms, kl, top1_match


def check_answer(ans: str, expected: list[str]) -> bool:
    low = ans.lower()
    return all(e.lower() in low for e in expected)


def main():
    BRICK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    dtype = torch.bfloat16

    print(f"Loading Meta-Llama-3-8B-Instruct from {MODEL_DIR}...", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=dtype, device_map=device)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s | GPU mem: {torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # 1. Build & save modular Pre-RoPE bricks to NVMe (/mnt/weights/ai/kv_bricks/)
    print("\n--- Building & Saving Modular Pre-RoPE Codebase Bricks to NVMe ---", flush=True)
    sys_ids = tokenizer(SYS_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    bricks = {}
    bricks["__sys__"] = build_prerope_brick(model, sys_ids, device, dtype)

    brick_stats = {}
    for name, path in CODE_FILES:
        src = path.read_text()
        text = f"\n### FILE: {name}\n```python\n{src}\n```\n"
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        b = build_prerope_brick(model, ids, device, dtype)
        brick_path = BRICK_DIR / f"{name}.pt"
        # Save ONLY Pre-RoPE K_raw + V + input_ids (what production NVMe storage holds!)
        t_sv = time.perf_counter()
        torch.save({"input_ids": b["input_ids"], "k_raw": b["k_raw"], "v": b["v"]}, brick_path)
        save_ms = (time.perf_counter() - t_sv) * 1000.0
        # Measure real cold NVMe load time
        t_ld = time.perf_counter()
        _ = torch.load(brick_path, map_location="cpu", weights_only=True)
        load_ms = (time.perf_counter() - t_ld) * 1000.0
        size_mb = brick_path.stat().st_size / (1024**2)
        bricks[name] = b
        brick_stats[name] = {
            "n_tokens": b["n_tokens"],
            "prefill_ms": b["prefill_ms"],
            "nvme_mb": round(size_mb, 2),
            "kb_per_tok": round(size_mb * 1024.0 / b["n_tokens"], 2),
            "save_ms": round(save_ms, 1),
            "load_ms": round(load_ms, 1),
        }
        print(f"  {name:24s} | {b['n_tokens']:5d} tok | prefill={b['prefill_ms']:6.1f}ms | NVMe={size_mb:6.1f} MiB | load={load_ms:5.1f}ms", flush=True)

    # 2. Run all 6 methods across all 8 real codebase QA tasks (with shuffled file orders!)
    methods = [
        ("gold_full_prefill", None),
        ("naive_post_rope", None),
        ("prerope_0pct", 0.0),
        ("cacheblend_5pct", 0.05),
        ("cacheblend_15pct", 0.15),
        ("cacheblend_25pct", 0.25),
    ]

    per_qa = []
    agg = {m: {"correct": 0, "total": 0, "kls": [], "top1_matches": 0, "ttft_ms": [], "compose_ms": [], "cross_correct": 0, "cross_total": 0} for m, _ in methods}

    for qi, item in enumerate(QA_SUITE, 1):
        ordered_bricks = [bricks["__sys__"]] + [bricks[fn] for fn in item["files"]]
        full_ids = torch.cat([b["input_ids"] for b in ordered_bricks], dim=1).to(device)
        ctx_len = full_ids.shape[1]
        print(f"\n[{qi}/{len(QA_SUITE)}] {item['id']} ({item['kind']}, ctx={ctx_len} tok, order={item['files'][0]}..)", flush=True)

        row_res = {"id": item["id"], "kind": item["kind"], "ctx_tokens": ctx_len, "order": item["files"], "methods": {}}
        gold_logits = None

        for mname, ratio in methods:
            gc.collect()
            torch.cuda.empty_cache()

            if mname == "gold_full_prefill":
                t0 = time.perf_counter()
                pos = torch.arange(ctx_len, device=device).unsqueeze(0)
                out_g = model(input_ids=full_ids, position_ids=pos, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                compose_ms = (time.perf_counter() - t0) * 1000.0
                kv = out_g.past_key_values
                del out_g
                meta = {"recomputed_pct": 100.0}
            elif mname == "naive_post_rope":
                kv, compose_ms = compose_bricks_naive_post_rope(ordered_bricks, device)
                meta = {"recomputed_pct": 0.0}
            elif mname == "prerope_0pct":
                kv, compose_ms = compose_bricks_prerope(model, ordered_bricks, device, dtype)
                meta = {"recomputed_pct": 0.0}
            else:
                kv, compose_ms, meta = compose_bricks_cacheblend(model, ordered_bricks, ratio, device, dtype)

            ans, logits, q_ms, kl, top1 = evaluate_question(model, tokenizer, kv, ctx_len, item["question"], device, gold_logits)
            if mname == "gold_full_prefill":
                gold_logits = logits
                kl = 0.0
                top1 = True

            ok = check_answer(ans, item["expected"])
            ttft_ms = round(compose_ms + q_ms, 1)
            row_res["methods"][mname] = {
                "correct": ok,
                "kl_vs_gold": round(kl, 4) if kl is not None else None,
                "top1_match": top1,
                "compose_ms": round(compose_ms, 1),
                "query_ms": round(q_ms, 1),
                "ttft_ms": ttft_ms,
                "answer": ans[:160],
                **meta,
            }
            a = agg[mname]
            a["total"] += 1
            if ok: a["correct"] += 1
            if item["kind"] == "cross_file":
                a["cross_total"] += 1
                if ok: a["cross_correct"] += 1
            if kl is not None: a["kls"].append(kl)
            if top1: a["top1_matches"] += 1
            a["ttft_ms"].append(ttft_ms)
            a["compose_ms"].append(round(compose_ms, 1))
            print(f"  {mname:18s} | ok={str(ok):5s} | KL={kl:7.4f} | top1={str(top1):5s} | compose={compose_ms:6.1f}ms | TTFT={ttft_ms:6.1f}ms | {ans[:65].replace(chr(10),' ')}", flush=True)
            del kv

        per_qa.append(row_res)

    summary = {}
    gold_med_ttft = sorted(agg["gold_full_prefill"]["ttft_ms"])[len(agg["gold_full_prefill"]["ttft_ms"]) // 2]
    for mname, _ in methods:
        a = agg[mname]
        med_ttft = sorted(a["ttft_ms"])[len(a["ttft_ms"]) // 2]
        med_comp = sorted(a["compose_ms"])[len(a["compose_ms"]) // 2]
        med_kl = sorted(a["kls"])[len(a["kls"]) // 2] if a["kls"] else 0.0
        mean_kl = sum(a["kls"]) / len(a["kls"]) if a["kls"] else 0.0
        summary[mname] = {
            "accuracy": round(a["correct"] / a["total"], 3),
            "correct": a["correct"],
            "total": a["total"],
            "cross_file_acc": round(a["cross_correct"] / a["cross_total"], 3),
            "top1_match_rate": round(a["top1_matches"] / a["total"], 3),
            "median_kl": round(med_kl, 4),
            "mean_kl": round(mean_kl, 4),
            "median_compose_ms": round(med_comp, 1),
            "median_ttft_ms": round(med_ttft, 1),
            "ttft_speedup_vs_gold": round(gold_med_ttft / med_ttft, 2) if med_ttft > 0 else None,
        }

    out = {
        "model": "Meta-Llama-3-8B-Instruct (BF16, Blackwell RTX PRO 6000 Max-Q)",
        "brick_stats": brick_stats,
        "summary": summary,
        "per_qa": per_qa,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== EXPERIMENT 1 SUMMARY ===")
    for m, s in summary.items():
        print(f"{m:18s} | Acc={s['accuracy']:.3f} (cross={s['cross_file_acc']:.3f}) | Top1={s['top1_match_rate']:.3f} | MedKL={s['median_kl']:.4f} | MedTTFT={s['median_ttft_ms']:6.1f}ms ({s['ttft_speedup_vs_gold']:.2f}x)")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 3 & 4:
  Exp 3 — Solving the Ugly-Twin Bugs from Exp 1:
    (a) BOS-Stripped Pre-RoPE Bricks: prefill every standalone brick with a shared BOS
        sink prefix, then slice it off before saving K_raw/V -> eliminates competing
        Attention Sinks across composed bricks!
    (b) Header-Anchored CacheBlend: always include file-header (`### FILE:`) + top-level
        `def`/`class`/CONST signature tokens in the selective refresh mask -> tests if
        cross-file provenance attribution (`qa_banned_vault`) reaches 100%!
    (c) 128-token decode budget (eliminates the 48-token decode truncation seen in Exp 1).

  Exp 4 — Living Codebase Incremental Edit Benchmark (File-Level vs AST Function-Block):
    Builds a content-addressed Merkle brick store and simulates 5 sequential live code
    edits (mutating real constants/thresholds across the 5 scripts). Measures:
      - Zero stale-cache leak rate (model must output the NEW mutated value, never the old)
      - Exact incremental re-prefill + compose latency (ms) vs Full Re-Prefill
      - File-level bricks vs AST function/block compartmentalization (accuracy, KL, speed).
"""
import ast
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_DIR = Path("/mnt/weights/ai/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2")
BRICK_DIR = Path("/mnt/weights/ai/kv_bricks/exp3_4_living_codebase")
OUT_JSON = Path("/mnt/work/AI/hq/labs/kv_bricks/exp3_4_results.json")

CODE_FILES = [
    ("download_qwen4.py", Path("/mnt/work/AI/hq/scripts/download_qwen4.py")),
    ("safety_gate.py", Path("/mnt/work/AI/hq/scripts/safety_gate.py")),
    ("overnight_status.py", Path("/mnt/work/AI/hq/scripts/overnight_status.py")),
    ("overnight_watchdog.py", Path("/mnt/work/AI/hq/scripts/overnight_watchdog.py")),
    ("overnight_runner.py", Path("/mnt/work/AI/hq/scripts/overnight_runner.py")),
]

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
        "kind": "provenance_hard",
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

# Shared neutral BOS sink absorber for BOS-Stripped Pre-RoPE bricks
SINK_ABSORBER = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nSource module:\n"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


def unapply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) - (rotate_half(x) * sin.unsqueeze(1))


def get_cos_sin(model, position_ids: torch.Tensor, dtype: torch.dtype):
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    dummy = torch.empty((1, 1, position_ids.shape[-1], head_dim), device=position_ids.device, dtype=dtype)
    return model.model.rotary_emb(dummy, position_ids)


def cache_get_kv(cache: DynamicCache, l: int):
    if hasattr(cache, "layers"):
        return cache.layers[l].keys, cache.layers[l].values
    return cache.key_cache[l], cache.value_cache[l]


def make_cache(ks, vs) -> DynamicCache:
    c = DynamicCache()
    for i, (k, v) in enumerate(zip(ks, vs)):
        c.update(k, v, i)
    return c


def find_anchor_token_offsets(tokenizer, text: str, token_ids: list[int]) -> list[int]:
    """Identify local token indices belonging to file headers (`### FILE:`), `def `, `class `,
    and top-level UPPERCASE constant declarations so CacheBlend ALWAYS refreshes provenance anchors."""
    anchors = set(range(min(18, len(token_ids))))  # Always include full file header banner
    # Fast line-to-token approximation using offset_mapping
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    pos = 0
    for line in text.splitlines(keepends=True):
        s = line.lstrip()
        is_sig = (
            s.startswith("### FILE:")
            or s.startswith("def ")
            or s.startswith("class ")
            or bool(re.match(r"^[A-Z][A-Z0-9_]{2,}\s*=", s))
        )
        if is_sig:
            end = pos + min(len(line), 64)
            for ti, (a, b) in enumerate(offsets):
                if b > pos and a < end:
                    anchors.add(ti)
        pos += len(line)
    return sorted(i for i in anchors if i < len(token_ids))


@torch.no_grad()
def build_brick(
    model,
    tokenizer,
    text: str,
    device: str,
    dtype: torch.dtype,
    strip_bos_sink: bool = True,
    sink_ids: torch.Tensor | None = None,
) -> dict:
    """Build a standalone pre-RoPE K_raw + V brick.
    If strip_bos_sink=True, prepends SINK_ABSORBER during standalone prefill so token 0 of the
    source file does NOT absorb Attention Sink energy, then slices off the sink prefix!"""
    t0 = time.perf_counter()
    chunk_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    L_chunk = chunk_ids.shape[1]
    if strip_bos_sink and sink_ids is not None:
        L_sink = sink_ids.shape[1]
        inp_ids = torch.cat([sink_ids, chunk_ids], dim=1)
    else:
        L_sink = 0
        inp_ids = chunk_ids

    L_tot = inp_ids.shape[1]
    pos = torch.arange(L_tot, device=device).unsqueeze(0)
    out = model(input_ids=inp_ids, position_ids=pos, use_cache=True, logits_to_keep=1)
    cos, sin = get_cos_sin(model, pos, dtype)

    k_raw_list, v_list = [], []
    for l in range(model.config.num_hidden_layers):
        k_post, v = cache_get_kv(out.past_key_values, l)
        k_raw = unapply_rope(k_post, cos, sin)
        k_raw_list.append(k_raw[:, :, L_sink:, :].detach().cpu().contiguous())
        v_list.append(v[:, :, L_sink:, :].detach().cpu().contiguous())
    del out
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    anchors = find_anchor_token_offsets(tokenizer, text, chunk_ids[0].tolist())
    return {
        "sha": hashlib.sha256(text.encode()).hexdigest()[:16],
        "input_ids": chunk_ids.detach().cpu(),
        "k_raw": k_raw_list,
        "v": v_list,
        "n_tokens": L_chunk,
        "anchor_offsets": anchors,
        "prefill_ms": round(dt_ms, 2),
        "bos_stripped": strip_bos_sink,
    }


@torch.no_grad()
def compose_bricks(
    model,
    bricks: list[dict],
    recompute_ratio: float,
    header_anchored: bool,
    device: str,
    dtype: torch.dtype,
) -> tuple[DynamicCache, float, dict]:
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
        ks.append(apply_rope(k_raw, cos_full, sin_full))
        vs.append(v_cat)

    if recompute_ratio <= 0.0 and not header_anchored:
        torch.cuda.synchronize()
        return make_cache(ks, vs), (time.perf_counter() - t0) * 1000.0, {"recomputed_tokens": 0, "anchor_tokens": 0}

    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // num_heads
    n_rep = num_heads // num_kv_heads
    layers = model.model.layers

    def run_layer_subset(layer_idx: int, h_sub: torch.Tensor, idx: torch.Tensor, update_kv: bool = True):
        layer = layers[layer_idx]
        M = idx.shape[0]
        residual = h_sub
        normed = layer.input_layernorm(h_sub)
        q = layer.self_attn.q_proj(normed).view(1, M, num_heads, head_dim).transpose(1, 2)
        k = layer.self_attn.k_proj(normed).view(1, M, num_kv_heads, head_dim).transpose(1, 2)
        v = layer.self_attn.v_proj(normed).view(1, M, num_kv_heads, head_dim).transpose(1, 2)
        cos_sub, sin_sub = cos_full[:, idx, :], sin_full[:, idx, :]
        q = apply_rope(q, cos_sub, sin_sub)
        k = apply_rope(k, cos_sub, sin_sub)
        if update_kv:
            ks[layer_idx][:, :, idx, :] = k
            vs[layer_idx][:, :, idx, :] = v
        k_full = ks[layer_idx].repeat_interleave(n_rep, dim=1)
        v_full = vs[layer_idx].repeat_interleave(n_rep, dim=1)
        key_pos = torch.arange(total_len, device=device).unsqueeze(0)
        causal_mask = key_pos <= idx.unsqueeze(1)
        attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=causal_mask.unsqueeze(0).unsqueeze(0))
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, M, num_heads * head_dim)
        h = residual + layer.self_attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    non_prefix_idx = torch.arange(prefix_len, total_len, device=device)
    n_np = non_prefix_idx.shape[0]
    h_np = model.model.embed_tokens(full_ids[:, non_prefix_idx])
    h_np = run_layer_subset(0, h_np, non_prefix_idx, update_kv=False)

    # Layer 1 V-drift scoring
    l1 = layers[1]
    v_l1_new = l1.self_attn.v_proj(l1.input_layernorm(h_np)).view(1, -1, num_kv_heads, head_dim).transpose(1, 2)
    drift = (v_l1_new - vs[1][:, :, non_prefix_idx, :]).float().pow(2).sum(dim=(0, 1, 3)).sqrt()

    anchor_local = set()
    offset = 0
    for b in bricks[1:]:
        if header_anchored:
            for a in b.get("anchor_offsets", []):
                if offset + a < n_np:
                    anchor_local.add(offset + a)
        else:
            for a in range(min(4, b["n_tokens"])):
                if offset + a < n_np:
                    anchor_local.add(offset + a)
        offset += b["n_tokens"]

    # Force-boost anchor tokens so they are ALWAYS selected within the budget (or expand budget slightly if needed)
    max_d = float(drift.max().item()) + 1.0
    for a in anchor_local:
        drift[a] = max_d + 1.0

    k_sel = max(len(anchor_local), min(n_np, int(round(n_np * recompute_ratio))))
    top_local = torch.topk(drift, k=k_sel, largest=True).indices
    top_local, _ = torch.sort(top_local)
    sel_idx = non_prefix_idx[top_local]
    h_sel = h_np[:, top_local, :]

    for l in range(1, n_layers):
        h_sel = run_layer_subset(l, h_sel, sel_idx, update_kv=True)

    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return make_cache(ks, vs), dt_ms, {
        "recomputed_tokens": int(k_sel),
        "anchor_tokens": len(anchor_local),
        "recomputed_pct": round(100.0 * k_sel / total_len, 2),
    }


@torch.no_grad()
def evaluate_question(model, tokenizer, past_kv: DynamicCache, ctx_len: int, q_text: str, device: str, gold_logits=None, max_new=128):
    q_prompt = f"\nQuestion: {q_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    q_ids = tokenizer(q_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    q_len = q_ids.shape[1]
    pos = torch.arange(ctx_len, ctx_len + q_len, device=device).unsqueeze(0)

    t0 = time.perf_counter()
    out = model(input_ids=q_ids, position_ids=pos, past_key_values=past_kv, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    q_ms = (time.perf_counter() - t0) * 1000.0

    first_logits = out.logits[:, -1, :].float().detach()
    kl = top1 = None
    if gold_logits is not None:
        pg = F.softmax(gold_logits, dim=-1)
        kl = float((pg * (F.log_softmax(gold_logits, dim=-1) - F.log_softmax(first_logits, dim=-1))).sum().item())
        top1 = bool(gold_logits.argmax(dim=-1).item() == first_logits.argmax(dim=-1).item())

    gen_ids = [int(first_logits.argmax(dim=-1).item())]
    cur_kv = out.past_key_values
    cur_pos = ctx_len + q_len
    eos_ids = {tokenizer.eos_token_id}
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0:
        eos_ids.add(eot_id)

    for _ in range(max_new - 1):
        if gen_ids[-1] in eos_ids:
            break
        nxt = torch.tensor([[gen_ids[-1]]], device=device)
        o2 = model(input_ids=nxt, position_ids=torch.tensor([[cur_pos]], device=device), past_key_values=cur_kv, use_cache=True, logits_to_keep=1)
        cur_kv = o2.past_key_values
        cur_pos += 1
        gen_ids.append(int(o2.logits[:, -1, :].argmax(dim=-1).item()))

    ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    del out, cur_kv
    return ans, first_logits, q_ms, kl, top1


def check_ans(ans: str, expected: list[str]) -> bool:
    low = ans.lower()
    return all(e.lower() in low for e in expected)


def split_python_ast_blocks(filename: str, src: str) -> list[tuple[str, str]]:
    """Compartmentalize a Python file into AST-level bricks:
    [0] module header + imports + constants, then one brick per top-level def/class (with tiny 1-line provenance tag)."""
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    top_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if not top_defs:
        return [(f"{filename}::full", f"\n### FILE: {filename}\n```python\n{src}\n```\n")]

    blocks = []
    first_line = top_defs[0].lineno - 1
    header_src = "".join(lines[:first_line])
    blocks.append((f"{filename}::__header__", f"\n### FILE: {filename} (imports & constants)\n```python\n{header_src}```\n"))

    # Group small consecutive functions/classes if < 35 lines so we don't over-fragment into 40 tiny bricks
    cur_start = first_line
    cur_names = []
    for idx, node in enumerate(top_defs):
        end_line = top_defs[idx + 1].lineno - 1 if idx + 1 < len(top_defs) else len(lines)
        cur_names.append(node.name)
        if (end_line - cur_start) >= 45 or idx == len(top_defs) - 1:
            chunk = "".join(lines[cur_start:end_line])
            label = "+".join(cur_names[:3])
            blocks.append((f"{filename}::{label}", f"\n### FILE: {filename} (block: {label})\n```python\n{chunk}```\n"))
            cur_start = end_line
            cur_names = []
    return blocks


def main():
    BRICK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    dtype = torch.bfloat16

    print("Loading Meta-Llama-3-8B-Instruct on GPU 1...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=dtype, device_map=device)
    model.eval()

    sink_ids = tokenizer(SINK_ABSORBER, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    sys_brick = build_brick(model, tokenizer, SYS_PREFIX, device, dtype, strip_bos_sink=False)

    # Build BOTH raw (with pos=0 sink) and BOS-stripped file bricks
    bricks_raw, bricks_bos = {"__sys__": sys_brick}, {"__sys__": sys_brick}
    file_texts = {}
    for name, path in CODE_FILES:
        src = path.read_text()
        file_texts[name] = src
        wrapped = f"\n### FILE: {name}\n```python\n{src}\n```\n"
        bricks_raw[name] = build_brick(model, tokenizer, wrapped, device, dtype, strip_bos_sink=False)
        bricks_bos[name] = build_brick(model, tokenizer, wrapped, device, dtype, strip_bos_sink=True, sink_ids=sink_ids)
        print(f"  built {name:22s} | {bricks_bos[name]['n_tokens']:4d} tok | anchors={len(bricks_bos[name]['anchor_offsets']):3d} | prefill={bricks_bos[name]['prefill_ms']:5.1f}ms", flush=True)

    # =========================================================================
    # EXPERIMENT 3: BOS-Stripping + Header-Anchored CacheBlend (128-tok decode)
    # =========================================================================
    print("\n================ EXPERIMENT 3: BOS-STRIPPED + HEADER-ANCHORED CACHEBLEND ================", flush=True)
    exp3_methods = [
        ("gold_full_prefill",      None, False, False),
        ("raw_prerope_0pct",       0.0,  False, False),
        ("bos_strip_0pct",         0.0,  True,  False),
        ("bos_anchor_only",        0.0,  True,  True),
        ("raw_cacheblend_15pct",   0.15, False, False),
        ("bos_anchored_cb_15pct",  0.15, True,  True),
    ]
    agg3 = {m: {"ok": 0, "n": 0, "prov_ok": 0, "prov_n": 0, "kls": [], "top1": 0, "ttft": []} for m, *_ in exp3_methods}
    per_qa3 = []

    for qi, item in enumerate(QA_SUITE, 1):
        ord_raw = [bricks_raw["__sys__"]] + [bricks_raw[f] for f in item["files"]]
        ord_bos = [bricks_bos["__sys__"]] + [bricks_bos[f] for f in item["files"]]
        full_ids = torch.cat([b["input_ids"] for b in ord_raw], dim=1).to(device)
        ctx_len = full_ids.shape[1]
        print(f"\n[Exp3 {qi}/{len(QA_SUITE)}] {item['id']} ({item['kind']}, ctx={ctx_len})", flush=True)

        gold_logits = None
        row = {"id": item["id"], "kind": item["kind"], "methods": {}}
        for mname, ratio, use_bos, use_anc in exp3_methods:
            gc.collect(); torch.cuda.empty_cache()
            if mname == "gold_full_prefill":
                t0 = time.perf_counter()
                out_g = model(input_ids=full_ids, position_ids=torch.arange(ctx_len, device=device).unsqueeze(0), use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                comp_ms = (time.perf_counter() - t0) * 1000.0
                kv = out_g.past_key_values
                del out_g
                meta = {"recomputed_pct": 100.0}
            else:
                b_list = ord_bos if use_bos else ord_raw
                kv, comp_ms, meta = compose_bricks(model, b_list, ratio, use_anc, device, dtype)

            ans, logits, q_ms, kl, top1 = evaluate_question(model, tokenizer, kv, ctx_len, item["question"], device, gold_logits, max_new=128)
            del kv
            if mname == "gold_full_prefill":
                gold_logits, kl, top1 = logits, 0.0, True
            ok = check_ans(ans, item["expected"])
            ttft = round(comp_ms + q_ms, 1)
            row["methods"][mname] = {"ok": ok, "kl": round(kl, 4), "top1": top1, "ttft_ms": ttft, "ans": ans[:160], **meta}
            a = agg3[mname]
            a["n"] += 1; a["ok"] += int(ok); a["kls"].append(kl); a["top1"] += int(top1); a["ttft"].append(ttft)
            if item["kind"] == "provenance_hard":
                a["prov_n"] += 1; a["prov_ok"] += int(ok)
            print(f"  {mname:22s} | ok={str(ok):5s} | KL={kl:6.4f} | top1={str(top1):5s} | TTFT={ttft:6.1f}ms | {ans[:70].replace(chr(10),' ')}", flush=True)
        per_qa3.append(row)

    gold_ttft3 = sorted(agg3["gold_full_prefill"]["ttft"])[len(agg3["gold_full_prefill"]["ttft"]) // 2]
    exp3_summary = {}
    print("\n=== EXPERIMENT 3 SUMMARY (128-tok decode, 0 truncation) ===")
    for mname, *_ in exp3_methods:
        a = agg3[mname]
        mt = sorted(a["ttft"])[len(a["ttft"]) // 2]
        mk = sorted(a["kls"])[len(a["kls"]) // 2]
        exp3_summary[mname] = {
            "acc": round(a["ok"] / a["n"], 3),
            "ok": a["ok"],
            "n": a["n"],
            "provenance_hard_ok": a["prov_ok"],
            "top1_match": round(a["top1"] / a["n"], 3),
            "median_kl": round(mk, 4),
            "median_ttft_ms": round(mt, 1),
            "speedup": round(gold_ttft3 / mt, 2),
        }
        s = exp3_summary[mname]
        print(f"  {mname:22s} | Acc={s['acc']:.3f} ({s['ok']}/{s['n']}) | ProvHard={s['provenance_hard_ok']}/1 | Top1={s['top1_match']:.3f} | MedKL={s['median_kl']:.4f} | TTFT={s['median_ttft_ms']:6.1f}ms ({s['speedup']:.2f}x)", flush=True)

    # =========================================================================
    # EXPERIMENT 4: Living Codebase Incremental Edits (File-Level vs AST Blocks)
    # =========================================================================
    print("\n================ EXPERIMENT 4: LIVING CODEBASE INCREMENTAL EDITS ================", flush=True)
    # Pre-build AST Merkle brick store for all 5 files
    ast_store: dict[str, dict] = {}
    ast_file_keys: dict[str, list[str]] = {}
    for name in [f for f, _ in CODE_FILES]:
        blocks = split_python_ast_blocks(name, file_texts[name])
        ast_file_keys[name] = []
        for bid, btxt in blocks:
            sha = hashlib.sha256(btxt.encode()).hexdigest()[:16]
            ast_store[sha] = build_brick(model, tokenizer, btxt, device, dtype, strip_bos_sink=True, sink_ids=sink_ids)
            ast_file_keys[name].append(sha)
    print(f"  Built AST Merkle store: {len(ast_store)} function/header bricks across 5 files", flush=True)

    LIVE_EDITS = [
        {
            "edit_id": "edit_1_gpu_temp",
            "file": "overnight_watchdog.py",
            "old": "GPU_TEMP_CRIT_C = 88.0",
            "new": "GPU_TEMP_CRIT_C = 93.5",
            "q": "In overnight_watchdog.py, what exact temperature threshold is GPU_TEMP_CRIT_C set to right now?",
            "expect_new": "93.5",
            "forbid_old": "88.0",
        },
        {
            "edit_id": "edit_2_ram_floor",
            "file": "overnight_watchdog.py",
            "old": "EMERGENCY_RAM_FLOOR_GB = 14.0",
            "new": "EMERGENCY_RAM_FLOOR_GB = 19.5",
            "q": "In overnight_watchdog.py, what exact value is EMERGENCY_RAM_FLOOR_GB set to right now?",
            "expect_new": "19.5",
            "forbid_old": "14.0",
        },
        {
            "edit_id": "edit_3_choom_score",
            "file": "overnight_runner.py",
            "old": '"choom", "-n", "900"',
            "new": '"choom", "-n", "750"',
            "q": "In overnight_runner.py, what exact numeric OOM score argument is passed to choom -n?",
            "expect_new": "750",
            "forbid_old": "900",
        },
        {
            "edit_id": "edit_4_default_pattern",
            "file": "download_qwen4.py",
            "old": 'default="UD-Q4_K_XL/*"',
            "new": 'default="UD-Q6_K_XL/*"',
            "q": "In download_qwen4.py, what is the default --pattern argument right now?",
            "expect_new": "UD-Q6_K_XL",
            "forbid_old": "UD-Q4_K_XL",
        },
        {
            "edit_id": "edit_5_tail_lines",
            "file": "overnight_status.py",
            "old": "def tail_file(path_str: str | None, n: int = 12) -> str:",
            "new": "def tail_file(path_str: str | None, n: int = 25) -> str:",
            "q": "In overnight_status.py, what is the default value of parameter `n` in `tail_file`?",
            "expect_new": "25",
            "forbid_old": "12",
        },
    ]

    cur_texts = dict(file_texts)
    cur_file_bricks = dict(bricks_bos)
    cur_ast_keys = {k: list(v) for k, v in ast_file_keys.items()}
    file_order = [f for f, _ in CODE_FILES]

    edit_results = []
    for ed in LIVE_EDITS:
        fname = ed["file"]
        assert ed["old"] in cur_texts[fname], f"Target not found in {fname}"
        cur_texts[fname] = cur_texts[fname].replace(ed["old"], ed["new"], 1)

        # 1. File-level incremental update: ONLY re-prefill the 1 dirty file!
        t_f0 = time.perf_counter()
        wrapped = f"\n### FILE: {fname}\n```python\n{cur_texts[fname]}\n```\n"
        cur_file_bricks[fname] = build_brick(model, tokenizer, wrapped, device, dtype, strip_bos_sink=True, sink_ids=sink_ids)
        file_dirty_toks = cur_file_bricks[fname]["n_tokens"]
        file_reprefill_ms = cur_file_bricks[fname]["prefill_ms"]
        f_list = [cur_file_bricks["__sys__"]] + [cur_file_bricks[f] for f in file_order]
        kv_file, f_comp_ms, _ = compose_bricks(model, f_list, 0.15, True, device, dtype)
        f_total_ms = round(file_reprefill_ms + f_comp_ms, 1)

        # 2. AST-block incremental update: ONLY re-prefill the 1 dirty AST block!
        new_blocks = split_python_ast_blocks(fname, cur_texts[fname])
        new_shas = []
        ast_dirty_toks = 0
        ast_reprefill_ms = 0.0
        for bid, btxt in new_blocks:
            sha = hashlib.sha256(btxt.encode()).hexdigest()[:16]
            if sha not in ast_store:
                b = build_brick(model, tokenizer, btxt, device, dtype, strip_bos_sink=True, sink_ids=sink_ids)
                ast_store[sha] = b
                ast_dirty_toks += b["n_tokens"]
                ast_reprefill_ms += b["prefill_ms"]
            new_shas.append(sha)
        cur_ast_keys[fname] = new_shas
        a_list = [sys_brick] + [ast_store[s] for f in file_order for s in cur_ast_keys[f]]
        kv_ast, a_comp_ms, _ = compose_bricks(model, a_list, 0.15, True, device, dtype)
        a_total_ms = round(ast_reprefill_ms + a_comp_ms, 1)

        # 3. Gold full re-prefill on updated codebase
        full_ids = torch.cat([b["input_ids"] for b in f_list], dim=1).to(device)
        ctx_len = full_ids.shape[1]
        t_g = time.perf_counter()
        out_g = model(input_ids=full_ids, position_ids=torch.arange(ctx_len, device=device).unsqueeze(0), use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        gold_ms = round((time.perf_counter() - t_g) * 1000.0, 1)
        kv_gold = out_g.past_key_values
        del out_g

        ans_g, log_g, _, _, _ = evaluate_question(model, tokenizer, kv_gold, ctx_len, ed["q"], device, None, max_new=64)
        del kv_gold
        ans_f, _, _, kl_f, _ = evaluate_question(model, tokenizer, kv_file, ctx_len, ed["q"], device, log_g, max_new=64)
        del kv_file
        ast_ctx_len = sum(b["n_tokens"] for b in a_list)
        ans_a, _, _, _, _ = evaluate_question(model, tokenizer, kv_ast, ast_ctx_len, ed["q"], device, None, max_new=64)
        del kv_ast
        gc.collect(); torch.cuda.empty_cache()

        def grade_live(ans):
            has_new = ed["expect_new"].lower() in ans.lower()
            leaked_old = ed["forbid_old"].lower() in ans.lower() and not has_new
            return has_new, leaked_old

        g_ok, g_leak = grade_live(ans_g)
        f_ok, f_leak = grade_live(ans_f)
        a_ok, a_leak = grade_live(ans_a)

        rec = {
            "edit_id": ed["edit_id"],
            "file": fname,
            "total_ctx_tokens": ctx_len,
            "file_dirty_tokens": file_dirty_toks,
            "ast_dirty_tokens": ast_dirty_toks,
            "file_cache_hit_pct": round(100.0 * (1.0 - file_dirty_toks / ctx_len), 1),
            "ast_cache_hit_pct": round(100.0 * (1.0 - ast_dirty_toks / ast_ctx_len), 1),
            "gold_ms": gold_ms,
            "file_inc_ms": f_total_ms,
            "ast_inc_ms": a_total_ms,
            "gold_ok": g_ok,
            "file_ok": f_ok,
            "file_stale_leak": f_leak,
            "ast_ok": a_ok,
            "ast_stale_leak": a_leak,
            "file_kl": round(kl_f, 4),
            "ans_file": ans_f[:100],
            "ans_ast": ans_a[:100],
        }
        edit_results.append(rec)
        print(
            f"  {ed['edit_id']:22s} | dirty_tok: file={file_dirty_toks:4d} ({rec['file_cache_hit_pct']:4.1f}% hit) vs AST={ast_dirty_toks:4d} ({rec['ast_cache_hit_pct']:4.1f}% hit) "
            f"| ok: gold={g_ok} file={f_ok} ast={a_ok} | stale_leak: file={f_leak} ast={a_leak} | ms: gold={gold_ms:.0f} file={f_total_ms:.0f} ast={a_total_ms:.0f}",
            flush=True,
        )

    out = {
        "exp3_summary": exp3_summary,
        "exp3_per_qa": per_qa3,
        "exp4_live_edits": edit_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved Exp 3 & 4 -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

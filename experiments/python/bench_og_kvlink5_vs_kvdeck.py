#!/usr/bin/env python3
"""Head-to-Head Prior-Art Benchmark: OG UCSB KVLink5 (arXiv:2502.16002, NeurIPS 2025)
vs. KVDeck (Frozen Backbone + Law #10 T0 + BPE-Valid Padding + RoPE Shift + Join-Table)
on the EXACT 3B Architecture OG KVLink5 Was Trained For (`Llama-3.2-3B-Instruct`).

Four Pre-Registered Axes + Mandatory Pre-Flight Exactness Check + Ugly-Twin Controls:
  - Pre-Flight Exactness Gate: Verifies our cached-reuse OG KVLink5 implementation
    (arXiv:2502.16002 Fig. 2 right) matches the authors' single-pass `make_segment_mask`
    within KL < 1e-3 in BF16 on live `Shiyu-Lab/Llama3B-KVLink5` (ZERO strawman!).
  - Axis 1 (In-Distribution <= 4k, M=5 — OG KVLink5 Home Turf):
      * 1A: Real HotpotQA validation (N=30, 5 docs = 2 gold + 3 distractors, OG KVLink5 exact template & best_subspan_em)
      * 1B: 5-module Workspace Code NIAH + 2-hop Arithmetic (N=15, zero canary leak)
  - Axis 2 (Mid-Bus Edit Cascade — Edit Doc #2 of M=5 and M=20):
      * Measures exact cascaded link tokens (`5*(M-1)` vs `0`), relink ms, 0% stale leak,
        cross-doc accuracy, plus Stale-Link Ugly-Twin control.
  - Axis 3 (Long-Context & Slot-Count Scaling):
      * 3A: 8k / 16k / 32k tokens at fixed M=8 docs (isolating 4k SFT truncation cliff)
      * 3B: M=12 / 24 / 44 docs at ~8k tokens (testing M>10 QA ceiling & M>40 untrained slots)
      * Plus programmatic verification of M=49 special-token collision (128254/128255) & M=50 vocab_size crash!
  - Axis 4 (General Capability Retention — Real `openai/gsm8k` 8-shot CoT, N=50):
      * Exact paired McNemar's test comparing frozen `Llama-3.2-3B-Instruct` (KVDeck backbone, 0.0 pt drift)
        against full-SFT `Shiyu-Lab/Llama3B-KVLink5`.

Zero hardcoded host paths; saves incremental JSON receipt after every completed axis.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import string
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# Ensure KVLink/KVDeck repo is importable
KVLINK_REPO = Path(os.environ.get("KVLINK_REPO", str(Path(__file__).resolve().parents[2])))
if str(KVLINK_REPO) not in sys.path:
    sys.path.insert(0, str(KVLINK_REPO))

from kvlink.arch.rope_standard import StandardRoPEAdapter
from kvlink.bpe_seam import BpeValidPagePadder
from kvlink.join_table import build_balanced_brick0, build_rich_join_table

# ---------------------------------------------------------------------------
# Exact OG UCSB KVLink5 Constants (Primary Source: UCSB-NLP-Chang/KVLink)
# ---------------------------------------------------------------------------
OG_PAD_TOKEN_ID = 128004
OG_EOS_TOKEN_IDS = {128001, 128008, 128009}
OG_SPECIAL_TOKEN_START = 128011  # <|reserved_special_token_3|>
OG_NUM_LINKS = 5
OG_MEM_START_ID = 128254         # <|reserved_special_token_246|>
OG_MEM_END_ID = 128255           # <|reserved_special_token_247|>
OG_VOCAB_SIZE = 128256

SYSTEM_OG_KVLINK5 = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "You are a intelligent AI assistant. Please answer questions based on the user's instruction. "
    "Below are some reference documents that may help you in answering the user's question."
    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
)
ASSISTANT_HDR = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def sync_cuda(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def build_dynamic_cache(kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv_pairs):
        cache.update(k.clone(), v.clone(), li)
    return cache


def extract_kv_pairs(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past_key_values, "layers"):
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    if hasattr(past_key_values, "key_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    return [(k, v) for (k, v) in past_key_values]


@torch.no_grad()
def forward_full_kv(
    model: Any,
    input_ids: list[int],
    device: str,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, float]:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    sync_cuda(device)
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    sync_cuda(device)
    ms = (time.perf_counter() - t0) * 1000.0
    kv = [(k.detach(), v.detach()) for k, v in extract_kv_pairs(out.past_key_values)]
    return kv, out.logits[0, -1, :].detach().float(), ms


@torch.no_grad()
def forward_from_prefix(
    model: Any,
    prefix_kv: list[tuple[torch.Tensor, torch.Tensor]],
    suffix_ids: list[int],
    start_pos: int,
    device: str,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, float]:
    n_pref = int(prefix_kv[0][0].shape[2])
    n_suf = len(suffix_ids)
    ids = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    pos = torch.arange(start_pos, start_pos + n_suf, dtype=torch.long, device=device).unsqueeze(0)
    cpos = torch.arange(n_pref, n_pref + n_suf, dtype=torch.long, device=device)
    cache = build_dynamic_cache(prefix_kv)
    sync_cuda(device)
    t0 = time.perf_counter()
    out = model(input_ids=ids, past_key_values=cache, position_ids=pos, cache_position=cpos, use_cache=True)
    sync_cuda(device)
    ms = (time.perf_counter() - t0) * 1000.0
    kv = [(k.detach(), v.detach()) for k, v in extract_kv_pairs(out.past_key_values)]
    return kv, out.logits[0, -1, :].detach().float(), ms


def slice_kv(kv: list[tuple[torch.Tensor, torch.Tensor]], start: int, end: Optional[int] = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(k[:, :, start:end, :].contiguous(), v[:, :, start:end, :].contiguous()) for k, v in kv]


def relocate_and_concat_kv(
    adapter: StandardRoPEAdapter,
    segments: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], int]],
    device: str,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float]:
    """Relocate each segment's K by `delta_pos` via StandardRoPEAdapter and concat along seq dim."""
    sync_cuda(device)
    t0 = time.perf_counter()
    n_layers = len(segments[0][0])
    out_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li in range(n_layers):
        ks, vs = [], []
        for kv, delta in segments:
            k_t, v_t = kv[li]
            if delta != 0:
                k_t = adapter.relocate_key_tensor(k_t, delta_pos=delta, layer_idx=li)
            ks.append(k_t)
            vs.append(v_t)
        out_layers.append((torch.cat(ks, dim=2).contiguous(), torch.cat(vs, dim=2).contiguous()))
    sync_cuda(device)
    ms = (time.perf_counter() - t0) * 1000.0
    return out_layers, ms


def kl_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    p = p_log.exp()
    return float(torch.sum(p * (p_log - q_log)).item())


@torch.no_grad()
def greedy_decode_from_state(
    model: Any,
    tokenizer: Any,
    first_logits: torch.Tensor,
    past_kv: list[tuple[torch.Tensor, torch.Tensor]],
    next_logical_pos: int,
    device: str,
    max_new_tokens: int = 200,
) -> tuple[str, int, bool]:
    """Greedy decode from already-computed prefill logits + DynamicCache."""
    cache = build_dynamic_cache(past_kv)
    n_phys = int(past_kv[0][0].shape[2])
    cur_pos = int(next_logical_pos)
    tok = int(torch.argmax(first_logits).item())
    gen: list[int] = []
    cutoff = False
    for step in range(max_new_tokens):
        if tok in OG_EOS_TOKEN_IDS:
            break
        gen.append(tok)
        if step == max_new_tokens - 1:
            cutoff = True
            break
        inp = torch.tensor([[tok]], dtype=torch.long, device=device)
        pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        cpos = torch.tensor([n_phys], dtype=torch.long, device=device)
        out = model(input_ids=inp, past_key_values=cache, position_ids=pos, cache_position=cpos, use_cache=True)
        cache = out.past_key_values
        n_phys += 1
        cur_pos += 1
        tok = int(torch.argmax(out.logits[0, -1, :]).item())
    text = tokenizer.decode(gen, skip_special_tokens=True).strip()
    return text, len(gen), cutoff


# ---------------------------------------------------------------------------
# Exact OG UCSB KVLink5 Single-Pass & Cached-Reuse Implementations
# ---------------------------------------------------------------------------
def og_link_ids_for_slot(slot_idx: int, num_links: int = OG_NUM_LINKS) -> list[int]:
    return [OG_SPECIAL_TOKEN_START + slot_idx * num_links + k for k in range(num_links)]


@torch.no_grad()
def og_kvlink5_single_pass(
    model: Any,
    sys_ids: list[int],
    doc_id_lists: list[list[int]],
    tail_ids: list[int],
    device: str,
    num_links: int = OG_NUM_LINKS,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Reference authors' single-pass `make_segment_mask` (for Pre-Flight KL < 1e-3 verification)."""
    seq_ids: list[int] = list(sys_ids) + [OG_MEM_START_ID]
    seg_ids: list[int] = [0] * len(seq_ids)
    for m, d_ids in enumerate(doc_id_lists):
        seq_ids.extend(d_ids)
        seg_ids.extend([m + 1] * len(d_ids))
        l_ids = og_link_ids_for_slot(m, num_links)
        seq_ids.extend(l_ids)
        seg_ids.extend([0] * len(l_ids))
    tail_full = [OG_MEM_END_ID] + list(tail_ids)
    seq_ids.extend(tail_full)
    seg_ids.extend([0] * len(tail_full))

    L = len(seq_ids)
    seg_t = torch.tensor(seg_ids, device=device)
    idx = torch.arange(L, device=device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    allowed = causal & ((seg_t.unsqueeze(1) == seg_t.unsqueeze(0)) | (seg_t.unsqueeze(1) == 0))
    dtype = next(model.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    mask = torch.where(allowed, torch.zeros(1, dtype=dtype, device=device), torch.full((1,), neg_inf, dtype=dtype, device=device))
    mask_4d = mask.unsqueeze(0).unsqueeze(0)

    inp = torch.tensor([seq_ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, attention_mask=mask_4d, use_cache=True)
    kv = [(k.detach(), v.detach()) for k, v in extract_kv_pairs(out.past_key_values)]
    return out.logits[0, -1, :].detach().float(), kv, L


@torch.no_grad()
def og_kvlink5_cached_reuse_prefill(
    model: Any,
    adapter: StandardRoPEAdapter,
    kv_sys: list[tuple[torch.Tensor, torch.Tensor]],
    doc_kvs: list[list[tuple[torch.Tensor, torch.Tensor]]],
    tail_ids: list[int],
    device: str,
    num_links: int = OG_NUM_LINKS,
    cached_prefix_links: Optional[tuple[list[tuple[torch.Tensor, torch.Tensor]], int, list[int]]] = None,
) -> dict[str, Any]:
    """Faithful OG UCSB KVLink5 cached-reuse (arXiv:2502.16002 Fig. 2 Right).

    Concatenates `[KV_sys, R(pos_0)KV_doc_0, ..., R(pos_{M-1})KV_doc_{M-1}]` physically first,
    then runs 1 batched forward pass over all online link tokens + `[mem_end] + tail_ids` with
    logical interleaved `position_ids` and exact staggered 4D attention mask.
    """
    L_sys = int(kv_sys[0][0].shape[2])
    doc_lens = [int(dkv[0][0].shape[2]) for dkv in doc_kvs]
    M = len(doc_kvs)

    # Compute exact logical global positions
    cur = L_sys
    doc_starts: list[int] = []
    link_starts: list[int] = []
    for m in range(M):
        doc_starts.append(cur)
        cur += doc_lens[m]
        link_starts.append(cur)
        cur += num_links
    tail_start = cur

    # Relocate each precomputed doc KV to its global logical position
    segs = [(kv_sys, 0)] + [(doc_kvs[m], doc_starts[m]) for m in range(M)]
    phys_kv, setup_ms = relocate_and_concat_kv(adapter, segs, device)

    # Physical offset spans inside `phys_kv`:
    # sys: [0, L_sys)
    # doc_m: [doc_phys_starts[m], doc_phys_starts[m] + doc_lens[m])
    doc_phys_starts: list[int] = []
    pcur = L_sys
    for m in range(M):
        doc_phys_starts.append(pcur)
        pcur += doc_lens[m]
    n_cached = pcur  # L_sys + sum(doc_lens)

    # Optional: allow Axis 2 Edit Cascade to preserve cached link_0..link_{keep_m-1}
    # (or Ugly-Twin stale links!)
    online_ids: list[int] = []
    online_pos: list[int] = []
    # Track physical spans of already-cached links if provided
    n_pre_links = 0
    keep_link_slots = 0
    if cached_prefix_links is not None:
        pre_link_kv, keep_link_slots, _ = cached_prefix_links
        if keep_link_slots > 0:
            phys_kv = [
                (torch.cat([phys_kv[li][0], pre_link_kv[li][0]], dim=2).contiguous(),
                 torch.cat([phys_kv[li][1], pre_link_kv[li][1]], dim=2).contiguous())
                for li in range(len(phys_kv))
            ]
            n_pre_links = int(pre_link_kv[0][0].shape[2])

    online_link_slots = list(range(keep_link_slots, M))
    for m in online_link_slots:
        l_ids = og_link_ids_for_slot(m, num_links)
        online_ids.extend(l_ids)
        online_pos.extend(range(link_starts[m], link_starts[m] + num_links))
    n_online_links = len(online_ids)

    tail_full = [OG_MEM_END_ID] + list(tail_ids)
    online_ids.extend(tail_full)
    online_pos.extend(range(tail_start, tail_start + len(tail_full)))

    n_online = len(online_ids)
    total_phys_before = n_cached + n_pre_links
    total_k = total_phys_before + n_online

    # Build exact 4D float attention mask `[1, 1, n_online, total_k]`
    dtype = next(model.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    allowed = torch.zeros((n_online, total_k), dtype=torch.bool, device=device)

    # Link rows: link_m sees sys, doc_0..doc_m, pre-cached links < m, online links < m, and causal prefix of link_m
    for idx_in_online, m in enumerate(online_link_slots):
        r0 = idx_in_online * num_links
        r1 = r0 + num_links
        # sys + doc_0..doc_m physically sit contiguously in [0, doc_phys_starts[m] + doc_lens[m])!
        allowed[r0:r1, : doc_phys_starts[m] + doc_lens[m]] = True
        # pre-cached links (slots 0..keep_link_slots-1)
        if n_pre_links > 0:
            allowed[r0:r1, n_cached : n_cached + n_pre_links] = True
        # earlier online links + causal within link_m
        for k_sub in range(num_links):
            row = r0 + k_sub
            allowed[row, total_phys_before : total_phys_before + row + 1] = True

    # Tail rows: see ALL cached docs, ALL pre-cached links, ALL online links, and causal prefix of tail
    t_r0 = n_online_links
    for t_sub in range(len(tail_full)):
        row = t_r0 + t_sub
        allowed[row, : total_phys_before + row + 1] = True

    mask_4d = torch.where(
        allowed,
        torch.zeros(1, dtype=dtype, device=device),
        torch.full((1,), neg_inf, dtype=dtype, device=device),
    ).unsqueeze(0).unsqueeze(0)

    inp = torch.tensor([online_ids], dtype=torch.long, device=device)
    pos = torch.tensor([online_pos], dtype=torch.long, device=device)
    cpos = torch.arange(total_phys_before, total_k, dtype=torch.long, device=device)
    cache = build_dynamic_cache(phys_kv)

    sync_cuda(device)
    t0 = time.perf_counter()
    out = model(
        input_ids=inp,
        past_key_values=cache,
        position_ids=pos,
        cache_position=cpos,
        attention_mask=mask_4d,
        use_cache=True,
    )
    sync_cuda(device)
    online_ms = (time.perf_counter() - t0) * 1000.0
    full_kv = [(k.detach(), v.detach()) for k, v in extract_kv_pairs(out.past_key_values)]
    return {
        "logits": out.logits[0, -1, :].detach().float(),
        "kv": full_kv,
        "next_logical_pos": tail_start + len(tail_full),
        "setup_ms": setup_ms,
        "online_ms": online_ms,
        "total_ttft_ms": setup_ms + online_ms,
        "online_link_tokens": n_online_links,
        "tail_tokens": len(tail_full),
        "n_cached": n_cached,
        "n_pre_links": n_pre_links,
        "link_kv_slice": (n_cached, n_cached + n_pre_links + n_online_links),
    }


# ---------------------------------------------------------------------------
# Grading Helpers (Exact OG KVLink5 `best_subspan_em` + GSM8K Numeric Match)
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = str(s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def best_subspan_em(prediction: str, ground_truths: list[str]) -> bool:
    norm_pred = normalize_answer(prediction)
    for gt in ground_truths:
        norm_gt = normalize_answer(gt)
        if norm_gt and norm_gt in norm_pred:
            return True
    return False


def grade_probe_exact(prediction: str, expected: str) -> bool:
    pred = str(prediction or "").strip()
    exp = str(expected or "").strip()
    if not exp:
        return False
    if exp.lstrip("-").isdigit():
        m_hash = re.findall(r"####\s*(-?\d+)", pred)
        if m_hash:
            return m_hash[-1] == exp
        m_eq = re.findall(r"(?:=|is|answer:?)\s*(-?\d+)\b", pred, flags=re.I)
        if m_eq:
            return m_eq[-1] == exp
        nums = re.findall(r"-?\d+", pred)
        return bool(nums) and nums[-1] == exp
    return exp.lower() in pred.lower()


def extract_gsm8k_number(text: str) -> Optional[str]:
    s = str(text or "").replace(",", "")
    # 1. Explicit #### marker (take last occurrence)
    m_hash = re.findall(r"####\s*\$?\s*(-?\d+(?:\.\d+)?)", s)
    if m_hash:
        val = m_hash[-1]
    else:
        # 2. Final answer phrase or last number in output (standard lm-eval flexible-extract)
        m_final = re.findall(
            r"(?:final answer is|the answer is|answer:|makes|total is|left is)\s*\$?\s*(-?\d+(?:\.\d+)?)",
            s,
            flags=re.I,
        )
        if m_final:
            val = m_final[-1]
        else:
            nums = re.findall(r"-?\d+(?:\.\d+)?", s)
            if not nums:
                return None
            val = nums[-1]
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except Exception:
        return val


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test at p=0.5
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


# ---------------------------------------------------------------------------
# Synthetic Code Workspace Generators (Zero Canary Leak in T0 / Join-Table)
# ---------------------------------------------------------------------------
def build_workspace_modules(
    n_modules: int,
    target_total_tokens: int,
    tokenizer: Any,
    *,
    permute: bool = True,
) -> tuple[list[tuple[str, str]], list[dict[str, Any]], list[tuple[str, str, str, str, str, int]]]:
    sample_line = "    _REG_00_0042 = ('slot_00_0042', 1042, 'active', 0.43)\n"
    toks_per_line = max(1.0, float(len(tokenizer(sample_line, add_special_tokens=False)["input_ids"])))
    t0_est = 620.0
    per_mod_target = max(140.0, (float(target_total_tokens) - t0_est) / max(1, n_modules))
    lines_per_mod = max(2, int((per_mod_target - 85.0) / toks_per_line))

    domains = [
        ("edge", "Gateway"), ("auth", "Verifier"), ("billing", "Meter"), ("storage", "Journal"),
        ("sched", "Queue"), ("otel", "Sink"), ("policy", "Guard"), ("runtime", "Kernel"),
        ("mesh", "Router"), ("ledger", "Vault"), ("index", "Catalog"), ("cache", "Arena"),
    ]
    specs: list[tuple[str, str, str, str, str, int]] = []
    files: list[tuple[str, str]] = []
    for mi in range(n_modules):
        dom, base_cls = domains[mi % len(domains)]
        cls_name = f"{base_cls}Mod{mi:02d}"
        fpath = f"src/{dom}/mod_{mi:02d}.py"
        str_fn = f"tag_code_{mi:02d}"
        int_fn = f"weight_val_{mi:02d}"
        str_val = f"SIG-{1000 + mi * 73}-{dom.upper()[:3]}"
        int_val = 10 + (mi * 7) % 41
        specs.append((fpath, cls_name, str_fn, str_val, int_fn, int_val))
        filler = "\n".join(
            f"    _REG_{mi:02d}_{li:04d} = ('slot_{mi:02d}_{li:04d}', {1000 + mi * 100 + li}, 'active', {0.01 * ((li % 97) + 1):.2f})"
            for li in range(lines_per_mod)
        )
        body = (
            f"### FILE: {fpath}\n"
            f'"""Service module {cls_name} for workspace benchmark."""\n\n'
            f"class {cls_name}:\n"
            f"{filler}\n\n"
            f"    def {str_fn}(self) -> str:\n"
            f"        return '{str_val}'\n\n"
            f"    def {int_fn}(self) -> int:\n"
            f"        return {int_val}\n"
        )
        files.append((fpath, body))

    if permute and n_modules >= 5:
        # Deterministic permutation shifting indices so order != creation order
        perm = [(i * 3 + 2) % n_modules for i in range(n_modules)]
        if len(set(perm)) != n_modules:
            perm = list(reversed(range(n_modules)))
    else:
        perm = list(range(n_modules))
    ordered_files = [files[i] for i in perm]
    ordered_specs = [specs[i] for i in perm]
    return ordered_files, [], ordered_specs


def build_probes_for_specs(
    ordered_specs: list[tuple[str, str, str, str, str, int]],
    n_single: int,
    n_cross: int,
    target_indices: Optional[list[int]] = None,
) -> list[dict[str, Any]]:
    M = len(ordered_specs)
    idxs = target_indices if target_indices is not None else [int(round(i * (M - 1) / max(1, n_single - 1))) for i in range(n_single)]
    idxs = [min(M - 1, max(0, i)) for i in idxs][:n_single]
    probes: list[dict[str, Any]] = []
    for k, si in enumerate(idxs):
        fpath, cls_name, str_fn, str_val, int_fn, int_val = ordered_specs[si]
        if k % 2 == 0:
            probes.append({
                "id": f"s{k:02d}_slot{si:02d}",
                "category": "single_str",
                "slot_idx": si,
                "question": f"What exact string does `{cls_name}.{str_fn}()` return in `{fpath}`? Reply with ONLY the raw string without quotes.",
                "expected": str_val,
            })
        else:
            probes.append({
                "id": f"i{k:02d}_slot{si:02d}",
                "category": "single_int",
                "slot_idx": si,
                "question": f"What exact integer does `{cls_name}.{int_fn}()` return in `{fpath}`? Reply with ONLY the integer.",
                "expected": str(int_val),
            })
    for p in range(n_cross):
        ia = idxs[p % len(idxs)]
        ib = idxs[(p + len(idxs) // 2 + 1) % len(idxs)]
        if ia == ib:
            ib = (ia + 1) % M
        fa, ca, _, _, fna, va = ordered_specs[ia]
        fb, cb, _, _, fnb, vb = ordered_specs[ib]
        probes.append({
            "id": f"x{p:02d}_s{ia:02d}_s{ib:02d}",
            "category": "cross_sum",
            "slot_idx": [ia, ib],
            "question": f"Compute the exact integer sum `{ca}.{fna}() + {cb}.{fnb}()` using `{fa}` and `{fb}`. Reply with ONLY the final integer.",
            "expected": str(va + vb),
        })
    return probes


# ---------------------------------------------------------------------------
# KVDeck Helper (Law #10 Warm T0 + Two-Sided BpeValidPagePadder + RoPE + Join-Table)
# ---------------------------------------------------------------------------
def build_kvdeck_t0_and_bricks(
    tokenizer: Any,
    padder: BpeValidPagePadder,
    doc_items: list[tuple[str, str]],
    *,
    is_prose: bool = False,
) -> tuple[list[int], list[tuple[str, list[int]]]]:
    """Build >= 512t warm T0 anchor + two-sided BPE-valid page-aligned (`64t`) brick token IDs."""
    if is_prose:
        titles_block = "\n".join(f"- Document [{i+1}]: {name}" for i, (name, _) in enumerate(doc_items))
        t0_core = (
            f"{SYSTEM_OG_KVLINK5}"
            f"### WORKSPACE DOCUMENT MANIFEST (T0 WARM ANCHOR)\n"
            f"The following independently compiled reference documents are mounted in active KV memory.\n"
            f"Read carefully across all mounted documents and answer the user's question concisely and accurately.\n"
            f"{titles_block}\n"
        )
        filler_lines = [
            f"# Reference shelf index slot {k:02d}: structured multi-document factual grounding protocol."
            for k in range(1, 28)
        ]
        t0_text = t0_core + "\n".join(filler_lines) + "\n\n"
    else:
        t0_raw = build_balanced_brick0(doc_items)
        t0_text = f"{SYSTEM_OG_KVLINK5}{t0_raw}\n"

    raw_doc_ids: list[tuple[str, list[int]]] = []
    for i, (name, text) in enumerate(doc_items):
        raw_doc = f"Document [{i+1}](Title: {name}) {text}\n" if is_prose else text
        raw_doc_ids.append((name, tokenizer(raw_doc, add_special_tokens=False)["input_ids"]))

    t0_raw_ids = tokenizer(t0_text, add_special_tokens=False)["input_ids"]
    first_right = raw_doc_ids[0][1] if raw_doc_ids else []
    padded_t0_ids = padder.pad(t0_raw_ids, page_tokens=64, right_tokens=first_right)
    padded_docs: list[tuple[str, list[int]]] = []
    for idx, (name, dids) in enumerate(raw_doc_ids):
        nxt_right = raw_doc_ids[idx + 1][1] if idx + 1 < len(raw_doc_ids) else []
        padded_docs.append((name, padder.pad(dids, page_tokens=64, right_tokens=nxt_right)))
    return padded_t0_ids, padded_docs


def summarize_arm(records: list[dict[str, Any]], extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    n = len(records)
    n_pass = sum(1 for r in records if r.get("passed"))
    kls = [float(r["kl_vs_gold"]) for r in records if r.get("kl_vs_gold") is not None]
    ttfts = [float(r["ttft_ms"]) for r in records if r.get("ttft_ms") is not None]
    gens = [int(r.get("gen_tokens", 0)) for r in records]
    cuts = sum(1 for r in records if r.get("cutoff"))
    out: dict[str, Any] = {
        "n": n,
        "pass_count": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, n), 2),
        "mean_kl_vs_gold": round(statistics.mean(kls), 4) if kls else None,
        "median_kl_vs_gold": round(statistics.median(kls), 4) if kls else None,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
        "mean_gen": round(statistics.mean(gens), 1) if gens else 0.0,
        "median_gen": round(statistics.median(gens), 1) if gens else 0.0,
        "max_gen": max(gens) if gens else 0,
        "cutoffs": cuts,
        "probes": records,
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Canonical 8-Shot GSM8K CoT Prompt (Matches lm-eval-harness standard)
# ---------------------------------------------------------------------------
GSM8K_8SHOT = (
    "Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "A: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6\n\n"
    "Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "A: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "A: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39\n\n"
    "Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "A: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8\n\n"
    "Q: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?\n"
    "A: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. #### 9\n\n"
    "Q: There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?\n"
    "A: There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. #### 29\n\n"
    "Q: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?\n"
    "A: Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. #### 33\n\n"
    "Q: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?\n"
    "A: Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. #### 8\n\n"
)


def prepare_hotpot_examples(raw_rows: list[dict[str, Any]], tokenizer: Any, limit: int = 30) -> list[dict[str, Any]]:
    """Select `limit` deterministic HotpotQA examples with 5 docs (2 gold + 3 distractors) <= 3,500 tokens."""
    selected: list[dict[str, Any]] = []
    for row in raw_rows:
        if len(selected) >= limit:
            break
        ctx = row.get("context") or {}
        titles = list(ctx.get("title") or [])
        sents = list(ctx.get("sentences") or [])
        sf_titles = set((row.get("supporting_facts") or {}).get("title") or [])
        if len(titles) < 5 or not sf_titles:
            continue
        gold_docs = [(t, " ".join(s)) for t, s in zip(titles, sents) if t in sf_titles]
        dist_docs = [(t, " ".join(s)) for t, s in zip(titles, sents) if t not in sf_titles]
        if len(gold_docs) < 1 or len(dist_docs) < 3:
            continue
        docs5 = (gold_docs[:2] + dist_docs)[:5]
        # Deterministic shuffle so gold docs are NOT always at slot 0..1!
        shift = len(selected) % 5
        docs5 = docs5[shift:] + docs5[:shift]
        total_tok = sum(len(tokenizer(f"Document [{i+1}](Title: {t}) {txt}\n", add_special_tokens=False)["input_ids"]) for i, (t, txt) in enumerate(docs5))
        if total_tok > 3400 or total_tok < 300:
            continue
        selected.append({
            "id": str(row.get("id") or f"hqa_{len(selected)}"),
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip(),
            "docs": docs5,
            "total_doc_tokens": total_tok,
        })
    return selected


def load_model_and_adapter(model_id: str, device: str, dtype_str: str, local_files_only: bool) -> tuple[Any, Any, StandardRoPEAdapter]:
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    tok.pad_token_id = OG_PAD_TOKEN_ID
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    ).to(device).eval()
    adapter = StandardRoPEAdapter().configure_from_hf(model.config, model=model)
    return model, tok, adapter


def unload_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_receipt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="OG UCSB KVLink5 vs KVDeck 4-Axis Benchmark on Llama-3.2-3B-Instruct")
    ap.add_argument("--base-model", default="unsloth/Llama-3.2-3B-Instruct")
    ap.add_argument("--kvlink5-model", default="Shiyu-Lab/Llama3B-KVLink5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--dataset-dir", type=Path, default=Path("datasets/kvlink_vs_kvdeck_eval"))
    ap.add_argument("--axis1-hotpot-n", type=int, default=30)
    ap.add_argument("--axis3-scales", type=int, nargs="+", default=[8192, 16384, 32768])
    ap.add_argument("--axis3-slots", type=int, nargs="+", default=[12, 24, 44])
    ap.add_argument("--axis4-gsm8k-n", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t_bench0 = time.perf_counter()
    device = args.device

    receipt: dict[str, Any] = {
        "benchmark": "stage35b_og_kvlink5_vs_kvdeck_3b",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models": {
            "base_frozen_kvdeck": args.base_model,
            "og_kvlink5_sft": args.kvlink5_model,
            "is_thinking_model": False,
            "dtype": args.dtype,
            "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        },
        "pre_flight": {},
        "axis1_in_dist_4k": {},
        "axis2_midbus_edit_cascade": {},
        "axis3_scaling": {"context_lengths": {}, "slot_counts": {}, "hard_ceiling_proof": {}},
        "axis4_gsm8k_retention": {},
    }

    # Load cached datasets
    raw_hqa = json.loads((args.dataset_dir / "hotpotqa_val100.json").read_text(encoding="utf-8"))
    raw_gsm = json.loads((args.dataset_dir / "gsm8k_test60.json").read_text(encoding="utf-8"))[: args.axis4_gsm8k_n]

    # Prepare deterministic workloads using tokenizer first
    tok_tmp = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    tok_tmp.pad_token_id = OG_PAD_TOKEN_ID
    padder = BpeValidPagePadder(
        lambda s: tok_tmp(s, add_special_tokens=False)["input_ids"],
        lambda ids: tok_tmp.decode(ids, skip_special_tokens=False),
    )
    hqa_items = prepare_hotpot_examples(raw_hqa, tok_tmp, limit=args.axis1_hotpot_n)
    print(f"[PREP] Loaded {len(hqa_items)} HotpotQA <=3.4k items and {len(raw_gsm)} GSM8K items.", flush=True)

    # Build deterministic code workspaces for Axis 1B, Axis 2, Axis 3A, Axis 3B
    ax1b_files, _, ax1b_specs = build_workspace_modules(5, 3200, tok_tmp)
    ax1b_probes = build_probes_for_specs(ax1b_specs, n_single=10, n_cross=5)

    ax2_workloads: dict[int, dict[str, Any]] = {}
    for M_edit, tgt_tok in ((5, 3200), (20, 8000)):
        f_v1, _, sp_v1 = build_workspace_modules(M_edit, tgt_tok, tok_tmp)
        # Mutate Doc #2 (slot index 1): change str_val, int_val, AND grow length by ~48 tokens!
        edit_idx = 1
        ep, ecls, esfn, old_s, eifn, old_i = sp_v1[edit_idx]
        new_s = f"PATCHED-V2-{old_s}"
        new_i = old_i + 100
        old_body = f_v1[edit_idx][1]
        extra_pad = (
            "\n    # Hot-patched mid-bus expansion (+48 tokens realistic edit)\n"
            "    _PATCH_AUDIT_META = ('midbus_v2', 'delta_len_shift', 20261211, True, 'verified_edit_scope')\n"
            "    _PATCH_REVISION_TAG = 'REV-2-MIDBUS-EXPANSION-CHECK'\n"
        )
        new_body = old_body.replace(f"'{old_s}'", f"'{new_s}'").replace(f"return {old_i}", f"return {new_i}") + extra_pad
        f_v2 = list(f_v1)
        f_v2[edit_idx] = (ep, new_body)
        sp_v2 = list(sp_v1)
        sp_v2[edit_idx] = (ep, ecls, esfn, new_s, eifn, new_i)

        # 12 probes: 4 on edited Doc #2 (check NEW & no old_s leak), 4 on untouched docs, 4 cross-doc joins (Doc #2 + untouched!)
        edit_probes: list[dict[str, Any]] = [
            {"id": "e0_str", "category": "edited", "question": f"What exact string does `{ecls}.{esfn}()` return in `{ep}`? Reply with ONLY the raw string without quotes.", "expected": new_s, "stale": old_s},
            {"id": "e1_int", "category": "edited", "question": f"What exact integer does `{ecls}.{eifn}()` return in `{ep}`? Reply with ONLY the integer.", "expected": str(new_i), "stale": str(old_i)},
            {"id": "e2_rev", "category": "edited", "question": f"What exact string is `_PATCH_REVISION_TAG` set to in `{ep}`? Reply with ONLY the raw string without quotes.", "expected": "REV-2-MIDBUS-EXPANSION-CHECK", "stale": old_s},
            {"id": "e3_sum_self", "category": "edited", "question": f"Compute `{ecls}.{eifn}() + 10` using `{ep}`. Reply with ONLY the integer.", "expected": str(new_i + 10), "stale": str(old_i + 10)},
        ]
        untouched_slots = [0, 2, M_edit - 2, M_edit - 1]
        for ui, si in enumerate(untouched_slots):
            up, ucls, usfn, usv, uifn, uiv = sp_v2[si]
            if ui % 2 == 0:
                edit_probes.append({"id": f"u{ui}_s{si}", "category": "untouched", "question": f"What exact string does `{ucls}.{usfn}()` return in `{up}`? Reply with ONLY the raw string without quotes.", "expected": usv})
            else:
                edit_probes.append({"id": f"u{ui}_s{si}", "category": "untouched", "question": f"What exact integer does `{ucls}.{uifn}()` return in `{up}`? Reply with ONLY the integer.", "expected": str(uiv)})
        for ci, si in enumerate(untouched_slots):
            up, ucls, _, _, uifn, uiv = sp_v2[si]
            edit_probes.append({
                "id": f"x{ci}_e1_u{si}",
                "category": "cross_edit",
                "question": f"Compute the exact integer sum `{ecls}.{eifn}() + {ucls}.{uifn}()` using `{ep}` and `{up}`. Reply with ONLY the final integer.",
                "expected": str(new_i + uiv),
                "stale": str(old_i + uiv),
            })
        ax2_workloads[M_edit] = {"files_v1": f_v1, "files_v2": f_v2, "edit_idx": edit_idx, "probes": edit_probes}

    ax3a_workloads: dict[int, tuple[list[tuple[str, str]], list[dict[str, Any]]]] = {}
    for sc in args.axis3_scales:
        f_sc, _, sp_sc = build_workspace_modules(8, sc, tok_tmp)
        pr_sc = build_probes_for_specs(sp_sc, n_single=8, n_cross=8)
        ax3a_workloads[sc] = (f_sc, pr_sc)

    ax3b_workloads: dict[int, tuple[list[tuple[str, str]], list[dict[str, Any]]]] = {}
    for M_sl in args.axis3_slots:
        f_sl, _, sp_sl = build_workspace_modules(M_sl, 8192, tok_tmp)
        # Target early (0..2), mid, and very late slots (M_sl-4..M_sl-1, testing untrained slots 40..43 at M=44!)
        tgt = [0, 1, 2, M_sl // 2 - 1, M_sl // 2, M_sl - 4, M_sl - 3, M_sl - 2, M_sl - 1]
        pr_sl = build_probes_for_specs(sp_sl, n_single=8, n_cross=4, target_indices=tgt[:8])
        ax3b_workloads[M_sl] = (f_sl, pr_sl)

    # Programmatic proof of OG KVLink5 hard slot-ID ceilings (M=49 collision & M=50 OOB crash)
    slot48_ids = og_link_ids_for_slot(48)
    slot49_ids = og_link_ids_for_slot(49)
    receipt["axis3_scaling"]["hard_ceiling_proof"] = {
        "qa_document_num_trained": 10,
        "max_memory_num_trained": 40,
        "untrained_slots_40_to_47_token_ids": [OG_SPECIAL_TOKEN_START + 40 * 5, OG_SPECIAL_TOKEN_START + 48 * 5 - 1],
        "slot48_doc49_ids": slot48_ids,
        "slot48_collides_with_mem_start_128254": OG_MEM_START_ID in slot48_ids,
        "slot48_collides_with_mem_end_128255": OG_MEM_END_ID in slot48_ids,
        "slot49_doc50_ids": slot49_ids,
        "slot49_exceeds_vocab_128256": any(t >= OG_VOCAB_SIZE for t in slot49_ids),
    }

    # Store base gold logits across axes so OG_KVLink5 & KVDeck both measure KL vs Gold_Base cleanly!
    # =========================================================================
    # PHASE 1: RUN FROZEN BASE (`unsloth/Llama-3.2-3B-Instruct`) -> Gold_Base + KVDeck + Ugly-Twin
    # =========================================================================
    print(f"\n=== PHASE 1: LOADING FROZEN BASE ({args.base_model}) ===", flush=True)
    model, tok, adapter = load_model_and_adapter(args.base_model, device, args.dtype, args.local_files_only)
    sys_og_ids = tok(SYSTEM_OG_KVLINK5, add_special_tokens=False)["input_ids"]

    gold_logits_store: dict[str, list[torch.Tensor]] = {}

    # --- Axis 1A (HotpotQA N=30) on Frozen Base ---
    print("[Phase 1 · Axis 1A] HotpotQA (N=30) — Gold_Base, KVDeck_Full, KVDeck_NoJT, UglyTwin...", flush=True)
    rec_1a: dict[str, list[dict[str, Any]]] = {"A0_gold_base": [], "A2_kvdeck_full": [], "A2b_kvdeck_no_jt": [], "A3_ugly_twin": []}
    gold_logits_store["ax1a"] = []
    for item in hqa_items:
        q_str = f"\nQuestion: {item['question']}\nAnswer concisely with ONLY the short answer.\n{ASSISTANT_HDR}"
        q_ids = tok(q_str, add_special_tokens=False)["input_ids"]
        # Gold Base contiguous
        full_str = SYSTEM_OG_KVLINK5 + "".join(f"Document [{i+1}](Title: {t}) {txt}\n" for i, (t, txt) in enumerate(item["docs"])) + q_str
        full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
        g_kv, g_logits, g_ms = forward_full_kv(model, full_ids, device)
        g_ans, g_gen, g_cut = greedy_decode_from_state(model, tok, g_logits, g_kv, len(full_ids), device, 64)
        gold_logits_store["ax1a"].append(g_logits.cpu())
        rec_1a["A0_gold_base"].append({"id": item["id"], "passed": best_subspan_em(g_ans, [item["answer"]]), "kl_vs_gold": 0.0, "ttft_ms": round(g_ms, 2), "gen_tokens": g_gen, "cutoff": g_cut, "pred": g_ans[:120], "expected": item["answer"]})

        # KVDeck: compile T0 + each doc behind T0 (warm canonical!)
        t0_ids, pad_docs = build_kvdeck_t0_and_bricks(tok, padder, item["docs"], is_prose=True)
        kv_t0, _, _ = forward_full_kv(model, t0_ids, device)
        L_t0 = len(t0_ids)
        warm_bricks = []
        for _, bids in pad_docs:
            full_b_kv, _, _ = forward_from_prefix(model, kv_t0, bids, L_t0, device)
            warm_bricks.append(slice_kv(full_b_kv, L_t0))
        # Assemble KVDeck
        cur = L_t0
        segs = [(kv_t0, 0)]
        for bkv in warm_bricks:
            segs.append((bkv, cur - L_t0))
            cur += int(bkv[0][0].shape[2])
        linked_kv, setup_ms = relocate_and_concat_kv(adapter, segs, device)

        # KVDeck Full (with compact Document Join-Table)
        jt = "### DOCUMENT INDEX\n" + "\n".join(f"- Doc [{i+1}]: {t}" for i, (t, _) in enumerate(item["docs"])) + "\n"
        jt_q_ids = tok(jt + q_str, add_special_tokens=False)["input_ids"]
        kv_d, d_logits, d_tail_ms = forward_from_prefix(model, linked_kv, jt_q_ids, cur, device)
        d_ans, d_gen, d_cut = greedy_decode_from_state(model, tok, d_logits, kv_d, cur + len(jt_q_ids), device, 64)
        rec_1a["A2_kvdeck_full"].append({"id": item["id"], "passed": best_subspan_em(d_ans, [item["answer"]]), "kl_vs_gold": round(kl_divergence(g_logits, d_logits), 4), "ttft_ms": round(setup_ms + d_tail_ms, 2), "setup_ms": round(setup_ms, 2), "tail_ms": round(d_tail_ms, 2), "gen_tokens": d_gen, "cutoff": d_cut, "pred": d_ans[:120], "expected": item["answer"]})

        # KVDeck No-JT ablation
        kv_nj, nj_logits, nj_tail_ms = forward_from_prefix(model, linked_kv, q_ids, cur, device)
        nj_ans, nj_gen, nj_cut = greedy_decode_from_state(model, tok, nj_logits, kv_nj, cur + len(q_ids), device, 64)
        rec_1a["A2b_kvdeck_no_jt"].append({"id": item["id"], "passed": best_subspan_em(nj_ans, [item["answer"]]), "kl_vs_gold": round(kl_divergence(g_logits, nj_logits), 4), "ttft_ms": round(setup_ms + nj_tail_ms, 2), "gen_tokens": nj_gen, "cutoff": nj_cut, "pred": nj_ans[:120], "expected": item["answer"]})

        # Ugly-Twin: Cold independent docs, NO T0, NO BOS sink, NO RoPE shift (delta=0)
        cold_segs = []
        ut_len = 0
        for i, (t, txt) in enumerate(item["docs"]):
            c_ids = tok(f"Document [{i+1}](Title: {t}) {txt}\n", add_special_tokens=False)["input_ids"]
            c_kv, _, _ = forward_full_kv(model, c_ids, device)
            cold_segs.append((c_kv, 0))  # NO RoPE shift!
            ut_len += len(c_ids)
        ut_kv, ut_setup_ms = relocate_and_concat_kv(adapter, cold_segs, device)
        kv_u, u_logits, u_tail_ms = forward_from_prefix(model, ut_kv, q_ids, ut_len, device)
        u_ans, u_gen, u_cut = greedy_decode_from_state(model, tok, u_logits, kv_u, ut_len + len(q_ids), device, 64)
        rec_1a["A3_ugly_twin"].append({"id": item["id"], "passed": best_subspan_em(u_ans, [item["answer"]]), "kl_vs_gold": round(kl_divergence(g_logits, u_logits), 4), "ttft_ms": round(ut_setup_ms + u_tail_ms, 2), "gen_tokens": u_gen, "cutoff": u_cut, "pred": u_ans[:120], "expected": item["answer"]})

    receipt["axis1_in_dist_4k"]["hotpotqa_30"] = {k: summarize_arm(v) for k, v in rec_1a.items()}
    print("  [1A Base] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms, KL={v['mean_kl_vs_gold']})" for k, v in receipt["axis1_in_dist_4k"]["hotpotqa_30"].items()), flush=True)

    # Helper for Workspace Code suites on Frozen Base
    def run_code_suite_base(suite_key: str, files: list[tuple[str, str]], probes: list[dict[str, Any]], include_ugly: bool = True) -> dict[str, Any]:
        # Gold full prefill (100% identical prompt format to A0b_gold_kvlink5_std for apples-to-apples KL & parity!)
        gold_prefix_str = SYSTEM_OG_KVLINK5 + "".join(f"Document [{i+1}](Title: {p}) {b}\n" for i, (p, b) in enumerate(files))
        gold_prefix_ids = tok(gold_prefix_str, add_special_tokens=False)["input_ids"]
        gold_prefix_kv, _, gold_pref_ms = forward_full_kv(model, gold_prefix_ids, device)

        # KVDeck warm bricks behind T0
        t0_ids, pad_docs = build_kvdeck_t0_and_bricks(tok, padder, files, is_prose=False)
        jt_str = build_rich_join_table(files)
        kv_t0, _, _ = forward_full_kv(model, t0_ids, device)
        L_t0 = len(t0_ids)
        warm_bricks = []
        for _, bids in pad_docs:
            fb_kv, _, _ = forward_from_prefix(model, kv_t0, bids, L_t0, device)
            warm_bricks.append(slice_kv(fb_kv, L_t0))
        cur = L_t0
        segs = [(kv_t0, 0)]
        for bkv in warm_bricks:
            segs.append((bkv, cur - L_t0))
            cur += int(bkv[0][0].shape[2])
        linked_kv, setup_ms = relocate_and_concat_kv(adapter, segs, device)

        ut_kv, ut_len, ut_setup_ms = None, 0, 0.0
        if include_ugly:
            cold_segs = []
            for _, body in files:
                c_ids = tok(body, add_special_tokens=False)["input_ids"]
                c_kv, _, _ = forward_full_kv(model, c_ids, device)
                cold_segs.append((c_kv, 0))
                ut_len += len(c_ids)
            ut_kv, ut_setup_ms = relocate_and_concat_kv(adapter, cold_segs, device)

        arm_recs: dict[str, list[dict[str, Any]]] = {"A0_gold_base": [], "A2_kvdeck_full": [], "A2b_kvdeck_no_jt": []}
        if include_ugly:
            arm_recs["A3_ugly_twin"] = []
        gold_logits_store[suite_key] = []

        for pr in probes:
            q_tail = f"\nQuestion: {pr['question']}\n{ASSISTANT_HDR}"
            q_ids = tok(q_tail, add_special_tokens=False)["input_ids"]
            jt_q_ids = tok("\n" + jt_str + q_tail, add_special_tokens=False)["input_ids"]

            # Gold Base (cold prefix miss = gold_pref_ms + tail_ms)
            gk, gl, gt_ms = forward_from_prefix(model, gold_prefix_kv, q_ids, len(gold_prefix_ids), device)
            g_ans, g_gen, g_cut = greedy_decode_from_state(model, tok, gl, gk, len(gold_prefix_ids) + len(q_ids), device, 256)
            gold_logits_store[suite_key].append(gl.cpu())
            arm_recs["A0_gold_base"].append({"id": pr["id"], "passed": grade_probe_exact(g_ans, pr["expected"]), "kl_vs_gold": 0.0, "ttft_ms": round(gold_pref_ms + gt_ms, 2), "gen_tokens": g_gen, "cutoff": g_cut, "pred": g_ans[:120], "expected": pr["expected"]})

            # KVDeck Full
            dk, dl, dt_ms = forward_from_prefix(model, linked_kv, jt_q_ids, cur, device)
            d_ans, d_gen, d_cut = greedy_decode_from_state(model, tok, dl, dk, cur + len(jt_q_ids), device, 256)
            stale_leak = bool(pr.get("stale") and str(pr["stale"]).lower() in d_ans.lower() and not grade_probe_exact(d_ans, pr["expected"]))
            arm_recs["A2_kvdeck_full"].append({"id": pr["id"], "passed": grade_probe_exact(d_ans, pr["expected"]), "stale_leak": stale_leak, "kl_vs_gold": round(kl_divergence(gl, dl), 4), "ttft_ms": round(setup_ms + dt_ms, 2), "setup_ms": round(setup_ms, 2), "tail_ms": round(dt_ms, 2), "gen_tokens": d_gen, "cutoff": d_cut, "pred": d_ans[:120], "expected": pr["expected"]})

            # KVDeck No-JT
            njk, njl, njt_ms = forward_from_prefix(model, linked_kv, q_ids, cur, device)
            nj_ans, nj_gen, nj_cut = greedy_decode_from_state(model, tok, njl, njk, cur + len(q_ids), device, 256)
            arm_recs["A2b_kvdeck_no_jt"].append({"id": pr["id"], "passed": grade_probe_exact(nj_ans, pr["expected"]), "kl_vs_gold": round(kl_divergence(gl, njl), 4), "ttft_ms": round(setup_ms + njt_ms, 2), "gen_tokens": nj_gen, "cutoff": nj_cut, "pred": nj_ans[:120], "expected": pr["expected"]})

            if include_ugly and ut_kv is not None:
                uk, ul, ut_ms = forward_from_prefix(model, ut_kv, q_ids, ut_len, device)
                u_ans, u_gen, u_cut = greedy_decode_from_state(model, tok, ul, uk, ut_len + len(q_ids), device, 256)
                arm_recs["A3_ugly_twin"].append({"id": pr["id"], "passed": grade_probe_exact(u_ans, pr["expected"]), "kl_vs_gold": round(kl_divergence(gl, ul), 4), "ttft_ms": round(ut_setup_ms + ut_ms, 2), "gen_tokens": u_gen, "cutoff": u_cut, "pred": u_ans[:120], "expected": pr["expected"]})

        return {k: summarize_arm(v, {"total_prefix_tokens": cur, "gold_prefill_ms": round(gold_pref_ms, 2), "setup_ms": round(setup_ms, 2)}) for k, v in arm_recs.items()}

    # --- Axis 1B (5-doc code NIAH <= 4k) ---
    print("[Phase 1 · Axis 1B] 5-Doc Code NIAH (3.2k)...", flush=True)
    receipt["axis1_in_dist_4k"]["code_niah_5doc"] = run_code_suite_base("ax1b", ax1b_files, ax1b_probes)
    print("  [1B Base] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in receipt["axis1_in_dist_4k"]["code_niah_5doc"].items()), flush=True)

    # --- Axis 2 (Mid-Bus Edit Cascade M=5, M=20) on KVDeck ---
    for M_edit, wl in ax2_workloads.items():
        print(f"[Phase 1 · Axis 2] Mid-Bus Edit M={M_edit} on KVDeck...", flush=True)
        # Measure exact single-brick edit recompile + O(1) RoPE relink ms!
        t0_ids, pad_v1 = build_kvdeck_t0_and_bricks(tok, padder, wl["files_v1"], is_prose=False)
        _, pad_v2 = build_kvdeck_t0_and_bricks(tok, padder, wl["files_v2"], is_prose=False)
        kv_t0, _, _ = forward_full_kv(model, t0_ids, device)
        L_t0 = len(t0_ids)
        v1_bricks = []
        for _, bids in pad_v1:
            fb, _, _ = forward_from_prefix(model, kv_t0, bids, L_t0, device)
            v1_bricks.append(slice_kv(fb, L_t0))
        # Now edit ONLY edit_idx!
        edit_idx = wl["edit_idx"]
        e_bids = pad_v2[edit_idx][1]
        fb_new, _, recompile_ms = forward_from_prefix(model, kv_t0, e_bids, L_t0, device)
        v2_bricks = list(v1_bricks)
        v2_bricks[edit_idx] = slice_kv(fb_new, L_t0)
        cur = L_t0
        segs = [(kv_t0, 0)]
        for bkv in v2_bricks:
            segs.append((bkv, cur - L_t0))
            cur += int(bkv[0][0].shape[2])
        linked_v2, relink_ms = relocate_and_concat_kv(adapter, segs, device)

        # Gold v2 for KL reference (same prompt format as OG KVLink5 standard!)
        jt_v2 = build_rich_join_table(wl["files_v2"])
        g_str = SYSTEM_OG_KVLINK5 + "".join(f"Document [{i+1}](Title: {p}) {b}\n" for i, (p, b) in enumerate(wl["files_v2"]))
        g_ids = tok(g_str, add_special_tokens=False)["input_ids"]
        g_kv, _, g_pref_ms = forward_full_kv(model, g_ids, device)
        gold_logits_store[f"ax2_m{M_edit}"] = []

        kvd_recs, g_recs = [], []
        for pr in wl["probes"]:
            q_tail = f"\nQuestion: {pr['question']}\n{ASSISTANT_HDR}"
            q_ids = tok(q_tail, add_special_tokens=False)["input_ids"]
            jt_q_ids = tok("\n" + jt_v2 + q_tail, add_special_tokens=False)["input_ids"]
            gk, gl, gt_ms = forward_from_prefix(model, g_kv, q_ids, len(g_ids), device)
            ga, gg, gc_ = greedy_decode_from_state(model, tok, gl, gk, len(g_ids) + len(q_ids), device, 256)
            gold_logits_store[f"ax2_m{M_edit}"].append(gl.cpu())
            g_recs.append({"id": pr["id"], "passed": grade_probe_exact(ga, pr["expected"]), "kl_vs_gold": 0.0, "ttft_ms": round(g_pref_ms + gt_ms, 2), "gen_tokens": gg, "cutoff": gc_, "pred": ga[:120], "expected": pr["expected"]})

            dk, dl, dt_ms = forward_from_prefix(model, linked_v2, jt_q_ids, cur, device)
            da, dg, dc_ = greedy_decode_from_state(model, tok, dl, dk, cur + len(jt_q_ids), device, 256)
            stale_leak = bool(pr.get("stale") and str(pr["stale"]).lower() in da.lower() and not grade_probe_exact(da, pr["expected"]))
            kvd_recs.append({"id": pr["id"], "passed": grade_probe_exact(da, pr["expected"]), "stale_leak": stale_leak, "kl_vs_gold": round(kl_divergence(gl, dl), 4), "ttft_ms": round(relink_ms + dt_ms, 2), "gen_tokens": dg, "cutoff": dc_, "pred": da[:120], "expected": pr["expected"]})

        receipt["axis2_midbus_edit_cascade"][f"M{M_edit}"] = {
            "A0_gold_base": summarize_arm(g_recs),
            "A2_kvdeck_full": summarize_arm(kvd_recs, {
                "edited_doc_tokens": len(e_bids),
                "edit_recompile_ms": round(recompile_ms, 2),
                "relink_rope_ms": round(relink_ms, 2),
                "cascaded_link_tokens": 0,
                "stale_leak_count": sum(1 for r in kvd_recs if r.get("stale_leak")),
            }),
        }
        print(f"  [Ax2 M={M_edit} Base] Gold={receipt['axis2_midbus_edit_cascade'][f'M{M_edit}']['A0_gold_base']['pass_count']}/12 | KVDeck={receipt['axis2_midbus_edit_cascade'][f'M{M_edit}']['A2_kvdeck_full']['pass_count']}/12 (recomp={recompile_ms:.1f}ms, relink={relink_ms:.1f}ms, cascaded_links=0)", flush=True)

    # --- Axis 3A (Context Length Scaling 8k/16k/32k, M=8) ---
    for sc, (f_sc, pr_sc) in ax3a_workloads.items():
        print(f"[Phase 1 · Axis 3A] Scaling {sc}t (M=8) on Frozen Base...", flush=True)
        receipt["axis3_scaling"]["context_lengths"][str(sc)] = run_code_suite_base(f"ax3a_{sc}", f_sc, pr_sc, include_ugly=(sc == 8192))
        print(f"  [3A {sc} Base] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in receipt["axis3_scaling"]["context_lengths"][str(sc)].items()), flush=True)

    # --- Axis 3B (Slot Count Scaling M=12/24/44) ---
    for M_sl, (f_sl, pr_sl) in ax3b_workloads.items():
        print(f"[Phase 1 · Axis 3B] Slot Scaling M={M_sl} on Frozen Base...", flush=True)
        receipt["axis3_scaling"]["slot_counts"][f"M{M_sl}"] = run_code_suite_base(f"ax3b_{M_sl}", f_sl, pr_sl, include_ugly=False)
        print(f"  [3B M={M_sl} Base] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in receipt["axis3_scaling"]["slot_counts"][f"M{M_sl}"].items()), flush=True)

    # --- Axis 4 (GSM8K N=50 8-shot CoT) on Frozen Base ---
    print(f"[Phase 1 · Axis 4] GSM8K 8-shot CoT (N={len(raw_gsm)}) on Frozen Base...", flush=True)
    gsm_prefix_ids = tok(
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        "Solve each math word problem step by step and end your answer with '#### <number>'.\n\n"
        + GSM8K_8SHOT,
        add_special_tokens=False,
    )["input_ids"]
    gsm_prefix_kv, _, _ = forward_full_kv(model, gsm_prefix_ids, device)
    gsm_base_recs: list[dict[str, Any]] = []
    for gi, row in enumerate(raw_gsm):
        gold_num = extract_gsm8k_number(row["answer"])
        q_suf = f"Q: {row['question'].strip()}\n{ASSISTANT_HDR}A:"
        q_ids = tok(q_suf, add_special_tokens=False)["input_ids"]
        gk, gl, gms = forward_from_prefix(model, gsm_prefix_kv, q_ids, len(gsm_prefix_ids), device)
        pred_txt, g_gen, g_cut = greedy_decode_from_state(model, tok, gl, gk, len(gsm_prefix_ids) + len(q_ids), device, 512)
        pred_num = extract_gsm8k_number(pred_txt)
        gsm_base_recs.append({"idx": gi, "passed": pred_num is not None and pred_num == gold_num, "pred": pred_num, "gold": gold_num, "gen_tokens": g_gen, "cutoff": g_cut, "ttft_ms": round(gms, 2)})
    receipt["axis4_gsm8k_retention"]["Stock_Base_KVDeck_Backbone"] = summarize_arm(gsm_base_recs)
    print(f"  [Ax4 Base GSM8K] {receipt['axis4_gsm8k_retention']['Stock_Base_KVDeck_Backbone']['pass_count']}/{len(raw_gsm)} ({receipt['axis4_gsm8k_retention']['Stock_Base_KVDeck_Backbone']['pass_rate_pct']}%)", flush=True)

    save_receipt(args.out, receipt)
    unload_model(model)

    # =========================================================================
    # PHASE 2: RUN OG UCSB KVLink5 (`Shiyu-Lab/Llama3B-KVLink5`)
    # =========================================================================
    print(f"\n=== PHASE 2: LOADING OG UCSB KVLink5 ({args.kvlink5_model}) ===", flush=True)
    model, tok, adapter = load_model_and_adapter(args.kvlink5_model, device, args.dtype, args.local_files_only)

    # --- PRE-FLIGHT EXACTNESS GATE (Single-Pass `make_segment_mask` vs Cached-Reuse Fig. 2 Right) ---
    pf_item = hqa_items[0]
    pf_sys = tok(SYSTEM_OG_KVLINK5, add_special_tokens=False)["input_ids"]
    pf_docs = [tok(f"Document [{i+1}](Title: {t}) {txt}\n", add_special_tokens=False)["input_ids"] for i, (t, txt) in enumerate(pf_item["docs"])]
    pf_tail = tok(f"\nQuestion: {pf_item['question']}\nAnswer concisely with ONLY the short answer.\n{ASSISTANT_HDR}", add_special_tokens=False)["input_ids"]
    sp_logits, _, _ = og_kvlink5_single_pass(model, pf_sys, pf_docs, pf_tail, device)
    kv_sys_pf, _, _ = forward_full_kv(model, pf_sys + [OG_MEM_START_ID], device)
    doc_kvs_pf = [forward_full_kv(model, dids, device)[0] for dids in pf_docs]
    cr_res = og_kvlink5_cached_reuse_prefill(model, adapter, kv_sys_pf, doc_kvs_pf, pf_tail, device)
    pf_kl = kl_divergence(sp_logits, cr_res["logits"])
    pf_max_diff = float((sp_logits - cr_res["logits"]).abs().max().item())
    receipt["pre_flight"] = {
        "kl_single_pass_vs_cached_reuse": round(pf_kl, 8),
        "max_abs_logit_diff": round(pf_max_diff, 6),
        "top1_match": int(torch.argmax(sp_logits).item()) == int(torch.argmax(cr_res["logits"]).item()),
        "passed_gate_kl_lt_1e_3": pf_kl < 1e-3,
    }
    print(f"[PRE-FLIGHT EXACTNESS GATE] KL={pf_kl:.8f}, max_abs_diff={pf_max_diff:.6f}, top1={receipt['pre_flight']['top1_match']} -> {'PASS' if pf_kl < 1e-3 else 'FAIL'}", flush=True)
    if pf_kl >= 1e-3:
        save_receipt(args.out, receipt)
        raise RuntimeError(f"Pre-flight exactness gate failed: KL={pf_kl}")

    kv_sys_og, _, _ = forward_full_kv(model, sys_og_ids + [OG_MEM_START_ID], device)

    # --- Axis 1A (HotpotQA N=30) on OG KVLink5 ---
    print("[Phase 2 · Axis 1A] HotpotQA (N=30) — Gold_KVLink5_Std & OG_KVLink5_Cached...", flush=True)
    rec_1a_og: dict[str, list[dict[str, Any]]] = {"A0b_gold_kvlink5_std": [], "A1_og_kvlink5_cached": []}
    for idx, item in enumerate(hqa_items):
        q_str = f"\nQuestion: {item['question']}\nAnswer concisely with ONLY the short answer.\n{ASSISTANT_HDR}"
        q_ids = tok(q_str, add_special_tokens=False)["input_ids"]
        gl_base = gold_logits_store["ax1a"][idx].to(device)

        # Standard contiguous prefill on KVLink5 weights
        full_str = SYSTEM_OG_KVLINK5 + "".join(f"Document [{i+1}](Title: {t}) {txt}\n" for i, (t, txt) in enumerate(item["docs"])) + q_str
        full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
        g_kv, g_logits, g_ms = forward_full_kv(model, full_ids, device)
        g_ans, g_gen, g_cut = greedy_decode_from_state(model, tok, g_logits, g_kv, len(full_ids), device, 64)
        rec_1a_og["A0b_gold_kvlink5_std"].append({"id": item["id"], "passed": best_subspan_em(g_ans, [item["answer"]]), "kl_vs_gold": round(kl_divergence(gl_base, g_logits), 4), "ttft_ms": round(g_ms, 2), "gen_tokens": g_gen, "cutoff": g_cut, "pred": g_ans[:120], "expected": item["answer"]})

        # Faithful Cached-Reuse OG KVLink5
        doc_kvs = [forward_full_kv(model, tok(f"Document [{i+1}](Title: {t}) {txt}\n", add_special_tokens=False)["input_ids"], device)[0] for i, (t, txt) in enumerate(item["docs"])]
        cr = og_kvlink5_cached_reuse_prefill(model, adapter, kv_sys_og, doc_kvs, q_ids, device)
        o_ans, o_gen, o_cut = greedy_decode_from_state(model, tok, cr["logits"], cr["kv"], cr["next_logical_pos"], device, 64)
        rec_1a_og["A1_og_kvlink5_cached"].append({"id": item["id"], "passed": best_subspan_em(o_ans, [item["answer"]]), "kl_vs_gold": round(kl_divergence(gl_base, cr["logits"]), 4), "kl_vs_own_gold": round(kl_divergence(g_logits, cr["logits"]), 4), "ttft_ms": round(cr["total_ttft_ms"], 2), "setup_ms": round(cr["setup_ms"], 2), "online_ms": round(cr["online_ms"], 2), "online_link_tokens": cr["online_link_tokens"], "gen_tokens": o_gen, "cutoff": o_cut, "pred": o_ans[:120], "expected": item["answer"]})

    for k, v in rec_1a_og.items():
        receipt["axis1_in_dist_4k"]["hotpotqa_30"][k] = summarize_arm(v)
    print("  [1A OG] " + " | ".join(f"{k}={receipt['axis1_in_dist_4k']['hotpotqa_30'][k]['pass_count']}/{len(hqa_items)} ({receipt['axis1_in_dist_4k']['hotpotqa_30'][k]['mean_ttft_ms']}ms)" for k in rec_1a_og), flush=True)

    # Helper for Workspace Code suites on OG KVLink5
    def run_code_suite_og(suite_key: str, files: list[tuple[str, str]], probes: list[dict[str, Any]]) -> dict[str, Any]:
        # Standard contiguous prefill on KVLink5 weights
        gold_prefix_str = SYSTEM_OG_KVLINK5 + "".join(f"Document [{i+1}](Title: {p}) {b}\n" for i, (p, b) in enumerate(files))
        gold_prefix_ids = tok(gold_prefix_str, add_special_tokens=False)["input_ids"]
        gold_prefix_kv, _, gold_pref_ms = forward_full_kv(model, gold_prefix_ids, device)

        # Precompute isolated doc KVs offline
        doc_kvs = [forward_full_kv(model, tok(f"Document [{i+1}](Title: {p}) {b}\n", add_special_tokens=False)["input_ids"], device)[0] for i, (p, b) in enumerate(files)]

        rec_std, rec_cached = [], []
        for idx, pr in enumerate(probes):
            gl_base = gold_logits_store[suite_key][idx].to(device)
            q_ids = tok(f"\nQuestion: {pr['question']}\n{ASSISTANT_HDR}", add_special_tokens=False)["input_ids"]

            # Standard KVLink5 weights
            gk, gl, gt_ms = forward_from_prefix(model, gold_prefix_kv, q_ids, len(gold_prefix_ids), device)
            ga, gg, gc_ = greedy_decode_from_state(model, tok, gl, gk, len(gold_prefix_ids) + len(q_ids), device, 256)
            rec_std.append({"id": pr["id"], "passed": grade_probe_exact(ga, pr["expected"]), "kl_vs_gold": round(kl_divergence(gl_base, gl), 4), "ttft_ms": round(gold_pref_ms + gt_ms, 2), "gen_tokens": gg, "cutoff": gc_, "pred": ga[:120], "expected": pr["expected"]})

            # Cached-reuse OG KVLink5
            cr = og_kvlink5_cached_reuse_prefill(model, adapter, kv_sys_og, doc_kvs, q_ids, device)
            oa, og_, oc_ = greedy_decode_from_state(model, tok, cr["logits"], cr["kv"], cr["next_logical_pos"], device, 256)
            rec_cached.append({"id": pr["id"], "passed": grade_probe_exact(oa, pr["expected"]), "kl_vs_gold": round(kl_divergence(gl_base, cr["logits"]), 4), "kl_vs_own_gold": round(kl_divergence(gl, cr["logits"]), 4), "ttft_ms": round(cr["total_ttft_ms"], 2), "setup_ms": round(cr["setup_ms"], 2), "online_ms": round(cr["online_ms"], 2), "online_link_tokens": cr["online_link_tokens"], "gen_tokens": og_, "cutoff": oc_, "pred": oa[:120], "expected": pr["expected"]})

        return {
            "A0b_gold_kvlink5_std": summarize_arm(rec_std),
            "A1_og_kvlink5_cached": summarize_arm(rec_cached, {"online_link_tokens": len(files) * OG_NUM_LINKS}),
        }

    # --- Axis 1B (5-doc code NIAH <= 4k) ---
    print("[Phase 2 · Axis 1B] 5-Doc Code NIAH (3.2k) on OG KVLink5...", flush=True)
    ax1b_og = run_code_suite_og("ax1b", ax1b_files, ax1b_probes)
    receipt["axis1_in_dist_4k"]["code_niah_5doc"].update(ax1b_og)
    print("  [1B OG] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in ax1b_og.items()), flush=True)

    # --- Axis 2 (Mid-Bus Edit Cascade M=5, M=20) on OG KVLink5 ---
    for M_edit, wl in ax2_workloads.items():
        print(f"[Phase 2 · Axis 2] Mid-Bus Edit Cascade M={M_edit} on OG KVLink5...", flush=True)
        edit_idx = wl["edit_idx"]
        v1_kvs = [forward_full_kv(model, tok(f"Document [{i+1}](Title: {p}) {b}\n", add_special_tokens=False)["input_ids"], device)[0] for i, (p, b) in enumerate(wl["files_v1"])]
        # Compute v1 links once so we have cached link_0 (valid) AND stale link_0..link_{M-1} (for Ugly-Twin control!)
        dummy_tail = tok("\n", add_special_tokens=False)["input_ids"]
        cr_v1 = og_kvlink5_cached_reuse_prefill(model, adapter, kv_sys_og, v1_kvs, dummy_tail, device)
        l_start, l_end = cr_v1["link_kv_slice"]
        # Link_0 sits at [l_start, l_start + 5) — remains valid since edit is at Doc #2 (slot 1)!
        link0_kv = slice_kv(cr_v1["kv"], l_start, l_start + OG_NUM_LINKS)
        # All v1 links (stale for slots >= 1) for Ugly-Twin stale-link test
        all_v1_links_kv = slice_kv(cr_v1["kv"], l_start, l_end)

        # Edit ONLY Doc #2 (slot 1)
        ep, eb = wl["files_v2"][edit_idx]
        e_ids = tok(f"Document [{edit_idx+1}](Title: {ep}) {eb}\n", add_special_tokens=False)["input_ids"]
        e_kv, _, e_recomp_ms = forward_full_kv(model, e_ids, device)
        v2_kvs = list(v1_kvs)
        v2_kvs[edit_idx] = e_kv

        og_cascade_recs, og_stale_recs = [], []
        for idx, pr in enumerate(wl["probes"]):
            gl_base = gold_logits_store[f"ax2_m{M_edit}"][idx].to(device)
            q_ids = tok(f"\nQuestion: {pr['question']}\n{ASSISTANT_HDR}", add_special_tokens=False)["input_ids"]

            # Faithful OG KVLink5 Cascade: keep link_0 cached, MUST recompute link_1..link_{M-1} = 5*(M-1) tokens!
            cr_c = og_kvlink5_cached_reuse_prefill(
                model, adapter, kv_sys_og, v2_kvs, q_ids, device,
                cached_prefix_links=(link0_kv, 1, [0]),
            )
            ca, cg, cc_ = greedy_decode_from_state(model, tok, cr_c["logits"], cr_c["kv"], cr_c["next_logical_pos"], device, 256)
            stale_leak_c = bool(pr.get("stale") and str(pr["stale"]).lower() in ca.lower() and not grade_probe_exact(ca, pr["expected"]))
            og_cascade_recs.append({"id": pr["id"], "passed": grade_probe_exact(ca, pr["expected"]), "stale_leak": stale_leak_c, "kl_vs_gold": round(kl_divergence(gl_base, cr_c["logits"]), 4), "ttft_ms": round(cr_c["total_ttft_ms"], 2), "cascaded_link_tokens": cr_c["online_link_tokens"], "gen_tokens": cg, "cutoff": cc_, "pred": ca[:120], "expected": pr["expected"]})

            # Ugly-Twin Stale-Link Control: skip cascading link_1..link_{M-1} (keep all v1 links!)
            cr_s = og_kvlink5_cached_reuse_prefill(
                model, adapter, kv_sys_og, v2_kvs, q_ids, device,
                cached_prefix_links=(all_v1_links_kv, M_edit, list(range(M_edit))),
            )
            sa, sg, sc_ = greedy_decode_from_state(model, tok, cr_s["logits"], cr_s["kv"], cr_s["next_logical_pos"], device, 256)
            stale_leak_s = bool(pr.get("stale") and str(pr["stale"]).lower() in sa.lower() and not grade_probe_exact(sa, pr["expected"]))
            og_stale_recs.append({"id": pr["id"], "passed": grade_probe_exact(sa, pr["expected"]), "stale_leak": stale_leak_s, "kl_vs_gold": round(kl_divergence(gl_base, cr_s["logits"]), 4), "ttft_ms": round(cr_s["total_ttft_ms"], 2), "gen_tokens": sg, "cutoff": sc_, "pred": sa[:120], "expected": pr["expected"]})

        receipt["axis2_midbus_edit_cascade"][f"M{M_edit}"]["A1_og_kvlink5_cascade"] = summarize_arm(og_cascade_recs, {
            "edited_doc_tokens": len(e_ids),
            "edit_recompile_ms": round(e_recomp_ms, 2),
            "cascaded_link_tokens": (M_edit - 1) * OG_NUM_LINKS,
            "stale_leak_count": sum(1 for r in og_cascade_recs if r.get("stale_leak")),
        })
        receipt["axis2_midbus_edit_cascade"][f"M{M_edit}"]["A1_ugly_twin_stale_links"] = summarize_arm(og_stale_recs, {
            "cascaded_link_tokens": 0,
            "stale_leak_count": sum(1 for r in og_stale_recs if r.get("stale_leak")),
        })
        print(f"  [Ax2 M={M_edit} OG] Cascade={receipt['axis2_midbus_edit_cascade'][f'M{M_edit}']['A1_og_kvlink5_cascade']['pass_count']}/12 (cascaded={(M_edit-1)*5}t) | StaleLinksUT={receipt['axis2_midbus_edit_cascade'][f'M{M_edit}']['A1_ugly_twin_stale_links']['pass_count']}/12 (leaks={receipt['axis2_midbus_edit_cascade'][f'M{M_edit}']['A1_ugly_twin_stale_links']['stale_leak_count']})", flush=True)

    # --- Axis 3A (Context Length Scaling 8k/16k/32k, M=8) on OG KVLink5 ---
    for sc, (f_sc, pr_sc) in ax3a_workloads.items():
        print(f"[Phase 2 · Axis 3A] Scaling {sc}t (M=8) on OG KVLink5...", flush=True)
        res_og = run_code_suite_og(f"ax3a_{sc}", f_sc, pr_sc)
        receipt["axis3_scaling"]["context_lengths"][str(sc)].update(res_og)
        print(f"  [3A {sc} OG] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in res_og.items()), flush=True)
        save_receipt(args.out, receipt)

    # --- Axis 3B (Slot Count Scaling M=12/24/44) on OG KVLink5 ---
    for M_sl, (f_sl, pr_sl) in ax3b_workloads.items():
        print(f"[Phase 2 · Axis 3B] Slot Scaling M={M_sl} on OG KVLink5...", flush=True)
        res_og = run_code_suite_og(f"ax3b_{M_sl}", f_sl, pr_sl)
        receipt["axis3_scaling"]["slot_counts"][f"M{M_sl}"].update(res_og)
        print(f"  [3B M={M_sl} OG] " + " | ".join(f"{k}={v['pass_count']}/{v['n']} ({v['mean_ttft_ms']}ms)" for k, v in res_og.items()), flush=True)
        save_receipt(args.out, receipt)

    # --- Axis 4 (GSM8K N=50 8-shot CoT) on OG KVLink5 ---
    print(f"[Phase 2 · Axis 4] GSM8K 8-shot CoT (N={len(raw_gsm)}) on OG KVLink5...", flush=True)
    gsm_prefix_ids = tok(
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        "Solve each math word problem step by step and end your answer with '#### <number>'.\n\n"
        + GSM8K_8SHOT,
        add_special_tokens=False,
    )["input_ids"]
    gsm_prefix_kv, _, _ = forward_full_kv(model, gsm_prefix_ids, device)
    gsm_og_recs: list[dict[str, Any]] = []
    for gi, row in enumerate(raw_gsm):
        gold_num = extract_gsm8k_number(row["answer"])
        q_suf = f"Q: {row['question'].strip()}\n{ASSISTANT_HDR}A:"
        q_ids = tok(q_suf, add_special_tokens=False)["input_ids"]
        gk, gl, gms = forward_from_prefix(model, gsm_prefix_kv, q_ids, len(gsm_prefix_ids), device)
        pred_txt, g_gen, g_cut = greedy_decode_from_state(model, tok, gl, gk, len(gsm_prefix_ids) + len(q_ids), device, 512)
        pred_num = extract_gsm8k_number(pred_txt)
        gsm_og_recs.append({"idx": gi, "passed": pred_num is not None and pred_num == gold_num, "pred": pred_num, "gold": gold_num, "gen_tokens": g_gen, "cutoff": g_cut, "ttft_ms": round(gms, 2)})

    receipt["axis4_gsm8k_retention"]["OG_KVLink5_Standard"] = summarize_arm(gsm_og_recs)
    base_recs = receipt["axis4_gsm8k_retention"]["Stock_Base_KVDeck_Backbone"]["probes"]
    b_only = sum(1 for rb, ro in zip(base_recs, gsm_og_recs) if rb["passed"] and not ro["passed"])
    c_only = sum(1 for rb, ro in zip(base_recs, gsm_og_recs) if ro["passed"] and not rb["passed"])
    receipt["axis4_gsm8k_retention"]["paired_comparison"] = {
        "n": len(raw_gsm),
        "base_pass": sum(1 for r in base_recs if r["passed"]),
        "og_kvlink5_pass": sum(1 for r in gsm_og_recs if r["passed"]),
        "delta_pp": round(
            receipt["axis4_gsm8k_retention"]["OG_KVLink5_Standard"]["pass_rate_pct"]
            - receipt["axis4_gsm8k_retention"]["Stock_Base_KVDeck_Backbone"]["pass_rate_pct"],
            2,
        ),
        "base_only_b": b_only,
        "og_only_c": c_only,
        "mcnemar_exact_p": round(exact_mcnemar_p(b_only, c_only), 4),
        "paper_table2_reference_3b": {"original": 77.2, "kvlink5": 70.5, "delta_pp": -6.7},
    }
    print(f"  [Ax4 OG GSM8K] {receipt['axis4_gsm8k_retention']['OG_KVLink5_Standard']['pass_count']}/{len(raw_gsm)} (delta={receipt['axis4_gsm8k_retention']['paired_comparison']['delta_pp']} pp, McNemar p={receipt['axis4_gsm8k_retention']['paired_comparison']['mcnemar_exact_p']})", flush=True)

    receipt["wall_s"] = round(time.perf_counter() - t_bench0, 2)
    save_receipt(args.out, receipt)
    unload_model(model)
    print(f"\n=== COMPLETE in {receipt['wall_s']}s -> {args.out} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

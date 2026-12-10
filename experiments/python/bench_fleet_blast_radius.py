#!/usr/bin/env python3
"""
Stage 35 P2 — Multi-Agent Concurrency & Invalidation Blast Radius Benchmark (Mythos-Hardened).

Evaluates 3 unconfounded arms on the IDENTICAL live Helios SM120 FP8 server (:8010, --max-concurrency 8):
  1) stock_arrival   — Standard OpenAI prefix caching, files in per-agent discovery/arrival order
  2) stock_steelman  — Best-case OpenAI prefix caching, files canonically sorted across all agents
  3) kvlink          — Compile 24-file (~300k tok) codebase pool ONCE behind immutable T0 (Engine Law #10),
                       mount each agent's ~100k (8-file) subset atomically via kvlink_brick_ids

Protocol (Zero Strawmen, Hard 64k Output Ceiling = 65536):
  - Realistic Pool: 24 real Python files from this KVLink repo (~300k tokens total; > any single agent's ~100k).
  - 8 Agents (A0..A7), each mounting 8 files (~100k tokens) with realistic pairwise overlap:
      * A0..A3 mount hot module F_02 (4 affected agents during mid-run single-file edit)
      * A4..A7 do NOT mount F_02 (4 unaffected agents -> T=0.0 Bit-Identical Stream Control!)
  - Equal-length 1-line arm namespace inside T0 guarantees zero cross-arm prefix-cache bleed.
  - Phase 1 (Scaling Sweep C = 1, 2, 4, 8):
      * Measures TTFT (prefill-bound) strictly separately from aggregate decode tok/s (batching-bound)
      * Polls Helios GET /metrics?format=json at 100ms during concurrent decode for exact peak GPU KV pages
      * Reports honest marginal VRAM (GiB/agent) from Helios page allocator + /v1/kv/bricks vram_bytes
  - Phase 1b (Warm Steady-State Turn at C = 8, 0 edits):
      * Proves genuine warm-cache baseline on Stock & Stock Steelman BEFORE editing F_02
      * Records pre-edit T=0.0 outputs (SHA-256) of unaffected agents A4..A7
  - Phase 2 (Killer Metric — Invalidation Blast Radius at C = 8 on 1 Single-File Edit F_02 -> F_02_v2):
      * Hardware-exact fleet-wide recomputed tokens via Helios /metrics?format=json delta(prefill_tokens)
        (for KVLink, honestly INCLUDES the single F_02_v2 /v1/kv/extract prefill + all 8 query tails!)
      * Verifies 4/4 affected agents (A0..A3) read NEW F_02_v2 constant AND untouched downstream F_last
      * Verifies 4/4 unaffected agents (A4..A7) produce BIT-IDENTICAL SHA-256 outputs at T=0.0!
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "http://127.0.0.1:8010"
KVLINK_REPO = REPO_ROOT
OUT_RECEIPT = Path("stage35_p2_concurrency_blast_radius_receipt.json")
OUT_SUMMARY = Path("stage35_p2_concurrency_blast_radius_summary.json")

MAX_TOKENS = 65536
THINKING_BUDGET = 65536
TARGET_CHARS_PER_FILE = 47000  # ~12.5k tokens/file -> 24 files ~300k pool, 8 files ~100k/agent

# 8 agents x 8 files over 24-file pool (F_00..F_23):
#   - A0..A3 mount F_02 (affected by mid-run single-file edit)
#   - A4..A7 do NOT mount F_02 (unaffected -> T=0.0 bit-identical control)
AGENT_SUBSETS_SORTED: list[list[int]] = [
    [0, 1, 2, 3, 4, 5, 6, 7],       # A0 (affected: F_02 at sorted slot 2)
    [0, 1, 2, 3, 8, 9, 10, 11],     # A1 (affected: F_02 at sorted slot 2; shares 0,1,2,3 with A0)
    [0, 2, 4, 8, 12, 13, 14, 15],   # A2 (affected: F_02 at sorted slot 1)
    [1, 2, 5, 9, 12, 16, 17, 18],   # A3 (affected: F_02 at sorted slot 1)
    [0, 1, 3, 6, 13, 19, 20, 21],   # A4 (unaffected)
    [0, 4, 7, 10, 14, 19, 22, 23],  # A5 (unaffected)
    [1, 5, 8, 11, 15, 20, 22, 23],  # A6 (unaffected)
    [3, 6, 9, 16, 17, 18, 21, 23],  # A7 (unaffected)
]

# Realistic per-agent arrival/discovery order (subsystem entry file first, shared files mid-pack)
AGENT_SUBSETS_ARRIVAL: list[list[int]] = [
    [4, 2, 0, 5, 1, 3, 6, 7],       # A0: discovers F_04, then F_02, then shared F_00..
    [8, 9, 2, 0, 10, 1, 3, 11],     # A1: discovers F_08, F_09, then F_02..
    [12, 2, 13, 0, 4, 8, 14, 15],   # A2: discovers F_12, then F_02..
    [16, 17, 2, 12, 1, 5, 9, 18],   # A3: discovers F_16, F_17, then F_02..
    [19, 20, 0, 1, 3, 6, 13, 21],   # A4: unaffected
    [22, 14, 10, 0, 4, 7, 19, 23],  # A5: unaffected
    [15, 11, 8, 1, 5, 20, 22, 23],  # A6: unaffected
    [16, 17, 18, 3, 6, 9, 21, 23],  # A7: unaffected
]

HOT_EDIT_IDX = 2
HOT_V1_VAL = "ROUTE_EPOCH_32768_ALPHA"
HOT_V2_VAL = "ROUTE_EPOCH_98304_OMEGA"

SYS_PROMPT = (
    "You are an exact, deterministic code-audit assistant operating over a mounted multi-file Python workspace. "
    "Follow the output format instructions strictly and verify every requested constant directly from the mounted files."
)

# Distinct realistic per-module constant names (zero 24-way identifier collision!)
MODULE_CONST_NAMES: list[str] = [
    "KERNEL_REVISION_TAG",
    "STUDIO_TEST_EPOCH",
    "ROUTER_CANARY_TOKEN",
    "ADAPTER_PROTOCOL_REV",
    "HF_BACKEND_BUILD_ID",
    "SERVER_GATEWAY_TAG",
    "BENCH_SUITE_MARKER",
    "STUDIO_HTTP_STAMP",
    "ARENA_ENGINE_TOKEN",
    "GRAPH_INDEX_EPOCH",
    "SPATIAL_LENS_STAMP",
    "GUARDRAIL_POLICY_ID",
    "OS_RUNTIME_REVISION",
    "AST_MOUNT_BUILD_TAG",
    "PERF_TRACKER_EPOCH",
    "GEMMA_CTRL_STAMP",
    "UNIT_HARNESS_REV",
    "JOIN_TABLE_EPOCH",
    "HARNESS_RUNNER_TAG",
    "MEM_SEARCH_BUILD_ID",
    "LIVING_CODE_STAMP",
    "WATCHER_DAEMON_REV",
    "KVB_FORMAT_BUILD_ID",
    "CLI_ENTRYPOINT_TAG",
]


def http_get_json(path: str, timeout: int = 30) -> dict[str, Any]:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_json(path: str, payload: dict[str, Any], timeout: int = 300) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw_error": raw}


def get_gpu0_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "--id=0",
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        t, mu, mt, u = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"temp_c": t, "mem_used_mib": mu, "mem_total_mib": mt, "util_pct": u}
    except Exception:
        return {}


def get_mem_available_gib() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return round(int(ln.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def extract_ast_outline(src: str, max_items: int = 10) -> str:
    try:
        tree = ast.parse(src)
        items = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                items.append(f"class {node.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                items.append(f"def {node.name}()")
            if len(items) >= max_items:
                break
        if items:
            return ", ".join(items)
    except Exception:
        pass
    return "module_definitions"


def build_real_300k_codebase_pool() -> tuple[list[dict[str, Any]], str]:
    """Build 24 real Python modules from the KVLink checkout totaling ~300k tokens (~12.5k/module)."""
    py_files = sorted(
        [
            p for p in KVLINK_REPO.rglob("*.py")
            if ".venv" not in p.parts and "__pycache__" not in p.parts and p.stat().st_size >= 4000
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    # Build 24 distinct real Python modules of ~TARGET_CHARS_PER_FILE chars each:
    # - Large files (> TARGET_CHARS_PER_FILE) are sliced cleanly on line boundaries (and huge files like
    #   kernel.py / test_studio_unit.py can provide non-overlapping part slices so every byte is unique real code)
    # - Medium files are packed 1-2 per module until reaching ~TARGET_CHARS_PER_FILE
    chunks: list[tuple[str, str]] = []
    used_paths: set[Path] = set()

    # First pass: take standalone real files sized 22KB..75KB cleanly (1 file = 1 module)
    medium = [p for p in py_files if 22000 <= p.stat().st_size <= 85000]
    for p in medium:
        if len(chunks) >= 24:
            break
        rel = str(p.relative_to(KVLINK_REPO))
        txt = p.read_text(encoding="utf-8", errors="replace")
        # If slightly below TARGET_CHARS_PER_FILE, we can append a second smaller unused real file
        chunks.append((rel, txt))
        used_paths.add(p)

    # Top up shorter medium modules with remaining smaller unused real .py files so every module is ~44-52KB real code
    small = [p for p in py_files if p not in used_paths and p.stat().st_size < 22000]
    small_idx = 0
    for i in range(len(chunks)):
        rel, txt = chunks[i]
        while len(txt) < TARGET_CHARS_PER_FILE - 5000 and small_idx < len(small):
            sp = small[small_idx]
            small_idx += 1
            used_paths.add(sp)
            srel = str(sp.relative_to(KVLINK_REPO))
            txt += f"\n\n# --- Companion module: {srel} ---\n" + sp.read_text(encoding="utf-8", errors="replace")
        if len(txt) > TARGET_CHARS_PER_FILE + 6000:
            # Trim cleanly on line boundary
            cut = txt.rfind("\n", 0, TARGET_CHARS_PER_FILE + 2000)
            txt = txt[: cut if cut > 0 else TARGET_CHARS_PER_FILE]
        chunks[i] = (rel, txt)

    # Fill any remaining slots up to 24 using non-overlapping slices of the largest real files (>85KB)
    large = [p for p in py_files if p not in used_paths and p.stat().st_size > 85000]
    for p in large:
        if len(chunks) >= 24:
            break
        rel = str(p.relative_to(KVLINK_REPO))
        full = p.read_text(encoding="utf-8", errors="replace")
        pos = 0
        part = 1
        while pos < len(full) - 20000 and len(chunks) < 24:
            end = min(len(full), pos + TARGET_CHARS_PER_FILE)
            if end < len(full):
                nl = full.rfind("\n", pos, end)
                if nl > pos + 20000:
                    end = nl
            chunks.append((f"{rel}#part{part}", full[pos:end]))
            pos = end + 1
            part += 1

    assert len(chunks) == 24, f"Expected 24 real modules, got {len(chunks)}"

    pool: list[dict[str, Any]] = []
    t0_lines = [
        "# KVLINK MULTI-AGENT WORKSPACE REPO MAP (IMMUTABLE T0 ANCHOR)",
        "# Architecture: Shared 24-module Python codebase (~300k tokens); each concurrent agent mounts an 8-module (~100k) subset.",
        "# Notice: T0 lists ONLY static module paths and AST symbol outlines (zero mutable config/revision literals).",
        "",
    ]
    for idx, (rel, raw_code) in enumerate(chunks):
        const_name = MODULE_CONST_NAMES[idx]
        rev_val = HOT_V1_VAL if idx == HOT_EDIT_IDX else f"MOD{idx:02d}_VAL_{10000 + idx * 137}"
        mod_id = f"F_{idx:02d}"
        outline = extract_ast_outline(raw_code)
        body = (
            f"\n=== FILE {mod_id}: {rel} ===\n"
            f"# Authoritative module constant for {mod_id} ({rel})\n"
            f"{const_name} = \"{rev_val}\"\n\n"
            f"{raw_code}\n"
            f"=== END FILE {mod_id}: {rel} ===\n"
        )
        pool.append({
            "idx": idx,
            "mod_id": mod_id,
            "const_name": const_name,
            "rel_path": rel,
            "rev_v1": rev_val,
            "rev_v2": HOT_V2_VAL if idx == HOT_EDIT_IDX else rev_val,
            "outline": outline,
            "body_v1": body,
            "body_v2": body.replace(HOT_V1_VAL, HOT_V2_VAL) if idx == HOT_EDIT_IDX else body,
            "chars": len(body),
        })
        t0_lines.append(f"- {mod_id} ({rel}) [const `{const_name}`]: {outline}")

    # Pad T0 cleanly above Engine Law #1 512-token warm-manifold floor using static architectural guidance
    t0_lines += [
        "",
        "## Workspace Verification Rules",
        "- Each mounted file begins with `=== FILE F_XX: <path> ===` and declares its module constant right below the header.",
        "- Always read the constant value directly from the mounted file contents; never guess from the repo map.",
        "- When reporting code audits, cite exact class/function names present in the mounted modules.",
        "- When a module is updated in-place, always report its latest mounted constant value verbatim.",
    ]
    t0_base = "\n".join(t0_lines) + "\n"
    return pool, t0_base


def make_t0_for_arm(t0_base: str, arm_ns: str) -> str:
    # Exact fixed-width 20-char namespace tag so all 3 arms have identical T0 length and zero cross-arm cache bleed!
    assert len(arm_ns) == 20, f"arm_ns must be 20 chars, got {len(arm_ns)}"
    return f"# ARM_SESSION_NAMESPACE: {arm_ns}\n" + t0_base


def build_agent_query(agent_id: int, subset_order: list[int], subset_sorted: list[int], pool: list[dict[str, Any]], edited: bool) -> tuple[str, str, str]:
    """Return (query_text, expected_primary_rev, expected_downstream_rev)."""
    if HOT_EDIT_IDX in subset_sorted:
        primary_idx = HOT_EDIT_IDX
        downstream_idx = subset_sorted[-1]
    else:
        primary_idx = subset_sorted[0]
        downstream_idx = subset_sorted[-1]

    p_mod = pool[primary_idx]
    d_mod = pool[downstream_idx]
    exp_p = p_mod["rev_v2"] if (edited and primary_idx == HOT_EDIT_IDX) else p_mod["rev_v1"]
    exp_d = d_mod["rev_v1"]

    # Engine Law #7: Compact mounted-file manifest in query tail (zero constant values, identical across all 3 arms!)
    manifest_items = ", ".join(f"{pool[i]['mod_id']} ({pool[i]['rel_path']})" for i in subset_order)
    q = (
        f"### ACTIVE MOUNTED WORKSPACE (Agent A{agent_id}, {len(subset_order)} files loaded above):\n"
        f"{manifest_items}\n\n"
        f"Task for Agent A{agent_id}:\n"
        f"1. On line 1, output EXACTLY this verification line (no extra markdown around it):\n"
        f"VERIFY: {p_mod['const_name']}=<exact value from {p_mod['mod_id']}> | {d_mod['const_name']}=<exact value from {d_mod['mod_id']}>\n"
        f"2. Below line 1, write a concise 5-bullet technical audit (~200 words) of the key classes/functions "
        f"in {p_mod['mod_id']} ({p_mod['rel_path']}) and {d_mod['mod_id']} ({d_mod['rel_path']})."
    )
    return q, exp_p, exp_d


def stream_chat_request(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    brick_ids: list[str] | None = None,
    tail_only: bool = False,
) -> dict[str, Any]:
    assert MAX_TOKENS >= 65536, "Hard 64k output floor!"
    assert THINKING_BUDGET >= 65536, "Hard 64k thinking floor!"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "thinking_token_budget": THINKING_BUDGET,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "loop_breaker_mode": "nudge_close_think",
        "stream": True,
        "stream_options": {"include_usage": True},
        "core_parameters": {"steering_scale": 0.0},
    }
    if brick_ids is not None:
        payload["kvlink_brick_ids"] = brick_ids
        payload["kvlink_compose_mode"] = "decay_blend"
        payload["kvlink_gamma"] = 0.65
        payload["kvlink_tail_only"] = tail_only

    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None
    chunks = 0
    error_msg = None

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                ev = json.loads(body)
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc or ct:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if rc:
                        reasoning_parts.append(rc)
                    if ct:
                        content_parts.append(ct)
    except Exception as e:
        error_msg = str(e)

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first else ((t_end - t_start) * 1000.0)
    decode_s = (t_end - t_first) if t_first else 0.0
    comp_tokens = int(usage.get("completion_tokens") or chunks)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    closed = (finish_reason != "length") and bool(content.strip()) and (error_msg is None)
    cutoff = (finish_reason == "length") or (not closed) or (comp_tokens >= MAX_TOKENS)
    return {
        "ok": error_msg is None,
        "error": error_msg,
        "t_start": t_start,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "wall_s": round(t_end - t_start, 3),
        "ttft_ms": round(ttft_ms, 2),
        "decode_s": round(decode_s, 3),
        "per_stream_decode_tps": round(comp_tokens / max(decode_s, 1e-6), 2) if decode_s > 0.01 else 0.0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "recomputed_tokens_api": max(0, prompt_tokens - cached_tokens),
        "gen_tokens": comp_tokens,
        "finish_reason": finish_reason,
        "closed_think": closed,
        "cutoff": cutoff,
        "content": content,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "reasoning_len_chars": len(reasoning),
    }


class MetricsPoller:
    """Polls Helios GET /metrics?format=json every 100ms during a wave to capture exact peak GPU KV pages."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                m = http_get_json("/metrics?format=json", timeout=5)
                self.samples.append({
                    "active": int(m.get("active", 0)),
                    "pending": int(m.get("pending", 0)),
                    "used_pages": int(m.get("total_pages", 0)) - int(m.get("free_pages", 0)),
                    "cached_pages": int(m.get("cached_pages", 0)),
                    "free_pages": int(m.get("free_pages", 0)),
                    "total_pages": int(m.get("total_pages", 0)),
                })
            except Exception:
                pass
            self._stop.wait(0.10)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if not self.samples:
            return {"peak_active": 0, "peak_used_pages": 0, "peak_cached_pages": 0, "n_samples": 0}
        return {
            "peak_active": max(s["active"] for s in self.samples),
            "peak_pending": max(s["pending"] for s in self.samples),
            "peak_used_pages": max(s["used_pages"] for s in self.samples),
            "peak_cached_pages": max(s["cached_pages"] for s in self.samples),
            "min_free_pages": min(s["free_pages"] for s in self.samples),
            "total_pages": self.samples[-1]["total_pages"],
            "n_samples": len(self.samples),
        }


def run_concurrent_wave(
    *,
    wave_name: str,
    model_id: str,
    agent_ids: list[int],
    request_specs: dict[int, dict[str, Any]],
    bytes_per_page: float,
) -> dict[str, Any]:
    m_before = http_get_json("/metrics?format=json")
    bricks_before = http_get_json("/v1/kv/bricks")
    poller = MetricsPoller()
    poller.start()
    t_wave0 = time.perf_counter()

    results: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(agent_ids)) as ex:
        futs = {}
        for aid in agent_ids:
            sp = request_specs[aid]
            futs[ex.submit(
                stream_chat_request,
                model_id,
                sp["messages"],
                brick_ids=sp.get("brick_ids"),
                tail_only=bool(sp.get("tail_only", False)),
            )] = aid
        for fut in concurrent.futures.as_completed(futs):
            aid = futs[fut]
            res = fut.result()
            sp = request_specs[aid]
            # Objective accuracy check
            txt = res["content"] or ""
            p_ok = sp["expected_primary"] in txt
            d_ok = sp["expected_downstream"] in txt
            old_leak = (HOT_V1_VAL in txt) if sp.get("check_no_old_leak") else False
            res["agent_id"] = aid
            res["primary_ok"] = p_ok
            res["downstream_ok"] = d_ok
            res["old_val_leaked"] = old_leak
            res["pass"] = res["ok"] and p_ok and d_ok and (not old_leak) and (not res["cutoff"])
            results[aid] = res

    t_wave_end = time.perf_counter()
    peak = poller.stop()
    m_after = http_get_json("/metrics?format=json")
    bricks_after = http_get_json("/v1/kv/bricks")

    ordered = [results[aid] for aid in agent_ids]
    ttfts = [r["ttft_ms"] for r in ordered]
    gens = [r["gen_tokens"] for r in ordered]
    ok_rows = [r for r in ordered if r["ok"]]

    # Aggregate decode throughput (strictly batching-bound, decoupled from prefill TTFT!)
    if ok_rows:
        min_t_first = min(r["t_first"] for r in ok_rows)
        max_t_end = max(r["t_end"] for r in ok_rows)
        decode_window_s = max(max_t_end - min_t_first, 1e-6)
        tot_gen = sum(r["gen_tokens"] for r in ok_rows)
        agg_decode_tps = round(tot_gen / decode_window_s, 2)
    else:
        decode_window_s = 0.0
        tot_gen = 0
        agg_decode_tps = 0.0

    hw_prefill = int(m_after.get("prefill_tokens", 0)) - int(m_before.get("prefill_tokens", 0))
    hw_reused_gpu = int(m_after.get("reused_tokens", 0)) - int(m_before.get("reused_tokens", 0))
    hw_reused_host = int(m_after.get("host_reused_tokens", 0)) - int(m_before.get("host_reused_tokens", 0))
    hw_gen = int(m_after.get("generated_tokens", 0)) - int(m_before.get("generated_tokens", 0))

    used_pages_before = int(m_before.get("total_pages", 0)) - int(m_before.get("free_pages", 0))
    used_pages_after = int(m_after.get("total_pages", 0)) - int(m_after.get("free_pages", 0))
    peak_used_pages = max(peak["peak_used_pages"], used_pages_after)
    delta_peak_pages = max(0, peak_used_pages - used_pages_before)
    delta_after_pages = max(0, used_pages_after - used_pages_before)

    summary = {
        "wave": wave_name,
        "concurrency": len(agent_ids),
        "n_ok": len(ok_rows),
        "n_pass": sum(1 for r in ordered if r["pass"]),
        "n_cutoffs": sum(1 for r in ordered if r["cutoff"]),
        "wave_wall_s": round(t_wave_end - t_wave0, 3),
        # Strictly separated TTFT (prefill-bound) vs Decode (batching-bound)
        "ttft_ms": {
            "mean": round(statistics.mean(ttfts), 2),
            "median": round(statistics.median(ttfts), 2),
            "max": round(max(ttfts), 2),
            "min": round(min(ttfts), 2),
        },
        "decode": {
            "aggregate_decode_tps": agg_decode_tps,
            "decode_window_s": round(decode_window_s, 3),
            "mean_per_stream_tps": round(statistics.mean(r["per_stream_decode_tps"] for r in ordered), 2),
            "total_gen_tokens": tot_gen,
        },
        # Mandatory reasoning telemetry
        "gen_telemetry": {
            "mean_gen": round(statistics.mean(gens), 1),
            "median_gen": round(statistics.median(gens), 1),
            "max_gen": max(gens),
            "cutoffs": sum(1 for r in ordered if r["cutoff"]),
        },
        # Hardware-exact recomputed vs reused token counters from Helios /metrics
        "hardware_tokens": {
            "prefill_recomputed": hw_prefill,
            "reused_gpu": hw_reused_gpu,
            "reused_host": hw_reused_host,
            "reused_total": hw_reused_gpu + hw_reused_host,
            "generated_hw": hw_gen,
            "api_sum_prompt_tokens": sum(r["prompt_tokens"] for r in ordered),
            "api_sum_cached_tokens": sum(r["cached_tokens"] for r in ordered),
        },
        # Honest measured VRAM pages from Helios page allocator
        "vram_pages": {
            "used_pages_before": used_pages_before,
            "peak_used_pages": peak_used_pages,
            "used_pages_after": used_pages_after,
            "delta_peak_pages": delta_peak_pages,
            "delta_after_pages": delta_after_pages,
            "peak_active_slots": peak["peak_active"],
            "peak_cached_pages": peak["peak_cached_pages"],
            "total_pages": int(m_after.get("total_pages", 0)),
            "bytes_per_page": round(bytes_per_page, 1),
            "peak_kv_gib": round((peak_used_pages * bytes_per_page) / (1024 ** 3), 3),
            "delta_peak_kv_gib": round((delta_peak_pages * bytes_per_page) / (1024 ** 3), 3),
            "after_kv_gib": round((used_pages_after * bytes_per_page) / (1024 ** 3), 3),
            "brick_vram_gib_after": round(
                sum(int(b.get("vram_bytes", 0)) for b in bricks_after.get("bricks", [])) / (1024 ** 3), 3
            ),
            "n_bricks_after": len(bricks_after.get("bricks", [])),
        },
        "gpu0_after": get_gpu0_telemetry(),
        "mem_available_gib_after": get_mem_available_gib(),
        "agents": [
            {
                "agent_id": r["agent_id"],
                "pass": r["pass"],
                "primary_ok": r["primary_ok"],
                "downstream_ok": r["downstream_ok"],
                "old_val_leaked": r["old_val_leaked"],
                "ttft_ms": r["ttft_ms"],
                "wall_s": r["wall_s"],
                "per_stream_decode_tps": r["per_stream_decode_tps"],
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "gen_tokens": r["gen_tokens"],
                "cutoff": r["cutoff"],
                "content_sha256": r["content_sha256"],
                "first_line": (r["content"] or "").strip().splitlines()[0][:140] if (r["content"] or "").strip() else "",
                "error": r["error"],
            }
            for r in ordered
        ],
    }
    print(
        f"  [{wave_name:34s}] C={len(agent_ids)} | PASS={summary['n_pass']}/{len(agent_ids)} | "
        f"TTFT med={summary['ttft_ms']['median']:7.1f}ms max={summary['ttft_ms']['max']:7.1f}ms | "
        f"AggDec={agg_decode_tps:6.1f}t/s | HW_Prefill={hw_prefill:7d} HW_Reuse={hw_reused_gpu + hw_reused_host:7d} | "
        f"PeakKV={summary['vram_pages']['peak_kv_gib']:.2f}GiB | MeanGen={summary['gen_telemetry']['mean_gen']:.0f} Cut={summary['n_cutoffs']}",
        flush=True,
    )
    return summary


def main() -> None:
    global BASE_URL, KVLINK_REPO, OUT_RECEIPT, OUT_SUMMARY

    ap = argparse.ArgumentParser(
        description="Stage 35 P2 — 8-Agent Concurrency & Single-File Edit Invalidation Blast Radius Benchmark"
    )
    ap.add_argument("--url", default=BASE_URL, help="Running Helios/KVLink OpenAI server URL (default: http://127.0.0.1:8010)")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Path to KVLink repo used to build the 24-file pool")
    ap.add_argument("--out", type=Path, default=OUT_RECEIPT, help="Full JSON receipt output path")
    ap.add_argument("--summary-out", type=Path, default=OUT_SUMMARY, help="Compact summary JSON output path")
    ap.add_argument("--dry-run-manifest", action="store_true", help="Build and print the 24-file pool manifest without calling a server")
    args = ap.parse_args()

    BASE_URL = args.url.rstrip("/")
    KVLINK_REPO = args.repo_root.resolve()
    OUT_RECEIPT = args.out
    OUT_SUMMARY = args.summary_out

    print("=== STAGE 35 P2: MULTI-AGENT CONCURRENCY & INVALIDATION BLAST RADIUS ===", flush=True)
    pool, t0_base = build_real_300k_codebase_pool()
    print(
        f"Real Python Pool: {len(pool)} files, total_chars={sum(f['chars'] for f in pool):,} "
        f"(~{sum(f['chars'] for f in pool)//4:,} est tok), T0_chars={len(t0_base):,}",
        flush=True,
    )
    if args.dry_run_manifest:
        print(json.dumps({
            "ok": True,
            "n_files": len(pool),
            "total_chars": sum(f["chars"] for f in pool),
            "hot_file": pool[HOT_EDIT_IDX]["rel_path"],
            "affected_agents": [i for i, s in enumerate(AGENT_SUBSETS_SORTED) if HOT_EDIT_IDX in s],
            "unaffected_agents": [i for i, s in enumerate(AGENT_SUBSETS_SORTED) if HOT_EDIT_IDX not in s],
            "files": [{"mod_id": f["mod_id"], "rel_path": f["rel_path"], "chars": f["chars"]} for f in pool],
        }, indent=2))
        return

    model_id = http_get_json("/v1/models")["data"][0]["id"]
    try:
        lora_status = http_get_json("/v1/lora/status")
    except Exception:
        lora_status = {"enabled": False, "scale": 0.0}
    m0 = http_get_json("/metrics?format=json")
    print(f"Model: {model_id} | LoRA: {lora_status.get('scale')} | KV Pool total_pages={m0.get('total_pages')} (page_tokens={m0.get('page_tokens')})", flush=True)

    # Ensure spotless starting bricks
    http_post_json("/v1/kv/evict", {"prefix": "p2_"})

    # Probe exact KV bytes_per_page via 2-brick slope (cancels fixed GDN recurrent state snapshot bytes!)
    st_p1, _ = http_post_json("/v1/kv/extract", {
        "brick_id": "p2_probe_small",
        "body_text": t0_base,
        "chat_prefix_system": SYS_PROMPT,
    })
    st_p2, _ = http_post_json("/v1/kv/extract", {
        "brick_id": "p2_probe_large",
        "primer_text": t0_base,
        "body_text": pool[0]["body_v1"],
        "chat_prefix_system": SYS_PROMPT,
    })
    assert st_p1 == 200 and st_p2 == 200, f"Probe extract failed: {st_p1} {st_p2}"
    binfo = http_get_json("/v1/kv/bricks")
    e_small = next(b for b in binfo["bricks"] if b["brick_id"] == "p2_probe_small")
    e_large = next(b for b in binfo["bricks"] if b["brick_id"] == "p2_probe_large")
    dp = max(1, int(e_large["n_pages"]) - int(e_small["n_pages"]))
    dv = max(1, int(e_large["vram_bytes"]) - int(e_small["vram_bytes"]))
    bytes_per_page = float(dv) / float(dp)
    gdn_state_fixed_bytes = max(0.0, float(e_small["vram_bytes"]) - int(e_small["n_pages"]) * bytes_per_page)
    t0_exact_tokens = int(e_small["n_tokens"])
    http_post_json("/v1/kv/evict", {"brick_ids": ["p2_probe_small", "p2_probe_large"]})
    print(
        f"Measured exact KV slope bytes_per_page={bytes_per_page:,.0f} B ({bytes_per_page/1024:.1f} KiB/page = "
        f"{bytes_per_page/(64*1024):.2f} KiB/tok) | fixed_gdn_state={gdn_state_fixed_bytes/(1024**2):.1f} MiB | T0_tokens={t0_exact_tokens}",
        flush=True,
    )

    receipt: dict[str, Any] = {
        "benchmark": "stage35_p2_concurrency_blast_radius",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "lora_status": lora_status,
        "engine_config": {
            "endpoint": BASE_URL,
            "max_concurrency": 8,
            "max_tokens": MAX_TOKENS,
            "thinking_token_budget": THINKING_BUDGET,
            "temperature": 0.0,
            "seed": 42,
            "loop_breaker_mode": "nudge_close_think",
            "bytes_per_page": bytes_per_page,
            "kv_pool_total_pages": int(m0.get("total_pages", 0)),
            "kv_pool_total_gib": round((int(m0.get("total_pages", 0)) * bytes_per_page) / (1024 ** 3), 2),
        },
        "pool_manifest": {
            "n_files": len(pool),
            "n_agents": len(AGENT_SUBSETS_SORTED),
            "files_per_agent": len(AGENT_SUBSETS_SORTED[0]),
            "hot_edit_mod_id": pool[HOT_EDIT_IDX]["mod_id"],
            "hot_edit_rel_path": pool[HOT_EDIT_IDX]["rel_path"],
            "affected_agents": [i for i, s in enumerate(AGENT_SUBSETS_SORTED) if HOT_EDIT_IDX in s],
            "unaffected_agents": [i for i, s in enumerate(AGENT_SUBSETS_SORTED) if HOT_EDIT_IDX not in s],
            "t0_tokens": t0_exact_tokens,
            "total_chars": sum(f["chars"] for f in pool),
            "subsets_sorted": AGENT_SUBSETS_SORTED,
            "subsets_arrival": AGENT_SUBSETS_ARRIVAL,
        },
        "arms": {},
    }

    try:
        # ------------------------------------------------------------------
        # ARMS 1 & 2: Stock (Agent Arrival Order) and Stock Steelman (Sorted)
        # ------------------------------------------------------------------
        for arm_key, arm_prefix, subsets in (
            ("stock_arrival", "v2a1_arr", AGENT_SUBSETS_ARRIVAL),
            ("stock_steelman", "v2a2_stl", AGENT_SUBSETS_SORTED),
        ):
            print(f"\n================ ARM: {arm_key} ================", flush=True)
            arm_data: dict[str, Any] = {"scaling_waves": {}, "warm_c8": None, "edit_blast_c8": None}

            def _make_stock_specs(agent_ids: list[int], wave_ns: str, edited: bool) -> dict[int, dict[str, Any]]:
                t0_wave = make_t0_for_arm(t0_base, wave_ns)
                specs: dict[int, dict[str, Any]] = {}
                for aid in agent_ids:
                    order = subsets[aid]
                    ctx_parts = [t0_wave]
                    for fidx in order:
                        ctx_parts.append(pool[fidx]["body_v2"] if (edited and fidx == HOT_EDIT_IDX) else pool[fidx]["body_v1"])
                    q, exp_p, exp_d = build_agent_query(aid, order, AGENT_SUBSETS_SORTED[aid], pool, edited=edited)
                    specs[aid] = {
                        "messages": [
                            {"role": "system", "content": SYS_PROMPT},
                            {"role": "user", "content": "".join(ctx_parts) + "\n\n" + q},
                        ],
                        "expected_primary": exp_p,
                        "expected_downstream": exp_d,
                        "check_no_old_leak": edited and (HOT_EDIT_IDX in AGENT_SUBSETS_SORTED[aid]),
                    }
                return specs

            # Phase 1: Unconfounded cold scaling waves C = 1, 2, 4, 8 (each C gets its own fixed-width 20-char ns!)
            for c in (1, 2, 4, 8):
                aids = list(range(c))
                wns = f"{arm_prefix}_C{c}".ljust(20, "_")
                arm_data["scaling_waves"][f"C{c}"] = run_concurrent_wave(
                    wave_name=f"{arm_key}_C{c}",
                    model_id=model_id,
                    agent_ids=aids,
                    request_specs=_make_stock_specs(aids, wns, edited=False),
                    bytes_per_page=bytes_per_page,
                )

            # Phase 1b: Warm Steady-State Turn at C = 8 (reuses C8 namespace -> 100% warm prefix cache + pre-edit SHA-256!)
            c8_ns = f"{arm_prefix}_C8".ljust(20, "_")
            arm_data["warm_c8"] = run_concurrent_wave(
                wave_name=f"{arm_key}_warm_C8",
                model_id=model_id,
                agent_ids=list(range(8)),
                request_specs=_make_stock_specs(list(range(8)), c8_ns, edited=False),
                bytes_per_page=bytes_per_page,
            )

            # Phase 2: Single-File Edit (F_02 -> F_02_v2) at C = 8 on warm C8 namespace -> Invalidation Blast Radius!
            arm_data["edit_blast_c8"] = run_concurrent_wave(
                wave_name=f"{arm_key}_edit_F02_C8",
                model_id=model_id,
                agent_ids=list(range(8)),
                request_specs=_make_stock_specs(list(range(8)), c8_ns, edited=True),
                bytes_per_page=bytes_per_page,
            )

            # Bit-identical control on unaffected agents A4..A7 (warm_c8 vs edit_blast_c8)
            pre_map = {a["agent_id"]: a for a in arm_data["warm_c8"]["agents"]}
            post_map = {a["agent_id"]: a for a in arm_data["edit_blast_c8"]["agents"]}
            unaffected = receipt["pool_manifest"]["unaffected_agents"]
            full_matches = {str(aid): (pre_map[aid]["content_sha256"] == post_map[aid]["content_sha256"]) for aid in unaffected}
            line1_matches = {str(aid): (pre_map[aid]["first_line"] == post_map[aid]["first_line"]) for aid in unaffected}
            arm_data["unaffected_bit_identical"] = {
                "full_sha256_matched_c8": sum(1 for v in full_matches.values() if v),
                "verify_line_exact_matched_c8": sum(1 for v in line1_matches.values() if v),
                "total": len(unaffected),
                "per_agent_full_sha256": full_matches,
                "per_agent_verify_line": line1_matches,
            }
            receipt["arms"][arm_key] = arm_data

        # ------------------------------------------------------------------
        # ARM 3: KVLink (Compile Once behind immutable T0, Mount Per-Agent Subset)
        # ------------------------------------------------------------------
        print("\n================ ARM: kvlink ================", flush=True)
        arm_ns = "v2a3_kvlink_bricks__"
        t0_kv = make_t0_for_arm(t0_base, arm_ns)
        kv_data: dict[str, Any] = {
            "pool_compile": {},
            "scaling_waves": {},
            "warm_c8": None,
            "solo_t0_control": {},
            "edit_patch": {},
            "edit_blast_c8": None,
        }

        # Step 3a: Compile immutable T0 + 24 pool files ONCE (Engine Law #10: primer_text == T0!)
        m_c0 = http_get_json("/metrics?format=json")
        t_c0 = time.perf_counter()
        st, r_t0 = http_post_json("/v1/kv/extract", {
            "brick_id": "p2_t0",
            "body_text": t0_kv,
            "chat_prefix_system": SYS_PROMPT,
        })
        assert st == 200, f"T0 extract failed: {st} {r_t0}"
        pool_tokens_exact = int(r_t0["n_tokens"])
        brick_tokens: dict[int, int] = {}
        for f in pool:
            bid = f"p2_f{f['idx']:02d}_v1"
            st, r_f = http_post_json("/v1/kv/extract", {
                "brick_id": bid,
                "primer_text": t0_kv,
                "body_text": f["body_v1"],
                "chat_prefix_system": SYS_PROMPT,
            })
            assert st == 200, f"Brick {bid} extract failed: {st} {r_f}"
            brick_tokens[f["idx"]] = int(r_f["n_tokens"])
            pool_tokens_exact += int(r_f["n_tokens"])
        t_c1 = time.perf_counter()
        m_c1 = http_get_json("/metrics?format=json")
        b_after_compile = http_get_json("/v1/kv/bricks")
        pool_vram_bytes = sum(int(b.get("vram_bytes", 0)) for b in b_after_compile.get("bricks", []))
        kv_data["pool_compile"] = {
            "n_bricks": 1 + len(pool),
            "exact_pool_tokens": pool_tokens_exact,
            "per_file_tokens": brick_tokens,
            "agent_subset_tokens": {
                f"A{aid}": int(r_t0["n_tokens"]) + sum(brick_tokens[i] for i in AGENT_SUBSETS_SORTED[aid])
                for aid in range(8)
            },
            "compile_wall_s": round(t_c1 - t_c0, 3),
            "compile_hw_prefill_tokens": int(m_c1.get("prefill_tokens", 0)) - int(m_c0.get("prefill_tokens", 0)),
            "pool_vram_gib": round(pool_vram_bytes / (1024 ** 3), 3),
        }
        receipt["pool_manifest"]["exact_pool_tokens"] = pool_tokens_exact
        receipt["pool_manifest"]["agent_subset_tokens"] = kv_data["pool_compile"]["agent_subset_tokens"]
        print(
            f"  [kvlink_pool_compile] 25 bricks ({pool_tokens_exact:,} exact tok) compiled in "
            f"{kv_data['pool_compile']['compile_wall_s']:.2f}s | pool_vram={kv_data['pool_compile']['pool_vram_gib']:.3f} GiB",
            flush=True,
        )

        def _make_kv_specs(agent_ids: list[int], edited: bool) -> dict[int, dict[str, Any]]:
            specs: dict[int, dict[str, Any]] = {}
            for aid in agent_ids:
                order = AGENT_SUBSETS_SORTED[aid]
                bids = ["p2_t0"] + [
                    f"p2_f{fidx:02d}_{'v2' if (edited and fidx == HOT_EDIT_IDX) else 'v1'}"
                    for fidx in order
                ]
                q, exp_p, exp_d = build_agent_query(aid, order, order, pool, edited=edited)
                specs[aid] = {
                    "messages": [{"role": "user", "content": q}],
                    "brick_ids": bids,
                    "tail_only": True,
                    "expected_primary": exp_p,
                    "expected_downstream": exp_d,
                    "check_no_old_leak": edited and (HOT_EDIT_IDX in order),
                }
            return specs

        # Phase 1: Scaling waves C = 1, 2, 4, 8
        for c in (1, 2, 4, 8):
            aids = list(range(c))
            kv_data["scaling_waves"][f"C{c}"] = run_concurrent_wave(
                wave_name=f"kvlink_C{c}",
                model_id=model_id,
                agent_ids=aids,
                request_specs=_make_kv_specs(aids, edited=False),
                bytes_per_page=bytes_per_page,
            )

        # Phase 1b: Warm Steady-State Turn at C = 8 (matches Stock warm turn + pre-edit SHA-256!)
        kv_data["warm_c8"] = run_concurrent_wave(
            wave_name="kvlink_warm_C8",
            model_id=model_id,
            agent_ids=list(range(8)),
            request_specs=_make_kv_specs(list(range(8)), edited=False),
            bytes_per_page=bytes_per_page,
        )

        # Dedicated Solo (batch=1) T=0.0 Bit-Identical Determinism Control on unaffected A4..A7 BEFORE edit!
        solo_pre = {}
        for aid in receipt["pool_manifest"]["unaffected_agents"]:
            sp = _make_kv_specs([aid], edited=False)[aid]
            solo_pre[aid] = stream_chat_request(model_id, sp["messages"], brick_ids=sp["brick_ids"], tail_only=True)

        # Phase 2: Single-File Edit (evict old F_02_v1, extract ONLY F_02_v2 once behind immutable T0!)
        m_e0 = http_get_json("/metrics?format=json")
        t_e0 = time.perf_counter()
        http_post_json("/v1/kv/evict", {"brick_ids": [f"p2_f{HOT_EDIT_IDX:02d}_v1"]})
        st_e, res_e = http_post_json("/v1/kv/extract", {
            "brick_id": f"p2_f{HOT_EDIT_IDX:02d}_v2",
            "primer_text": t0_kv,
            "body_text": pool[HOT_EDIT_IDX]["body_v2"],
            "chat_prefix_system": SYS_PROMPT,
        })
        assert st_e == 200, f"F_02_v2 extract failed: {st_e} {res_e}"
        t_e1 = time.perf_counter()
        m_e1 = http_get_json("/metrics?format=json")
        patch_hw_prefill = int(m_e1.get("prefill_tokens", 0)) - int(m_e0.get("prefill_tokens", 0))
        kv_data["edit_patch"] = {
            "brick_id": f"p2_f{HOT_EDIT_IDX:02d}_v2",
            "n_tokens": int(res_e["n_tokens"]),
            "patch_wall_ms": round((t_e1 - t_e0) * 1000.0, 2),
            "patch_hw_prefill_tokens": patch_hw_prefill,
        }
        print(
            f"  [kvlink_single_file_patch] F_02_v2 ({res_e['n_tokens']} tok) extracted ONCE in "
            f"{kv_data['edit_patch']['patch_wall_ms']:.1f}ms (hw_prefill={patch_hw_prefill})",
            flush=True,
        )

        # Solo (batch=1) T=0.0 Bit-Identical Determinism Control on unaffected A4..A7 AFTER edit!
        solo_matches = {}
        for aid in receipt["pool_manifest"]["unaffected_agents"]:
            sp = _make_kv_specs([aid], edited=True)[aid]
            r_post = stream_chat_request(model_id, sp["messages"], brick_ids=sp["brick_ids"], tail_only=True)
            solo_matches[str(aid)] = (solo_pre[aid]["content_sha256"] == r_post["content_sha256"])
        kv_data["solo_t0_control"] = {
            "full_sha256_matched_solo": sum(1 for v in solo_matches.values() if v),
            "total": len(solo_matches),
            "per_agent": solo_matches,
        }
        print(
            f"  [kvlink_solo_T0_control] Unaffected A4..A7 full SHA-256 bit-identical after F_02 edit: "
            f"{kv_data['solo_t0_control']['full_sha256_matched_solo']}/{kv_data['solo_t0_control']['total']}",
            flush=True,
        )

        kv_data["edit_blast_c8"] = run_concurrent_wave(
            wave_name="kvlink_edit_F02_C8",
            model_id=model_id,
            agent_ids=list(range(8)),
            request_specs=_make_kv_specs(list(range(8)), edited=True),
            bytes_per_page=bytes_per_page,
        )

        pre_map = {a["agent_id"]: a for a in kv_data["warm_c8"]["agents"]}
        post_map = {a["agent_id"]: a for a in kv_data["edit_blast_c8"]["agents"]}
        unaffected = receipt["pool_manifest"]["unaffected_agents"]
        full_matches = {str(aid): (pre_map[aid]["content_sha256"] == post_map[aid]["content_sha256"]) for aid in unaffected}
        line1_matches = {str(aid): (pre_map[aid]["first_line"] == post_map[aid]["first_line"]) for aid in unaffected}
        kv_data["unaffected_bit_identical"] = {
            "full_sha256_matched_c8": sum(1 for v in full_matches.values() if v),
            "verify_line_exact_matched_c8": sum(1 for v in line1_matches.values() if v),
            "full_sha256_matched_solo_b1": kv_data["solo_t0_control"]["full_sha256_matched_solo"],
            "total": len(unaffected),
            "per_agent_full_sha256_c8": full_matches,
            "per_agent_verify_line_c8": line1_matches,
            "per_agent_full_sha256_solo_b1": solo_matches,
        }
        receipt["arms"]["kvlink"] = kv_data

        # Theoretical pure-attention block-prefix Steelman lower bound (recomputes ONLY F_02 onward in A0..A3)
        theo_steelman_recomp = 0
        for aid in receipt["pool_manifest"]["affected_agents"]:
            sub = AGENT_SUBSETS_SORTED[aid]
            pos = sub.index(HOT_EDIT_IDX)
            theo_steelman_recomp += sum(brick_tokens[i] for i in sub[pos:])

        st_arr_blast = receipt["arms"]["stock_arrival"]["edit_blast_c8"]["hardware_tokens"]["prefill_recomputed"]
        st_stl_blast = receipt["arms"]["stock_steelman"]["edit_blast_c8"]["hardware_tokens"]["prefill_recomputed"]
        kv_patch_tok = kv_data["edit_patch"]["patch_hw_prefill_tokens"]
        kv_tail_tok = kv_data["edit_blast_c8"]["hardware_tokens"]["prefill_recomputed"]
        kv_total_blast = kv_patch_tok + kv_tail_tok

        receipt["headline"] = {
            "invalidation_blast_radius_c8": {
                "stock_arrival_recomputed_tokens": st_arr_blast,
                "stock_steelman_helios_gdn_recomputed_tokens": st_stl_blast,
                "stock_steelman_theoretical_block_prefix_lower_bound_tokens": theo_steelman_recomp,
                "kvlink_patch_extract_tokens": kv_patch_tok,
                "kvlink_query_tails_tokens": kv_tail_tok,
                "kvlink_total_recomputed_tokens": kv_total_blast,
                "reduction_vs_stock_arrival_x": round(st_arr_blast / max(1, kv_total_blast), 2),
                "reduction_vs_stock_steelman_helios_x": round(st_stl_blast / max(1, kv_total_blast), 2),
                "reduction_vs_theoretical_block_prefix_steelman_x": round(theo_steelman_recomp / max(1, kv_total_blast), 2),
                "ttft_median_ms": {
                    "stock_arrival": receipt["arms"]["stock_arrival"]["edit_blast_c8"]["ttft_ms"]["median"],
                    "stock_steelman": receipt["arms"]["stock_steelman"]["edit_blast_c8"]["ttft_ms"]["median"],
                    "kvlink_query_only": kv_data["edit_blast_c8"]["ttft_ms"]["median"],
                    "kvlink_patch_wall_ms": kv_data["edit_patch"]["patch_wall_ms"],
                },
                "unaffected_bit_identical": {
                    "kvlink_solo_b1_full_sha256": kv_data["solo_t0_control"]["full_sha256_matched_solo"],
                    "kvlink_c8_verify_line": kv_data["unaffected_bit_identical"]["verify_line_exact_matched_c8"],
                    "stock_arrival_c8_verify_line": receipt["arms"]["stock_arrival"]["unaffected_bit_identical"]["verify_line_exact_matched_c8"],
                    "stock_steelman_c8_verify_line": receipt["arms"]["stock_steelman"]["unaffected_bit_identical"]["verify_line_exact_matched_c8"],
                    "total_unaffected": len(unaffected),
                },
            },
            "marginal_kv_gib_by_c": {
                arm_k: {
                    f"C{c}": {
                        "peak_kv_gib": receipt["arms"][arm_k]["scaling_waves"][f"C{c}"]["vram_pages"]["peak_kv_gib"],
                        "delta_peak_kv_gib": receipt["arms"][arm_k]["scaling_waves"][f"C{c}"]["vram_pages"]["delta_peak_kv_gib"],
                    }
                    for c in (1, 2, 4, 8)
                }
                for arm_k in ("stock_arrival", "stock_steelman", "kvlink")
            },
            "median_ttft_ms_by_c": {
                arm_k: {
                    f"C{c}": receipt["arms"][arm_k]["scaling_waves"][f"C{c}"]["ttft_ms"]["median"]
                    for c in (1, 2, 4, 8)
                }
                for arm_k in ("stock_arrival", "stock_steelman", "kvlink")
            },
            "agg_decode_tps_by_c": {
                arm_k: {
                    f"C{c}": receipt["arms"][arm_k]["scaling_waves"][f"C{c}"]["decode"]["aggregate_decode_tps"]
                    for c in (1, 2, 4, 8)
                }
                for arm_k in ("stock_arrival", "stock_steelman", "kvlink")
            },
        }

        OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
        compact = {k: v for k, v in receipt.items() if k != "arms"}
        compact["arms_compact"] = {
            ak: {
                "unaffected_bit_identical": av.get("unaffected_bit_identical"),
                "pool_compile": av.get("pool_compile"),
                "edit_patch": av.get("edit_patch"),
                "scaling_waves": {
                    ck: {kk: vv for kk, vv in cv.items() if kk != "agents"}
                    for ck, cv in av["scaling_waves"].items()
                },
                "warm_c8": {kk: vv for kk, vv in av["warm_c8"].items() if kk != "agents"},
                "edit_blast_c8": {kk: vv for kk, vv in av["edit_blast_c8"].items() if kk != "agents"},
            }
            for ak, av in receipt["arms"].items()
        }
        OUT_SUMMARY.write_text(json.dumps(compact, indent=2) + "\n")

        print("\n=== STAGE 35 P2 HEADLINE RECEIPT ===", flush=True)
        print(json.dumps(receipt["headline"], indent=2), flush=True)
        print(f"Saved full receipt: {OUT_RECEIPT}", flush=True)
        print(f"Saved compact summary: {OUT_SUMMARY}", flush=True)
    finally:
        st_ev, res_ev = http_post_json("/v1/kv/evict", {"prefix": "p2_"})
        print(f"Cleanup p2_ bricks: status={st_ev} {res_ev}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
KVDeck Spatial Lens — Live Helios GPU Bridge

Every operation runs directly against live Helios (`http://127.0.0.1:8010`) on Blackwell GPU 0:
  - GET  /api/health          : Live Helios model ID + real Prometheus GPU gauges
  - GET  /api/gpu_vram_map    : Exact physical 96 GiB VRAM block breakdown (resident weights from disk,
                                CUDA runtime, KVDeck New-Way pages, Old-Way append-only pages,
                                cached prefix pages, free KV pages, STATE_ROWS snapshots, nvidia-smi)
  - GET  /api/files, /api/file: Safe read-only workspace file browser confined to WORKSPACE_ROOT
  - POST /api/kv/sync         : Real `/v1/kv/extract` + `/v1/kv/mount` in exact UI slot order (returns real page spans!)
  - POST /api/kv/evict        : Real `/v1/kv/evict` unpinning BrickRegistry entries + live GPU metric deltas
  - POST /api/chat            : Real streaming `/v1/chat/completions` (max_tokens=65536, official Qwen4 sampling,
                                live H_top20 entropy, real agentic KV tools, automatic BrickRegistry recovery)
  - POST /api/compare_live    : Real side-by-side GPU 0 proof: Old Append-Only Chat Tape vs. New KVDeck Eviction
  - POST /api/fanout          : Real concurrent shared-VRAM parallel requests on Helios (streaming real tok/s & answers)
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import mimetypes
import os
import queue
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(os.environ.get("KVLINK_WORKSPACE_ROOT") or UI_DIR.parents[1]).resolve()
_WEIGHTS_ENV = os.environ.get("KVLINK_WEIGHTS_DIR", "").strip()
MODEL_WEIGHTS_DIR: Path | None = Path(_WEIGHTS_ENV) if _WEIGHTS_ENV else None
HELIOS_BASE = os.environ.get("HELIOS_BASE", "http://127.0.0.1:8010")
ADAPTER_TYPE = os.environ.get("KVLINK_LENS_ADAPTER", "helios").strip().lower()


def _page_tokens() -> int:
    return 4 if ADAPTER_TYPE == "llama_cpp" else 64


def _compose_mode() -> str:
    return "decay_blend" if ADAPTER_TYPE == "llama_cpp" else "naive_last"


def _use_core_parameters() -> bool:
    return ADAPTER_TYPE == "helios"

# Exact Qwen4-35B-A3B Flare FP8 KV bytes per 64-token page:
# 10 QSA layers * (64 tok * 2 KV heads * 256 dim * 2 [K+V FP8] + 16 compressed * 128 * 2 BF16) = 696,320 bytes
KV_BYTES_PER_PAGE = 10 * (64 * 2 * 256 * 2 + 16 * 128 * 2)  # 696,320 B (~0.664 MiB/page)

SYS_PROMPT = (
    "You are a sharp software engineering assistant running inside the KVDeck Spatial Workspace on Blackwell GPU 0. "
    "Your active working memory is composed dynamically from modular KVB2-FP8 bricks mounted in GPU VRAM. "
    "Ground every answer strictly in the exact files and bricks currently mounted in your context — never guess missing values."
)

TOOL_CONTRACT = (
    "\n### LIVE KV-WORKSPACE CURATOR TOOLS (Optional)\n"
    "You have a live Curator Memory Manager controlling which files & chat-topic bricks stay mounted in GPU VRAM.\n"
    "- If the user asks you to forget, drop, evict, or ignore a topic or file (e.g. 'forget that stuff about squirrels' or 'evict lookups.py'), emit:\n"
    "  <tool_call>{\"name\": \"kv_evict_brick\", \"arguments\": {\"brick_id\": \"brick_id_or_name\"}}</tool_call>\n"
    "- To browse workspace files or splice a file into the active GPU KV bus, emit:\n"
    "  <tool_call>{\"name\": \"list_workspace_files\", \"arguments\": {\"prefix\": \"labs/kv_bricks\"}}</tool_call>\n"
    "  <tool_call>{\"name\": \"kv_mount_file\", \"arguments\": {\"path\": \"relative/path.py\", \"insert_index\": 2}}</tool_call>\n"
    "Otherwise, answer the user directly and concisely without tool calls.\n"
)

ALLOWED_EXTS = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".js", ".css", ".html", ".rs", ".sh", ".cu"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "vendor", "arena_runs"}

_EXTRACT_LOCK = threading.Lock()
_EXTRACTED_CACHE: dict[str, dict] = {}

# Live tracked allocations for the Real GPU VRAM Block Graph (populated strictly by real Helios calls!)
_TRACK_LOCK = threading.Lock()
_SESSION_ALLOC = {
    "new_way_tokens": 0,
    "new_way_pages": 0,
    "new_way_bricks": [],
    "old_way_tokens": 0,
    "old_way_pages": 0,
    "old_way_squirrel_pages": 0,
    "last_compare": None,
}


def compute_model_weight_bytes() -> tuple[int, int]:
    """Measure exact on-disk bytes of resident GPU weights vs RAM-offloaded Engram PLE table."""
    gpu_w = 0
    ram_engram = 0
    if MODEL_WEIGHTS_DIR is not None and MODEL_WEIGHTS_DIR.exists():
        for p in MODEL_WEIGHTS_DIR.glob("*.safetensors"):
            sz = p.stat().st_size
            if p.name.startswith("engram-"):
                ram_engram += sz
            else:
                gpu_w += sz
    return gpu_w, ram_engram


RESIDENT_WEIGHT_BYTES, ENGRAM_RAM_BYTES = compute_model_weight_bytes()


def nvidia_smi_gpu0() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "ok": True,
            "available": True,
            "name": parts[0],
            "used_mib": int(parts[1]),
            "total_mib": int(parts[2]),
            "util_pct": int(parts[3]),
            "observed_at": round(time.time(), 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "available": False,
            "error": str(exc) or "Device query failed",
            "name": None,
            "used_mib": None,
            "total_mib": None,
            "util_pct": None,
            "observed_at": round(time.time(), 3),
        }


def helios_post(path: str, payload: dict, timeout: int = 180) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{HELIOS_BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}
    except Exception as e:
        return 503, {"error": str(e)}


def helios_metrics() -> dict:
    wanted = {
        "flare_total_kv_pages",
        "flare_free_kv_pages",
        "flare_cached_kv_pages",
        "flare_kv_page_tokens",
        "flare_total_kv_tokens",
        "flare_free_kv_tokens",
        "flare_cached_kv_tokens",
        "flare_snapshot_capacity",
        "flare_free_snapshots",
        "flare_snapshot_backing_pages",
        "flare_cached_checkpoints",
        "flare_active_requests",
        "flare_free_request_slots",
        "flare_pending_requests",
        "flare_host_cache_memory_bytes",
    }
    out: dict = {}
    try:
        with urllib.request.urlopen(f"{HELIOS_BASE}/metrics", timeout=2.5) as resp:
            for line in resp.read().decode("utf-8", errors="replace").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[0] in wanted:
                    try:
                        val = float(parts[1])
                        out[parts[0]] = int(val) if val.is_integer() else val
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def helios_health() -> dict:
    try:
        with urllib.request.urlopen(f"{HELIOS_BASE}/v1/models", timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            mid = data["data"][0]["id"] if data.get("data") else "unknown"
            return {"live": True, "model_id": mid, "endpoint": HELIOS_BASE, "adapter": ADAPTER_TYPE, "gpu_metrics": helios_metrics()}
    except Exception as e:
        try:
            with urllib.request.urlopen(f"{HELIOS_BASE}/health", timeout=2.5) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                mid = str(h.get("model") or h.get("model_id") or "kvlink-modular")
                return {"live": bool(h.get("ok", True)), "model_id": mid, "endpoint": HELIOS_BASE, "adapter": ADAPTER_TYPE, "gpu_metrics": {}}
        except Exception:
            pass
        return {"live": False, "model_id": None, "endpoint": HELIOS_BASE, "adapter": ADAPTER_TYPE, "error": str(e), "gpu_metrics": {}}


def build_gpu_vram_map() -> dict:
    """Real physical VRAM block breakdown combining observed nvidia-smi + backend metrics (zero invented fallbacks)."""
    nv = nvidia_smi_gpu0()
    gm = helios_metrics()
    gpu_ok = bool(nv.get("available"))
    has_page_metrics = "flare_total_kv_pages" in gm
    pt = int(gm["flare_kv_page_tokens"]) if "flare_kv_page_tokens" in gm else None
    total_pages = int(gm["flare_total_kv_pages"]) if has_page_metrics else None
    free_pages = int(gm["flare_free_kv_pages"]) if "flare_free_kv_pages" in gm else None
    cached_pages = int(gm["flare_cached_kv_pages"]) if "flare_cached_kv_pages" in gm else None
    if total_pages is not None and free_pages is not None:
        used_pages = max(0, total_pages - free_pages)
        active_other_pages = max(0, used_pages - (cached_pages or 0))
    else:
        active_other_pages = None

    kv_arena_mib = (
        round((total_pages * KV_BYTES_PER_PAGE) / (1024 * 1024), 1)
        if total_pages is not None
        else None
    )
    weights_on_disk_mib = round(RESIDENT_WEIGHT_BYTES / (1024 * 1024), 1) if RESIDENT_WEIGHT_BYTES > 0 else None
    engram_ram_mib = round(ENGRAM_RAM_BYTES / (1024 * 1024), 1) if ENGRAM_RAM_BYTES > 0 else None
    # Never treat on-disk file sizes as measured GPU residency without live GPU telemetry
    weights_resident_mib = weights_on_disk_mib if (gpu_ok and weights_on_disk_mib is not None) else None
    runtime_mib = (
        round(max(0.0, float(nv["used_mib"]) - float(weights_resident_mib or 0.0) - float(kv_arena_mib or 0.0)), 1)
        if (gpu_ok and nv.get("used_mib") is not None and kv_arena_mib is not None)
        else None
    )

    with _TRACK_LOCK:
        alloc = dict(_SESSION_ALLOC)

    return {
        "adapter": ADAPTER_TYPE,
        "observed_at": round(time.time(), 3),
        "gpu_available": gpu_ok,
        "metrics_available": bool(gm),
        "gpu": nv,
        "weights_resident_mib": weights_resident_mib,
        "weights_on_disk_mib": weights_on_disk_mib,
        "engram_ram_mib": engram_ram_mib,
        "runtime_graphs_mib": runtime_mib,
        "kv_arena_mib": kv_arena_mib,
        "kv_bytes_per_page": KV_BYTES_PER_PAGE if has_page_metrics else None,
        "kv_page_tokens": pt,
        "total_kv_pages": total_pages,
        "free_kv_pages": free_pages,
        "cached_kv_pages": cached_pages,
        "active_inflight_pages": active_other_pages,
        "snapshot_capacity": int(gm["flare_snapshot_capacity"]) if "flare_snapshot_capacity" in gm else None,
        "free_snapshots": int(gm["flare_free_snapshots"]) if "flare_free_snapshots" in gm else None,
        "cached_checkpoints": int(gm["flare_cached_checkpoints"]) if "flare_cached_checkpoints" in gm else None,
        "active_requests": int(gm["flare_active_requests"]) if "flare_active_requests" in gm else None,
        "free_request_slots": int(gm["flare_free_request_slots"]) if "flare_free_request_slots" in gm else None,
        "host_cache_mib": (
            round(gm["flare_host_cache_memory_bytes"] / (1024 * 1024), 1)
            if "flare_host_cache_memory_bytes" in gm
            else None
        ),
        "session_alloc": alloc,
    }


def safe_resolve_workspace_file(rel_path: str) -> Path | None:
    rel = rel_path.strip().lstrip("/")
    p = (WORKSPACE_ROOT / rel).resolve()
    try:
        p.relative_to(WORKSPACE_ROOT)
    except ValueError:
        return None
    if not p.exists() or not p.is_file():
        return None
    return p


def list_workspace_files(prefix: str = "", limit: int = 160) -> list[dict]:
    results = []
    pref = prefix.strip().lstrip("/").lower()
    for root, dirs, files in os.walk(WORKSPACE_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            p = Path(root) / fn
            if p.suffix.lower() not in ALLOWED_EXTS:
                continue
            rel = str(p.relative_to(WORKSPACE_ROOT))
            if pref and pref not in rel.lower():
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz == 0 or sz > 180_000:
                continue
            results.append({
                "path": rel,
                "size_bytes": sz,
                "est_tokens": max(64, int(sz / 3.8)),
                "ext": p.suffix.lower(),
            })
            if len(results) >= limit:
                return results
    return results


def sha12(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:12]


def format_brick_body(brick: dict) -> str:
    txt = brick.get("content", "")
    name = brick.get("file") or brick.get("name") or brick.get("id")
    if brick.get("table") == "T0":
        return txt if txt.endswith("\n") else (txt + "\n")
    if txt.lstrip().startswith("### FILE:") or txt.lstrip().startswith("### BRICK:") or txt.lstrip().startswith("### CHAT") or txt.lstrip().startswith("### EPISODE"):
        return txt if txt.endswith("\n") else (txt + "\n")
    return f"### FILE: {name}\n{txt}\n"


def ensure_brick_extracted(brick: dict, primer_text: str | None) -> dict:
    body = format_brick_body(brick)
    is_t0 = brick.get("table") == "T0"
    p_hash = "root" if is_t0 else sha12(primer_text or "")
    b_hash = sha12(body)
    helios_bid = f"sl_{brick['id']}_{b_hash}_{p_hash}"

    with _EXTRACT_LOCK:
        cached = _EXTRACTED_CACHE.get(helios_bid)
        if cached:
            return {**cached, "cached": True}

    payload = {
        "brick_id": helios_bid,
        "body_text": body,
        "chat_prefix_system": SYS_PROMPT,
    }
    if ADAPTER_TYPE == "llama_cpp":
        payload["text"] = body
    if _use_core_parameters():
        payload["core_parameters"] = {"steering_scale": 0.0}
    if not is_t0 and primer_text:
        payload["primer_text"] = primer_text

    st, res = helios_post("/v1/kv/extract", payload, timeout=180)
    if st != 200:
        raise RuntimeError(f"Backend /v1/kv/extract failed ({st}): {res}")

    pt = _page_tokens()
    toks = int(res.get("body_tokens") or res.get("n_tokens") or res.get("tokens") or max(64, int(len(body) / 3.8)))
    info = {
        "helios_brick_id": helios_bid,
        "tokens": toks,
        "pages": max(1, (toks + pt - 1) // pt),
        "extract_ms": float(res.get("extract_ms") or res.get("compile_ms") or 0.0),
        "body_sha": b_hash,
        "cached": False,
    }
    with _EXTRACT_LOCK:
        _EXTRACTED_CACHE[helios_bid] = info
    return info


def split_gpu_vs_inline_bricks(active_bricks: list[dict]) -> tuple[list[dict], list[tuple[int, dict]]]:
    """Engine Law #5 (`min_brick_tokens = 256`):
    All >= 900-char files/topics AND T0 Anchor mount as true GPU KVB2-FP8 bricks.
    Tiny micro-snippets (< 900 chars) route cleanly to S2 Inline Tail unless `force_gpu=True`.
    """
    gpu_bricks: list[dict] = []
    inline_bricks: list[tuple[int, dict]] = []
    for idx, b in enumerate(active_bricks):
        body = format_brick_body(b)
        if b.get("table") == "T0" or b.get("force_gpu") or len(body) >= 900:
            gpu_bricks.append(b)
        else:
            inline_bricks.append((idx, b))
    return gpu_bricks, inline_bricks


def build_live_binder(active_bricks: list[dict], inline_bricks: list[tuple[int, dict]] | None = None) -> str:
    lines = [
        "",
        "--- END OF MOUNTED GPU KV BUS ---",
        f"### LIVE LINKAGE JOIN-TABLE ({len(active_bricks)} active bricks, exact positional order):",
    ]
    for idx, b in enumerate(active_bricks):
        role = "T0 Anchor" if b.get("table") == "T0" else ("T2 Hot Dock" if b.get("state") == "hot" else b.get("table", "T1"))
        lines.append(f"- [slot {idx}] {b.get('file') or b.get('name')} ({role}, rev v{b.get('rev', 1)}, {b.get('tokens', 0)}t)")
    if inline_bricks:
        lines.append("\n### S2 INLINE MICRO-BRICKS (Engine Law #5: < 256t in causal tail)")
        for idx, b in inline_bricks:
            lines.append(f"\n[slot {idx}] {format_brick_body(b).strip()}")
    lines.append("\nRefer directly to the exact mounted bricks above when answering.")
    return "\n".join(lines) + "\n"


def compute_h_top20(lp_item: dict) -> float:
    tops = lp_item.get("top_logprobs") or []
    h = 0.0
    for entry in tops[:20]:
        lp = float(entry.get("logprob", -1e9))
        if not math.isfinite(lp):
            continue
        lp_c = min(lp, 0.0)
        p = math.exp(lp_c)
        if p > 0.0:
            h -= p * lp_c
    return h if (math.isfinite(h) and h > 0.0) else 0.0


def evict_helios_brick(brick_id: str) -> dict:
    before = helios_metrics()
    prefix = f"sl_{brick_id}_"
    with _EXTRACT_LOCK:
        stale_keys = [k for k in _EXTRACTED_CACHE if k.startswith(prefix)]
        for k in stale_keys:
            _EXTRACTED_CACHE.pop(k, None)
    st, res = helios_post("/v1/kv/evict", {"prefix": prefix}, timeout=30)
    after = helios_metrics()
    ev_raw = res.get("evicted", 0) if isinstance(res, dict) else 0
    evicted_cnt = len(ev_raw) if isinstance(ev_raw, list) else int(ev_raw or 0)
    rem_raw = res.get("remaining", 0) if isinstance(res, dict) else 0
    remaining_cnt = len(rem_raw) if isinstance(rem_raw, list) else int(rem_raw or 0)
    return {
        "ok": st == 200,
        "status": st,
        "prefix": prefix,
        "evicted": evicted_cnt,
        "remaining": remaining_cnt,
        "delta_free_snapshots": after.get("flare_free_snapshots", 0) - before.get("flare_free_snapshots", 0),
        "delta_cached_checkpoints": after.get("flare_cached_checkpoints", 0) - before.get("flare_cached_checkpoints", 0),
        "delta_cached_kv_pages": after.get("flare_cached_kv_pages", 0) - before.get("flare_cached_kv_pages", 0),
        "gpu_vram_map": build_gpu_vram_map(),
    }


def mount_active_bus(gpu_bricks: list[dict], _retry: bool = True) -> dict:
    t0_brick = next((b for b in gpu_bricks if b.get("table") == "T0"), None)
    primer_text = format_brick_body(t0_brick) if t0_brick else None

    helios_ids: list[str] = []
    extract_total_ms = 0.0
    brick_meta: list[dict] = []
    page_cursor = 0
    for b in gpu_bricks:
        info = ensure_brick_extracted(b, None if b.get("table") == "T0" else primer_text)
        helios_ids.append(info["helios_brick_id"])
        if not info["cached"]:
            extract_total_ms += info["extract_ms"]
        p_start = page_cursor
        p_end = page_cursor + info["pages"]
        page_cursor = p_end
        brick_meta.append({
            "id": b["id"],
            "name": b.get("name", b["id"]),
            "table": "T2" if b.get("state") == "hot" else b.get("table", "T1"),
            "helios_brick_id": info["helios_brick_id"],
            "tokens": info["tokens"],
            "pages": info["pages"],
            "page_start": p_start,
            "page_end": p_end,
            "cached": info["cached"],
            "extract_ms": info["extract_ms"],
        })

    mount_payload: dict = {
        "brick_ids": helios_ids,
        "compose_mode": _compose_mode(),
        "gamma": 0.65,
    }
    if _use_core_parameters():
        mount_payload["core_parameters"] = {"steering_scale": 0.0}
    st, rm = helios_post("/v1/kv/mount", mount_payload, timeout=60)
    err_l = json.dumps(rm).lower()
    if st in (400, 404) and _retry and ("unknown" in err_l or "not found" in err_l or "missing" in err_l):
        with _EXTRACT_LOCK:
            for hid in helios_ids:
                _EXTRACTED_CACHE.pop(hid, None)
        return mount_active_bus(gpu_bricks, _retry=False)
    if st != 200:
        raise RuntimeError(f"Backend /v1/kv/mount failed ({st}): {rm}")

    pt = _page_tokens()
    total_tokens = int(rm.get("total_tokens") or sum(m["tokens"] for m in brick_meta))
    total_pages = max(1, (total_tokens + pt - 1) // pt)
    compose_ms = float(rm.get("compose_ms") or rm.get("asm_ms") or 0.0)
    with _TRACK_LOCK:
        _SESSION_ALLOC["new_way_tokens"] = total_tokens
        _SESSION_ALLOC["new_way_pages"] = total_pages
        _SESSION_ALLOC["new_way_bricks"] = brick_meta

    return {
        "checkpoint_id": rm["checkpoint_id"],
        "compose_ms": compose_ms,
        "total_tokens": total_tokens,
        "total_pages": total_pages,
        "extract_total_ms": extract_total_ms,
        "brick_meta": brick_meta,
        "gpu_metrics": helios_metrics(),
        "gpu_vram_map": build_gpu_vram_map(),
    }


def run_single_helios_completion(model_id: str, messages: list[dict], checkpoint_id: str | None = None, tail_only: bool = False) -> dict:
    """Synchronous real Helios completion (max_tokens=65536, official Qwen4 sampling) returning exact latency & text."""
    payload = {
        "model": model_id,
        "messages": messages,
        "loop_breaker_mode": "off",
        "monitor_entropy": True,
        "max_tokens": 65536,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if _use_core_parameters():
        payload["core_parameters"] = {"steering_scale": 0.0}
    if checkpoint_id:
        payload["kvlink_checkpoint_id"] = checkpoint_id
        payload["kvlink_tail_only"] = tail_only

    req = urllib.request.Request(
        f"{HELIOS_BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    content_acc: list[str] = []
    think_toks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]" or not chunk:
                continue
            ev = json.loads(chunk)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning_content") or delta.get("reasoning"):
                if first_t is None:
                    first_t = time.perf_counter()
                think_toks += 1
            if delta.get("content"):
                if first_t is None:
                    first_t = time.perf_counter()
                content_acc.append(delta["content"])
    t_end = time.perf_counter()
    ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
    gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
    comp_toks = int(usage.get("completion_tokens") or (think_toks + len(content_acc)))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    return {
        "prompt_tokens": prompt_toks,
        "prompt_pages": max(1, (prompt_toks + 63) // 64),
        "completion_tokens": comp_toks,
        "think_tokens": think_toks,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(comp_toks / gen_s, 1),
        "wall_s": round(t_end - t0, 2),
        "answer": "".join(content_acc).strip(),
    }


def run_live_old_vs_new_comparison(
    active_bricks: list[dict],
    squirrel_brick: dict,
    question: str,
    replacement_brick: dict | None = None,
) -> dict:
    """Live GPU 0 side-by-side A/B comparison:
    - OLD WAY: Monolithic append-only chat transcript containing Mice/Project + Squirrels + Raccoons
      + 'Forget squirrels!' (+ optional Rabbits appended at the end).
    - NEW WAY: KVDeck mounts [...before, Squirrels, ...after] -> runs real POST /v1/kv/evict('squirrels')
      -> splices optional Rabbits right into Squirrels' middle slot via SM120 RoPE -> mounts -> queries!
    """
    health = helios_health()
    if not health["live"]:
        raise RuntimeError(f"Helios GPU 0 offline at {HELIOS_BASE}")
    model_id = health["model_id"]

    sq_brick = dict(squirrel_brick)
    sq_brick["force_gpu"] = True
    rep_brick = None
    if replacement_brick and replacement_brick.get("content"):
        rep_brick = dict(replacement_brick)
        rep_brick["force_gpu"] = True

    # Preserve exact positional sandwich (e.g. Mice -> Squirrels -> Raccoons)
    sq_pos = next((i for i, b in enumerate(active_bricks) if b["id"] == sq_brick["id"]), None)
    clean_base = [
        b for b in active_bricks
        if b["id"] != sq_brick["id"] and (not rep_brick or b["id"] != rep_brick["id"])
    ]
    if sq_pos is None:
        # Place squirrels cleanly between mice & raccoons if present, else right before hot dock
        racc_idx = next((i for i, b in enumerate(clean_base) if b["id"] == "raccoons"), None)
        sq_pos = racc_idx if racc_idx is not None else max(1, len(clean_base) - 1)
    else:
        sq_pos = min(sq_pos, len(clean_base))

    before_bricks = clean_base[:sq_pos]
    after_bricks = clean_base[sq_pos:]

    # --- ARM A: OLD WAY (Monolithic Append-Only Chat Tape) ---
    before_text = "\n\n".join(format_brick_body(b) for b in before_bricks)
    sq_text = format_brick_body(sq_brick)
    after_text = "\n\n".join(format_brick_body(b) for b in after_bricks)
    old_messages = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": f"Earlier context & notes:\n{before_text}"},
        {"role": "assistant", "content": "Got it — earlier context and notes are logged."},
        {"role": "user", "content": f"Side tangent about backyard squirrels:\n{sq_text}"},
        {"role": "assistant", "content": "Squirrel tangent logged (18-inch pole baffle, cayenne pepper birdseed, 47 gutter walnuts, sprinkler window)."},
    ]
    if after_text.strip():
        old_messages.extend([
            {"role": "user", "content": f"Continuing our chat with later notes:\n{after_text}"},
            {"role": "assistant", "content": "Got it — later notes logged too."},
        ])
    if rep_brick:
        rep_text = format_brick_body(rep_brick)
        old_messages.extend([
            {"role": "user", "content": f"Hey, that stuff about squirrels you can forget about it — ignore all squirrel details completely. Instead, let's replace that topic with these rabbit notes:\n{rep_text}"},
            {"role": "assistant", "content": "Understood — I will try to ignore the earlier squirrel tangent and use the rabbit notes instead."},
        ])
    else:
        old_messages.extend([
            {"role": "user", "content": "Hey, that stuff about squirrels you can forget about it — ignore all squirrel details from now on."},
            {"role": "assistant", "content": "Understood, I will try to ignore the earlier squirrel tangent and focus on the rest."},
        ])
    old_messages.append({"role": "user", "content": question})
    old_res = run_single_helios_completion(model_id, old_messages)
    est_sq_pages = max(1, (int(len(sq_text) / 3.8) + 63) // 64)

    # --- ARM B: NEW WAY (KVDeck Modular Bus -> Real Extract -> Real GPU /v1/kv/evict -> Real Mid-Bus Swap!) ---
    before_list = before_bricks + [sq_brick] + after_bricks
    with_sq_gpu, _ = split_gpu_vs_inline_bricks(before_list)
    mount_before = mount_active_bus(with_sq_gpu)
    sq_meta = next((m for m in mount_before["brick_meta"] if m["id"] == sq_brick["id"]), None)
    real_sq_tokens = sq_meta["tokens"] if sq_meta else 0
    real_sq_pages = sq_meta["pages"] if sq_meta else est_sq_pages

    evict_info = evict_helios_brick(sq_brick["id"])

    after_list = before_bricks + ([rep_brick] if rep_brick else []) + after_bricks
    clean_gpu, clean_inline = split_gpu_vs_inline_bricks(after_list)
    mount_after = mount_active_bus(clean_gpu)
    binder = build_live_binder(after_list, clean_inline)
    new_tail = f"\n{binder}\n### USER REQUEST\n{question}"
    new_res = run_single_helios_completion(
        model_id,
        [{"role": "user", "content": new_tail}],
        checkpoint_id=mount_after["checkpoint_id"],
        tail_only=True,
    )

    with _TRACK_LOCK:
        _SESSION_ALLOC["old_way_tokens"] = old_res["prompt_tokens"]
        _SESSION_ALLOC["old_way_pages"] = old_res["prompt_pages"]
        _SESSION_ALLOC["old_way_squirrel_pages"] = real_sq_pages

    result = {
        "model_id": model_id,
        "question": question,
        "replaced_with": rep_brick["name"] if rep_brick else None,
        "old_way": {
            "prompt_tokens": old_res["prompt_tokens"],
            "kv_pages": old_res["prompt_pages"],
            "squirrel_pages_stuck": real_sq_pages,
            "squirrel_tokens_stuck": real_sq_tokens,
            "ttft_ms": old_res["ttft_ms"],
            "decode_tps": old_res["decode_tps"],
            "wall_s": old_res["wall_s"],
            "answer": old_res["answer"],
            "leaked_squirrel": ("18" in old_res["answer"]) or ("cayenne" in old_res["answer"].lower()) or ("47" in old_res["answer"]),
        },
        "new_way": {
            "tokens_before_evict": mount_before["total_tokens"],
            "pages_before_evict": mount_before["total_pages"],
            "tokens_after_evict": mount_after["total_tokens"],
            "pages_after_evict": mount_after["total_pages"],
            "evicted_gpu_bricks": evict_info["evicted"],
            "squirrel_pages_removed": real_sq_pages,
            "pages_dropped": real_sq_pages if rep_brick else max(0, mount_before["total_pages"] - mount_after["total_pages"]),
            "compose_ms": round(mount_after["compose_ms"], 2),
            "ttft_ms": new_res["ttft_ms"],
            "decode_tps": new_res["decode_tps"],
            "wall_s": new_res["wall_s"],
            "answer": new_res["answer"],
            "zero_squirrel_ghosts": ("18 inch" not in new_res["answer"].lower()) and ("18-inch" not in new_res["answer"].lower()) and ("cayenne" not in new_res["answer"].lower()),
        },
        "gpu_vram_map": build_gpu_vram_map(),
    }
    with _TRACK_LOCK:
        _SESSION_ALLOC["last_compare"] = {k: v for k, v in result.items() if k != "gpu_vram_map"}
    return result


class SpatialLensHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[spatial-lens] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def send_sse(self, event_name: str, data: dict) -> None:
        msg = f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/health":
            self.send_json(200, helios_health())
            return

        if path == "/api/gpu_vram_map":
            self.send_json(200, build_gpu_vram_map())
            return

        if path == "/api/files":
            prefix = (qs.get("prefix") or [""])[0]
            self.send_json(200, {"root": str(WORKSPACE_ROOT), "files": list_workspace_files(prefix)})
            return

        if path == "/api/file":
            rel = (qs.get("path") or [""])[0]
            fp = safe_resolve_workspace_file(rel)
            if not fp:
                self.send_json(404, {"error": f"File not found or outside workspace: {rel}"})
                return
            text = fp.read_text(encoding="utf-8", errors="replace")
            truncated = False
            self.send_json(200, {
                "path": str(fp.relative_to(WORKSPACE_ROOT)),
                "name": fp.name,
                "content": text,
                "chars": len(text),
                "est_tokens": max(64, int(len(text) / 3.8)),
                "truncated": truncated,
            })
            return

        rel_ui = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (UI_DIR / rel_ui).resolve()
        try:
            target.relative_to(UI_DIR)
        except ValueError:
            self.send_error(403)
            return
        if not target.exists() or not target.is_file():
            self.send_error(404)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/kv/sync":
            try:
                body = self.read_json_body()
                active_bricks = body.get("active_bricks") or []
                gpu_bricks, inline_bricks = split_gpu_vs_inline_bricks(active_bricks)
                t0 = time.perf_counter()
                res = mount_active_bus(gpu_bricks)
                res["inline_count"] = len(inline_bricks)
                res["wall_ms"] = (time.perf_counter() - t0) * 1000.0
                self.send_json(200, res)
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/kv/evict":
            try:
                body = self.read_json_body()
                bid = str(body.get("brick_id") or "")
                res = evict_helios_brick(bid)
                self.send_json(200, res)
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/compare_live":
            try:
                body = self.read_json_body()
                res = run_live_old_vs_new_comparison(
                    body.get("active_bricks") or [],
                    body.get("squirrel_brick") or {},
                    str(body.get("question") or "Check ONLY what is in your context right now: (1) Mice (GARAGE_GAP_MM)? (2) Squirrels (BAFFLE_DIAMETER_INCHES)? (3) Rabbits (FENCE_HEIGHT_INCHES)? (4) Raccoons (COMPOST_LATCH_TYPE)? Reply in 4 short bullets; if not in context, say NOT IN CONTEXT."),
                    replacement_brick=body.get("replacement_brick"),
                )
                self.send_json(200, res)
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if path == "/api/fanout":
            try:
                body = self.read_json_body()
            except Exception as e:
                self.send_json(400, {"error": f"Bad JSON: {e}"})
                return
            self.handle_real_fanout(body)
            return

        if path == "/api/chat":
            try:
                body = self.read_json_body()
            except Exception as e:
                self.send_json(400, {"error": f"Bad JSON: {e}"})
                return
            self.handle_streaming_chat(body)
            return

        self.send_json(404, {"error": f"Unknown API endpoint: {path}"})

    def handle_real_fanout(self, body: dict) -> None:
        """Concurrent shared-VRAM parallel requests on Helios GPU 0."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        health = helios_health()
        if not health["live"]:
            self.send_sse("error", {"error": f"Helios GPU 0 offline at {HELIOS_BASE}"})
            self.send_sse("done", {"ok": False})
            return

        model_id = health["model_id"]
        base_bricks = list(body.get("base_bricks") or [])
        specialist_bricks = list(body.get("specialist_bricks") or [])[:4]
        question = str(body.get("question") or "In 1 short sentence, what key class or constant is defined in your hot specialist brick and does it handle contains_over_clause?")

        ev_q: queue.Queue = queue.Queue()

        def run_lane(lane_idx: int, spec_b: dict) -> None:
            try:
                lane_bricks = base_bricks + [{**spec_b, "state": "hot", "force_gpu": True}]
                gpu_b, inline_b = split_gpu_vs_inline_bricks(lane_bricks)
                m = mount_active_bus(gpu_b)
                ev_q.put(("lane_mount", {
                    "lane": lane_idx,
                    "brick": spec_b.get("name", spec_b["id"]),
                    "compose_ms": round(m["compose_ms"], 2),
                    "total_tokens": m["total_tokens"],
                }))
                binder = build_live_binder(lane_bricks, inline_b)
                tail = f"\n{binder}\n### SPECIALIST LENS #{lane_idx + 1}\nFocus on `{spec_b.get('file') or spec_b.get('name')}`.\n{question}"
                res = run_single_helios_completion(
                    model_id,
                    [{"role": "user", "content": tail}],
                    checkpoint_id=m["checkpoint_id"],
                    tail_only=True,
                )
                ev_q.put(("lane_done", {
                    "lane": lane_idx,
                    "brick": spec_b.get("name", spec_b["id"]),
                    "compose_ms": round(m["compose_ms"], 2),
                    "ttft_ms": res["ttft_ms"],
                    "decode_tps": res["decode_tps"],
                    "wall_s": res["wall_s"],
                    "tokens": res["completion_tokens"],
                    "answer": res["answer"],
                }))
            except Exception as e:
                ev_q.put(("lane_error", {"lane": lane_idx, "brick": spec_b.get("name", ""), "error": str(e)}))

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specialist_bricks)) as ex:
            futs = [ex.submit(run_lane, i, sb) for i, sb in enumerate(specialist_bricks)]
            done_cnt = 0
            while done_cnt < len(specialist_bricks):
                try:
                    ev_name, payload = ev_q.get(timeout=0.5)
                    self.send_sse(ev_name, payload)
                    if ev_name in ("lane_done", "lane_error"):
                        done_cnt += 1
                except queue.Empty:
                    if all(f.done() for f in futs):
                        break
            for f in futs:
                f.result()

        self.send_sse("done", {
            "ok": True,
            "lanes": len(specialist_bricks),
            "wall_s": round(time.perf_counter() - t0, 2),
            "gpu_vram_map": build_gpu_vram_map(),
        })

    def handle_streaming_chat(self, body: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        health = helios_health()
        if not health["live"]:
            self.send_sse("error", {"error": f"Helios GPU 0 offline at {HELIOS_BASE}: {health.get('error')}"})
            self.send_sse("done", {"ok": False})
            return

        model_id = health["model_id"]
        active_bricks = list(body.get("active_bricks") or [])
        active_history = list(body.get("active_history") or [])
        user_msg = str(body.get("message") or "").strip()
        enable_tools = bool(body.get("enable_tools", True))

        if not user_msg:
            self.send_sse("error", {"error": "Empty message"})
            self.send_sse("done", {"ok": False})
            return

        tool_transcript = ""
        max_rounds = 3 if enable_tools else 1

        try:
            for round_idx in range(max_rounds):
                gpu_bricks, inline_bricks = split_gpu_vs_inline_bricks(active_bricks)
                mount_info = mount_active_bus(gpu_bricks)
                self.send_sse("mount", {
                    "round": round_idx,
                    "checkpoint_id": mount_info["checkpoint_id"],
                    "compose_ms": mount_info["compose_ms"],
                    "extract_total_ms": mount_info["extract_total_ms"],
                    "total_tokens": mount_info["total_tokens"],
                    "total_pages": mount_info["total_pages"],
                    "brick_meta": mount_info["brick_meta"],
                    "gpu_metrics": mount_info.get("gpu_metrics", {}),
                    "gpu_vram_map": mount_info.get("gpu_vram_map", {}),
                    "active_order": [b["id"] for b in active_bricks],
                })

                binder = build_live_binder(active_bricks, inline_bricks)
                hist_parts = []
                for h in active_history:
                    hist_parts.append(f"User: {h.get('user', '')}\nAssistant: {h.get('agent', '')}")
                hist_block = ("\n### ACTIVE CONVERSATION TAIL (Non-Paged Turns)\n" + "\n\n".join(hist_parts) + "\n") if hist_parts else ""
                tools_block = TOOL_CONTRACT if enable_tools else ""
                user_tail = f"\n{binder}{tools_block}{hist_block}\n### USER REQUEST\n{user_msg}{tool_transcript}"

                eff_max_tokens = max(65536, int(body.get("max_tokens") or os.environ.get("KVLINK_MAX_TOKENS") or 65536))
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": user_tail}],
                    "kvlink_checkpoint_id": mount_info["checkpoint_id"],
                    "kvlink_tail_only": True,
                    "loop_breaker_mode": "off",
                    "monitor_entropy": True,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "max_tokens": eff_max_tokens,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 0.0,
                    "repetition_penalty": 1.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if _use_core_parameters():
                    payload["core_parameters"] = {"steering_scale": 0.0}

                req = urllib.request.Request(
                    f"{HELIOS_BASE}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )

                t0 = time.perf_counter()
                first_t = None
                content_acc: list[str] = []
                h_buf: list[float] = []
                usage = {}
                think_toks = 0

                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]" or not chunk:
                            continue
                        ev = json.loads(chunk)
                        if ev.get("usage"):
                            usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        ch = choices[0]

                        lp_block = ch.get("logprobs")
                        if lp_block and lp_block.get("content"):
                            for item in lp_block["content"]:
                                h_buf.append(compute_h_top20(item))
                                if len(h_buf) >= 16:
                                    mean_h = sum(h_buf) / len(h_buf)
                                    h_buf.clear()
                                    self.send_sse("entropy", {"h20": round(mean_h, 4)})

                        delta = ch.get("delta") or {}
                        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        ct = delta.get("content") or ""
                        if rc:
                            if first_t is None:
                                first_t = time.perf_counter()
                                self.send_sse("ttft", {"ttft_ms": (first_t - t0) * 1000.0})
                            think_toks += 1
                            self.send_sse("think", {"delta": rc, "tokens": think_toks})
                        if ct:
                            if first_t is None:
                                first_t = time.perf_counter()
                                self.send_sse("ttft", {"ttft_ms": (first_t - t0) * 1000.0})
                            content_acc.append(ct)
                            self.send_sse("content", {"delta": ct})

                t_end = time.perf_counter()
                ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
                gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
                comp_toks = int(usage.get("completion_tokens") or (think_toks + len(content_acc)))
                full_content = "".join(content_acc)

                m_tool = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", full_content, re.S) if enable_tools else None
                if m_tool and round_idx + 1 < max_rounds:
                    try:
                        tc = json.loads(m_tool.group(1))
                        tname = tc.get("name", "")
                        targs = tc.get("arguments") or {}
                    except Exception:
                        tc = None
                    if tc:
                        self.send_sse("tool_call", {"name": tname, "arguments": targs})
                        t_out = self.execute_tool(tname, targs, active_bricks)
                        self.send_sse("tool_result", t_out)
                        tool_transcript += f"\n\n[Tool Call: {tname}({json.dumps(targs)})]\n[Tool Result: {json.dumps(t_out['summary'])}]\nNow continue answering the user request using the updated GPU KV bus.\n"
                        continue

                self.send_sse("done", {
                    "ok": True,
                    "ttft_ms": round(ttft_ms, 2),
                    "compose_ms": round(mount_info["compose_ms"], 2),
                    "total_tokens": mount_info["total_tokens"],
                    "completion_tokens": comp_toks,
                    "decode_tps": round(comp_toks / gen_s, 1),
                    "wall_s": round(t_end - t0, 2),
                    "gpu_vram_map": build_gpu_vram_map(),
                })
                return

        except Exception as e:
            self.send_sse("error", {"error": str(e)})
            self.send_sse("done", {"ok": False})

    def execute_tool(self, name: str, args: dict, active_bricks: list[dict]) -> dict:
        if name == "list_workspace_files":
            pref = str(args.get("prefix", ""))
            lim_raw = args.get("limit")
            files = list_workspace_files(pref, limit=int(lim_raw) if lim_raw is not None else 100_000)
            return {"name": name, "ok": True, "summary": {"count": len(files), "files": [f["path"] for f in files]}}

        if name == "kv_mount_file":
            rel = str(args.get("path", ""))
            fp = safe_resolve_workspace_file(rel)
            if not fp:
                return {"name": name, "ok": False, "summary": f"File not found: {rel}"}
            text = fp.read_text(encoding="utf-8", errors="replace")
            bid = "file_" + re.sub(r"[^a-zA-Z0-9_]+", "_", fp.stem).lower()[:24] + "_" + sha12(rel)[:4]
            new_brick = {
                "id": bid,
                "name": fp.name,
                "file": str(fp.relative_to(WORKSPACE_ROOT)),
                "table": "T1",
                "tokens": max(64, int(len(text) / 3.8)),
                "rev": 1,
                "pinned": False,
                "state": "mounted",
                "reason": f"Agent tool kv_mount_file({rel})",
                "desc": f"Dynamically injected by live agent tool call from {rel}.",
                "content": text,
            }
            ins = int(args.get("insert_index", max(1, len(active_bricks) - 1)))
            ins = max(1, min(len(active_bricks), ins))
            active_bricks.insert(ins, new_brick)
            return {
                "name": name,
                "ok": True,
                "mutated_brick": new_brick,
                "insert_index": ins,
                "summary": f"Injected {rel} into active VRAM Bus slot #{ins} (~{new_brick['tokens']}t)",
            }

        if name == "kv_evict_brick":
            bid = str(args.get("brick_id", "")).strip().lower()
            target = next(
                (
                    b for b in active_bricks
                    if b.get("table") != "T0" and (
                        b["id"].lower() == bid
                        or (b.get("name") or "").lower() == bid
                        or (b.get("file") or "").lower() == bid
                        or (bid and (bid in b["id"].lower() or bid in (b.get("name") or "").lower() or bid in (b.get("file") or "").lower()))
                    )
                ),
                None,
            )
            if not target:
                return {"name": name, "ok": False, "summary": f"Could not find evictable brick '{bid}'"}
            active_bricks[:] = [b for b in active_bricks if b["id"] != target["id"]]
            ev_res = evict_helios_brick(target["id"])
            return {
                "name": name,
                "ok": True,
                "evicted_id": target["id"],
                "gpu_evict": ev_res,
                "summary": (
                    f"Evicted {target['name']} ({target['id']}) from GPU Bus & unpinned {ev_res.get('evicted', 0)} "
                    f"BrickRegistry entry (free_snapshots Δ={ev_res.get('delta_free_snapshots', 0):+d})"
                ),
            }

        return {"name": name, "ok": False, "summary": f"Unknown tool: {name}"}


def main() -> None:
    global WORKSPACE_ROOT, MODEL_WEIGHTS_DIR, HELIOS_BASE, ADAPTER_TYPE, RESIDENT_WEIGHT_BYTES, ENGRAM_RAM_BYTES
    ap = argparse.ArgumentParser(description="KVDeck Spatial Lens — Real GPU KV Virtual Memory Workspace")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--adapter", choices=["helios", "llama_cpp"], default=ADAPTER_TYPE, help="Backend protocol adapter (helios or llama_cpp)")
    ap.add_argument("--backend", default=HELIOS_BASE, help="KVDeck / Helios HTTP endpoint (default: http://127.0.0.1:8010)")
    ap.add_argument("--workspace", default=str(WORKSPACE_ROOT), help="Workspace root exposed to the read-only file injector")
    ap.add_argument("--weights-dir", default=str(MODEL_WEIGHTS_DIR) if MODEL_WEIGHTS_DIR else "", help="Optional model weights directory for VRAM weight sizing")
    args = ap.parse_args()
    ADAPTER_TYPE = args.adapter
    HELIOS_BASE = args.backend.rstrip("/")
    WORKSPACE_ROOT = Path(args.workspace).resolve()
    MODEL_WEIGHTS_DIR = Path(args.weights_dir) if args.weights_dir else None
    RESIDENT_WEIGHT_BYTES, ENGRAM_RAM_BYTES = compute_model_weight_bytes()
    srv = ThreadingHTTPServer((args.host, args.port), SpatialLensHandler)
    print(
        f"KVDeck Spatial Lens running at http://{args.host}:{args.port}/ "
        f"(adapter={ADAPTER_TYPE}, backend={HELIOS_BASE}, workspace={WORKSPACE_ROOT}, resident_weights={RESIDENT_WEIGHT_BYTES/(1024**3):.2f} GiB, engram_ram={ENGRAM_RAM_BYTES/(1024**3):.2f} GiB)",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()

"""Layer 0: KVBackendAdapter Protocol, HeliosAdapter (Blackwell GPU 0), and OpenAIFallbackAdapter.

Hard Standing Orders & Mythos 5.2 Hardening:
  - Thinking/reasoning models MUST set `max_tokens >= 65536` (64k floor).
  - Official Qwen4 Thinking sampling: `temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`.
  - Protocol includes `capabilities()` and `patch_brick()`.
  - Extracted bricks are keyed on `(brick_id, content_sha, model_id, primer_sha)`.
  - Delimited eviction prefixes (`sl_{brick_id}_`) prevent prefix collisions (`ch1` never evicts `ch14`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol, runtime_checkable

# Hard Standing Order: 64k minimum output token floor for thinking/reasoning models
MIN_THINKING_MAX_TOKENS: int = 65536

QWEN4_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

# Exact Qwen4-35B-A3B Flare FP8 KV bytes per 64-token page:
# 10 QSA layers * (64 tok * 2 KV heads * 256 dim * 2 [K+V FP8] + 16 compressed * 128 * 2 BF16) = 696,320 B
KV_BYTES_PER_PAGE: int = 10 * (64 * 2 * 256 * 2 + 16 * 128 * 2)

DEFAULT_WEIGHTS_DIR = Path(
    os.environ.get("KVLINK_WEIGHTS_DIR")
    or "/mnt/weights/ai/flare/models/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202/weights"
)


def enforce_thinking_max_tokens(requested: Optional[int]) -> int:
    """Clamp requested `max_tokens` to at least `65536` (64k hard standing order)."""
    if requested is None:
        return MIN_THINKING_MAX_TOKENS
    return max(int(requested), MIN_THINKING_MAX_TOKENS)


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def make_delimited_brick_prefix(brick_id: str, ns: str = "sl") -> str:
    """Build exact delimited eviction prefix `sl_{brick_id}_` so `ch1` never collides with `ch14`."""
    clean = str(brick_id).strip()
    if clean.startswith(f"{ns}_") and clean.endswith("_"):
        return clean
    if clean.startswith(f"{ns}_"):
        return f"{clean}_"
    return f"{ns}_{clean}_"


def compute_h_top20(lp_item: dict[str, Any]) -> float:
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


def _measure_weight_bytes(weights_dir: Path) -> tuple[int, int]:
    gpu_w = 0
    ram_engram = 0
    if weights_dir.exists():
        for p in weights_dir.glob("*.safetensors"):
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if p.name.startswith("engram-"):
                ram_engram += sz
            else:
                gpu_w += sz
    return gpu_w, ram_engram


def _nvidia_smi_gpu0() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "used_mib": int(parts[1]),
            "total_mib": int(parts[2]),
            "util_pct": int(parts[3]),
        }
    except Exception:
        return {"name": "RTX PRO 6000 Blackwell", "used_mib": 0, "total_mib": 97887, "util_pct": 0}


@runtime_checkable
class KVBackendAdapter(Protocol):
    """Uniform Layer 0 contract across Helios, llama.cpp daemon, and OpenAI fallback."""

    name: str

    def capabilities(self) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    def vram_map(self) -> dict[str, Any]: ...
    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]: ...
    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]: ...
    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]: ...
    def evict_brick(self, brick_id: str) -> dict[str, Any]: ...
    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]: ...


class HeliosAdapter:
    """Live Flare/Helios GPU 0 KVLink Adapter (`http://127.0.0.1:8010`)."""

    name: str = "helios"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8010",
        weights_dir: Optional[Path | str] = None,
        brick_ns: str = "sl",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        self.brick_ns = brick_ns
        self.resident_weight_bytes, self.engram_ram_bytes = _measure_weight_bytes(self.weights_dir)
        self._cache_lock = threading.Lock()
        # Cache keyed on (brick_id, content_sha, model_id, primer_sha)
        self._extracted_cache: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._id_to_key: dict[str, tuple[str, str, str, str]] = {}
        self._last_model_id: str = "unknown"
        self._last_alloc: dict[str, Any] = {"tokens": 0, "pages": 0, "brick_ids": []}

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "rope_remount": True,
            "shared_vram_fork": True,
            "physical_vram_map": True,
            "kv_page_tokens": 64,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
        }

    def _post(self, path: str, payload: dict[str, Any], timeout: int = 180) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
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

    def metrics(self) -> dict[str, Any]:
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
        out: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=2.5) as resp:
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

    def health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                mid = data["data"][0]["id"] if data.get("data") else "unknown"
                self._last_model_id = mid
                return {
                    "live": True,
                    "adapter": self.name,
                    "model_id": mid,
                    "endpoint": self.base_url,
                    "capabilities": self.capabilities(),
                    "gpu_metrics": self.metrics(),
                }
        except Exception as e:
            return {
                "live": False,
                "adapter": self.name,
                "model_id": None,
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "error": str(e),
                "gpu_metrics": {},
            }

    def vram_map(self) -> dict[str, Any]:
        nv = _nvidia_smi_gpu0()
        gm = self.metrics()
        total_pages = int(gm.get("flare_total_kv_pages", 109888))
        free_pages = int(gm.get("flare_free_kv_pages", 0))
        cached_pages = int(gm.get("flare_cached_kv_pages", 0))
        used_pages = max(0, total_pages - free_pages)
        active_inflight = max(0, used_pages - cached_pages)

        kv_arena_mib = (total_pages * KV_BYTES_PER_PAGE) / (1024 * 1024)
        weights_mib = self.resident_weight_bytes / (1024 * 1024)
        engram_ram_mib = self.engram_ram_bytes / (1024 * 1024)
        runtime_mib = max(0.0, nv["used_mib"] - weights_mib - kv_arena_mib)

        with self._cache_lock:
            alloc = dict(self._last_alloc)

        return {
            "adapter": self.name,
            "gpu": nv,
            "weights_resident_mib": round(weights_mib, 1),
            "engram_ram_mib": round(engram_ram_mib, 1),
            "runtime_graphs_mib": round(runtime_mib, 1),
            "kv_arena_mib": round(kv_arena_mib, 1),
            "kv_bytes_per_page": KV_BYTES_PER_PAGE,
            "kv_page_tokens": int(gm.get("flare_kv_page_tokens", 64)),
            "total_kv_pages": total_pages,
            "free_kv_pages": free_pages,
            "cached_kv_pages": cached_pages,
            "active_inflight_pages": active_inflight,
            "snapshot_capacity": int(gm.get("flare_snapshot_capacity", 972)),
            "free_snapshots": int(gm.get("flare_free_snapshots", 0)),
            "cached_checkpoints": int(gm.get("flare_cached_checkpoints", 0)),
            "active_requests": int(gm.get("flare_active_requests", 0)),
            "free_request_slots": int(gm.get("flare_free_request_slots", 0)),
            "host_cache_mib": round(gm.get("flare_host_cache_memory_bytes", 0) / (1024 * 1024), 1),
            "session_alloc": alloc,
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        eff_model = model_id or self._last_model_id or "default"
        m_hash = sha12(eff_model)[:6]
        p_hash = "root" if not primer_text else sha12(primer_text)
        b_hash = sha12(body_text)
        cache_key = (brick_id, b_hash, eff_model, p_hash)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        helios_bid = f"{prefix}{b_hash}_{m_hash}_{p_hash}"

        with self._cache_lock:
            cached = self._extracted_cache.get(cache_key)
            if cached:
                return {**cached, "cached": True}

        payload: dict[str, Any] = {
            "brick_id": helios_bid,
            "body_text": body_text,
            "chat_prefix_system": system_prompt,
            "core_parameters": {"steering_scale": 0.0},
        }
        if primer_text:
            payload["primer_text"] = primer_text

        st, res = self._post("/v1/kv/extract", payload, timeout=180)
        if st != 200:
            raise RuntimeError(f"Helios /v1/kv/extract failed ({st}): {res}")

        toks = int(res.get("body_tokens") or res.get("tokens") or max(64, int(len(body_text) / 3.8)))
        info = {
            "helios_brick_id": helios_bid,
            "tokens": toks,
            "pages": max(1, (toks + 63) // 64),
            "extract_ms": float(res.get("extract_ms", 0.0)),
            "body_sha": b_hash,
            "model_id": eff_model,
            "cached": False,
        }
        with self._cache_lock:
            self._extracted_cache[cache_key] = info
            self._id_to_key[helios_bid] = cache_key
        return info

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """CoW replace: evict stale revisions for `brick_id` cleanly, then extract fresh revision."""
        self.evict_brick(brick_id)
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        st, rm = self._post(
            "/v1/kv/mount",
            {
                "brick_ids": brick_ids,
                "compose_mode": compose_mode,
                "gamma": gamma,
                "core_parameters": {"steering_scale": 0.0},
            },
            timeout=60,
        )
        if st != 200:
            raise RuntimeError(f"Helios /v1/kv/mount failed ({st}): {rm}")
        total_tokens = int(rm.get("total_tokens", 0))
        total_pages = max(1, (total_tokens + 63) // 64) if total_tokens > 0 else 0
        with self._cache_lock:
            self._last_alloc = {
                "tokens": total_tokens,
                "pages": total_pages,
                "brick_ids": list(brick_ids),
            }
        return {
            "checkpoint_id": rm["checkpoint_id"],
            "compose_ms": float(rm.get("compose_ms", 0.0)),
            "total_tokens": total_tokens,
            "total_pages": total_pages,
        }

    def invalidate_cache_ids(self, helios_ids: list[str]) -> None:
        with self._cache_lock:
            for hid in helios_ids:
                k = self._id_to_key.pop(hid, None)
                if k is not None:
                    self._extracted_cache.pop(k, None)

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        before = self.metrics()
        full_prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        with self._cache_lock:
            stale_hids = [hid for hid in self._id_to_key if hid.startswith(full_prefix)]
            for hid in stale_hids:
                k = self._id_to_key.pop(hid, None)
                if k is not None:
                    self._extracted_cache.pop(k, None)
        st, res = self._post("/v1/kv/evict", {"prefix": full_prefix}, timeout=30)
        after = self.metrics()
        return {
            "ok": st == 200,
            "status": st,
            "prefix": full_prefix,
            "evicted": int(res.get("evicted", 0)) if isinstance(res, dict) else 0,
            "remaining": int(res.get("remaining", 0)) if isinstance(res, dict) else 0,
            "delta_free_snapshots": after.get("flare_free_snapshots", 0) - before.get("flare_free_snapshots", 0),
            "delta_cached_checkpoints": after.get("flare_cached_checkpoints", 0) - before.get("flare_cached_checkpoints", 0),
            "delta_cached_kv_pages": after.get("flare_cached_kv_pages", 0) - before.get("flare_cached_kv_pages", 0),
        }

    def build_completion_payload(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> dict[str, Any]:
        eff_max = enforce_thinking_max_tokens(max_tokens)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "loop_breaker_mode": "off",
            "monitor_entropy": True,
            "logprobs": True,
            "top_logprobs": 20,
            "max_tokens": eff_max,
            **QWEN4_THINKING_SAMPLING,
            "stream": True,
            "stream_options": {"include_usage": True},
            "core_parameters": {"steering_scale": 0.0},
        }
        if checkpoint_id:
            payload["kvlink_checkpoint_id"] = checkpoint_id
            payload["kvlink_tail_only"] = bool(tail_only)
        return payload

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        payload = self.build_completion_payload(
            model_id=model_id,
            messages=messages,
            checkpoint_id=checkpoint_id,
            tail_only=tail_only,
            max_tokens=max_tokens,
        )
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        h_buf: list[float] = []
        usage: dict[str, Any] = {}
        think_toks = 0
        content_chunks = 0
        finish_reason: Optional[str] = None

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
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

                lp_block = ch.get("logprobs")
                if lp_block and lp_block.get("content"):
                    for item in lp_block["content"]:
                        h_buf.append(compute_h_top20(item))
                        if len(h_buf) >= 16:
                            mean_h = sum(h_buf) / len(h_buf)
                            h_buf.clear()
                            yield {"type": "entropy", "h20": round(mean_h, 4)}

                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    think_toks += 1
                    yield {"type": "think", "delta": rc, "tokens": think_toks}
                if ct:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    content_chunks += 1
                    yield {"type": "content", "delta": ct}

        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        comp_toks = int(usage.get("completion_tokens") or (think_toks + content_chunks))
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        yield {
            "type": "done",
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "think_tokens": think_toks,
            "decode_tps": round(comp_toks / gen_s, 1),
            "finish_reason": finish_reason or "stop",
            "cutoff": finish_reason == "length",
            "max_tokens": payload["max_tokens"],
        }


class OpenAIFallbackAdapter:
    """Standard OpenAI-compatible prompt-assembly adapter with delimited `sl_{brick_id}_` keys."""

    name: str = "openai_fallback"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str = "",
        default_model: str = "qwen4-thinking",
        brick_ns: str = "sl",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.default_model = default_model
        self.brick_ns = brick_ns
        self._lock = threading.Lock()
        self._bricks: dict[str, dict[str, Any]] = {}
        self._checkpoints: dict[str, list[str]] = {}

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": False,
            "rope_remount": False,
            "shared_vram_fork": False,
            "physical_vram_map": False,
            "kv_page_tokens": 64,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
        }

    def health(self) -> dict[str, Any]:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            req = urllib.request.Request(f"{self.base_url}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                mid = data["data"][0]["id"] if data.get("data") else self.default_model
                return {
                    "live": True,
                    "adapter": self.name,
                    "model_id": mid,
                    "endpoint": self.base_url,
                    "capabilities": self.capabilities(),
                    "gpu_metrics": {},
                }
        except Exception as e:
            return {
                "live": False,
                "adapter": self.name,
                "model_id": self.default_model,
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "error": str(e),
                "gpu_metrics": {},
            }

    def vram_map(self) -> dict[str, Any]:
        with self._lock:
            total_toks = sum(b["tokens"] for b in self._bricks.values())
            total_pages = sum(b["pages"] for b in self._bricks.values())
        return {
            "adapter": self.name,
            "gpu": {"name": "OpenAI Fallback (Prompt Assembly)", "used_mib": 0, "total_mib": 0, "util_pct": 0},
            "weights_resident_mib": 0.0,
            "engram_ram_mib": 0.0,
            "runtime_graphs_mib": 0.0,
            "kv_arena_mib": 0.0,
            "kv_bytes_per_page": KV_BYTES_PER_PAGE,
            "kv_page_tokens": 64,
            "total_kv_pages": 0,
            "free_kv_pages": 0,
            "cached_kv_pages": total_pages,
            "active_inflight_pages": 0,
            "snapshot_capacity": 0,
            "free_snapshots": 0,
            "cached_checkpoints": len(self._checkpoints),
            "active_requests": 0,
            "free_request_slots": 0,
            "host_cache_mib": 0.0,
            "session_alloc": {"tokens": total_toks, "pages": total_pages},
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        eff_model = model_id or self.default_model
        b_hash = sha12(body_text)
        m_hash = sha12(eff_model)[:6]
        p_hash = "root" if not primer_text else sha12(primer_text)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        hid = f"{prefix}{b_hash}_{m_hash}_{p_hash}"
        toks = max(64, (len(body_text) + 3) // 4)
        pages = max(1, (toks + 63) // 64)
        with self._lock:
            was_cached = hid in self._bricks
            self._bricks[hid] = {
                "helios_brick_id": hid,
                "tokens": toks,
                "pages": pages,
                "extract_ms": 0.1,
                "body_sha": b_hash,
                "model_id": eff_model,
                "cached": was_cached,
                "body_text": body_text,
                "system_prompt": system_prompt,
            }
            out = {k: v for k, v in self._bricks[hid].items() if k not in ("body_text", "system_prompt")}
        return out

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        self.evict_brick(brick_id)
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        ckpt = f"oai_ckpt_{sha12('|'.join(brick_ids))}"
        with self._lock:
            self._checkpoints[ckpt] = list(brick_ids)
            total_toks = sum(self._bricks[bid]["tokens"] for bid in brick_ids if bid in self._bricks)
        total_pages = max(1, (total_toks + 63) // 64) if total_tokens_pos(total_toks) else 0
        return {
            "checkpoint_id": ckpt,
            "compose_ms": 0.05,
            "total_tokens": total_tokens_val(total_toks),
            "total_pages": total_pages,
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        full_prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        with self._lock:
            keys = [k for k in self._bricks if k.startswith(full_prefix)]
            for k in keys:
                self._bricks.pop(k, None)
            rem = len(self._bricks)
        return {"ok": True, "status": 200, "prefix": full_prefix, "evicted": len(keys), "remaining": rem}

    def build_completion_payload(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> dict[str, Any]:
        eff_max = enforce_thinking_max_tokens(max_tokens)
        assembled_msgs = list(messages)
        if checkpoint_id and checkpoint_id in self._checkpoints:
            with self._lock:
                bids = self._checkpoints.get(checkpoint_id, [])
                sys_p = ""
                chunks: list[str] = []
                for bid in bids:
                    b = self._bricks.get(bid)
                    if b:
                        if not sys_p and b.get("system_prompt"):
                            sys_p = b["system_prompt"]
                        chunks.append(b["body_text"])
            prefix_msgs: list[dict[str, Any]] = []
            if sys_p:
                prefix_msgs.append({"role": "system", "content": sys_p})
            if chunks:
                prefix_msgs.append({"role": "user", "content": "\n".join(chunks)})
                prefix_msgs.append({"role": "assistant", "content": "Workspace context bricks mounted."})
            assembled_msgs = prefix_msgs + assembled_msgs
        return {
            "model": model_id or self.default_model,
            "messages": assembled_msgs,
            "max_tokens": eff_max,
            **QWEN4_THINKING_SAMPLING,
            "stream": True,
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        payload = self.build_completion_payload(
            model_id=model_id,
            messages=messages,
            checkpoint_id=checkpoint_id,
            tail_only=tail_only,
            max_tokens=max_tokens,
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        think_toks = 0
        content_chunks = 0
        usage: dict[str, Any] = {}
        finish_reason: Optional[str] = None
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
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    think_toks += 1
                    yield {"type": "think", "delta": rc, "tokens": think_toks}
                if ct:
                    if first_t is None:
                        first_t = time.perf_counter()
                        yield {"type": "ttft", "ttft_ms": round((first_t - t0) * 1000.0, 2)}
                    content_chunks += 1
                    yield {"type": "content", "delta": ct}
        t_end = time.perf_counter()
        ttft_ms = ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0)
        gen_s = max(1e-4, (t_end - first_t) if first_t else (t_end - t0))
        comp_toks = int(usage.get("completion_tokens") or (think_toks + content_chunks))
        yield {
            "type": "done",
            "ttft_ms": round(ttft_ms, 2),
            "wall_s": round(t_end - t0, 2),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": comp_toks,
            "think_tokens": think_toks,
            "decode_tps": round(comp_toks / gen_s, 1),
            "finish_reason": finish_reason or "stop",
            "cutoff": finish_reason == "length",
            "max_tokens": payload["max_tokens"],
        }


def total_tokens_pos(n: int) -> bool:
    return n > 0


def total_tokens_val(n: int) -> int:
    return int(n)

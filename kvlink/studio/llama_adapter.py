"""Native KVLink Studio Layer-0 Adapter for the `llama.cpp` KVLink HTTP Server.

Connects KVLink Studio (`StudioKernel`) directly to `python3 -m kvlink.server`
with full Flare-parity capabilities:
  - Native modular KVBricks (`/v1/kv/{bricks,extract,mount,patch,evict,offload,reload,register_kvb3}`)
  - Real OpenAI SSE streaming (`/v1/chat/completions` with `stream: true`)
  - Live GGUF LoRA scaling (`lora_scale` / `dpo_scale`, Gate-1 dual-context base-KV isolated!)
  - Per-language `5.25 KiB` `loop_detector_profile` forwarding + `kvlink_loop` telemetry
  - Opt-in R1-0 `wait_governor` forwarding
  - Host DDR5 + NVMe TBW + Prometheus `/metrics` VRAM/arena map

Standalone module designed for zero merge conflict with active Studio UX work.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.studio.adapters import (
    DEFAULT_DPO_SCALE,
    DEFAULT_LOOP_DETECTOR_PROFILE,
    DEFAULT_TBW_24H_CAP_BYTES,
    MIN_THINKING_MAX_TOKENS,
    QWEN4_THINKING_SAMPLING,
    _RollingTBWTracker,
    _read_host_meminfo,
    _read_nvme_disk_usage,
    extract_loop_telemetry_event,
    helios_loop_breaker_profile,
    validate_dpo_scale,
    validate_loop_detector_profile,
)


class LlamaCppAdapter:
    """Native KVLink `llama.cpp` server adapter implementing `KVBackendAdapter`."""

    name = "llama_cpp"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8095",
        weights_dir: Optional[str | Path] = None,
        default_model: str = "kvlink-ecs",
        lora_path: str = "",
        dpo_scale: float = DEFAULT_DPO_SCALE,
        loop_detector_profile: str = DEFAULT_LOOP_DETECTOR_PROFILE,
        wait_governor: Optional[dict[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.weights_dir = str(weights_dir) if weights_dir else "/mnt/weights"
        self.default_model = default_model
        self.lora_path = lora_path
        self.dpo_scale = validate_dpo_scale(dpo_scale)
        self.loop_detector_profile = validate_loop_detector_profile(loop_detector_profile)
        self.wait_governor = dict(wait_governor) if wait_governor else None
        self._tbw_tracker = _RollingTBWTracker(cap_bytes=DEFAULT_TBW_24H_CAP_BYTES)
        self._ssd_offload_enabled = False
        self._brick_cache: dict[str, dict[str, Any]] = {}

    def set_loop_detector_profile(self, profile: str) -> dict[str, Any]:
        self.loop_detector_profile = validate_loop_detector_profile(profile)
        return {"loop_detector_profile": self.loop_detector_profile}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        val = validate_dpo_scale(scale)
        lora_resp: Optional[dict[str, Any]] = None
        code, data = self._post("/v1/lora/scale", {"scale": val}, timeout=5)
        if code == 200 and isinstance(data, dict) and data.get("ok"):
            lora_resp = data
        self.dpo_scale = val
        out: dict[str, Any] = {
            "ok": True,
            "dpo_scale": self.dpo_scale,
            "supports_live_dpo_scale": True,
            "mode": "live",
            "note": "llama.cpp Gate-1 dual-context GGUF LoRA live scale",
        }
        if lora_resp is not None:
            out["lora_patch"] = lora_resp
        return out

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "rope_remount": True,
            "shared_vram_fork": True,
            "physical_vram_map": True,
            "kv_page_tokens": 4,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "supports_kv_bricks_list": True,
            "supports_kv_offload": True,
            "ram_warm_supported": True,
            "nvme_cold_supported": self._ssd_offload_enabled,
            "supports_loop_telemetry": True,
            "supports_wait_governor": True,
            "supports_live_dpo_scale": True,
            "dpo_scale": self.dpo_scale,
            "dpo_scale_mode": "live",
            "dpo_scale_note": "llama.cpp Gate-1 GGUF LoRA live scale",
        }

    def _get_json(self, path: str, timeout: float = 3.0) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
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

    def health(self) -> dict[str, Any]:
        code, data = self._get_json("/health")
        if code == 200 and data.get("ok"):
            cfg = data.get("config") or {}
            self._ssd_offload_enabled = bool(cfg.get("use_nvme_kvb_cache", False))
            return {
                "live": True,
                "adapter": self.name,
                "model_id": str(data.get("model") or self.default_model),
                "endpoint": self.base_url,
                "capabilities": self.capabilities(),
                "gpu_metrics": {
                    "resident_open": bool(data.get("resident_open", False)),
                    "resident_repo_tokens": int(data.get("resident_repo_tokens", 0)),
                    "mounted_views": int(data.get("mounted_views", 0)),
                },
            }
        return {
            "live": False,
            "adapter": self.name,
            "model_id": self.default_model,
            "endpoint": self.base_url,
            "capabilities": self.capabilities(),
            "error": str(data.get("error", f"HTTP {code}")),
        }

    def list_engine_bricks(self) -> dict[str, Any]:
        code, data = self._get_json("/v1/kv/bricks")
        if code == 200 and data.get("ok"):
            arena = data.get("arena") or {}
            self._ssd_offload_enabled = bool(arena.get("ssd_offload_enabled", self._ssd_offload_enabled))
            return {
                "supported": True,
                "status": 200,
                "bricks": data.get("bricks") or [],
                "arena": arena,
            }
        return {"supported": False, "status": code, "error": data.get("error", f"HTTP {code}")}

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        tgt = str(target or "ram").strip().lower()
        if tgt == "nvme" and not immutable:
            raise ValueError("NVMe offload strictly requires immutable=True")
        code, data = self._post(
            "/v1/kv/offload",
            {
                "brick_ids": list(brick_ids),
                "target": tgt,
                "immutable": bool(immutable),
                "strip_state": bool(strip_state),
            },
        )
        if code == 200 and data.get("ok"):
            written = int(data.get("bytes_written", 0))
            if tgt == "nvme" and written > 0:
                self._tbw_tracker.record_write(written)
            return {
                "ok": True,
                "status": 200,
                "target": tgt,
                "bytes_written": written,
                "bytes_freed": int(data.get("bytes_freed", 0)),
                "tbw_24h_bytes": int(data.get("tbw_24h_bytes", self._tbw_tracker.total_24h_bytes())),
                "bricks": data.get("bricks") or [],
            }
        return {"ok": False, "status": code, "error": data.get("error", f"HTTP {code}")}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        code, data = self._post("/v1/kv/reload", {"brick_ids": list(brick_ids)})
        if code == 200 and data.get("ok"):
            return {"ok": True, "status": 200, "bricks": data.get("bricks") or []}
        return {"ok": False, "status": code, "error": data.get("error", f"HTTP {code}")}

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
        require_identity: bool = False,
    ) -> dict[str, Any]:
        code, data = self._post(
            "/v1/kv/register_kvb3",
            {
                "brick_id": brick_id,
                "kvb3_path": kvb3_path,
                "primer_hash_hex": primer_hash_hex,
                "state_stripped": bool(state_stripped),
                "require_identity": bool(require_identity),
            },
        )
        if code == 200 and data.get("ok"):
            self._brick_cache[brick_id] = data
            return {
                "ok": True,
                "status": 200,
                "supported": True,
                "brick_id": brick_id,
                "n_tokens": int(data.get("tokens", 0)),
                "read_ms": float(data.get("read_ms", 0.0)),
                "verify_ms": float(data.get("verify_ms", 0.0)),
                "io_mode": str(data.get("io_mode", "buffered")),
                "idx_k_contiguous": bool(data.get("idx_k_contiguous", False)),
                "state_stripped": bool(data.get("state_stripped", state_stripped)),
                "raw": data,
            }
        return {
            "ok": False,
            "status": code,
            "supported": code not in (404, 501),
            "error": data.get("error", f"HTTP {code}"),
        }

    def vram_map(self) -> dict[str, Any]:
        eng = self.list_engine_bricks()
        arena = eng.get("arena") or {}
        ram_info = _read_host_meminfo()
        nvme_info = _read_nvme_disk_usage(Path(self.weights_dir))
        ram_bytes = int(arena.get("total_ram_bytes", 0))
        disk_bytes = int(arena.get("total_disk_bytes", 0))
        tbw_24h = int(arena.get("tbw_24h_bytes", self._tbw_tracker.total_24h_bytes()))
        tbw_cap = int(arena.get("tbw_cap_bytes", DEFAULT_TBW_24H_CAP_BYTES))
        return {
            "adapter": self.name,
            "live": bool(eng.get("supported")),
            "host_ram": ram_info,
            "nvme": nvme_info,
            "arena": {
                "ram_bricks": int(arena.get("ram_bricks", 0)),
                "nvme_bricks": int(arena.get("nvme_bricks", 0)),
                "ram_mib": round(ram_bytes / (1024 * 1024), 2),
                "disk_mib": round(disk_bytes / (1024 * 1024), 2),
                "resident_tokens": int(arena.get("resident_tokens", 0)),
                "reader_n_ctx": int(arena.get("reader_n_ctx", 131072)),
                "ssd_offload_enabled": bool(arena.get("ssd_offload_enabled", False)),
                "tbw_24h_bytes": tbw_24h,
                "tbw_cap_bytes": tbw_cap,
                "cuda_fastpath_available": bool(arena.get("cuda_fastpath_available", False)),
                "cuda_sm_version": int(arena.get("cuda_sm_version", 0)),
            },
            "bricks": eng.get("bricks") or [],
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "brick_id": brick_id,
            "text": body_text,
            "chat_prefix_system": system_prompt,
        }
        code, data = self._post("/v1/kv/extract", payload)
        if code != 200 or not data.get("ok"):
            raise RuntimeError(f"llama_cpp /v1/kv/extract failed ({code}): {data}")
        self._brick_cache[brick_id] = data
        return {
            "ok": True,
            "brick_id": brick_id,
            "checkpoint_id": data.get("checkpoint_id", f"cp-{brick_id}"),
            "n_tokens": int(data.get("n_tokens", 0)),
            "n_pages": int(data.get("n_pages", 0)),
            "compile_ms": float(data.get("compile_ms", 0.0)),
            "io_mode": "pcie-ram-cached",
        }

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str,
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        return self.extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "decay_blend",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        code, data = self._post(
            "/v1/kv/mount",
            {
                "brick_ids": list(brick_ids),
                "compose_mode": compose_mode,
                "decay_gamma": float(gamma),
            },
        )
        if code != 200 or not data.get("ok"):
            raise RuntimeError(f"llama_cpp /v1/kv/mount failed ({code}): {data}")
        return {
            "ok": True,
            "checkpoint_id": str(data["checkpoint_id"]),
            "brick_ids": list(data.get("brick_ids") or brick_ids),
            "total_tokens": int(data.get("total_tokens", 0)),
            "n_pages": int(data.get("n_pages", 0)),
            "total_pages": int(data.get("total_pages", data.get("n_pages", 0))),
            "compose_mode": str(data.get("compose_mode", compose_mode)),
            "decay_gamma": float(data.get("decay_gamma", gamma)),
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        code, data = self._post("/v1/kv/evict", {"brick_ids": [brick_id]})
        self._brick_cache.pop(brick_id, None)
        return {"ok": code == 200 and bool(data.get("ok")), "status": code, "evicted": data.get("evicted") or []}

    def build_completion_payload(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        eff_max = max(int(max_tokens), MIN_THINKING_MAX_TOKENS)
        eff_scale = validate_dpo_scale(self.dpo_scale if dpo_scale is None else dpo_scale)
        eff_prof = validate_loop_detector_profile(
            self.loop_detector_profile if loop_detector_profile is None else loop_detector_profile
        )
        wire_prof = helios_loop_breaker_profile(eff_prof)
        payload: dict[str, Any] = {
            "model": model_id or self.default_model,
            "messages": messages,
            "max_tokens": eff_max,
            "stream": True,
            "temperature": QWEN4_THINKING_SAMPLING["temperature"],
            "top_p": QWEN4_THINKING_SAMPLING["top_p"],
            "top_k": QWEN4_THINKING_SAMPLING["top_k"],
            "presence_penalty": QWEN4_THINKING_SAMPLING["presence_penalty"],
            "lora_path": self.lora_path,
            "lora_scale": eff_scale,
            "dpo_scale": eff_scale,
            "loop_breaker_profile": wire_prof,
            "loop_detector_profile": eff_prof,
            "micro_loop_mode": "monitor_only" if eff_prof != "off" else "off",
            "include_loop_telemetry": True,
        }
        # Wave U6.3: prefer atomic inline modular brick list (`kvlink_brick_ids`) when supplied
        if brick_ids:
            payload["kvlink_brick_ids"] = [str(bid) for bid in brick_ids]
            payload["kvlink_compose_mode"] = str(compose_mode or "decay_blend")
            payload["kvlink_tail_only"] = bool(tail_only)
        elif checkpoint_id:
            payload["kvlink_checkpoint_id"] = checkpoint_id
            payload["kvlink_tail_only"] = bool(tail_only)
        if self.wait_governor:
            payload["wait_governor"] = self.wait_governor
        return payload

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
    ) -> Iterator[dict[str, Any]]:
        payload = self.build_completion_payload(
            model_id=model_id,
            messages=messages,
            checkpoint_id=checkpoint_id,
            tail_only=tail_only,
            max_tokens=max_tokens,
            dpo_scale=dpo_scale,
            loop_detector_profile=loop_detector_profile,
            brick_ids=brick_ids,
            compose_mode=compose_mode,
        )
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        usage: dict[str, Any] = {}
        think_toks = 0
        content_chunks = 0
        finish_reason: Optional[str] = None
        last_loop_ev: Optional[dict[str, Any]] = None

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
                loop_ev = extract_loop_telemetry_event(ev)
                if loop_ev is not None:
                    last_loop_ev = loop_ev
                    yield loop_ev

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
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        done_ev: dict[str, Any] = {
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
            "dpo_scale": payload["dpo_scale"],
            "dpo_scale_applied": True,
            "dpo_scale_mode": "live",
        }
        if last_loop_ev is not None:
            done_ev["kvlink_loop"] = {k: v for k, v in last_loop_ev.items() if k != "type"}
            done_ev["p_loop"] = last_loop_ev.get("p_loop")
        yield done_ev

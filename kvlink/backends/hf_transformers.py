"""Pure PyTorch / Hugging Face `transformers` KVLink Backend (`TransformersKVAdapter`).

Implements the full 13-method `KVBackendAdapter` Protocol from `kvlink.studio.adapters` so
any Hugging Face causal LM (Olmicro 2.7B NoPE, Inkling 2 Mini RelPos, Qwen, Llama, Gemma,
Mistral, etc.) plugs straight into:
  - KVLink Studio (`python3 -m kvlink.studio.server --adapter transformers --model <id>`)
  - Public Hugging Face Spaces (T4 / L4 / A10G / ZeroGPU — zero SM120 Blackwell requirement)
  - Interactive Mid-Bus Yoink Jupyter / Colab notebooks
  - Rapid PyTorch R&D (Stage 33D/33E/33F seam healing & variable-loop prototyping)

`torch` and `transformers` are strictly lazy-imported so core `kvlink` and Studio stay
zero-dependency when using Helios or llama.cpp.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from kvlink.arch import (
    ArchCapabilities,
    BrickKVPayload,
    KVArchAdapter,
    resolve_arch_adapter,
)
from kvlink.studio.adapters import (
    DEFAULT_DPO_SCALE,
    DEFAULT_NVME_ROOT,
    DEFAULT_TBW_24H_CAP_BYTES,
    MIN_THINKING_MAX_TOKENS,
    _read_host_meminfo,
    _read_nvme_disk_usage,
    _RollingTBWTracker,
    enforce_thinking_max_tokens,
    make_delimited_brick_prefix,
    sha12,
    validate_dpo_scale,
    validate_loop_detector_profile,
)


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError as exc:
        raise RuntimeError(
            "TransformersKVAdapter requires PyTorch (`pip install torch transformers`)."
        ) from exc


def _import_transformers() -> Any:
    try:
        import transformers  # type: ignore[import-not-found]
        return transformers
    except ImportError as exc:
        raise RuntimeError(
            "TransformersKVAdapter requires Hugging Face transformers (`pip install torch transformers`)."
        ) from exc


def _extract_kv_pairs_from_cache(past_key_values: Any) -> list[Optional[tuple[Any, Any]]]:
    """Extract per-layer `(k, v)` tensor tuples across `transformers` 4.4x–4.57+ cache APIs."""
    if past_key_values is None:
        return []
    # Transformers 4.55+ DynamicCache uses `.layers[i].keys` / `.layers[i].values`
    if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, Sequence):
        pairs: list[Optional[tuple[Any, Any]]] = []
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                pairs.append(None)
            else:
                pairs.append((k, v))
        return pairs
    # Transformers 4.40–4.54 DynamicCache uses `.key_cache` / `.value_cache`
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return [
            (k, v) if (k is not None and v is not None) else None
            for k, v in zip(past_key_values.key_cache, past_key_values.value_cache)
        ]
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        return [(kv[0], kv[1]) if kv is not None else None for kv in legacy]
    if isinstance(past_key_values, (list, tuple)):
        return [(kv[0], kv[1]) if kv is not None else None for kv in past_key_values]
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)!r}")


def _build_dynamic_cache(kv_layers: Sequence[Optional[tuple[Any, Any]]]) -> Any:
    """Build a fresh Hugging Face `DynamicCache` from per-layer `(k, v)` tensors."""
    transformers = _import_transformers()
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    del transformers
    cache = DynamicCache()
    for layer_idx, pair in enumerate(kv_layers):
        if pair is None:
            continue
        k, v = pair
        # Clone so generation mutating `cache` in-place never corrupts stored bricks.
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def _tensor_nbytes(t: Any) -> int:
    if t is None:
        return 0
    if hasattr(t, "nelement") and hasattr(t, "element_size"):
        return int(t.nelement()) * int(t.element_size())
    return 0


def _brick_nbytes(payload: BrickKVPayload) -> int:
    total = 0
    for pair in payload.kv_layers:
        if pair is not None:
            total += _tensor_nbytes(pair[0]) + _tensor_nbytes(pair[1])
    if payload.recurrent_state:
        for v in payload.recurrent_state.values():
            total += _tensor_nbytes(v)
    if payload.local_state:
        for v in payload.local_state.values():
            total += _tensor_nbytes(v)
    return total


def _move_payload_to_device(payload: BrickKVPayload, device: Any) -> BrickKVPayload:
    """Move all tensors in a `BrickKVPayload` to `device` (`'cpu'` or CUDA device)."""
    new_kv: list[Optional[tuple[Any, Any]]] = []
    for pair in payload.kv_layers:
        if pair is None:
            new_kv.append(None)
        else:
            new_kv.append((
                pair[0].to(device=device, non_blocking=True),
                pair[1].to(device=device, non_blocking=True),
            ))
    new_rec = None
    if payload.recurrent_state:
        new_rec = {
            k: (v.to(device=device, non_blocking=True) if hasattr(v, "to") else v)
            for k, v in payload.recurrent_state.items()
        }
    new_loc = None
    if payload.local_state:
        new_loc = {
            k: (v.to(device=device, non_blocking=True) if hasattr(v, "to") else v)
            for k, v in payload.local_state.items()
        }
    payload.kv_layers = new_kv
    payload.recurrent_state = new_rec
    payload.local_state = new_loc
    return payload


def _sample_next_token(
    logits: Any,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> int:
    """Deterministic argmax (temperature <= 0) or top-k/top-p sampling on `[1, vocab]` logits."""
    torch = _import_torch()
    row = logits[0].float()
    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(row, dim=-1).item())
    row = row / max(1e-5, float(temperature))
    if top_k and int(top_k) > 0 and int(top_k) < row.shape[-1]:
        vals, _ = torch.topk(row, int(top_k))
        row = row.masked_fill(row < vals[-1], float("-inf"))
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(row, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        row = torch.full_like(row, float("-inf"))
        row.scatter_(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(row, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits[0], dim=-1).item())
    return int(torch.multinomial(probs, num_samples=1).item())


@dataclass
class _MountedView:
    checkpoint_id: str
    brick_ids: list[str]
    compose_mode: str
    gamma: float
    apply_positional_relocation: bool
    total_tokens: int
    compose_ms: float
    telemetry: dict[str, Any] = field(default_factory=dict)


class TransformersKVAdapter:
    """Pure PyTorch / Hugging Face `transformers` Layer-0 KVLink Backend Adapter.

    Can be constructed either:
      - By passing `model_name_or_path` (lazy-loads via `AutoModelForCausalLM` & `AutoTokenizer`), or
      - By injecting pre-loaded `(model, tokenizer)` directly (great for notebooks & unit tests!).
    """

    name: str = "transformers_pytorch"

    def __init__(
        self,
        model_name_or_path: str = "",
        *,
        model: Any = None,
        tokenizer: Any = None,
        arch_adapter: Optional[KVArchAdapter] = None,
        arch_id: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
        brick_ns: str = "sl",
        dpo_scale: float = DEFAULT_DPO_SCALE,
        is_thinking_model: Optional[bool] = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path or "")
        self.default_model = self.model_name_or_path or getattr(getattr(model, "config", None), "_name_or_path", "hf-local")
        self.device_pref = str(device or "auto")
        self.dtype_pref = str(dtype or "auto")
        self.trust_remote_code = bool(trust_remote_code)
        self.brick_ns = brick_ns
        self.dpo_scale = validate_dpo_scale(dpo_scale)
        self.loop_detector_profile: str = "pooled_multilang"
        self._explicit_arch_id = arch_id
        self._is_thinking_override = is_thinking_model

        self._lock = threading.RLock()
        self._model: Any = model
        self._tokenizer: Any = tokenizer
        self._device: Any = None
        self._dtype: Any = None
        self._arch: KVArchAdapter = arch_adapter or resolve_arch_adapter(
            arch_id=arch_id,
            model_id=self.default_model,
            config=getattr(model, "config", None) if model is not None else None,
            model=model,
        )
        self._bricks: dict[str, BrickKVPayload] = {}
        self._brick_meta: dict[str, dict[str, Any]] = {}
        self._views: dict[str, _MountedView] = {}
        self._tbw_tracker = _RollingTBWTracker(cap_bytes=DEFAULT_TBW_24H_CAP_BYTES)
        self._last_compose_ms: float = 0.0

        if self._model is not None:
            self._init_loaded_model()

    # ------------------------------------------------------------------
    # Model Lifecycle & Arch Resolution
    # ------------------------------------------------------------------

    def _resolve_device_and_dtype(self) -> tuple[Any, Any]:
        torch = _import_torch()
        if self.device_pref == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(self.device_pref)

        dpref = self.dtype_pref.lower()
        if dpref == "auto":
            if dev.type == "cuda":
                dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dt = torch.float32
        elif dpref in ("bf16", "bfloat16"):
            dt = torch.bfloat16
        elif dpref in ("fp16", "float16"):
            dt = torch.float16
        elif dpref in ("fp32", "float32"):
            dt = torch.float32
        else:
            raise ValueError(f"Unsupported dtype={self.dtype_pref!r}")
        return dev, dt

    def _init_loaded_model(self) -> None:
        torch = _import_torch()
        params = list(self._model.parameters())
        if params:
            self._device = params[0].device
            self._dtype = params[0].dtype
        else:
            self._device, self._dtype = self._resolve_device_and_dtype()
        if hasattr(self._model, "eval"):
            self._model.eval()
        self._arch = resolve_arch_adapter(
            arch_id=self._explicit_arch_id,
            model_id=self.default_model,
            config=getattr(self._model, "config", None),
            model=self._model,
        )
        del torch

    def ensure_loaded(self) -> None:
        """Load Hugging Face model & tokenizer lazily on first use."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            if not self.model_name_or_path:
                raise RuntimeError("TransformersKVAdapter requires `model_name_or_path` or injected `(model, tokenizer)`.")
            transformers = _import_transformers()
            dev, dt = self._resolve_device_and_dtype()
            if self._tokenizer is None:
                self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                    self.model_name_or_path,
                    trust_remote_code=self.trust_remote_code,
                )
            if self._model is None:
                self._model = transformers.AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    torch_dtype=dt,
                    trust_remote_code=self.trust_remote_code,
                ).to(dev)
            self._init_loaded_model()

    @property
    def arch_adapter(self) -> KVArchAdapter:
        return self._arch

    @property
    def arch_capabilities(self) -> ArchCapabilities:
        return self._arch.capabilities()

    @property
    def is_thinking_model(self) -> bool:
        if self._is_thinking_override is not None:
            return self._is_thinking_override
        low = self.default_model.lower()
        return any(tag in low for tag in ("qwen4", "qwen3.8", "qwen3-8b", "deepseek-r1", "thinking", "reason", "inkling"))

    def set_loop_detector_profile(self, profile: str) -> dict[str, Any]:
        val = validate_loop_detector_profile(profile)
        self.loop_detector_profile = "pooled_multilang" if val == "auto" else val
        return {"loop_detector_profile": self.loop_detector_profile}

    def set_dpo_scale(self, scale: float) -> dict[str, Any]:
        self.dpo_scale = validate_dpo_scale(scale)
        return {
            "dpo_scale": self.dpo_scale,
            "supports_live_dpo_scale": False,
            "mode": "unavailable",
            "note": "PyTorch Transformers playground backend (no live DPO LoRA attached)",
        }

    def invalidate_cache_ids(self, brick_ids: Sequence[str]) -> None:
        with self._lock:
            for bid in brick_ids:
                self._bricks.pop(str(bid), None)
                self._brick_meta.pop(str(bid), None)

    def reset_last_alloc(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Layer-0 KVBackendAdapter Protocol Implementation (13 Methods)
    # ------------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        ac = self.arch_capabilities
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "rope_remount": True,
            "shared_vram_fork": True,
            "physical_vram_map": True,
            "kv_page_tokens": ac.page_tokens,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "supports_kv_bricks_list": True,
            "supports_kv_offload": True,
            "ram_warm_supported": True,
            "nvme_cold_supported": False,
            "supports_loop_telemetry": False,
            "supports_live_dpo_scale": False,
            "dpo_scale": self.dpo_scale,
            "dpo_scale_mode": "unavailable",
            "dpo_scale_note": "PyTorch/Transformers playground backend",
            "arch": ac.to_dict(),
        }

    def health(self) -> dict[str, Any]:
        loaded = self._model is not None and self._tokenizer is not None
        return {
            "live": True,
            "loaded": loaded,
            "adapter": self.name,
            "model_id": self.default_model,
            "endpoint": f"pytorch://{self._device or self.device_pref}/{self.default_model}",
            "capabilities": self.capabilities(),
            "gpu_metrics": {},
        }

    def list_engine_bricks(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for hid, payload in self._bricks.items():
                meta = self._brick_meta.get(hid, {})
                items.append({
                    "brick_id": hid,
                    "logical_id": meta.get("logical_id", hid),
                    "n_tokens": payload.n_tokens,
                    "orig_pos_offset": payload.orig_pos_offset,
                    "tier": payload.tier,
                    "state_stripped": payload.state_stripped,
                    "bytes": _brick_nbytes(payload),
                    "body_sha": meta.get("body_sha", ""),
                    "primer_sha": meta.get("primer_sha", ""),
                })
        return {"supported": True, "status": 200, "bricks": items, "count": len(items)}

    def vram_map(self) -> dict[str, Any]:
        ac = self.arch_capabilities
        page_tokens = max(1, ac.page_tokens)
        with self._lock:
            vram_bytes = sum(_brick_nbytes(b) for b in self._bricks.values() if b.tier == "vram")
            ram_bytes = sum(_brick_nbytes(b) for b in self._bricks.values() if b.tier == "ram")
            vram_toks = sum(b.n_tokens for b in self._bricks.values() if b.tier == "vram")
            total_toks = sum(b.n_tokens for b in self._bricks.values())
            total_pages = sum(max(1, math.ceil(b.n_tokens / page_tokens)) for b in self._bricks.values() if b.tier == "vram")

        gpu_info: dict[str, Any] = {
            "name": "PyTorch CPU",
            "used_mib": None,
            "total_mib": None,
            "util_pct": None,
            "provenance": "derived",
        }
        weights_mib: Optional[float] = None
        try:
            torch = _import_torch()
            if self._model is not None:
                w_bytes = sum(_tensor_nbytes(p) for p in self._model.parameters())
                weights_mib = round(w_bytes / (1024.0 * 1024.0), 1)
            if self._device is not None and self._device.type == "cuda" and torch.cuda.is_available():
                idx = self._device.index or 0
                props = torch.cuda.get_device_properties(idx)
                alloc = torch.cuda.memory_allocated(idx)
                gpu_info = {
                    "name": props.name,
                    "used_mib": round(alloc / (1024.0 * 1024.0), 1),
                    "total_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
                    "util_pct": None,
                    "provenance": "measured",
                }
        except Exception:
            pass

        host_ram = _read_host_meminfo()
        nvme = _read_nvme_disk_usage(DEFAULT_NVME_ROOT, fallback_root=Path.cwd())
        nvme["tbw_24h_bytes"] = self._tbw_tracker.total_24h_bytes()
        nvme["tbw_24h_gb"] = round(nvme["tbw_24h_bytes"] / (1024.0 ** 3), 3)
        nvme["tbw_24h_cap_bytes"] = self._tbw_tracker.cap_bytes
        nvme["tbw_24h_cap_gb"] = round(self._tbw_tracker.cap_bytes / (1024.0 ** 3), 1)
        nvme["tbw_provenance"] = "derived"
        nvme["immutable_only_policy"] = True

        kv_bpt = ac.estimate_kv_bytes_per_token() if hasattr(ac, "estimate_kv_bytes_per_token") else self._arch.estimate_kv_bytes_per_token()
        kv_bpp = ac.kv_bytes_per_page or (kv_bpt * page_tokens)
        vram_mib = round(vram_bytes / (1024.0 * 1024.0), 3)
        ram_mib = round(ram_bytes / (1024.0 * 1024.0), 3)

        return {
            "adapter": self.name,
            "gpu": gpu_info,
            "weights_resident_mib": weights_mib,
            "engram_ram_mib": 0.0,
            "runtime_graphs_mib": 0.0,
            "runtime_unaccounted_mib": None,
            "kv_arena_mib": vram_mib,
            "active_mounted_bus_mib": vram_mib,
            "cached_kv_mib": vram_mib,
            "snapshot_backing_mib": 0.0,
            "active_inflight_mib": 0.0,
            "free_kv_mib": None,
            "kv_bytes_per_page": kv_bpp,
            "kv_page_tokens": page_tokens,
            "total_kv_pages": total_pages,
            "free_kv_pages": None,
            "cached_kv_pages": total_pages,
            "snapshot_backing_pages": 0,
            "active_inflight_pages": 0,
            "snapshot_capacity": None,
            "free_snapshots": None,
            "snapshot_slots": {"free": None, "capacity": None, "used": 0, "provenance": "derived"},
            "cached_checkpoints": len(self._views),
            "active_requests": 0,
            "free_request_slots": 1,
            "host_cache_mib": ram_mib,
            "host_ram": host_ram,
            "helios_cgroup": {"pid": None, "cgroup_path": None, "used_mib": None, "cap_mib": None, "swap_cap_bytes": None, "provenance": "unavailable"},
            "nvme": nvme,
            "offload_capabilities": {
                "ram_warm_supported": True,
                "nvme_cold_supported": False,
                "supports_kv_bricks_list": True,
                "supports_kv_offload": True,
                "reason": "PyTorch GPU <-> Host CPU RAM tensor offload",
            },
            "segments": {"gpu_bar": [], "host_ram_bar": []},
            "provenance": {
                "gpu": gpu_info["provenance"],
                "weights": "measured" if weights_mib is not None else "unavailable",
                "arena": "measured",
                "snapshot_slots": "derived",
                "host_ram": host_ram.get("provenance", "unavailable"),
                "helios_cgroup": "unavailable",
                "nvme": nvme.get("provenance", "unavailable"),
                "tbw": "derived",
            },
            "session_alloc": {"tokens": vram_toks, "total_tokens_all_tiers": total_toks, "pages": total_pages},
        }

    def _encode_ids(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        out = self._tokenizer(text, add_special_tokens=add_special_tokens)
        ids = out["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def _resolve_brick_key(self, brick_id: str) -> Optional[str]:
        if brick_id in self._bricks:
            return brick_id
        pref = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        matches = [k for k in self._bricks if k.startswith(pref)]
        return matches[-1] if matches else None

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """Compile a standalone KV brick in PyTorch (with optional primer slicing per Law #10)."""
        self.ensure_loaded()
        torch = _import_torch()
        t0 = time.perf_counter()

        eff_model = model_id or self.default_model
        b_hash = sha12(body_text)
        m_hash = sha12(eff_model)[:6]
        p_hash = "root" if not primer_text else sha12(primer_text)
        prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        hid = f"{prefix}{b_hash}_{m_hash}_{p_hash}"

        with self._lock:
            if hid in self._bricks:
                payload = self._bricks[hid]
                if payload.tier != "vram":
                    _move_payload_to_device(payload, self._device)
                    payload.tier = "vram"
                meta = dict(self._brick_meta[hid])
                meta["cached"] = True
                meta["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                return meta

            # Encode primer + body cleanly so primer slice boundary matches Slot 0 verbatim (Law #10).
            prefix_ids: list[int] = []
            if primer_text:
                full_primer = f"{system_prompt}\n{primer_text}" if system_prompt else primer_text
                prefix_ids = self._encode_ids(full_primer, add_special_tokens=True)
            elif system_prompt:
                prefix_ids = self._encode_ids(system_prompt + "\n", add_special_tokens=True)

            body_ids = self._encode_ids(body_text, add_special_tokens=(len(prefix_ids) == 0))
            if not body_ids:
                body_ids = self._encode_ids("\n", add_special_tokens=False) or [0]

            if primer_text:
                full_ids = prefix_ids + body_ids
                slice_start = len(prefix_ids)
                orig_pos_offset = len(prefix_ids)
                stored_ids = list(body_ids)
            else:
                full_ids = prefix_ids + body_ids
                slice_start = 0
                orig_pos_offset = 0
                stored_ids = list(full_ids)

            t_fwd0 = time.perf_counter()
            input_t = torch.tensor([full_ids], dtype=torch.long, device=self._device)
            pos_t = torch.arange(len(full_ids), dtype=torch.long, device=self._device).unsqueeze(0)
            with torch.no_grad():
                out = self._model(
                    input_ids=input_t,
                    position_ids=pos_t,
                    use_cache=True,
                )
            extract_ms = (time.perf_counter() - t_fwd0) * 1000.0

            raw_pairs = _extract_kv_pairs_from_cache(out.past_key_values)
            sliced_pairs: list[Optional[tuple[Any, Any]]] = []
            for pair in raw_pairs:
                if pair is None:
                    sliced_pairs.append(None)
                else:
                    k, v = pair
                    sliced_pairs.append((
                        k[:, :, slice_start:, :].detach().contiguous(),
                        v[:, :, slice_start:, :].detach().contiguous(),
                    ))

            payload = BrickKVPayload(
                brick_id=hid,
                token_ids=stored_ids,
                orig_pos_offset=orig_pos_offset,
                kv_layers=sliced_pairs,
                primer_tokens=len(prefix_ids) if primer_text else 0,
                tier="vram",
                state_stripped=False,
                meta={
                    "logical_id": brick_id,
                    "body_sha": b_hash,
                    "primer_sha": p_hash,
                    "body_text": body_text,
                    "system_prompt": system_prompt,
                },
            )
            page_tokens = max(1, self.arch_capabilities.page_tokens)
            pages = max(1, math.ceil(payload.n_tokens / page_tokens))
            nbytes = _brick_nbytes(payload)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            meta_out = {
                "helios_brick_id": hid,
                "logical_id": brick_id,
                "tokens": payload.n_tokens,
                "pages": pages,
                "bytes": nbytes,
                "orig_pos_offset": orig_pos_offset,
                "primer_tokens": payload.primer_tokens,
                "tokens_provenance": "measured",
                "pages_provenance": "derived",
                "extract_ms": round(extract_ms, 3),
                "wall_ms": wall_ms,
                "body_sha": b_hash,
                "primer_sha": p_hash,
                "model_id": eff_model,
                "tier": "vram",
                "cached": False,
                "arch_id": self.arch_capabilities.arch_id,
            }
            self._bricks[hid] = payload
            self._brick_meta[hid] = meta_out
            return dict(meta_out)

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """In-place mid-bus brick edit: evicts old revision and re-encodes ONLY this brick."""
        t0 = time.perf_counter()
        self.evict_brick(brick_id)
        out = self.extract_brick(
            brick_id,
            body_text,
            system_prompt=system_prompt,
            primer_text=primer_text,
            model_id=model_id,
        )
        return {**out, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3), "kind": "patch"}

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        """Move bricks from active device (VRAM) into Host CPU RAM (`0` VRAM attention cost)."""
        tgt = str(target or "ram").strip().lower()
        if tgt == "nvme":
            if not immutable:
                raise ValueError("NVMe offload strictly requires immutable=True")
            return {
                "ok": False,
                "status": 501,
                "supported": False,
                "error": "TransformersKVAdapter currently supports target='ram' offload (GPU <-> CPU RAM)",
            }
        t0 = time.perf_counter()
        moved: list[str] = []
        moved_bytes = 0
        with self._lock:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    continue
                payload = self._bricks[key]
                if strip_state:
                    payload.recurrent_state = None
                    payload.local_state = None
                    payload.state_stripped = True
                _move_payload_to_device(payload, "cpu")
                payload.tier = "ram"
                if key in self._brick_meta:
                    self._brick_meta[key]["tier"] = "ram"
                moved.append(key)
                moved_bytes += _brick_nbytes(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "status": 200,
            "target": "ram",
            "offloaded": moved,
            "count": len(moved),
            "bytes": moved_bytes,
            "elapsed_ms": elapsed_ms,
            "strip_state": bool(strip_state),
        }

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        """DMA-reload offloaded bricks from Host CPU RAM back to active compute device (0 prefill!)."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        reloaded: list[str] = []
        reloaded_bytes = 0
        with self._lock:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    continue
                payload = self._bricks[key]
                _move_payload_to_device(payload, self._device)
                payload.tier = "vram"
                if key in self._brick_meta:
                    self._brick_meta[key]["tier"] = "vram"
                reloaded.append(key)
                reloaded_bytes += _brick_nbytes(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "status": 200,
            "reloaded": reloaded,
            "count": len(reloaded),
            "bytes": reloaded_bytes,
            "elapsed_ms": elapsed_ms,
        }

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        primer_hash_hex: str = "",
        state_stripped: bool = True,
    ) -> dict[str, Any]:
        del brick_id, kvb3_path, primer_hash_hex, state_stripped
        return {
            "ok": False,
            "status": 501,
            "supported": False,
            "error": "Binary KVB3 O_DIRECT registration targets Helios / llama.cpp backends",
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        """Evict a brick (by exact handle or logical prefix) from live memory."""
        full_prefix = make_delimited_brick_prefix(brick_id, ns=self.brick_ns)
        with self._lock:
            keys = [k for k in self._bricks if k == brick_id or k.startswith(full_prefix)]
            for k in keys:
                self._bricks.pop(k, None)
                self._brick_meta.pop(k, None)
            rem = len(self._bricks)
        return {
            "ok": True,
            "status": 200,
            "prefix": full_prefix,
            "evicted": len(keys),
            "remaining": rem,
        }

    def mount_bus(
        self,
        brick_ids: list[str],
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        *,
        apply_positional_relocation: bool = True,
    ) -> dict[str, Any]:
        """Validate & assemble a mounted KV bus view over `brick_ids` (resolving VRAM-active bricks)."""
        self.ensure_loaded()
        t0 = time.perf_counter()
        with self._lock:
            resolved_keys: list[str] = []
            payloads: list[BrickKVPayload] = []
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    raise KeyError(f"Brick {bid!r} is not extracted in TransformersKVAdapter")
                p = self._bricks[key]
                if p.tier != "vram":
                    raise RuntimeError(
                        f"Brick {bid!r} is offloaded to {p.tier!r}; call reload_bricks([{bid!r}]) before mounting"
                    )
                resolved_keys.append(key)
                payloads.append(p)

            _, _, _, telemetry = self._arch.compose_bricks(
                payloads,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
                device=self._device,
            )
            compose_ms = (time.perf_counter() - t0) * 1000.0
            self._last_compose_ms = compose_ms
            total_toks = int(telemetry.get("total_tokens", 0))
            page_tokens = max(1, self.arch_capabilities.page_tokens)
            total_pages = max(1, math.ceil(total_toks / page_tokens)) if total_toks > 0 else 0

            ckpt_sig = f"{'|'.join(resolved_keys)}|{compose_mode}|{gamma:.4f}|{int(apply_positional_relocation)}"
            ckpt_id = f"tf_ckpt_{hashlib.sha256(ckpt_sig.encode('utf-8')).hexdigest()[:12]}"
            self._views[ckpt_id] = _MountedView(
                checkpoint_id=ckpt_id,
                brick_ids=resolved_keys,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
                total_tokens=total_toks,
                compose_ms=compose_ms,
                telemetry=telemetry,
            )
        return {
            "checkpoint_id": ckpt_id,
            "compose_ms": round(compose_ms, 3),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "total_tokens": total_toks,
            "total_pages": total_pages,
            "io_mode": "pytorch-kvlink",
            "arch_id": self.arch_capabilities.arch_id,
            "positional_strategy": self.arch_capabilities.positional_strategy.value,
            "needs_key_rotation": self.arch_capabilities.needs_key_rotation,
            "rotated_bricks": telemetry.get("rotated_bricks", 0),
            "brick_spans": telemetry.get("brick_spans", []),
        }

    def _assemble_live_cache(
        self,
        *,
        brick_ids: Optional[Sequence[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        apply_positional_relocation: Optional[bool] = None,
    ) -> tuple[Any, int, float, dict[str, Any]]:
        t0 = time.perf_counter()
        resolved_ids: list[str] = []
        eff_mode = compose_mode
        eff_gamma = gamma
        eff_reloc = True if apply_positional_relocation is None else bool(apply_positional_relocation)
        if brick_ids:
            for bid in brick_ids:
                key = self._resolve_brick_key(bid)
                if key is None:
                    raise KeyError(f"Brick {bid!r} is not extracted")
                resolved_ids.append(key)
        elif checkpoint_id and checkpoint_id in self._views:
            v = self._views[checkpoint_id]
            resolved_ids = list(v.brick_ids)
            eff_mode = v.compose_mode
            eff_gamma = v.gamma
            if apply_positional_relocation is None:
                eff_reloc = v.apply_positional_relocation

        if not resolved_ids:
            return None, 0, 0.0, {"total_tokens": 0, "n_bricks": 0}

        payloads = []
        for key in resolved_ids:
            p = self._bricks[key]
            if p.tier != "vram":
                raise RuntimeError(f"Brick {key!r} is offloaded in {p.tier!r}; reload before querying")
            payloads.append(p)

        composed_kv, _, _, telemetry = self._arch.compose_bricks(
            payloads,
            compose_mode=eff_mode,
            gamma=eff_gamma,
            apply_positional_relocation=eff_reloc,
            device=self._device,
        )
        cache = _build_dynamic_cache(composed_kv)
        compose_ms = (time.perf_counter() - t0) * 1000.0
        return cache, int(telemetry.get("total_tokens", 0)), compose_ms, telemetry

    def _render_tail_ids(self, messages: Sequence[dict[str, Any]], *, tail_only: bool) -> list[int]:
        """Encode query tail messages cleanly without re-emitting mounted bricks."""
        if not messages:
            return self._encode_ids("\n", add_special_tokens=False)
        if not tail_only and hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
            try:
                ids = self._tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if isinstance(ids, dict) and "input_ids" in ids:
                    ids = ids["input_ids"]
                return [int(x) for x in ids]
            except Exception:
                pass
        chunks: list[str] = []
        for msg in messages:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "")
            if tail_only and role == "system":
                continue
            if role == "user":
                chunks.append(f"\nUser: {content}\nAssistant:")
            elif role == "assistant":
                chunks.append(f" {content}\n")
            else:
                chunks.append(f"\n[{role}] {content}\n")
        tail_text = "".join(chunks) or "\nAssistant:"
        return self._encode_ids(tail_text, add_special_tokens=False)

    def get_tail_logits(
        self,
        tail_text: str,
        *,
        brick_ids: Optional[Sequence[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        apply_positional_relocation: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Run a single forward pass on `tail_text` over the mounted KV bus and return final-token logits.

        Ideal for exact KL divergence / Gold-vs-Linked-vs-Ugly-Twin verification in tests and notebooks.
        """
        self.ensure_loaded()
        torch = _import_torch()
        with self._lock:
            cache, n_linked, compose_ms, telemetry = self._assemble_live_cache(
                brick_ids=brick_ids,
                checkpoint_id=checkpoint_id,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
            )
            tail_ids = self._encode_ids(tail_text, add_special_tokens=(n_linked == 0))
            if not tail_ids:
                tail_ids = [0]
            t_fwd = time.perf_counter()
            inp = torch.tensor([tail_ids], dtype=torch.long, device=self._device)
            n_tail = len(tail_ids)
            pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=self._device).unsqueeze(0)
            attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=self._device)
            kwargs: dict[str, Any] = {
                "input_ids": inp,
                "position_ids": pos,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if cache is not None:
                kwargs["past_key_values"] = cache
                kwargs["cache_position"] = pos[0]
            with torch.no_grad():
                out = self._model(**kwargs)
            fwd_ms = (time.perf_counter() - t_fwd) * 1000.0
            last_logits = out.logits[:, -1, :].detach().float().cpu()
            return {
                "logits": last_logits,
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
                "compose_ms": round(compose_ms, 3),
                "forward_ms": round(fwd_ms, 3),
                "telemetry": telemetry,
            }

    def stream_completion(
        self,
        model_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        brick_ids: Optional[list[str]] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        apply_positional_relocation: bool = True,
        raw_tail_text: Optional[str] = None,
        enforce_64k_floor: Optional[bool] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream tokens directly from the live assembled PyTorch KV cache (0 re-prefill of mounted bricks!)."""
        del model_id, dpo_scale, loop_detector_profile
        self.ensure_loaded()
        torch = _import_torch()

        should_floor = self.is_thinking_model if enforce_64k_floor is None else bool(enforce_64k_floor)
        eff_max = enforce_thinking_max_tokens(max_tokens) if should_floor else max(1, int(max_tokens))

        t0 = time.perf_counter()
        with self._lock:
            cache, n_linked, compose_ms, telemetry = self._assemble_live_cache(
                brick_ids=brick_ids,
                checkpoint_id=checkpoint_id,
                compose_mode=compose_mode,
                gamma=gamma,
                apply_positional_relocation=apply_positional_relocation,
            )
            if raw_tail_text is not None:
                tail_ids = self._encode_ids(raw_tail_text, add_special_tokens=(n_linked == 0))
            else:
                tail_ids = self._render_tail_ids(messages or [], tail_only=(tail_only or n_linked > 0))
            if not tail_ids:
                tail_ids = [0]

            eos_ids: set[int] = set()
            raw_eos = getattr(self._tokenizer, "eos_token_id", None)
            if isinstance(raw_eos, int):
                eos_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in raw_eos if x is not None)
            cfg_eos = getattr(getattr(self._model, "config", None), "eos_token_id", None)
            if isinstance(cfg_eos, int):
                eos_ids.add(cfg_eos)
            elif isinstance(cfg_eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in cfg_eos if x is not None)

            n_tail = len(tail_ids)
            inp = torch.tensor([tail_ids], dtype=torch.long, device=self._device)
            pos = torch.arange(n_linked, n_linked + n_tail, dtype=torch.long, device=self._device).unsqueeze(0)
            attn_mask = torch.ones((1, n_linked + n_tail), dtype=torch.long, device=self._device)
            kwargs: dict[str, Any] = {
                "input_ids": inp,
                "position_ids": pos,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if cache is not None:
                kwargs["past_key_values"] = cache
                kwargs["cache_position"] = pos[0]

            with torch.no_grad():
                out = self._model(**kwargs)
            live_cache = out.past_key_values
            cur_len = n_linked + n_tail

            first_t = time.perf_counter()
            ttft_ms = (first_t - t0) * 1000.0
            yield {
                "type": "ttft",
                "ttft_ms": round(ttft_ms, 2),
                "compose_ms": round(compose_ms, 3),
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
            }

            ac = self.arch_capabilities
            in_think = False
            think_toks = 0
            gen_ids: list[int] = []
            finish_reason = "length"
            prev_text = ""

            next_logits = out.logits[:, -1, :]
            for _ in range(eff_max):
                nxt = _sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
                if nxt in eos_ids:
                    finish_reason = "stop"
                    break
                gen_ids.append(nxt)
                decoded = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
                delta = decoded[len(prev_text):]
                prev_text = decoded

                if ac.thinking_open and ac.thinking_open in delta:
                    in_think = True
                if in_think:
                    think_toks += 1
                    yield {"type": "think", "delta": delta, "tokens": think_toks}
                    if ac.thinking_close and ac.thinking_close in delta:
                        in_think = False
                elif delta:
                    yield {"type": "content", "delta": delta}

                step_inp = torch.tensor([[nxt]], dtype=torch.long, device=self._device)
                step_pos = torch.tensor([[cur_len]], dtype=torch.long, device=self._device)
                attn_mask = torch.ones((1, cur_len + 1), dtype=torch.long, device=self._device)
                with torch.no_grad():
                    out = self._model(
                        input_ids=step_inp,
                        position_ids=step_pos,
                        cache_position=step_pos[0],
                        attention_mask=attn_mask,
                        past_key_values=live_cache,
                        use_cache=True,
                    )
                live_cache = out.past_key_values
                next_logits = out.logits[:, -1, :]
                cur_len += 1

            t_end = time.perf_counter()
            gen_s = max(1e-4, t_end - first_t)
            comp_toks = len(gen_ids)
            yield {
                "type": "done",
                "ttft_ms": round(ttft_ms, 2),
                "compose_ms": round(compose_ms, 3),
                "wall_s": round(t_end - t0, 3),
                "prompt_tokens": n_linked + n_tail,
                "linked_tokens": n_linked,
                "tail_tokens": n_tail,
                "completion_tokens": comp_toks,
                "think_tokens": think_toks,
                "decode_tps": round(comp_toks / gen_s, 1),
                "finish_reason": finish_reason,
                "cutoff": finish_reason == "length",
                "max_tokens": eff_max,
                "dpo_scale": self.dpo_scale,
                "dpo_scale_applied": False,
                "dpo_scale_mode": "unavailable",
                "arch_id": ac.arch_id,
                "telemetry": telemetry,
            }

    def generate_text(
        self,
        prompt: str,
        *,
        brick_ids: Optional[list[str]] = None,
        checkpoint_id: Optional[str] = None,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        apply_positional_relocation: bool = True,
        enforce_64k_floor: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Convenience synchronous helper for notebooks, scripts, and tests."""
        think_parts: list[str] = []
        content_parts: list[str] = []
        done: dict[str, Any] = {}
        for ev in self.stream_completion(
            raw_tail_text=prompt,
            brick_ids=brick_ids,
            checkpoint_id=checkpoint_id,
            compose_mode=compose_mode,
            gamma=gamma,
            max_tokens=max_new_tokens,
            temperature=temperature,
            apply_positional_relocation=apply_positional_relocation,
            enforce_64k_floor=enforce_64k_floor,
        ):
            et = ev.get("type")
            if et == "think":
                think_parts.append(str(ev.get("delta") or ""))
            elif et == "content":
                content_parts.append(str(ev.get("delta") or ""))
            elif et == "done":
                done = ev
        return {
            "text": "".join(content_parts),
            "thinking": "".join(think_parts),
            **done,
        }


def create_transformers_adapter(
    model_name_or_path: str,
    *,
    arch_id: Optional[str] = None,
    device: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = False,
) -> TransformersKVAdapter:
    """Factory used by `kvlink.studio.server` (`--adapter transformers`) and HF Spaces."""
    return TransformersKVAdapter(
        model_name_or_path=model_name_or_path,
        arch_id=arch_id,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
    )

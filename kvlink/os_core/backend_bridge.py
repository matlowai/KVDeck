"""Adapter-agnostic Backend Bridge for `kvlink.os_core` (`BackendBridge`).

Normalizes differences across Layer-0 `KVBackendAdapter` implementations:
  - `HeliosAdapter` (HTTP SM120 / Blackwell with GDN + QSA, `_last_model_id`, `shared_vram_fork`)
  - `TransformersKVAdapter` (in-process PyTorch with `arch_capabilities`, `default_model`)
  - `OpenAIFallbackAdapter` (prompt-assembly fallback with `default_model`)
  - Custom mock or classifier adapters (`is_thinking_model=False`)

Enforces the hard 64k (`65536`) minimum output token ceiling on every thinking/reasoning
model while permitting concise deterministic verdicts on explicit non-thinking classifier
backends, and tracks `MeanGen`, `MaxGen`, and `Cutoffs` across turns and watcher audits.
"""
from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Optional, Sequence

from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS

DEFAULT_CLASSIFIER_MAX_TOKENS: int = 256
DEFAULT_HTTP_MAX_PARALLEL_LANES: int = 4


@dataclass
class GenerationTelemetry:
    """Thread-safe accumulator for mandatory `MeanGen`, `MaxGen`, and `Cutoffs` telemetry."""

    runs: int = 0
    total_gen_tokens: int = 0
    max_gen: int = 0
    cutoffs: int = 0
    by_lane: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def mean_gen(self) -> float:
        return round(self.total_gen_tokens / float(self.runs), 2) if self.runs > 0 else 0.0

    @property
    def cutoff_rate(self) -> float:
        return round(self.cutoffs / float(self.runs), 4) if self.runs > 0 else 0.0

    def record(
        self,
        completion_tokens: int,
        *,
        cutoff: bool = False,
        lane: str = "main",
    ) -> None:
        toks = max(0, int(completion_tokens or 0))
        self.runs += 1
        self.total_gen_tokens += toks
        if toks > self.max_gen:
            self.max_gen = toks
        if cutoff:
            self.cutoffs += 1

        bucket = self.by_lane.setdefault(
            lane,
            {"runs": 0, "total_gen_tokens": 0, "max_gen": 0, "cutoffs": 0},
        )
        bucket["runs"] += 1
        bucket["total_gen_tokens"] += toks
        if toks > bucket["max_gen"]:
            bucket["max_gen"] = toks
        if cutoff:
            bucket["cutoffs"] += 1

    def summary(self) -> dict[str, Any]:
        lanes_out: dict[str, dict[str, Any]] = {}
        for k, b in self.by_lane.items():
            r = b["runs"]
            lanes_out[k] = {
                "runs": r,
                "mean_gen": round(b["total_gen_tokens"] / float(r), 2) if r > 0 else 0.0,
                "max_gen": b["max_gen"],
                "cutoffs": b["cutoffs"],
            }
        return {
            "runs": self.runs,
            "mean_gen": self.mean_gen,
            "max_gen": self.max_gen,
            "cutoffs": self.cutoffs,
            "cutoff_rate": self.cutoff_rate,
            "MeanGen": self.mean_gen,
            "MaxGen": self.max_gen,
            "Cutoffs": self.cutoffs,
            "by_lane": lanes_out,
        }


def _safe_capabilities(adapter: Any) -> dict[str, Any]:
    cap_fn = getattr(adapter, "capabilities", None)
    if callable(cap_fn):
        try:
            res = cap_fn()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    return {}


def _get_arch_capabilities(adapter: Any) -> Any:
    ac = getattr(adapter, "arch_capabilities", None)
    if ac is not None:
        return ac
    arch_adapter = getattr(adapter, "arch_adapter", None)
    if arch_adapter is not None and callable(getattr(arch_adapter, "capabilities", None)):
        try:
            return arch_adapter.capabilities()
        except Exception:
            return None
    return None


def _is_gdn_or_helios_adapter(adapter: Any) -> bool:
    name = str(getattr(adapter, "name", "") or "").lower()
    if "helios" in name or "flare" in name or "llama_cpp" in name:
        return True
    ac = _get_arch_capabilities(adapter)
    if ac is not None:
        st = getattr(ac, "state_strategy", None)
        st_val = getattr(st, "value", st)
        if str(st_val or "").lower() == "gdn_recurrent":
            return True
    caps = _safe_capabilities(adapter)
    arch_dict = caps.get("arch")
    if isinstance(arch_dict, Mapping):
        if str(arch_dict.get("state_strategy") or "").lower() == "gdn_recurrent":
            return True
    return False


def _is_in_process_pytorch_adapter(adapter: Any) -> bool:
    name = str(getattr(adapter, "name", "") or "").lower()
    if "transformers" in name or "pytorch" in name:
        return True
    if hasattr(adapter, "arch_adapter") and hasattr(adapter, "_model"):
        return True
    caps = _safe_capabilities(adapter)
    if caps.get("in_process_pytorch") is True:
        return True
    return False


def is_thinking_backend(
    adapter: Any,
    *,
    override: Optional[bool] = None,
) -> bool:
    """Return True if `adapter` runs a thinking/reasoning model (fail-closed to True)."""
    if override is not None:
        return bool(override)
    explicit = getattr(adapter, "is_thinking_model", None)
    if isinstance(explicit, bool):
        return explicit
    caps = _safe_capabilities(adapter)
    if isinstance(caps.get("is_thinking_model"), bool):
        return bool(caps["is_thinking_model"])
    return True


class BackendBridge:
    """Capability-aware adapter bridge with 64k floor enforcement & generation telemetry."""

    def __init__(
        self,
        adapter: Any,
        *,
        is_thinking_model: Optional[bool] = None,
        max_parallel_cap: int = DEFAULT_HTTP_MAX_PARALLEL_LANES,
    ) -> None:
        self.adapter = adapter
        self._is_thinking_override = is_thinking_model
        self._max_parallel_cap = max(1, int(max_parallel_cap))
        self._lock = threading.RLock()
        self._health_probed_ids: set[int] = set()
        self._cached_model_ids: dict[int, str] = {}
        self._telemetry = GenerationTelemetry()

    def resolve_model_id(self, adapter: Optional[Any] = None) -> str:
        """Resolve model ID across Transformers, OpenAI fallback, and Helios (lazy single health probe)."""
        target = self.adapter if adapter is None else adapter
        aid = id(target)

        def_model = str(getattr(target, "default_model", "") or "").strip()
        if def_model and def_model.lower() != "unknown":
            return def_model

        last_model = str(getattr(target, "_last_model_id", "") or "").strip()
        if last_model and last_model.lower() != "unknown":
            return last_model

        with self._lock:
            cached = self._cached_model_ids.get(aid)
            if cached:
                return cached
            already_probed = aid in self._health_probed_ids
            if not already_probed:
                self._health_probed_ids.add(aid)

        if not already_probed:
            health_fn = getattr(target, "health", None)
            if callable(health_fn):
                try:
                    h = health_fn()
                    if isinstance(h, Mapping):
                        mid = str(h.get("model_id") or "").strip()
                        if mid and mid.lower() != "unknown":
                            with self._lock:
                                self._cached_model_ids[aid] = mid
                            return mid
                except Exception:
                    pass
            # Re-check `_last_model_id` in case `health()` populated it
            last_after = str(getattr(target, "_last_model_id", "") or "").strip()
            if last_after and last_after.lower() != "unknown":
                with self._lock:
                    self._cached_model_ids[aid] = last_after
                return last_after

        fallback = str(getattr(target, "model_name_or_path", "") or "").strip()
        return fallback

    def select_compose_mode(
        self,
        adapter: Optional[Any] = None,
        bricks_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> str:
        """Pick safe KV compose mode honoring `#376` Bug #2 (`naive_last` for <=2 bricks; `decay_blend` only for >=3)."""
        target = self.adapter if adapter is None else adapter
        ac = _get_arch_capabilities(target)
        ac_mode = str(getattr(ac, "default_compose_mode", "") or "").strip() if ac is not None else ""
        caps = _safe_capabilities(target)
        cap_arch = caps.get("arch") if isinstance(caps.get("arch"), Mapping) else {}
        cap_mode = str(cap_arch.get("default_compose_mode") or caps.get("default_compose_mode") or "").strip()

        is_gdn = _is_gdn_or_helios_adapter(target)
        # #376 Bug #2 fix: `[b0]` or `[b0, f1]` (<=2 bricks) already carries exact GDN(b0 + f1)
        # from primer-conditioned extraction; applying decay_blend(0.65) overwrites 65% of f1 with bare b0!
        if bricks_meta is not None and len(bricks_meta) <= 2:
            if is_gdn or ac_mode == "decay_blend" or cap_mode == "decay_blend":
                return "naive_last"

        has_stripped_non_final = False
        if bricks_meta and len(bricks_meta) >= 3:
            for meta in bricks_meta[:-1]:
                if isinstance(meta, Mapping) and (meta.get("state_stripped") or meta.get("stripped")):
                    has_stripped_non_final = True
                    break

        if is_gdn and has_stripped_non_final:
            return "decay_blend"
        if ac_mode:
            return ac_mode
        if cap_mode:
            return cap_mode
        if is_gdn:
            return "decay_blend"
        return "naive_last"

    def should_strip_on_offload(
        self,
        adapter: Optional[Any] = None,
        is_tail: bool = False,
        *,
        is_sole_tail: bool = False,
    ) -> bool:
        """Return False for tail bricks or GDN sole-tail, True for non-final bricks when safe."""
        target = self.adapter if adapter is None else adapter
        if is_tail or is_sole_tail:
            return False
        caps = _safe_capabilities(target)
        if caps.get("strip_state_safe") is False:
            return False
        return True

    def supports_inline_brick_ids(self, adapter: Optional[Any] = None) -> bool:
        """Return True if `adapter.stream_completion` accepts atomic inline `brick_ids` (avoiding `/v1/kv/mount` churn)."""
        target = self.adapter if adapter is None else adapter
        stream_fn = getattr(target, "stream_completion", None)
        if not callable(stream_fn):
            return False
        try:
            params = inspect.signature(stream_fn).parameters
        except (TypeError, ValueError):
            return False
        if "brick_ids" in params:
            return True
        for p in params.values():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                return bool(_safe_capabilities(target).get("native_kv_bricks", False))
        return False

    def max_parallel_lanes(self, adapter: Optional[Any] = None) -> int:
        """Allow up to 4 concurrent lanes on HTTP adapters with `shared_vram_fork`, else 1 on in-process PyTorch."""
        target = self.adapter if adapter is None else adapter
        if _is_in_process_pytorch_adapter(target):
            return 1
        caps = _safe_capabilities(target)
        if caps.get("shared_vram_fork") is True:
            return min(DEFAULT_HTTP_MAX_PARALLEL_LANES, self._max_parallel_cap)
        return 1

    def is_thinking_model(self, adapter: Optional[Any] = None) -> bool:
        target = self.adapter if adapter is None else adapter
        eff_override = self._is_thinking_override if target is self.adapter else None
        return is_thinking_backend(target, override=eff_override)

    def normalize_max_tokens(
        self,
        adapter: Optional[Any] = None,
        requested: Optional[int] = None,
        *,
        is_classifier: bool = False,
    ) -> int:
        """Enforce >= 65536 whenever a thinking model is active; allow concise verdicts on explicit non-thinking classifiers."""
        target = self.adapter if adapter is None else adapter
        thinking = self.is_thinking_model(target)
        if thinking:
            if requested is None:
                return MIN_THINKING_MAX_TOKENS
            return max(int(requested), MIN_THINKING_MAX_TOKENS)
        if is_classifier:
            if requested is None:
                return DEFAULT_CLASSIFIER_MAX_TOKENS
            return max(1, int(requested))
        if requested is None:
            return MIN_THINKING_MAX_TOKENS
        return max(1, int(requested))

    def record_generation(
        self,
        completion_tokens: int,
        *,
        cutoff: bool = False,
        lane: str = "main",
    ) -> None:
        with self._lock:
            self._telemetry.record(completion_tokens, cutoff=cutoff, lane=lane)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return self._telemetry.summary()

    def stream_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        brick_ids: Optional[list[str]] = None,
        compose_mode: Optional[str] = None,
        tail_only: bool = True,
        max_tokens: Optional[int] = None,
        is_classifier: bool = False,
        lane: str = "main",
        adapter: Optional[Any] = None,
        bricks_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        """Invoke `stream_completion` with resolved model ID, 64k floor, inline `brick_ids`, and telemetry tracking."""
        target = self.adapter if adapter is None else adapter
        eff_model = self.resolve_model_id(target)
        eff_max = self.normalize_max_tokens(target, max_tokens, is_classifier=is_classifier)
        eff_compose = compose_mode or self.select_compose_mode(target, bricks_meta=bricks_meta)

        stream_kwargs: dict[str, Any] = {
            "model_id": eff_model,
            "messages": messages,
            "tail_only": tail_only,
            "max_tokens": eff_max,
        }

        try:
            sig = inspect.signature(target.stream_completion).parameters
        except (TypeError, ValueError):
            sig = {}

        if brick_ids:
            if self.supports_inline_brick_ids(target):
                stream_kwargs["brick_ids"] = list(brick_ids)
                if "compose_mode" in sig:
                    stream_kwargs["compose_mode"] = eff_compose
            else:
                mres = target.mount_bus(list(brick_ids), compose_mode=eff_compose)
                stream_kwargs["checkpoint_id"] = mres.get("checkpoint_id")

        if "enforce_64k_floor" in sig and not self.is_thinking_model(target):
            stream_kwargs["enforce_64k_floor"] = False

        done_seen = False
        fallback_chunks = 0
        for ev in target.stream_completion(**stream_kwargs):
            ev_type = ev.get("type")
            if ev_type in ("content", "think"):
                fallback_chunks += 1
            elif ev_type == "done":
                done_seen = True
                comp_toks = int(ev.get("completion_tokens") or fallback_chunks)
                cutoff = bool(ev.get("cutoff") or ev.get("finish_reason") == "length")
                self.record_generation(comp_toks, cutoff=cutoff, lane=lane)
            yield ev

        if not done_seen:
            self.record_generation(fallback_chunks, cutoff=False, lane=lane)


def resolve_model_id(adapter: Any) -> str:
    return BackendBridge(adapter).resolve_model_id(adapter)


def select_compose_mode(adapter: Any, bricks_meta: Optional[Sequence[Mapping[str, Any]]] = None) -> str:
    return BackendBridge(adapter).select_compose_mode(adapter, bricks_meta=bricks_meta)


def should_strip_on_offload(adapter: Any, is_tail: bool = False, *, is_sole_tail: bool = False) -> bool:
    return BackendBridge(adapter).should_strip_on_offload(adapter, is_tail=is_tail, is_sole_tail=is_sole_tail)


def supports_inline_brick_ids(adapter: Any) -> bool:
    return BackendBridge(adapter).supports_inline_brick_ids(adapter)


def max_parallel_lanes(adapter: Any) -> int:
    return BackendBridge(adapter).max_parallel_lanes(adapter)


def normalize_max_tokens(adapter: Any, requested: Optional[int], *, is_classifier: bool = False) -> int:
    return BackendBridge(adapter).normalize_max_tokens(adapter, requested, is_classifier=is_classifier)

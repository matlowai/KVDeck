"""Chimera 6-Organ Path-B Operating Model ABI (`kvlink.chimera.abi`).

Defines immutable, stdlib-only contracts for the separate-then-bridged 6-organ
Chimera runtime:
  1. EAR    — Speech/Prosody perception (`MOSS-Audio-8B D10-v2` / `Gemma-4`)
  2. REFLEX — Sub-100 ms VAD, Smart Turn, VoE dead-zone (`alpha=0`) & barge-in
  3. BRAIN  — Reasoning LLM (`Qwen4-35B-A3B` / `flare-h7-lightning-5m`, `max_tokens=262144`)
  4. MEMORY — Composable `.kvcore/` `B10` tombstones + `W0` + `.kvb` paging
  5. MOUTH  — Streaming `24 kHz` TTS (`StatefulCausalStreamDecoder` v2) + `<say>` normalizer
  6. WORLD  — Spatial/Screen conditioning (`MiniMax-H3` / 3DGS, unmixed `command`/`achieved`)

Enforced invariants:
  - Pure stdlib only — zero eager ``torch`` or ``numpy`` imports.
  - Every organ constructs cleanly without a GPU backend loaded (`available=False`).
  - ``Evidence.OBSERVED`` and ``Evidence.VERIFIED`` require at least one ``EvidenceRef``.
  - ``CapabilityState.UNSUPPORTED`` and ``Evidence.UNSUPPORTED`` must travel together.
  - ``CapabilityState.POLICY_DISABLED`` requires a non-empty ``reason``.
  - No placement smuggling: ``HardwareRequirement`` and ``ProviderDescriptor`` reject
    any field name containing ``device_id``, ``gpu_index``, or ``node`` at import time.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from itertools import count
import threading
import time
from types import MappingProxyType
from typing import Any

ABI_VERSION = "0.1"
DEFAULT_BRAIN_MAX_TOKENS = 262_144
HARD_MIN_BRAIN_MAX_TOKENS = 65_536

_FORBIDDEN_PLACEMENT_TOKENS = ("device_id", "gpu_index", "node")


class DescriptorError(ValueError):
    """Raised when an organ descriptor violates ABI evidence or placement rules."""


class OrganRole(Enum):
    """Canonical six-organ roles of the Chimera Path-B operating model."""

    EAR = "ear"
    REFLEX = "reflex"
    BRAIN = "brain"
    MEMORY = "memory"
    MOUTH = "mouth"
    WORLD = "world"


class CapabilityState(Enum):
    """Deployment state of a declared organ capability."""

    INTRINSIC = "intrinsic"
    ENABLED = "enabled"
    POLICY_DISABLED = "policy_disabled"
    UNSUPPORTED = "unsupported"


class Evidence(Enum):
    """Evidentiary backing for a capability claim or timing/resource measurement."""

    CLAIMED = "claimed"
    OBSERVED = "observed"
    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class GenerationMode(Enum):
    """Incremental vs phrase/utterance emission granularity."""

    INCREMENTAL_AUDIO = "incremental_audio"
    COMPLETE_PHRASE = "complete_phrase"
    COMPLETE_UTTERANCE = "complete_utterance"


class CancellationMode(Enum):
    """What cancelling an active turn/synthesis token actually stops."""

    OUTPUT_ONLY = "output_only"
    COOPERATIVE_GENERATION = "cooperative_generation"
    HARD_WORKER_TERMINATION = "hard_worker_termination"


class UnsupportedAction(Enum):
    """Allowed degradation behaviors when an unsupported capability is requested."""

    REFUSE = "refuse"
    DEGRADE_VISIBLY = "degrade_visibly"


class SpeculativeTurnState(Enum):
    """Five-state Speculative Predictive Listening (`Think-While-Listening`) FSM."""

    LISTENING = "LISTENING"
    SPECULATIVE_THINK = "SPECULATIVE_THINK"
    COURSE_CORRECT_SIGKV = "COURSE_CORRECT_SIGKV"
    YIELD_SPEAK = "YIELD_SPEAK"
    BARGE_IN_FLUSH = "BARGE_IN_FLUSH"


_EVIDENCE_NEEDS_REFS = frozenset({Evidence.OBSERVED, Evidence.VERIFIED})


def parse_abi_version(version: str) -> tuple[int, int]:
    """Validate and parse a ``major.minor`` ABI version string."""
    parts = str(version or "").strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise DescriptorError(f"Invalid abi_version {version!r}; expected 'major.minor'")
    return int(parts[0]), int(parts[1])


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """Immutable pointer ``(namespace, locator)`` to an empirical record."""

    namespace: str
    locator: str

    def __post_init__(self) -> None:
        if not str(self.namespace or "").strip() or not str(self.locator or "").strip():
            raise DescriptorError("EvidenceRef requires non-empty namespace and locator")

    def to_dict(self) -> dict[str, str]:
        return {"namespace": self.namespace, "locator": self.locator}


def _check_refs(evidence: Evidence, refs: tuple[EvidenceRef, ...], what: str) -> None:
    if evidence in _EVIDENCE_NEEDS_REFS and not refs:
        raise DescriptorError(
            f"{what}: evidence {evidence.value!r} requires at least one EvidenceRef"
        )
    for ref in refs:
        if not isinstance(ref, EvidenceRef):
            raise DescriptorError(f"{what}: refs must contain EvidenceRef instances")


@dataclass(frozen=True, slots=True)
class CapabilityClaim:
    """Evidence-backed capability declaration for an organ."""

    state: CapabilityState
    evidence: Evidence
    refs: tuple[EvidenceRef, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        _check_refs(self.evidence, self.refs, "CapabilityClaim")
        state_unsup = self.state is CapabilityState.UNSUPPORTED
        ev_unsup = self.evidence is Evidence.UNSUPPORTED
        if state_unsup != ev_unsup:
            raise DescriptorError(
                "CapabilityClaim: state 'unsupported' and evidence 'unsupported' must match"
            )
        if self.state is CapabilityState.POLICY_DISABLED and not str(self.reason or "").strip():
            raise DescriptorError("CapabilityClaim: 'policy_disabled' requires a non-empty reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "evidence": self.evidence.value,
            "refs": [r.to_dict() for r in self.refs],
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class Measured:
    """A numeric measurement paired with its evidentiary state."""

    value: float
    evidence: Evidence
    refs: tuple[EvidenceRef, ...] = ()
    unit: str = ""

    def __post_init__(self) -> None:
        if self.evidence is Evidence.UNSUPPORTED:
            raise DescriptorError("Measured: a number cannot carry Evidence.UNSUPPORTED; omit it")
        _check_refs(self.evidence, self.refs, "Measured")

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": float(self.value),
            "evidence": self.evidence.value,
            "refs": [r.to_dict() for r in self.refs],
            "unit": self.unit,
        }


@dataclass(frozen=True, slots=True)
class MediaSpec:
    """Wire/stream media contract accepted or emitted by an organ."""

    kind: str
    encoding: str = ""
    sample_rate: int | None = None
    channels: int | None = None

    def __post_init__(self) -> None:
        if not str(self.kind or "").strip():
            raise DescriptorError("MediaSpec requires a non-empty kind")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "encoding": self.encoding,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }


@dataclass(frozen=True, slots=True)
class TimingClaims:
    """Latency/throughput envelope for an organ (`None` = not stated)."""

    first_output_ms: Measured | None = None
    realtime_factor: Measured | None = None
    cold_load_s: Measured | None = None
    warm_load_s: Measured | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_output_ms": self.first_output_ms.to_dict() if self.first_output_ms else None,
            "realtime_factor": self.realtime_factor.to_dict() if self.realtime_factor else None,
            "cold_load_s": self.cold_load_s.to_dict() if self.cold_load_s else None,
            "warm_load_s": self.warm_load_s.to_dict() if self.warm_load_s else None,
        }


@dataclass(frozen=True, slots=True)
class DegradationPolicy:
    """Honest degradation contract when backend weights or servers are absent."""

    constructs_without_backend: bool = True
    reports_available: bool = True
    on_unsupported: UnsupportedAction = UnsupportedAction.REFUSE

    def to_dict(self) -> dict[str, Any]:
        return {
            "constructs_without_backend": bool(self.constructs_without_backend),
            "reports_available": bool(self.reports_available),
            "on_unsupported": self.on_unsupported.value,
        }


@dataclass(frozen=True, slots=True)
class HardwareRequirement:
    """Resource class descriptor without host/GPU placement smuggling."""

    device_class: str  # "cpu" | "cuda" | "metal" | ...
    precision: str = ""
    vram_mb: Measured | None = None

    def __post_init__(self) -> None:
        if not str(self.device_class or "").strip():
            raise DescriptorError("HardwareRequirement requires a non-empty device_class")

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_class": self.device_class,
            "precision": self.precision,
            "vram_mb": self.vram_mb.to_dict() if self.vram_mb else None,
        }


_UNLISTED_CLAIM = CapabilityClaim(
    state=CapabilityState.UNSUPPORTED,
    evidence=Evidence.UNSUPPORTED,
)


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Immutable descriptor for one of the six Chimera organs."""

    provider_id: str
    role: OrganRole
    accepts: tuple[MediaSpec, ...]
    emits: tuple[MediaSpec, ...]
    capabilities: Mapping[str, CapabilityClaim]
    cancellation_mode: CancellationMode
    degradation: DegradationPolicy
    hardware: HardwareRequirement
    generation_mode: GenerationMode | None = None
    timing: TimingClaims = field(default_factory=TimingClaims)
    available: bool = False
    evidence: tuple[EvidenceRef, ...] = ()
    abi_version: str = ABI_VERSION

    def __post_init__(self) -> None:
        if not str(self.provider_id or "").strip():
            raise DescriptorError("ProviderDescriptor requires a non-empty provider_id")
        if not isinstance(self.role, OrganRole):
            raise DescriptorError(f"role must be an OrganRole, got {self.role!r}")
        parse_abi_version(self.abi_version)
        if not self.accepts or not self.emits:
            raise DescriptorError("ProviderDescriptor must accept and emit at least one MediaSpec")
        for key, claim in self.capabilities.items():
            if not isinstance(key, str) or not key.strip():
                raise DescriptorError("Capability keys must be non-empty strings")
            if not isinstance(claim, CapabilityClaim):
                raise DescriptorError(f"Capability {key!r} must be a CapabilityClaim")
        for ref in self.evidence:
            if not isinstance(ref, EvidenceRef):
                raise DescriptorError("evidence must contain EvidenceRef instances")
        object.__setattr__(self, "capabilities", MappingProxyType(dict(self.capabilities)))

    def claim(self, key: str) -> CapabilityClaim:
        """Return the declared claim for `key`, or explicit UNSUPPORTED if unlisted."""
        return self.capabilities.get(key, _UNLISTED_CLAIM)

    def to_dict(self) -> dict[str, Any]:
        return {
            "abi_version": self.abi_version,
            "provider_id": self.provider_id,
            "role": self.role.value,
            "available": bool(self.available),
            "accepts": [m.to_dict() for m in self.accepts],
            "emits": [m.to_dict() for m in self.emits],
            "capabilities": {k: v.to_dict() for k, v in self.capabilities.items()},
            "generation_mode": self.generation_mode.value if self.generation_mode else None,
            "cancellation_mode": self.cancellation_mode.value,
            "degradation": self.degradation.to_dict(),
            "hardware": self.hardware.to_dict(),
            "timing": self.timing.to_dict(),
            "evidence": [r.to_dict() for r in self.evidence],
        }


def validate_no_placement_fields(cls: type[Any]) -> None:
    """Fail fast if a descriptor dataclass ever adds host/GPU placement fields."""
    for f in fields(cls):
        low = f.name.lower()
        for bad in _FORBIDDEN_PLACEMENT_TOKENS:
            if bad in low:
                raise DescriptorError(
                    f"{cls.__name__}.{f.name} violates placement-free ABI rule ({bad!r})"
                )


validate_no_placement_fields(HardwareRequirement)
validate_no_placement_fields(ProviderDescriptor)


class CancellationToken:
    """Idempotent thread-safe cooperative cancellation token keyed by resource ID."""

    __slots__ = ("key", "_event", "_reason", "_cancelled_at_s")

    def __init__(self, key: str) -> None:
        self.key = str(key)
        self._event = threading.Event()
        self._reason: str = ""
        self._cancelled_at_s: float | None = None

    def cancel(self, reason: str = "") -> bool:
        """Idempotently mark this token cancelled. Returns True on first cancellation."""
        if self._event.is_set():
            return False
        self._reason = str(reason or "")
        self._cancelled_at_s = time.monotonic()
        self._event.set()
        return True

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout=timeout)


class CancellationRegistry:
    """Hierarchical cancellation tree propagating barge-in across all active organs."""

    __slots__ = ("_lock", "_tokens")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tokens: dict[str, tuple[str, CancellationToken]] = {}

    def register(self, key: str, scope: str) -> CancellationToken:
        with self._lock:
            token = CancellationToken(key)
            self._tokens[str(key)] = (str(scope), token)
            return token

    def get(self, key: str) -> CancellationToken | None:
        with self._lock:
            entry = self._tokens.get(str(key))
            return entry[1] if entry else None

    def cancel(self, key: str, reason: str = "") -> bool:
        with self._lock:
            entry = self._tokens.get(str(key))
            if entry is None:
                return False
            entry[1].cancel(reason=reason)
            return True

    def cancel_turn(
        self,
        turn_id: str,
        *,
        only_keys: tuple[str, ...] = (),
        reason: str = "turn_cancelled",
    ) -> list[str]:
        """Cancel every active token whose key starts with `turn_id`."""
        cancelled: list[str] = []
        with self._lock:
            for key, (_scope, token) in self._tokens.items():
                belongs = key.startswith(turn_id)
                if only_keys:
                    belongs = belongs and key in only_keys
                if belongs and not token.cancelled:
                    token.cancel(reason=reason)
                    cancelled.append(key)
        return cancelled

    def cancel_all(
        self,
        *,
        exclude_scopes: tuple[str, ...] = (),
        reason: str = "barge_in",
    ) -> list[str]:
        """Cancel all active tokens except any in protected `exclude_scopes`."""
        cancelled: list[str] = []
        with self._lock:
            for key, (scope, token) in self._tokens.items():
                if scope in exclude_scopes:
                    continue
                if not token.cancelled:
                    token.cancel(reason=reason)
                    cancelled.append(key)
        return cancelled

    def release(self, key: str) -> None:
        with self._lock:
            self._tokens.pop(str(key), None)

    def active_scopes(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        with self._lock:
            for key, (scope, token) in self._tokens.items():
                if not token.cancelled:
                    out.setdefault(scope, []).append(key)
        return out

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()


class SessionClock:
    """Monotonic per-session sequence IDs, elapsed ms, and sample-offset rebase."""

    __slots__ = ("session_id", "_lock", "_counter", "_epoch", "_sample_offset_base")

    def __init__(self, session_id: str = "chimera-session") -> None:
        self.session_id = str(session_id or "chimera-session")
        self._lock = threading.RLock()
        self._counter = count(start=1)
        self._epoch = self._now()
        self._sample_offset_base = 0

    @staticmethod
    def _now() -> float:
        return time.monotonic()

    def next_sequence(self) -> int:
        with self._lock:
            return next(self._counter)

    def now_secs(self) -> float:
        return self._now() - self._epoch

    def now_ms(self) -> float:
        return round(self.now_secs() * 1000.0, 3)

    def advance_sample_base(self, fed_samples: int) -> int:
        """Host-duty rebase when a listening detector resets after mic stall."""
        with self._lock:
            self._sample_offset_base += max(0, int(fed_samples))
            return self._sample_offset_base

    def rebase_sample_offset(self, detector_local_offset: int) -> int:
        """Translate detector-local sample offset onto the monotonic session timeline."""
        with self._lock:
            return self._sample_offset_base + max(0, int(detector_local_offset))

    def reset(self) -> None:
        with self._lock:
            self._counter = count(start=1)
            self._epoch = self._now()
            self._sample_offset_base = 0


def default_chimera_organ_descriptors(
    *,
    available_roles: Mapping[OrganRole, bool] | None = None,
    loopback_mode: bool = False,
) -> dict[OrganRole, ProviderDescriptor]:
    """Construct all 6 canonical Chimera organ descriptors strictly GPU-free.

    When remote/GPU organ endpoints are absent, every GPU-backed organ reports
    ``available=False`` unless explicitly enabled or running in visible loopback
    CPU test mode (`DegradationPolicy.on_unsupported=DEGRADE_VISIBLY`).
    """
    avail = dict(available_roles or {})
    table60_ref = EvidenceRef("kvdeck", "docs/benchmarks/chimera_qwen4_e2e_table60")
    cpu_ref = EvidenceRef("kvdeck", "tests/test_chimera_operating_model.py")

    def _is_avail(role: OrganRole, default_cpu: bool = False) -> bool:
        if role in avail:
            return bool(avail[role])
        return bool(default_cpu or loopback_mode)

    ear = ProviderDescriptor(
        provider_id="chimera-ear-moss-d10v2" if not loopback_mode else "chimera-ear-loopback-cpu",
        role=OrganRole.EAR,
        accepts=(MediaSpec(kind="audio", encoding="pcm_s16", sample_rate=16000, channels=1),),
        emits=(MediaSpec(kind="text", encoding="utf-8"), MediaSpec(kind="prosody", encoding="json")),
        capabilities={
            "prosody_affect_4class": CapabilityClaim(
                state=CapabilityState.INTRINSIC if not loopback_mode else CapabilityState.ENABLED,
                evidence=Evidence.OBSERVED if not loopback_mode else Evidence.CLAIMED,
                refs=(table60_ref,) if not loopback_mode else (),
            ),
            "digital_silence_guard": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(cpu_ref,),
            ),
        },
        generation_mode=GenerationMode.COMPLETE_PHRASE,
        cancellation_mode=CancellationMode.COOPERATIVE_GENERATION,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.DEGRADE_VISIBLY if loopback_mode else UnsupportedAction.REFUSE,
        ),
        hardware=HardwareRequirement(
            device_class="cpu" if loopback_mode else "cuda",
            precision="fp32" if loopback_mode else "bf16",
            vram_mb=None if loopback_mode else Measured(16400.0, Evidence.OBSERVED, refs=(table60_ref,), unit="MB"),
        ),
        timing=TimingClaims(
            first_output_ms=(
                Measured(1.0, Evidence.CLAIMED, unit="ms")
                if loopback_mode
                else Measured(27.96, Evidence.OBSERVED, refs=(table60_ref,), unit="ms")
            ),
        ),
        available=_is_avail(OrganRole.EAR, default_cpu=False),
        evidence=(table60_ref,),
    )

    reflex = ProviderDescriptor(
        provider_id="chimera-reflex-voe-80ms",
        role=OrganRole.REFLEX,
        accepts=(MediaSpec(kind="audio", encoding="pcm_s16", sample_rate=16000, channels=1),),
        emits=(MediaSpec(kind="control", encoding="json"),),
        capabilities={
            "voe_calm_zero_kl": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(table60_ref, cpu_ref),
            ),
            "barge_in_sub_100ms": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.OBSERVED,
                refs=(table60_ref,),
            ),
            "speculative_turn_yield": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(cpu_ref,),
            ),
        },
        generation_mode=GenerationMode.INCREMENTAL_AUDIO,
        cancellation_mode=CancellationMode.COOPERATIVE_GENERATION,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.DEGRADE_VISIBLY,
        ),
        hardware=HardwareRequirement(device_class="cpu", precision="fp32"),
        timing=TimingClaims(
            first_output_ms=Measured(5.36, Evidence.OBSERVED, refs=(table60_ref,), unit="ms"),
        ),
        available=_is_avail(OrganRole.REFLEX, default_cpu=True),
        evidence=(table60_ref, cpu_ref),
    )

    brain = ProviderDescriptor(
        provider_id="chimera-brain-qwen4-flare-5m" if not loopback_mode else "chimera-brain-loopback-echo",
        role=OrganRole.BRAIN,
        accepts=(MediaSpec(kind="text", encoding="utf-8"), MediaSpec(kind="kvb", encoding="kvb3")),
        emits=(MediaSpec(kind="text", encoding="utf-8"),),
        capabilities={
            "think_say_split": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(table60_ref, cpu_ref),
            ),
            "output_allowance_256k": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(table60_ref,),
            ),
            "sigkv_mid_decode_swap": CapabilityClaim(
                state=CapabilityState.ENABLED,
                evidence=Evidence.OBSERVED,
                refs=(table60_ref,),
            ),
        },
        generation_mode=GenerationMode.COMPLETE_PHRASE,
        cancellation_mode=CancellationMode.COOPERATIVE_GENERATION,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.DEGRADE_VISIBLY if loopback_mode else UnsupportedAction.REFUSE,
        ),
        hardware=HardwareRequirement(
            device_class="cpu" if loopback_mode else "cuda",
            precision="fp32" if loopback_mode else "fp8",
            vram_mb=None if loopback_mode else Measured(38000.0, Evidence.OBSERVED, refs=(table60_ref,), unit="MB"),
        ),
        timing=TimingClaims(
            first_output_ms=(
                Measured(1.5, Evidence.CLAIMED, unit="ms")
                if loopback_mode
                else Measured(3.24, Evidence.OBSERVED, refs=(table60_ref,), unit="ms")
            ),
        ),
        available=_is_avail(OrganRole.BRAIN, default_cpu=False),
        evidence=(table60_ref,),
    )

    memory = ProviderDescriptor(
        provider_id="chimera-memory-kvcore-b10",
        role=OrganRole.MEMORY,
        accepts=(MediaSpec(kind="kvcore", encoding="json"), MediaSpec(kind="kvb", encoding="kvb3")),
        emits=(MediaSpec(kind="kvcore", encoding="json"), MediaSpec(kind="kvb", encoding="kvb3")),
        capabilities={
            "b10_cascading_tombstones": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(table60_ref, cpu_ref),
            ),
            "base_kv_kl_zero": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(table60_ref,),
            ),
        },
        generation_mode=None,
        cancellation_mode=CancellationMode.OUTPUT_ONLY,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.REFUSE,
        ),
        hardware=HardwareRequirement(device_class="cpu", precision="fp32"),
        available=_is_avail(OrganRole.MEMORY, default_cpu=True),
        evidence=(table60_ref, cpu_ref),
    )

    mouth = ProviderDescriptor(
        provider_id="chimera-mouth-moss-tts-stream-v2" if not loopback_mode else "chimera-mouth-loopback-pcm24k",
        role=OrganRole.MOUTH,
        accepts=(MediaSpec(kind="text", encoding="utf-8"),),
        emits=(MediaSpec(kind="audio", encoding="pcm_s16", sample_rate=24000, channels=1),),
        capabilities={
            "streaming_24khz_pcm": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED if loopback_mode else Evidence.OBSERVED,
                refs=(cpu_ref,) if loopback_mode else (table60_ref,),
            ),
            "spoken_text_normalizer": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.VERIFIED,
                refs=(cpu_ref,),
            ),
            "voice_cloning": CapabilityClaim(
                state=CapabilityState.POLICY_DISABLED,
                evidence=Evidence.CLAIMED,
                reason="Explicit operator voice reference consent required before cloning",
            ),
        },
        generation_mode=GenerationMode.INCREMENTAL_AUDIO,
        cancellation_mode=CancellationMode.COOPERATIVE_GENERATION,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.DEGRADE_VISIBLY if loopback_mode else UnsupportedAction.REFUSE,
        ),
        hardware=HardwareRequirement(
            device_class="cpu" if loopback_mode else "cuda",
            precision="fp32" if loopback_mode else "bf16",
            vram_mb=None if loopback_mode else Measured(4800.0, Evidence.OBSERVED, refs=(table60_ref,), unit="MB"),
        ),
        timing=TimingClaims(
            first_output_ms=(
                Measured(2.0, Evidence.CLAIMED, unit="ms")
                if loopback_mode
                else Measured(115.14, Evidence.OBSERVED, refs=(table60_ref,), unit="ms")
            ),
            realtime_factor=(
                Measured(0.05, Evidence.CLAIMED, unit="rtf")
                if loopback_mode
                else Measured(0.264, Evidence.OBSERVED, refs=(table60_ref,), unit="rtf")
            ),
        ),
        available=_is_avail(OrganRole.MOUTH, default_cpu=False),
        evidence=(table60_ref,),
    )

    world = ProviderDescriptor(
        provider_id="chimera-world-spatial-bridge",
        role=OrganRole.WORLD,
        accepts=(MediaSpec(kind="spatial", encoding="json"),),
        emits=(MediaSpec(kind="spatial", encoding="json"),),
        capabilities={
            "unmixed_command_achieved": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.CLAIMED,
            ),
            "no_camera_exact_bypass": CapabilityClaim(
                state=CapabilityState.INTRINSIC,
                evidence=Evidence.CLAIMED,
            ),
            "live_3dgs_rendering": CapabilityClaim(
                state=CapabilityState.UNSUPPORTED,
                evidence=Evidence.UNSUPPORTED,
            ),
        },
        generation_mode=None,
        cancellation_mode=CancellationMode.OUTPUT_ONLY,
        degradation=DegradationPolicy(
            constructs_without_backend=True,
            reports_available=True,
            on_unsupported=UnsupportedAction.REFUSE,
        ),
        hardware=HardwareRequirement(device_class="cuda", precision="bf16"),
        available=_is_avail(OrganRole.WORLD, default_cpu=False),
        evidence=(),
    )

    return {
        OrganRole.EAR: ear,
        OrganRole.REFLEX: reflex,
        OrganRole.BRAIN: brain,
        OrganRole.MEMORY: memory,
        OrganRole.MOUTH: mouth,
        OrganRole.WORLD: world,
    }


__all__ = [
    "ABI_VERSION",
    "DEFAULT_BRAIN_MAX_TOKENS",
    "HARD_MIN_BRAIN_MAX_TOKENS",
    "DescriptorError",
    "OrganRole",
    "CapabilityState",
    "Evidence",
    "GenerationMode",
    "CancellationMode",
    "UnsupportedAction",
    "SpeculativeTurnState",
    "parse_abi_version",
    "EvidenceRef",
    "CapabilityClaim",
    "Measured",
    "MediaSpec",
    "TimingClaims",
    "DegradationPolicy",
    "HardwareRequirement",
    "ProviderDescriptor",
    "validate_no_placement_fields",
    "CancellationToken",
    "CancellationRegistry",
    "SessionClock",
    "default_chimera_organ_descriptors",
]

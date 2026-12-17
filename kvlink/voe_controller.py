"""B8 — Unified Predictive-Coding VoE Dead-Zone Controller (`Reverse-REAP` Law).

Formalizes the single cross-modal predictive-coding dead-zone escalation law
uniting four KVDeck / Blackforge subsystems under one deterministic controller:

  1. **Text / KV (`modality="text_kv"`)** — `LCARS` `CognitiveFriction`:
     escalates with `"mount_kvb_keystone"` (e.g. `KeystoneKVBConfig(balance=2.0)`).
  2. **Voice (`modality="voice"`)** — `Duplex-JEPA` `80 ms` voice reflex:
     escalates with `"barge_in_reflex"` (`hysteresis_steps=1` for sub-100ms interrupt).
  3. **Video (`modality="video"`)** — `H3DuplexVoESensor` video burst scheduler:
     escalates with `"trigger_17f_burst"` (17-frame full-attention / Keystone burst).
  4. **3DGS (`modality="spatial_3dgs"`)** — Spatial-CoW scene tracker:
     escalates with `"spatial_cow_rebake"` (localized spatial Gaussian rebake).

Hard Mathematical Invariant (`Reverse-REAP` Dead-Zone Exact Zero)
-----------------------------------------------------------------
For every channel configuration ``(tau_deadzone, tau_escalate, hysteresis_steps)``:

  * Whenever ``surprise_score <= tau_deadzone``:
    emit **EXACT ``alpha == 0.0``** (IEEE-754 ``+0.0``, ``state == "CALM_ZERO"``,
    ``recommended_action == "noop_zero_perturbation"``) — guaranteeing strictly
    zero perturbation on calm / nominal predictions!
  * For ``tau_deadzone < surprise_score <= tau_escalate``:
    emit smooth monotone ramp ``alpha in (0.0, max_alpha]`` with
    ``state == "ELEVATED"`` and ``recommended_action == "soft_damp_monitor"``.
  * Only for ``surprise_score > tau_escalate`` (sustained for
    ``hysteresis_steps`` consecutive evaluations):
    emit ``alpha == max_alpha``, ``state == "ESCALATE"``, and the channel's
    modality-specific escalation action (``mount_kvb_keystone``,
    ``barge_in_reflex``, ``trigger_17f_burst``, or ``spatial_cow_rebake``).

Dependency Safety
-----------------
Pure Python stdlib only — zero eager ``torch`` or ``numpy`` imports,
thread-safe (``RLock``), sub-microsecond CPU execution.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Literal, Mapping, Optional, Sequence

VoEModality = Literal["text_kv", "voice", "video", "spatial_3dgs"]
VoEState = Literal["CALM_ZERO", "ELEVATED", "ESCALATE"]

VALID_VOE_MODALITIES: tuple[VoEModality, ...] = (
    "text_kv",
    "voice",
    "video",
    "spatial_3dgs",
)

VALID_VOE_STATES: tuple[VoEState, ...] = (
    "CALM_ZERO",
    "ELEVATED",
    "ESCALATE",
)

ACTION_CALM_ZERO: str = "noop_zero_perturbation"
ACTION_ELEVATED: str = "soft_damp_monitor"

MODALITY_ESCALATION_ACTIONS: dict[VoEModality, str] = {
    "text_kv": "mount_kvb_keystone",
    "voice": "barge_in_reflex",
    "video": "trigger_17f_burst",
    "spatial_3dgs": "spatial_cow_rebake",
}


def _validate_finite(name: str, value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return f


@dataclass(frozen=True)
class VoEChannelConfig:
    """Configuration for one cross-modal predictive-coding VoE channel.

    Attributes:
        name: Unique logical channel identifier (e.g. ``"lcars_cognitive_friction"``).
        tau_deadzone: Upper bound of the exact-zero dead zone (``>= 0.0``). Any
            ``surprise_score <= tau_deadzone`` strictly produces ``alpha == 0.0``.
        tau_escalate: Escalation threshold (strictly ``> tau_deadzone``). Only
            ``surprise_score > tau_escalate`` can trigger modality escalation.
        hysteresis_steps: Consecutive evaluations above ``tau_escalate`` required
            to enter ``ESCALATE`` (integer ``>= 1``; suppresses 1-step spikes when ``> 1``).
        modality: One of ``"text_kv"``, ``"voice"``, ``"video"``, ``"spatial_3dgs"``.
        escalation_action: Optional override for the escalation action string; defaults
            to ``MODALITY_ESCALATION_ACTIONS[modality]``.
        max_alpha: Upper control gain in ``(0.0, 1.0]`` (default ``1.0``).
        ramp_power: Positive exponent shaping the dead-zone ramp in ``ELEVATED``
            (default ``1.0`` = linear ramp).
    """

    name: str
    tau_deadzone: float
    tau_escalate: float
    hysteresis_steps: int = 1
    modality: VoEModality = "text_kv"
    escalation_action: Optional[str] = None
    max_alpha: float = 1.0
    ramp_power: float = 1.0

    def __post_init__(self) -> None:
        cleaned_name = str(self.name or "").strip()
        if not cleaned_name:
            raise ValueError("VoEChannelConfig.name must be non-empty")
        tau_dz = _validate_finite("tau_deadzone", self.tau_deadzone)
        tau_esc = _validate_finite("tau_escalate", self.tau_escalate)
        if tau_dz < 0.0:
            raise ValueError(f"tau_deadzone must be >= 0.0, got {tau_dz!r}")
        if tau_esc <= tau_dz:
            raise ValueError(
                f"tau_escalate ({tau_esc!r}) must be strictly greater than tau_deadzone ({tau_dz!r})"
            )
        hyst = int(self.hysteresis_steps)
        if hyst < 1:
            raise ValueError(f"hysteresis_steps must be >= 1, got {self.hysteresis_steps!r}")
        if self.modality not in VALID_VOE_MODALITIES:
            raise ValueError(
                f"modality must be one of {VALID_VOE_MODALITIES}, got {self.modality!r}"
            )
        max_a = _validate_finite("max_alpha", self.max_alpha)
        if max_a <= 0.0 or max_a > 1.0:
            raise ValueError(f"max_alpha must be in (0.0, 1.0], got {self.max_alpha!r}")
        r_pow = _validate_finite("ramp_power", self.ramp_power)
        if r_pow <= 0.0:
            raise ValueError(f"ramp_power must be > 0.0, got {self.ramp_power!r}")

        action = (
            str(self.escalation_action).strip()
            if self.escalation_action is not None and str(self.escalation_action).strip()
            else MODALITY_ESCALATION_ACTIONS[self.modality]
        )

        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "tau_deadzone", tau_dz)
        object.__setattr__(self, "tau_escalate", tau_esc)
        object.__setattr__(self, "hysteresis_steps", hyst)
        object.__setattr__(self, "escalation_action", action)
        object.__setattr__(self, "max_alpha", max_a)
        object.__setattr__(self, "ramp_power", r_pow)

    @property
    def resolved_escalation_action(self) -> str:
        return str(self.escalation_action or MODALITY_ESCALATION_ACTIONS[self.modality])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tau_deadzone": self.tau_deadzone,
            "tau_escalate": self.tau_escalate,
            "hysteresis_steps": self.hysteresis_steps,
            "modality": self.modality,
            "escalation_action": self.resolved_escalation_action,
            "max_alpha": self.max_alpha,
            "ramp_power": self.ramp_power,
        }


@dataclass(frozen=True)
class VoEDecision:
    """Deterministic control decision emitted by `UnifiedVoEController`."""

    alpha: float
    state: VoEState
    recommended_action: str
    surprise_score: float
    channel_name: str = ""
    modality: VoEModality = "text_kv"
    consecutive_escalate_steps: int = 0
    hysteresis_required: int = 1
    suppressed_by_hysteresis: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "state": self.state,
            "recommended_action": self.recommended_action,
            "surprise_score": round(self.surprise_score, 6),
            "channel_name": self.channel_name,
            "modality": self.modality,
            "consecutive_escalate_steps": self.consecutive_escalate_steps,
            "hysteresis_required": self.hysteresis_required,
            "suppressed_by_hysteresis": self.suppressed_by_hysteresis,
        }


# Canonical cross-modal defaults uniting LCARS, Duplex-JEPA, H3DuplexVoESensor, and 3DGS Spatial-CoW
DEFAULT_VOE_CHANNELS: tuple[VoEChannelConfig, ...] = (
    VoEChannelConfig(
        name="lcars_cognitive_friction",
        tau_deadzone=0.15,
        tau_escalate=0.60,
        hysteresis_steps=2,
        modality="text_kv",
    ),
    VoEChannelConfig(
        name="duplex_jepa_voice",
        tau_deadzone=0.20,
        tau_escalate=0.65,
        hysteresis_steps=1,
        modality="voice",
    ),
    VoEChannelConfig(
        name="h3_duplex_video",
        tau_deadzone=0.18,
        tau_escalate=0.58,
        hysteresis_steps=2,
        modality="video",
    ),
    VoEChannelConfig(
        name="spatial_3dgs_cow",
        tau_deadzone=0.12,
        tau_escalate=0.55,
        hysteresis_steps=2,
        modality="spatial_3dgs",
    ),
)


def compute_reverse_reap_alpha(
    surprise_score: float,
    tau_deadzone: float,
    tau_escalate: float,
    *,
    max_alpha: float = 1.0,
    ramp_power: float = 1.0,
) -> float:
    """Stateless `Reverse-REAP` dead-zone transfer function.

    Hard invariant:
      * ``surprise_score <= tau_deadzone`` -> **EXACT ``0.0``** (zero perturbation).
      * ``tau_deadzone < surprise_score < tau_escalate`` -> smooth ramp in ``(0.0, max_alpha)``.
      * ``surprise_score >= tau_escalate`` -> ``max_alpha``.
    """
    s = _validate_finite("surprise_score", surprise_score)
    tau_dz = _validate_finite("tau_deadzone", tau_deadzone)
    tau_esc = _validate_finite("tau_escalate", tau_escalate)
    max_a = _validate_finite("max_alpha", max_alpha)
    r_pow = _validate_finite("ramp_power", ramp_power)

    if tau_dz < 0.0:
        raise ValueError(f"tau_deadzone must be >= 0.0, got {tau_dz!r}")
    if tau_esc <= tau_dz:
        raise ValueError(f"tau_escalate ({tau_esc!r}) must be > tau_deadzone ({tau_dz!r})")
    if max_a <= 0.0 or max_a > 1.0:
        raise ValueError(f"max_alpha must be in (0.0, 1.0], got {max_a!r}")
    if r_pow <= 0.0:
        raise ValueError(f"ramp_power must be > 0.0, got {r_pow!r}")

    # Hard mathematical dead-zone invariant: exact +0.0 perturbation at or below tau_deadzone
    if s <= tau_dz:
        return 0.0
    if s >= tau_esc:
        return float(max_a)

    u = (s - tau_dz) / (tau_esc - tau_dz)
    alpha = max_a * (u ** r_pow)
    # Prevent floating-point underflow to 0.0 when strictly above tau_deadzone
    if alpha <= 0.0:
        alpha = min(max_a, 1e-12)
    return min(float(max_a), float(alpha))


@dataclass
class _ChannelRuntimeState:
    consecutive_escalate: int = 0
    total_evals: int = 0
    calm_zero_count: int = 0
    elevated_count: int = 0
    escalate_count: int = 0
    hysteresis_suppressed_count: int = 0
    max_surprise_seen: float = 0.0
    last_decision: Optional[VoEDecision] = None


class UnifiedVoEController:
    """Thread-safe cross-modal predictive-coding VoE dead-zone controller.

    Unifies `LCARS CognitiveFriction` (`text_kv`), `Duplex-JEPA` 80 ms voice reflex
    (`voice`), `H3DuplexVoESensor` video burst scheduling (`video`), and 3DGS Spatial-CoW
    (`spatial_3dgs`) under the exact `Reverse-REAP` dead-zone invariant:
      - ``surprise_score <= tau_deadzone`` => **EXACT ``alpha == 0.0``** (`CALM_ZERO`).
      - ``tau_deadzone < surprise_score <= tau_escalate`` => continuous ramp (`ELEVATED`).
      - ``surprise_score > tau_escalate`` for ``>= hysteresis_steps`` => modality `ESCALATE`.
    """

    def __init__(
        self,
        channels: Optional[Sequence[VoEChannelConfig]] = None,
        *,
        register_defaults: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._configs: dict[str, VoEChannelConfig] = {}
        self._states: dict[str, _ChannelRuntimeState] = {}
        if register_defaults:
            for cfg in DEFAULT_VOE_CHANNELS:
                self.register_channel(cfg, overwrite=True)
        if channels:
            for cfg in channels:
                self.register_channel(cfg, overwrite=True)

    def register_channel(
        self,
        config: VoEChannelConfig,
        *,
        overwrite: bool = True,
    ) -> VoEChannelConfig:
        """Register or update a VoE channel configuration."""
        if not isinstance(config, VoEChannelConfig):
            raise TypeError(f"Expected VoEChannelConfig, got {type(config).__name__}")
        with self._lock:
            if not overwrite and config.name in self._configs:
                raise ValueError(f"VoE channel {config.name!r} is already registered")
            self._configs[config.name] = config
            self._states[config.name] = _ChannelRuntimeState()
            return config

    def get_channel(self, name: str) -> VoEChannelConfig:
        with self._lock:
            if name not in self._configs:
                raise KeyError(f"Unknown VoE channel: {name!r}")
            return self._configs[name]

    def list_channels(self) -> list[str]:
        with self._lock:
            return sorted(self._configs.keys())

    def reset_channel(self, channel_name: Optional[str] = None) -> None:
        """Reset hysteresis counters & telemetry for one channel (or all channels if None)."""
        with self._lock:
            if channel_name is None:
                for name in self._configs:
                    self._states[name] = _ChannelRuntimeState()
                return
            if channel_name not in self._configs:
                raise KeyError(f"Unknown VoE channel: {channel_name!r}")
            self._states[channel_name] = _ChannelRuntimeState()

    def evaluate(self, channel_name: str, surprise_score: float) -> VoEDecision:
        """Evaluate one observation through the `Reverse-REAP` dead-zone escalation law."""
        s = _validate_finite("surprise_score", surprise_score)
        with self._lock:
            if channel_name not in self._configs:
                raise KeyError(f"Unknown VoE channel: {channel_name!r}")
            cfg = self._configs[channel_name]
            rt = self._states[channel_name]

            rt.total_evals += 1
            if s > rt.max_surprise_seen:
                rt.max_surprise_seen = s

            # Hard dead-zone invariant: exact +0.0 alpha whenever surprise_score <= tau_deadzone
            if s <= cfg.tau_deadzone:
                rt.consecutive_escalate = 0
                rt.calm_zero_count += 1
                dec = VoEDecision(
                    alpha=0.0,
                    state="CALM_ZERO",
                    recommended_action=ACTION_CALM_ZERO,
                    surprise_score=s,
                    channel_name=cfg.name,
                    modality=cfg.modality,
                    consecutive_escalate_steps=0,
                    hysteresis_required=cfg.hysteresis_steps,
                    suppressed_by_hysteresis=False,
                )
                rt.last_decision = dec
                return dec

            # Intermediate elevated ramp: strictly above dead-zone, at or below escalation threshold
            if s <= cfg.tau_escalate:
                rt.consecutive_escalate = 0
                rt.elevated_count += 1
                alpha = compute_reverse_reap_alpha(
                    s,
                    cfg.tau_deadzone,
                    cfg.tau_escalate,
                    max_alpha=cfg.max_alpha,
                    ramp_power=cfg.ramp_power,
                )
                dec = VoEDecision(
                    alpha=alpha,
                    state="ELEVATED",
                    recommended_action=ACTION_ELEVATED,
                    surprise_score=s,
                    channel_name=cfg.name,
                    modality=cfg.modality,
                    consecutive_escalate_steps=0,
                    hysteresis_required=cfg.hysteresis_steps,
                    suppressed_by_hysteresis=False,
                )
                rt.last_decision = dec
                return dec

            # Above tau_escalate: enforce consecutive-step hysteresis before hard escalation
            rt.consecutive_escalate += 1
            if rt.consecutive_escalate >= cfg.hysteresis_steps:
                rt.escalate_count += 1
                dec = VoEDecision(
                    alpha=float(cfg.max_alpha),
                    state="ESCALATE",
                    recommended_action=cfg.resolved_escalation_action,
                    surprise_score=s,
                    channel_name=cfg.name,
                    modality=cfg.modality,
                    consecutive_escalate_steps=rt.consecutive_escalate,
                    hysteresis_required=cfg.hysteresis_steps,
                    suppressed_by_hysteresis=False,
                )
            else:
                rt.elevated_count += 1
                rt.hysteresis_suppressed_count += 1
                dec = VoEDecision(
                    alpha=float(cfg.max_alpha),
                    state="ELEVATED",
                    recommended_action=ACTION_ELEVATED,
                    surprise_score=s,
                    channel_name=cfg.name,
                    modality=cfg.modality,
                    consecutive_escalate_steps=rt.consecutive_escalate,
                    hysteresis_required=cfg.hysteresis_steps,
                    suppressed_by_hysteresis=True,
                )
            rt.last_decision = dec
            return dec

    def evaluate_batch(self, observations: Mapping[str, float]) -> dict[str, VoEDecision]:
        """Atomically evaluate a batch of `{channel_name: surprise_score}` readings."""
        with self._lock:
            return {
                ch: self.evaluate(ch, score)
                for ch, score in observations.items()
            }

    def evaluate_cognitive_friction(
        self,
        friction_ratio: float,
        *,
        channel_name: str = "lcars_cognitive_friction",
        baseline_ratio: float = 1.0,
        scale_divisor: float = 2.0,
    ) -> VoEDecision:
        """Bridge `LCARS` `CognitiveFrictionReport.friction_ratio_vs_baseline` into VoE surprise.

        Maps `friction_ratio <= baseline_ratio` to `surprise_score = 0.0` (exact `CALM_ZERO`,
        `alpha == 0.0`) and `friction_ratio = baseline_ratio + scale_divisor` to `1.0`.
        """
        fr = _validate_finite("friction_ratio", friction_ratio)
        base = _validate_finite("baseline_ratio", baseline_ratio)
        div = _validate_finite("scale_divisor", scale_divisor)
        if div <= 0.0:
            raise ValueError(f"scale_divisor must be > 0.0, got {scale_divisor!r}")
        surprise = max(0.0, (fr - base) / div)
        return self.evaluate(channel_name, surprise)

    def channel_summary(self, channel_name: str) -> dict[str, Any]:
        with self._lock:
            if channel_name not in self._configs:
                raise KeyError(f"Unknown VoE channel: {channel_name!r}")
            cfg = self._configs[channel_name]
            rt = self._states[channel_name]
            tot = rt.total_evals
            return {
                "config": cfg.to_dict(),
                "total_evals": tot,
                "calm_zero_count": rt.calm_zero_count,
                "elevated_count": rt.elevated_count,
                "escalate_count": rt.escalate_count,
                "hysteresis_suppressed_count": rt.hysteresis_suppressed_count,
                "calm_zero_rate": round(rt.calm_zero_count / float(tot), 4) if tot > 0 else 0.0,
                "consecutive_escalate_steps": rt.consecutive_escalate,
                "max_surprise_seen": round(rt.max_surprise_seen, 6),
                "last_decision": rt.last_decision.to_dict() if rt.last_decision is not None else None,
            }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            per_channel = {name: self.channel_summary(name) for name in sorted(self._configs)}
            tot_evals = sum(v["total_evals"] for v in per_channel.values())
            tot_calm = sum(v["calm_zero_count"] for v in per_channel.values())
            tot_esc = sum(v["escalate_count"] for v in per_channel.values())
            return {
                "channel_count": len(per_channel),
                "total_evals": tot_evals,
                "calm_zero_count": tot_calm,
                "escalate_count": tot_esc,
                "calm_zero_rate": round(tot_calm / float(tot_evals), 4) if tot_evals > 0 else 0.0,
                "channels": per_channel,
            }


__all__ = [
    "ACTION_CALM_ZERO",
    "ACTION_ELEVATED",
    "DEFAULT_VOE_CHANNELS",
    "MODALITY_ESCALATION_ACTIONS",
    "UnifiedVoEController",
    "VALID_VOE_MODALITIES",
    "VALID_VOE_STATES",
    "VoEChannelConfig",
    "VoEDecision",
    "VoEModality",
    "VoEState",
    "compute_reverse_reap_alpha",
]

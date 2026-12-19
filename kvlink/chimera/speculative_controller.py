"""Speculative Predictive Listening (`Think-While-Listening`) State Machine.

Pure-Python stdlib controller (zero eager `torch` / `numpy`) implementing:
  1. Rolling `T2` listening chunks (`160–240 ms`) with digital silence rejection.
  2. Early `.kvcore/` / `.kvb` pre-mount trigger (`LISTENING -> SPECULATIVE_THINK`).
  3. Three-regime `SIGKV` mid-listen course correction:
       - `SILENT_SWAP`       : low semantic drift, silent `T2` hot-dock update
       - `A3_NEW_NOTICE_SIG` : moderate shift / new entity, inject notice into active `<think>`
       - `CANCEL_RESTART`    : plot twist / reversal, cancel speculative draft & restart
  4. Joint Acoustic + Semantic `<WAIT>` vs `<YIELD_SPEAK>` turn-yield gate so
     mid-thought human pauses never cause premature interruptions.
  5. Sub-100 ms `BARGE_IN_FLUSH` propagating through `CancellationRegistry` +
     `UnifiedVoEController` (`VoE alpha == 0.0` exact zero on calm turns).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import re
import threading
from typing import Any, Iterable, Mapping, Sequence

from kvlink.chimera.abi import (
    CancellationRegistry,
    DEFAULT_BRAIN_MAX_TOKENS,
    HARD_MIN_BRAIN_MAX_TOKENS,
    SessionClock,
    SpeculativeTurnState,
)
from kvlink.voe_controller import UnifiedVoEController, VoEChannelConfig


class SigkvRegime(Enum):
    """Three-regime mid-listen/mid-decode SIGKV course-correction action."""

    NONE = "NONE"
    SILENT_SWAP = "SILENT_SWAP"
    A3_NEW_NOTICE_SIG = "A3_NEW_NOTICE_SIG"
    CANCEL_RESTART = "CANCEL_RESTART"


class TurnYieldDecision(Enum):
    """Joint acoustic + semantic 4-way Duplex-JEPA floor-control gate verdict."""

    WAIT = "<WAIT>"
    YIELD_SPEAK = "<YIELD_SPEAK>"
    BACKCHANNEL = "<BACKCHANNEL>"
    BARGE_IN_FLUSH = "<BARGE_IN_FLUSH>"


_BACKCHANNEL_PHRASES = frozenset({
    "uh-huh", "uh huh", "mm-hmm", "mm hmm", "mhm", "yeah", "yep",
    "right", "got it", "okay", "ok", "sure", "aha", "i see", "mhmm",
})


def is_backchannel_cue(text: str) -> bool:
    """Return True for short non-interrupting conversational backchannels."""
    cleaned = re.sub(r"[^\w\s'-]+", "", str(text or "").strip().lower())
    cleaned = " ".join(cleaned.split())
    return bool(cleaned and cleaned in _BACKCHANNEL_PHRASES)


_PLOT_TWIST_PATTERNS = (
    re.compile(r"\b(?:actually|wait\s+no|no\s+wait|cancel\s+that|never\s*mind|scratch\s+that)\b", re.I),
    re.compile(r"\b(?:forget\s+that|instead\s+of|switch\s+to|change\s+that\s+to|don'?t\s+use)\b", re.I),
    re.compile(r"\b(?:not\s+[a-z0-9_-]+\s*,?\s*(?:use|make\s+it|switch|pick))\b", re.I),
    re.compile(r"\b(?:abort|stop|override\s+to|revert\s+to)\b", re.I),
)

_TRAILING_OPEN_WORDS = frozenset({
    "um", "uh", "er", "ah", "hmm", "like", "and", "or", "but", "so",
    "because", "if", "when", "while", "with", "to", "for", "of", "the",
    "a", "an", "in", "on", "at", "about", "wait", "let", "me", "check",
    "well", "maybe", "that", "which", "who",
})

_ENTITY_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|[A-Za-z]+-[A-Za-z0-9-]+|[A-Za-z0-9]+_[A-Za-z0-9_]+|[A-Z]{2,}[0-9]+)\b"
)
_WORD_RE = re.compile(r"[A-Za-z0-9_-]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "have", "what", "when",
    "where", "please", "could", "would", "should", "about", "into", "your", "just",
    "check", "tell", "show", "give", "make", "need", "want", "then", "also", "here",
})


@dataclass(frozen=True)
class ListeningChunk:
    """One rolling `160–240 ms` `T2` listening window fed into the controller."""

    chunk_id: str
    duration_ms: float = 200.0
    transcript_delta: str = ""
    rms: float = 0.05
    peak: float = 0.12
    vad_speech: bool = True
    eou_prob: float = 0.20
    prosody_label: str = "calm"
    prosody_score: float = 0.0
    surprise_score: float = 0.0
    is_final: bool = False
    explicit_novelty: float | None = None
    silence_ms: float = 0.0
    is_backchannel: bool = False
    duplex_probs: Mapping[str, float] | None = None

    def is_digital_silence(self, eps: float = 1e-6) -> bool:
        return (
            abs(float(self.rms)) <= eps
            and abs(float(self.peak)) <= eps
            and not str(self.transcript_delta or "").strip()
            and not self.is_backchannel
            and self.duplex_probs is None
        )


@dataclass(frozen=True)
class SpeculativeTurnConfig:
    """Tunable thresholds for Speculative Predictive Listening."""

    chunk_min_ms: int = 160
    chunk_max_ms: int = 240
    max_rolling_t2_chunks: int = 16
    speculative_trigger_chunks: int = 2
    speculative_min_words: int = 3
    silent_swap_novelty_max: float = 0.35
    notice_sig_novelty_max: float = 0.70
    eou_yield_threshold: float = 0.72
    thinking_pause_min_silence_ms: float = 200.0
    barge_in_rms_threshold: float = 0.025
    barge_in_vad_required: bool = True
    digital_silence_eps: float = 1e-6
    voe_tau_deadzone: float = 0.25
    voe_tau_escalate: float = 0.70
    duplex_tau_yield: float = 0.45
    duplex_tau_barge: float = 0.45
    duplex_tau_backchannel: float = 0.45
    backchannel_max_rms: float = 0.08
    max_output_tokens: int = DEFAULT_BRAIN_MAX_TOKENS

    def __post_init__(self) -> None:
        if self.chunk_min_ms < 40 or self.chunk_max_ms < self.chunk_min_ms:
            raise ValueError("Invalid T2 chunk window bounds")
        for attr in ("duplex_tau_yield", "duplex_tau_barge", "duplex_tau_backchannel"):
            val = float(getattr(self, attr))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{attr} ({val}) must be within [0.0, 1.0]")
        if int(self.max_output_tokens) < HARD_MIN_BRAIN_MAX_TOKENS:
            raise ValueError(
                f"max_output_tokens ({self.max_output_tokens}) violates hard floor {HARD_MIN_BRAIN_MAX_TOKENS}"
            )


@dataclass(frozen=True)
class SpeculativeTransition:
    """Immutable Flight-Recorder event emitted on every chunk / state transition."""

    seq: int
    ts_ms: float
    turn_id: str
    prev_state: SpeculativeTurnState
    next_state: SpeculativeTurnState
    event: str
    sigkv_regime: SigkvRegime
    yield_decision: TurnYieldDecision
    novelty_score: float
    voe_alpha: float
    voe_state: str
    premount_topics: tuple[str, ...]
    cancelled_keys: tuple[str, ...]
    reason: str
    rejected_silence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "ts_ms": self.ts_ms,
            "turn_id": self.turn_id,
            "prev_state": self.prev_state.value,
            "next_state": self.next_state.value,
            "event": self.event,
            "sigkv_regime": self.sigkv_regime.value,
            "yield_decision": self.yield_decision.value,
            "novelty_score": round(self.novelty_score, 4),
            "voe_alpha": float(self.voe_alpha),
            "voe_state": self.voe_state,
            "premount_topics": list(self.premount_topics),
            "cancelled_keys": list(self.cancelled_keys),
            "reason": self.reason,
            "rejected_silence": self.rejected_silence,
        }


def extract_premount_topics(text: str, *, max_topics: int = 8) -> tuple[str, ...]:
    """Extract candidate `.kvcore/` / `.kvb` pre-mount entity keys from partial speech."""
    seen: list[str] = []
    for m in _ENTITY_TOKEN_RE.finditer(text):
        tok = m.group(0).strip()
        if tok and tok not in seen:
            seen.append(tok)
    for m in _WORD_RE.finditer(text):
        w = m.group(0).strip()
        low = w.lower()
        if len(low) >= 4 and low not in _STOPWORDS and w not in seen and low not in {s.lower() for s in seen}:
            seen.append(w)
        if len(seen) >= max_topics:
            break
    return tuple(seen[:max_topics])


def is_semantically_incomplete(transcript: str) -> tuple[bool, str]:
    """Check whether accumulated speech ends mid-thought (thinking pause)."""
    cleaned = str(transcript or "").strip()
    if not cleaned:
        return True, "empty_transcript"
    if cleaned.endswith(("...", "…", ",", ";", ":", "-", "—")):
        return True, "trailing_open_punctuation"
    words = re.findall(r"[A-Za-z0-9']+", cleaned.lower())
    if not words:
        return True, "no_words"
    last_word = words[-1]
    if last_word in _TRAILING_OPEN_WORDS:
        return True, f"trailing_open_word:{last_word}"
    if len(words) < 2 and not cleaned.endswith((".", "!", "?")):
        return True, "single_word_fragment"
    return False, "semantically_closed"


def has_plot_twist_cue(delta_text: str) -> bool:
    """Detect explicit mid-sentence user reversal / override cues."""
    src = str(delta_text or "").strip()
    if not src:
        return False
    return any(pat.search(src) for pat in _PLOT_TWIST_PATTERNS)


def estimate_semantic_novelty(baseline_text: str, delta_text: str) -> float:
    """Lightweight deterministic novelty estimator in `[0.0, 1.0]` (zero ML deps)."""
    delta = str(delta_text or "").strip()
    if not delta:
        return 0.0
    if has_plot_twist_cue(delta):
        return 0.92

    base_words = {
        w.lower() for w in _WORD_RE.findall(baseline_text) if len(w) >= 3 and w.lower() not in _STOPWORDS
    }
    delta_words = [
        w.lower() for w in _WORD_RE.findall(delta) if len(w) >= 3 and w.lower() not in _STOPWORDS
    ]
    if not delta_words:
        return 0.10
    if not base_words:
        return 0.25

    delta_entities = {m.group(0).lower() for m in _ENTITY_TOKEN_RE.finditer(delta)}
    base_entities = {m.group(0).lower() for m in _ENTITY_TOKEN_RE.finditer(baseline_text)}
    new_entities = delta_entities - base_entities

    novel_count = sum(1 for w in delta_words if w not in base_words)
    novel_ratio = novel_count / max(1, len(delta_words))
    # Additive detail on existing topic stays <= 0.35; new structured entity shifts into A3 notice
    if new_entities:
        return min(0.68, 0.45 + 0.20 * novel_ratio)
    return min(0.62, 0.15 + 0.35 * novel_ratio)


class SpeculativeListeningController:
    """Stateful controller for `Think-While-Listening`, `SIGKV`, and Barge-In."""

    def __init__(
        self,
        *,
        config: SpeculativeTurnConfig | None = None,
        clock: SessionClock | None = None,
        cancellation: CancellationRegistry | None = None,
        voe: UnifiedVoEController | None = None,
    ) -> None:
        self.config = config or SpeculativeTurnConfig()
        self.clock = clock or SessionClock("chimera-speculative")
        self.cancellation = cancellation or CancellationRegistry()
        self.voe = voe or UnifiedVoEController(
            channels=(
                VoEChannelConfig(
                    name="chimera_voice_reflex",
                    tau_deadzone=self.config.voe_tau_deadzone,
                    tau_escalate=self.config.voe_tau_escalate,
                    hysteresis_steps=1,
                    modality="voice",
                ),
            )
        )
        self._lock = threading.RLock()
        self._state: SpeculativeTurnState = SpeculativeTurnState.LISTENING
        self._turn_counter = 0
        self._turn_id = self._next_turn_id_unlocked()
        self._speculative_revision = 0
        self._t2_chunks: list[dict[str, Any]] = []
        self._transcript_parts: list[str] = []
        self._speculative_baseline: str = ""
        self._premount_topics: tuple[str, ...] = ()
        self._last_regime: SigkvRegime = SigkvRegime.NONE
        self._last_yield: TurnYieldDecision = TurnYieldDecision.WAIT
        self._last_voe_alpha: float = 0.0
        self._last_voe_state: str = "CALM_ZERO"
        self._last_duplex_probs: dict[str, float] = {
            "wait": 1.0,
            "yield_speak": 0.0,
            "backchannel": 0.0,
            "barge_in": 0.0,
        }
        self._backchannel_count: int = 0
        self._transitions: list[SpeculativeTransition] = []

    def update_duplex_thresholds(
        self,
        *,
        tau_yield: float | None = None,
        tau_barge: float | None = None,
        tau_backchannel: float | None = None,
    ) -> dict[str, float]:
        """Update 4-way Duplex-JEPA v3b decision thresholds dynamically."""
        with self._lock:
            kwargs: dict[str, Any] = {}
            if tau_yield is not None:
                kwargs["duplex_tau_yield"] = float(tau_yield)
            if tau_barge is not None:
                kwargs["duplex_tau_barge"] = float(tau_barge)
            if tau_backchannel is not None:
                kwargs["duplex_tau_backchannel"] = float(tau_backchannel)
            if kwargs:
                self.config = replace(self.config, **kwargs)
            return {
                "tau_yield": float(self.config.duplex_tau_yield),
                "tau_barge": float(self.config.duplex_tau_barge),
                "tau_backchannel": float(self.config.duplex_tau_backchannel),
            }

    @staticmethod
    def _normalize_duplex_probs(
        raw: Mapping[str, float] | None,
        *,
        fallback_decision: TurnYieldDecision,
        eou_prob: float = 0.0,
    ) -> dict[str, float]:
        if raw is not None:
            vals = {
                "wait": max(0.0, float(raw.get("wait", 0.0))),
                "yield_speak": max(0.0, float(raw.get("yield_speak", raw.get("yield", 0.0)))),
                "backchannel": max(0.0, float(raw.get("backchannel", 0.0))),
                "barge_in": max(0.0, float(raw.get("barge_in", raw.get("barge", 0.0)))),
            }
            tot = sum(vals.values())
            if tot > 1e-9:
                return {k: round(v / tot, 4) for k, v in vals.items()}
        eou = max(0.0, min(1.0, float(eou_prob)))
        if fallback_decision is TurnYieldDecision.YIELD_SPEAK:
            return {"wait": round(max(0.02, 1.0 - max(0.75, eou)), 4), "yield_speak": round(max(0.75, eou), 4), "backchannel": 0.02, "barge_in": 0.01}
        if fallback_decision is TurnYieldDecision.BACKCHANNEL:
            return {"wait": 0.14, "yield_speak": 0.04, "backchannel": 0.78, "barge_in": 0.04}
        if fallback_decision is TurnYieldDecision.BARGE_IN_FLUSH:
            return {"wait": 0.04, "yield_speak": 0.02, "backchannel": 0.04, "barge_in": 0.90}
        return {"wait": round(max(0.10, 1.0 - eou * 0.6), 4), "yield_speak": round(eou * 0.55, 4), "backchannel": 0.03, "barge_in": 0.02}

    def _next_turn_id_unlocked(self) -> str:
        self._turn_counter += 1
        return f"turn_{self._turn_counter:04d}"

    @property
    def state(self) -> SpeculativeTurnState:
        with self._lock:
            return self._state

    @property
    def turn_id(self) -> str:
        with self._lock:
            return self._turn_id

    @property
    def transcript(self) -> str:
        with self._lock:
            return " ".join(self._transcript_parts).strip()

    @property
    def transitions(self) -> tuple[SpeculativeTransition, ...]:
        with self._lock:
            return tuple(self._transitions)

    def _emit_unlocked(
        self,
        *,
        prev_state: SpeculativeTurnState,
        next_state: SpeculativeTurnState,
        event: str,
        sigkv_regime: SigkvRegime,
        yield_decision: TurnYieldDecision,
        novelty_score: float,
        voe_alpha: float,
        voe_state: str,
        cancelled_keys: Sequence[str] = (),
        reason: str = "",
        rejected_silence: bool = False,
    ) -> SpeculativeTransition:
        self._state = next_state
        self._last_regime = sigkv_regime
        self._last_yield = yield_decision
        self._last_voe_alpha = float(voe_alpha)
        self._last_voe_state = str(voe_state)
        tr = SpeculativeTransition(
            seq=self.clock.next_sequence(),
            ts_ms=self.clock.now_ms(),
            turn_id=self._turn_id,
            prev_state=prev_state,
            next_state=next_state,
            event=event,
            sigkv_regime=sigkv_regime,
            yield_decision=yield_decision,
            novelty_score=float(novelty_score),
            voe_alpha=float(voe_alpha),
            voe_state=str(voe_state),
            premount_topics=self._premount_topics,
            cancelled_keys=tuple(cancelled_keys),
            reason=reason,
            rejected_silence=rejected_silence,
        )
        self._transitions.append(tr)
        if len(self._transitions) > 256:
            del self._transitions[:-256]
        return tr

    def _register_speculative_tokens_unlocked(self) -> None:
        self._speculative_revision += 1
        rev = self._speculative_revision
        self.cancellation.register(f"{self._turn_id}/speculative_think_r{rev}", "brain")
        self.cancellation.register(f"{self._turn_id}/premount_r{rev}", "memory")

    def _register_speaking_tokens_unlocked(self) -> None:
        self.cancellation.register(f"{self._turn_id}/brain_stream", "brain")
        self.cancellation.register(f"{self._turn_id}/mouth_tts", "tts")
        self.cancellation.register(f"{self._turn_id}/playback", "playback")

    def ingest_chunk(self, chunk: ListeningChunk) -> SpeculativeTransition:
        """Process one rolling `160–240 ms` `T2` listening chunk through the FSM."""
        with self._lock:
            prev_state = self._state
            clamped_dur = max(
                float(self.config.chunk_min_ms),
                min(float(self.config.chunk_max_ms), float(chunk.duration_ms)),
            )

            # Evaluate Reverse-REAP VoE dead-zone (exact 0.0 on calm turns!)
            voe_dec = self.voe.evaluate("chimera_voice_reflex", float(chunk.surprise_score))

            # 1. All-zero digital silence rejection (prevents ASR hallucinations)
            if chunk.is_digital_silence(self.config.digital_silence_eps) and not chunk.is_final:
                return self._emit_unlocked(
                    prev_state=prev_state,
                    next_state=prev_state,
                    event="digital_silence_rejected",
                    sigkv_regime=SigkvRegime.NONE,
                    yield_decision=TurnYieldDecision.WAIT,
                    novelty_score=0.0,
                    voe_alpha=voe_dec.alpha,
                    voe_state=voe_dec.state,
                    reason="all_zero_digital_silence_guard",
                    rejected_silence=True,
                )

            # 2. Full-duplex 4-Way Gate while speaking: <BACKCHANNEL> (non-interrupting) vs <BARGE_IN_FLUSH>
            if prev_state is SpeculativeTurnState.YIELD_SPEAK:
                dp = chunk.duplex_probs
                p_barge = max(0.0, float(dp.get("barge_in", dp.get("barge", 0.0)))) if dp is not None else 0.0
                p_bc = max(0.0, float(dp.get("backchannel", 0.0))) if dp is not None else 0.0

                is_bc = (
                    (bool(chunk.is_backchannel) and p_barge < self.config.duplex_tau_barge and voe_dec.state != "ESCALATE")
                    or (
                        dp is not None
                        and p_bc >= self.config.duplex_tau_backchannel
                        and p_barge < self.config.duplex_tau_barge
                        and voe_dec.state != "ESCALATE"
                    )
                    or (
                        is_backchannel_cue(chunk.transcript_delta)
                        and voe_dec.state != "ESCALATE"
                        and float(chunk.rms) < self.config.backchannel_max_rms
                        and p_barge < self.config.duplex_tau_barge
                    )
                )
                if is_bc:
                    self._backchannel_count += 1
                    self._last_duplex_probs = self._normalize_duplex_probs(
                        dp, fallback_decision=TurnYieldDecision.BACKCHANNEL, eou_prob=chunk.eou_prob
                    )
                    return self._emit_unlocked(
                        prev_state=prev_state,
                        next_state=SpeculativeTurnState.YIELD_SPEAK,
                        event="backchannel_acknowledged",
                        sigkv_regime=SigkvRegime.NONE,
                        yield_decision=TurnYieldDecision.BACKCHANNEL,
                        novelty_score=0.0,
                        voe_alpha=voe_dec.alpha,
                        voe_state=voe_dec.state,
                        cancelled_keys=(),
                        reason="non_interrupting_backchannel_cue",
                    )

                vad_ok = bool(chunk.vad_speech) if self.config.barge_in_vad_required else True
                energy_ok = float(chunk.rms) >= self.config.barge_in_rms_threshold
                jepa_barge = dp is not None and p_barge >= self.config.duplex_tau_barge
                if (vad_ok and energy_ok) or voe_dec.state == "ESCALATE" or jepa_barge:
                    cancelled = self.cancellation.cancel_turn(self._turn_id, reason="user_barge_in")
                    self._t2_chunks.clear()
                    self._transcript_parts.clear()
                    self._speculative_baseline = ""
                    self._premount_topics = ()
                    if chunk.transcript_delta.strip():
                        self._transcript_parts.append(chunk.transcript_delta.strip())
                    self._last_duplex_probs = self._normalize_duplex_probs(
                        dp, fallback_decision=TurnYieldDecision.BARGE_IN_FLUSH, eou_prob=chunk.eou_prob
                    )
                    return self._emit_unlocked(
                        prev_state=prev_state,
                        next_state=SpeculativeTurnState.BARGE_IN_FLUSH,
                        event="barge_in_detected",
                        sigkv_regime=SigkvRegime.CANCEL_RESTART,
                        yield_decision=TurnYieldDecision.BARGE_IN_FLUSH,
                        novelty_score=1.0,
                        voe_alpha=voe_dec.alpha,
                        voe_state=voe_dec.state,
                        cancelled_keys=cancelled,
                        reason="full_duplex_barge_in_flush",
                    )

            # If recovering from BARGE_IN_FLUSH, begin a fresh turn cleanly
            if prev_state is SpeculativeTurnState.BARGE_IN_FLUSH:
                self._turn_id = self._next_turn_id_unlocked()
                prev_state = SpeculativeTurnState.LISTENING
                self._state = SpeculativeTurnState.LISTENING

            # Record rolling T2 listening chunk
            delta = str(chunk.transcript_delta or "").strip()
            self._t2_chunks.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "duration_ms": clamped_dur,
                    "rms": round(float(chunk.rms), 6),
                    "peak": round(float(chunk.peak), 6),
                    "vad_speech": bool(chunk.vad_speech),
                    "eou_prob": round(float(chunk.eou_prob), 4),
                    "prosody_label": chunk.prosody_label,
                    "delta": delta,
                }
            )
            if len(self._t2_chunks) > self.config.max_rolling_t2_chunks:
                del self._t2_chunks[: -self.config.max_rolling_t2_chunks]

            if delta:
                self._transcript_parts.append(delta)

            full_text = " ".join(self._transcript_parts).strip()
            word_count = len(_WORD_RE.findall(full_text))
            self._premount_topics = extract_premount_topics(full_text)

            # 3. Course correction when already in SPECULATIVE_THINK or COURSE_CORRECT_SIGKV
            sigkv_regime = SigkvRegime.NONE
            novelty = 0.0
            cancelled_keys: list[str] = []
            next_state = prev_state
            event_name = "chunk_buffered"
            reason = "accumulating_t2_window"

            if prev_state in (
                SpeculativeTurnState.SPECULATIVE_THINK,
                SpeculativeTurnState.COURSE_CORRECT_SIGKV,
            ):
                if delta:
                    novelty = (
                        float(chunk.explicit_novelty)
                        if chunk.explicit_novelty is not None
                        else estimate_semantic_novelty(self._speculative_baseline, delta)
                    )
                    if novelty > self.config.notice_sig_novelty_max or has_plot_twist_cue(delta):
                        sigkv_regime = SigkvRegime.CANCEL_RESTART
                        cancelled_keys = self.cancellation.cancel_turn(
                            self._turn_id, reason="sigkv_plot_twist_cancel_restart"
                        )
                        self._speculative_baseline = full_text
                        self._register_speculative_tokens_unlocked()
                        next_state = SpeculativeTurnState.COURSE_CORRECT_SIGKV
                        event_name = "sigkv_cancel_restart"
                        reason = "plot_twist_detected_restarting_speculative_think"
                    elif novelty > self.config.silent_swap_novelty_max:
                        sigkv_regime = SigkvRegime.A3_NEW_NOTICE_SIG
                        self._speculative_baseline = full_text
                        next_state = SpeculativeTurnState.COURSE_CORRECT_SIGKV
                        event_name = "sigkv_a3_notice_sig"
                        reason = "moderate_semantic_shift_injected_notice_signal"
                    else:
                        sigkv_regime = SigkvRegime.SILENT_SWAP
                        self._speculative_baseline = full_text
                        next_state = SpeculativeTurnState.SPECULATIVE_THINK
                        event_name = "sigkv_silent_swap"
                        reason = "low_novelty_silent_t2_hot_dock_update"
            elif prev_state is SpeculativeTurnState.LISTENING:
                if (
                    len(self._t2_chunks) >= self.config.speculative_trigger_chunks
                    or word_count >= self.config.speculative_min_words
                ) and full_text:
                    self._speculative_baseline = full_text
                    self._register_speculative_tokens_unlocked()
                    next_state = SpeculativeTurnState.SPECULATIVE_THINK
                    event_name = "speculative_think_started"
                    reason = "early_kvcore_premount_and_speculative_draft_started"

            # 4. Joint Acoustic + Semantic <WAIT> vs <YIELD_SPEAK> gate
            acoustic_done = bool(chunk.is_final) or (
                not chunk.vad_speech and float(chunk.silence_ms) >= self.config.thinking_pause_min_silence_ms
            ) or (not chunk.vad_speech and float(chunk.eou_prob) >= self.config.eou_yield_threshold)

            incomplete, sem_reason = is_semantically_incomplete(full_text)
            semantic_done = (not incomplete) and (
                float(chunk.eou_prob) >= self.config.eou_yield_threshold or bool(chunk.is_final)
            )

            # Never yield on a brand-new plot-twist CANCEL_RESTART unless explicitly final
            if sigkv_regime is SigkvRegime.CANCEL_RESTART and not chunk.is_final:
                yield_decision = TurnYieldDecision.WAIT
                reason = f"{reason}; holding_floor_for_revised_clause"
            elif acoustic_done and semantic_done and full_text:
                yield_decision = TurnYieldDecision.YIELD_SPEAK
                next_state = SpeculativeTurnState.YIELD_SPEAK
                self._register_speaking_tokens_unlocked()
                event_name = "turn_yield_speak"
                reason = "joint_acoustic_and_semantic_eou_passed"
            elif acoustic_done and incomplete:
                yield_decision = TurnYieldDecision.WAIT
                event_name = "thinking_pause_wait"
                reason = f"acoustic_pause_but_semantically_open ({sem_reason})"
            elif acoustic_done and not semantic_done:
                yield_decision = TurnYieldDecision.WAIT
                event_name = "low_eou_wait"
                reason = f"acoustic_pause_but_eou_below_threshold ({chunk.eou_prob:.2f})"
            else:
                yield_decision = TurnYieldDecision.WAIT

            self._last_duplex_probs = self._normalize_duplex_probs(
                chunk.duplex_probs, fallback_decision=yield_decision, eou_prob=chunk.eou_prob
            )
            return self._emit_unlocked(
                prev_state=prev_state,
                next_state=next_state,
                event=event_name,
                sigkv_regime=sigkv_regime,
                yield_decision=yield_decision,
                novelty_score=novelty,
                voe_alpha=voe_dec.alpha,
                voe_state=voe_dec.state,
                cancelled_keys=cancelled_keys,
                reason=reason,
            )

    def trigger_barge_in(
        self,
        *,
        reason: str = "operator_barge_in",
        exclude_scopes: tuple[str, ...] = (),
    ) -> SpeculativeTransition:
        """Immediately cancel active generation & playback and flush Mouth."""
        with self._lock:
            prev_state = self._state
            cancelled = self.cancellation.cancel_all(
                exclude_scopes=exclude_scopes,
                reason=reason,
            )
            voe_dec = self.voe.evaluate("chimera_voice_reflex", 1.0)
            self._t2_chunks.clear()
            self._transcript_parts.clear()
            self._speculative_baseline = ""
            self._last_duplex_probs = self._normalize_duplex_probs(
                None, fallback_decision=TurnYieldDecision.BARGE_IN_FLUSH
            )
            return self._emit_unlocked(
                prev_state=prev_state,
                next_state=SpeculativeTurnState.BARGE_IN_FLUSH,
                event="barge_in_flush",
                sigkv_regime=SigkvRegime.CANCEL_RESTART,
                yield_decision=TurnYieldDecision.BARGE_IN_FLUSH,
                novelty_score=1.0,
                voe_alpha=voe_dec.alpha,
                voe_state=voe_dec.state,
                cancelled_keys=cancelled,
                reason=reason,
            )

    def complete_speech_and_listen(self) -> SpeculativeTransition:
        """Mark the current `<say>` playback finished and reset cleanly to `LISTENING`."""
        with self._lock:
            prev_state = self._state
            self.cancellation.cancel_turn(self._turn_id, reason="turn_completed")
            self._turn_id = self._next_turn_id_unlocked()
            self._t2_chunks.clear()
            self._transcript_parts.clear()
            self._speculative_baseline = ""
            self._premount_topics = ()
            voe_dec = self.voe.evaluate("chimera_voice_reflex", 0.0)
            return self._emit_unlocked(
                prev_state=prev_state,
                next_state=SpeculativeTurnState.LISTENING,
                event="turn_completed_listening",
                sigkv_regime=SigkvRegime.NONE,
                yield_decision=TurnYieldDecision.WAIT,
                novelty_score=0.0,
                voe_alpha=voe_dec.alpha,
                voe_state=voe_dec.state,
                reason="speech_finished_ready_for_next_turn",
            )

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot for Studio UI & Flight Recorder."""
        with self._lock:
            return {
                "turn_id": self._turn_id,
                "state": self._state.value,
                "sigkv_regime": self._last_regime.value,
                "yield_decision": self._last_yield.value,
                "voe_alpha": float(self._last_voe_alpha),
                "voe_state": self._last_voe_state,
                "duplex_probs": dict(self._last_duplex_probs),
                "duplex_thresholds": {
                    "tau_yield": float(self.config.duplex_tau_yield),
                    "tau_barge": float(self.config.duplex_tau_barge),
                    "tau_backchannel": float(self.config.duplex_tau_backchannel),
                },
                "backchannel_count": int(self._backchannel_count),
                "speculative_revision": self._speculative_revision,
                "t2_chunk_count": len(self._t2_chunks),
                "transcript": " ".join(self._transcript_parts).strip(),
                "premount_topics": list(self._premount_topics),
                "active_cancellation_scopes": self.cancellation.active_scopes(),
                "max_output_tokens": self.config.max_output_tokens,
                "recent_transitions": [t.to_dict() for t in self._transitions[-12:]],
            }


def reduce_chimera_events(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Pure event-sourced Flight Recorder reducer (LIVE <-> REPLAY parity)."""
    state = SpeculativeTurnState.LISTENING.value
    sigkv_regime = SigkvRegime.NONE.value
    yield_decision = TurnYieldDecision.WAIT.value
    turn_id = ""
    barge_in_count = 0
    backchannel_count = 0
    sigkv_course_corrections = 0
    silence_rejections = 0
    premount_topics: list[str] = []
    last_seq = 0
    total_events = 0

    for ev in events:
        total_events += 1
        last_seq = max(last_seq, int(ev.get("seq", 0) or 0))
        if ev.get("turn_id"):
            turn_id = str(ev["turn_id"])
        if ev.get("next_state"):
            state = str(ev["next_state"])
        if ev.get("sigkv_regime"):
            sigkv_regime = str(ev["sigkv_regime"])
            if sigkv_regime in (SigkvRegime.A3_NEW_NOTICE_SIG.value, SigkvRegime.CANCEL_RESTART.value):
                sigkv_course_corrections += 1
        if ev.get("yield_decision"):
            yield_decision = str(ev["yield_decision"])
        if ev.get("event") in ("barge_in_detected", "barge_in_flush"):
            barge_in_count += 1
        if ev.get("event") == "backchannel_acknowledged" or ev.get("yield_decision") == TurnYieldDecision.BACKCHANNEL.value:
            backchannel_count += 1
        if ev.get("rejected_silence"):
            silence_rejections += 1
        if isinstance(ev.get("premount_topics"), list):
            premount_topics = [str(x) for x in ev["premount_topics"]]

    return {
        "state": state,
        "sigkv_regime": sigkv_regime,
        "yield_decision": yield_decision,
        "turn_id": turn_id,
        "last_seq": last_seq,
        "total_events": total_events,
        "barge_in_count": barge_in_count,
        "backchannel_count": backchannel_count,
        "sigkv_course_corrections": sigkv_course_corrections,
        "silence_rejections": silence_rejections,
        "premount_topics": premount_topics,
    }


__all__ = [
    "SigkvRegime",
    "TurnYieldDecision",
    "is_backchannel_cue",
    "ListeningChunk",
    "SpeculativeTurnConfig",
    "SpeculativeTransition",
    "extract_premount_topics",
    "is_semantically_incomplete",
    "has_plot_twist_cue",
    "estimate_semantic_novelty",
    "SpeculativeListeningController",
    "reduce_chimera_events",
]

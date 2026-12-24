"""Self-Improving 16-Mode Reflection Engine, 75% Wrap & Reflect Monitor & Sensor #6 Drift Monitor.

Implements the canonical 16 research-challenge modes (`modes.md`) with clean-KV
independent reviewer prompt generation (zero writer `<think>` leakage), three
reflection triggers:

  - Trigger 1 (`plan_micro_challenge`): Live 2-mode micro-challenge with zero
    bloat on normal turns (`["abductive", "reductionist"]` on retry thrash,
    `["adversarial", "inversion"]` on surprising pass / risky edit / confidence flip).
  - Trigger 2 (`SessionReflectionEngine`): Idle-GPU / end-of-session 16-mode SWR
    reflection producing deduped `.kvbrain/lessons.md` deltas, direct
    `HippocampalIndex` Hebbian strengthening/demotion + `mark_stale` methylation,
    and validated `RuntimeConfigStore` tuning suggestions.
  - Trigger 3 (`build_decision_challenge_batch`): Clean-KV C8 fan-out builder for
    "Challenge This Decision" (`4-core` in 1 wave or `16-full` in 2 C8 waves).

Also provides:
  - `ContextCheckpointMonitor`: 75% context "Wrap & Reflect" soft-trigger
    productizing the deliberate 25%-remaining rehydrate protocol while keeping
    CoW `.kvb` bricks hot in VRAM.
  - `EnvelopeDriftMonitor` (Sensor #6): Per-run rolling tracker for double-`</think>`
    rehearsal, `<patch>` vs bare-path parse failures, `think/visible` token ratio,
    and ceiling cutoffs with structured threshold alerts.

Pure Python stdlib, thread-safe (`RLock`), zero GPU/network overhead.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import line_ends

if TYPE_CHECKING:
    from kvlink.studio.config_registry import RuntimeConfigStore
    from kvlink.studio.hippocampal_index import HippocampalIndex

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_WRAP_REFLECT_THRESHOLD_PCT: float = 0.75
DEFAULT_URGENT_WRAP_THRESHOLD_PCT: float = 0.88
DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD: int = 2
DEFAULT_IDLE_SWR_REFLECTION_ENABLED: bool = True
DEFAULT_REFLECTION_MODE_PACK: str = "4-core"
VALID_REFLECTION_MODE_PACKS: tuple[str, ...] = ("4-core", "16-full")
DEFAULT_DRIFT_ALERT_REHEARSAL_RATE: float = 0.10
DEFAULT_DRIFT_ALERT_PARSE_FAILURE_RATE: float = 0.15
DEFAULT_DRIFT_ALERT_THINK_RATIO: float = 25.0
DEFAULT_C8_WAVE_SIZE: int = 8

MODE_PACK_4_CORE: tuple[str, ...] = (
    "abductive",
    "counterfactual",
    "adversarial",
    "inversion",
)

MICRO_CHALLENGE_RETRY_MODES: tuple[str, ...] = ("abductive", "reductionist")
MICRO_CHALLENGE_SURPRISE_MODES: tuple[str, ...] = ("adversarial", "inversion")

_THINK_PAIRED_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAIL_RE = re.compile(r"<think\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_PATCH_TAG_RE = re.compile(r"<patch\b[^>]*>.*?</patch>", re.IGNORECASE | re.DOTALL)
_PATCH_OPEN_RE = re.compile(r"<patch\b[^>]*>", re.IGNORECASE)
_BARE_PATH_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*\* Update File:|---\s+[ab]/|\+\+\+\s+[ab]/|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}:)",
    re.MULTILINE,
)
_LESSON_NORM_RE = re.compile(r"[^a-z0-9]+")


# ---------------------------------------------------------------------------
# Clean-KV Writer-Thinking Scrubber
# ---------------------------------------------------------------------------

def contains_writer_thinking(text: str) -> bool:
    """Return True if `text` contains any `<think>` or `</think>` delimiter."""
    if not text:
        return False
    return bool(_THINK_OPEN_RE.search(text) or _THINK_CLOSE_RE.search(text))


def strip_writer_thinking(text: str) -> tuple[str, bool]:
    """Strip all writer `<think>...</think>` blocks, unclosed `<think>` tails,
    and pre-`</think>` rehearsal prefixes so clean-KV reviewers see zero leaked CoT.

    Returns `(sanitized_text, stripped_any)`.
    """
    raw = str(text or "")
    if not raw:
        return "", False

    stripped_any = False
    cleaned = raw

    if _THINK_PAIRED_RE.search(cleaned):
        cleaned = _THINK_PAIRED_RE.sub("", cleaned)
        stripped_any = True

    if _THINK_OPEN_TAIL_RE.search(cleaned):
        cleaned = _THINK_OPEN_TAIL_RE.sub("", cleaned)
        stripped_any = True

    # Handle raw completions where `<think>` lived in the prompt template and
    # only `</think>` (or double-`</think>` rehearsal) appears in the body.
    if _THINK_CLOSE_RE.search(cleaned):
        matches = list(_THINK_CLOSE_RE.finditer(cleaned))
        cleaned = cleaned[matches[-1].end() :]
        stripped_any = True

    # Normalize excess blank lines introduced by stripping
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, stripped_any


# ---------------------------------------------------------------------------
# Canonical 16 Modes (`modes.md`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReflectionModeSpec:
    """Specification of one canonical research/engineering challenge mode."""

    mode_id: str
    label: str
    core_deliverable: str
    mistake_check: str
    category: str

    def build_clean_kv_prompt(
        self,
        subject: str,
        *,
        evidence: str = "",
        context_summary: str = "",
        extra_instructions: str = "",
    ) -> tuple[str, bool]:
        """Build a clean-KV independent reviewer prompt with zero writer `<think>` leakage."""
        clean_subject, s1 = strip_writer_thinking(subject)
        clean_evidence, s2 = strip_writer_thinking(evidence)
        clean_context, s3 = strip_writer_thinking(context_summary)
        clean_extra, s4 = strip_writer_thinking(extra_instructions)
        stripped_any = bool(s1 or s2 or s3 or s4)

        lines: list[str] = [
            f"[CLEAN-KV INDEPENDENT REVIEWER | MODE: {self.label} ({self.mode_id})]",
            "You are operating in a fresh, isolated KV cache with zero prior chain-of-thought.",
            "Evaluate strictly from the provided artifacts and evidence. Do not invent measurements.",
            "Use existing evidence before proposing an expensive intervention.",
            "",
            f"Mode: {self.label} (`{self.mode_id}`)",
            f"Required Deliverable: {self.core_deliverable}",
            f"Mandatory Falsifier / Mistake Check: {self.mistake_check}",
            "",
            "### Decision / Subject Under Review",
            clean_subject or "(no subject provided)",
        ]
        if clean_context:
            lines.extend(["", "### Context Summary (L3 / Scope)", clean_context])
        if clean_evidence:
            lines.extend(["", "### Observed Evidence (Diffs / Tests / Traces)", clean_evidence])
        if clean_extra:
            lines.extend(["", "### Additional Constraints", clean_extra])
        lines.extend([
            "",
            "### Response Contract",
            f"1. Produce the exact deliverable: {self.core_deliverable}",
            f"2. Explicitly execute the falsifier / mistake check: {self.mistake_check}",
            "3. End with one short, transferable lesson that applies without importing hidden assumptions.",
        ])
        return "\n".join(lines), stripped_any

    def to_dict(self) -> dict[str, str]:
        return {
            "mode_id": self.mode_id,
            "label": self.label,
            "core_deliverable": self.core_deliverable,
            "mistake_check": self.mistake_check,
            "category": self.category,
        }


REFLECTION_MODES: tuple[ReflectionModeSpec, ...] = (
    ReflectionModeSpec(
        mode_id="inductive",
        label="Inductive",
        core_deliverable="Pattern across distinct cases and a counterexample",
        mistake_check="Count tasks apart from seeds, retries and related measurements.",
        category="empirical",
    ),
    ReflectionModeSpec(
        mode_id="deductive",
        label="Deductive",
        core_deliverable="Invariant and boundary where it must hold",
        mistake_check="Try the same bytes under a different authority or revision.",
        category="formal",
    ),
    ReflectionModeSpec(
        mode_id="abductive",
        label="Abductive",
        core_deliverable="Two or more plausible causes and divergent predictions",
        mistake_check="Include a measurement artifact or operational explanation.",
        category="diagnostic",
    ),
    ReflectionModeSpec(
        mode_id="reductionist",
        label="Reductionist",
        core_deliverable="Smallest example preserving the important failure",
        mistake_check="Show that the simplified case still exercises the real consumer.",
        category="diagnostic",
    ),
    ReflectionModeSpec(
        mode_id="constructive",
        label="Constructive",
        core_deliverable="Tiny implementation or explicit input and output contract",
        mistake_check="Distinguish a design from an executed test.",
        category="formal",
    ),
    ReflectionModeSpec(
        mode_id="analogical",
        label="Analogical",
        core_deliverable="A transferable mechanism from another field",
        mistake_check="State where the analogy makes the wrong prediction.",
        category="creative",
    ),
    ReflectionModeSpec(
        mode_id="counterfactual",
        label="Counterfactual",
        core_deliverable="A matched intervention with one changed factor",
        mistake_check="Check order, prior state, warmth and ordinary repetition noise.",
        category="causal",
    ),
    ReflectionModeSpec(
        mode_id="dialectical",
        label="Dialectical",
        core_deliverable="Conditions under which each opposing recommendation wins",
        mistake_check="Give a condition under which you would reverse your pick.",
        category="strategic",
    ),
    ReflectionModeSpec(
        mode_id="adversarial",
        label="Adversarial",
        core_deliverable="Broken near-match and correct alternative",
        mistake_check="The check must reject the former and accept the latter.",
        category="adversarial",
    ),
    ReflectionModeSpec(
        mode_id="evolutionary",
        label="Evolutionary",
        core_deliverable="A baseline and one small improvement at a time",
        mistake_check="Hold back independent cases and count discarded variants.",
        category="empirical",
    ),
    ReflectionModeSpec(
        mode_id="systems_thinking",
        label="Systems thinking",
        core_deliverable="Path from request to downstream verified work",
        mistake_check="Include retries, queueing, state restoration and subsequent consumers.",
        category="systems",
    ),
    ReflectionModeSpec(
        mode_id="information_theoretic",
        label="Information-theoretic",
        core_deliverable="The smallest observation that separates plausible actions",
        mistake_check="Remove it, substitute a placebo, and keep legitimate repetitions.",
        category="causal",
    ),
    ReflectionModeSpec(
        mode_id="economic",
        label="Economic",
        core_deliverable="Marginal verified gains for the next unit of cost",
        mistake_check="Include preparation and opportunity cost. Zero wins leaves cost per win undefined.",
        category="systems",
    ),
    ReflectionModeSpec(
        mode_id="first_principles",
        label="First principles",
        core_deliverable="Requirement that survives removal of the current technology",
        mistake_check="Give a deterministic alternative a fair comparison.",
        category="strategic",
    ),
    ReflectionModeSpec(
        mode_id="inversion",
        label="Inversion",
        core_deliverable="A way to create convincing false success",
        mistake_check="Record a check that catches selection, leakage or a weakened test.",
        category="adversarial",
    ),
    ReflectionModeSpec(
        mode_id="design_fiction",
        label="Design fiction",
        core_deliverable="A concrete user decision after the idea works",
        mistake_check="Trace back prerequisites, reversible steps and a reason to stop.",
        category="strategic",
    ),
)

REFLECTION_MODE_BY_ID: dict[str, ReflectionModeSpec] = {m.mode_id: m for m in REFLECTION_MODES}
CANONICAL_MODE_IDS: tuple[str, ...] = tuple(m.mode_id for m in REFLECTION_MODES)
MODE_PACK_16_FULL: tuple[str, ...] = CANONICAL_MODE_IDS


def get_reflection_mode(mode_id: str) -> ReflectionModeSpec:
    key = str(mode_id or "").strip().lower().replace("-", "_").replace(" ", "_")
    spec = REFLECTION_MODE_BY_ID.get(key)
    if spec is None:
        raise ValueError(f"Unknown reflection mode {mode_id!r}; valid modes: {list(CANONICAL_MODE_IDS)}")
    return spec


def list_reflection_modes() -> list[dict[str, str]]:
    return [m.to_dict() for m in REFLECTION_MODES]


# ---------------------------------------------------------------------------
# Configuration Dataclass (Synced with `RuntimeConfigStore`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReflectionConfig:
    """Live runtime configuration for the reflection engine, checkpoint monitor, and drift monitor."""

    wrap_reflect_threshold_pct: float = DEFAULT_WRAP_REFLECT_THRESHOLD_PCT
    urgent_wrap_threshold_pct: float = DEFAULT_URGENT_WRAP_THRESHOLD_PCT
    micro_challenge_retry_threshold: int = DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD
    idle_swr_reflection_enabled: bool = DEFAULT_IDLE_SWR_REFLECTION_ENABLED
    default_mode_pack: str = DEFAULT_REFLECTION_MODE_PACK
    drift_alert_rehearsal_rate: float = DEFAULT_DRIFT_ALERT_REHEARSAL_RATE
    drift_alert_parse_failure_rate: float = DEFAULT_DRIFT_ALERT_PARSE_FAILURE_RATE
    drift_alert_think_ratio: float = DEFAULT_DRIFT_ALERT_THINK_RATIO

    @classmethod
    def from_config_values(cls, values: Mapping[str, Any]) -> ReflectionConfig:
        soft = float(values.get("wrap_reflect_threshold_pct", DEFAULT_WRAP_REFLECT_THRESHOLD_PCT))
        soft = max(0.50, min(0.95, soft))
        urgent = max(DEFAULT_URGENT_WRAP_THRESHOLD_PCT, min(0.98, round(soft + 0.08, 4)))
        if soft <= 0.80:
            urgent = DEFAULT_URGENT_WRAP_THRESHOLD_PCT
        mode_pack = str(values.get("reflection_default_mode_pack", DEFAULT_REFLECTION_MODE_PACK)).strip()
        if mode_pack not in VALID_REFLECTION_MODE_PACKS:
            mode_pack = DEFAULT_REFLECTION_MODE_PACK
        return cls(
            wrap_reflect_threshold_pct=soft,
            urgent_wrap_threshold_pct=urgent,
            micro_challenge_retry_threshold=max(
                1, int(values.get("micro_challenge_retry_threshold", DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD))
            ),
            idle_swr_reflection_enabled=bool(
                values.get("idle_swr_reflection_enabled", DEFAULT_IDLE_SWR_REFLECTION_ENABLED)
            ),
            default_mode_pack=mode_pack,
            drift_alert_rehearsal_rate=max(
                0.001,
                min(1.0, float(values.get("drift_alert_rehearsal_rate", DEFAULT_DRIFT_ALERT_REHEARSAL_RATE))),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "wrap_reflect_threshold_pct": self.wrap_reflect_threshold_pct,
            "urgent_wrap_threshold_pct": self.urgent_wrap_threshold_pct,
            "micro_challenge_retry_threshold": self.micro_challenge_retry_threshold,
            "idle_swr_reflection_enabled": self.idle_swr_reflection_enabled,
            "default_mode_pack": self.default_mode_pack,
            "drift_alert_rehearsal_rate": self.drift_alert_rehearsal_rate,
            "drift_alert_parse_failure_rate": self.drift_alert_parse_failure_rate,
            "drift_alert_think_ratio": self.drift_alert_think_ratio,
        }


# ---------------------------------------------------------------------------
# Clean-KV Prompt & C8 Fan-Out Batch Models (Trigger 1 & Trigger 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChallengePrompt:
    """One clean-KV independent reviewer prompt bound to a canonical mode."""

    mode_id: str
    label: str
    wave_index: int
    slot_index: int
    core_deliverable: str
    mistake_check: str
    prompt: str
    clean_kv: bool = True
    writer_think_stripped: bool = False

    def to_dispatch_request(self, *, batch_id: str = "") -> dict[str, Any]:
        slot_id = f"{batch_id}:w{self.wave_index}:s{self.slot_index}:{self.mode_id}" if batch_id else f"w{self.wave_index}:s{self.slot_index}:{self.mode_id}"
        return {
            "slot_id": slot_id,
            "wave_index": self.wave_index,
            "slot_index": self.slot_index,
            "mode_id": self.mode_id,
            "label": self.label,
            "clean_kv": self.clean_kv,
            "messages": [{"role": "user", "content": self.prompt}],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_id": self.mode_id,
            "label": self.label,
            "wave_index": self.wave_index,
            "slot_index": self.slot_index,
            "core_deliverable": self.core_deliverable,
            "mistake_check": self.mistake_check,
            "prompt": self.prompt,
            "clean_kv": self.clean_kv,
            "writer_think_stripped": self.writer_think_stripped,
        }


@dataclass(frozen=True)
class ChallengeWave:
    """One C8-aligned parallel dispatch wave of independent clean-KV prompts."""

    wave_index: int
    prompts: tuple[ChallengePrompt, ...]

    @property
    def slot_count(self) -> int:
        return len(self.prompts)

    @property
    def mode_ids(self) -> tuple[str, ...]:
        return tuple(p.mode_id for p in self.prompts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_index": self.wave_index,
            "slot_count": self.slot_count,
            "mode_ids": list(self.mode_ids),
            "prompts": [p.to_dict() for p in self.prompts],
        }


@dataclass(frozen=True)
class DecisionChallengeBatch:
    """Trigger 3 clean-KV C8 fan-out batch (`4-core` or `16-full` across 2 C8 waves)."""

    batch_id: str
    mode_pack: str
    wave_size: int
    waves: tuple[ChallengeWave, ...]
    prompts: tuple[ChallengePrompt, ...]
    clean_kv: bool = True
    writer_think_stripped: bool = False
    decision_preview: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_modes(self) -> int:
        return len(self.prompts)

    @property
    def wave_count(self) -> int:
        return len(self.waves)

    def to_dispatch_requests(self) -> list[dict[str, Any]]:
        return [p.to_dispatch_request(batch_id=self.batch_id) for p in self.prompts]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "mode_pack": self.mode_pack,
            "wave_size": self.wave_size,
            "wave_count": self.wave_count,
            "total_modes": self.total_modes,
            "clean_kv": self.clean_kv,
            "writer_think_stripped": self.writer_think_stripped,
            "decision_preview": self.decision_preview,
            "waves": [w.to_dict() for w in self.waves],
            "prompts": [p.to_dict() for p in self.prompts],
            "dispatch_requests": self.to_dispatch_requests(),
            "metadata": dict(self.metadata),
        }


def build_decision_challenge_batch(
    decision: str,
    *,
    evidence: str = "",
    context_summary: str = "",
    mode_pack: str = DEFAULT_REFLECTION_MODE_PACK,
    custom_modes: Optional[Sequence[str]] = None,
    wave_size: int = DEFAULT_C8_WAVE_SIZE,
    metadata: Optional[Mapping[str, Any]] = None,
) -> DecisionChallengeBatch:
    """Trigger 3 — Build a clean-KV C8 fan-out review batch with zero writer `<think>` leakage.

    - `mode_pack="4-core"` -> `("abductive", "counterfactual", "adversarial", "inversion")` (1 wave of 4)
    - `mode_pack="16-full"` -> all 16 canonical modes in 2 C8 waves (8 + 8)
    - `custom_modes` -> explicit subset of canonical mode IDs chunked into `wave_size` waves
    """
    eff_wave_size = max(1, int(wave_size))
    if custom_modes is not None:
        selected_specs = tuple(get_reflection_mode(m) for m in custom_modes)
        if not selected_specs:
            raise ValueError("custom_modes must contain at least one valid reflection mode")
        eff_pack = "custom"
    else:
        pack_norm = str(mode_pack or DEFAULT_REFLECTION_MODE_PACK).strip().lower()
        if pack_norm == "4-core":
            selected_specs = tuple(REFLECTION_MODE_BY_ID[m] for m in MODE_PACK_4_CORE)
        elif pack_norm == "16-full":
            selected_specs = REFLECTION_MODES
        else:
            raise ValueError(
                f"Unknown mode_pack {mode_pack!r}; expected one of {list(VALID_REFLECTION_MODE_PACKS)}"
            )
        eff_pack = pack_norm

    clean_decision, _ = strip_writer_thinking(decision)
    digest = hashlib.sha256(
        f"{eff_pack}|{clean_decision}|{len(selected_specs)}".encode("utf-8")
    ).hexdigest()[:10]
    batch_id = f"chg_{eff_pack.replace('-', '_')}_{digest}"

    prompts: list[ChallengePrompt] = []
    any_stripped = False
    for idx, spec in enumerate(selected_specs):
        w_idx = idx // eff_wave_size
        s_idx = idx % eff_wave_size
        prompt_text, stripped = spec.build_clean_kv_prompt(
            decision,
            evidence=evidence,
            context_summary=context_summary,
        )
        any_stripped = any_stripped or stripped
        prompts.append(
            ChallengePrompt(
                mode_id=spec.mode_id,
                label=spec.label,
                wave_index=w_idx,
                slot_index=s_idx,
                core_deliverable=spec.core_deliverable,
                mistake_check=spec.mistake_check,
                prompt=prompt_text,
                clean_kv=True,
                writer_think_stripped=stripped,
            )
        )

    waves: list[ChallengeWave] = []
    for start in range(0, len(prompts), eff_wave_size):
        chunk = tuple(prompts[start : start + eff_wave_size])
        waves.append(ChallengeWave(wave_index=start // eff_wave_size, prompts=chunk))

    return DecisionChallengeBatch(
        batch_id=batch_id,
        mode_pack=eff_pack,
        wave_size=eff_wave_size,
        waves=tuple(waves),
        prompts=tuple(prompts),
        clean_kv=True,
        writer_think_stripped=any_stripped,
        decision_preview=clean_decision[:240],
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Trigger 1 — Live 2-Mode Micro-Challenge
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MicroChallengePlan:
    """Result of Trigger 1 live micro-challenge gating (`triggered=False` on normal turns)."""

    triggered: bool
    trigger_reason: Optional[str]
    modes: tuple[str, ...]
    prompts: tuple[ChallengePrompt, ...]
    clean_kv: bool = True
    retry_count: int = 0
    retry_threshold: int = DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD
    writer_think_stripped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": self.triggered,
            "trigger_reason": self.trigger_reason,
            "modes": list(self.modes),
            "prompts": [p.to_dict() for p in self.prompts],
            "clean_kv": self.clean_kv,
            "retry_count": self.retry_count,
            "retry_threshold": self.retry_threshold,
            "writer_think_stripped": self.writer_think_stripped,
        }


def plan_micro_challenge(
    *,
    retry_count: int = 0,
    retry_threshold: int = DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD,
    surprising_pass: bool = False,
    risky_edit: bool = False,
    confidence_flip: bool = False,
    subject: str = "",
    evidence: str = "",
    failure_summary: str = "",
    touched_files: Sequence[str] = (),
) -> MicroChallengePlan:
    """Trigger 1 — Live 2-Mode Micro-Challenge planner (zero bloat on normal turns).

    - Repeated failure / retry thrash (`retry_count >= retry_threshold`) ->
      clean-KV `["abductive", "reductionist"]` (2 rival root causes + smallest reproducer).
    - Surprising pass / risky edit / confidence flip ->
      clean-KV `["adversarial", "inversion"]` (broken near-match + false-success check).
    - Normal turns -> `triggered=False`, `modes=()`, `prompts=()`.
    """
    eff_threshold = max(1, int(retry_threshold))
    eff_retries = max(0, int(retry_count))

    selected_modes: tuple[str, ...] = ()
    trigger_reason: Optional[str] = None
    extra_hint = ""

    if eff_retries >= eff_threshold:
        selected_modes = MICRO_CHALLENGE_RETRY_MODES
        trigger_reason = "retry_thrash"
        extra_hint = (
            f"Retry thrash detected ({eff_retries} failures >= threshold {eff_threshold}). "
            "Focus on 2 rival root causes with divergent predictions and the smallest reproducer "
            "that still exercises the real consumer."
        )
    elif surprising_pass or risky_edit or confidence_flip:
        selected_modes = MICRO_CHALLENGE_SURPRISE_MODES
        reasons: list[str] = []
        if surprising_pass:
            reasons.append("surprising_pass")
        if risky_edit:
            reasons.append("risky_edit")
        if confidence_flip:
            reasons.append("confidence_flip")
        trigger_reason = "+".join(reasons)
        extra_hint = (
            f"Triggered by {trigger_reason}. Construct a broken near-match that the check must reject "
            "and verify the test/evaluation cannot produce convincing false success."
        )
    else:
        return MicroChallengePlan(
            triggered=False,
            trigger_reason=None,
            modes=(),
            prompts=(),
            clean_kv=True,
            retry_count=eff_retries,
            retry_threshold=eff_threshold,
            writer_think_stripped=False,
        )

    evidence_parts: list[str] = []
    if failure_summary:
        evidence_parts.append(f"Failure / Anomaly Summary:\n{failure_summary}")
    if touched_files:
        files_str = ", ".join(shown_name(f) for f in touched_files if str(f or "").strip())
        if files_str:
            evidence_parts.append(f"Touched Files: {files_str}")
    if evidence:
        evidence_parts.append(str(evidence))
    combined_evidence = "\n\n".join(evidence_parts)

    prompts: list[ChallengePrompt] = []
    any_stripped = False
    for slot_idx, mid in enumerate(selected_modes):
        spec = REFLECTION_MODE_BY_ID[mid]
        prompt_text, stripped = spec.build_clean_kv_prompt(
            subject or f"Live micro-challenge ({trigger_reason})",
            evidence=combined_evidence,
            extra_instructions=extra_hint,
        )
        any_stripped = any_stripped or stripped
        prompts.append(
            ChallengePrompt(
                mode_id=spec.mode_id,
                label=spec.label,
                wave_index=0,
                slot_index=slot_idx,
                core_deliverable=spec.core_deliverable,
                mistake_check=spec.mistake_check,
                prompt=prompt_text,
                clean_kv=True,
                writer_think_stripped=stripped,
            )
        )

    return MicroChallengePlan(
        triggered=True,
        trigger_reason=trigger_reason,
        modes=selected_modes,
        prompts=tuple(prompts),
        clean_kv=True,
        retry_count=eff_retries,
        retry_threshold=eff_threshold,
        writer_think_stripped=any_stripped,
    )


# ---------------------------------------------------------------------------
# Trigger 2 — Idle-GPU / End-of-Session 16-Mode SWR Reflection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BrickTrace:
    """Mounted brick trace observed during a session."""

    brick_id: str
    outcome_success: bool = True
    caused_regression: bool = False
    caused_flip: bool = False
    co_mounted_with: tuple[str, ...] = ()
    file_paths: tuple[str, ...] = ()

    @classmethod
    def coerce(cls, raw: BrickTrace | Mapping[str, Any]) -> BrickTrace:
        if isinstance(raw, cls):
            return raw
        return cls(
            brick_id=str(raw.get("brick_id") or "").strip(),
            outcome_success=bool(raw.get("outcome_success", True)),
            caused_regression=bool(raw.get("caused_regression", False)),
            caused_flip=bool(raw.get("caused_flip", False)),
            co_mounted_with=tuple(str(b).strip() for b in (raw.get("co_mounted_with") or ()) if str(b or "").strip()),
            file_paths=tuple(str(f).strip() for f in (raw.get("file_paths") or ()) if str(f or "").strip()),
        )


@dataclass(frozen=True)
class RoutingTrace:
    """Hippocampal routing decision observed during a session."""

    query: str
    action: str
    brick_ids: tuple[str, ...] = ()
    outcome_success: Optional[bool] = None
    distractor_flip: bool = False
    margin_ratio: float = 0.0

    @classmethod
    def coerce(cls, raw: RoutingTrace | Mapping[str, Any]) -> RoutingTrace:
        if isinstance(raw, cls):
            return raw
        raw_ok = raw.get("outcome_success")
        return cls(
            query=str(raw.get("query") or ""),
            action=str(raw.get("action") or "abstain_trust_l3"),
            brick_ids=tuple(str(b).strip() for b in (raw.get("brick_ids") or ()) if str(b or "").strip()),
            outcome_success=None if raw_ok is None else bool(raw_ok),
            distractor_flip=bool(raw.get("distractor_flip", False)),
            margin_ratio=float(raw.get("margin_ratio", 0.0) or 0.0),
        )


@dataclass(frozen=True)
class TestOutcome:
    """Structured test result recorded in a session summary."""

    __test__ = False

    name: str
    passed: bool
    duration_s: float = 0.0
    error_summary: str = ""
    flaky: bool = False

    @classmethod
    def coerce(cls, raw: TestOutcome | Mapping[str, Any]) -> TestOutcome:
        if isinstance(raw, cls):
            return raw
        return cls(
            name=str(raw.get("name") or "unnamed_test"),
            passed=bool(raw.get("passed", False)),
            duration_s=float(raw.get("duration_s", 0.0) or 0.0),
            error_summary=str(raw.get("error_summary") or ""),
            flaky=bool(raw.get("flaky", False)),
        )


@dataclass(frozen=True)
class SessionSummary:
    """Structured end-of-session telemetry fed into `SessionReflectionEngine`."""

    session_id: str
    goal: str = ""
    modified_files: tuple[str, ...] = ()
    diffs: tuple[str, ...] = ()
    test_outcomes: tuple[TestOutcome, ...] = ()
    mounted_brick_traces: tuple[BrickTrace, ...] = ()
    routing_decisions: tuple[RoutingTrace, ...] = ()
    holds: tuple[str, ...] = ()
    cutoffs: int = 0
    slow_commands: tuple[dict[str, Any], ...] = ()
    lessons: tuple[str, ...] = ()
    rehearsal_incidents: int = 0
    parse_failures: int = 0
    mode_pack: str = "16-full"

    @classmethod
    def from_dict(cls, data: SessionSummary | Mapping[str, Any]) -> SessionSummary:
        if isinstance(data, cls):
            return data
        raw_diffs = data.get("diffs") or ()
        if isinstance(raw_diffs, Mapping):
            diffs_tuple = tuple(f"{k}: {v}" for k, v in raw_diffs.items())
        elif isinstance(raw_diffs, str):
            diffs_tuple = (raw_diffs,) if raw_diffs.strip() else ()
        else:
            diffs_tuple = tuple(str(d) for d in raw_diffs if str(d or "").strip())

        raw_slow = data.get("slow_commands") or ()
        slow_list: list[dict[str, Any]] = []
        for item in raw_slow:
            if isinstance(item, Mapping):
                slow_list.append({
                    "command": str(item.get("command") or ""),
                    "duration_s": float(item.get("duration_s", 0.0) or 0.0),
                })

        return cls(
            session_id=str(data.get("session_id") or f"sess_{int(time.time())}"),
            goal=str(data.get("goal") or ""),
            modified_files=tuple(
                dict.fromkeys(str(f).strip() for f in (data.get("modified_files") or ()) if str(f or "").strip())
            ),
            diffs=diffs_tuple,
            test_outcomes=tuple(TestOutcome.coerce(t) for t in (data.get("test_outcomes") or ())),
            mounted_brick_traces=tuple(BrickTrace.coerce(b) for b in (data.get("mounted_brick_traces") or ())),
            routing_decisions=tuple(RoutingTrace.coerce(r) for r in (data.get("routing_decisions") or ())),
            holds=tuple(str(h).strip() for h in (data.get("holds") or ()) if str(h or "").strip()),
            cutoffs=max(0, int(data.get("cutoffs", 0) or 0)),
            slow_commands=tuple(slow_list),
            lessons=tuple(str(ls).strip() for ls in (data.get("lessons") or ()) if str(ls or "").strip()),
            rehearsal_incidents=max(0, int(data.get("rehearsal_incidents", 0) or 0)),
            parse_failures=max(0, int(data.get("parse_failures", 0) or 0)),
            mode_pack=str(data.get("mode_pack") or "16-full"),
        )


@dataclass(frozen=True)
class ConfigTuningSuggestion:
    """Validated `RuntimeConfigStore` tuning recommendation emitted by SWR reflection."""

    key: str
    current_value: Any
    suggested_value: Any
    reason: str
    severity: str = "info"  # "info" | "warning" | "high"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "current_value": self.current_value,
            "suggested_value": self.suggested_value,
            "reason": self.reason,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class SessionReflectionResult:
    """Output of Trigger 2 idle-GPU / end-of-session 16-mode SWR reflection."""

    session_id: str
    lessons_markdown_delta: str
    lessons_added: tuple[str, ...]
    lessons_skipped_duplicates: tuple[str, ...]
    lessons_persisted_path: Optional[str]
    hebbian_updates: tuple[dict[str, Any], ...]
    methylation_updates: tuple[dict[str, Any], ...]
    config_suggestions: tuple[ConfigTuningSuggestion, ...]
    swr_review_batch: DecisionChallengeBatch
    idle_swr_enabled: bool
    summary_stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "lessons_markdown_delta": self.lessons_markdown_delta,
            "lessons_added": list(self.lessons_added),
            "lessons_skipped_duplicates": list(self.lessons_skipped_duplicates),
            "lessons_persisted_path": self.lessons_persisted_path,
            "hebbian_updates": [dict(u) for u in self.hebbian_updates],
            "methylation_updates": [dict(u) for u in self.methylation_updates],
            "config_suggestions": [s.to_dict() for s in self.config_suggestions],
            "swr_review_batch": self.swr_review_batch.to_dict(),
            "idle_swr_enabled": self.idle_swr_enabled,
            "summary_stats": dict(self.summary_stats),
        }


def _normalize_lesson_key(text: str) -> str:
    cleaned, _ = strip_writer_thinking(text)
    cleaned = re.sub(r"^\s*[-*•]+\s*", "", cleaned).strip().lower()
    return _LESSON_NORM_RE.sub(" ", cleaned).strip()


def _extract_existing_lesson_keys(markdown_text: str) -> set[str]:
    keys: set[str] = set()
    for line in str(markdown_text or "").splitlines():
        s = line.strip()
        if s.startswith(("- ", "* ", "• ")):
            k = _normalize_lesson_key(s)
            if k:
                keys.add(k)
    return keys


class SessionReflectionEngine:
    """Orchestrates Trigger 1, Trigger 2 (SWR reflection), and Trigger 3 (C8 fan-out)."""

    def __init__(
        self,
        *,
        config: Optional[ReflectionConfig] = None,
        hippocampal_index: Optional[HippocampalIndex] = None,
        config_store: Optional[RuntimeConfigStore] = None,
        lessons_path: Optional[Path | str] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._config: ReflectionConfig = config or ReflectionConfig()
        self._hippocampal_index = hippocampal_index
        self._config_store = config_store
        self._lessons_path = Path(lessons_path) if lessons_path is not None else None
        self._history: deque[dict[str, Any]] = deque(maxlen=32)

    @property
    def config(self) -> ReflectionConfig:
        with self._lock:
            return self._config

    def set_config(self, config: ReflectionConfig) -> None:
        with self._lock:
            self._config = config

    def plan_micro_challenge(
        self,
        *,
        retry_count: int = 0,
        retry_threshold: Optional[int] = None,
        surprising_pass: bool = False,
        risky_edit: bool = False,
        confidence_flip: bool = False,
        subject: str = "",
        evidence: str = "",
        failure_summary: str = "",
        touched_files: Sequence[str] = (),
    ) -> MicroChallengePlan:
        eff_threshold = (
            int(retry_threshold)
            if retry_threshold is not None
            else self.config.micro_challenge_retry_threshold
        )
        return plan_micro_challenge(
            retry_count=retry_count,
            retry_threshold=eff_threshold,
            surprising_pass=surprising_pass,
            risky_edit=risky_edit,
            confidence_flip=confidence_flip,
            subject=subject,
            evidence=evidence,
            failure_summary=failure_summary,
            touched_files=touched_files,
        )

    def build_decision_challenge_batch(
        self,
        decision: str,
        *,
        evidence: str = "",
        context_summary: str = "",
        mode_pack: Optional[str] = None,
        custom_modes: Optional[Sequence[str]] = None,
        wave_size: int = DEFAULT_C8_WAVE_SIZE,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> DecisionChallengeBatch:
        eff_pack = mode_pack if mode_pack is not None else self.config.default_mode_pack
        return build_decision_challenge_batch(
            decision,
            evidence=evidence,
            context_summary=context_summary,
            mode_pack=eff_pack,
            custom_modes=custom_modes,
            wave_size=wave_size,
            metadata=metadata,
        )

    def _suggest_config_tuning(
        self,
        summary: SessionSummary,
        *,
        distractor_flip_count: int,
        config_store: Optional[RuntimeConfigStore],
    ) -> list[ConfigTuningSuggestion]:
        from kvlink.studio.config_registry import FIELD_BY_KEY, default_config_values

        cur_vals = config_store.values() if config_store is not None else default_config_values()
        suggestions: list[ConfigTuningSuggestion] = []

        def _add(key: str, proposed: Any, reason: str, severity: str = "warning") -> None:
            fld = FIELD_BY_KEY.get(key)
            if fld is None:
                return
            try:
                clean = fld.validate(proposed)
            except ValueError:
                return
            cur = cur_vals.get(key, fld.default)
            if clean == cur:
                return
            suggestions.append(
                ConfigTuningSuggestion(
                    key=key,
                    current_value=cur,
                    suggested_value=clean,
                    reason=reason,
                    severity=severity,
                )
            )

        if distractor_flip_count > 0:
            if not bool(cur_vals.get("router_confidence_gate_enabled", True)):
                _add(
                    "router_confidence_gate_enabled",
                    True,
                    f"{distractor_flip_count} distractor flip(s) observed with confidence gate disabled.",
                    severity="high",
                )
            cur_margin = float(cur_vals.get("router_confidence_min_margin", 1.35))
            fld_margin = FIELD_BY_KEY["router_confidence_min_margin"]
            bumped_margin = min(
                float(fld_margin.max_value or 10.0),
                round(cur_margin + min(0.50, 0.15 * distractor_flip_count), 3),
            )
            _add(
                "router_confidence_min_margin",
                bumped_margin,
                f"Tighten Sensor #2 margin gate after {distractor_flip_count} distractor flip/regression event(s).",
                severity="high",
            )
            cur_rare = int(cur_vals.get("router_confidence_min_rare_hits", 1))
            if cur_rare < 2:
                _add(
                    "router_confidence_min_rare_hits",
                    2,
                    "Require at least 2 rare-symbol IDF hits before mounting bricks after distractor flip.",
                    severity="warning",
                )

        if summary.cutoffs > 0:
            cur_max_tok = int(cur_vals.get("default_max_tokens", 262144))
            target_tok = 262144 if cur_max_tok < 262144 else min(1_048_576, cur_max_tok + 131072)
            _add(
                "default_max_tokens",
                target_tok,
                f"{summary.cutoffs} output ceiling cutoff(s) observed; widen output allowance (never below 64k floor).",
                severity="high",
            )

        cur_bash_timeout = int(cur_vals.get("bash_timeout_s", 120))
        slowest = max((float(c.get("duration_s", 0.0)) for c in summary.slow_commands), default=0.0)
        if slowest >= max(60.0, 0.75 * cur_bash_timeout):
            suggested_timeout = min(1800, int(max(cur_bash_timeout + 60, round(slowest * 1.5))))
            _add(
                "bash_timeout_s",
                suggested_timeout,
                f"Slow shell command ran for {slowest:.1f}s (near/above {cur_bash_timeout}s bash_timeout_s).",
                severity="warning",
            )

        if summary.rehearsal_incidents > 0:
            cur_lbm = str(cur_vals.get("loop_breaker_mode", "monitor"))
            if cur_lbm == "off":
                _add(
                    "loop_breaker_mode",
                    "monitor",
                    f"{summary.rehearsal_incidents} double-</think> rehearsal incident(s) detected; enable loop monitor.",
                    severity="warning",
                )
            elif cur_lbm == "monitor" and summary.rehearsal_incidents >= 2:
                _add(
                    "loop_breaker_mode",
                    "nudge",
                    f"{summary.rehearsal_incidents} repeated double-</think> rehearsal incidents detected; escalate loop breaker to nudge.",
                    severity="warning",
                )

        return suggestions

    def run_session_reflection(
        self,
        summary: SessionSummary | Mapping[str, Any],
        *,
        hippocampal_index: Optional[HippocampalIndex] = None,
        config_store: Optional[RuntimeConfigStore] = None,
        existing_lessons_md: Optional[str] = None,
        persist_lessons: bool = False,
        lessons_path: Optional[Path | str] = None,
        apply_index_updates: bool = True,
    ) -> SessionReflectionResult:
        """Trigger 2 — Run Sharp-Wave Ripple (SWR) session consolidation & 16-mode reflection.

        1. Updates `HippocampalIndex` Hebbian weights (strengthening useful bricks,
           demoting distractor bricks) and calls `mark_stale` on modified files.
        2. Produces a deduplicated `.kvbrain/lessons.md` Markdown delta (optionally persisted).
        3. Generates validated `RuntimeConfigStore` tuning suggestions.
        4. Builds a clean-KV 16-mode (or configured pack) C8 review batch for idle-GPU dispatch.
        """
        sess = SessionSummary.from_dict(summary)
        eff_index = hippocampal_index if hippocampal_index is not None else self._hippocampal_index
        eff_store = config_store if config_store is not None else self._config_store
        eff_lessons_path = Path(lessons_path) if lessons_path is not None else self._lessons_path
        cfg = self.config

        # 1. Hippocampal Hebbian strengthening/demotion + DNA methylation invalidation
        hebbian_updates: list[dict[str, Any]] = []
        methylation_updates: list[dict[str, Any]] = []
        explicit_distractors: set[str] = set()
        distractor_bricks: set[str] = set()
        useful_groups: list[list[str]] = []
        distractor_groups: list[list[str]] = []
        distractor_flip_count = 0

        useful_singletons: list[str] = []
        for tr in sess.mounted_brick_traces:
            if not tr.brick_id:
                continue
            group = list(dict.fromkeys([tr.brick_id, *tr.co_mounted_with]))
            if tr.caused_regression or tr.caused_flip or not tr.outcome_success:
                explicit_distractors.add(tr.brick_id)
                distractor_bricks.add(tr.brick_id)
                distractor_groups.append(group)
                if tr.caused_flip or tr.caused_regression:
                    distractor_flip_count += 1
            else:
                if len(group) >= 2:
                    useful_groups.append(group)
                else:
                    useful_singletons.append(tr.brick_id)

        if len(useful_singletons) >= 2:
            useful_groups.append(list(dict.fromkeys(useful_singletons)))
        elif len(useful_singletons) == 1:
            useful_groups.append(useful_singletons)

        for rd in sess.routing_decisions:
            if rd.distractor_flip:
                distractor_flip_count += 1
                if rd.brick_ids:
                    distractor_bricks.update(
                        b for b in rd.brick_ids if b in explicit_distractors or not explicit_distractors
                    )
                    distractor_groups.append(list(rd.brick_ids))
            elif rd.outcome_success is False and rd.brick_ids:
                distractor_bricks.update(
                    b for b in rd.brick_ids if b in explicit_distractors or not explicit_distractors
                )
                distractor_groups.append(list(rd.brick_ids))
            elif rd.outcome_success is True and rd.brick_ids:
                useful_groups.append(list(rd.brick_ids))

        # Deduplicate groups while preserving order
        seen_pos: set[tuple[str, ...]] = set()
        seen_neg: set[tuple[str, ...]] = set()
        if apply_index_updates and eff_index is not None:
            for grp in useful_groups:
                clean_grp = [b for b in grp if b not in explicit_distractors]
                key = tuple(sorted(set(clean_grp)))
                if not key or key in seen_pos:
                    continue
                seen_pos.add(key)
                hebbian_updates.append(eff_index.record_coactivation(clean_grp, outcome_success=True))

            for grp in distractor_groups:
                key = tuple(sorted(set(grp)))
                if not key or key in seen_neg:
                    continue
                seen_neg.add(key)
                hebbian_updates.append(eff_index.record_coactivation(grp, outcome_success=False))

            for fp in sess.modified_files:
                inv = eff_index.mark_stale(fp, reason=f"swr_reflection:{sess.session_id}")
                methylation_updates.append(inv.to_dict())

        # 2. Synthesize & deduplicate lessons for `.kvbrain/lessons.md`
        candidate_lessons: list[str] = []
        for ls in sess.lessons:
            clean_ls, _ = strip_writer_thinking(ls)
            if clean_ls:
                candidate_lessons.append(clean_ls)

        if distractor_bricks:
            sorted_dist = ", ".join(sorted(distractor_bricks))
            candidate_lessons.append(
                f"Demoted distractor brick(s) [{sorted_dist}] after {distractor_flip_count or len(distractor_bricks)} "
                "flip/regression trace(s); tighten Sensor #2 confidence gate before remounting."
            )

        failed_tests = [t for t in sess.test_outcomes if not t.passed]
        flaky_tests = [t for t in sess.test_outcomes if t.flaky]
        if failed_tests:
            names = ", ".join(t.name for t in failed_tests[:5])
            candidate_lessons.append(
                f"Unresolved test failure(s) in session {sess.session_id}: {names}."
            )
        if flaky_tests:
            names = ", ".join(t.name for t in flaky_tests[:5])
            candidate_lessons.append(
                f"Flaky test(s) observed ({names}); isolate order/warmth state before attributing signal."
            )
        if sess.cutoffs > 0:
            candidate_lessons.append(
                f"Hit {sess.cutoffs} output ceiling cutoff(s); verify 256k default allowance and context sizing."
            )
        for hold in sess.holds:
            clean_hold, _ = strip_writer_thinking(hold)
            if clean_hold:
                candidate_lessons.append(f"Hold recorded: {clean_hold}")
        for sc in sess.slow_commands:
            cmd = str(sc.get("command") or "").strip()
            dur = float(sc.get("duration_s", 0.0) or 0.0)
            if cmd and dur >= 60.0:
                candidate_lessons.append(f"Slow command ({dur:.1f}s): `{cmd}` — scope or cache before rerunning.")

        existing_text = existing_lessons_md
        if existing_text is None and eff_lessons_path is not None and eff_lessons_path.is_file():
            try:
                existing_text = eff_lessons_path.read_text(encoding="utf-8")
            except OSError:
                existing_text = ""

        known_keys = _extract_existing_lesson_keys(existing_text or "")
        added_lessons: list[str] = []
        skipped_dups: list[str] = []
        for item in candidate_lessons:
            norm_key = _normalize_lesson_key(item)
            if not norm_key:
                continue
            if norm_key in known_keys:
                skipped_dups.append(item)
                continue
            known_keys.add(norm_key)
            added_lessons.append(item)

        if added_lessons:
            ts_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
            delta_lines = [f"## Session `{sess.session_id}` ({ts_str})"]
            if sess.modified_files:
                delta_lines.append(f"- **Modified files:** {', '.join(f'`{shown_name(f)}`' for f in sess.modified_files)}")
            for item in added_lessons:
                delta_lines.append(f"- {item}")
            lessons_delta = "\n".join(delta_lines) + "\n"
        else:
            lessons_delta = ""

        persisted_path: Optional[str] = None
        if persist_lessons and eff_lessons_path is not None and lessons_delta:
            eff_lessons_path.parent.mkdir(parents=True, exist_ok=True)
            if eff_lessons_path.is_file():
                old = eff_lessons_path.read_bytes()
                prior = line_ends.plain(line_ends.text_of(old))
                sep = "" if (not prior or prior.endswith("\n\n")) else ("\n" if prior.endswith("\n") else "\n\n")
                eff_lessons_path.write_bytes(line_ends.as_before(old, prior + sep + lessons_delta))
            else:
                eff_lessons_path.write_text(
                    "# KVBrain Lessons Learned\n\n" + lessons_delta,
                    encoding="utf-8",
                )
            persisted_path = str(eff_lessons_path)

        # 3. RuntimeConfigStore tuning suggestions
        suggestions = self._suggest_config_tuning(
            sess,
            distractor_flip_count=distractor_flip_count,
            config_store=eff_store,
        )

        # 4. Clean-KV 16-mode (or requested pack) SWR review batch for idle-GPU C8 dispatch
        evidence_lines: list[str] = [
            f"Session ID: {sess.session_id}",
            f"Modified files ({len(sess.modified_files)}): {', '.join(map(shown_name, sess.modified_files)) or 'none'}",
            f"Tests: {sum(1 for t in sess.test_outcomes if t.passed)}/{len(sess.test_outcomes)} passed",
            f"Cutoffs: {sess.cutoffs} | Holds: {len(sess.holds)} | Distractor flips: {distractor_flip_count}",
        ]
        if sess.diffs:
            evidence_lines.append("Diffs:\n" + "\n".join(sess.diffs[:8]))
        if added_lessons:
            evidence_lines.append("Candidate lessons:\n" + "\n".join(f"- {ls}" for ls in added_lessons))

        eff_mode_pack = sess.mode_pack if sess.mode_pack in VALID_REFLECTION_MODE_PACKS else "16-full"
        swr_batch = build_decision_challenge_batch(
            sess.goal or f"End-of-session SWR consolidation for {sess.session_id}",
            evidence="\n".join(evidence_lines),
            mode_pack=eff_mode_pack,
            metadata={"session_id": sess.session_id, "trigger": "idle_swr_reflection"},
        )

        stats = {
            "modified_files_count": len(sess.modified_files),
            "tests_total": len(sess.test_outcomes),
            "tests_passed": sum(1 for t in sess.test_outcomes if t.passed),
            "tests_failed": len(failed_tests),
            "distractor_flip_count": distractor_flip_count,
            "cutoffs": sess.cutoffs,
            "hebbian_updates_count": len(hebbian_updates),
            "methylated_files_count": len(methylation_updates),
            "lessons_added_count": len(added_lessons),
            "lessons_duplicates_skipped": len(skipped_dups),
            "config_suggestions_count": len(suggestions),
        }

        result = SessionReflectionResult(
            session_id=sess.session_id,
            lessons_markdown_delta=lessons_delta,
            lessons_added=tuple(added_lessons),
            lessons_skipped_duplicates=tuple(skipped_dups),
            lessons_persisted_path=persisted_path,
            hebbian_updates=tuple(hebbian_updates),
            methylation_updates=tuple(methylation_updates),
            config_suggestions=tuple(suggestions),
            swr_review_batch=swr_batch,
            idle_swr_enabled=cfg.idle_swr_reflection_enabled,
            summary_stats=stats,
        )

        with self._lock:
            self._history.append({
                "session_id": sess.session_id,
                "timestamp": round(time.time(), 3),
                "stats": stats,
            })

        return result

    def recent_history(self, *, limit: int = 16) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)[-max(1, int(limit)) :]


# ---------------------------------------------------------------------------
# 75% Context "Wrap & Reflect" Soft-Trigger (`ContextCheckpointMonitor`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RehydrateCheckpointStep:
    """One ordered action inside the deliberate 25%-remaining rehydrate protocol."""

    step: int
    action_id: str
    title: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action_id": self.action_id,
            "title": self.title,
            "description": self.description,
        }


@dataclass(frozen=True)
class RehydrateCheckpointPlan:
    """Structured 4-step Wrap & Reflect plan keeping CoW `.kvb` bricks hot in VRAM."""

    urgency: str  # "recommended" | "urgent"
    thread_id: str
    mode_pack: str
    preserved_brick_ids: tuple[str, ...]
    steps: tuple[RehydrateCheckpointStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "urgency": self.urgency,
            "thread_id": self.thread_id,
            "mode_pack": self.mode_pack,
            "preserved_brick_ids": list(self.preserved_brick_ids),
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class ContextCheckpointStatus:
    """Current evaluation of the 75% Wrap & Reflect soft-trigger monitor."""

    status: str  # "ok" | "recommend_wrap_reflect" | "urgent_wrap_reflect"
    should_wrap_reflect: bool
    active_tokens: int
    n_ctx: int
    utilization_pct: float
    remaining_pct: float
    wrap_reflect_threshold_pct: float
    urgent_threshold_pct: float
    checkpoint_plan: Optional[RehydrateCheckpointPlan] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "should_wrap_reflect": self.should_wrap_reflect,
            "active_tokens": self.active_tokens,
            "n_ctx": self.n_ctx,
            "utilization_pct": round(self.utilization_pct, 6),
            "remaining_pct": round(self.remaining_pct, 6),
            "wrap_reflect_threshold_pct": self.wrap_reflect_threshold_pct,
            "urgent_threshold_pct": self.urgent_threshold_pct,
            "checkpoint_plan": self.checkpoint_plan.to_dict() if self.checkpoint_plan is not None else None,
        }


class ContextCheckpointMonitor:
    """75% Context 'Wrap & Reflect' Soft-Trigger (25%-remaining deliberate rehydrate protocol).

    Replaces lossy 95% auto-compaction by cleanly transitioning:
      `ok` -> `recommend_wrap_reflect` (>= `wrap_reflect_threshold_pct`, default 0.75)
           -> `urgent_wrap_reflect` (>= `urgent_threshold_pct`, default 0.88)
    """

    def __init__(
        self,
        *,
        wrap_reflect_threshold_pct: float = DEFAULT_WRAP_REFLECT_THRESHOLD_PCT,
        urgent_threshold_pct: float = DEFAULT_URGENT_WRAP_THRESHOLD_PCT,
        default_mode_pack: str = DEFAULT_REFLECTION_MODE_PACK,
    ) -> None:
        self._lock = threading.RLock()
        self._wrap_threshold: float = DEFAULT_WRAP_REFLECT_THRESHOLD_PCT
        self._urgent_threshold: float = DEFAULT_URGENT_WRAP_THRESHOLD_PCT
        self._default_mode_pack: str = DEFAULT_REFLECTION_MODE_PACK
        self._last_status: Optional[ContextCheckpointStatus] = None
        self.set_thresholds(
            wrap_reflect_threshold_pct=wrap_reflect_threshold_pct,
            urgent_threshold_pct=urgent_threshold_pct,
            default_mode_pack=default_mode_pack,
        )

    def set_thresholds(
        self,
        *,
        wrap_reflect_threshold_pct: Optional[float] = None,
        urgent_threshold_pct: Optional[float] = None,
        default_mode_pack: Optional[str] = None,
    ) -> None:
        with self._lock:
            if wrap_reflect_threshold_pct is not None:
                val = float(wrap_reflect_threshold_pct)
                if not (0.10 <= val <= 0.96):
                    raise ValueError(f"wrap_reflect_threshold_pct must be in [0.10, 0.96] (got {val})")
                self._wrap_threshold = val
            if urgent_threshold_pct is not None:
                uval = float(urgent_threshold_pct)
                if not (0.20 <= uval <= 0.99):
                    raise ValueError(f"urgent_threshold_pct must be in [0.20, 0.99] (got {uval})")
                self._urgent_threshold = max(uval, min(0.99, round(self._wrap_threshold + 0.05, 4)))
            else:
                self._urgent_threshold = max(
                    DEFAULT_URGENT_WRAP_THRESHOLD_PCT,
                    min(0.99, round(self._wrap_threshold + 0.08, 4)),
                )
            if default_mode_pack is not None and default_mode_pack in VALID_REFLECTION_MODE_PACKS:
                self._default_mode_pack = str(default_mode_pack)

    def set_config(self, config: ReflectionConfig) -> None:
        self.set_thresholds(
            wrap_reflect_threshold_pct=config.wrap_reflect_threshold_pct,
            urgent_threshold_pct=config.urgent_wrap_threshold_pct,
            default_mode_pack=config.default_mode_pack,
        )

    def evaluate(
        self,
        active_tokens: int,
        n_ctx: int,
        *,
        mounted_brick_ids: Sequence[str] = (),
        thread_id: str = "thr_main",
        mode_pack: Optional[str] = None,
    ) -> ContextCheckpointStatus:
        eff_active = max(0, int(active_tokens))
        eff_n_ctx = max(1, int(n_ctx))
        util = eff_active / float(eff_n_ctx)
        remaining = max(0.0, 1.0 - util)

        with self._lock:
            soft = self._wrap_threshold
            urgent = self._urgent_threshold
            eff_pack = (
                str(mode_pack)
                if mode_pack in VALID_REFLECTION_MODE_PACKS
                else self._default_mode_pack
            )

            plan: Optional[RehydrateCheckpointPlan] = None
            if util >= urgent:
                status = "urgent_wrap_reflect"
                urgency = "urgent"
            elif util >= soft:
                status = "recommend_wrap_reflect"
                urgency = "recommended"
            else:
                status = "ok"
                urgency = ""

            if urgency:
                bricks = tuple(dict.fromkeys(str(b).strip() for b in mounted_brick_ids if str(b or "").strip()))
                steps = (
                    RehydrateCheckpointStep(
                        step=1,
                        action_id="dump_l3_concept_map",
                        title="Dump L3 Concept Map",
                        description=(
                            "Serialize current architectural invariants, verified file facts, "
                            "and open hypotheses into the L3 Concept Map / Evidence Packet."
                        ),
                    ),
                    RehydrateCheckpointStep(
                        step=2,
                        action_id="append_lessons_learned",
                        title="Append Lessons Learned",
                        description=(
                            "Append deduplicated operational & debugging lessons to `.kvbrain/lessons.md`."
                        ),
                    ),
                    RehydrateCheckpointStep(
                        step=3,
                        action_id="run_reflection_challenge",
                        title=f"Run {eff_pack} Clean-KV Reflection",
                        description=(
                            f"Dispatch clean-KV `{eff_pack}` reflection challenge batch on key session "
                            "decisions before clearing linear turns."
                        ),
                    ),
                    RehydrateCheckpointStep(
                        step=4,
                        action_id="clear_conversation_keep_bricks",
                        title="Clear Conversation & Keep Hot CoW Bricks",
                        description=(
                            f"Reset linear conversation transcript on thread `{thread_id}` while keeping "
                            f"{len(bricks)} CoW `.kvb` brick(s) hot in VRAM for zero-reprefill rehydration."
                        ),
                    ),
                )
                plan = RehydrateCheckpointPlan(
                    urgency=urgency,
                    thread_id=str(thread_id or "thr_main"),
                    mode_pack=eff_pack,
                    preserved_brick_ids=bricks,
                    steps=steps,
                )

            result = ContextCheckpointStatus(
                status=status,
                should_wrap_reflect=(status != "ok"),
                active_tokens=eff_active,
                n_ctx=eff_n_ctx,
                utilization_pct=util,
                remaining_pct=remaining,
                wrap_reflect_threshold_pct=soft,
                urgent_threshold_pct=urgent,
                checkpoint_plan=plan,
            )
            self._last_status = result
            return result

    def last_status(self) -> Optional[ContextCheckpointStatus]:
        with self._lock:
            return self._last_status


# ---------------------------------------------------------------------------
# Sensor #6 — Envelope & Rehearsal Drift Monitor (`EnvelopeDriftMonitor`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvelopeSample:
    """Per-run output envelope & reasoning rehearsal telemetry sample."""

    run_id: str
    think_close_count: int = 1
    patch_parse_attempted: bool = False
    patch_parse_failed: bool = False
    bare_path_fallback: bool = False
    think_tokens: int = 0
    visible_tokens: int = 0
    ceiling_cutoff: bool = False
    timestamp: float = field(default_factory=time.time)

    @property
    def has_rehearsal(self) -> bool:
        return self.think_close_count > 1

    @property
    def think_visible_ratio(self) -> float:
        return self.think_tokens / float(max(1, self.visible_tokens))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "think_close_count": self.think_close_count,
            "has_rehearsal": self.has_rehearsal,
            "patch_parse_attempted": self.patch_parse_attempted,
            "patch_parse_failed": self.patch_parse_failed,
            "bare_path_fallback": self.bare_path_fallback,
            "think_tokens": self.think_tokens,
            "visible_tokens": self.visible_tokens,
            "think_visible_ratio": round(self.think_visible_ratio, 4),
            "ceiling_cutoff": self.ceiling_cutoff,
            "timestamp": round(self.timestamp, 3),
        }


@dataclass(frozen=True)
class DriftAlert:
    """Structured Sensor #6 alert emitted when a rolling envelope/rehearsal threshold breaches."""

    code: str
    severity: str  # "warning" | "critical"
    metric: str
    value: float
    threshold: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "metric": self.metric,
            "value": round(self.value, 6),
            "threshold": round(self.threshold, 6),
            "message": self.message,
        }


class EnvelopeDriftMonitor:
    """Sensor #6 — Tracks per-run rolling envelope & rehearsal drift metrics and alerts.

    Monitors:
      (a) Double-`</think>` rehearsal rate (`think_close_count > 1`)
      (b) `<patch>` vs bare-path parse failure rate
      (c) `think_tokens / visible_tokens` ratio + ceiling cutoffs (`closed_think == False`)
    """

    def __init__(
        self,
        *,
        window_size: int = 64,
        rehearsal_rate_threshold: float = DEFAULT_DRIFT_ALERT_REHEARSAL_RATE,
        parse_failure_rate_threshold: float = DEFAULT_DRIFT_ALERT_PARSE_FAILURE_RATE,
        think_visible_ratio_threshold: float = DEFAULT_DRIFT_ALERT_THINK_RATIO,
    ) -> None:
        self._lock = threading.RLock()
        self._window_size = max(4, int(window_size))
        self._samples: deque[EnvelopeSample] = deque(maxlen=self._window_size)
        self._total_runs: int = 0
        self._rehearsal_rate_threshold: float = float(rehearsal_rate_threshold)
        self._parse_failure_rate_threshold: float = float(parse_failure_rate_threshold)
        self._think_visible_ratio_threshold: float = float(think_visible_ratio_threshold)

    def set_thresholds(
        self,
        *,
        rehearsal_rate_threshold: Optional[float] = None,
        parse_failure_rate_threshold: Optional[float] = None,
        think_visible_ratio_threshold: Optional[float] = None,
    ) -> None:
        with self._lock:
            if rehearsal_rate_threshold is not None:
                self._rehearsal_rate_threshold = max(0.001, min(1.0, float(rehearsal_rate_threshold)))
            if parse_failure_rate_threshold is not None:
                self._parse_failure_rate_threshold = max(0.001, min(1.0, float(parse_failure_rate_threshold)))
            if think_visible_ratio_threshold is not None:
                self._think_visible_ratio_threshold = max(1.0, float(think_visible_ratio_threshold))

    def set_config(self, config: ReflectionConfig) -> None:
        self.set_thresholds(
            rehearsal_rate_threshold=config.drift_alert_rehearsal_rate,
            parse_failure_rate_threshold=config.drift_alert_parse_failure_rate,
            think_visible_ratio_threshold=config.drift_alert_think_ratio,
        )

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._total_runs = 0

    def record_sample(
        self,
        *,
        run_id: Optional[str] = None,
        think_close_count: int = 1,
        patch_parse_attempted: bool = False,
        patch_parse_failed: bool = False,
        bare_path_fallback: bool = False,
        think_tokens: int = 0,
        visible_tokens: int = 0,
        ceiling_cutoff: bool = False,
    ) -> EnvelopeSample:
        with self._lock:
            self._total_runs += 1
            eff_id = str(run_id or f"run_{self._total_runs}")
            sample = EnvelopeSample(
                run_id=eff_id,
                think_close_count=max(0, int(think_close_count)),
                patch_parse_attempted=bool(patch_parse_attempted or patch_parse_failed or bare_path_fallback),
                patch_parse_failed=bool(patch_parse_failed),
                bare_path_fallback=bool(bare_path_fallback),
                think_tokens=max(0, int(think_tokens)),
                visible_tokens=max(0, int(visible_tokens)),
                ceiling_cutoff=bool(ceiling_cutoff),
                timestamp=time.time(),
            )
            self._samples.append(sample)
            return sample

    def record_response(
        self,
        raw_text: str,
        *,
        run_id: Optional[str] = None,
        expect_patch_envelope: bool = False,
        think_tokens: Optional[int] = None,
        visible_tokens: Optional[int] = None,
        ceiling_cutoff: Optional[bool] = None,
    ) -> EnvelopeSample:
        """Inspect a raw thinking-model completion and record its Sensor #6 telemetry sample."""
        raw = str(raw_text or "")
        close_matches = list(_THINK_CLOSE_RE.finditer(raw))
        think_close_count = len(close_matches)
        has_open_think = bool(_THINK_OPEN_RE.search(raw))

        # Infer ceiling cutoff if <think> was opened (or implied) and never closed
        inferred_cutoff = False
        if ceiling_cutoff is not None:
            inferred_cutoff = bool(ceiling_cutoff)
        elif has_open_think and think_close_count == 0:
            inferred_cutoff = True

        visible_text, _ = strip_writer_thinking(raw)
        if think_tokens is None:
            if close_matches:
                think_part = raw[: close_matches[-1].start()]
            elif inferred_cutoff:
                think_part = raw
            else:
                think_part = ""
            eff_think_tokens = max(0, len(think_part) // 4) if think_part else 0
        else:
            eff_think_tokens = max(0, int(think_tokens))

        if visible_tokens is None:
            eff_visible_tokens = max(0, len(visible_text) // 4) if visible_text else 0
        else:
            eff_visible_tokens = max(0, int(visible_tokens))

        has_patch_block = bool(_PATCH_TAG_RE.search(visible_text))
        has_unclosed_patch = bool(_PATCH_OPEN_RE.search(visible_text)) and not has_patch_block
        has_bare_path = bool(_BARE_PATH_RE.search(visible_text)) and not has_patch_block
        patch_attempted = bool(expect_patch_envelope or has_patch_block or has_unclosed_patch or has_bare_path)
        patch_failed = bool(
            has_unclosed_patch or (expect_patch_envelope and not has_patch_block)
        )

        return self.record_sample(
            run_id=run_id,
            think_close_count=think_close_count,
            patch_parse_attempted=patch_attempted,
            patch_parse_failed=patch_failed,
            bare_path_fallback=has_bare_path,
            think_tokens=eff_think_tokens,
            visible_tokens=eff_visible_tokens,
            ceiling_cutoff=inferred_cutoff,
        )

    def evaluate_alerts(self) -> list[DriftAlert]:
        snap = self.snapshot(include_samples=False)
        return [
            DriftAlert(
                code=a["code"],
                severity=a["severity"],
                metric=a["metric"],
                value=float(a["value"]),
                threshold=float(a["threshold"]),
                message=a["message"],
            )
            for a in snap["alerts"]
        ]

    def snapshot(self, *, include_samples: bool = True, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            n = len(samples)
            rehearsal_count = sum(1 for s in samples if s.has_rehearsal)
            rehearsal_rate = (rehearsal_count / float(n)) if n else 0.0

            parse_attempts = sum(1 for s in samples if s.patch_parse_attempted)
            parse_fail_count = sum(1 for s in samples if s.patch_parse_failed)
            bare_fallback_count = sum(1 for s in samples if s.bare_path_fallback)
            parse_fail_rate = (parse_fail_count / float(parse_attempts)) if parse_attempts else 0.0

            ratios = [s.think_visible_ratio for s in samples if s.think_tokens > 0 or s.visible_tokens > 0]
            mean_ratio = (sum(ratios) / float(len(ratios))) if ratios else 0.0
            max_ratio = max(ratios) if ratios else 0.0

            cutoff_count = sum(1 for s in samples if s.ceiling_cutoff)
            cutoff_rate = (cutoff_count / float(n)) if n else 0.0

            alerts: list[DriftAlert] = []
            if n > 0 and rehearsal_rate >= self._rehearsal_rate_threshold:
                sev = "critical" if rehearsal_rate >= min(1.0, self._rehearsal_rate_threshold * 2.5) else "warning"
                alerts.append(
                    DriftAlert(
                        code="rehearsal_drift",
                        severity=sev,
                        metric="rehearsal_rate",
                        value=rehearsal_rate,
                        threshold=self._rehearsal_rate_threshold,
                        message=(
                            f"Double-</think> rehearsal rate {rehearsal_rate:.1%} ({rehearsal_count}/{n}) "
                            f"exceeded threshold {self._rehearsal_rate_threshold:.1%}."
                        ),
                    )
                )

            if parse_attempts > 0 and parse_fail_rate >= self._parse_failure_rate_threshold:
                sev = "critical" if parse_fail_rate >= min(1.0, self._parse_failure_rate_threshold * 2.0) else "warning"
                alerts.append(
                    DriftAlert(
                        code="envelope_parse_drift",
                        severity=sev,
                        metric="parse_failure_rate",
                        value=parse_fail_rate,
                        threshold=self._parse_failure_rate_threshold,
                        message=(
                            f"<patch> vs bare-path parse failure rate {parse_fail_rate:.1%} "
                            f"({parse_fail_count}/{parse_attempts}, bare fallbacks={bare_fallback_count}) "
                            f"exceeded threshold {self._parse_failure_rate_threshold:.1%}."
                        ),
                    )
                )

            if ratios and mean_ratio >= self._think_visible_ratio_threshold:
                alerts.append(
                    DriftAlert(
                        code="think_ratio_drift",
                        severity="warning",
                        metric="mean_think_visible_ratio",
                        value=mean_ratio,
                        threshold=self._think_visible_ratio_threshold,
                        message=(
                            f"Mean think/visible token ratio {mean_ratio:.2f}x (max {max_ratio:.2f}x) "
                            f"exceeded threshold {self._think_visible_ratio_threshold:.1f}x."
                        ),
                    )
                )

            if cutoff_count > 0:
                sev = "critical" if cutoff_rate >= 0.10 else "warning"
                alerts.append(
                    DriftAlert(
                        code="ceiling_cutoff_drift",
                        severity=sev,
                        metric="cutoff_rate",
                        value=cutoff_rate,
                        threshold=0.0,
                        message=(
                            f"Detected {cutoff_count} ceiling cutoff(s) ({cutoff_rate:.1%} of window); "
                            "verify 256k output allowance and context sizing."
                        ),
                    )
                )

            out: dict[str, Any] = {
                "total_runs": self._total_runs,
                "window_runs": n,
                "window_size": self._window_size,
                "rehearsal_count": rehearsal_count,
                "rehearsal_rate": round(rehearsal_rate, 6),
                "parse_attempts": parse_attempts,
                "parse_failure_count": parse_fail_count,
                "parse_failure_rate": round(parse_fail_rate, 6),
                "bare_path_fallback_count": bare_fallback_count,
                "mean_think_visible_ratio": round(mean_ratio, 4),
                "max_think_visible_ratio": round(max_ratio, 4),
                "cutoff_count": cutoff_count,
                "cutoff_rate": round(cutoff_rate, 6),
                "thresholds": {
                    "rehearsal_rate": self._rehearsal_rate_threshold,
                    "parse_failure_rate": self._parse_failure_rate_threshold,
                    "think_visible_ratio": self._think_visible_ratio_threshold,
                },
                "alert_count": len(alerts),
                "alerts": [a.to_dict() for a in alerts],
            }
            if include_samples:
                out["recent_samples"] = [s.to_dict() for s in samples[-max(1, int(limit)) :]]
            return out


__all__ = [
    "BrickTrace",
    "CANONICAL_MODE_IDS",
    "ChallengePrompt",
    "ChallengeWave",
    "ConfigTuningSuggestion",
    "ContextCheckpointMonitor",
    "ContextCheckpointStatus",
    "DEFAULT_C8_WAVE_SIZE",
    "DEFAULT_DRIFT_ALERT_PARSE_FAILURE_RATE",
    "DEFAULT_DRIFT_ALERT_REHEARSAL_RATE",
    "DEFAULT_DRIFT_ALERT_THINK_RATIO",
    "DEFAULT_IDLE_SWR_REFLECTION_ENABLED",
    "DEFAULT_MICRO_CHALLENGE_RETRY_THRESHOLD",
    "DEFAULT_REFLECTION_MODE_PACK",
    "DEFAULT_URGENT_WRAP_THRESHOLD_PCT",
    "DEFAULT_WRAP_REFLECT_THRESHOLD_PCT",
    "DecisionChallengeBatch",
    "DriftAlert",
    "EnvelopeDriftMonitor",
    "EnvelopeSample",
    "MICRO_CHALLENGE_RETRY_MODES",
    "MICRO_CHALLENGE_SURPRISE_MODES",
    "MODE_PACK_16_FULL",
    "MODE_PACK_4_CORE",
    "MicroChallengePlan",
    "REFLECTION_MODES",
    "REFLECTION_MODE_BY_ID",
    "ReflectionConfig",
    "ReflectionModeSpec",
    "RehydrateCheckpointPlan",
    "RehydrateCheckpointStep",
    "RoutingTrace",
    "SessionReflectionEngine",
    "SessionReflectionResult",
    "SessionSummary",
    "TestOutcome",
    "VALID_REFLECTION_MODE_PACKS",
    "build_decision_challenge_batch",
    "contains_writer_thinking",
    "get_reflection_mode",
    "list_reflection_modes",
    "plan_micro_challenge",
    "strip_writer_thinking",
]

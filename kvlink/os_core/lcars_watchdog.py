"""LCARS Anomaly Watchdog & Defcon Alert Level Monitor (`GREEN` | `YELLOW` | `RED`).

Strictly read-only telemetry monitor (pure Python stdlib, zero external dependencies).

Standing-Order Compliance:
  - ZERO invented GPU temperature cutoffs, sleeps, throttles, or aborts.
    Any GPU readings (`gpu_telemetry`) are recorded passively as telemetry only
    and are NEVER compared against a threshold or used to alter alert levels.
  - Detects 5 real operational anomalies:
      (a) Cognitive Friction Spiral (`> 3x` session baseline or `> 12,000` tok on routine tool turns)
      (b) Tool-Loop Stagnation (`>= 4` consecutive identical `(tool_name, target)` calls)
      (c) Silent Prefix-Miss / Cache Drop (`cache_read_tokens == 0` on turn `>= 2` with unchanged T0 hash)
      (d) Host RAM / KV-Page Leak Drift (`MemAvailable` YELLOW below 18/14 and RED below 14.5/14 of the
          RAM floor of this computer, see `kvlink.host_memory`: 18 and 14.5 GiB at most;
          or `resident_kv_pages > 0` when session expects idle-evicted)
      (e) Audit-Hold / Format-Loop Sentinel (`>= 2` consecutive unclosed-`<think>` / `marker_count_2` holds)
"""
from __future__ import annotations

import hashlib
import json
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink import host_memory
from kvlink.shown_name import shown_name

ALERT_GREEN: str = "GREEN"
ALERT_YELLOW: str = "YELLOW"
ALERT_RED: str = "RED"

_SEVERITY_RANK: dict[str, int] = {
    ALERT_GREEN: 0,
    ALERT_YELLOW: 1,
    ALERT_RED: 2,
}

FRICTION_SPIKE_MULTIPLIER: float = 3.0
FRICTION_TOOL_TURN_CEILING: int = 12_000
FRICTION_MIN_BASELINE_TOKENS: int = 50
FRICTION_DPP_TRIGGER_RATIO: float = 1.5
FRICTION_STEP_DOWN_K_RATIO: float = 2.5
FRICTION_HIGH_TOKEN_FLOOR: float = 8_000.0
FRICTION_LOW_COHERENCE_THRESHOLD: float = 0.22
VALID_FRICTION_ACTIONS: tuple[str, ...] = ("ok", "trigger_dpp_gated", "step_down_k")
TOOL_LOOP_THRESHOLD: int = 4
AUDIT_HOLD_CONSECUTIVE_THRESHOLD: int = 2


def read_host_mem_available_gib(proc_meminfo_path: Optional[str] = None) -> Optional[float]:
    """Read Linux `/proc/meminfo` `MemAvailable` in GiB (read-only, returns None if unavailable)."""
    try:
        with open(proc_meminfo_path or host_memory.MEMINFO_PATH, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kib = float(parts[1])
                        return round(kib / (1024.0 * 1024.0), 3)
    except OSError:
        return None
    except ValueError:
        return None
    return None


def _canonical_tool_target(tool_input: Mapping[str, Any]) -> str:
    if not isinstance(tool_input, Mapping) or not tool_input:
        return "(empty)"
    for key in ("path", "file_path", "command", "target", "query"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:200]
    raw = json.dumps(dict(tool_input), sort_keys=True, ensure_ascii=False, default=str)
    return "args:" + hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:12]


@dataclass(frozen=True)
class WatchdogAlert:
    """Single actionable anomaly detected by `LCARSWatchdog`."""

    code: str
    severity: str
    message: str
    recommendation: str
    metrics: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=lambda: round(time.time(), 3))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "recommendation": self.recommendation,
            "metrics": dict(self.metrics),
            "ts": self.ts,
        }


@dataclass(frozen=True)
class CognitiveFrictionReport:
    """Structured Cognitive Friction Telemetry report & recommended mitigation."""

    mean_gen_tokens: float
    tokens_per_correct_or_passed_step: Optional[float]
    friction_ratio_vs_baseline: float
    recommended_action: str  # "ok" | "trigger_dpp_gated" | "step_down_k"
    total_steps: int = 0
    passed_steps: int = 0
    total_gen_tokens: int = 0
    baseline_gen_tokens: Optional[float] = None
    reason: str = "within_nominal_budget"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_gen_tokens": round(self.mean_gen_tokens, 2),
            "tokens_per_correct_or_passed_step": (
                round(self.tokens_per_correct_or_passed_step, 2)
                if self.tokens_per_correct_or_passed_step is not None
                else None
            ),
            "friction_ratio_vs_baseline": round(self.friction_ratio_vs_baseline, 3),
            "recommended_action": self.recommended_action,
            "total_steps": self.total_steps,
            "passed_steps": self.passed_steps,
            "total_gen_tokens": self.total_gen_tokens,
            "baseline_gen_tokens": (
                round(self.baseline_gen_tokens, 2) if self.baseline_gen_tokens is not None else None
            ),
            "reason": self.reason,
        }


def compute_cognitive_friction(
    gen_tokens: Sequence[int | float],
    *,
    passed_steps: Optional[int] = None,
    step_outcomes: Optional[Sequence[bool]] = None,
    baseline_gen_tokens: Optional[float] = None,
    dpp_trigger_ratio: float = FRICTION_DPP_TRIGGER_RATIO,
    step_down_k_ratio: float = FRICTION_STEP_DOWN_K_RATIO,
    high_token_floor: float = FRICTION_HIGH_TOKEN_FLOOR,
    current_k: Optional[int] = None,
    inter_brick_coherence: Optional[float] = None,
    low_coherence_threshold: float = FRICTION_LOW_COHERENCE_THRESHOLD,
) -> CognitiveFrictionReport:
    """Compute Cognitive Friction Telemetry and recommend `"ok"`, `"trigger_dpp_gated"`, or `"step_down_k"`.

    Tracks:
      - `mean_gen_tokens`: mean generated/thinking tokens across observed steps,
      - `tokens_per_correct_or_passed_step`: total generated tokens divided by correct/passed steps,
      - `friction_ratio_vs_baseline`: `mean_gen_tokens / baseline_gen_tokens` (1.0 when no baseline),
      - `recommended_action`:
          * `"step_down_k"` on severe spiral (`ratio >= step_down_k_ratio`), persistent zero-pass high
            token burn, or low inter-brick coherence (`< 0.22`) at `K >= 8`,
          * `"trigger_dpp_gated"` on moderate friction spike (`ratio >= dpp_trigger_ratio`), elevated
            per-step burn (`>= high_token_floor`), or inflated `tokens_per_correct_or_passed_step`,
          * `"ok"` otherwise.
    """
    vals = [max(0.0, float(v)) for v in gen_tokens]
    total_steps = len(vals)
    total_toks = int(round(sum(vals)))
    mean_gen = (sum(vals) / float(total_steps)) if total_steps > 0 else 0.0

    if passed_steps is not None:
        eff_passed = max(0, int(passed_steps))
    elif step_outcomes is not None:
        eff_passed = sum(1 for ok in step_outcomes if bool(ok))
    else:
        eff_passed = total_steps

    toks_per_passed: Optional[float] = (
        round(sum(vals) / float(eff_passed), 2) if eff_passed > 0 else None
    )

    eff_baseline: Optional[float] = None
    if baseline_gen_tokens is not None and float(baseline_gen_tokens) > 0.0:
        eff_baseline = float(baseline_gen_tokens)
    elif len(vals) >= 3:
        prior_pos = [v for v in vals[:-1] if v > 0.0]
        if len(prior_pos) >= 2:
            med = float(statistics.median(prior_pos))
            if med >= FRICTION_MIN_BASELINE_TOKENS:
                eff_baseline = med

    if eff_baseline is not None and eff_baseline > 0.0:
        ratio = round(mean_gen / eff_baseline, 3)
    else:
        ratio = 1.0

    action = "ok"
    reason = "within_nominal_budget"

    if (
        current_k is not None
        and int(current_k) >= 8
        and inter_brick_coherence is not None
        and float(inter_brick_coherence) < float(low_coherence_threshold)
    ):
        action = "step_down_k"
        reason = "low_inter_brick_coherence_at_k8"
    elif eff_baseline is not None and mean_gen >= FRICTION_MIN_BASELINE_TOKENS and ratio >= float(step_down_k_ratio):
        action = "step_down_k"
        reason = "severe_friction_ratio_spike"
    elif eff_passed == 0 and total_steps >= 2 and mean_gen >= float(high_token_floor):
        action = "step_down_k"
        reason = "zero_passed_steps_high_token_burn"
    elif eff_baseline is not None and mean_gen >= FRICTION_MIN_BASELINE_TOKENS and ratio >= float(dpp_trigger_ratio):
        action = "trigger_dpp_gated"
        reason = "elevated_friction_ratio_vs_baseline"
    elif (
        toks_per_passed is not None
        and eff_baseline is not None
        and eff_baseline >= FRICTION_MIN_BASELINE_TOKENS
        and toks_per_passed >= float(step_down_k_ratio) * eff_baseline
    ):
        action = "trigger_dpp_gated"
        reason = "elevated_tokens_per_passed_step"
    elif total_steps > 0 and mean_gen >= float(high_token_floor):
        action = "trigger_dpp_gated"
        reason = "high_absolute_mean_gen_tokens"

    return CognitiveFrictionReport(
        mean_gen_tokens=round(mean_gen, 2),
        tokens_per_correct_or_passed_step=toks_per_passed,
        friction_ratio_vs_baseline=ratio,
        recommended_action=action,
        total_steps=total_steps,
        passed_steps=eff_passed,
        total_gen_tokens=total_toks,
        baseline_gen_tokens=round(eff_baseline, 2) if eff_baseline is not None else None,
        reason=reason,
    )


@dataclass
class TurnTelemetry:
    """Rolling per-turn token, prefix-cache, and format-audit record."""

    turn_index: int
    think_tokens: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    cache_read_tokens: int = 0
    t0_prefix_sha256: str = ""
    unclosed_think: bool = False
    marker_count_2: bool = False
    is_tool_turn: bool = False
    step_passed: Optional[bool] = None
    ts: float = field(default_factory=lambda: round(time.time(), 3))

    @property
    def effective_reasoning_tokens(self) -> int:
        return max(0, int(self.think_tokens), int(self.completion_tokens))

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "think_tokens": self.think_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "t0_prefix_sha256": self.t0_prefix_sha256,
            "unclosed_think": self.unclosed_think,
            "marker_count_2": self.marker_count_2,
            "is_tool_turn": self.is_tool_turn,
            "step_passed": self.step_passed,
            "ts": self.ts,
        }


@dataclass
class WatchdogSnapshot:
    """Point-in-time LCARS Defcon state + active alerts + passive telemetry."""

    alert_level: str
    alerts: list[WatchdogAlert]
    metrics: dict[str, Any]
    gpu_telemetry: dict[str, Any]
    ts: float = field(default_factory=lambda: round(time.time(), 3))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_level": self.alert_level,
            "alerts": [a.to_dict() for a in self.alerts],
            "alert_codes": [a.code for a in self.alerts],
            "metrics": dict(self.metrics),
            "gpu_telemetry": dict(self.gpu_telemetry),
            "ts": self.ts,
        }


class LCARSWatchdog:
    """Thread-safe LCARS Anomaly Watchdog & Defcon Alert Level evaluator."""

    def __init__(
        self,
        *,
        meminfo_reader: Optional[Callable[[], Optional[float]]] = None,
        window_size: int = 32,
        friction_multiplier: float = FRICTION_SPIKE_MULTIPLIER,
        friction_tool_ceiling: int = FRICTION_TOOL_TURN_CEILING,
        tool_loop_threshold: int = TOOL_LOOP_THRESHOLD,
        ram_yellow_gib: Optional[float] = None,
        ram_red_gib: Optional[float] = None,
        audit_hold_threshold: int = AUDIT_HOLD_CONSECUTIVE_THRESHOLD,
    ) -> None:
        self._lock = threading.RLock()
        self._meminfo_reader: Callable[[], Optional[float]] = (
            meminfo_reader if meminfo_reader is not None else read_host_mem_available_gib
        )
        self._window_size = max(4, int(window_size))
        self._friction_multiplier = max(1.1, float(friction_multiplier))
        self._friction_tool_ceiling = max(100, int(friction_tool_ceiling))
        self._tool_loop_threshold = max(2, int(tool_loop_threshold))
        self._ram_floor_gib = host_memory.ram_floor_gib()
        self._ram_yellow_gib = float(
            host_memory.ram_yellow_gib(self._ram_floor_gib) if ram_yellow_gib is None else ram_yellow_gib
        )
        self._ram_red_gib = float(
            host_memory.ram_red_gib(self._ram_floor_gib) if ram_red_gib is None else ram_red_gib
        )
        self._audit_hold_threshold = max(1, int(audit_hold_threshold))

        self._turns: deque[TurnTelemetry] = deque(maxlen=self._window_size)
        self._turn_counter: int = 0
        self._pending_t0_sha: str = ""
        self._pending_is_tool_turn: bool = False

        self._last_tool_sig: Optional[tuple[str, str]] = None
        self._consecutive_tool_repeats: int = 0
        self._recent_tools: deque[dict[str, Any]] = deque(maxlen=32)

        self._consecutive_audit_holds: int = 0
        self._resident_kv_pages: int = 0
        self._expect_idle_evicted: bool = False

        # Strictly passive GPU telemetry storage (NEVER triggers alerts or cutoffs!)
        self._gpu_telemetry: dict[str, Any] = {}
        self._alert_history: deque[dict[str, Any]] = deque(maxlen=64)

    # ------------------------------------------------------------------
    # Event Ingestion Hooks
    # ------------------------------------------------------------------

    def record_prepare_turn(
        self,
        t0_prefix_sha256: str = "",
        *,
        is_tool_turn: bool = False,
    ) -> None:
        with self._lock:
            if t0_prefix_sha256:
                self._pending_t0_sha = str(t0_prefix_sha256)
            self._pending_is_tool_turn = bool(is_tool_turn)

    def record_tool_call(
        self,
        tool_name: str,
        tool_input: Optional[Mapping[str, Any]] = None,
    ) -> WatchdogSnapshot:
        with self._lock:
            name = str(tool_name or "").strip().lower()
            target = _canonical_tool_target(tool_input or {})
            sig = (name, target)
            if sig == self._last_tool_sig:
                self._consecutive_tool_repeats += 1
            else:
                self._last_tool_sig = sig
                self._consecutive_tool_repeats = 1
            self._pending_is_tool_turn = True
            self._recent_tools.append({
                "tool": name,
                "target": target,
                "streak": self._consecutive_tool_repeats,
                "ts": round(time.time(), 3),
            })
            return self.evaluate()

    def record_tool_result(
        self,
        tool_name: str,
        tool_input: Optional[Mapping[str, Any]] = None,
        *,
        is_error: bool = False,
    ) -> None:
        with self._lock:
            self._recent_tools.append({
                "tool": str(tool_name or "").strip().lower(),
                "target": _canonical_tool_target(tool_input or {}),
                "phase": "after",
                "is_error": bool(is_error),
                "ts": round(time.time(), 3),
            })

    def record_completion(
        self,
        *,
        think_tokens: int = 0,
        completion_tokens: int = 0,
        prompt_tokens: int = 0,
        cache_read_tokens: int = 0,
        t0_prefix_sha256: Optional[str] = None,
        unclosed_think: bool = False,
        marker_count_2: bool = False,
        is_tool_turn: Optional[bool] = None,
        step_passed: Optional[bool] = None,
        gpu_telemetry: Optional[Mapping[str, Any]] = None,
    ) -> WatchdogSnapshot:
        with self._lock:
            self._turn_counter += 1
            eff_t0 = str(t0_prefix_sha256) if t0_prefix_sha256 is not None else self._pending_t0_sha
            eff_is_tool = self._pending_is_tool_turn if is_tool_turn is None else bool(is_tool_turn)
            rec = TurnTelemetry(
                turn_index=self._turn_counter,
                think_tokens=max(0, int(think_tokens or 0)),
                completion_tokens=max(0, int(completion_tokens or 0)),
                prompt_tokens=max(0, int(prompt_tokens or 0)),
                cache_read_tokens=max(0, int(cache_read_tokens or 0)),
                t0_prefix_sha256=eff_t0,
                unclosed_think=bool(unclosed_think),
                marker_count_2=bool(marker_count_2),
                is_tool_turn=eff_is_tool,
                step_passed=(None if step_passed is None else bool(step_passed)),
            )
            self._turns.append(rec)
            self._pending_is_tool_turn = False

            if rec.unclosed_think or rec.marker_count_2:
                self._consecutive_audit_holds += 1
            else:
                self._consecutive_audit_holds = 0

            if gpu_telemetry:
                self._record_gpu_telemetry_locked(gpu_telemetry)
            return self.evaluate()

    def update_kv_page_state(
        self,
        *,
        resident_kv_pages: int,
        expect_idle_evicted: bool = False,
    ) -> WatchdogSnapshot:
        with self._lock:
            self._resident_kv_pages = max(0, int(resident_kv_pages))
            self._expect_idle_evicted = bool(expect_idle_evicted)
            return self.evaluate()

    def record_gpu_telemetry(self, telemetry: Mapping[str, Any]) -> None:
        """Record GPU readings strictly as passive telemetry (zero cutoffs/throttles/alerts)."""
        with self._lock:
            self._record_gpu_telemetry_locked(telemetry)

    def _record_gpu_telemetry_locked(self, telemetry: Mapping[str, Any]) -> None:
        for k, v in telemetry.items():
            self._gpu_telemetry[str(k)] = v
        self._gpu_telemetry["recorded_at"] = round(time.time(), 3)

    # ------------------------------------------------------------------
    # Anomaly Evaluation
    # ------------------------------------------------------------------

    def cognitive_friction_report(
        self,
        *,
        baseline_gen_tokens: Optional[float] = None,
        current_k: Optional[int] = None,
        inter_brick_coherence: Optional[float] = None,
    ) -> CognitiveFrictionReport:
        """Compute rolling `CognitiveFrictionReport` across recorded turns."""
        with self._lock:
            turns = list(self._turns)
        toks = [t.effective_reasoning_tokens for t in turns]
        labeled = [t.step_passed for t in turns if t.step_passed is not None]
        if labeled:
            outcomes = [bool(t.step_passed) if t.step_passed is not None else (not (t.unclosed_think or t.marker_count_2)) for t in turns]
        else:
            outcomes = [not (t.unclosed_think or t.marker_count_2) for t in turns]
        return compute_cognitive_friction(
            toks,
            step_outcomes=outcomes,
            baseline_gen_tokens=baseline_gen_tokens,
            current_k=current_k,
            inter_brick_coherence=inter_brick_coherence,
        )

    def evaluate(self) -> WatchdogSnapshot:
        with self._lock:
            alerts: list[WatchdogAlert] = []
            turns = list(self._turns)

            # (a) Cognitive Friction Spiral
            baseline_tokens: Optional[float] = None
            friction_ratio: float = 1.0
            if turns:
                latest = turns[-1]
                cur_eff = latest.effective_reasoning_tokens
                prior_vals = [t.effective_reasoning_tokens for t in turns[:-1] if t.effective_reasoning_tokens > 0]
                if len(prior_vals) >= 2:
                    baseline_tokens = float(statistics.median(prior_vals))
                    if baseline_tokens >= FRICTION_MIN_BASELINE_TOKENS:
                        friction_ratio = round(cur_eff / baseline_tokens, 2)
                spike_vs_baseline = (
                    baseline_tokens is not None
                    and baseline_tokens >= FRICTION_MIN_BASELINE_TOKENS
                    and cur_eff > (self._friction_multiplier * baseline_tokens)
                )
                spike_tool_turn = latest.is_tool_turn and cur_eff > self._friction_tool_ceiling
                if spike_vs_baseline or spike_tool_turn:
                    alerts.append(
                        WatchdogAlert(
                            code="cognitive_friction_spiral",
                            severity=ALERT_YELLOW,
                            message=(
                                f"Cognitive friction spiral on turn {latest.turn_index}: "
                                f"{cur_eff} tok (baseline={round(baseline_tokens, 1) if baseline_tokens is not None else 'n/a'}, "
                                f"ratio={friction_ratio:.2f}x, tool_turn={latest.is_tool_turn})"
                            ),
                            recommendation="Recommend DPP re-route or K step-down to break cognitive friction spiral.",
                            metrics={
                                "turn_index": latest.turn_index,
                                "effective_tokens": cur_eff,
                                "baseline_tokens": round(baseline_tokens, 1) if baseline_tokens is not None else None,
                                "friction_ratio": friction_ratio,
                                "is_tool_turn": latest.is_tool_turn,
                            },
                        )
                    )

            # (b) Tool-Loop Stagnation
            if self._last_tool_sig is not None and self._consecutive_tool_repeats >= self._tool_loop_threshold:
                t_name, t_target = self._last_tool_sig
                alerts.append(
                    WatchdogAlert(
                        code="tool_loop_detected",
                        severity=ALERT_YELLOW,
                        message=(
                            f"Tool-loop stagnation: {t_name}({shown_name(t_target)}) repeated "
                            f"{self._consecutive_tool_repeats} consecutive times"
                        ),
                        recommendation="Break tool loop: inspect obstruction, pivot approach, or run /beam-back.",
                        metrics={
                            "tool_name": t_name,
                            "target": t_target,
                            "consecutive_repeats": self._consecutive_tool_repeats,
                        },
                    )
                )

            # (c) Silent Prefix-Miss / Cache Drop
            prefix_hit_pct: Optional[float] = None
            prompt_turns = [t for t in turns if t.prompt_tokens > 0]
            if prompt_turns:
                latest_pt = prompt_turns[-1]
                prefix_hit_pct = round(
                    min(100.0, (latest_pt.cache_read_tokens / max(1, latest_pt.prompt_tokens)) * 100.0),
                    1,
                )
            if len(turns) >= 2:
                prev_t, cur_t = turns[-2], turns[-1]
                if (
                    cur_t.turn_index >= 2
                    and cur_t.cache_read_tokens == 0
                    and bool(cur_t.t0_prefix_sha256)
                    and cur_t.t0_prefix_sha256 == prev_t.t0_prefix_sha256
                ):
                    alerts.append(
                        WatchdogAlert(
                            code="silent_prefix_miss",
                            severity=ALERT_YELLOW,
                            message=(
                                f"Silent prefix-miss on turn {cur_t.turn_index}: cache_read_tokens=0 "
                                f"with unchanged T0 prefix ({cur_t.t0_prefix_sha256[:12]})"
                            ),
                            recommendation="Verify Two-Plane T0 prefix immutability and Flare prefix-cache residency.",
                            metrics={
                                "turn_index": cur_t.turn_index,
                                "t0_prefix_sha256": cur_t.t0_prefix_sha256,
                                "cache_read_tokens": cur_t.cache_read_tokens,
                                "prompt_tokens": cur_t.prompt_tokens,
                            },
                        )
                    )

            # (d) Host RAM / KV-Page Leak Drift
            mem_avail_gib = self._meminfo_reader()
            if mem_avail_gib is not None:
                if mem_avail_gib < self._ram_red_gib:
                    alerts.append(
                        WatchdogAlert(
                            code="host_ram_critical",
                            severity=ALERT_RED,
                            message=(
                                f"Host MemAvailable critical: {mem_avail_gib:.2f} GiB "
                                f"(< {self._ram_red_gib:.1f} GiB RED; standing floor {self._ram_floor_gib:.1f} GiB)"
                            ),
                            recommendation=(
                                "Halt new heavy allocations and free RAM immediately to stay above "
                                f"{self._ram_floor_gib:.1f} GiB floor."
                            ),
                            metrics={"mem_available_gib": mem_avail_gib, "threshold_gib": self._ram_red_gib},
                        )
                    )
                elif mem_avail_gib < self._ram_yellow_gib:
                    alerts.append(
                        WatchdogAlert(
                            code="host_ram_low",
                            severity=ALERT_YELLOW,
                            message=(
                                f"Host MemAvailable low: {mem_avail_gib:.2f} GiB "
                                f"(< {self._ram_yellow_gib:.1f} GiB YELLOW warning)"
                            ),
                            recommendation="Monitor host RAM headroom; offload or defer memory-heavy subtasks.",
                            metrics={"mem_available_gib": mem_avail_gib, "threshold_gib": self._ram_yellow_gib},
                        )
                    )

            if self._expect_idle_evicted and self._resident_kv_pages > 0:
                alerts.append(
                    WatchdogAlert(
                        code="kv_page_leak_drift",
                        severity=ALERT_YELLOW,
                        message=(
                            f"KV-page leak drift: {self._resident_kv_pages} resident KV pages "
                            f"while session expects idle-evicted (0)"
                        ),
                        recommendation="Evict unreferenced Flare bricks (`POST /v1/kv/evict`) to reclaim VRAM pages.",
                        metrics={
                            "resident_kv_pages": self._resident_kv_pages,
                            "expect_idle_evicted": True,
                        },
                    )
                )

            # (e) Audit-Hold / Format-Loop Sentinel
            if self._consecutive_audit_holds >= self._audit_hold_threshold:
                alerts.append(
                    WatchdogAlert(
                        code="audit_format_hold",
                        severity=ALERT_YELLOW,
                        message=(
                            f"Audit-hold / format-loop sentinel: {self._consecutive_audit_holds} consecutive "
                            f"unclosed-<think> or marker_count_2 format holds"
                        ),
                        recommendation="Inspect generation audit holds and reset turn framing before advancing.",
                        metrics={"consecutive_audit_holds": self._consecutive_audit_holds},
                    )
                )

            # Determine overall Defcon level (NEVER affected by gpu_telemetry!)
            level = ALERT_GREEN
            for a in alerts:
                if _SEVERITY_RANK.get(a.severity, 0) > _SEVERITY_RANK.get(level, 0):
                    level = a.severity
                self._remember_alert_locked(a)

            friction_report = self.cognitive_friction_report(baseline_gen_tokens=baseline_tokens)
            metrics = {
                "turns_observed": self._turn_counter,
                "baseline_reasoning_tokens": round(baseline_tokens, 1) if baseline_tokens is not None else None,
                "friction_ratio": friction_ratio,
                "mean_gen_tokens": friction_report.mean_gen_tokens,
                "tokens_per_correct_or_passed_step": friction_report.tokens_per_correct_or_passed_step,
                "cognitive_friction_action": friction_report.recommended_action,
                "cognitive_friction": friction_report.to_dict(),
                "prefix_hit_pct": prefix_hit_pct,
                "consecutive_tool_repeats": self._consecutive_tool_repeats,
                "last_tool": self._last_tool_sig[0] if self._last_tool_sig else None,
                "consecutive_audit_holds": self._consecutive_audit_holds,
                "resident_kv_pages": self._resident_kv_pages,
                "expect_idle_evicted": self._expect_idle_evicted,
                "mem_available_gib": mem_avail_gib,
                "ram_floor_gib": self._ram_floor_gib,
            }
            return WatchdogSnapshot(
                alert_level=level,
                alerts=alerts,
                metrics=metrics,
                gpu_telemetry=dict(self._gpu_telemetry),
            )

    def _remember_alert_locked(self, alert: WatchdogAlert) -> None:
        if self._alert_history:
            last = self._alert_history[-1]
            if last.get("code") == alert.code and last.get("message") == alert.message:
                return
        self._alert_history.append(alert.to_dict())

    def alert_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._alert_history)

    def summary(self) -> dict[str, Any]:
        snap = self.evaluate()
        return {
            **snap.to_dict(),
            "history_count": len(self._alert_history),
        }

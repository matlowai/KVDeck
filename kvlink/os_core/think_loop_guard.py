"""Live Two-Stage `<think>` Loop Rescue (`Table 187` `< 5 ms` CPU Zero-H1 Gate -> Sidecar Rescue).

Stage 1 (CPU Zero-H1 Gate — pure Python stdlib, ZERO `torch`, ZERO `numpy`, ZERO H1 homology):
  Computes three verified logprob-free recurrence & drift signals in `< 5 ms`:
    1. `rep8`: repeated 8-gram fraction over the active reasoning tail window.
    2. `rec_diag_max`: longest recurrence diagonal run length at non-trivial lag `d >= 4`
       over 4-gram shingles (bounded O(W) inverted-index RQA — zero H1 persistence!).
    3. `centroid_drift`: lexical/feature-vector cosine drift across consecutive tail windows
       (`1 - cos(B_{t-1}, B_t)`), collapsing toward `0.0` when reasoning stalls in a cycle
       while staying healthy during productive reasoning horseshoes.

Stage 2 (Non-Destructive Rescue Planner):
  When Stage 1 trips, invokes the configured sidecar (`Igor` `:18820` or any OpenAI-compat
  server) with `reasoning_effort="low"`, `max_tokens=262_144` (NEVER hard-truncating
  `max_tokens`, ZERO `thinking_token_budget`), and strict JSON schema `response_format`
  to emit a crisp, non-destructive **rescue pivot hint**. Gracefully falls back to a
  deterministic local rescue nudge if no sidecar is configured or reachable.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import http.client
import json
import math
import re
import time
import urllib.parse
from typing import Any, Mapping, Optional, Sequence

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.cut_note import cut_at_line

from .backend_discovery import compute_effective_max_tokens, query_max_model_len
from .crosscheck import strip_writer_reasoning

# Table 187 calibrated CPU zero-H1 thresholds
DEFAULT_MIN_TOKENS: int = 48
DEFAULT_WINDOW_TOKENS: int = 512
DEFAULT_REP8_THRESHOLD: float = 0.22
DEFAULT_SEVERE_REP8_THRESHOLD: float = 0.40
DEFAULT_REC_DIAG_THRESHOLD: int = 10
DEFAULT_SEVERE_REC_DIAG_THRESHOLD: int = 24
DEFAULT_CENTROID_DRIFT_THRESHOLD: float = 0.28
DEFAULT_OSCILLATION_REP8_THRESHOLD: float = 0.14
DEFAULT_OSCILLATION_REC_DIAG_THRESHOLD: int = 8
DEFAULT_OSCILLATION_DRIFT_THRESHOLD: float = 0.22

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_THINK_STRIP_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_SERVER_MAX_TOKENS_RE = re.compile(
    r"(?:at\s+most|maximum\s+(?:context\s+length|completion\s+tokens)\s+is)\s+(\d+)",
    re.IGNORECASE,
)
_INPUT_TOKENS_RE = re.compile(r"(\d+)\s+tokens\s+from\s+the\s+input\s+messages", re.IGNORECASE)

RESCUE_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "think_loop_rescue_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["RESCUE", "CONTINUE"]},
                "loop_pattern": {"type": "string"},
                "pivot_hint": {"type": "string"},
                "next_concrete_step": {"type": "string"},
            },
            "required": ["status", "loop_pattern", "pivot_hint", "next_concrete_step"],
        },
    },
}

RESCUE_SYSTEM_PROMPT: str = (
    "You are KVDeck's low-latency reasoning-loop rescue planner. "
    "You receive ONLY a short stalled tail of an agent's reasoning trace plus Table 187 "
    "recurrence metrics. Produce a crisp, non-destructive pivot hint and one falsifiable "
    "concrete next step so the agent exits the loop cleanly without losing context. "
    "Respond strictly matching the requested JSON schema."
)


def _tokenize_fast(text: str) -> list[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _compute_rep8(tokens: Sequence[str]) -> tuple[float, Optional[str]]:
    """Compute repeated 8-gram fraction and the most frequently repeated 8-gram phrase."""
    n = len(tokens)
    if n < 8:
        return 0.0, None
    total = n - 7
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(total):
        counts[tuple(tokens[i : i + 8])] += 1
    unique = len(counts)
    rep8 = max(0.0, 1.0 - (float(unique) / float(total)))
    top_phrase: Optional[str] = None
    if counts:
        gram, freq = counts.most_common(1)[0]
        if freq >= 2:
            top_phrase = " ".join(gram)
    return rep8, top_phrase


def _compute_rec_diag_max(
    tokens: Sequence[str],
    *,
    shingle_size: int = 4,
    min_lag: int = 4,
    max_positions_per_shingle: int = 16,
) -> int:
    """Compute longest recurrence diagonal run length (RQA L_max) in O(W) time, zero H1."""
    n = len(tokens)
    m = n - shingle_size + 1
    if m <= min_lag:
        return 0

    positions: dict[tuple[str, ...], list[int]] = defaultdict(list)
    prev_diag: dict[int, int] = {}
    max_run = 0

    for i in range(m):
        shingle = tuple(tokens[i : i + shingle_size])
        prev_hits = positions.get(shingle)
        curr_diag: dict[int, int] = {}
        if prev_hits:
            for j in prev_hits:
                lag = i - j
                if lag < min_lag:
                    continue
                run = prev_diag.get(lag, 0) + 1
                curr_diag[lag] = run
                if run > max_run:
                    max_run = run
        prev_diag = curr_diag
        bucket = positions[shingle]
        bucket.append(i)
        if len(bucket) > max_positions_per_shingle:
            del bucket[0]

    return max_run


def _window_feature_vector(tokens: Sequence[str]) -> tuple[dict[str, float], float]:
    """Build sparse TF + bigram feature map and its L2 norm (pure Python, zero numpy)."""
    counts: dict[str, float] = {}
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        counts[tok] = counts.get(tok, 0.0) + 1.0
        if idx + 1 < n:
            bg = f"{tok}\x1f{tokens[idx + 1]}"
            counts[bg] = counts.get(bg, 0.0) + 0.75
    norm_sq = 0.0
    for val in counts.values():
        norm_sq += val * val
    return counts, math.sqrt(norm_sq) if norm_sq > 0.0 else 0.0


def _cosine_distance(
    vec_a: Mapping[str, float],
    norm_a: float,
    vec_b: Mapping[str, float],
    norm_b: float,
) -> float:
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 1.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0.0
    for k, va in vec_a.items():
        vb = vec_b.get(k)
        if vb is not None:
            dot += va * vb
    sim = max(0.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - sim


def _compute_centroid_drift(tokens: Sequence[str], *, num_windows: int = 4) -> float:
    """Compute token-window lexical/embedding centroid drift in `[0.0, 1.0]`.

    Lower values indicate vocabulary/conceptual stagnation (stuck in a loop);
    higher values indicate productive forward progress across reasoning steps.
    """
    n = len(tokens)
    if n < 16:
        return 1.0
    k = min(num_windows, max(2, n // 16))
    win_size = n // k
    if win_size < 8:
        return 1.0

    # Align windows to the most recent tail tokens
    start = n - (k * win_size)
    vecs: list[tuple[dict[str, float], float]] = []
    for w in range(k):
        seg = tokens[start + w * win_size : start + (w + 1) * win_size]
        vecs.append(_window_feature_vector(seg))

    adj_drifts: list[float] = []
    for idx in range(1, len(vecs)):
        d = _cosine_distance(vecs[idx - 1][0], vecs[idx - 1][1], vecs[idx][0], vecs[idx][1])
        adj_drifts.append(d)

    # Also measure drift between the latest window and the mean of earlier windows
    if len(vecs) >= 3:
        tail_v, tail_n = vecs[-1]
        early_d = min(
            _cosine_distance(vecs[i][0], vecs[i][1], tail_v, tail_n)
            for i in range(len(vecs) - 1)
        )
        mean_adj = sum(adj_drifts) / float(len(adj_drifts))
        # Blend adjacent progression with minimum tail-to-earlier distance so A/B oscillation is caught!
        return round(0.5 * mean_adj + 0.5 * early_d, 4)

    return round(sum(adj_drifts) / float(len(adj_drifts)), 4)


@dataclass(frozen=True)
class ThinkLoopGateResult:
    """Result of the Table 187 `< 5 ms` CPU Zero-H1 loop detector."""

    loop_detected: bool
    rep8: float
    rec_diag_max: int
    centroid_drift: float
    token_count: int
    window_token_count: int
    elapsed_ms: float
    reason: str
    repeated_phrase: Optional[str] = None
    zero_h1_verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_detected": self.loop_detected,
            "rep8": round(self.rep8, 4),
            "rec_diag_max": self.rec_diag_max,
            "centroid_drift": round(self.centroid_drift, 4),
            "token_count": self.token_count,
            "window_token_count": self.window_token_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reason": self.reason,
            "repeated_phrase": self.repeated_phrase,
            "zero_h1_verified": self.zero_h1_verified,
        }


def evaluate_think_loop_gate(
    text: str,
    *,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    rep8_threshold: float = DEFAULT_REP8_THRESHOLD,
    severe_rep8_threshold: float = DEFAULT_SEVERE_REP8_THRESHOLD,
    rec_diag_threshold: int = DEFAULT_REC_DIAG_THRESHOLD,
    severe_rec_diag_threshold: int = DEFAULT_SEVERE_REC_DIAG_THRESHOLD,
    centroid_drift_threshold: float = DEFAULT_CENTROID_DRIFT_THRESHOLD,
) -> ThinkLoopGateResult:
    """Run the Table 187 `< 5 ms` logprob-free CPU Zero-H1 `<think>` loop detector."""
    t0 = time.perf_counter()
    raw = str(text or "")
    # Cap scanned tail chars first so even 100k-char traces stay strictly < 5 ms!
    tail_char_cap = max(4096, int(window_tokens) * 14)
    tail_raw = raw[-tail_char_cap:] if len(raw) > tail_char_cap else raw
    tokens_all = _tokenize_fast(tail_raw)
    total_toks = len(tokens_all)

    if total_toks < int(min_tokens):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ThinkLoopGateResult(
            loop_detected=False,
            rep8=0.0,
            rec_diag_max=0,
            centroid_drift=1.0,
            token_count=total_toks,
            window_token_count=total_toks,
            elapsed_ms=elapsed_ms,
            reason="below_min_tokens",
            repeated_phrase=None,
        )

    win = tokens_all[-int(window_tokens) :] if total_toks > int(window_tokens) else tokens_all
    rep8, top_phrase = _compute_rep8(win)
    rec_diag_max = _compute_rec_diag_max(win)
    centroid_drift = _compute_centroid_drift(win)

    loop_detected = False
    reason = "nominal_progress"

    if rep8 >= severe_rep8_threshold or rec_diag_max >= severe_rec_diag_threshold:
        loop_detected = True
        reason = "severe_verbatim_repetition_lock"
    elif rep8 >= rep8_threshold and (rec_diag_max >= rec_diag_threshold or centroid_drift <= centroid_drift_threshold):
        loop_detected = True
        reason = "table187_rep8_recurrence_drift_trip"
    elif (
        rep8 >= DEFAULT_OSCILLATION_REP8_THRESHOLD
        and rec_diag_max >= DEFAULT_OSCILLATION_REC_DIAG_THRESHOLD
        and centroid_drift <= DEFAULT_OSCILLATION_DRIFT_THRESHOLD
    ):
        loop_detected = True
        reason = "oscillating_centroid_stall"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ThinkLoopGateResult(
        loop_detected=loop_detected,
        rep8=rep8,
        rec_diag_max=rec_diag_max,
        centroid_drift=centroid_drift,
        token_count=total_toks,
        window_token_count=len(win),
        elapsed_ms=elapsed_ms,
        reason=reason,
        repeated_phrase=top_phrase,
    )


@dataclass(frozen=True)
class LoopRescuePlan:
    """Stage-2 non-destructive rescue pivot plan (sidecar or deterministic local fallback)."""

    status: str  # "RESCUE" | "CONTINUE"
    source: str  # "sidecar" | "local_fallback"
    loop_pattern: str
    pivot_hint: str
    next_concrete_step: str
    max_tokens_preserved: int = DEFAULT_THINKING_MAX_TOKENS
    sidecar_url: Optional[str] = None
    elapsed_ms: float = 0.0
    error: Optional[str] = None

    def format_notice(self) -> str:
        return (
            f"[KVDECK LOOP RESCUE ({self.source})]\n"
            f"- Loop pattern: {self.loop_pattern}\n"
            f"- Pivot hint: {self.pivot_hint}\n"
            f"- Next concrete step: {self.next_concrete_step}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "loop_pattern": self.loop_pattern,
            "pivot_hint": self.pivot_hint,
            "next_concrete_step": self.next_concrete_step,
            "max_tokens_preserved": self.max_tokens_preserved,
            "sidecar_url": self.sidecar_url,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "error": self.error,
            "notice": self.format_notice(),
        }


def _build_local_fallback_rescue(
    gate: ThinkLoopGateResult,
    *,
    error: Optional[str] = None,
    sidecar_url: Optional[str] = None,
    elapsed_ms: float = 0.0,
) -> LoopRescuePlan:
    phrase = gate.repeated_phrase or "repeated reasoning steps"
    return LoopRescuePlan(
        status="RESCUE",
        source="local_fallback",
        loop_pattern=f"{gate.reason} (rep8={gate.rep8:.2f}, rec_diag_max={gate.rec_diag_max}, drift={gate.centroid_drift:.2f}): '{phrase}'",
        pivot_hint=(
            f"Stop re-deriving around '{phrase}'. Summarize the single unresolved uncertainty in one sentence "
            "and switch from speculation to direct observation or minimal action."
        ),
        next_concrete_step=(
            "Run one falsifiable check (read exact file lines, execute a targeted test, or emit the minimal patch/answer now)."
        ),
        max_tokens_preserved=DEFAULT_THINKING_MAX_TOKENS,
        sidecar_url=sidecar_url,
        elapsed_ms=elapsed_ms,
        error=error,
    )


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Strip any `<think>` wrapper from a sidecar completion and parse its JSON object."""
    text = str(raw_text or "").strip()
    if not text:
        return None
    cleaned = _THINK_STRIP_RE.sub("", text)
    if _THINK_CLOSE_RE.search(cleaned):
        matches = list(_THINK_CLOSE_RE.finditer(cleaned))
        cleaned = cleaned[matches[-1].end() :]
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: locate balanced JSON object span
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def _post_json_chat(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 15.0,
    api_key: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    parsed = urllib.parse.urlparse(url.rstrip("/"))
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = (parsed.path or "").rstrip("/")
    target_path = f"{base_path}/chat/completions" if base_path.endswith("/v1") else f"{base_path}/v1/chat/completions"

    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(encoded)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: Optional[http.client.HTTPConnection] = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=max(0.5, float(timeout_s)))
        else:
            conn = http.client.HTTPConnection(host, port, timeout=max(0.5, float(timeout_s)))
        conn.request("POST", target_path, body=encoded, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        if not isinstance(data, dict):
            data = {"raw": data}
        return int(resp.status), data
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def build_sidecar_rescue_payload(
    thinking_tail: str,
    gate: ThinkLoopGateResult,
    *,
    model: str = "default",
    context_hint: str = "",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
) -> dict[str, Any]:
    """Build standing-order compliant Stage-2 sidecar rescue request payload."""
    eff_max = int(max_tokens)
    if eff_max < MIN_THINKING_MAX_TOKENS:
        raise ValueError(
            f"Rescue planner max_tokens={eff_max} violates hard floor >= {MIN_THINKING_MAX_TOKENS}"
        )
    clipped_tail = str(thinking_tail or "")[-2400:]
    user_parts = [
        "=== TABLE 187 LOOP METRICS ===",
        json.dumps(gate.to_dict(), ensure_ascii=False),
    ]
    if context_hint.strip():
        user_parts.extend(["", "=== TASK CONTEXT ===", cut_at_line(strip_writer_reasoning(context_hint), 1000, of="the context")])
    user_parts.extend([
        "",
        "=== STALLED REASONING TAIL ===",
        clipped_tail,
        "",
        "Provide a concise non-destructive rescue pivot hint and one concrete next step in JSON.",
    ])
    return {
        "model": str(model or "default"),
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": eff_max,
        "response_format": RESCUE_JSON_SCHEMA,
        "messages": [
            {"role": "system", "content": RESCUE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ],
    }


def plan_think_loop_rescue(
    thinking_text: str,
    gate: ThinkLoopGateResult,
    *,
    sidecar_url: Optional[str] = None,
    sidecar_model: Optional[str] = None,
    context_hint: str = "",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    timeout_s: float = 15.0,
    api_key: Optional[str] = None,
) -> LoopRescuePlan:
    """Invoke Stage-2 sidecar rescue planner (or deterministic local fallback if unconfigured/unreachable)."""
    eff_max = int(max_tokens)
    if eff_max < MIN_THINKING_MAX_TOKENS:
        raise ValueError(
            f"Rescue planner max_tokens={eff_max} violates hard floor >= {MIN_THINKING_MAX_TOKENS}"
        )

    t0 = time.perf_counter()
    clean_sidecar = str(sidecar_url or "").strip().rstrip("/")
    if not clean_sidecar:
        return _build_local_fallback_rescue(gate, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    draft_payload = build_sidecar_rescue_payload(
        thinking_text,
        gate,
        model=sidecar_model or "default",
        context_hint=context_hint,
        max_tokens=eff_max,
    )
    prompt_est = max(1, len(json.dumps(draft_payload["messages"], ensure_ascii=False)) // 4)
    server_max_model_len = query_max_model_len(clean_sidecar, model=sidecar_model, timeout_s=min(1.0, float(timeout_s)))
    if server_max_model_len is not None:
        eff_max = compute_effective_max_tokens(
            eff_max,
            max_model_len=server_max_model_len,
            prompt_est_tokens=prompt_est,
            safety_margin_tokens=1024,
            strict_floor=True,
        )
    payload = dict(draft_payload)
    payload["max_tokens"] = eff_max
    try:
        status_code, resp_obj = _post_json_chat(clean_sidecar, payload, timeout_s=timeout_s, api_key=api_key)
        for _ in range(2):
            if status_code != 400:
                break
            err_msg = json.dumps(resp_obj, ensure_ascii=False)
            m = _SERVER_MAX_TOKENS_RE.search(err_msg)
            if not m:
                break
            server_cap = int(m.group(1))
            in_m = _INPUT_TOKENS_RE.search(err_msg)
            if in_m:
                clamped = server_cap - int(in_m.group(1)) - 64
            else:
                est_prompt = max(512, len(json.dumps(payload.get("messages", []), ensure_ascii=False)) // 3)
                clamped = server_cap - max(2048, est_prompt + 1024)
            if not (MIN_THINKING_MAX_TOKENS <= clamped < eff_max):
                break
            payload = dict(payload)
            payload["max_tokens"] = clamped
            eff_max = clamped
            status_code, resp_obj = _post_json_chat(clean_sidecar, payload, timeout_s=timeout_s, api_key=api_key)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not (200 <= status_code < 300):
            return _build_local_fallback_rescue(
                gate,
                error=f"sidecar HTTP {status_code}",
                sidecar_url=clean_sidecar,
                elapsed_ms=elapsed_ms,
            )
        choices = resp_obj.get("choices")
        content = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping):
                content = str(msg.get("content") or "")
        parsed = _extract_json_object(content)
        if not parsed:
            return _build_local_fallback_rescue(
                gate,
                error="sidecar returned non-JSON rescue response",
                sidecar_url=clean_sidecar,
                elapsed_ms=elapsed_ms,
            )
        status_val = str(parsed.get("status") or "RESCUE").strip().upper()
        if status_val not in ("RESCUE", "CONTINUE"):
            status_val = "RESCUE"
        loop_pattern = str(parsed.get("loop_pattern") or gate.reason).strip()
        pivot_hint = str(parsed.get("pivot_hint") or "").strip()
        next_step = str(parsed.get("next_concrete_step") or "").strip()
        if not pivot_hint or not next_step:
            return _build_local_fallback_rescue(
                gate,
                error="sidecar JSON missing pivot_hint or next_concrete_step",
                sidecar_url=clean_sidecar,
                elapsed_ms=elapsed_ms,
            )
        return LoopRescuePlan(
            status=status_val,
            source="sidecar",
            loop_pattern=loop_pattern,
            pivot_hint=pivot_hint,
            next_concrete_step=next_step,
            max_tokens_preserved=eff_max,
            sidecar_url=clean_sidecar,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _build_local_fallback_rescue(
            gate,
            error=str(exc),
            sidecar_url=clean_sidecar,
            elapsed_ms=elapsed_ms,
        )


class StreamingThinkLoopMonitor:
    """Lightweight per-stream monitor that inspects reasoning deltas with `< 5 ms` CPU overhead."""

    def __init__(
        self,
        *,
        check_stride_chars: int = 256,
        max_buffer_chars: int = 8192,
    ) -> None:
        self._check_stride_chars = max(64, int(check_stride_chars))
        self._max_buffer_chars = max(2048, int(max_buffer_chars))
        self._buf: str = ""
        self._in_think_tag: bool = False
        self._chars_since_check: int = 0
        self.tripped_gate: Optional[ThinkLoopGateResult] = None

    @property
    def buffer_text(self) -> str:
        return self._buf

    def feed_delta(
        self,
        *,
        reasoning_delta: str = "",
        content_delta: str = "",
    ) -> Optional[ThinkLoopGateResult]:
        """Ingest one streamed SSE delta and run the Table 187 gate every `check_stride_chars`."""
        if self.tripped_gate is not None:
            return None

        added = ""
        if reasoning_delta:
            added += str(reasoning_delta)
        if content_delta:
            cd = str(content_delta)
            low = cd.lower()
            if "<think>" in low:
                self._in_think_tag = True
                idx = low.find("<think>") + len("<think>")
                cd = cd[idx:]
                low = cd.lower()
            if self._in_think_tag:
                if "</think>" in low:
                    end_idx = low.find("</think>")
                    added += cd[:end_idx]
                    self._in_think_tag = False
                else:
                    added += cd

        if not added:
            return None

        self._buf += added
        if len(self._buf) > self._max_buffer_chars:
            self._buf = self._buf[-self._max_buffer_chars :]
        self._chars_since_check += len(added)

        if self._chars_since_check < self._check_stride_chars:
            return None

        self._chars_since_check = 0
        res = evaluate_think_loop_gate(self._buf)
        if res.loop_detected:
            self.tripped_gate = res
            return res
        return None

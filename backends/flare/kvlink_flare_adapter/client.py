"""Drop-In Flare (Helios / Hyperflare) OpenAI/SSE & Control Adapter (stdlib-only).

Supports both synchronous (`FlareClient`) and asynchronous (`AsyncFlareClient`) workflows
targeting Helios (`http://127.0.0.1:8000`) with:
  - `core_parameters` validation & FP32 `-0.0 -> +0.0` canonicalization (`steering_scale`, etc.)
  - `loop_breaker_mode` (`"off"` | `"monitor"` | `"active"`)
  - Hard `max_tokens >= 65536` (64k) enforcement on every generation call
  - Official Qwen4 Thinking Mode sampling defaults (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0, pres_pen=0.0`)
  - Streaming SSE telemetry: TTFT, decode tok/s, MeanGen, MaxGen, Cutoffs (`closed_think=False`)
  - 64-token page-aligned `message_boundaries` computation for Helios `PrefixCheckpointCache`
  - Warm-KV 1-retry `edit_file` mismatch bounce-back (`extract_local_mismatch_window`)
"""
from __future__ import annotations

import asyncio
import difflib
import json
import math
import struct
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .laws import (
    HARD_MIN_MAX_TOKENS,
    PAGE_TOKENS,
    PARSE_SPECIAL_DEFAULT,
    Qwen4SamplingConfig,
    align_length_page64,
    enforce_max_tokens_floor,
    validate_parse_special,
)

VALID_LOOP_BREAKER_MODES = ("off", "monitor", "active")
_F32_MAX = 3.4028234663852886e38


def canonicalize_f32(value: float, key: str = "param") -> float:
    """Validate and canonicalize a scalar to Helios FP32 ABI rules (docs/api.md:978-985)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"core_parameters[{key!r}] must be a finite numeric value, got {value!r}")
    f = float(value)
    if not math.isfinite(f) or abs(f) > _F32_MAX:
        raise ValueError(f"core_parameters[{key!r}]={value!r} exceeds finite FP32 range")
    packed = struct.pack("<f", f)
    f32 = struct.unpack("<f", packed)[0]
    if f != 0.0 and f32 == 0.0:
        raise ValueError(f"core_parameters[{key!r}]={value!r} underflows to FP32 zero")
    # Canonicalize -0.0 to +0.0
    if f32 == 0.0:
        return 0.0
    return f32


def normalize_core_parameters(core_parameters: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Validate and canonicalize a Helios `core_parameters` mapping (e.g. `{"steering_scale": 0.0}`)."""
    if core_parameters is None:
        return {}
    if not isinstance(core_parameters, dict):
        raise ValueError(f"core_parameters must be a dict or None, got {type(core_parameters).__name__}")
    out: Dict[str, float] = {}
    for k in sorted(core_parameters.keys()):
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"core_parameters key must be a non-empty string, got {k!r}")
        out[k] = canonicalize_f32(core_parameters[k], key=k)
    return out


def validate_loop_breaker_mode(mode: str) -> str:
    if mode not in VALID_LOOP_BREAKER_MODES:
        raise ValueError(f"loop_breaker_mode must be one of {VALID_LOOP_BREAKER_MODES}, got {mode!r}")
    return mode


def compute_message_boundaries(
    slot_token_lengths: Sequence[int],
    page_tokens: int = PAGE_TOKENS,
    align_each_slot: bool = True,
) -> Dict[str, Any]:
    """Compute cumulative 64-token-aligned `message_boundaries` for Helios `RequestSpec`.

    When `align_each_slot=True` (recommended for L1 Resident Copy-on-Write page swap and
    `kpool=4` alignment), each slot is padded up to a multiple of `page_tokens` (`64`),
    producing exact page-aligned boundary endpoints and per-slot padding counts.
    """
    if page_tokens <= 0 or (page_tokens % 4 != 0):
        raise ValueError(f"page_tokens must be a positive multiple of 4, got {page_tokens}")
    boundaries: List[int] = []
    aligned_lengths: List[int] = []
    pad_counts: List[int] = []
    cursor = 0
    for raw_len in slot_token_lengths:
        if isinstance(raw_len, bool) or not isinstance(raw_len, int) or raw_len < 0:
            raise ValueError(f"slot token length must be non-negative int, got {raw_len!r}")
        aligned = align_length_page64(raw_len, page_tokens=page_tokens) if align_each_slot else raw_len
        pad = aligned - raw_len
        cursor += aligned
        aligned_lengths.append(aligned)
        pad_counts.append(pad)
        boundaries.append(cursor)
    return {
        "page_tokens": page_tokens,
        "boundaries": boundaries,
        "aligned_lengths": aligned_lengths,
        "pad_counts": pad_counts,
        "total_tokens": cursor,
        "all_page_aligned": all((b % page_tokens == 0) for b in boundaries),
    }


def extract_local_mismatch_window(
    file_content: str,
    search_block: str,
    file_path: str = "",
    context_lines: int = 12,
    max_window_lines: int = 40,
) -> Dict[str, Any]:
    """Warm-KV 1-Retry `edit_file` Mismatch Bounce-Back Window Extractor.

    When a model's `SEARCH` block fails verbatim matching against `file_content`, locates the
    closest matching region via anchor-line + `difflib.SequenceMatcher` scoring and returns a
    compact, numbered local window plus a positively-phrased retry prompt so the model can
    correct the block in a single warm-KV retry without re-prefilling the codebase.
    """
    if not file_content:
        return {
            "matched_exact": False,
            "file_path": file_path,
            "start_line": 1,
            "end_line": 1,
            "similarity": 0.0,
            "best_match_excerpt": "",
            "diff_hint": "Target file is empty.",
            "retry_prompt": f"File `{file_path or '<target>'}` is currently empty; supply the complete replacement block.",
        }

    if search_block and search_block in file_content:
        start_idx = file_content.index(search_block)
        start_line = file_content[:start_idx].count("\n") + 1
        end_line = start_line + max(0, search_block.count("\n"))
        return {
            "matched_exact": True,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "similarity": 1.0,
            "best_match_excerpt": search_block,
            "diff_hint": "Exact match found.",
            "retry_prompt": "",
        }

    file_lines = file_content.splitlines()
    search_lines = search_block.splitlines()
    n_file = len(file_lines)
    n_search = max(1, len(search_lines))
    search_norm = "\n".join(ln.strip() for ln in search_lines if ln.strip())

    # Candidate window starts: prioritize lines sharing non-trivial anchor lines with search_block
    anchor_lines = [ln.strip() for ln in search_lines if len(ln.strip()) >= 6]
    candidate_starts: List[int] = []
    if anchor_lines:
        anchor_set = set(anchor_lines)
        for idx, fln in enumerate(file_lines):
            stripped = fln.strip()
            if stripped in anchor_set or any(a in stripped for a in anchor_lines[:3] if len(a) >= 10):
                for offset in (0, max(0, idx - n_search // 2)):
                    st = max(0, min(n_file - 1, idx if offset == 0 else offset))
                    if st not in candidate_starts:
                        candidate_starts.append(st)

    # Always scan coarsely across the file so subtle indentation/name typos still locate the right span
    step = max(1, min(4, n_search // 2 or 1))
    for st in range(0, n_file, step):
        if st not in candidate_starts:
            candidate_starts.append(st)

    best_score = -1.0
    best_start = 0
    best_end = min(n_file, n_search)
    for st in candidate_starts:
        end = min(n_file, st + n_search)
        chunk = file_lines[st:end]
        chunk_norm = "\n".join(ln.strip() for ln in chunk if ln.strip())
        score = difflib.SequenceMatcher(None, search_norm, chunk_norm).ratio()
        if score > best_score:
            best_score = score
            best_start = st
            best_end = end

    # Refine window +/- 2 lines around best_start for exact alignment
    for delta in (-2, -1, 1, 2):
        st = best_start + delta
        if 0 <= st < n_file:
            end = min(n_file, st + n_search)
            chunk_norm = "\n".join(ln.strip() for ln in file_lines[st:end] if ln.strip())
            score = difflib.SequenceMatcher(None, search_norm, chunk_norm).ratio()
            if score > best_score:
                best_score = score
                best_start = st
                best_end = end

    win_start = max(0, best_start - context_lines)
    win_end = min(n_file, best_end + context_lines)
    if win_end - win_start > max_window_lines:
        half = max_window_lines // 2
        mid = (best_start + best_end) // 2
        win_start = max(0, mid - half)
        win_end = min(n_file, win_start + max_window_lines)

    numbered_lines = [f"{i + 1:4d} | {file_lines[i]}" for i in range(win_start, win_end)]
    excerpt = "\n".join(numbered_lines)

    diff_lines = list(
        difflib.unified_diff(
            search_lines,
            file_lines[best_start:best_end],
            fromfile="submitted_search",
            tofile=file_path or "actual_file",
            lineterm="",
            n=2,
        )
    )
    diff_hint = "\n".join(diff_lines[:24]) if diff_lines else "Lines differ near the highlighted span."

    label = file_path or "target file"
    retry_prompt = (
        f"The previous SEARCH block for `{label}` differed slightly from the live file. "
        f"Here is the exact live excerpt (lines {win_start + 1}-{win_end}, closest match similarity={best_score:.2f}):\n"
        f"```text\n{excerpt}\n```\n"
        f"Emit the corrected verbatim SEARCH/REPLACE block copying the exact lines and indentation shown above."
    )
    return {
        "matched_exact": False,
        "file_path": file_path,
        "start_line": win_start + 1,
        "end_line": win_end,
        "best_span": (best_start + 1, best_end),
        "similarity": round(best_score, 4),
        "best_match_excerpt": excerpt,
        "diff_hint": diff_hint,
        "retry_prompt": retry_prompt,
    }


@dataclass
class FlareClientConfig:
    base_url: str = "http://127.0.0.1:8000"
    model: str = ""
    api_key: str = ""
    timeout_s: float = 900.0
    sampling: Qwen4SamplingConfig = field(default_factory=Qwen4SamplingConfig)
    core_parameters: Dict[str, float] = field(default_factory=lambda: {"steering_scale": 0.0})
    loop_breaker_mode: str = "off"
    parse_special: bool = PARSE_SPECIAL_DEFAULT

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.core_parameters = normalize_core_parameters(self.core_parameters)
        self.loop_breaker_mode = validate_loop_breaker_mode(self.loop_breaker_mode)
        validate_parse_special(self.parse_special)


@dataclass
class CompletionResult:
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    gen_ms: float
    total_ms: float
    prefill_tps: float
    gen_tps: float
    finish_reason: Optional[str]
    closed_think: bool
    cutoff: bool
    reasoning_text: str
    content_text: str
    final_ans: str
    core_parameters: Dict[str, float]
    loop_breaker_mode: str
    model: str = ""
    chunk_count: int = 0
    raw_usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchTelemetrySummary:
    """Mandatory benchmark telemetry summary (MeanGen, MaxGen, Cutoffs, TTFT, tok/s)."""

    count: int
    mean_gen: float
    max_gen: int
    cutoffs: int
    closed_think_count: int
    mean_ttft_ms: float
    mean_gen_tps: float

    @classmethod
    def from_results(cls, results: Sequence[CompletionResult]) -> "BatchTelemetrySummary":
        if not results:
            return cls(0, 0.0, 0, 0, 0, 0.0, 0.0)
        gens = [r.completion_tokens for r in results]
        return cls(
            count=len(results),
            mean_gen=sum(gens) / len(gens),
            max_gen=max(gens),
            cutoffs=sum(1 for r in results if r.cutoff),
            closed_think_count=sum(1 for r in results if r.closed_think),
            mean_ttft_ms=sum(r.ttft_ms for r in results) / len(results),
            mean_gen_tps=sum(r.gen_tps for r in results) / len(results),
        )


def parse_sse_stream(
    lines: Iterable[str],
    *,
    max_tokens: int,
    core_parameters: Dict[str, float],
    loop_breaker_mode: str,
    model: str = "",
    start_time_s: Optional[float] = None,
    clock: Callable[[], float] = time.perf_counter,
    on_delta: Optional[Callable[[str, str], None]] = None,
) -> CompletionResult:
    """Parse OpenAI/Helios SSE lines into a `CompletionResult` with exact TTFT/decode telemetry."""
    enforce_max_tokens_floor(max_tokens)
    t0 = start_time_s if start_time_s is not None else clock()
    first_tok_t: Optional[float] = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    chunk_count = 0
    observed_model = model

    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        if not body:
            continue
        ev = json.loads(body)
        if ev.get("model"):
            observed_model = str(ev["model"])
        if ev.get("usage"):
            usage = dict(ev["usage"])
        choices = ev.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason") is not None:
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}
        rc = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
        ct = str(delta.get("content") or "")
        if rc or ct:
            if first_tok_t is None:
                first_tok_t = clock()
            chunk_count += 1
            if rc:
                reasoning_parts.append(rc)
            if ct:
                content_parts.append(ct)
            if on_delta is not None:
                on_delta(rc, ct)

    t_end = clock()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
    gen_ms = ((t_end - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0
    total_ms = (t_end - t0) * 1000.0

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunk_count)
    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)

    # Support both structured reasoning_content and inline <think>...</think>
    closed_think = True
    final_ans = content_text
    if "<think>" in content_text and not reasoning_text:
        if "</think>" in content_text:
            pre, post = content_text.split("</think>", 1)
            reasoning_text = pre.replace("<think>", "", 1).strip()
            final_ans = post.strip()
        else:
            closed_think = False
            final_ans = ""
    else:
        closed_think = (finish_reason != "length") and bool(content_text.strip())

    cutoff = (finish_reason == "length") or (not closed_think) or (completion_tokens >= max_tokens)

    return CompletionResult(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=ttft_ms,
        gen_ms=gen_ms,
        total_ms=total_ms,
        prefill_tps=(prompt_tokens / (ttft_ms / 1000.0)) if (prompt_tokens > 0 and ttft_ms > 0) else 0.0,
        gen_tps=(completion_tokens / (gen_ms / 1000.0)) if (completion_tokens > 0 and gen_ms > 0) else 0.0,
        finish_reason=finish_reason,
        closed_think=closed_think,
        cutoff=cutoff,
        reasoning_text=reasoning_text,
        content_text=content_text,
        final_ans=final_ans,
        core_parameters=dict(core_parameters),
        loop_breaker_mode=loop_breaker_mode,
        model=observed_model,
        chunk_count=chunk_count,
        raw_usage=usage,
    )


class FlareClient:
    """Synchronous stdlib HTTP+SSE & KV-control adapter for Flare / Helios."""

    def __init__(self, config: Optional[FlareClientConfig] = None) -> None:
        self.config = config or FlareClientConfig()

    def _headers(self) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            hdrs["Authorization"] = f"Bearer {self.config.api_key}"
        return hdrs

    def _request_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.config.base_url}{path}",
            data=data,
            headers=self._headers(),
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}

    def health(self) -> Dict[str, Any]:
        return self._request_json("GET", "/health")

    def list_models(self) -> Dict[str, Any]:
        return self._request_json("GET", "/v1/models")

    def resolve_model_id(self, explicit_model: str = "") -> str:
        if explicit_model:
            return explicit_model
        if self.config.model:
            return self.config.model
        models = self.list_models().get("data") or []
        if models and isinstance(models[0], dict) and models[0].get("id"):
            self.config.model = str(models[0]["id"])
            return self.config.model
        return "default"

    def build_chat_payload(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        model: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        core_parameters: Optional[Dict[str, Any]] = None,
        loop_breaker_mode: Optional[str] = None,
        stream: bool = True,
        message_boundaries: Optional[Sequence[int]] = None,
        parse_special: bool = PARSE_SPECIAL_DEFAULT,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        validate_parse_special(parse_special)
        eff_max = self.config.sampling.max_tokens if max_tokens is None else max_tokens
        enforce_max_tokens_floor(eff_max)

        merged_core = dict(self.config.core_parameters)
        if core_parameters is not None:
            merged_core.update(normalize_core_parameters(core_parameters))
        eff_lb = validate_loop_breaker_mode(
            self.config.loop_breaker_mode if loop_breaker_mode is None else loop_breaker_mode
        )

        payload: Dict[str, Any] = {
            "model": model or self.config.model or "default",
            "messages": list(messages),
            "max_tokens": eff_max,
            "temperature": self.config.sampling.temperature if temperature is None else float(temperature),
            "top_p": self.config.sampling.top_p if top_p is None else float(top_p),
            "top_k": self.config.sampling.top_k if top_k is None else int(top_k),
            "min_p": self.config.sampling.min_p if min_p is None else float(min_p),
            "presence_penalty": (
                self.config.sampling.presence_penalty if presence_penalty is None else float(presence_penalty)
            ),
            "repetition_penalty": (
                self.config.sampling.repetition_penalty if repetition_penalty is None else float(repetition_penalty)
            ),
            "seed": self.config.sampling.seed if seed is None else int(seed),
            "stream": bool(stream),
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if merged_core:
            payload["core_parameters"] = merged_core
        if eff_lb != "off":
            payload["loop_breaker_mode"] = eff_lb
        if message_boundaries is not None:
            payload["message_boundaries"] = [int(b) for b in message_boundaries]
        if extra_body:
            payload.update(extra_body)
        # Re-enforce the hard 64k floor on the final serialized payload across both OpenAI ceiling fields.
        enforce_max_tokens_floor(payload.get("max_tokens"))
        if "max_completion_tokens" in payload:
            enforce_max_tokens_floor(payload.get("max_completion_tokens"))
        return payload

    def chat_completion(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        model: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        core_parameters: Optional[Dict[str, Any]] = None,
        loop_breaker_mode: Optional[str] = None,
        stream: bool = True,
        message_boundaries: Optional[Sequence[int]] = None,
        parse_special: bool = PARSE_SPECIAL_DEFAULT,
        on_delta: Optional[Callable[[str, str], None]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> CompletionResult:
        eff_model = self.resolve_model_id(model) if not (model or self.config.model) else (model or self.config.model)
        payload = self.build_chat_payload(
            messages,
            model=eff_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            seed=seed,
            core_parameters=core_parameters,
            loop_breaker_mode=loop_breaker_mode,
            stream=stream,
            message_boundaries=message_boundaries,
            parse_special=parse_special,
            extra_body=extra_body,
        )
        eff_core = dict(payload.get("core_parameters", {}))
        eff_lb = str(payload.get("loop_breaker_mode", "off"))
        eff_max = int(payload["max_tokens"])
        if "max_completion_tokens" in payload:
            eff_max = min(eff_max, int(payload["max_completion_tokens"]))

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url}/v1/chat/completions",
            data=data,
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        if stream:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                decoded_lines = (raw.decode("utf-8", errors="replace") for raw in resp)
                return parse_sse_stream(
                    decoded_lines,
                    max_tokens=eff_max,
                    core_parameters=eff_core,
                    loop_breaker_mode=eff_lb,
                    model=eff_model,
                    start_time_s=t0,
                    on_delta=on_delta,
                )

        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0
        usage = body.get("usage") or {}
        choices = body.get("choices") or [{}]
        ch0 = choices[0]
        msg = ch0.get("message") or {}
        finish_reason = ch0.get("finish_reason")
        reasoning_text = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        content_text = str(msg.get("content") or "")
        final_ans = content_text
        closed_think = True
        if "<think>" in content_text and not reasoning_text:
            if "</think>" in content_text:
                pre, post = content_text.split("</think>", 1)
                reasoning_text = pre.replace("<think>", "", 1).strip()
                final_ans = post.strip()
            else:
                closed_think = False
                final_ans = ""
        else:
            closed_think = (finish_reason != "length") and bool(content_text.strip())
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cutoff = (finish_reason == "length") or (not closed_think) or (completion_tokens >= eff_max)
        return CompletionResult(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=total_ms,
            gen_ms=total_ms,
            total_ms=total_ms,
            prefill_tps=(prompt_tokens / (total_ms / 1000.0)) if (prompt_tokens > 0 and total_ms > 0) else 0.0,
            gen_tps=(completion_tokens / (total_ms / 1000.0)) if (completion_tokens > 0 and total_ms > 0) else 0.0,
            finish_reason=finish_reason,
            closed_think=closed_think,
            cutoff=cutoff,
            reasoning_text=reasoning_text,
            content_text=content_text,
            final_ans=final_ans,
            core_parameters=eff_core,
            loop_breaker_mode=eff_lb,
            model=str(body.get("model") or eff_model),
            chunk_count=1,
            raw_usage=usage,
        )

    def kv_patch(
        self,
        patches: Sequence[Dict[str, Any]],
        *,
        slot_boundaries: Optional[Sequence[int]] = None,
        core_parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invoke Helios Tier-1 `/v1/kv/patch` copy-on-write page swap control route."""
        payload: Dict[str, Any] = {"patches": list(patches)}
        if slot_boundaries is not None:
            payload["message_boundaries"] = [int(b) for b in slot_boundaries]
        eff_core = normalize_core_parameters(core_parameters if core_parameters is not None else self.config.core_parameters)
        if eff_core:
            payload["core_parameters"] = eff_core
        return self._request_json("POST", "/v1/kv/patch", payload)

    def edit_file_with_warm_retry(
        self,
        base_messages: Sequence[Dict[str, Any]],
        file_path: str,
        file_content: str,
        failed_search_block: str,
        *,
        max_tokens: int = HARD_MIN_MAX_TOKENS,
        core_parameters: Optional[Dict[str, Any]] = None,
        loop_breaker_mode: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], CompletionResult]:
        """Perform a single Warm-KV bounce-back retry when an `edit_file` SEARCH block mismatches."""
        enforce_max_tokens_floor(max_tokens)
        window = extract_local_mismatch_window(file_content, failed_search_block, file_path=file_path)
        retry_messages = list(base_messages) + [{"role": "user", "content": window["retry_prompt"]}]
        res = self.chat_completion(
            retry_messages,
            max_tokens=max_tokens,
            core_parameters=core_parameters,
            loop_breaker_mode=loop_breaker_mode,
            stream=True,
        )
        return window, res


class AsyncFlareClient:
    """Async stdlib wrapper around `FlareClient` using `asyncio.to_thread` for non-blocking IO."""

    def __init__(self, config: Optional[FlareClientConfig] = None) -> None:
        self._sync = FlareClient(config=config)

    @property
    def config(self) -> FlareClientConfig:
        return self._sync.config

    async def health(self) -> Dict[str, Any]:
        return await asyncio.to_thread(self._sync.health)

    async def list_models(self) -> Dict[str, Any]:
        return await asyncio.to_thread(self._sync.list_models)

    async def chat_completion(self, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> CompletionResult:
        # Validate hard 64k floor eagerly on the caller's event loop before offloading
        if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
            enforce_max_tokens_floor(kwargs["max_tokens"])
        extra_body = kwargs.get("extra_body")
        if isinstance(extra_body, dict):
            if "max_tokens" in extra_body:
                enforce_max_tokens_floor(extra_body.get("max_tokens"))
            if "max_completion_tokens" in extra_body:
                enforce_max_tokens_floor(extra_body.get("max_completion_tokens"))
        return await asyncio.to_thread(self._sync.chat_completion, messages, **kwargs)

    async def kv_patch(self, patches: Sequence[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        return await asyncio.to_thread(self._sync.kv_patch, patches, **kwargs)

    async def edit_file_with_warm_retry(
        self,
        base_messages: Sequence[Dict[str, Any]],
        file_path: str,
        file_content: str,
        failed_search_block: str,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], CompletionResult]:
        if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
            enforce_max_tokens_floor(kwargs["max_tokens"])
        return await asyncio.to_thread(
            self._sync.edit_file_with_warm_retry,
            base_messages,
            file_path,
            file_content,
            failed_search_block,
            **kwargs,
        )

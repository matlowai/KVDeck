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

import hashlib
import inspect
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio.adapters import (
    AUTO_COMPOSE_MODE,
    COMPOSE_MODES,
    DEFAULT_COMPOSE_MODE_K_THRESHOLD,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    BackendCapability,
    BackendTier,
    CloudAdapter,
    HybridOracleAdapter,
    _sanitize_brick_body_text,
    infer_backend_capability,
    select_compose_mode_for_k,
)
from kvlink.studio.cloud_models import CloudRefusal, CloudTrouble

DEFAULT_CLASSIFIER_MAX_TOKENS: int = 256
DEFAULT_HTTP_MAX_PARALLEL_LANES: int = 4
DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS: int = 10_000

# Optional named escalation templates (NEVER injected into default system prompts!)
ORACLE_PROMPT_TEMPLATES: dict[str, str] = {
    "prove_or_refute": (
        "Operate bimodally: either PROVE the proposed fix satisfies every listed invariant "
        "and test contract, OR REFUTE it with a minimal concrete counterexample (exact input, "
        "symbol, and failing assertion)."
    ),
    "hypothesis_drop": (
        "Hypothesis-Drop mode: discard all prior unverified assumptions and narratives; reason "
        "strictly from observed test tracebacks, exact AST signatures, and verified invariants."
    ),
    "adversarial_cheater": (
        "Adversarial-Cheater audit: try to break the current patch with boundary values, "
        "re-entrancy, stale state, or unexercised branches; list the sharpest failure witness."
    ),
}


def build_oracle_prompt_template(mode: str) -> str:
    """Return an optional named escalation template (`prove_or_refute` | `hypothesis_drop` | `adversarial_cheater`)."""
    key = str(mode or "").strip().lower()
    if key not in ORACLE_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown oracle template {mode!r}; expected one of {sorted(ORACLE_PROMPT_TEMPLATES.keys())}"
        )
    return ORACLE_PROMPT_TEMPLATES[key]


def _est_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _clip_to_token_budget(text: str, budget_tokens: int) -> tuple[str, bool]:
    """Keep head+tail of a section within `budget_tokens` (~4 chars/tok)."""
    raw = str(text or "").strip()
    if not raw or budget_tokens <= 0:
        return "", bool(raw)
    max_chars = max(128, int(budget_tokens) * 4)
    if len(raw) <= max_chars:
        return raw, False
    head = max_chars // 2
    tail = max_chars - head - 48
    if tail <= 64:
        return raw[:max_chars], True
    omitted = len(raw) - head - tail
    return f"{raw[:head]}\n... [{omitted} chars omitted] ...\n{raw[-tail:]}", True


@dataclass(frozen=True)
class TwoPlanePrompt:
    """Prefix-cache-safe Two-Plane prompt layout for Ring 1/2/3 backends."""

    messages: list[dict[str, Any]]
    t0_prefix_text: str
    t0_prefix_sha256: str
    l3_prefix_text: str
    l3_prefix_sha256: str
    volatile_tail_text: str
    cache_breakpoints: list[dict[str, Any]]
    provider_format: str = "openai"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_format": self.provider_format,
            "t0_prefix_sha256": self.t0_prefix_sha256,
            "l3_prefix_sha256": self.l3_prefix_sha256,
            "t0_prefix_tokens": _est_tokens_fast(self.t0_prefix_text),
            "l3_prefix_tokens": _est_tokens_fast(self.l3_prefix_text),
            "volatile_tail_tokens": _est_tokens_fast(self.volatile_tail_text),
            "cache_breakpoints": list(self.cache_breakpoints),
            "message_count": len(self.messages),
        }


class TwoPlanePromptBuilder:
    """Compile prefix-cache-safe prompts with immutable `t0` Soul+L3 Concept Map prefix.

    Guarantees:
      1. Breakpoint 1 (`t0` immutable prefix): tiny system prompt + `01_soul` principles +
         frozen `L3 Concept Map` / safe file-list anchor. NEVER bakes mutable file contents
         or volatile symbol signatures into `t0`!
      2. Breakpoint 2 (append-only `L3` plane): append-only `L3_events` + `scars` +
         canonically sorted read-only reference files.
      3. Volatile tail (uncached suffix): active turn working state, Law #15 declarative
         AST-signature notices, dirty diffs, clipped tool outputs, and user prompt.
    """

    @staticmethod
    def build(
        *,
        system_prompt: str,
        user_prompt: str,
        soul_id: str = "",
        soul_principles: Sequence[str] = (),
        frozen_l3_concept_map: str = "",
        t0_repo_map: str = "",
        context_files_text: str = "",
        skills_index_text: str = "",
        l3_events_text: str = "",
        scars_text: str = "",
        readonly_files: Optional[Mapping[str, str]] = None,
        memory_table: str = "",
        w0_markdown: str = "",
        ast_notices: Sequence[str] = (),
        dirty_diffs: Sequence[str] = (),
        anthropic_cache_control: bool = False,
        tail_only: bool = False,
    ) -> TwoPlanePrompt:
        # Plane 1 (Breakpoint 1): strictly immutable prefix — zero mutable file bodies/symbols!
        p1_parts: list[str] = [str(system_prompt or "").strip()]
        if soul_id or soul_principles:
            soul_lines = [f"### ACTIVE SOUL ({soul_id or 'custom'})"]
            for p in soul_principles:
                pt = str(p or "").strip()
                if pt:
                    soul_lines.append(f"- {pt}")
            p1_parts.append("\n".join(soul_lines))
        if str(context_files_text or "").strip():
            p1_parts.append(str(context_files_text).strip())
        if str(skills_index_text or "").strip():
            p1_parts.append(str(skills_index_text).strip())
        if str(frozen_l3_concept_map or "").strip():
            p1_parts.append("### FROZEN L3 CONCEPT MAP\n" + str(frozen_l3_concept_map).strip())
        if str(t0_repo_map or "").strip():
            p1_parts.append("### SAFE T0 REPO MAP\n" + str(t0_repo_map).strip())
        t0_prefix = "\n\n".join(x for x in p1_parts if x)

        # Plane 2a (Breakpoint 2): strictly append-only L3_events / scars + canonical read-only files
        p2_parts: list[str] = []
        if str(l3_events_text or "").strip():
            p2_parts.append("### APPEND-ONLY L3 EVENTS\n" + str(l3_events_text).strip())
        if str(scars_text or "").strip():
            p2_parts.append("### RECORDED SCARS & INVARIANTS\n" + str(scars_text).strip())
        if readonly_files:
            ro_chunks: list[str] = []
            for path in sorted(readonly_files.keys()):
                ro_chunks.append(f"# READONLY FILE: {shown_name(path)}\n{readonly_files[path]}")
            if ro_chunks:
                p2_parts.append("### PINNED READ-ONLY FILES\n" + "\n\n".join(ro_chunks))
        l3_prefix = "\n\n".join(p2_parts)

        # Plane 2b (Volatile Tail): uncached per-turn working suffix + Law #15 AST notices
        tail_parts: list[str] = []
        if str(memory_table or "").strip():
            tail_parts.append(str(memory_table).strip())
        if str(w0_markdown or "").strip():
            tail_parts.append(str(w0_markdown).strip())
        clean_notices = [str(n).strip() for n in ast_notices if str(n or "").strip()]
        if clean_notices:
            tail_parts.append("### DECLARATIVE FILE NOTICES\n" + "\n".join(clean_notices))
        clean_diffs = [str(d).strip() for d in dirty_diffs if str(d or "").strip()]
        if clean_diffs:
            tail_parts.append("### ACTIVE WORKSPACE DIFFS\n" + "\n\n".join(clean_diffs))
        tail_parts.append(f"### USER REQUEST\n{user_prompt}")
        volatile_tail = "\n\n".join(tail_parts)

        t0_sha = _sha256_str(t0_prefix)
        l3_sha = _sha256_str(l3_prefix)
        breakpoints: list[dict[str, Any]] = [
            {
                "id": "bp1_t0_immutable",
                "plane": "immutable_prefix",
                "sha256": t0_sha,
                "tokens": _est_tokens_fast(t0_prefix),
                "cache_control": {"type": "ephemeral"},
            }
        ]
        if l3_prefix:
            breakpoints.append({
                "id": "bp2_l3_append_only",
                "plane": "append_only_l3",
                "sha256": l3_sha,
                "tokens": _est_tokens_fast(l3_prefix),
                "cache_control": {"type": "ephemeral"},
            })

        provider_format = "anthropic" if anthropic_cache_control else "openai"
        if tail_only:
            # KV_NATIVE tail_only mode: T0 lives in KV brick slot 0; send L3 + volatile tail in user turn.
            user_body = (f"{l3_prefix}\n\n{volatile_tail}" if l3_prefix else volatile_tail)
            messages: list[dict[str, Any]] = [{"role": "user", "content": user_body}]
        elif anthropic_cache_control:
            sys_blocks: list[dict[str, Any]] = [
                {"type": "text", "text": t0_prefix, "cache_control": {"type": "ephemeral"}},
            ]
            if l3_prefix:
                sys_blocks.append(
                    {"type": "text", "text": l3_prefix, "cache_control": {"type": "ephemeral"}},
                )
            messages = [
                {"role": "system", "content": sys_blocks},
                {"role": "user", "content": volatile_tail},
            ]
        else:
            messages = [{"role": "system", "content": t0_prefix}]
            if l3_prefix:
                messages.append({"role": "system", "content": l3_prefix})
            messages.append({"role": "user", "content": volatile_tail})

        return TwoPlanePrompt(
            messages=messages,
            t0_prefix_text=t0_prefix,
            t0_prefix_sha256=t0_sha,
            l3_prefix_text=l3_prefix,
            l3_prefix_sha256=l3_sha,
            volatile_tail_text=volatile_tail,
            cache_breakpoints=breakpoints,
            provider_format=provider_format,
        )


def build_two_plane_messages(**kwargs: Any) -> TwoPlanePrompt:
    """Functional alias for `TwoPlanePromptBuilder.build(...)`."""
    return TwoPlanePromptBuilder.build(**kwargs)


@dataclass(frozen=True)
class OracleDossier:
    """Compact ~10k-token surgical escalation packet for `consult_oracle`."""

    question: str
    prompt_text: str
    est_tokens: int
    budget_tokens: int
    truncated_sections: tuple[str, ...]
    template: Optional[str]
    messages: list[dict[str, Any]]
    cache_breakpoints: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "est_tokens": self.est_tokens,
            "budget_tokens": self.budget_tokens,
            "truncated_sections": list(self.truncated_sections),
            "template": self.template,
            "cache_breakpoints": list(self.cache_breakpoints),
        }


def build_oracle_dossier(
    question: str,
    *,
    l3_concept_map: str = "",
    l3_events: str = "",
    scars: str = "",
    ast_diffs: Sequence[str] = (),
    failing_traceback: str = "",
    soul_id: str = "",
    soul_principles: Sequence[str] = (),
    budget_tokens: int = DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS,
    template: Optional[str] = None,
    anthropic_cache_control: bool = False,
) -> OracleDossier:
    """Package compact `L3 Concept Map + L3_events + scars + AST diffs + failing traceback` (<= ~10k tok)."""
    eff_budget = max(512, int(budget_tokens))
    # Allocate proportional token budgets across sections so total strictly stays <= eff_budget
    q_text = str(question or "").strip()
    q_toks = _est_tokens_fast(q_text) + 128
    avail = max(256, eff_budget - q_toks)
    b_map = int(avail * 0.22)
    b_events = int(avail * 0.22)
    b_scars = int(avail * 0.14)
    b_diffs = int(avail * 0.22)
    b_tb = max(64, avail - (b_map + b_events + b_scars + b_diffs))

    truncated: list[str] = []
    map_txt, t_map = _clip_to_token_budget(l3_concept_map, b_map)
    if t_map:
        truncated.append("l3_concept_map")
    ev_txt, t_ev = _clip_to_token_budget(l3_events, b_events)
    if t_ev:
        truncated.append("l3_events")
    sc_txt, t_sc = _clip_to_token_budget(scars, b_scars)
    if t_sc:
        truncated.append("scars")
    raw_diffs = "\n\n".join(str(d).strip() for d in ast_diffs if str(d or "").strip())
    diff_txt, t_diff = _clip_to_token_budget(raw_diffs, b_diffs)
    if t_diff:
        truncated.append("ast_diffs")
    tb_txt, t_tb = _clip_to_token_budget(failing_traceback, b_tb)
    if t_tb:
        truncated.append("failing_traceback")

    sys_prompt = (
        "You are a surgical cloud engineering oracle receiving a compressed KVDeck L3 dossier. "
        "Answer precisely, cite exact symbols/paths, and flag any contradicted assumptions."
    )
    if template:
        sys_prompt = sys_prompt + "\n\n" + build_oracle_prompt_template(template)

    tail_blocks: list[str] = []
    if diff_txt:
        tail_blocks.append(f"### CHANGED AST DIFFS / SIGNATURES\n{diff_txt}")
    if tb_txt:
        tail_blocks.append(f"### FAILING TEST TRACEBACK\n{tb_txt}")
    tail_blocks.append(f"### ESCALATION QUESTION\n{q_text}")
    tail_user = "\n\n".join(tail_blocks)

    plan = TwoPlanePromptBuilder.build(
        system_prompt=sys_prompt,
        user_prompt=tail_user,
        soul_id=soul_id,
        soul_principles=soul_principles,
        frozen_l3_concept_map=map_txt,
        l3_events_text=ev_txt,
        scars_text=sc_txt,
        anthropic_cache_control=anthropic_cache_control,
        tail_only=False,
    )
    full_text = "\n\n".join(x for x in (plan.t0_prefix_text, plan.l3_prefix_text, plan.volatile_tail_text) if x)
    return OracleDossier(
        question=q_text,
        prompt_text=full_text,
        est_tokens=_est_tokens_fast(full_text),
        budget_tokens=eff_budget,
        truncated_sections=tuple(truncated),
        template=template,
        messages=plan.messages,
        cache_breakpoints=plan.cache_breakpoints,
    )


def consult_oracle(
    question: str,
    *,
    oracle_adapter: Optional[Any] = None,
    oracle_fn: Optional[Callable[[OracleDossier, int], str | Mapping[str, Any]]] = None,
    l3_concept_map: str = "",
    l3_events: str = "",
    scars: str = "",
    ast_diffs: Sequence[str] = (),
    failing_traceback: str = "",
    soul_id: str = "",
    soul_principles: Sequence[str] = (),
    budget_tokens: int = DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS,
    max_tokens: Optional[int] = None,
    template: Optional[str] = None,
    anthropic_cache_control: Optional[bool] = None,
) -> dict[str, Any]:
    """Escalate a surgical compact dossier (~10k tok cap) to a cloud oracle or mockable callable."""
    cap = infer_backend_capability(oracle_adapter) if oracle_adapter is not None else None
    use_anthropic_cc = (
        bool(anthropic_cache_control)
        if anthropic_cache_control is not None
        else bool(
            oracle_adapter is not None
            and str(getattr(oracle_adapter, "provider", "") or "").lower() in ("anthropic", "claude")
        )
    )
    dossier = build_oracle_dossier(
        question,
        l3_concept_map=l3_concept_map,
        l3_events=l3_events,
        scars=scars,
        ast_diffs=ast_diffs,
        failing_traceback=failing_traceback,
        soul_id=soul_id,
        soul_principles=soul_principles,
        budget_tokens=budget_tokens,
        template=template,
        anthropic_cache_control=use_anthropic_cc,
    )
    eff_max = DEFAULT_THINKING_MAX_TOKENS if max_tokens is None else max(int(max_tokens), MIN_THINKING_MAX_TOKENS)
    if cap is not None and not cap.is_thinking_model and max_tokens is not None:
        eff_max = max(1, int(max_tokens))

    if oracle_fn is not None:
        raw = oracle_fn(dossier, eff_max)
        if isinstance(raw, Mapping):
            answer = str(raw.get("answer") or raw.get("content") or "")
            return {
                "ok": True,
                "answer": answer,
                "max_tokens": eff_max,
                "dossier": dossier.to_dict(),
                **{k: v for k, v in raw.items() if k not in ("ok", "answer", "dossier")},
            }
        return {
            "ok": True,
            "answer": str(raw or ""),
            "max_tokens": eff_max,
            "dossier": dossier.to_dict(),
        }

    if oracle_adapter is None:
        return {
            "ok": False,
            "error": "No cloud oracle adapter configured (pass --oracle-model / oracle_adapter)",
            "max_tokens": eff_max,
            "dossier": dossier.to_dict(),
        }

    bridge = BackendBridge(oracle_adapter)
    parts: list[str] = []
    done_ev: dict[str, Any] = {}
    try:
        for ev in bridge.stream_completion(
            messages=dossier.messages,
            brick_ids=None,
            tail_only=False,
            max_tokens=eff_max,
            lane="oracle",
        ):
            if ev.get("type") == "content":
                parts.append(str(ev.get("delta") or ""))
            elif ev.get("type") == "done":
                done_ev = ev
    except (CloudRefusal, CloudTrouble) as exc:
        instead = getattr(exc, "instead", None)
        how = f" (--oracle-model {instead})" if instead else ""
        return {"ok": False, "answer": "".join(parts), "error": f"{exc}{how}", "max_tokens": eff_max, "dossier": dossier.to_dict()}
    if isinstance(oracle_adapter, CloudAdapter):  # what was really asked for
        eff_max = oracle_adapter.output_allowance(bridge.resolve_model_id(oracle_adapter), eff_max)
    return {
        "ok": True,
        "answer": "".join(parts),
        "model_id": bridge.resolve_model_id(oracle_adapter),
        "max_tokens": eff_max,
        "dossier": dossier.to_dict(),
        "done": done_ev,
        "telemetry": bridge.telemetry(),
    }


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
    """Capability-aware adapter bridge with 256k default / 64k floor enforcement & generation telemetry."""

    def __init__(
        self,
        adapter: Any,
        *,
        is_thinking_model: Optional[bool] = None,
        max_parallel_cap: int = DEFAULT_HTTP_MAX_PARALLEL_LANES,
        tier: Optional[str | BackendTier] = None,
        oracle_adapter: Optional[Any] = None,
    ) -> None:
        self.adapter = adapter
        self.compose_setting: Callable[[], str] = lambda: AUTO_COMPOSE_MODE  # what the workspace has chosen; the runtime sets it
        self.own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None  # the person's temperature, top_p and top_k; likewise
        self.loop_breaker: Optional[Callable[[], str]] = None  # whether thinking that repeats itself is ended; likewise
        self._is_thinking_override = is_thinking_model
        self._max_parallel_cap = max(1, int(max_parallel_cap))
        self._tier_override = tier
        self.oracle_adapter = oracle_adapter or getattr(adapter, "oracle_adapter", None)
        self._lock = threading.RLock()
        self._health_probed_ids: set[int] = set()
        self._cached_model_ids: dict[int, str] = {}
        self._telemetry = GenerationTelemetry()

    def set_adapter(
        self,
        new_adapter: Any,
        *,
        tier: Optional[str | BackendTier] = None,
        is_thinking_model: Optional[bool] = None,
        oracle_adapter: Optional[Any] = None,
    ) -> BackendCapability:
        """Hot-swap the active Layer-0 adapter while preserving accumulated `GenerationTelemetry`."""
        with self._lock:
            self.adapter = new_adapter
            self._tier_override = tier
            if is_thinking_model is not None:
                self._is_thinking_override = is_thinking_model
            else:
                self._is_thinking_override = None
            if oracle_adapter is not None:
                self.oracle_adapter = oracle_adapter
            elif getattr(new_adapter, "oracle_adapter", None) is not None:
                self.oracle_adapter = getattr(new_adapter, "oracle_adapter")
            self._health_probed_ids.discard(id(new_adapter))
            self._cached_model_ids.pop(id(new_adapter), None)
        return self.capability(new_adapter)

    def capability(self, adapter: Optional[Any] = None) -> BackendCapability:
        """Return typed `BackendCapability` (`TEXT_API` | `HYBRID` | `KV_NATIVE`) for the adapter."""
        target = self.adapter if adapter is None else adapter
        eff_tier = self._tier_override if target is self.adapter else None
        eff_oracle = self.oracle_adapter if target is self.adapter else getattr(target, "oracle_adapter", None)
        eff_think = self._is_thinking_override if target is self.adapter else None
        return infer_backend_capability(
            target,
            tier_override=eff_tier,
            oracle_adapter=eff_oracle,
            is_thinking_model=eff_think,
        )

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
        *,
        k_bricks: Optional[int] = None,
        requested: Optional[str] = None,
        k_threshold: int = DEFAULT_COMPOSE_MODE_K_THRESHOLD,
        last_stripped: bool = False,
    ) -> str:
        """Unified 3-regime KV compose policy (`K<=2 -> naive_last`, `3<=K<8 -> decay_blend`, `K>=8 -> jepa_gdn_ortho_sym_norm`).

        `last_stripped`: the last brick was parked without its recurrent state. The server refuses `naive_last` then (409),
        because that mode takes the state of the last brick, so `decay_blend` is used.
        """
        if requested is not None and str(requested).strip() not in ("", AUTO_COMPOSE_MODE):
            return str(requested).strip()

        target = self.adapter if adapter is None else adapter
        cap = self.capability(target)
        if cap.tier == BackendTier.TEXT_API and not cap.native_kv_bricks:
            return "none"

        ac = _get_arch_capabilities(target)
        ac_mode = str(getattr(ac, "default_compose_mode", "") or "").strip() if ac is not None else ""
        caps = _safe_capabilities(target)
        cap_arch = caps.get("arch") if isinstance(caps.get("arch"), Mapping) else {}
        cap_mode = str(cap_arch.get("default_compose_mode") or caps.get("default_compose_mode") or "").strip()

        is_gdn = _is_gdn_or_helios_adapter(target) or ac_mode == "decay_blend" or cap_mode == "decay_blend"
        eff_k = int(k_bricks) if k_bricks is not None else (len(bricks_meta) if bricks_meta is not None else None)
        if eff_k is not None:
            return select_compose_mode_for_k(
                eff_k,
                requested=requested,
                k_threshold=k_threshold,
                is_gdn=is_gdn,
                native_kv_bricks=cap.native_kv_bricks,
                setting=self.compose_setting(),
                stripped=last_stripped,
            )

        if is_gdn and self.compose_setting() in COMPOSE_MODES:
            return self.compose_setting()
        if ac_mode:
            return ac_mode
        if cap_mode:
            return cap_mode
        if is_gdn:
            return "decay_blend"
        return "naive_last"

    def whole_pages(self, text: str, system_prompt: Optional[str] = None) -> str:
        """The text, ended so that it fills whole pages, if the server can count tokens. `system_prompt` only for Slot 0.

        A front is read from the server's cache only while its pages are the same as those of the bricks in it.
        """
        fit = getattr(self.adapter, "whole_pages", None)
        if not callable(fit):
            return text
        clean = _sanitize_brick_body_text(text)  # what the adapter sends
        return text + fit(clean, system_prompt)[len(clean):]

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
        """Allow concurrent lanes up to `max_parallel_cap` on HTTP adapters with `shared_vram_fork`, else 1 on in-process PyTorch."""
        target = self.adapter if adapter is None else adapter
        if _is_in_process_pytorch_adapter(target):
            return 1
        caps = _safe_capabilities(target)
        if caps.get("shared_vram_fork") is True:
            return max(1, int(self._max_parallel_cap))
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
        """Default to 262,144 (256k) and enforce hard >= 65,536 floor on thinking models; allow concise verdicts on explicit non-thinking classifiers."""
        target = self.adapter if adapter is None else adapter
        thinking = self.is_thinking_model(target)
        if thinking:
            if requested is None:
                return DEFAULT_THINKING_MAX_TOKENS
            return max(int(requested), MIN_THINKING_MAX_TOKENS)
        if is_classifier:
            if requested is None:
                return DEFAULT_CLASSIFIER_MAX_TOKENS
            return max(1, int(requested))
        if requested is None:
            return DEFAULT_THINKING_MAX_TOKENS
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
        tools: Optional[list[dict[str, Any]]] = None,
        kept_at: Sequence[int] = (),
    ) -> Iterator[dict[str, Any]]:
        """Invoke `stream_completion` with resolved model ID, 256k default / 64k floor, inline `brick_ids`, native `tools`, and telemetry."""
        target = self.adapter if adapter is None else adapter
        cap = self.capability(target)
        eff_model = self.resolve_model_id(target)
        eff_max = self.normalize_max_tokens(target, max_tokens, is_classifier=is_classifier)
        eff_k = len(brick_ids) if brick_ids else (len(bricks_meta) if bricks_meta is not None else None)
        eff_compose = compose_mode or self.select_compose_mode(target, bricks_meta=bricks_meta, k_bricks=eff_k)

        eff_tail_only = bool(tail_only) if cap.native_kv_bricks else False
        stream_kwargs: dict[str, Any] = {
            "model_id": eff_model,
            "messages": messages,
            "tail_only": eff_tail_only,
            "max_tokens": eff_max,
        }

        try:
            sig = inspect.signature(target.stream_completion).parameters
        except (TypeError, ValueError):
            sig = {}
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())

        if brick_ids and cap.native_kv_bricks:
            if self.supports_inline_brick_ids(target):
                stream_kwargs["brick_ids"] = list(brick_ids)
                if "compose_mode" in sig or accepts_var_kw:
                    stream_kwargs["compose_mode"] = eff_compose
                if kept_at and "kept_at" in sig:
                    stream_kwargs["kept_at"] = list(kept_at)
            else:
                mres = target.mount_bus(list(brick_ids), compose_mode=eff_compose)
                stream_kwargs["checkpoint_id"] = mres.get("checkpoint_id")

        if tools and ("tools" in sig or accepts_var_kw):
            stream_kwargs["tools"] = list(tools)

        if self.own_sampling and "own_sampling" in sig:
            stream_kwargs["own_sampling"] = self.own_sampling
        if self.loop_breaker and "loop_breaker_mode" in sig:
            stream_kwargs["loop_breaker_mode"] = self.loop_breaker()

        if ("enforce_64k_floor" in sig or accepts_var_kw) and not self.is_thinking_model(target):
            if "enforce_64k_floor" in sig:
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


def select_compose_mode(
    adapter: Any,
    bricks_meta: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    k_bricks: Optional[int] = None,
    requested: Optional[str] = None,
    k_threshold: int = DEFAULT_COMPOSE_MODE_K_THRESHOLD,
) -> str:
    return BackendBridge(adapter).select_compose_mode(
        adapter,
        bricks_meta=bricks_meta,
        k_bricks=k_bricks,
        requested=requested,
        k_threshold=k_threshold,
    )


def should_strip_on_offload(adapter: Any, is_tail: bool = False, *, is_sole_tail: bool = False) -> bool:
    return BackendBridge(adapter).should_strip_on_offload(adapter, is_tail=is_tail, is_sole_tail=is_sole_tail)


def supports_inline_brick_ids(adapter: Any) -> bool:
    return BackendBridge(adapter).supports_inline_brick_ids(adapter)


def max_parallel_lanes(adapter: Any) -> int:
    return BackendBridge(adapter).max_parallel_lanes(adapter)


def normalize_max_tokens(adapter: Any, requested: Optional[int], *, is_classifier: bool = False) -> int:
    return BackendBridge(adapter).normalize_max_tokens(adapter, requested, is_classifier=is_classifier)

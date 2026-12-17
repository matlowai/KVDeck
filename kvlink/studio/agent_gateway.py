"""Seam 2 MVP + Seam 3 Hook — Production Agentic Memory Gateway for KVDeck Studio.

Provides three zero-torch, pure-stdlib operational subsystems that share state with
`StudioKernel` and `HippocampalIndex`:

  1. **`WorkspaceCoWTracker` (Live Workspace AST-CoW Watcher):**
     Uses deterministic `canonical_ast_hash` + `HippocampalIndex.mark_stale_if_semantic()`
     to skip KV brick invalidation on cosmetic-only edits (comments, whitespace, docstrings,
     alpha-renamed locals -> `action="skip_cosmetic"`) while performing single-brick CoW
     methylation on semantic changes (`action="refresh_single_brick"`), tracking skip rates
     and sub-ms AST latency.

  2. **`ContextLifecycleManager` (75%-Fill Watchdog & Contrastive Delta-Harvesting):**
     Triggers deliberate context resets at `>= 75%` window fill (configurable) and emits
     zero-truncation prompt templates + ready-to-send request payloads (strictly enforcing
     Dylan's `max_tokens = 262,144` standing default / `65,536` hard floor) for:
       - Chronological State-Transition Ledger Wrap (`L3_chrono_ledger`),
       - Contrastive Residual Delta-Harvesting (`Δ_goodies = Scout(raw | L3_base)`),
       - Subagent-Close Delta Harvester (`build_subagent_harvest_prompt`).

  3. **`AgentTelemetryLog` (Seam 3 Operational Telemetry Hook):**
     Thread-safe JSONL operational metrics logger with a strict **zero-trace-leak** field
     allowlist (`branch_chosen`, `channel_used`, `idf_margin`, `sigreg_margin`,
     `ast_cow_skipped`, `compose_mode`, `prefill_saved_pct`, `reset_triggered`,
     `outcome_ok`). Raw prompts, source files, and model thinking traces are never stored.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import ast
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink.os_core.behavioral_digest import (
    FileDigest,
    classify_file_change,
    compute_file_digest,
    update_file_digest_incremental,
)
from kvlink.os_core.coherency_kernel import (
    extract_changed_ast_signature,
    format_declarative_tool_notice,
)
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    QWEN4_THINKING_SAMPLING,
)
from kvlink.studio.hippocampal_index import (
    HippocampalIndex,
    canonical_ast_hash,
    normalize_rel_path,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_RESET_FILL_THRESHOLD: float = 0.75
DEFAULT_URGENT_RESET_FILL_THRESHOLD: float = 0.88
DEFAULT_GATEWAY_MAX_TOKENS: int = DEFAULT_THINKING_MAX_TOKENS  # 262,144 (256k)
HARD_FLOOR_MAX_TOKENS: int = MIN_THINKING_MAX_TOKENS  # 65,536 (64k)

VALID_COW_ACTIONS: tuple[str, ...] = ("skip_cosmetic", "refresh_single_brick")

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cu": "cpp",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".go": "go",
    ".java": "java",
    ".sh": "sh",
    ".bash": "sh",
    ".zsh": "sh",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".rb": "ruby",
}

# Strict non-trace operational telemetry allowlist (NEVER logs raw prompts, code, or thinking traces!)
TELEMETRY_ALLOWED_FIELDS: frozenset[str] = frozenset({
    "ts",
    "event_type",
    "branch_chosen",
    "channel_used",
    "idf_margin",
    "sigreg_margin",
    "ast_cow_skipped",
    "compose_mode",
    "prefill_saved_pct",
    "reset_triggered",
    "outcome_ok",
    "latency_ms",
})


def _infer_lang_from_path(file_path: str, explicit_lang: Optional[str] = None) -> str:
    if explicit_lang and str(explicit_lang).strip():
        return str(explicit_lang).strip().lower()
    ext = Path(str(file_path or "")).suffix.lower()
    return _EXT_TO_LANG.get(ext, "python")


def _enforce_thinking_max_tokens(max_tokens: Optional[int]) -> int:
    """Enforce Dylan's 256k default / 64k hard floor on every gateway request template."""
    eff = DEFAULT_GATEWAY_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if eff < HARD_FLOOR_MAX_TOKENS:
        raise ValueError(
            f"max_tokens={eff} violates hard thinking-model floor (>= {HARD_FLOOR_MAX_TOKENS}; "
            f"standing default {DEFAULT_GATEWAY_MAX_TOKENS})"
        )
    return eff


def _build_inference_request_payload(
    *,
    system_prompt: str,
    user_prompt: str,
    purpose: str,
    max_tokens: int = DEFAULT_GATEWAY_MAX_TOKENS,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Construct a compliant OpenAI-compatible chat request payload (`max_tokens >= 65536`, default 262,144)."""
    eff_max = _enforce_thinking_max_tokens(max_tokens)
    payload: dict[str, Any] = {
        "purpose": purpose,
        "max_tokens": eff_max,
        "temperature": float(QWEN4_THINKING_SAMPLING["temperature"]),
        "top_p": float(QWEN4_THINKING_SAMPLING["top_p"]),
        "top_k": int(QWEN4_THINKING_SAMPLING["top_k"]),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if model:
        payload["model"] = str(model)
    return payload


# ---------------------------------------------------------------------------
# 1. Live Workspace AST-CoW Watcher (`WorkspaceCoWTracker`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoWEvent:
    """Structured result of evaluating a workspace file/brick edit through AST-CoW + 3-hash behavioral digest."""

    action: str  # "skip_cosmetic" | "refresh_single_brick"
    file_path: str
    brick_id: Optional[str]
    dirty_brick_id: Optional[str]
    invalidated_brick_ids: tuple[str, ...]
    stale_claim_ids: tuple[str, ...]
    preserved_bricks_pct: float
    cosmetic: bool
    old_ast_hash: str
    new_ast_hash: str
    ast_ms: float
    lang: str
    classification: str = "COSMETIC_SILENT"  # COSMETIC_SILENT | BODY_UNKNOWN | CONTRACT_BEHAVIORAL | SIGNATURE_BREAKING
    changed_symbols: tuple[str, ...] = ()
    new_signature: Optional[str] = None
    declarative_notice: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "file_path": self.file_path,
            "brick_id": self.brick_id,
            "dirty_brick_id": self.dirty_brick_id,
            "invalidated_brick_ids": list(self.invalidated_brick_ids),
            "stale_claim_ids": list(self.stale_claim_ids),
            "preserved_bricks_pct": round(self.preserved_bricks_pct, 2),
            "cosmetic": self.cosmetic,
            "old_ast_hash": self.old_ast_hash,
            "new_ast_hash": self.new_ast_hash,
            "ast_ms": round(self.ast_ms, 4),
            "lang": self.lang,
            "classification": self.classification,
            "changed_symbols": list(self.changed_symbols),
            "new_signature": self.new_signature,
            "declarative_notice": self.declarative_notice,
        }


def _fast_whitespace_comment_equal(old_src: str, new_src: str, lang: str) -> bool:
    """Ultra-fast exact/whitespace-comment pre-filter before full AST parsing (fail-closed)."""
    if old_src == new_src:
        return True
    if lang != "python":
        return False
    # Never fast-path if multiline string quotes appear anywhere (comments inside strings matter!)
    if '"""' in old_src or "'''" in old_src or '"""' in new_src or "'''" in new_src:
        return False
    old_lines = [ln.rstrip() for ln in old_src.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    new_lines = [ln.rstrip() for ln in new_src.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return old_lines == new_lines


class WorkspaceCoWTracker:
    """Live workspace AST-CoW edit tracker backed by `HippocampalIndex`."""

    def __init__(
        self,
        hippocampal_index: HippocampalIndex,
        *,
        skip_cosmetic: bool = True,
        strip_docstrings: bool = True,
        alpha_rename_locals: bool = True,
    ) -> None:
        self.hippocampal_index = hippocampal_index
        self.skip_cosmetic = bool(skip_cosmetic)
        self.strip_docstrings = bool(strip_docstrings)
        self.alpha_rename_locals = bool(alpha_rename_locals)
        self._lock = threading.RLock()
        self._source_cache: dict[str, str] = {}
        self._hash_cache: dict[str, str] = {}
        self._digest_cache: dict[str, FileDigest] = {}
        self._file_revs: dict[str, int] = {}
        self._total_edits: int = 0
        self._cosmetic_skipped: int = 0
        self._semantic_refreshed: int = 0
        self._total_ast_ms: float = 0.0
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=256)

    def set_skip_cosmetic(self, enabled: bool) -> None:
        with self._lock:
            self.skip_cosmetic = bool(enabled)

    def seed_source(
        self,
        file_path: str,
        source: str,
        *,
        brick_id: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> str:
        """Record baseline source + canonical AST hash for a file/brick before edits."""
        norm_fp = normalize_rel_path(file_path)
        eff_lang = _infer_lang_from_path(norm_fp, lang)
        h = canonical_ast_hash(
            source,
            lang=eff_lang,
            strip_docstrings=self.strip_docstrings,
            alpha_rename_locals=self.alpha_rename_locals,
        )
        key = norm_fp or str(brick_id or "")
        digest_path = norm_fp or (f"{brick_id}.py" if eff_lang == "python" else str(brick_id or "unknown"))
        fdigest = compute_file_digest(digest_path, str(source))
        with self._lock:
            if key:
                self._source_cache[key] = str(source)
                self._hash_cache[key] = h
                self._digest_cache[key] = fdigest
                self._file_revs.setdefault(key, 1)
            if brick_id:
                self._source_cache[f"brick:{brick_id}"] = str(source)
                self._hash_cache[f"brick:{brick_id}"] = h
                self._digest_cache[f"brick:{brick_id}"] = fdigest
        return h

    def process_file_edit(
        self,
        file_path: str,
        new_source: str,
        *,
        brick_id: Optional[str] = None,
        old_source: Optional[str] = None,
        lang: Optional[str] = None,
        skip_cosmetic: Optional[bool] = None,
        reason: str = "workspace_file_edit",
    ) -> CoWEvent:
        """Evaluate an edit via `canonical_ast_hash` / `mark_stale_if_semantic()`.

        Returns a `CoWEvent` with:
          - `action="skip_cosmetic"` when the edit preserves canonical AST semantics
            (and `skip_cosmetic` is enabled), preserving 100% of active KV bricks.
          - `action="refresh_single_brick"` when semantics changed, methylating ONLY
            the affected brick(s) + linked L3 claims while preserving all other bricks.
        """
        norm_fp = normalize_rel_path(file_path)
        eff_bid = str(brick_id).strip() if brick_id else None
        eff_lang = _infer_lang_from_path(norm_fp, lang)
        eff_skip = self.skip_cosmetic if skip_cosmetic is None else bool(skip_cosmetic)
        cache_key = norm_fp or (f"brick:{eff_bid}" if eff_bid else "")

        t0 = time.perf_counter()
        with self._lock:
            # Resolve baseline source/hash/3-hash behavioral digest
            digest_path = norm_fp or (f"{eff_bid}.py" if eff_lang == "python" else str(eff_bid or "unknown"))
            prev_digest: Optional[FileDigest] = None
            if old_source is not None:
                pre_src = str(old_source)
                old_hash = canonical_ast_hash(
                    pre_src,
                    lang=eff_lang,
                    strip_docstrings=self.strip_docstrings,
                    alpha_rename_locals=self.alpha_rename_locals,
                )
                prev_digest = compute_file_digest(digest_path, pre_src)
            else:
                pre_src = self._source_cache.get(cache_key)
                if pre_src is None and eff_bid:
                    pre_src = self._source_cache.get(f"brick:{eff_bid}")
                old_hash = self._hash_cache.get(cache_key, "")
                if not old_hash and eff_bid:
                    old_hash = self._hash_cache.get(f"brick:{eff_bid}", "")
                if not old_hash and eff_bid:
                    rec = self.hippocampal_index.get_brick(eff_bid)
                    if rec is not None and rec.canonical_ast_sha:
                        old_hash = rec.canonical_ast_sha
                prev_digest = self._digest_cache.get(cache_key)
                if prev_digest is None and eff_bid:
                    prev_digest = self._digest_cache.get(f"brick:{eff_bid}")
                if prev_digest is None and pre_src is not None:
                    prev_digest = compute_file_digest(digest_path, pre_src)

            new_src = str(new_source or "")
            fast_cosmetic = pre_src is not None and _fast_whitespace_comment_equal(pre_src, new_src, eff_lang)
            if fast_cosmetic and old_hash:
                new_hash = old_hash
                new_digest = prev_digest if prev_digest is not None else compute_file_digest(digest_path, new_src)
                classification = "COSMETIC_SILENT"
                changed_symbols: tuple[str, ...] = ()
                is_cosmetic = True
            else:
                new_hash = canonical_ast_hash(
                    new_src,
                    lang=eff_lang,
                    strip_docstrings=self.strip_docstrings,
                    alpha_rename_locals=self.alpha_rename_locals,
                )
                if prev_digest is not None and pre_src is not None:
                    new_digest = update_file_digest_incremental(prev_digest, pre_src, new_src)
                    bd_diff = classify_file_change(prev_digest, new_digest)
                    bd_cls = str(bd_diff.get("classification") or "BODY_UNKNOWN")
                    changed_symbols = tuple(sorted((bd_diff.get("symbol_changes") or {}).keys()))
                else:
                    new_digest = compute_file_digest(digest_path, new_src)
                    bd_cls = "COSMETIC_SILENT" if (old_hash and old_hash == new_hash) else "SIGNATURE_BREAKING"
                    changed_symbols = ()

                hash_same = bool(old_hash and old_hash == new_hash)
                # Combine 3-hash behavioral digest + canonical_ast_hash (honoring alpha_rename_locals when contract & sig match)
                if bd_cls == "COSMETIC_SILENT":
                    is_cosmetic = True
                    classification = "COSMETIC_SILENT"
                    changed_symbols = ()
                elif hash_same and self.alpha_rename_locals and bd_cls == "BODY_UNKNOWN":
                    is_cosmetic = True
                    classification = "COSMETIC_SILENT"
                    changed_symbols = ()
                else:
                    is_cosmetic = False
                    classification = bd_cls if bd_cls != "COSMETIC_SILENT" else "BODY_UNKNOWN"

            total_bricks = int(self.hippocampal_index.stats().get("total_bricks", 0))

            invalidated_ids: tuple[str, ...] = ()
            stale_claims: tuple[str, ...] = ()
            dirty_bid: Optional[str] = None
            new_signature: Optional[str] = None
            declarative_notice: Optional[str] = None
            action: str

            if is_cosmetic and eff_skip:
                action = "skip_cosmetic"
                preserved_pct = 100.0
            else:
                action = "refresh_single_brick"
                rev = self._file_revs.get(cache_key, 1) + 1
                if cache_key:
                    self._file_revs[cache_key] = rev
                if eff_lang == "python":
                    sym_list = [s for s in changed_symbols if not s.startswith("<")]
                    new_signature = extract_changed_ast_signature(new_src, sym_list or None)
                declarative_notice = format_declarative_tool_notice(
                    path=norm_fp or str(eff_bid or "workspace"),
                    rev=rev,
                    committer="workspace",
                    new_signature=new_signature,
                    blind_mode=(new_signature is None),
                )
                if norm_fp:
                    if pre_src is not None and eff_skip:
                        _semantic, inv = self.hippocampal_index.mark_stale_if_semantic(
                            norm_fp,
                            pre_src,
                            new_src,
                            lang=eff_lang,
                            reason=reason,
                            strip_docstrings=self.strip_docstrings,
                            alpha_rename_locals=self.alpha_rename_locals,
                        )
                        if inv is None:
                            inv = self.hippocampal_index.mark_stale(norm_fp, reason=reason)
                    else:
                        inv = self.hippocampal_index.mark_stale(norm_fp, reason=reason)
                    if inv is not None:
                        invalidated_ids = inv.invalidated_brick_ids
                        stale_claims = inv.stale_claim_ids
                # If caller passed an explicit brick_id not bound to file_path, methylate that brick directly
                if not invalidated_ids and eff_bid:
                    rec = self.hippocampal_index.get_brick(eff_bid)
                    if rec is not None:
                        if rec.file_paths:
                            inv2 = self.hippocampal_index.mark_stale(rec.file_paths[0], reason=reason)
                            invalidated_ids = inv2.invalidated_brick_ids
                            stale_claims = inv2.stale_claim_ids
                        else:
                            rec.methylated = True
                            rec.methylated_reason = reason
                            rec.methylated_at = time.time()
                            invalidated_ids = (eff_bid,)
                    else:
                        dirty_bid = eff_bid

                if invalidated_ids:
                    dirty_bid = eff_bid if (eff_bid and eff_bid in invalidated_ids) else invalidated_ids[0]
                elif dirty_bid is None:
                    dirty_bid = eff_bid

                denom = max(total_bricks, len(invalidated_ids) or 1)
                affected_n = len(invalidated_ids) if invalidated_ids else (1 if dirty_bid else 0)
                preserved_pct = max(0.0, 100.0 * float(denom - affected_n) / float(denom))

            # Update cached source, hash & 3-hash FileDigest
            if cache_key:
                self._source_cache[cache_key] = new_src
                self._hash_cache[cache_key] = new_hash
                self._digest_cache[cache_key] = new_digest
            if eff_bid:
                self._source_cache[f"brick:{eff_bid}"] = new_src
                self._hash_cache[f"brick:{eff_bid}"] = new_hash
                self._digest_cache[f"brick:{eff_bid}"] = new_digest

            ast_ms = (time.perf_counter() - t0) * 1000.0
            self._total_edits += 1
            self._total_ast_ms += ast_ms
            if action == "skip_cosmetic":
                self._cosmetic_skipped += 1
            else:
                self._semantic_refreshed += 1

            ev = CoWEvent(
                action=action,
                file_path=norm_fp,
                brick_id=eff_bid,
                dirty_brick_id=dirty_bid,
                invalidated_brick_ids=invalidated_ids,
                stale_claim_ids=stale_claims,
                preserved_bricks_pct=round(preserved_pct, 2),
                cosmetic=is_cosmetic,
                old_ast_hash=old_hash,
                new_ast_hash=new_hash,
                ast_ms=round(ast_ms, 4),
                lang=eff_lang,
                classification=classification,
                changed_symbols=changed_symbols,
                new_signature=new_signature,
                declarative_notice=declarative_notice,
            )
            self._recent_events.append(ev.to_dict())
            return ev

    def summary(self) -> dict[str, Any]:
        with self._lock:
            tot = self._total_edits
            skip_rate = (float(self._cosmetic_skipped) / float(tot)) if tot > 0 else 0.0
            mean_ms = (self._total_ast_ms / float(tot)) if tot > 0 else 0.0
            return {
                "skip_cosmetic_enabled": self.skip_cosmetic,
                "total_edits": tot,
                "cosmetic_skipped": self._cosmetic_skipped,
                "semantic_refreshed": self._semantic_refreshed,
                "skip_rate": round(skip_rate, 4),
                "mean_ast_ms": round(mean_ms, 4),
                "tracked_entries": len(self._hash_cache),
                "recent_events": list(self._recent_events)[-20:],
            }


# ---------------------------------------------------------------------------
# 2. 75%-Fill Context Watchdog & Residual Delta-Harvesting Manager
# ---------------------------------------------------------------------------

CHRONO_LEDGER_SYSTEM_PROMPT: str = (
    "You are a precision episodic memory consolidator for an AI agent. "
    "Produce strictly chronological, append-only state-transition ledgers preserving exact "
    "file paths, symbols, commands, numbers, dates, overrides, and rejected hypotheses."
)

RESIDUAL_DELTA_SYSTEM_PROMPT: str = (
    "You are a contrastive memory auditor executing Residual Delta-Harvesting "
    "(Δ_goodies = Scout(raw_episode | already_captured = L3_base)). "
    "Output ONLY facts, overrides, verbatim literals, or dead-ends missing from or "
    "contradicted by L3_base. Never repeat what is already captured accurately."
)

SUBAGENT_HARVEST_SYSTEM_PROMPT: str = (
    "You are a subagent-close delta harvester merging worker discoveries into a parent "
    "agent's L3 memory state. Extract ONLY net-new verified findings, code/data mutations, "
    "exact paths/line numbers, state overrides, and ruled-out dead-ends absent from parent L3."
)


def build_chrono_ledger_wrap_prompt(
    *,
    episode_label: str = "active_session",
    existing_l3_ledger: str = "",
) -> str:
    """Build the Chronological State-Transition Ledger Wrap prompt (`L3_chrono_ledger`)."""
    existing_block = ""
    if str(existing_l3_ledger or "").strip():
        existing_block = (
            "### Prior Chronological Ledger Snapshot (preserve and extend chronologically):\n"
            f"{existing_l3_ledger.strip()}\n\n"
        )
    return (
        f"[Context Lifecycle Wrap — Episode: {episode_label}]\n\n"
        f"{existing_block}"
        "Context utilization has reached the deliberate reset threshold (>= 75%). "
        "Distill the complete active episode into a strictly chronological, append-only "
        "**State-Transition Ledger** wrapped inside `<ledger>` and `</ledger>` tags so a fresh "
        "clean-KV session can resume immediately without losing precision:\n\n"
        "1. **Global Scope & Active Goal State**: Exact workspace paths, branch, active objectives, "
        "open constraints, and verified test/build baselines.\n"
        "2. **Chronological Append-Only Event Log**: Walk sequentially from earliest action to latest. "
        "Log exact timestamps/turns, files inspected or edited, symbol names, commands, parameters, "
        "numerical metrics, and concrete outcomes.\n"
        "3. **Explicit State Overrides & Supersessions**: Whenever a decision, hypothesis, config, "
        "or value changed over time, record:\n"
        "   `[Turn t] <entity/state> changed from <old_A> -> <new_B>, superseding [Turn t0]`.\n"
        "4. **Rejected Hypotheses, Failed Dead-Ends & Negative Constraints**: Explicitly retain "
        "failed attempts, ruled-out paths, invariants, and 'do not touch' boundaries.\n\n"
        "Be exhaustive, strictly chronological, and preserve verbatim identifiers and numbers."
    )


def build_residual_delta_harvest_prompt(
    l3_base_text: str,
    *,
    episode_label: str = "active_session",
) -> str:
    """Build Dylan's Contrastive Residual Delta-Harvesting prompt:
    `Δ_goodies = Scout(raw_episode | already_captured = L3_base)`.
    """
    base_clean = str(l3_base_text or "").strip() or "(empty — no prior L3 base captured yet)"
    return (
        f"[Contrastive Residual Delta-Harvesting — Episode: {episode_label}]\n\n"
        "You are auditing an existing L3 memory ledger (`L3_base`) against the FULL raw active "
        "episode mounted in KV memory.\n\n"
        "### Existing Captured State (`L3_base` — ALREADY CAPTURED):\n"
        f"{base_clean}\n\n"
        "### Contrastive Residual Delta-Harvesting Instructions (`Δ_goodies`):\n"
        "Compare `L3_base` strictly against the full mounted episode. Output ONLY the exact "
        "operational goodies that are **MISSING, OMITTED, TRUNCATED, BLURRED, OR CONTRADICTED** "
        "by `L3_base`, wrapped inside `<delta_goodies>` and `</delta_goodies>` tags:\n"
        "1. **Missing Segments, Files, Tool Outputs, or Turns** omitted from `L3_base`.\n"
        "2. **Missed State Overrides & Supersessions** in chronological format: "
        "`[Turn t] X changed from A -> B, superseding [Turn t0]`.\n"
        "3. **Dropped Verbatim Literals**: Exact file paths, line numbers, SHA prefixes, "
        "config keys, numbers, error codes, commands, and numerical metrics.\n"
        "4. **Rejected Hypotheses, Failed Dead-Ends & Direct Corrections** where `L3_base` erred.\n\n"
        "Do NOT repeat facts already captured accurately in `L3_base`. Emit pure residual signal."
    )


@dataclass(frozen=True)
class ResetDecision:
    """Result of `ContextLifecycleManager.check_context_fill(...)`."""

    should_reset: bool
    severity: str  # "ok" | "recommend_reset" | "urgent_reset"
    current_tokens: int
    window_tokens: int
    fill_ratio: float
    fill_threshold: float
    remaining_tokens: int
    max_tokens: int
    chrono_ledger_prompt: Optional[str] = None
    residual_delta_prompt: Optional[str] = None
    chrono_ledger_request: Optional[dict[str, Any]] = None
    residual_delta_request: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_reset": self.should_reset,
            "severity": self.severity,
            "current_tokens": self.current_tokens,
            "window_tokens": self.window_tokens,
            "fill_ratio": round(self.fill_ratio, 6),
            "fill_threshold": round(self.fill_threshold, 6),
            "remaining_tokens": self.remaining_tokens,
            "max_tokens": self.max_tokens,
            "chrono_ledger_prompt": self.chrono_ledger_prompt,
            "residual_delta_prompt": self.residual_delta_prompt,
            "chrono_ledger_request": self.chrono_ledger_request,
            "residual_delta_request": self.residual_delta_request,
        }


@dataclass(frozen=True)
class SubagentHarvestPlan:
    """Structured prompt + compliant 256k request payload for Subagent-Close Delta Harvesting."""

    subagent_role: str
    max_tokens: int
    prompt: str
    request_payload: dict[str, Any]
    parent_l3_chars: int
    subagent_summary_chars: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "subagent_role": self.subagent_role,
            "max_tokens": self.max_tokens,
            "prompt": self.prompt,
            "request_payload": self.request_payload,
            "parent_l3_chars": self.parent_l3_chars,
            "subagent_summary_chars": self.subagent_summary_chars,
        }


class ContextLifecycleManager:
    """75%-Fill Context Watchdog, Chronological Ledger Wrapper & Subagent-Close Delta Harvester."""

    def __init__(
        self,
        *,
        fill_threshold: float = DEFAULT_RESET_FILL_THRESHOLD,
        urgent_threshold: float = DEFAULT_URGENT_RESET_FILL_THRESHOLD,
        default_max_tokens: int = DEFAULT_GATEWAY_MAX_TOKENS,
    ) -> None:
        self.fill_threshold = self._validate_ratio(fill_threshold, "fill_threshold")
        self.urgent_threshold = max(self.fill_threshold, self._validate_ratio(urgent_threshold, "urgent_threshold"))
        self.default_max_tokens = _enforce_thinking_max_tokens(default_max_tokens)

    @staticmethod
    def _validate_ratio(val: float, name: str) -> float:
        f = float(val)
        if not math.isfinite(f) or f <= 0.0 or f >= 1.0:
            raise ValueError(f"{name} must be strictly between 0 and 1 (got {val!r})")
        return f

    def set_fill_threshold(self, threshold: float) -> None:
        self.fill_threshold = self._validate_ratio(threshold, "fill_threshold")
        if self.urgent_threshold < self.fill_threshold:
            self.urgent_threshold = min(0.95, self.fill_threshold + 0.10)

    def check_context_fill(
        self,
        current_tokens: int,
        window_tokens: int,
        *,
        l3_ledger: str = "",
        episode_label: str = "active_session",
        fill_threshold: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> ResetDecision:
        """Evaluate context fill ratio against the 75% soft-reset watchdog threshold.

        When `current_tokens / window_tokens >= fill_threshold`, returns `should_reset=True`
        along with both ready-to-execute Chronological Ledger Wrap (`L3_chrono_ledger`) and
        Contrastive Residual Delta-Harvesting (`Δ_goodies`) prompts + 256k-enforced payloads.
        """
        cur = max(0, int(current_tokens))
        win = int(window_tokens)
        if win <= 0:
            raise ValueError(f"window_tokens must be positive (got {window_tokens})")
        eff_thresh = self.fill_threshold if fill_threshold is None else self._validate_ratio(fill_threshold, "fill_threshold")
        eff_max_tokens = _enforce_thinking_max_tokens(
            self.default_max_tokens if max_tokens is None else max_tokens
        )
        ratio = float(cur) / float(win)
        remaining = max(0, win - cur)
        triggered = ratio >= eff_thresh
        if ratio >= self.urgent_threshold:
            severity = "urgent_reset"
        elif triggered:
            severity = "recommend_reset"
        else:
            severity = "ok"

        if not triggered:
            return ResetDecision(
                should_reset=False,
                severity=severity,
                current_tokens=cur,
                window_tokens=win,
                fill_ratio=ratio,
                fill_threshold=eff_thresh,
                remaining_tokens=remaining,
                max_tokens=eff_max_tokens,
            )

        chrono_prompt = build_chrono_ledger_wrap_prompt(
            episode_label=episode_label,
            existing_l3_ledger=l3_ledger,
        )
        delta_prompt = build_residual_delta_harvest_prompt(
            l3_ledger,
            episode_label=episode_label,
        )
        chrono_req = _build_inference_request_payload(
            system_prompt=CHRONO_LEDGER_SYSTEM_PROMPT,
            user_prompt=chrono_prompt,
            purpose="l3_chrono_ledger_wrap",
            max_tokens=eff_max_tokens,
            model=model,
        )
        delta_req = _build_inference_request_payload(
            system_prompt=RESIDUAL_DELTA_SYSTEM_PROMPT,
            user_prompt=delta_prompt,
            purpose="l3_residual_delta_harvest",
            max_tokens=eff_max_tokens,
            model=model,
        )
        return ResetDecision(
            should_reset=True,
            severity=severity,
            current_tokens=cur,
            window_tokens=win,
            fill_ratio=ratio,
            fill_threshold=eff_thresh,
            remaining_tokens=remaining,
            max_tokens=eff_max_tokens,
            chrono_ledger_prompt=chrono_prompt,
            residual_delta_prompt=delta_prompt,
            chrono_ledger_request=chrono_req,
            residual_delta_request=delta_req,
        )

    def build_subagent_harvest_prompt(
        self,
        parent_l3_state: str,
        subagent_trace_summary: str,
        *,
        subagent_role: str = "worker",
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> SubagentHarvestPlan:
        """Build a Subagent-Close Delta Harvester prompt & 256k request payload.

        Ensures closing worker discoveries merge cleanly into parent `L3` state without
        duplicating already-captured parent facts or dropping exact file/line evidence.
        """
        eff_max_tokens = _enforce_thinking_max_tokens(
            self.default_max_tokens if max_tokens is None else max_tokens
        )
        p_l3 = str(parent_l3_state or "").strip()
        s_sum = str(subagent_trace_summary or "").strip()
        role = str(subagent_role or "worker").strip() or "worker"

        prompt = (
            f"[Subagent-Close Delta Harvester — Role: {role}]\n\n"
            "A delegated subagent has completed its task. Merge ONLY its net-new verified "
            "discoveries into the parent agent's L3 memory state using contrastive residual "
            "harvesting (`Δ_subagent = Harvest(subagent_output | already_in = parent_L3)`).\n\n"
            "### Parent Current L3 Memory State (ALREADY KNOWN):\n"
            f"{p_l3 or '(empty parent L3)'}\n\n"
            "### Closing Subagent Findings / Trace Summary:\n"
            f"{s_sum or '(empty subagent summary)'}\n\n"
            "### Output Requirements:\n"
            "Wrap your mergeable delta inside `<subagent_delta>` and `</subagent_delta>` tags:\n"
            "1. **Net-New Verified Facts & Artifacts**: Exact file paths, line ranges, symbols, "
            "commits/SHAs, measurements, and test counts not already in Parent L3.\n"
            "2. **State Mutations & Overrides**: Any parent assumptions invalidated or superseded "
            "by the subagent (`<field> old -> new`).\n"
            "3. **Failed Attempts, Blockers & Negative Constraints**: Dead-ends encountered so "
            "neither parent nor sibling subagents repeat them.\n"
            "4. **Open Follow-Ups / Handoff Items**: Concrete remaining actions, if any.\n\n"
            "Do NOT repeat parent L3 entries unchanged. Preserve exact verbatim identifiers."
        )
        req = _build_inference_request_payload(
            system_prompt=SUBAGENT_HARVEST_SYSTEM_PROMPT,
            user_prompt=prompt,
            purpose="subagent_close_delta_harvest",
            max_tokens=eff_max_tokens,
            model=model,
        )
        return SubagentHarvestPlan(
            subagent_role=role,
            max_tokens=eff_max_tokens,
            prompt=prompt,
            request_payload=req,
            parent_l3_chars=len(p_l3),
            subagent_summary_chars=len(s_sum),
        )


# ---------------------------------------------------------------------------
# 2b. Probe 5.5a: Incremental Single-Brick L3 Concept-Map Patching
# ---------------------------------------------------------------------------

INCREMENTAL_L3_PATCH_SYSTEM_PROMPT: str = (
    "You are a precision single-brick L3 concept-map patcher. "
    "Update ONLY the section for the edited file using contrastive Δ_goodies against its "
    "prior L3 section. Preserve exact post-edit literals, numeric constants, function signatures, "
    "and behavioral contracts; never fabricate or alter untouched files."
)

DEFAULT_MAX_IMPACT_SUMMARY_TOKENS: int = 350
_L3_SECTION_TAG_RE = re.compile(r"<l3_section>\s*(.*?)\s*</l3_section>", re.S | re.I)
_CROSS_BRICK_STOP_SYMS: frozenset[str] = frozenset({
    "init", "main", "test", "tests", "utils", "common", "base", "core", "config",
    "self", "cls", "args", "kwargs", "none", "true", "false", "return", "pass",
})


def _estimate_compact_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class CrossBrickImpactEntry:
    """Single untouched brick/file referencing symbols mutated in the changed file."""

    brick_id: str
    file_path: str
    imported_symbols: tuple[str, ...]
    called_or_referenced_symbols: tuple[str, ...]
    ref_count: int
    sample_lines: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "brick_id": self.brick_id,
            "file_path": self.file_path,
            "imported_symbols": list(self.imported_symbols),
            "called_or_referenced_symbols": list(self.called_or_referenced_symbols),
            "ref_count": self.ref_count,
            "sample_lines": list(self.sample_lines),
        }


@dataclass(frozen=True)
class CrossBrickDependencyReport:
    """Phase 5.5a-v2 static AST cross-brick dependency impact report (`<= 350` tokens)."""

    changed_file: str
    mutated_symbols: tuple[str, ...]
    impacted_bricks: tuple[CrossBrickImpactEntry, ...]
    untouched_bricks_scanned: int
    total_cross_brick_refs: int
    impact_summary: str
    est_tokens: int
    max_summary_tokens: int
    scan_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed_file": self.changed_file,
            "mutated_symbols": list(self.mutated_symbols),
            "impacted_bricks": [e.to_dict() for e in self.impacted_bricks],
            "untouched_bricks_scanned": self.untouched_bricks_scanned,
            "total_cross_brick_refs": self.total_cross_brick_refs,
            "impact_summary": self.impact_summary,
            "est_tokens": self.est_tokens,
            "max_summary_tokens": self.max_summary_tokens,
            "scan_ms": round(self.scan_ms, 4),
        }


def _ast_top_level_symbol_dumps(source: str) -> dict[str, str]:
    """Extract `{symbol_name: ast.dump(node)}` for top-level defs, classes, and assignments."""
    out: dict[str, str] = {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.Assign):
            dump_val = ast.dump(node, include_attributes=False)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    out[tgt.id] = dump_val
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out[node.target.id] = ast.dump(node, include_attributes=False)
    return out


def _extract_mutated_symbols_ast(
    changed_file: str,
    new_source: str,
    *,
    old_source: Optional[str] = None,
    changed_symbols: Optional[Sequence[str]] = None,
) -> list[str]:
    """Identify mutated or exported symbols in `changed_file` via pure-stdlib Python `ast`."""
    syms: list[str] = []
    if changed_symbols:
        for s in changed_symbols:
            clean = str(s or "").strip()
            if clean and not clean.startswith("<") and clean not in syms:
                syms.append(clean)

    new_dumps = _ast_top_level_symbol_dumps(new_source)
    if old_source is not None:
        old_dumps = _ast_top_level_symbol_dumps(old_source)
        for name in sorted(set(old_dumps) | set(new_dumps)):
            if old_dumps.get(name) != new_dumps.get(name) and name not in syms:
                syms.append(name)

    if not syms:
        for name in new_dumps:
            if not name.startswith("__") and name not in syms:
                syms.append(name)

    stem = Path(changed_file).stem
    if stem and len(stem) >= 3 and stem.lower() not in _CROSS_BRICK_STOP_SYMS and stem not in syms:
        syms.append(stem)
    return syms


def _scan_single_brick_ast(
    source: str,
    *,
    target_symbols: Sequence[str],
    module_stem: str,
    dotted_module: str,
) -> tuple[list[str], list[str], int, list[str]]:
    """Inspect a sibling Python brick via `ast` for imports, calls, and references to `target_symbols`."""
    target_set = set(target_symbols)
    lines = source.splitlines()
    imported: list[str] = []
    referenced: list[str] = []
    sample_lines: list[str] = []
    ref_count = 0

    def _add_line(lineno: int) -> None:
        if 1 <= lineno <= len(lines) and len(sample_lines) < 3:
            txt = lines[lineno - 1].strip()
            if txt and len(txt) <= 120 and txt not in sample_lines:
                sample_lines.append(txt)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Safe regex fallback for non-Python or partially edited files
        for sym in target_symbols:
            if len(sym) < 2:
                continue
            pat = re.compile(r"\b" + re.escape(sym) + r"\b")
            hits = 0
            for idx, ln in enumerate(lines, start=1):
                if pat.search(ln):
                    hits += 1
                    _add_line(idx)
            if hits > 0:
                ref_count += hits
                if sym not in referenced:
                    referenced.append(sym)
        return imported, referenced, ref_count, sample_lines

    alias_to_target: dict[str, str] = {}
    mod_aliases: set[str] = set()
    stem_tokens = {module_stem} if module_stem else set()
    if dotted_module:
        stem_tokens.add(dotted_module)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if (alias.name in stem_tokens) or (parts and parts[-1] == module_stem):
                    local = alias.asname or parts[-1]
                    mod_aliases.add(local)
                    if module_stem and module_stem not in imported:
                        imported.append(module_stem)
                    ref_count += 1
                    _add_line(getattr(node, "lineno", 0))
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            mod_parts = mod.split(".") if mod else []
            from_changed_mod = bool(
                module_stem and (mod == dotted_module or (mod_parts and mod_parts[-1] == module_stem))
            )
            for alias in node.names:
                orig = alias.name
                local = alias.asname or orig
                if orig == "*" and from_changed_mod:
                    if module_stem not in imported:
                        imported.append(module_stem)
                    ref_count += 1
                    _add_line(getattr(node, "lineno", 0))
                elif orig in target_set or from_changed_mod:
                    canonical = orig if orig in target_set else orig
                    if canonical not in imported:
                        imported.append(canonical)
                    alias_to_target[local] = canonical
                    ref_count += 1
                    _add_line(getattr(node, "lineno", 0))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            hit_sym: Optional[str] = None
            if isinstance(fn, ast.Name):
                if fn.id in alias_to_target:
                    hit_sym = alias_to_target[fn.id]
                elif fn.id in target_set:
                    hit_sym = fn.id
            elif isinstance(fn, ast.Attribute):
                if fn.attr in target_set:
                    hit_sym = fn.attr
                elif isinstance(fn.value, ast.Name) and fn.value.id in mod_aliases:
                    hit_sym = fn.attr
            if hit_sym:
                if hit_sym not in referenced:
                    referenced.append(hit_sym)
                ref_count += 1
                _add_line(getattr(node, "lineno", 0))
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in mod_aliases:
                if node.attr in target_set or node.attr not in referenced:
                    if node.attr not in referenced:
                        referenced.append(node.attr)
                    ref_count += 1
                    _add_line(getattr(node, "lineno", 0))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            hit_sym = alias_to_target.get(node.id) or (node.id if node.id in target_set else None)
            if hit_sym:
                if hit_sym not in referenced:
                    referenced.append(hit_sym)
                ref_count += 1
                _add_line(getattr(node, "lineno", 0))

    return imported, referenced, ref_count, sample_lines


def _truncate_impact_summary(lines: list[str], max_tokens: int) -> tuple[str, int]:
    """Assemble `<cross_brick_impact>` text strictly within `<= max_tokens`."""
    open_tag = "<cross_brick_impact>"
    close_tag = "</cross_brick_impact>"
    max_chars = max(64, int(max_tokens) * 4)

    kept: list[str] = [open_tag]
    for ln in lines:
        cand = "\n".join(kept + [ln, close_tag])
        if len(cand) <= max_chars:
            kept.append(ln)
        else:
            break
    kept.append(close_tag)
    text = "\n".join(kept)
    if len(text) > max_chars:
        inner_budget = max(16, max_chars - len(open_tag) - len(close_tag) - 6)
        body = "\n".join(lines)[:inner_budget].rstrip()
        text = f"{open_tag}\n{body}...\n{close_tag}"
    return text, _estimate_compact_tokens(text)


def scan_cross_brick_dependencies(
    changed_file: str,
    new_source: str,
    other_bricks: Mapping[str, str] | Sequence[Mapping[str, Any]],
    *,
    old_source: Optional[str] = None,
    changed_symbols: Optional[Sequence[str]] = None,
    max_summary_tokens: int = DEFAULT_MAX_IMPACT_SUMMARY_TOKENS,
) -> CrossBrickDependencyReport:
    """Phase 5.5a-v2 pure-stdlib Python AST cross-brick dependency impact scanner.

    Identifies which sibling bricks/files import or call symbols mutated in `changed_file`
    and emits a compact `<cross_brick_impact>` summary (`<= max_summary_tokens`, default 350)
    ready to feed into `incremental_patch_l3_section`.
    """
    t0 = time.perf_counter()
    norm_changed = normalize_rel_path(changed_file) or str(changed_file or "").strip()
    changed_path = Path(norm_changed)
    module_stem = changed_path.stem
    dotted_module = ".".join(changed_path.with_suffix("").parts)

    mutated_syms = _extract_mutated_symbols_ast(
        norm_changed,
        str(new_source or ""),
        old_source=old_source,
        changed_symbols=changed_symbols,
    )

    brick_items: list[tuple[str, str, str]] = []
    if isinstance(other_bricks, Mapping):
        for key, src in other_bricks.items():
            fp = normalize_rel_path(str(key)) or str(key)
            brick_items.append((fp, fp, str(src or "")))
    else:
        for idx, item in enumerate(other_bricks):
            fp = normalize_rel_path(str(item.get("file_path") or item.get("path") or "")) or f"brick_{idx}"
            bid = str(item.get("brick_id") or fp)
            src = str(item.get("source") if "source" in item else item.get("text", ""))
            brick_items.append((bid, fp, src))

    impacted: list[CrossBrickImpactEntry] = []
    scanned = 0
    total_refs = 0
    for bid, fp, src in brick_items:
        if fp == norm_changed or bid == norm_changed:
            continue
        scanned += 1
        imp_syms, ref_syms, r_cnt, samples = _scan_single_brick_ast(
            src,
            target_symbols=mutated_syms,
            module_stem=module_stem,
            dotted_module=dotted_module,
        )
        if r_cnt > 0:
            total_refs += r_cnt
            impacted.append(
                CrossBrickImpactEntry(
                    brick_id=bid,
                    file_path=fp,
                    imported_symbols=tuple(imp_syms),
                    called_or_referenced_symbols=tuple(ref_syms),
                    ref_count=r_cnt,
                    sample_lines=tuple(samples),
                )
            )

    impacted.sort(key=lambda e: (-e.ref_count, e.file_path))
    scan_ms = (time.perf_counter() - t0) * 1000.0

    sym_preview = ", ".join(f"`{s}`" for s in mutated_syms[:8]) if mutated_syms else "(none)"
    body_lines: list[str] = [
        f"Changed: `{norm_changed}` | Mutated/Exported: {sym_preview}",
        f"Scanned {scanned} sibling bricks -> {len(impacted)} impacted ({total_refs} refs).",
    ]
    if impacted:
        for entry in impacted:
            syms_used = list(dict.fromkeys(list(entry.imported_symbols) + list(entry.called_or_referenced_symbols)))
            sym_list = ", ".join(f"`{s}`" for s in syms_used[:6])
            line = f"- `{entry.file_path}` ({entry.ref_count} refs): {sym_list}"
            if entry.sample_lines:
                line += f" | e.g. `{entry.sample_lines[0][:80]}`"
            body_lines.append(line)
        body_lines.append(
            "Blast radius: downstream callers above inherit updated post-edit contracts from this single-brick patch."
        )
    else:
        body_lines.append(
            "Blast radius: localized to changed file; zero sibling bricks import or call mutated symbols."
        )

    eff_cap = max(32, int(max_summary_tokens))
    summary_text, est_toks = _truncate_impact_summary(body_lines, eff_cap)

    return CrossBrickDependencyReport(
        changed_file=norm_changed,
        mutated_symbols=tuple(mutated_syms),
        impacted_bricks=tuple(impacted),
        untouched_bricks_scanned=scanned,
        total_cross_brick_refs=total_refs,
        impact_summary=summary_text,
        est_tokens=est_toks,
        max_summary_tokens=eff_cap,
        scan_ms=round(scan_ms, 4),
    )


def _extract_l3_section(concept_map_md: str, norm_path: str) -> str:
    start_mark = f"<!-- l3-brick: {norm_path} -->"
    end_mark = f"<!-- /l3-brick: {norm_path} -->"
    s_idx = concept_map_md.find(start_mark)
    if s_idx != -1:
        e_idx = concept_map_md.find(end_mark, s_idx + len(start_mark))
        if e_idx != -1:
            return concept_map_md[s_idx + len(start_mark) : e_idx].strip()
    return ""


def splice_l3_concept_map_section(
    concept_map_md: str,
    file_path: str,
    new_section_body: str,
) -> str:
    """Splice ONLY `file_path`'s fenced section in `l3_concept_map.md` (0 mutation on sibling bricks)."""
    norm_path = normalize_rel_path(file_path) or str(file_path or "").strip()
    body = str(new_section_body or "").strip()
    start_mark = f"<!-- l3-brick: {norm_path} -->"
    end_mark = f"<!-- /l3-brick: {norm_path} -->"
    fenced = f"{start_mark}\n## {norm_path}\n{body}\n{end_mark}" if not body.startswith(f"## {norm_path}") else f"{start_mark}\n{body}\n{end_mark}"

    base = str(concept_map_md or "")
    s_idx = base.find(start_mark)
    if s_idx != -1:
        e_idx = base.find(end_mark, s_idx + len(start_mark))
        if e_idx != -1:
            updated = base[:s_idx] + fenced + base[e_idx + len(end_mark) :]
            return updated if updated.endswith("\n") else (updated + "\n")

    if base.strip():
        return base.rstrip() + "\n\n" + fenced + "\n"
    return "# L3 Concept Map\n\n" + fenced + "\n"


def build_incremental_l3_patch_prompt(
    file_path: str,
    old_section: str,
    new_source: str,
    *,
    classification: str = "SIGNATURE_BREAKING",
    new_signature: Optional[str] = None,
    cross_brick_impact: Optional[str | CrossBrickDependencyReport] = None,
    max_tokens: int = DEFAULT_GATEWAY_MAX_TOKENS,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Build a 1-brick contrastive Δ_goodies L3 patch prompt + 256k-enforced payload (Probe 5.5a / 5.5a-v2)."""
    norm_path = normalize_rel_path(file_path) or str(file_path or "").strip()
    eff_max = _enforce_thinking_max_tokens(max_tokens)
    sig_line = f"Updated AST signature: `{new_signature}`\n" if new_signature else ""
    prior_block = old_section.strip() or "(no prior L3 section recorded for this file)"
    impact_str = (
        cross_brick_impact.impact_summary
        if isinstance(cross_brick_impact, CrossBrickDependencyReport)
        else str(cross_brick_impact or "").strip()
    )
    impact_block = (
        f"### Static Cross-Brick Dependency Impact (Untouched Sibling Bricks):\n{impact_str}\n\n"
        if impact_str
        else ""
    )
    user_prompt = (
        f"[Incremental Single-Brick L3 Patch — File: {norm_path} | Diff: {classification}]\n\n"
        f"{sig_line}"
        "### Prior L3 Section (SUPERSEDED where contradicted by new source):\n"
        f"{prior_block}\n\n"
        f"{impact_block}"
        "### Updated File Source (AUTHORITATIVE POST-EDIT GROUND TRUTH):\n"
        f"```\n{str(new_source or '').strip()}\n```\n\n"
        "Emit ONLY the updated concise L3 concept-map section for this single file wrapped inside "
        "`<l3_section>` and `</l3_section>` tags. Preserve exact post-edit literals, numeric values, "
        "constants, function/class signatures, cross-brick downstream impacts, and behavioral invariants. "
        "Drop any stale pre-edit values."
    )
    return _build_inference_request_payload(
        system_prompt=INCREMENTAL_L3_PATCH_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        purpose="l3_incremental_single_brick_patch",
        max_tokens=eff_max,
        model=model,
    )


def _deterministic_l3_section_from_source(
    file_path: str,
    new_source: str,
    *,
    classification: str,
    new_signature: Optional[str],
) -> str:
    """Zero-LLM deterministic AST summary fallback preserving exact post-edit signatures & top-level constants."""
    lines: list[str] = [f"- Last change: `{classification}`"]
    if new_signature:
        lines.append(f"- Signature: `{new_signature}`")
    if file_path.endswith(".py"):
        import ast as _ast

        try:
            tree = _ast.parse(new_source)
            consts: list[str] = []
            defs: list[str] = []
            for node in tree.body:
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                    args = _ast.unparse(node.args)
                    ret = f" -> {_ast.unparse(node.returns)}" if node.returns is not None else ""
                    prefix = "async def " if isinstance(node, _ast.AsyncFunctionDef) else "def "
                    defs.append(f"`{prefix}{node.name}({args}){ret}`")
                elif isinstance(node, _ast.ClassDef):
                    defs.append(f"`class {node.name}`")
                elif isinstance(node, _ast.Assign):
                    val = _ast.unparse(node.value)
                    for t in node.targets:
                        if isinstance(t, _ast.Name) and len(val) <= 80:
                            consts.append(f"`{t.id} = {val}`")
                elif isinstance(node, _ast.AnnAssign) and isinstance(node.target, _ast.Name) and node.value is not None:
                    val = _ast.unparse(node.value)
                    if len(val) <= 80:
                        consts.append(f"`{node.target.id} = {val}`")
            if defs:
                lines.append("- Symbols: " + ", ".join(defs[:12]))
            if consts:
                lines.append("- Constants: " + ", ".join(consts[:12]))
        except SyntaxError:
            pass
    return "\n".join(lines)


def incremental_patch_l3_section(
    concept_map_md: str,
    file_path: str,
    new_source: str,
    *,
    classification: str = "SIGNATURE_BREAKING",
    new_signature: Optional[str] = None,
    patch_fn: Optional[Callable[[dict[str, Any]], str]] = None,
    adapter: Optional[Any] = None,
    other_bricks: Optional[Mapping[str, str] | Sequence[Mapping[str, Any]]] = None,
    old_source: Optional[str] = None,
    changed_symbols: Optional[Sequence[str]] = None,
    cross_brick_impact: Optional[str | CrossBrickDependencyReport] = None,
    max_impact_tokens: int = DEFAULT_MAX_IMPACT_SUMMARY_TOKENS,
    max_tokens: int = DEFAULT_GATEWAY_MAX_TOKENS,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Probe 5.5a / 5.5a-v2: 1-brick contrastive Δ_goodies L3 splice + optional static cross-brick impact."""
    t0 = time.perf_counter()
    norm_path = normalize_rel_path(file_path) or str(file_path or "").strip()
    old_section = _extract_l3_section(str(concept_map_md or ""), norm_path)
    eff_max = _enforce_thinking_max_tokens(max_tokens)

    impact_report: Optional[CrossBrickDependencyReport] = None
    if isinstance(cross_brick_impact, CrossBrickDependencyReport):
        impact_report = cross_brick_impact
    elif other_bricks is not None:
        impact_report = scan_cross_brick_dependencies(
            norm_path,
            new_source,
            other_bricks,
            old_source=old_source,
            changed_symbols=changed_symbols,
            max_summary_tokens=max_impact_tokens,
        )
    eff_impact: Optional[str | CrossBrickDependencyReport] = (
        impact_report if impact_report is not None else cross_brick_impact
    )

    req_payload = build_incremental_l3_patch_prompt(
        norm_path,
        old_section,
        new_source,
        classification=classification,
        new_signature=new_signature,
        cross_brick_impact=eff_impact,
        max_tokens=eff_max,
        model=model,
    )

    mode = "deterministic_ast"
    raw_out = ""
    if patch_fn is not None:
        mode = "custom_patch_fn"
        raw_out = str(patch_fn(req_payload) or "")
    elif adapter is not None:
        from kvlink.os_core.backend_bridge import BackendBridge

        mode = "adapter_llm"
        bridge = BackendBridge(adapter)
        parts: list[str] = []
        for ev in bridge.stream_completion(
            messages=req_payload["messages"],
            brick_ids=None,
            tail_only=False,
            max_tokens=eff_max,
            lane="l3_patch",
        ):
            if ev.get("type") == "content":
                parts.append(str(ev.get("delta") or ""))
        raw_out = "".join(parts)

    m = _L3_SECTION_TAG_RE.search(raw_out)
    section_body = (m.group(1).strip() if m else raw_out.strip())
    if not section_body:
        mode = "deterministic_ast"
        section_body = _deterministic_l3_section_from_source(
            norm_path,
            new_source,
            classification=classification,
            new_signature=new_signature,
        )
        if impact_report is not None:
            section_body = f"{section_body}\n{impact_report.impact_summary}"
        elif isinstance(cross_brick_impact, str) and cross_brick_impact.strip():
            section_body = f"{section_body}\n{cross_brick_impact.strip()}"

    updated_map = splice_l3_concept_map_section(concept_map_md, norm_path, section_body)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    out: dict[str, Any] = {
        "ok": True,
        "file_path": norm_path,
        "classification": classification,
        "new_signature": new_signature,
        "mode": mode,
        "max_tokens": eff_max,
        "section_body": section_body,
        "updated_concept_map": updated_map,
        "elapsed_ms": elapsed_ms,
        "request_payload": req_payload,
    }
    if impact_report is not None:
        out["cross_brick_impact"] = impact_report.to_dict()
    return out


# ---------------------------------------------------------------------------
# 3. Seam 3 Operational Telemetry Hook (`AgentTelemetryLog`)
# ---------------------------------------------------------------------------

class AgentTelemetryLog:
    """Lightweight JSONL operational metrics collector with strict zero-trace-leak schema."""

    def __init__(
        self,
        path: Optional[Path | str] = None,
        *,
        max_memory_events: int = 2048,
    ) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max(16, int(max_memory_events)))
        if self.path is not None and self.path.is_file():
            self._load_existing()

    def _load_existing(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, Mapping):
                    clean = self._sanitize_record(obj)
                    self._events.append(clean)
        except Exception:
            pass

    @staticmethod
    def _sanitize_record(raw: Mapping[str, Any]) -> dict[str, Any]:
        """Strictly whitelist operational metric keys; drop any raw prompt/trace/text keys."""
        rec: dict[str, Any] = {
            "ts": float(raw.get("ts") if raw.get("ts") is not None else time.time()),
            "event_type": str(raw.get("event_type") or "route")[:64],
            "branch_chosen": str(raw["branch_chosen"])[:64] if raw.get("branch_chosen") is not None else None,
            "channel_used": str(raw["channel_used"])[:32] if raw.get("channel_used") is not None else None,
            "idf_margin": round(float(raw["idf_margin"]), 6) if raw.get("idf_margin") is not None else None,
            "sigreg_margin": round(float(raw["sigreg_margin"]), 6) if raw.get("sigreg_margin") is not None else None,
            "ast_cow_skipped": bool(raw["ast_cow_skipped"]) if raw.get("ast_cow_skipped") is not None else None,
            "compose_mode": str(raw["compose_mode"])[:64] if raw.get("compose_mode") is not None else None,
            "prefill_saved_pct": (
                round(float(raw["prefill_saved_pct"]), 2) if raw.get("prefill_saved_pct") is not None else None
            ),
            "reset_triggered": bool(raw["reset_triggered"]) if raw.get("reset_triggered") is not None else None,
            "outcome_ok": bool(raw["outcome_ok"]) if raw.get("outcome_ok") is not None else True,
            "latency_ms": round(float(raw["latency_ms"]), 4) if raw.get("latency_ms") is not None else None,
        }
        return rec

    def record(
        self,
        *,
        event_type: str = "route",
        branch_chosen: Optional[str] = None,
        channel_used: Optional[str] = None,
        idf_margin: Optional[float] = None,
        sigreg_margin: Optional[float] = None,
        ast_cow_skipped: Optional[bool] = None,
        compose_mode: Optional[str] = None,
        prefill_saved_pct: Optional[float] = None,
        reset_triggered: Optional[bool] = None,
        outcome_ok: bool = True,
        latency_ms: Optional[float] = None,
        **_ignored_extra: Any,
    ) -> dict[str, Any]:
        """Append one zero-trace operational telemetry record (extra/trace keys strictly ignored)."""
        entry = self._sanitize_record({
            "ts": time.time(),
            "event_type": event_type,
            "branch_chosen": branch_chosen,
            "channel_used": channel_used,
            "idf_margin": idf_margin,
            "sigreg_margin": sigreg_margin,
            "ast_cow_skipped": ast_cow_skipped,
            "compose_mode": compose_mode,
            "prefill_saved_pct": prefill_saved_pct,
            "reset_triggered": reset_triggered,
            "outcome_ok": outcome_ok,
            "latency_ms": latency_ms,
        })
        with self._lock:
            self._events.append(entry)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return dict(entry)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(1000, int(limit)))
        with self._lock:
            return [dict(e) for e in list(self._events)[-lim:]]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            events = list(self._events)
        n = len(events)
        branches = Counter(e["branch_chosen"] for e in events if e.get("branch_chosen"))
        channels = Counter(e["channel_used"] for e in events if e.get("channel_used"))
        compose_modes = Counter(e["compose_mode"] for e in events if e.get("compose_mode"))

        idf_vals = [float(e["idf_margin"]) for e in events if e.get("idf_margin") is not None]
        sr_vals = [float(e["sigreg_margin"]) for e in events if e.get("sigreg_margin") is not None]
        prefill_vals = [float(e["prefill_saved_pct"]) for e in events if e.get("prefill_saved_pct") is not None]
        cow_vals = [bool(e["ast_cow_skipped"]) for e in events if e.get("ast_cow_skipped") is not None]
        reset_vals = [bool(e["reset_triggered"]) for e in events if e.get("reset_triggered") is not None]
        ok_vals = [bool(e["outcome_ok"]) for e in events if e.get("outcome_ok") is not None]
        lat_vals = [float(e["latency_ms"]) for e in events if e.get("latency_ms") is not None]

        return {
            "total_events": n,
            "branch_counts": dict(branches),
            "channel_counts": dict(channels),
            "compose_mode_counts": dict(compose_modes),
            "mean_idf_margin": round(sum(idf_vals) / len(idf_vals), 4) if idf_vals else 0.0,
            "mean_sigreg_margin": round(sum(sr_vals) / len(sr_vals), 5) if sr_vals else 0.0,
            "mean_prefill_saved_pct": round(sum(prefill_vals) / len(prefill_vals), 2) if prefill_vals else 0.0,
            "ast_cow_edits": len(cow_vals),
            "ast_cow_skipped_count": sum(1 for v in cow_vals if v),
            "ast_cow_skip_rate": round(sum(1 for v in cow_vals if v) / len(cow_vals), 4) if cow_vals else 0.0,
            "reset_checks": len(reset_vals),
            "reset_triggered_count": sum(1 for v in reset_vals if v),
            "outcome_ok_rate": round(sum(1 for v in ok_vals if v) / len(ok_vals), 4) if ok_vals else 1.0,
            "mean_latency_ms": round(sum(lat_vals) / len(lat_vals), 4) if lat_vals else 0.0,
            "schema_fields": sorted(TELEMETRY_ALLOWED_FIELDS),
            "zero_trace_leak_enforced": True,
        }


__all__ = [
    "AgentTelemetryLog",
    "CHRONO_LEDGER_SYSTEM_PROMPT",
    "CoWEvent",
    "ContextLifecycleManager",
    "CrossBrickDependencyReport",
    "CrossBrickImpactEntry",
    "DEFAULT_GATEWAY_MAX_TOKENS",
    "DEFAULT_MAX_IMPACT_SUMMARY_TOKENS",
    "DEFAULT_RESET_FILL_THRESHOLD",
    "DEFAULT_URGENT_RESET_FILL_THRESHOLD",
    "HARD_FLOOR_MAX_TOKENS",
    "RESIDUAL_DELTA_SYSTEM_PROMPT",
    "ResetDecision",
    "SUBAGENT_HARVEST_SYSTEM_PROMPT",
    "SubagentHarvestPlan",
    "TELEMETRY_ALLOWED_FIELDS",
    "VALID_COW_ACTIONS",
    "WorkspaceCoWTracker",
    "build_chrono_ledger_wrap_prompt",
    "build_incremental_l3_patch_prompt",
    "build_residual_delta_harvest_prompt",
    "incremental_patch_l3_section",
    "scan_cross_brick_dependencies",
    "splice_l3_concept_map_section",
]

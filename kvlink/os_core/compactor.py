"""Two-Layer KV Compactor (`KVCompactor`) for `kvlink.os_core`.

Unites two orthogonal, lossless-first compaction layers:
  - **Layer 1 (Lossless VRAM LRU Offload):** Tracks brick recency and token footprint; when
    active VRAM tokens exceed `vram_token_budget`, automatically offloads the coldest
    non-pinned bricks to `RAM_WARM` (`0` attention tokens, lossless DMA reload).
  - **Layer 2 (`W0` Self-Editing Working Memory Board):** Embeds
    `kvlink.studio.working_memory.WorkingMemoryBoard`, automatically ingests model-authored
    `<kv_commit>{...}</kv_commit>` capsules via `parse_kv_commit_block`, and exports/restores
    verbatim serializable snapshots for Copy-on-Write `SessionTree` branches.
"""
from __future__ import annotations

import copy
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink.studio.working_memory import (
    SECTIONS,
    WorkingMemoryBoard,
    parse_kv_commit_block,
)


class KVCompactor:
    """Layer-1 lossless LRU VRAM compactor + Layer-2 `WorkingMemoryBoard` (`W0`) manager."""

    def __init__(
        self,
        *,
        vram_token_budget: Optional[int] = None,
        max_w0_tokens: Optional[int] = 600,
    ) -> None:
        self.vram_token_budget: Optional[int] = (
            max(256, int(vram_token_budget)) if vram_token_budget is not None else None
        )
        self.board = WorkingMemoryBoard(max_w0_tokens=max_w0_tokens)
        self._lock = threading.RLock()
        self._lru_seq: int = 0
        self._last_used: dict[str, int] = {}  # logical_id -> monotonic access sequence
        self._tokens_by_id: dict[str, int] = {}
        self._turn_counter: int = 0

    # ------------------------------------------------------------------
    # Layer 1: Lossless LRU Offload to RAM_WARM
    # ------------------------------------------------------------------

    def touch(self, logical_id: str, *, tokens: Optional[int] = None) -> None:
        """Mark `logical_id` as recently used and optionally update its token count."""
        with self._lock:
            self._lru_seq += 1
            self._last_used[logical_id] = self._lru_seq
            if tokens is not None and int(tokens) >= 0:
                self._tokens_by_id[logical_id] = int(tokens)

    def last_used(self, logical_id: str) -> int:
        """The higher, the later it was used."""
        return self._last_used.get(logical_id, 0)

    def remove_tracking(self, logical_id: str) -> None:
        with self._lock:
            self._last_used.pop(logical_id, None)
            self._tokens_by_id.pop(logical_id, None)

    def active_vram_tokens(
        self,
        mounted_ids: Sequence[str],
        token_counts: Optional[Mapping[str, int]] = None,
    ) -> int:
        with self._lock:
            total = 0
            for lid in mounted_ids:
                if token_counts is not None and lid in token_counts:
                    total += int(token_counts[lid])
                else:
                    total += int(self._tokens_by_id.get(lid, 0))
            return total

    def enforce_vram_budget(
        self,
        mounted_ids: Sequence[str],
        *,
        offload_fn: Callable[[str], Any],
        token_counts: Optional[Mapping[str, int]] = None,
        vram_token_budget: Optional[int] = None,
        pinned: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Offload coldest non-pinned bricks to `RAM_WARM` until VRAM tokens <= budget."""
        budget = vram_token_budget if vram_token_budget is not None else self.vram_token_budget
        current_mounted = list(mounted_ids)

        def _tok(lid: str) -> int:
            if token_counts is not None and lid in token_counts:
                return int(token_counts[lid])
            return int(self._tokens_by_id.get(lid, 0))

        before_tokens = sum(_tok(lid) for lid in current_mounted)
        if budget is None or before_tokens <= budget:
            return {
                "ok": True,
                "triggered": False,
                "budget_tokens": budget,
                "before_tokens": before_tokens,
                "after_tokens": before_tokens,
                "offloaded": [],
            }

        pinned_set = set(pinned) | {"t0_anchor"}
        candidates = [lid for lid in current_mounted if lid not in pinned_set]
        with self._lock:
            # Coldest (smallest _last_used seq) first; tie-break by earlier mounted position
            candidates.sort(key=lambda lid: (self._last_used.get(lid, 0), current_mounted.index(lid)))

        offloaded: list[str] = []
        running_tokens = before_tokens
        for lid in candidates:
            if running_tokens <= budget:
                break
            offload_fn(lid)
            offloaded.append(lid)
            running_tokens = max(0, running_tokens - _tok(lid))

        return {
            "ok": True,
            "triggered": bool(offloaded),
            "budget_tokens": budget,
            "before_tokens": before_tokens,
            "after_tokens": running_tokens,
            "offloaded": offloaded,
        }

    # ------------------------------------------------------------------
    # Layer 2: Embedded W0 WorkingMemoryBoard + <kv_commit> Ingestion
    # ------------------------------------------------------------------

    def update_memory(self, ops: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Apply atomic `kv.update_memory(ops)` edits directly on the embedded `W0` board."""
        return self.board.apply_ops(ops)

    def commit_capsule(
        self,
        summary: str,
        *,
        keep_facts: Sequence[Any] = (),
        ruled_out: Sequence[Any] = (),
        open_questions: Sequence[Any] = (),
        call_graph_links: Sequence[Any] = (),
        turn_index: Optional[int] = None,
        raw_turn_tokens: int = 0,
        authored_by: str = "model",
        source: str = "",
        own: bool = False,
    ) -> dict[str, Any]:
        """Commit a structured turn micro-compact capsule into `W0`."""
        with self._lock:
            if turn_index is None:
                self._turn_counter += 1
                t_idx = self._turn_counter
            else:
                t_idx = max(1, int(turn_index))
                self._turn_counter = max(self._turn_counter, t_idx)
        return self.board.commit_turn_capsule(
            turn_index=t_idx,
            turn_summary=summary,
            keep_facts=keep_facts,
            ruled_out=ruled_out,
            open_questions=open_questions,
            call_graph_links=call_graph_links,
            raw_turn_tokens=raw_turn_tokens,
            authored_by=authored_by,
            source=source,
            own=own,
        )

    def ingest_assistant_output(
        self,
        assistant_text: str,
        *,
        turn_index: Optional[int] = None,
        raw_turn_tokens: int = 0,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Parse and ingest any `<kv_commit>{...}</kv_commit>` block from assistant text."""
        cleaned, parsed = parse_kv_commit_block(assistant_text)
        if not parsed:
            return cleaned, None
        summary = str(parsed.get("turn_summary") or parsed.get("summary") or "").strip()
        keep_facts = parsed.get("keep_facts") or parsed.get("verified_facts") or ()
        ruled_out = parsed.get("ruled_out") or ()
        open_questions = parsed.get("open_questions") or parsed.get("active_hypotheses") or ()
        call_graph_links = parsed.get("call_graph_links") or ()
        upserts = parsed.get("upsert") or ()
        resolves = parsed.get("resolve") or ()
        ops = parsed.get("ops") or ()

        # Support both capsule fields AND the agent_loop.py upsert/resolve/ops schema.
        mem_ops: list[dict[str, Any]] = []
        if isinstance(ops, Sequence) and not isinstance(ops, (str, bytes)):
            mem_ops.extend(dict(o) for o in ops if isinstance(o, Mapping))
        if isinstance(upserts, Sequence) and not isinstance(upserts, (str, bytes)):
            for item in upserts:
                if isinstance(item, Mapping):
                    key = str(item.get("key") or "").strip()
                    val = str(item.get("value") or item.get("text") or "").strip()
                    sec = str(item.get("section") or "verified_facts")
                    text = f"{key}: {val}" if (key and val) else (val or key)
                    if text:
                        mem_ops.append({"op": "add", "section": sec, "text": text})
                elif isinstance(item, str) and item.strip():
                    mem_ops.append({"op": "add", "section": "verified_facts", "text": item.strip()})
        if isinstance(resolves, Sequence) and not isinstance(resolves, (str, bytes)):
            for rid in resolves:
                rid_s = str(rid or "").strip()
                if rid_s:
                    mem_ops.append({"op": "resolve", "id": rid_s})

        has_capsule = bool(summary or keep_facts or ruled_out or open_questions or call_graph_links)
        if not has_capsule and not mem_ops:
            return cleaned, None

        diff: dict[str, Any] = {}
        if has_capsule:
            diff = self.commit_capsule(
                summary or "Turn capsule",
                keep_facts=keep_facts if isinstance(keep_facts, Sequence) and not isinstance(keep_facts, (str, bytes)) else (),
                ruled_out=ruled_out if isinstance(ruled_out, Sequence) and not isinstance(ruled_out, (str, bytes)) else (),
                open_questions=open_questions if isinstance(open_questions, Sequence) and not isinstance(open_questions, (str, bytes)) else (),
                call_graph_links=call_graph_links if isinstance(call_graph_links, Sequence) and not isinstance(call_graph_links, (str, bytes)) else (),
                turn_index=turn_index,
                raw_turn_tokens=raw_turn_tokens,
                authored_by="model",
                source=str(parsed.get("source") or ""),
            )
        if mem_ops:
            op_diff = self.update_memory(mem_ops)
            if not diff:
                diff = op_diff
            else:
                diff = {**diff, "memory_ops": op_diff}
        return cleaned, diff

    def render_w0_markdown(self) -> str:
        """Render active `W0` board markdown (empty string if board has no items)."""
        if self.board.is_empty():
            return ""
        return self.board.render_markdown()

    def export_w0_snapshot(self) -> dict[str, Any]:
        """Export a complete, JSON-serializable CoW snapshot of `WorkingMemoryBoard` (`W0`)."""
        with self._lock:
            with self.board._lock:
                snap = self.board.snapshot()
                snap["counters"] = dict(self.board._counters)
                snap["turn_counter"] = self._turn_counter
                return copy.deepcopy(snap)

    def restore_w0_snapshot(self, snapshot: Optional[Mapping[str, Any]]) -> dict[str, Any]:
        """Restore `WorkingMemoryBoard` (`W0`) verbatim from a CoW `SessionNode` snapshot."""
        with self._lock:
            if not snapshot or not isinstance(snapshot, Mapping) or "sections" not in snapshot:
                self._turn_counter = 0
                return self.board.reset()
            snapshot = self.board.without_forgotten(snapshot)
            raw_sections = snapshot.get("sections") or {}
            raw_counters = snapshot.get("counters") or {}
            with self.board._lock:
                self.board._sections = {
                    sec: copy.deepcopy(list(raw_sections.get(sec) or []))
                    for sec in SECTIONS
                }
                self.board._counters = {
                    sec: int(raw_counters.get(sec, len(self.board._sections[sec])) or 0)
                    for sec in SECTIONS
                }
                self.board._recent_events = copy.deepcopy(list(snapshot.get("recent_events") or []))  # those that were there quote the conversation before
                self.board.revision = int(snapshot.get("revision", 0) or 0)
                self.board.updated_at = float(snapshot.get("updated_at") or round(time.time(), 3))
                self.board.take_origins(snapshot)
                self._turn_counter = int(
                    snapshot.get("turn_counter", len(self.board._sections.get("turn_capsules", ()))) or 0
                )
                return self.board.snapshot()

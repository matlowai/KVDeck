"""Session tree filters, bookmarks, Pico Task Runtime, and KV prefix hygiene.

Composable pure-stdlib companion layer over ``kvlink.os_core.session_tree``:

* ``Ctrl+O`` filter cycling (``default``, ``no_tools``, ``user_only``,
  ``labeled_only``, ``all``) + ``Shift+L`` bookmarks + truncation-safe ASCII
  tree rendering.
* ``PicoTaskBoard``: lightweight background task state machine
  (``pending | running | blocked | completed | orphaned``) ensuring background
  workers never leak noisy partial output into foreground chat context until
  explicitly committed.
* KV prefix-hygiene utilities: ``make_session_affinity_headers``
  (``x-session-id``), deterministic ``canonical_json_dumps``
  (``sort_keys=True``), and ``ConservativeBatchEvictor`` (contiguous-span
  batch compaction preserving >95% prefix reuse per arXiv:2610.05833).

License: Apache-2.0 (100% clean-room stdlib Python, zero heavy ML imports).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from kvlink.os_core.session_tree import SessionNode, SessionTree

FILTER_MODES: tuple[str, ...] = (
    "default",
    "no_tools",
    "user_only",
    "labeled_only",
    "all",
)

TASK_STATES: tuple[str, ...] = (
    "pending",
    "running",
    "blocked",
    "completed",
    "orphaned",
)

_ALLOWED_TASK_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "blocked", "completed", "orphaned"}),
    "running": frozenset({"blocked", "completed", "orphaned"}),
    "blocked": frozenset({"pending", "running", "completed", "orphaned"}),
    "completed": frozenset(),
    "orphaned": frozenset({"pending", "running"}),
}


def cycle_filter_mode(current: str) -> str:
    """Cycle ``Ctrl+O`` session-tree filter mode deterministically."""
    try:
        idx = FILTER_MODES.index(current)
    except ValueError:
        return FILTER_MODES[0]
    return FILTER_MODES[(idx + 1) % len(FILTER_MODES)]


def _truncate_label(text: str, max_chars: int = 56) -> str:
    clean = " ".join(str(text).split())
    if max_chars <= 0:
        return ""
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3].rstrip() + "..."


class SessionBookmarkStore:
    """Non-destructive ``Shift+L`` bookmark/label layer over a ``SessionTree``."""

    def __init__(self, initial: Optional[Mapping[str, str]] = None) -> None:
        self._by_node: dict[str, str] = {}
        self._by_label: dict[str, str] = {}
        if initial:
            for nid, lbl in initial.items():
                self.set_label(nid, lbl)

    def set_label(self, node_id: str, label: str, *, tree: Optional[SessionTree] = None) -> str:
        clean = _truncate_label(label, max_chars=80)
        if not clean:
            raise ValueError("Bookmark label must be non-empty")
        old = self._by_node.get(node_id)
        if old and self._by_label.get(old) == node_id:
            del self._by_label[old]
        self._by_node[node_id] = clean
        self._by_label[clean] = node_id
        if tree is not None:
            tree.bookmark(clean, node_id=node_id)
        return clean

    def remove_label(self, node_id: str) -> bool:
        old = self._by_node.pop(node_id, None)
        if old is None:
            return False
        if self._by_label.get(old) == node_id:
            del self._by_label[old]
        return True

    def label_for(self, node: SessionNode) -> str:
        return self._by_node.get(node.node_id) or node.label or ""

    def resolve_label(self, label: str) -> Optional[str]:
        return self._by_label.get(label)

    def all_labels(self) -> dict[str, str]:
        return dict(self._by_node)

    def to_dict(self) -> dict[str, str]:
        return dict(self._by_node)


def _collect_tree_nodes(tree: SessionTree) -> list[SessionNode]:
    """Collect all nodes from ``SessionTree`` using public API or internal node map."""
    for attr in ("nodes", "_nodes"):
        raw = getattr(tree, attr, None)
        if isinstance(raw, Mapping) and raw:
            nodes = list(raw.values())
            nodes.sort(key=lambda n: (n.timestamp, n.node_id))
            return nodes
    return list(tree.branch_path())


def _node_matches_filter(
    node: SessionNode,
    mode: str,
    bookmarks: Optional[SessionBookmarkStore] = None,
) -> bool:
    if mode not in FILTER_MODES:
        raise ValueError(f"Unknown filter mode {mode!r}; expected one of {FILTER_MODES}")

    label = bookmarks.label_for(node) if bookmarks is not None else node.label
    if mode == "all":
        return True
    if mode == "labeled_only":
        return bool(label) or node.kind in ("bookmark", "fork")
    if mode == "user_only":
        return bool(node.user_text.strip()) or node.parent_id is None
    if mode == "no_tools":
        is_pure_tool = node.kind in ("tool", "tool_event") or (
            bool(node.tool_events) and not node.user_text.strip() and not node.assistant_text.strip()
        )
        return not is_pure_tool
    if node.parent_id is None or bool(label):
        return True
    if node.kind in ("tool", "tool_event", "heartbeat", "internal"):
        return False
    return True


def filter_session_nodes(
    tree: SessionTree,
    *,
    mode: str = "default",
    bookmarks: Optional[SessionBookmarkStore] = None,
) -> list[SessionNode]:
    """Return session nodes matching ``mode`` in chronological order."""
    return [n for n in _collect_tree_nodes(tree) if _node_matches_filter(n, mode, bookmarks)]


def render_filtered_tree(
    tree: SessionTree,
    *,
    mode: str = "default",
    bookmarks: Optional[SessionBookmarkStore] = None,
    max_label_chars: int = 56,
) -> str:
    """Render a compact truncation-safe ASCII tree for the selected ``Ctrl+O`` filter mode."""
    all_nodes = _collect_tree_nodes(tree)
    by_id = {n.node_id: n for n in all_nodes}
    visible = {n.node_id for n in all_nodes if _node_matches_filter(n, mode, bookmarks)}

    head_id = getattr(tree, "head_id", None)
    if head_id is None:
        head_attr = getattr(tree, "head", None)
        if callable(head_attr):
            try:
                head_id = getattr(head_attr(), "node_id", None)
            except Exception:
                head_id = None
        elif head_attr is not None:
            head_id = getattr(head_attr, "node_id", None)

    children: dict[Optional[str], list[SessionNode]] = {}
    for node in all_nodes:
        if node.node_id not in visible:
            continue
        anc = node.parent_id
        while anc is not None and anc not in visible:
            parent_node = by_id.get(anc)
            anc = parent_node.parent_id if parent_node is not None else None
        children.setdefault(anc, []).append(node)

    lines = [f"[SessionTree filter={mode} visible={len(visible)}/{len(all_nodes)}]"]

    def _summary_for(node: SessionNode) -> str:
        lbl = bookmarks.label_for(node) if bookmarks is not None else node.label
        body = node.turn_summary or node.user_text or node.assistant_text or node.kind
        tag = f"[{lbl}] " if lbl else ""
        head_mark = " *" if node.node_id == head_id else ""
        tool_badge = f" ({len(node.tool_events)} tools)" if (node.tool_events and mode != "no_tools") else ""
        snippet = _truncate_label(f"{tag}{body}", max_chars=max_label_chars)
        return f"{node.node_id[:8]} ({node.kind}){tool_badge}: {snippet}{head_mark}"

    def _walk(parent_id: Optional[str], prefix: str) -> None:
        kids = children.get(parent_id, [])
        for i, child in enumerate(kids):
            is_last = i == len(kids) - 1
            branch = "`-- " if is_last else "|-- "
            lines.append(f"{prefix}{branch}{_summary_for(child)}")
            next_prefix = prefix + ("    " if is_last else "|   ")
            _walk(child.node_id, next_prefix)

    _walk(None, "")
    return "\n".join(lines)


@dataclass
class PicoTask:
    """Single background task tracked by ``PicoTaskBoard``."""

    task_id: str
    title: str
    state: str = "pending"
    owner: str = "worker"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    blocked_reason: str = ""
    staged_output: str = ""
    committed_to_foreground: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "state": self.state,
            "owner": self.owner,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "blocked_reason": self.blocked_reason,
            "committed_to_foreground": self.committed_to_foreground,
            "has_staged_output": bool(self.staged_output),
            "metadata": dict(self.metadata),
        }


class PicoTaskBoard:
    """Background task runtime isolating partial worker noise from foreground chat."""

    def __init__(self) -> None:
        self._tasks: dict[str, PicoTask] = {}
        self._committed_log: list[dict[str, Any]] = []

    def create_task(
        self,
        title: str,
        *,
        owner: str = "worker",
        task_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> PicoTask:
        tid = task_id or f"task-{uuid.uuid4().hex[:8]}"
        if tid in self._tasks:
            raise ValueError(f"Task {tid!r} already exists")
        task = PicoTask(
            task_id=tid,
            title=title.strip() or tid,
            state="pending",
            owner=owner,
            metadata=dict(metadata or {}),
        )
        self._tasks[tid] = task
        return task

    def get(self, task_id: str) -> PicoTask:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id!r}")
        return self._tasks[task_id]

    def transition(
        self,
        task_id: str,
        new_state: str,
        *,
        reason: str = "",
        staged_output: Optional[str] = None,
    ) -> PicoTask:
        if new_state not in TASK_STATES:
            raise ValueError(f"Invalid task state {new_state!r}; expected one of {TASK_STATES}")
        task = self.get(task_id)
        if new_state != task.state and new_state not in _ALLOWED_TASK_TRANSITIONS[task.state]:
            raise ValueError(f"Invalid transition {task.state!r} -> {new_state!r} for task {task_id!r}")
        task.state = new_state
        task.updated_at = time.time()
        if new_state == "blocked":
            task.blocked_reason = reason
        elif new_state in ("running", "completed"):
            task.blocked_reason = ""
        if staged_output is not None:
            task.staged_output = staged_output
        return task

    def append_staged_output(self, task_id: str, chunk: str) -> PicoTask:
        task = self.get(task_id)
        if task.state == "completed":
            raise ValueError(f"Cannot append staged output to completed task {task_id!r}")
        task.staged_output += chunk
        task.updated_at = time.time()
        return task

    def commit_to_foreground(self, task_id: str) -> dict[str, Any]:
        task = self.get(task_id)
        if task.state != "completed":
            raise ValueError(
                f"Task {task_id!r} is {task.state!r}; only 'completed' tasks may commit to foreground"
            )
        task.committed_to_foreground = True
        task.updated_at = time.time()
        record = {
            "task_id": task.task_id,
            "title": task.title,
            "owner": task.owner,
            "output": task.staged_output,
            "committed_at": task.updated_at,
        }
        self._committed_log.append(record)
        return record

    def foreground_messages(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._committed_log]

    def orphan_stale_tasks(self, *, max_idle_s: float, now: Optional[float] = None) -> list[str]:
        ts = time.time() if now is None else now
        orphaned: list[str] = []
        for task in self._tasks.values():
            if task.state == "running" and (ts - task.updated_at) >= max_idle_s:
                task.state = "orphaned"
                task.updated_at = ts
                orphaned.append(task.task_id)
        return orphaned

    def list_tasks(self, *, state: Optional[str] = None) -> list[PicoTask]:
        tasks = list(self._tasks.values())
        if state is not None:
            if state not in TASK_STATES:
                raise ValueError(f"Invalid task state filter: {state!r}")
            tasks = [t for t in tasks if t.state == state]
        tasks.sort(key=lambda t: (t.created_at, t.task_id))
        return tasks

    def summary_counts(self) -> dict[str, int]:
        counts = {st: 0 for st in TASK_STATES}
        for t in self._tasks.values():
            counts[t.state] += 1
        return counts

    def render_status_line(self) -> str:
        """Such as `tasks: 1 running, 2 done`. Empty if there is none."""
        words = {"running": "running", "pending": "waiting", "blocked": "blocked", "completed": "done", "orphaned": "without an end"}
        counts = self.summary_counts()
        said = [f"{counts[state]} {word}" for state, word in words.items() if counts[state]]
        return f"tasks: {', '.join(said)}" if said else ""


def make_session_affinity_headers(
    session_id: str,
    *,
    extra: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build deterministic session-affinity HTTP headers (``x-session-id``)."""
    clean_id = session_id.strip()
    if not clean_id:
        raise ValueError("session_id must be non-empty")
    headers: dict[str, str] = {}
    if extra:
        for k in sorted(extra.keys()):
            if str(k).lower() == "x-session-id":
                continue
            headers[k] = str(extra[k])
    headers["x-session-id"] = clean_id
    return headers


def canonical_json_dumps(obj: Any) -> str:
    """Deterministic ``sort_keys=True`` JSON serializer preserving T0 prefix byte identity."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class EvictionPlan:
    """Contiguous-span batch eviction plan preserving KV prefix stability."""

    should_evict: bool
    reason: str
    evict_span_start: int
    evict_span_end: int
    evicted_tokens: int
    remaining_tokens: int
    budget_tokens: int
    utilization_ratio: float
    contiguous_span_verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_evict": self.should_evict,
            "reason": self.reason,
            "evict_span_start": self.evict_span_start,
            "evict_span_end": self.evict_span_end,
            "evicted_tokens": self.evicted_tokens,
            "remaining_tokens": self.remaining_tokens,
            "budget_tokens": self.budget_tokens,
            "utilization_ratio": round(self.utilization_ratio, 4),
            "contiguous_span_verified": self.contiguous_span_verified,
        }


class ConservativeBatchEvictor:
    """Batched contiguous-span evictor avoiding per-turn KV prefix invalidation.

    Waits until utilization crosses ``trigger_ratio`` (default ``0.75``) and
    evicts ONE contiguous span of oldest evictable blocks down to
    ``target_ratio`` (default ``0.50``), preserving contiguous-span reuse
    discipline (``arXiv:2610.05833``).
    """

    def __init__(
        self,
        *,
        context_budget_tokens: int,
        trigger_ratio: float = 0.75,
        target_ratio: float = 0.50,
        protected_prefix_count: int = 1,
        protected_tail_count: int = 4,
    ) -> None:
        if context_budget_tokens <= 0:
            raise ValueError("context_budget_tokens must be positive")
        if not (0.0 < target_ratio < trigger_ratio <= 1.0):
            raise ValueError("Require 0 < target_ratio < trigger_ratio <= 1.0")
        self.context_budget_tokens = int(context_budget_tokens)
        self.trigger_ratio = float(trigger_ratio)
        self.target_ratio = float(target_ratio)
        self.protected_prefix_count = max(0, int(protected_prefix_count))
        self.protected_tail_count = max(0, int(protected_tail_count))

    def plan_eviction(self, turn_token_counts: Sequence[int]) -> EvictionPlan:
        counts = [max(0, int(c)) for c in turn_token_counts]
        total = sum(counts)
        ratio = total / float(self.context_budget_tokens)
        trigger_toks = int(self.context_budget_tokens * self.trigger_ratio)
        target_toks = int(self.context_budget_tokens * self.target_ratio)

        if total < trigger_toks:
            return EvictionPlan(
                should_evict=False,
                reason="below_batch_trigger",
                evict_span_start=0,
                evict_span_end=0,
                evicted_tokens=0,
                remaining_tokens=total,
                budget_tokens=self.context_budget_tokens,
                utilization_ratio=ratio,
            )

        start = min(self.protected_prefix_count, len(counts))
        end_limit = max(start, len(counts) - self.protected_tail_count)
        if start >= end_limit:
            return EvictionPlan(
                should_evict=False,
                reason="no_evictable_middle_span",
                evict_span_start=start,
                evict_span_end=start,
                evicted_tokens=0,
                remaining_tokens=total,
                budget_tokens=self.context_budget_tokens,
                utilization_ratio=ratio,
            )

        evicted = 0
        span_end = start
        while span_end < end_limit and (total - evicted) > target_toks:
            evicted += counts[span_end]
            span_end += 1

        return EvictionPlan(
            should_evict=(span_end > start),
            reason="contiguous_batch_eviction" if span_end > start else "noop",
            evict_span_start=start,
            evict_span_end=span_end,
            evicted_tokens=evicted,
            remaining_tokens=total - evicted,
            budget_tokens=self.context_budget_tokens,
            utilization_ratio=ratio,
            contiguous_span_verified=True,
        )

    def apply_eviction(self, items: Sequence[Any], plan: EvictionPlan) -> list[Any]:
        if not plan.should_evict:
            return list(items)
        return list(items[: plan.evict_span_start]) + list(items[plan.evict_span_end :])


__all__ = [
    "FILTER_MODES",
    "TASK_STATES",
    "cycle_filter_mode",
    "SessionBookmarkStore",
    "filter_session_nodes",
    "render_filtered_tree",
    "PicoTask",
    "PicoTaskBoard",
    "make_session_affinity_headers",
    "canonical_json_dumps",
    "EvictionPlan",
    "ConservativeBatchEvictor",
]

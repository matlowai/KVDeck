"""Self-Editing Working Memory Brick (`W0`) for KV-GraphRAG OS in KVLink Studio.

Maintains a structured 4-section in-KV working memory board (`verified_facts`,
`active_hypotheses`, `call_graph_links`, `ruled_out`) that the agent edits in-place
via `kv.update_memory(ops)`. Renders compactly (<= 600 tokens) so re-extracting
ONLY `w0_working_memory` stays ~10-25 ms on Blackwell while eliminating dead turn sprawl.
"""
from __future__ import annotations

import copy
import threading
import time
from typing import Any, Mapping, Optional, Sequence

from kvlink.join_table import estimate_tokens

SECTIONS: tuple[str, ...] = (
    "verified_facts",
    "active_hypotheses",
    "call_graph_links",
    "ruled_out",
)

_PREFIX_BY_SECTION: dict[str, str] = {
    "verified_facts": "f",
    "active_hypotheses": "h",
    "call_graph_links": "g",
    "ruled_out": "r",
}

_HEADER_BY_SECTION: dict[str, str] = {
    "verified_facts": "Verified Facts",
    "active_hypotheses": "Active Hypotheses",
    "call_graph_links": "Call-Graph Links",
    "ruled_out": "Ruled-Out (Compressed)",
}

MAX_ITEMS_PER_SECTION: int = 12
MAX_ITEM_CHARS: int = 220
MAX_W0_TOKENS: int = 600


class WorkingMemoryBoard:
    """Thread-safe structured `W0` working-memory board with atomic op diffs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sections: dict[str, list[dict[str, Any]]] = {s: [] for s in SECTIONS}
        self._counters: dict[str, int] = {s: 0 for s in SECTIONS}
        self.revision: int = 0
        self.updated_at: float = round(time.time(), 3)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._sections = {s: [] for s in SECTIONS}
            self._counters = {s: 0 for s in SECTIONS}
            self.revision = 0
            self.updated_at = round(time.time(), 3)
            return self.snapshot()

    def is_empty(self) -> bool:
        with self._lock:
            return not any(self._sections.values())

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            text = self.render_markdown()
            return {
                "revision": self.revision,
                "updated_at": self.updated_at,
                "tokens": estimate_tokens(text) if text else 0,
                "sections": copy.deepcopy(self._sections),
                "markdown": text,
            }

    def _next_id(self, section: str) -> str:
        self._counters[section] = self._counters.get(section, 0) + 1
        return f"{_PREFIX_BY_SECTION[section]}{self._counters[section]}"

    def _find_item(self, item_id: str) -> tuple[Optional[str], int]:
        iid = str(item_id or "").strip()
        for sec in SECTIONS:
            for idx, it in enumerate(self._sections[sec]):
                if it.get("id") == iid:
                    return sec, idx
        return None, -1

    def apply_ops(self, ops: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Apply atomic ops (`add`, `update`, `resolve`, `remove`, `compact`) and return exact `memory_diff`."""
        added: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        resolved: list[dict[str, Any]] = []
        removed: list[dict[str, Any]] = []

        with self._lock:
            for raw_op in ops or ():
                if not isinstance(raw_op, Mapping):
                    continue
                kind = str(raw_op.get("op") or raw_op.get("action") or "add").strip().lower()

                if kind == "add":
                    sec = str(raw_op.get("section") or "verified_facts").strip().lower()
                    if sec not in _PREFIX_BY_SECTION:
                        sec = "verified_facts"
                    txt = " ".join(str(raw_op.get("text") or "").split())[:MAX_ITEM_CHARS]
                    if not txt:
                        continue
                    item: dict[str, Any] = {
                        "id": str(raw_op.get("id") or "").strip() or self._next_id(sec),
                        "section": sec,
                        "text": txt,
                    }
                    if raw_op.get("source_file"):
                        item["source_file"] = str(raw_op["source_file"]).strip()
                    if sec == "active_hypotheses":
                        item["status"] = str(raw_op.get("status") or "open").strip()
                    self._sections[sec].append(item)
                    if len(self._sections[sec]) > MAX_ITEMS_PER_SECTION:
                        ev = self._sections[sec].pop(0)
                        removed.append(ev)
                    added.append(copy.deepcopy(item))

                elif kind == "update":
                    iid = str(raw_op.get("id") or "").strip()
                    sec, idx = self._find_item(iid)
                    if sec is None or idx < 0:
                        continue
                    it = self._sections[sec][idx]
                    prev = copy.deepcopy(it)
                    if raw_op.get("text") is not None:
                        it["text"] = " ".join(str(raw_op.get("text") or "").split())[:MAX_ITEM_CHARS]
                    if raw_op.get("source_file") is not None:
                        it["source_file"] = str(raw_op.get("source_file") or "").strip()
                    if raw_op.get("status") is not None:
                        it["status"] = str(raw_op.get("status") or "").strip()
                    updated.append({"before": prev, "after": copy.deepcopy(it)})

                elif kind == "resolve":
                    iid = str(raw_op.get("id") or "").strip()
                    sec, idx = self._find_item(iid)
                    if sec is None or idx < 0:
                        continue
                    orig = self._sections[sec].pop(idx)
                    dest = str(raw_op.get("target_section") or raw_op.get("resolution_section") or "").strip().lower()
                    outcome = str(raw_op.get("outcome") or raw_op.get("status") or "verified").strip().lower()
                    if dest not in ("verified_facts", "ruled_out"):
                        dest = "ruled_out" if outcome in ("ruled_out", "rejected", "false", "disproved") else "verified_facts"
                    res_txt = " ".join(str(raw_op.get("resolution") or raw_op.get("text") or orig.get("text") or "").split())[:MAX_ITEM_CHARS]
                    new_item: dict[str, Any] = {
                        "id": self._next_id(dest),
                        "section": dest,
                        "text": res_txt,
                        "resolved_from": orig["id"],
                    }
                    if raw_op.get("source_file") or orig.get("source_file"):
                        new_item["source_file"] = str(raw_op.get("source_file") or orig.get("source_file"))
                    self._sections[dest].append(new_item)
                    if len(self._sections[dest]) > MAX_ITEMS_PER_SECTION:
                        removed.append(self._sections[dest].pop(0))
                    resolved.append({"from": orig, "to": copy.deepcopy(new_item)})

                elif kind == "remove":
                    iid = str(raw_op.get("id") or "").strip()
                    sec, idx = self._find_item(iid)
                    if sec is None or idx < 0:
                        continue
                    removed.append(self._sections[sec].pop(idx))

                elif kind == "compact":
                    sec = str(raw_op.get("section") or "ruled_out").strip().lower()
                    if sec not in _PREFIX_BY_SECTION:
                        continue
                    new_items_raw = raw_op.get("items")
                    if not isinstance(new_items_raw, list):
                        continue
                    old_items = list(self._sections[sec])
                    removed.extend(old_items)
                    self._sections[sec] = []
                    for entry in new_items_raw[:MAX_ITEMS_PER_SECTION]:
                        if isinstance(entry, Mapping):
                            txt = " ".join(str(entry.get("text") or "").split())[:MAX_ITEM_CHARS]
                            sf = entry.get("source_file")
                        else:
                            txt = " ".join(str(entry or "").split())[:MAX_ITEM_CHARS]
                            sf = None
                        if not txt:
                            continue
                        ni: dict[str, Any] = {"id": self._next_id(sec), "section": sec, "text": txt}
                        if sf:
                            ni["source_file"] = str(sf)
                        self._sections[sec].append(ni)
                        added.append(copy.deepcopy(ni))

            self.revision += 1
            self.updated_at = round(time.time(), 3)
            snap = self.snapshot()

        return {
            "ok": True,
            "revision": snap["revision"],
            "tokens": snap["tokens"],
            "added": added,
            "updated": updated,
            "resolved": resolved,
            "removed": removed,
            "snapshot": snap,
        }

    def render_markdown(self) -> str:
        """Render a compact, <= 600-token Markdown brick for live GPU KV extraction."""
        with self._lock:
            lines = [f"### WORKING MEMORY (W0 · rev {self.revision})"]
            for sec in SECTIONS:
                items = self._sections[sec]
                lines.append(f"## {_HEADER_BY_SECTION[sec]}")
                if not items:
                    lines.append("- (none)")
                    continue
                for it in items:
                    src = f" [{it['source_file']}]" if it.get("source_file") else ""
                    st = f" ({it['status']})" if it.get("status") else ""
                    lines.append(f"- [{it['id']}]{st} {it['text']}{src}")
            text = "\n".join(lines) + "\n"
            # Bound strictly to <= MAX_W0_TOKENS (~2400 chars) so W0 stays fast (~10-25ms extract)
            max_chars = MAX_W0_TOKENS * 4
            if len(text) > max_chars:
                text = text[: max_chars - 24].rstrip() + "\n... [W0 compacted]\n"
            return text

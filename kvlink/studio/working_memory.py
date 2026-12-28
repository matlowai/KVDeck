"""Self-Editing Working Memory Brick (`W0`) for KV-GraphRAG OS in KVLink Studio.

Maintains a structured 4-section in-KV working memory board (`verified_facts`,
`active_hypotheses`, `call_graph_links`, `ruled_out`) that the agent edits in-place
via `kv.update_memory(ops)`. Renders compactly (<= 600 tokens) so re-extracting
ONLY `w0_working_memory` stays ~10-25 ms on Blackwell while eliminating dead turn sprawl.
"""
from __future__ import annotations

import copy
import json
import re
import threading
import time
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from kvlink.forgotten_notes import Note, note_of
from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name

SECTIONS: tuple[str, ...] = (
    "turn_capsules",
    "verified_facts",
    "active_hypotheses",
    "call_graph_links",
    "ruled_out",
)

_PREFIX_BY_SECTION: dict[str, str] = {
    "turn_capsules": "C",
    "verified_facts": "f",
    "active_hypotheses": "h",
    "call_graph_links": "g",
    "ruled_out": "r",
}

_HEADER_BY_SECTION: dict[str, str] = {
    "turn_capsules": "Turn Micro-Compact Capsules",
    "verified_facts": "Verified Facts",
    "active_hypotheses": "Active Hypotheses",
    "call_graph_links": "Call-Graph Links",
    "ruled_out": "Ruled-Out (Compressed)",
}

MAX_ITEMS_PER_SECTION: Optional[int] = None
MAX_ITEM_CHARS: Optional[int] = None
MAX_W0_TOKENS: Optional[int] = None

_KV_COMMIT_RE = re.compile(r"<kv_commit>\s*(.*?)\s*</kv_commit>", re.S | re.I)


def parse_kv_commit_block(text: str) -> tuple[str, Optional[dict[str, Any]]]:
    """Extract and strip a trailing model-authored `<kv_commit>{...}</kv_commit>` handoff capsule."""
    raw = str(text or "")
    matches = list(_KV_COMMIT_RE.finditer(raw))
    if not matches:
        return raw, None
    last_m = matches[-1]
    body = last_m.group(1).strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    parsed: Optional[dict[str, Any]] = None
    try:
        obj = json.loads(body)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = None
    cleaned = (raw[: last_m.start()] + raw[last_m.end() :]).strip()
    return cleaned, parsed


class NotesApart:
    """Takes the model's notes for later (`<kv_commit>{...}</kv_commit>`) out of an answer while it is being written.

    What only looks like one is shown: a tag in a sentence, one without an end, one that cannot be read.
    """

    _OPEN, _CLOSE = "<kv_commit>", "</kv_commit>"

    def __init__(self) -> None:
        self._held = ""
        self.last: Optional[dict[str, Any]] = None  # the last one, which is the one that is kept

    def feed(self, piece: str) -> str:
        self._held += piece
        shown = ""
        while True:
            low = self._held.lower()
            begin = low.find(self._OPEN)
            if begin < 0:  # the end may be the first part of a tag
                hold = next((n for n in range(len(self._OPEN) - 1, 0, -1) if low.endswith(self._OPEN[:n])), 0)
                cut = len(self._held) - hold
                shown, self._held = shown + self._held[:cut], self._held[cut:]
                return shown
            shown, self._held = shown + self._held[:begin], self._held[begin:]
            inside = self._held[len(self._OPEN):].lstrip()
            if inside and inside[0] not in "{`":  # no note begins like this
                shown, self._held = shown + self._held[:len(self._OPEN)], self._held[len(self._OPEN):]
                continue
            end = self._held.lower().find(self._CLOSE)
            if end < 0:
                return shown
            whole, self._held = self._held[:end + len(self._CLOSE)], self._held[end + len(self._CLOSE):]
            note = parse_kv_commit_block(whole)[1]
            if note is None:
                shown += whole
            else:
                self.last = note

    def flush(self) -> str:
        rest, self._held = self._held, ""
        return rest


def noted_text(note: Mapping[str, Any]) -> str:
    """For the person: what the model has written down for later. Empty if it holds no fact."""
    facts = []
    for key in ("upsert", "keep_facts", "verified_facts"):
        entries = note.get(key)
        for entry in entries if isinstance(entries, list) else ():
            if isinstance(entry, Mapping):
                entry = ": ".join(t for t in (str(entry.get("key") or "").strip(), str(entry.get("value") or entry.get("text") or "").strip()) if t)
            if text := " ".join(str(entry).split()):
                facts.append(text)
    begin = "Noted for later in this conversation:"
    return "\n- ".join([begin, *facts]) if facts[1:] else f"{begin} {facts[0]}" if facts else ""


_TEXT_IS = ("text", "content", "fact", "item")  # what models call the text of a note: only 63 of 159 recorded notes had it as `text`
_SECTION_IS = ("section", "board", "bucket", "field", "slot", "target")
HOW_TO_NOTE = 'Write each note as {"op": "add", "section": "verified_facts", "text": "..."}, and call again.'


def text_of_note(said: Any) -> str:
    """The text of a note, however the model has called it. Nothing if there is none."""
    if not isinstance(said, Mapping):
        return str(said or "") if isinstance(said, (str, int, float)) else ""
    if text := next((str(said[k]) for k in _TEXT_IS if isinstance(said.get(k), (str, int, float)) and str(said[k]).strip()), ""):
        return text
    return ": ".join(str(said[k]).strip() for k in ("key", "value") if str(said.get(k) or "").strip()) if said.get("value") else ""


def notes_meant(said: Any) -> list[Any]:
    """A list of notes. One that came as a text by itself is one note, and not one for each letter."""
    return [said] if isinstance(said, (str, Mapping)) and said else list(said or ())


def _ops_meant(ops: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for op in ops:
        if isinstance(op, Mapping):
            section = next((str(op[k]).strip().lower() for k in _SECTION_IS if str(op.get(k) or "").strip().lower() in _PREFIX_BY_SECTION), "")
            op = {**op, **({"section": section} if section else {})}
            kind = str(op.get("op") or op.get("action") or "add").strip().lower()
            if kind == "add" and isinstance(op.get("items"), list) and op["items"] and not text_of_note(op):
                each = [i if isinstance(i, Mapping) else {"text": i} for i in op["items"]]
                out += [{**i, "op": "add", **({"section": section} if section else {}), "text": text_of_note(i)} for i in each]
                continue
            if kind in ("add", "update", "resolve") and (text := text_of_note(op)):
                op["text"] = text
        out.append(op)
    return out


class WorkingMemoryBoard:
    """Thread-safe structured `W0` working-memory board with atomic op diffs."""

    def __init__(
        self,
        *,
        max_items_per_section: Optional[int] = MAX_ITEMS_PER_SECTION,
        max_item_chars: Optional[int] = MAX_ITEM_CHARS,
        max_w0_tokens: Optional[int] = MAX_W0_TOKENS,
    ) -> None:
        self._lock = threading.RLock()
        self._sections: dict[str, list[dict[str, Any]]] = {s: [] for s in SECTIONS}
        self._counters: dict[str, int] = {s: 0 for s in SECTIONS}
        self.max_items_per_section: Optional[int] = max_items_per_section
        self.max_item_chars: Optional[int] = max_item_chars
        self.max_w0_tokens: Optional[int] = max_w0_tokens
        self.revision: int = 0
        self.updated_at: float = round(time.time(), 3)
        self._recent_events: list[dict[str, Any]] = []
        # A model writes a note with the files that it has in front of it. When one of them is hidden from models later, the note is
        # not given to a model either; the person sees it as before. Whoever owns the board says which files those are, and which may be seen.
        self._behind: dict[str, list[str]] = {}  # id of a note -> files
        self.files_in_front: Callable[[], Collection[str]] = lambda: ()
        self.may_rest_on: Callable[[Collection[str]], bool] = lambda files: True
        # A note about a file that was forgotten since, here or in the other program, goes. What the person wrote does not (`forgotten_notes`).
        self._written: dict[str, tuple[float, Optional[bool]]] = {}  # id of a note -> when, and whether the person wrote it
        self.forgotten: Callable[[Note], bool] = lambda note: False
        # One that repeats what the person has cut out of a file is only not told. It stays on the board, for the cut can be taken back (`cut_answers`).
        self.repeats_a_cut: Callable[[Note], bool] = lambda note: False

    def notes(self) -> dict[str, Note]:
        """All that stand on it, by their id."""
        with self._lock:
            items = [it for its in self._sections.values() for it in its]
            return {str(it["id"]): note_of(it, self._behind, self._written, self.updated_at) for it in items}

    def left_out(self) -> frozenset[str]:
        """The notes that no model may read now."""
        notes = self.notes()
        with self._lock:
            behind = dict(self._behind)
        return frozenset(i for i, files in behind.items() if not self.may_rest_on(files)) | {
            i for i, n in notes.items() if self.forgotten(n) or self.repeats_a_cut(n)}  # they may take locks of their own

    def without_forgotten(self, snap: Mapping[str, Any], forgotten: Optional[Callable[[Note], bool]] = None) -> dict[str, Any]:
        """A kept board without the notes about files that were forgotten since."""
        behind, written, last = snap.get("behind") or {}, snap.get("written") or {}, float(snap.get("updated_at") or 0.0)
        goes = forgotten or self.forgotten
        out = {str(it.get("id")) for items in (snap.get("sections") or {}).values() if isinstance(items, list) for it in items if it.get("text") and goes(note_of(it, behind, written, last))}
        stays = lambda it: it.get("id") not in out and not (it.get("text") and goes(note_of(it, behind, written, last)))  # noqa: E731
        lists = {key: [it for it in snap[key] if stays(it)] for key in ("pinned_items", "recent_events") if isinstance(snap.get(key), list)}
        if not out and all(len(lists[key]) == len(snap[key]) for key in lists):
            return dict(snap)
        sections = {sec: [it for it in items if stays(it)] for sec, items in (snap.get("sections") or {}).items() if isinstance(items, list)}
        text = self._in_words(sections, int(snap.get("revision") or 0))
        some = sum(map(len, sections.values()))
        return {**snap, **lists, "sections": sections, "markdown": text, "item_count": some, "tokens": estimate_tokens(text) if some else 0}

    def let_go(self, goes: Callable[[Note], bool]) -> bool:
        """These notes leave the open board now. Whether there were any."""
        with self._lock:
            now = {"sections": self._sections, "recent_events": self._recent_events, "behind": self._behind, "written": self._written, "updated_at": self.updated_at}
            left = self.without_forgotten(now, goes)
            if "markdown" not in left:
                return False
            self._sections, self._recent_events = {sec: left["sections"].get(sec, []) for sec in SECTIONS}, left["recent_events"]
            self.revision += 1
            self._tidy()
            return True

    def _tidy(self) -> None:
        there = {it["id"] for items in self._sections.values() for it in items} | {ev["id"] for ev in self._recent_events}  # those quote it
        self._behind = {i: files for i, files in self._behind.items() if files and i in there}
        self._written = {i: w for i, w in self._written.items() if i in there}

    def _taken(self) -> set[str]:
        return {*self._behind, *self._written, *(it["id"] for items in self._sections.values() for it in items), *(ev["id"] for ev in self._recent_events)}

    def _own_id(self, wish: str) -> str:
        """An id that no other note has or had: a model gives each of its summaries the number 1."""
        taken = self._taken()
        return next(i for i in (wish, *(f"{wish}_{n}" for n in range(2, len(taken) + 3))) if i not in taken)

    def files_behind(self, without: Collection[str] = ()) -> list[str]:
        with self._lock:
            there = {it["id"] for items in self._sections.values() for it in items}
            return sorted({f for i, files in self._behind.items() if i in there and i not in without for f in files})

    def for_model(self, snap: Mapping[str, Any]) -> dict[str, Any]:
        """A snapshot as a model may read it, also one that was kept with another conversation."""
        snap = self.without_forgotten(snap)
        behind, written, last = snap.get("behind") or {}, snap.get("written") or {}, float(snap.get("updated_at") or 0.0)
        rows = [it for part in (*(snap.get("sections") or {}).values(), snap.get("recent_events") or ()) for it in part if it.get("text")]
        out = frozenset(i for i, files in behind.items() if not self.may_rest_on(files)) | {
            str(it.get("id")) for it in rows if self.repeats_a_cut(note_of(it, behind, written, last))}
        snap = {k: v for k, v in snap.items() if k != "written"}
        kept = lambda items: [it for it in items if it.get("id") not in out]  # noqa: E731
        return {
            **{k: v for k, v in snap.items() if k != "behind"}, "pinned_items": kept(snap["pinned_items"]), "recent_events": kept(snap["recent_events"]),
            "sections": (sections := {sec: kept(items) for sec, items in snap["sections"].items()}),
            "markdown": self._in_words(sections, snap.get("revision", 0)),
        } if out else {k: v for k, v in snap.items() if k != "behind"}

    def _clip_item_text(self, raw: Any) -> str:
        txt = " ".join(str(raw or "").split())
        if self.max_item_chars is not None and self.max_item_chars > 0:
            return txt[: self.max_item_chars]
        return txt

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._sections = {s: [] for s in SECTIONS}
            self._counters = {s: 0 for s in SECTIONS}
            self.revision = 0
            self.updated_at = round(time.time(), 3)
            self._recent_events = []
            self._behind, self._written = {}, {}
        return self.snapshot()

    def is_empty(self) -> bool:
        with self._lock:
            return not any(self._sections.values())

    def snapshot(self) -> dict[str, Any]:
        """All notes for the person; `markdown` is what a model reads."""
        out = self.left_out()
        with self._lock:
            text = self._markdown(out)
            pinned_items: list[dict[str, Any]] = []
            for sec in SECTIONS:
                for it in self._sections[sec]:
                    pinned_items.append(copy.deepcopy(it))
            toks = estimate_tokens(text) if pinned_items else 0
            budget = int(self.max_w0_tokens) if (self.max_w0_tokens is not None and self.max_w0_tokens > 0) else 600
            return {
                "revision": self.revision,
                "updated_at": self.updated_at,
                "tokens": toks,
                "budget_tokens": budget,
                "hard_cap_tokens": self.max_w0_tokens,
                "item_count": len(pinned_items),
                "pinned_items": pinned_items,
                "recent_events": copy.deepcopy(self._recent_events[-12:]),
                "sections": copy.deepcopy(self._sections),
                "markdown": text,
                "behind": copy.deepcopy(self._behind),
                "written": {i: list(w) for i, w in self._written.items()},
            }

    def _next_id(self, section: str) -> str:
        taken = self._taken()
        while True:  # a kept board with fewer notes than were written counts from its length
            self._counters[section] = self._counters.get(section, 0) + 1
            if (made := f"{_PREFIX_BY_SECTION[section]}{self._counters[section]}") not in taken:
                return made

    def _find_item(self, item_id: str) -> tuple[Optional[str], int]:
        iid = str(item_id or "").strip()
        for sec in SECTIONS:
            for idx, it in enumerate(self._sections[sec]):
                if it.get("id") == iid:
                    return sec, idx
        return None, -1

    def apply_ops(self, ops: Sequence[Mapping[str, Any]], behind: Optional[Collection[str]] = None, own: bool | int = False) -> dict[str, Any]:
        """Apply atomic ops (`add`, `update`, `resolve`, `remove`, `compact`) and return exact `memory_diff`.

        `behind`: the files that these notes rest on. None: those that the model has in front of it. The person's own rest on none.
        `own`: the person has written them, or, as a number, so many of the first."""
        behind = set(self.files_in_front() if behind is None else behind)
        added: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        resolved: list[dict[str, Any]] = []
        removed: list[dict[str, Any]] = []

        ops, not_done = _ops_meant(ops or ()), []
        with self._lock:
            made_now = lambda: [*added, *(p["after"] for p in updated), *(p["to"] for p in resolved)]  # noqa: E731
            first: Optional[list[dict[str, Any]]] = None  # the person's part, once it has ended
            for n, raw_op in enumerate(ops):
                if own is not True and n == own:
                    first = made_now()
                if not isinstance(raw_op, Mapping):
                    not_done.append(f"op {n + 1} is no object")
                    continue
                kind = str(raw_op.get("op") or raw_op.get("action") or "add").strip().lower()
                if kind in ("update", "resolve", "remove") and self._find_item(str(raw_op.get("id") or "").strip())[0] is None:
                    not_done.append(f"op {n + 1} ({kind}): there is no note with the id {raw_op.get('id')!r}")
                elif kind not in ("add", "update", "resolve", "remove", "compact"):
                    not_done.append(f"op {n + 1}: there is no op {kind!r}; there are add, update, resolve, remove and compact")

                if kind == "add":
                    sec = str(raw_op.get("section") or "verified_facts").strip().lower()
                    if sec not in _PREFIX_BY_SECTION:
                        sec = "verified_facts"
                    txt = self._clip_item_text(raw_op.get("text"))
                    if not txt:
                        not_done.append(f"op {n + 1} (add) has no text")
                        continue
                    item: dict[str, Any] = {
                        "id": self._own_id(str(raw_op.get("id") or "").strip() or self._next_id(sec)),
                        "section": sec,
                        "text": txt,
                    }
                    if raw_op.get("source_file"):
                        item["source_file"] = str(raw_op["source_file"]).strip()
                    if sec == "active_hypotheses":
                        item["status"] = str(raw_op.get("status") or "open").strip()
                    self._sections[sec].append(item)
                    if self.max_items_per_section is not None and len(self._sections[sec]) > self.max_items_per_section:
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
                        it["text"] = self._clip_item_text(raw_op.get("text"))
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
                    res_txt = self._clip_item_text(raw_op.get("resolution") or raw_op.get("text") or orig.get("text"))
                    new_item: dict[str, Any] = {
                        "id": self._next_id(dest),
                        "section": dest,
                        "text": res_txt,
                        "resolved_from": orig["id"],
                    }
                    if raw_op.get("source_file") or orig.get("source_file"):
                        new_item["source_file"] = str(raw_op.get("source_file") or orig.get("source_file"))
                    self._sections[dest].append(new_item)
                    if self.max_items_per_section is not None and len(self._sections[dest]) > self.max_items_per_section:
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
                        not_done.append(f"op {n + 1} (compact) has no list `items`")
                        continue
                    old_items = list(self._sections[sec])
                    removed.extend(old_items)
                    self._sections[sec] = []
                    cap_items = new_items_raw[: self.max_items_per_section] if self.max_items_per_section is not None else new_items_raw
                    for entry in cap_items:
                        if isinstance(entry, Mapping):
                            txt = self._clip_item_text(entry.get("text"))
                            sf = entry.get("source_file")
                        else:
                            txt = self._clip_item_text(entry)
                            sf = None
                        if not txt:
                            continue
                        ni: dict[str, Any] = {"id": self._next_id(sec), "section": sec, "text": txt}
                        if sf:
                            ni["source_file"] = str(sf)
                        self._sections[sec].append(ni)
                        added.append(copy.deepcopy(ni))

            if not (added or updated or resolved or removed) and (not_done or not ops):
                return {"ok": False, "error": f"Nothing was noted: {'; '.join(not_done) or 'no op came'}. {HOW_TO_NOTE}", "not_done": not_done, **self._unchanged()}
            by_person = made_now() if first is None else first
            self.revision += 1
            self.updated_at = round(time.time(), 3)
            ev_ts = self.updated_at
            for it in added:
                self._recent_events.append({
                    "kind": "promote",
                    "id": it.get("id"),
                    "section": it.get("section"),
                    "text": str(it.get("text") or "")[:120],
                    "revision": self.revision,
                    "ts": ev_ts,
                })
            for pair in updated:
                aft = pair.get("after") or {}
                self._recent_events.append({
                    "kind": "update",
                    "id": aft.get("id"),
                    "section": aft.get("section"),
                    "text": str(aft.get("text") or "")[:120],
                    "revision": self.revision,
                    "ts": ev_ts,
                })
            for pair in resolved:
                to_it = pair.get("to") or {}
                self._recent_events.append({
                    "kind": "resolve",
                    "id": to_it.get("id"),
                    "section": to_it.get("section"),
                    "text": str(to_it.get("text") or "")[:120],
                    "revision": self.revision,
                    "ts": ev_ts,
                })
            for it in removed:
                self._recent_events.append({
                    "kind": "evict",
                    "id": it.get("id"),
                    "section": it.get("section"),
                    "text": str(it.get("text") or "")[:120],
                    "revision": self.revision,
                    "ts": ev_ts,
                })
            if len(self._recent_events) > 24:
                self._recent_events = self._recent_events[-24:]
            before = {i: set(files) for i, files in self._behind.items()}
            for made, of in (
                *((it, [it, *removed]) for it in added), *((p["after"], [p["before"]]) for p in updated), *((p["to"], [p["from"]]) for p in resolved),
            ):  # `removed`: a shorter list was made from the old one
                self._behind[made["id"]] = sorted(behind.union(*(before.get(it["id"], ()) for it in of)))
                same = next((self._written.get(it["id"]) for it in of if it.get("text") == made.get("text")), None)  # only moved, or another state
                self._written[made["id"]] = same or (ev_ts, any(made is it for it in by_person))
            self._tidy()
        snap = self.snapshot()

        return {
            "ok": True,
            **({"not_done": not_done} if not_done else {}),
            "revision": snap["revision"],
            "tokens": snap["tokens"],
            "added": added,
            "updated": updated,
            "resolved": resolved,
            "removed": removed,
            "snapshot": snap,
        }

    def _unchanged(self) -> dict[str, Any]:
        snap = self.snapshot()
        return {"revision": snap["revision"], "tokens": snap["tokens"], "added": [], "updated": [], "resolved": [], "removed": [], "snapshot": snap}

    def commit_turn_capsule(
        self,
        *,
        turn_index: int,
        turn_summary: str,
        keep_facts: Sequence[Any] = (),
        ruled_out: Sequence[Any] = (),
        open_questions: Sequence[Any] = (),
        call_graph_links: Sequence[Any] = (),
        raw_turn_tokens: int = 0,
        authored_by: str = "model",
        source: str = "",
        own: bool = False,
    ) -> dict[str, Any]:
        """Atomically commit a model-authored Turn Micro-Compact capsule into `W0`. `own`: the summary is in the person's words."""
        ops: list[dict[str, Any]] = []
        summary_clean = self._clip_item_text(turn_summary)
        t_idx = max(1, int(turn_index or 1))
        src_lbl = str(source or f"T{t_idx} {authored_by}").strip()
        if summary_clean:
            ops.append({
                "op": "add",
                "section": "turn_capsules",
                "id": f"C{t_idx}",
                "text": summary_clean,
                "source_file": src_lbl,
            })
        for idx, item in enumerate(notes_meant(keep_facts), start=1):
            txt = text_of_note(item)
            sf = item.get("source_file") or item.get("source") if isinstance(item, Mapping) else source
            if str(txt or "").strip():
                ops.append({
                    "op": "add",
                    "section": "verified_facts",
                    "id": f"F{t_idx}.{idx}",
                    "text": str(txt),
                    "source_file": str(sf or ""),
                })
        for idx, item in enumerate(notes_meant(ruled_out), start=1):
            txt = text_of_note(item)
            sf = item.get("source_file") or item.get("source") if isinstance(item, Mapping) else source
            if str(txt or "").strip():
                ops.append({
                    "op": "add",
                    "section": "ruled_out",
                    "id": f"R{t_idx}.{idx}",
                    "text": str(txt),
                    "source_file": str(sf or ""),
                })
        for idx, item in enumerate(notes_meant(open_questions), start=1):
            txt = text_of_note(item)
            if str(txt or "").strip():
                ops.append({
                    "op": "add",
                    "section": "active_hypotheses",
                    "id": f"H{t_idx}.{idx}",
                    "text": str(txt),
                    "status": "open",
                })
        for idx, item in enumerate(notes_meant(call_graph_links), start=1):
            txt = text_of_note(item)
            if str(txt or "").strip():
                ops.append({
                    "op": "add",
                    "section": "call_graph_links",
                    "id": f"G{t_idx}.{idx}",
                    "text": str(txt),
                })

        diff = self.apply_ops(ops, own=int(own and bool(summary_clean)))
        if not ops:
            diff["error"] = "Nothing was noted: turn_summary is empty, and no facts came with it."
        toks = max(1, int(diff.get("tokens") or 1))
        raw_t = max(0, int(raw_turn_tokens or 0))
        comp_x = round(raw_t / float(toks), 1) if raw_t > 0 else 1.0
        diff.update({
            "turn_index": t_idx,
            "phase": "post_solve",
            "authored_by": str(authored_by or "model"),
            "turn_summary": summary_clean,
            "raw_turn_tokens": raw_t,
            "compression_x": comp_x,
        })
        return diff

    def restore_snapshot(self, snap: Optional[Mapping[str, Any]]) -> dict[str, Any]:
        """Restore `W0` board state from a saved TurnFrame/thread snapshot cleanly."""
        if not isinstance(snap, Mapping) or not snap:
            return self.reset()
        snap = self.without_forgotten(snap)
        with self._lock:
            raw_sections = snap.get("sections") if isinstance(snap.get("sections"), Mapping) else {}
            restored: dict[str, list[dict[str, Any]]] = {s: [] for s in SECTIONS}
            counters: dict[str, int] = {s: 0 for s in SECTIONS}
            for sec in SECTIONS:
                items = raw_sections.get(sec)
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, Mapping):
                            restored[sec].append(copy.deepcopy(dict(it)))
                    counters[sec] = len(restored[sec])
            self._sections = restored
            self._counters = counters
            self.revision = int(snap.get("revision") or 0)
            self.updated_at = float(snap.get("updated_at") or round(time.time(), 3))
            ev = snap.get("recent_events")
            self._recent_events = copy.deepcopy(list(ev))[-12:] if isinstance(ev, list) else []
            self.take_origins(snap)
        return self.snapshot()

    def take_origins(self, snap: Mapping[str, Any]) -> None:
        """Of notes that were just taken from a kept board: what each rests on, when and by whom it was written."""
        self._behind = {str(i): [str(f) for f in files] for i, files in (snap.get("behind") or {}).items()}
        self._written = {str(i): (float(w[0]), w[1]) for i, w in (snap.get("written") or {}).items()}
        rows, seen = [it for items in self._sections.values() for it in items], set()
        for it in rows:
            if (i := str(it.get("id"))) in seen:  # older versions gave the same id twice
                it["id"] = self._own_id(i)
                self._behind[it["id"]] = self._behind.get(i, [])
            seen.add(it["id"])
            # Without a time it is from an older version: no later than the board, and nobody knows whose it is.
            self._written.setdefault(it["id"], self._written.get(i) or (self.updated_at, None))
        for ev in self._recent_events:
            self._written.setdefault(str(ev.get("id")), (self.updated_at, None))

    def render_markdown(self) -> str:
        """Render a compact, <= 600-token Markdown brick for live GPU KV extraction."""
        return self._markdown(self.left_out())

    def _markdown(self, out: Collection[str]) -> str:
        with self._lock:
            return self._in_words({sec: [it for it in self._sections[sec] if it.get("id") not in out] for sec in SECTIONS}, self.revision)

    def _in_words(self, sections: Mapping[str, Sequence[Mapping[str, Any]]], revision: int) -> str:
        lines = [f"### WORKING MEMORY (W0 · rev {revision})"]
        for sec in SECTIONS:
            items = sections.get(sec) or ()
            lines.append(f"## {_HEADER_BY_SECTION[sec]}")
            if not items:
                lines.append("- (none)")
                continue
            for it in items:
                src = f" [{shown_name(it['source_file'])}]" if it.get("source_file") else ""
                st = f" ({it['status']})" if it.get("status") else ""
                lines.append(f"- [{it['id']}]{st} {it['text']}{src}")
        text = "\n".join(lines) + "\n"
        if self.max_w0_tokens is not None and self.max_w0_tokens > 0:
            max_chars = self.max_w0_tokens * 4
            if len(text) > max_chars:
                text = text[: max_chars - 24].rstrip() + "\n... [W0 compacted]\n"
        return text

"""After a restart the open conversation has the files loaded that it had before.

What is written down are names, places and hashes, never texts: `note` with every change of the deck, into the database of
the conversations. `bring_back` reads the files anew, so they come as they are on disk now. What a model may not see now,
or what is gone, stays out, and the person gets one line about it. Studio can be used meanwhile; whatever changes the deck
or asks a question waits until the files are read (`ready`). They are compiled after that, as long as nobody asks.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import re
import threading
from typing import TYPE_CHECKING, Any, Collection, Iterator, Mapping, Optional

from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name
from kvlink.studio.forgotten_since import FORGOTTEN, ForgottenSince, part_names
from kvlink.studio import cuts
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.on_save import NotNow

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

KEY = "deck"
MARKS = ("pinned", "fetched", "why")
LIBRARY = ("readonly", "pinned_library_id", "primer_id", "state_kind", "prefix_zone", "mount_mode")  # what a library writes on its files
GONE, HIDDEN, CUT, OTHER = "not there any more", "hidden from models", "a cut does not fit any more", "cannot be loaded"
PASSAGE = "only a passage of it was loaded, and that is not in the file any more"


def row_of(brick: Mapping[str, Any]) -> dict[str, Any]:
    """What is needed to load this brick again. No text of it."""
    kind = str(brick.get("kind") or "file")
    row = {"id": str(brick["id"]), "kind": kind, "file": brick.get("file"), "tier": str(brick.get("tier") or "T1")}
    row.update({k: brick[k] for k in (*MARKS, *LIBRARY) if brick.get(k) and (k in (*MARKS, "readonly") or brick.get("pinned_library_id"))})
    if kind == "subdoc":
        row["asked"] = brick.get("asked") or {"slice_key": brick.get("slice_key")}
    elif kind == "crate":
        row.update(members=list(brick["members"]), crate_dir=brick.get("crate_dir"))
    elif brick.get("sliced") and brick.get("file_range"):
        row.update(range=[int(n) for n in brick["file_range"]], hash=brick.get("content_hash"))
    elif not brick.get("file"):
        row["title"] = str(brick.get("title") or "")[:80]
    return row


def _is_row(row: Any) -> bool:
    if not (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("kind"), str)):
        return False
    words = isinstance(row.get("file"), (str, type(None))) and row.get("tier") in ("T0", "T1", "T2", "T3")
    asked, members, place = row.get("asked", {}), row.get("members", []), row.get("range", [0, 0])
    return (
        words and isinstance(asked, dict) and isinstance(asked.get("slice_key"), (str, type(None)))
        and all(type(asked.get(k)) in (int, type(None)) for k in ("start_char", "end_char"))
        and isinstance(members, list) and all(isinstance(m, str) for m in members) and (row["kind"] != "crate" or bool(members))
        and isinstance(place, list) and len(place) == 2 and all(type(n) is int and n >= 0 for n in place)
        and all(isinstance(row.get(k, ""), str) for k in ("title", "hash", "crate_dir", "fetched", *LIBRARY[1:]) if row.get(k) is not None)
    )


class PassageGone(LookupError):
    """The excerpt that was loaded is not in the file as it is now. The whole file is more than the person chose."""


class DeckAgain:
    def __init__(self, kernel: StudioKernel) -> None:
        self.kernel = kernel
        self.ready = threading.Event()  # the files are read; the deck is what the person had
        self.ready.set()
        self.line = ""  # what did not come back
        self._shown = False
        self._still = 0  # above 0 the deck is on its way to another state, which is not the one to remember
        self._last: Optional[str] = None
        self._unwritten = False  # what is loaded now could not be written down
        self.noted: Any = None  # state of the deck that was looked at last
        self._left: dict[str, list[str]] = {}  # why -> what did not come
        self._thread: Optional[threading.Thread] = None

    # -- writing down

    @contextlib.contextmanager
    def on_the_way(self) -> Iterator[None]:
        """In here the deck is taken apart and put together again. Whoever ends the program meanwhile finds the deck of before."""
        with self.kernel._lock:
            self._still += 1
        try:
            yield
        finally:
            with self.kernel._lock:
                self._still -= 1
        self.note()

    def note(self) -> None:
        k = self.kernel
        with k._lock:
            if self._still or k._closed or not k.auto_persist:
                return
            self.noted = (k.bus_revision, k.active_thread_id)
            rows = [
                row_of(b) for b in k.active_bricks
                if b.get("tier") not in ("T3", "W0") and b.get("ttl_turns") is None and b.get("id") != "t0_repo_anchor" and not b.get("auto_generated")
                and not k._is_other_threads_brick(b, k.active_thread_id)
            ]
            said = json.dumps({"thread": k.active_thread_id, "bricks": rows, **({"for": "agent"} if k.stores_for_agent() else {})}, ensure_ascii=False)
            if said == self._last:
                self._unwritten = False
                return
            try:
                k.time_machine.set_meta(KEY, said)
                self._last, self._unwritten = said, False
            except Exception:
                self.noted, self._unwritten = None, True  # a full disk is no reason to refuse a file; the next join tries again

    def rows(self) -> Optional[list[dict[str, Any]]]:
        """The deck that was written down for the open conversation. None: there is none, or it is damaged."""
        k = self.kernel
        try:
            said = json.loads(k.time_machine.get_meta(KEY) or "null")
        except (ValueError, RecursionError):
            return None
        if not isinstance(said, dict) or said.get("thread") != k.active_thread_id or not isinstance(said.get("bricks"), list):
            return None
        if said.get("for") == "agent":
            k.store_for_agent()
        return [r for r in said["bricks"] if _is_row(r)]

    def ids(self) -> set[str]:
        return {r["id"] for r in self.rows() or ()}

    # -- bringing back

    def start(self) -> None:
        """Called once, when Studio starts."""
        if not self.kernel.auto_persist:
            return
        self.ready.clear()
        self._thread = threading.Thread(target=self._run, name="studio-deck", daemon=True)
        self._thread.start()

    def wait(self, seconds: Optional[float] = None) -> None:
        if threading.current_thread() is not self._thread:
            self.ready.wait(seconds)

    def _run(self) -> None:
        k = self.kernel
        try:
            asking = None
            if self.rows() != [] and hasattr(k.adapter, "look_for_old_bricks"):
                asking = threading.Thread(target=self._old_bricks, args=(k.adapter,), name="studio-old-bricks", daemon=True)
                asking.start()  # while the files are read
            some = self.bring_back()
            if asking is not None:
                asking.join(1.0)
        except Exception as e:  # Studio starts in any case
            print(f"[kvlink-studio] The files of the last time could not be loaded: {type(e).__name__}: {e}", flush=True)
            some = False
        finally:
            self.ready.set()
        if some and not k._closed:
            k.emit("state_sync", {"reason": "deck_again", "bus_revision": k.bus_revision})
            with contextlib.suppress(NotNow, Exception):
                k.compile_ahead()  # one file after the other; it stops as soon as somebody asks
            if not k.in_the_way():
                k._try_sync_kv_nonfatal()

    def _old_bricks(self, adapter: Any) -> None:
        with contextlib.suppress(Exception):
            adapter.look_for_old_bricks()
            self.kernel._stores_behind()  # asks the server now, so that its answer is there before the first question

    def bring_back(self) -> bool:
        k = self.kernel
        rows = self.rows()
        if rows is None:  # from a Studio that did not write it down yet
            k._fronts.open_thread(k.active_thread_id)
            thr = k.threads.get(k.active_thread_id) or {}
            ids, gone = k._thread_files(k.active_thread_id)
            refs = [str(r) for r in dict.fromkeys([*(thr.get("mounted_brick_ids") or []), *gone])]
            ids = k._file_ids(refs, ids)
            rows = [{"id": ids.get(r, r), "kind": "file" if r in ids else "", "file": r if r in ids else None,
                     "tier": "T2" if r == thr.get("hot_brick_id") else "T1"} for r in refs]
        if not rows:
            return False
        names = {r["file"]: r["id"] for r in rows if r.get("file") and r["kind"] != "subdoc"}
        names.update({n: "" for r in rows for n in (r.get("members") or [r["file"]] if r.get("file") or r.get("members") else []) if n not in names})
        now = dict(zip(names, k._files_now([(i, n) for n, i in names.items()])))
        left = self._left = {}
        came: dict[str, dict[str, Any]] = {}  # brick -> its row
        with self.on_the_way(), k.quietly():
            for row in rows:
                if k._closed:
                    return False
                try:
                    bid = self._load(row, now)
                    came[bid] = row
                except FileNotFoundError:
                    left.setdefault(GONE, []).append(self._name(row))
                except AccessDeniedByGuardrail:
                    left.setdefault(HIDDEN, []).append(self._name(row))
                except (cuts.CutUnclear, cuts.CutRefused):
                    left.setdefault(CUT, []).append(self._name(row))
                except ForgottenSince:
                    left.setdefault(FORGOTTEN, []).append(self._name(row))
                except PassageGone:
                    left.setdefault(PASSAGE, []).append(self._name(row))
                except Exception:
                    left.setdefault(OTHER, []).append(self._name(row))
            with k._lock:
                place = {i: n for n, i in enumerate(came)}
                for b in k.active_bricks:
                    row = came.get(str(b["id"]))
                    if row:
                        b["tier"] = row["tier"]
                        b.update({key: row[key] for key in (*MARKS, *LIBRARY) if row.get(key)})
                k.active_bricks = k._order_bricks_by_laws(sorted(k.active_bricks, key=lambda b: place.get(str(b["id"]), len(place))))
                k.bus_revision += 1
        k._save_persisted_vault()
        if left:
            self.line = "Not loaded again after the restart: " + "; ".join(f"{_some(n)} ({why})" for why, n in left.items()) + "."
        return True

    @staticmethod
    def _name(row: Mapping[str, Any]) -> str:
        return shown_name(row.get("file") or row.get("title") or row.get("crate_dir") or row["id"])

    def _text(self, rel: str) -> tuple[str, str]:
        """The text of a file, if a model may see it now, and where the file is."""
        k = self.kernel
        if not rel or not (k.workspace_root / rel).is_file():
            raise FileNotFoundError(rel)
        view = k.resolve_view(None, actor="agent")
        if not k.is_path_visible_in_view(rel, view):
            raise AccessDeniedByGuardrail(rel, "Hidden from models", actor="agent", mode="deny")
        text, rel, _, _ = k.text_for_model(rel, actor="human")
        if not k.is_path_visible_in_view(rel, view, content=text):
            raise AccessDeniedByGuardrail(rel, "Hidden from models", actor="agent", mode="deny")
        return text, rel

    def _load(self, row: Mapping[str, Any], now: Mapping[str, str]) -> str:
        """Load what this row names. Returns the id of the brick."""
        k, kind, tier = self.kernel, row["kind"], "T1" if row["tier"] == "T0" else row["tier"]
        if kind == "crate":
            return self._load_group(row, now)
        if k.forgotten_since.any_of((row.get("file"), now.get(row.get("file") or "", "")), 0.0, part_names(row)):
            raise ForgottenSince
        if not row.get("file"):
            brick = k.mount_entity(row["id"], tier=tier, undo=False)["brick"]
            return str(brick["id"])
        rel = now.get(row["file"], "")
        if kind == "subdoc":
            if not rel:
                raise FileNotFoundError(row["file"])
            if not k.is_path_visible_in_view(rel, k.resolve_view(None, actor="agent")):
                raise AccessDeniedByGuardrail(rel, "Hidden from models", actor="agent", mode="deny")
            asked = {key: row["asked"].get(key) for key in ("slice_key", "start_char", "end_char")}
            return str(k.mount_subdoc(rel, **asked, tier=tier)["brick"]["id"])
        text, rel = self._text(rel)
        part = _part(text, row) if row.get("range") else None
        if row.get("range") and part is None:
            raise PassageGone(rel)
        return str(k.mount_file(rel, tier=tier, content_override=part)["brick"]["id"])

    def _load_group(self, row: Mapping[str, Any], now: Mapping[str, str]) -> str:
        """Several files in one brick, as the coding agent packs them. One that does not come is named, the others are loaded."""
        k, texts = self.kernel, {}
        for m in row["members"]:
            if k.forgotten_since.any_of((m, now.get(m, "")), 0.0):
                self._left.setdefault(FORGOTTEN, []).append(shown_name(m))
                continue
            try:
                text, rel = self._text(now.get(m, ""))
                texts[rel] = text
            except (FileNotFoundError, AccessDeniedByGuardrail) as e:
                self._left.setdefault(GONE if isinstance(e, FileNotFoundError) else HIDDEN, []).append(shown_name(m))
        if texts:
            folder = str(row.get("crate_dir") or "root")
            for rel, text in texts.items():
                k.index_file(rel, text)
            with k._lock:
                k.active_bricks.append(self.group(row["id"], folder, row["tier"], texts))
        return row["id"]

    def group(self, brick_id: str, folder: str, tier: str, texts: Mapping[str, str]) -> dict[str, Any]:
        """A brick of several files, as the coding agent packs them."""
        from kvlink.studio.kernel import _content_hash

        body = "\n".join(f"### FILE: {shown_name(m)}\n{t.rstrip()}\n" for m, t in texts.items()) + "\n"
        return {
            "id": brick_id, "entity_id": brick_id, "title": f"crate:{folder} ({len(texts)} files)", "file": None, "crate_dir": folder,
            "tier": tier, "kind": "crate", "members": list(texts), "member_contents": dict(texts),
            "member_hashes": {m: _content_hash(t) for m, t in texts.items()}, "residency": "TEXT_ONLY",
            "rev": self.kernel._brick_rev_for(brick_id, body, None), "pinned": False, "tokens": max(64, estimate_tokens(body)), "content": body,
            "content_hash": _content_hash(body), "tags": ["crate", "immutable_t1"], "excised_ranges": [],
        }

    def lines(self, person: bool = True) -> list[str]:
        if self.line and person:
            self._shown = True
        unwritten = "Which files are loaded now could not be written down (is the disk full?). Until that works, a restart brings back the files from before."
        return [*filter(None, [self.line, unwritten if self._unwritten and person else ""])]

    def asked(self) -> None:
        """With the next question the line has done its work, if somebody saw it."""
        if self._shown:
            self.line = ""


def _part(text: str, row: Mapping[str, Any]) -> Optional[str]:
    """The excerpt of this row in the text as it is now: at its old place, or at the start of another line."""
    from kvlink.studio.kernel import _content_hash

    a, b = row["range"]
    size = b - a
    if size <= 0:
        return None
    at = a
    starts = itertools.islice(itertools.chain([0], (m.end() for m in re.finditer("\n", text))), 50_000_000 // size)
    while at is not None:
        if _content_hash(text[at : at + size]) == row.get("hash"):
            return text[at : at + size]
        at = next(starts, None)
    return None


def _some(names: Collection[str], most: int = 5) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")

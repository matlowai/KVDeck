"""What the person made another KVDeck of the same project forget is forgotten here too.

Every Forget stands in `forgotten.jsonl` with its time (`talk_place`), whoever carried it out. The time to compare it with belongs to the
file that is loaded in this kernel (`read`), not to the project: loaded again there does not mean that the old text here is wanted.

`hold` takes such files out of all that a request is made of. It is asked where the list of cuts is asked, so before every request of a
run, only looks at the disk and may run under the kernel's lock. `finish` does the rest: Undo, the model server, the line for the person.
Between two questions `_listen` hears of it by a file notification, so that the model server does not keep the text until somebody asks.
A Studio that was closed meanwhile does it at its start (`start`).
"""
from __future__ import annotations

import contextlib
import json
import os
import select
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, Optional

from kvlink.shown_name import shown_name
from kvlink.studio import second_try, undo_marks
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.forget_words import clean_audit, in_audit
from kvlink.studio.forgotten_since import part_names
from kvlink.studio.on_save import Notices
from kvlink.talk_place import FORGOTTEN, _there

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

KEY = "forgotten_in_undo"  # name -> the last Forget that the kept Undo list has seen


def line(names: Iterable[str]) -> str:
    """For the person."""
    names = sorted(names)
    return f"Forgotten in another KVDeck, so no longer loaded here: {', '.join(map(shown_name, names))}. Load {'it' if len(names) == 1 else 'one'} by name if you want it."


class Elsewhere:
    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self._seen = 0.0  # what was loaded up to then has its time
        self._known: Any = None  # the state of `forgotten.jsonl` for which the steps of Undo were gone through
        self._read: dict[str, float] = {}  # brick -> when its text was read. Not in the brick: agents see those
        self._fine: dict[str, Any] = {}  # brick -> what it was compared with
        self._owed: list[dict[str, Any]] = []  # taken out, and `finish` has not done the rest
        self._done: dict[str, float] = {}  # name -> the last Forget that Undo knows
        self._fronts: dict[Any, float] = {}  # the same for what stands in front of other files, and for parts
        self._said: set[str] = set()  # Undo has said of these that they stay out
        self._work = threading.Lock()
        self._bell: Optional[int] = None  # its end ends the thread that listens
        self._thread: Optional[threading.Thread] = None
        self._heard = False  # it was started once, or cannot be had here

    def start(self) -> None:
        """What was forgotten while this Studio was closed leaves its Undo list, and what it had taken out then."""
        k = self._k
        with k._lock:
            now = saved = time.time()
            with contextlib.suppress(OSError):
                saved = k.vault_path.stat().st_mtime
            for b in (*k.active_bricks, *k.vault_bricks.values()):  # read before the list was written; and somebody can have loaded the file again since it was forgotten
                self._read[str(b["id"])] = min(saved, *map(k.forgotten_since.when_loaded, _files(b) or [""]))
            self._seen = now
        with contextlib.suppress(Exception):  # there is none: then all of it is looked at
            self._done = {str(n): float(at) for n, at in json.loads(k.time_machine.get_meta(KEY) or "{}").items()}
            self._fronts = dict(self._done)
        self.look(sync=False)

    def read(self, brick_id: Any, at: float) -> None:
        """Somebody has loaded this by its name, and it was read from the disk then."""
        self._read[str(brick_id)] = at

    def look(self, sync: bool = True) -> None:
        self.hold()
        self.finish(sync)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.look(sync=False)
        with self._k._lock:
            bell, thread, self._bell, self._heard = self._bell, self._thread, None, True
        if bell is not None:
            os.close(bell)
        if thread and thread is not threading.current_thread():
            thread.join(2.0)  # it may be waiting for the server

    def _start_to_listen(self) -> None:
        """As soon as something lies on a server that stores files. Others have the text only while they answer. Nothing is written for it."""
        if self._heard or not isinstance(self._k.adapter, HeliosAdapter):
            return
        self._heard, notices = True, Notices()
        if notices.fd < 0:  # macOS, Windows: the next question does it
            return
        hear, self._bell = os.pipe2(os.O_CLOEXEC)
        self._thread = threading.Thread(target=self._listen, args=(hear, notices), name="kvdeck-forgotten", daemon=True)
        self._thread.start()

    def _listen(self, hear: int, notices: Notices) -> None:
        k = self._k
        try:
            place, watched = k.forgotten_since.talks(anew=True), ""
            while True:
                news = notices.read()
                if any(what & notices.GONE for what, _ in news):
                    watched = ""
                while (folder := str(_there(place.folder))) != watched:  # the first Forget or talk makes it. Until then the nearest one above it is watched
                    if watched:
                        notices.drop(watched)
                    if not notices.add(folder):
                        return
                    watched, news = folder, [(notices.LOST, "")]  # something can have come before it was watched
                if watched == str(place.folder) and any(name == FORGOTTEN or what & notices.ODD for what, name in news):
                    with contextlib.suppress(Exception):  # the server is away: the question does it
                        self.look(sync=not k.in_the_way())
                if hear in select.select([hear, notices.fd], [], [])[0]:
                    return
        except (OSError, ValueError):
            return
        finally:
            notices.close()
            os.close(hear)

    def mine(self, names: Collection[str], at: float, title: str, parts: Collection[tuple[str, str]] = ()) -> None:
        """A Forget that this kernel carries out. `parts`: as `Since.known` names them."""
        self._done.update(dict.fromkeys(names, at))
        self._fronts.update(dict.fromkeys((*names, *parts), at))
        self._said -= {*names, title}
        self._note()

    def once(self, names: Iterable[str]) -> list[str]:
        """Which of these Undo has to name as forgotten: each only once, and not with every step that had it."""
        new = [n for n in dict.fromkeys(names) if n not in self._said]
        self._said.update(new)
        return new

    def _note(self) -> None:
        k = self._k
        if k.undo_kept.alone and k.auto_persist:
            with contextlib.suppress(Exception):  # the disk is full: the next start looks at all of it once more
                k.time_machine.set_meta(KEY, json.dumps(self._done, ensure_ascii=False))

    # -- out of the deck, at once

    def hold(self) -> None:
        k = self._k
        with k._lock:
            since, self._seen = self._seen, time.time()  # before the list is read
            files, parts, stamp = k.forgotten_since.known()
            mine = [*k.active_bricks, *k.vault_bricks.values()]
            for b in mine:
                self._read.setdefault(str(b["id"]), since)  # it was not here at the last look, so it was loaded after that
            if mine:
                self._start_to_listen()
            if not (newest := max((*files.values(), *parts.values()), default=0.0)):
                return
            renames, there = k._renames(), lambda n: (k.workspace_root / n).exists()
            key = (stamp, len(renames))

            def gone(b: Mapping[str, Any], until: float = time.time()) -> list[str]:
                """The files of this brick that were forgotten after it was read. A part that was forgotten by itself: its file, and no other part of
                it is meant. `until`: it was read before that."""
                at = min(until, self._read.get(str(b["id"]), until))
                if at >= newest or b.get("auto_generated"):
                    return []
                called = part_names(b) or [""]
                return [n for n in _files(b) if any(files.get(m, 0.0) > at or any(parts.get((m, p), 0.0) > at for p in called) for m in undo_marks.same_file([n], renames, there))]

            for b in mine:
                now = self._read.get(str(b["id"])), key
                if self._fine.get(str(b["id"])) == now:
                    continue
                if names := gone(b):
                    self._take_out(b, names)
                else:
                    self._fine[str(b["id"])] = now
            if self._known != key:
                self.out_of_steps(gone)
                self._known = key
                here = {str(b["id"]) for b in (*k.active_bricks, *k.vault_bricks.values())} | k._parked.keys() | {row[0] for row in k._spares.values()} | {str(b["id"]) for bricks in k._away.values() for b, _ in bricks}
                self._read = {i: at for i, at in self._read.items() if i in here}
                new = [n for n, at in files.items() if at > self._fronts.get(n, 0.0)]  # it may be out already, and others were compiled behind it
                lost = [part for part, at in parts.items() if at > self._fronts.get(part, 0.0)]
                if new or lost:
                    self._fronts = {**files, **parts}
                    kept = {i: k.kept.made.get(h) for i, h in (*k._parked.items(), *((row[0], h) for h, row in k._spares.items()))}  # of another conversation, only the server has it
                    also = [i for i, m in kept.items() if m is not None and gone(m.brick, since)]
                    for i in also:
                        k._parked.pop(i, None)
                    if hit := [*also, *self._behind(new), *(h for _, p in lost if p and p not in here for h in self._behind((), p))]:
                        self._owed.append({"id": hit[0], "hit": hit, "said": [], "title": ", ".join(map(shown_name, new or dict.fromkeys(n for n, _ in lost)))})
                    for name, bricks in list(k._away.items()):  # not on the disk now, perhaps because of another Git branch: it does not come back with the file
                        if out := [b for b, _ in bricks if name in (gone(b) if str(b["id"]) in self._read else gone(b, since))]:
                            k._away[name] = [row for row in bricks if not any(row[0] is b for b in out)]
                            self._owed += [{"id": str(b["id"]), "hit": [], "said": _called(b, [name]), "title": str(b.get("title") or name)} for b in out]
                            if not k._away[name]:
                                del k._away[name]

    def out_of_steps(self, gone: Callable[[Mapping[str, Any], float], Collection[str]]) -> None:
        """Steps of Undo that load files leave these out, and Undo names them. `gone`: which files of a brick, that was read before the time of the step."""
        for e in self._k.undo_stack:
            for key in ("active_bricks", "vault_bricks"):
                kept = (e.get("revert") or {}).get(key)
                for b in list(kept.values() if isinstance(kept, dict) else kept or ()):
                    if not (names := gone(b, e["ts"])):
                        continue
                    rest = self._rest_of(b, names)
                    if isinstance(kept, dict):
                        kept.pop(b["id"], None)
                        kept.update({rest["id"]: rest} if rest else {})
                    else:
                        kept[:] = [x for y in kept for x in ([y] if y is not b else [rest] if rest else [])]
                        e["forgotten"] = list(dict.fromkeys([*(e.get("forgotten") or ()), *_called(b, names)]))

    def _rest_of(self, b: Mapping[str, Any], names: Collection[str]) -> Optional[dict[str, Any]]:
        """A group of files without these. None: nothing is left of it."""
        texts = {m: str(t) for m, t in (b.get("member_contents") or {}).items() if m not in names}
        return self._k.deck.group(str(b["id"]), str(b.get("crate_dir") or "root"), str(b["tier"]), texts) if texts and b.get("members") else None

    def _take_out(self, b: dict[str, Any], names: list[str]) -> None:
        k, i = self._k, str(b["id"])
        rest = self._rest_of(b, names)
        if any(x is b for x in k.active_bricks):
            k.active_bricks = [x for y in k.active_bricks for x in ([y] if y is not b else [rest] if rest else [])]
        else:
            k.vault_bricks.pop(i, None)
            k.vault_bricks.update({i: rest} if rest else {})
        for held in (k._active_helios_ids, k._active_brick_keys, k.brick_page_map, k._cuts_held, k._parked, self._fine):
            held.pop(i, None)
        k._pending_patch_ids.discard(i)
        k._stay.discard(i)
        for name in names:
            k.cow_tracker.forget(name, i)
        hit = self._behind(names, i)
        k.bus_revision += 1
        self._owed.append({"id": i, "hit": hit, "title": str(b.get("title") or i) if rest is None else ", ".join(names), "said": _called(b, names)})

    def _behind(self, names: Collection[str], brick_id: str = "") -> list[str]:
        """The bricks that were compiled behind this text. They are compiled anew without it."""
        k = self._k
        hit = k._fronts.forget(brick_id, names)
        for i in hit:
            k._parked.pop(i, None)
            if i in k.vault_bricks:
                k.vault_bricks[i]["residency"] = "TEXT_ONLY"
                for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                    k.vault_bricks[i].pop(key, None)
        k._last_sync_fast_key = k._last_sync_fast_res = None
        return hit

    # -- the rest

    def finish(self, sync: bool = True) -> None:
        k = self._k
        if not self._work.acquire(blocking=False):  # somebody is at it, and nothing of it is in a request any more
            return
        try:
            with k._lock:
                owed, self._owed = self._owed, []
            self._out_of_undo()
            if not owed:
                return
            self._off_the_server(owed)
            k._save_persisted_vault()
            if gone := {n for o in owed for n in o["said"]}:
                k.emit("notice", {"text": line(gone), "left_the_deck": True})
            k.emit("state_sync", {"reason": "kv_forget", "bus_revision": k.bus_revision})
        finally:
            self._work.release()
        if sync:
            k._try_sync_kv_nonfatal()  # what stood behind it is compiled without it, as after a Forget here

    def _out_of_undo(self) -> None:
        """The texts of files that Undo keeps go, up to the time of the Forget. What was written after it stays, and all of a file of which only a
        part was forgotten: Undo keeps whole files, and nobody has named the rest of it."""
        k = self._k
        files = k.forgotten_since.known()[0]
        if not (new := {n: at for n, at in files.items() if at > self._done.get(n, 0.0)}):
            return
        on_disk = {n: d for n in new if (d := second_try._on_disk(k, n))}
        groups: dict[float, set[str]] = {}
        for name in self._kept_of(new, on_disk):  # of the others nothing is here, and each would cost a pass with a write
            groups.setdefault(new[name], set()).add(name)
        for at, names in sorted(groups.items()):
            texts = [on_disk[f] for f in names if f in on_disk]
            _, left = k.undo_kept.forget(names, before=at)
            if at_work := second_try.forget_texts(k, names, before=at):
                left.update(at_work)
            if k.auto_persist and not clean_audit(k.guardrails.audit_path, str(k.workspace_root), names, texts, before=at):
                left["audit"] = f"commands in the record of what was allowed ({k.guardrails.audit_path})"
            if left := {place: words for place, words in left.items() if place not in ("aside", "other", "damaged")}:
                k.forget_left.note(f"elsewhere:{at}", ", ".join(map(shown_name, sorted(names))), names, names, [], left, at)
        k.event_journal.forget(new, on_disk.values())
        self._said -= new.keys()
        self._done = dict(files)
        self._note()

    def lines(self) -> list[str]:
        """For the person: what Undo may still have, because an older version did not write down clearly what was forgotten."""
        k, unsure = self._k, self._k.forgotten_since.unsure
        with k._lock:
            names = sorted(unsure and {f for e in k.undo_stack for f, d in k._files_before(e).items() if d and e["ts"] <= unsure.get(f, 0.0)})
        if not names:
            return []
        some = ", ".join(map(shown_name, names))
        return [f"Earlier texts of {some} may still be in Undo. An older version of KVDeck wrote down more than one name with a file that you forgot, and another file can have had "
                "such a name since. They leave with the oldest steps, or when you load such a file and forget it."]

    def _kept_of(self, new: Mapping[str, float], on_disk: Mapping[str, bytes]) -> set[str]:
        """Of these files those of which Undo, a second try or the record of commands may have something."""
        k = self._k
        if k._active_coding_runners or k.agent_runs.ran_on._of or k.agent_runs._back is not None:  # they hold texts of their own
            return set(new)
        with k._lock:
            kept = {str(f) for e in k.undo_stack for f in (*k._files_before(e), *(e["revert"].get("wrote") or ()))}
        kept |= {str(f) for r in k.shelf._read("") for f in (r["path"], r["came"])}
        if k.auto_persist:
            kept |= in_audit(k.guardrails.audit_path, str(k.workspace_root), new, on_disk)
            with contextlib.suppress(OSError):  # there is none
                tried = second_try.Note.path(k).stat().st_mtime
                kept |= {n for n, at in new.items() if at >= tried}
        return new.keys() & kept

    def _off_the_server(self, owed: list[dict[str, Any]]) -> None:
        k = self._k
        k.forget_left.here()
        of = {**{i: o for o in owed for i in o["hit"]}, **{o["id"]: o for o in owed}}
        before = set(k.adapter._id_to_key) if isinstance(k.adapter, HeliosAdapter) else set()  # what is made later is clean
        refused = {}
        for n, i in enumerate(ids := list(of)):
            if why := k._drop_on_server(i):
                refused[i] = i
                if why != "in use":  # the server does not answer: do not wait for it once per brick
                    refused.update({j: j for j in ids[n:]})
                    break
        if isinstance(k.adapter, HeliosAdapter):
            with k.adapter._cache_lock:
                refused = {h: key[0] for h, key in k.adapter._id_to_key.items() if h in before and key[0] in of}
        with k._lock:
            for h, i in refused.items():
                k._not_forgotten[h] = str(of[i]["id"])
                k._forgotten_titles[str(of[i]["id"])] = str(of[i]["title"])
        k.forget_left.write()


def _files(b: Mapping[str, Any]) -> list[str]:
    return [str(f) for f in (b.get("file") or b.get("source_file"), *(b.get("members") or ())) if f]


def _called(b: Mapping[str, Any], names: list[str]) -> list[str]:
    """How the person knows it."""
    return [str(b.get("title") or b["id"])] if b.get("kind") == "subdoc" else names


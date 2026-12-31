"""A question in `kvdeck chat` is about the files as they are on disk now, whoever changed them.

An editor, Git, a formatter or KVDeck Studio can change, rename or delete a loaded file while the chat runs. So before each
question, and before each round of the agent, the loaded files are looked at as Studio does it (`read_changed_files`):
time, size and number of a file, and only if one of them is new the file is read. Nothing here decides what a model may
see: every text goes in through `mount_file_text` and `patch_file_text`, which ask the rules and the cuts.
"""
from __future__ import annotations

import contextlib
import os
import stat
import time
from typing import TYPE_CHECKING, Any, Collection, Iterable, Iterator, Optional

from kvlink.folder_walk import PICTURE_LIMIT, walk_names
from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name
from kvlink.studio import full_card, renames
from kvlink.studio.cuts import WAITS
from kvlink.studio.file_tags import settled
from kvlink.studio.graph import IndexerRegistry
from kvlink.studio.hidden_marks import born
from kvlink.studio.kernel import _some, _stamp
from kvlink.studio.line_ends import plain, text_of
from kvlink.studio.on_save import NotNow, OnSave

from .tools import _BASH_SCAN_SKIP_DIRS, CutWaits, FileNotLoaded, WorkspaceSecurityError, is_text, text_sha

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

TICK_NS = 50_000_000  # as in `settled`
STEP_S = 0.06  # a little longer than that
SECONDS = 4.0  # so long files that changed are compiled before a question. A compile takes about one second
FEW = 4  # so many keep their order, in which one stands behind the other
GAP = "\n# ... (elided) ...\n"  # between the pieces of a slice, see `extract_surgical_slice`


class DiskLook:
    def __init__(self, runtime: "KVOSRuntime") -> None:
        self._rt = runtime
        self._looked: dict[str, tuple[Any, Any]] = {}  # loaded file -> (state on disk, hash of the loaded text) that go together
        self._numbers: Optional[dict[str, tuple[tuple[int, ...], int]]] = None  # what each file was at the first question, and when that was
        self._asked_after: set[str] = set()  # files behind earlier answers and lines that are gone, looked for once under another name
        self._followed: set[str] = set()  # names in the rules that fit no file, looked for once under another name
        self._seen: dict[str, dict[str, Any]] = {}  # file -> what tells it under another name (`renames.seen_now`)
        self._last = 0  # when all loaded files were looked at
        self._kept: dict[str, tuple[Any, Optional[str]]] = {}  # text of a bookmark, and the other one that the disk had (None: no file)
        self._away: dict[str, bool] = {}  # loaded files that are not on disk now, perhaps only because of another Git branch -> pinned
        self._early: dict[str, str] = {}  # file that was taken over when it was saved -> what came of it; told with the next question

    # What is on disk

    def _state(self, base: str) -> Any:
        """None: there is no such file. False: that cannot be told just now."""
        try:
            st = os.stat(os.path.join(self._rt.workspace_root, base))
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (OSError, ValueError):
            return False
        return _stamp(st) if stat.S_ISREG(st.st_mode) else None

    def _was_there(self, base: str) -> bool:
        """A program can load a text that is no file. Such a text is not gone."""
        return base in self._seen or base in self._rt.tools._touched_files

    def _text(self, base: str, raw: Optional[bytes] = None) -> str:
        """What may be loaded of a file. Raises CutWaits, OSError, and FileNotLoaded for a file that is no text any more."""
        raw = (self._rt.workspace_root / base).read_bytes() if raw is None else raw
        if not is_text(raw):
            raise FileNotLoaded(base, ValueError("it is no text file any more."), alone=True)
        return self._rt.tools.without_cuts(base, text_of(raw))

    def _is_loaded_text(self, lid: str, text: str) -> bool:
        """Whether the text of the file is the one that counts as loaded. A slice is, as long as its pieces stand in the file."""
        rt = self._rt
        had = rt._file_sources.get(lid, "")
        if "::" in lid and had.startswith("# SURGICAL AST SLICE: "):
            whole = "\n".join(["", *text.splitlines(), ""])
            return all(f"\n{piece}\n" in whole for piece in had.partition("\n")[2].removesuffix("\n").split(GAP))
        return rt._content_shas.get(lid) in (text_sha(text), text_sha(plain(text)))

    def has_text(self, lid: str, text: str) -> bool:
        """Whether the very brick of a file, or of a slice, holds this text under this name."""
        made = self._rt._compiled.get(self._rt._handles.get(lid, ""))
        if made is None:
            return self._rt._content_shas.get(lid) in (text_sha(text), text_sha(plain(text)))
        return made.content in (text, plain(text)) and self._has_its_name(lid)

    def _has_its_name(self, lid: str) -> bool:
        made = self._rt._compiled.get(self._rt._handles.get(lid, ""))
        return made is None or made.body.startswith(f"# FILE: {shown_name(lid)}\n")

    def loaded(self, lid: str, content: str) -> None:
        """A file has just been loaded. Note what tells it if it gets another name before the next look."""
        base, _, part = lid.partition("::")
        self._away.pop(lid, None)
        at = time.time_ns() - TICK_NS
        whole = not part and not self._rt.tools.has_cut(base)
        if seen := renames.seen_now(self._rt.workspace_root / base, content if whole else None):
            self._seen[base] = {**seen, "at": at}

    # The look

    def look(self) -> None:
        """Bring what is loaded to what is on disk. The person and the model hear of it only if something is different."""
        end = time.monotonic() + OnSave.REST_S
        first = True
        while True:
            changed, gone, back, rests = self._compare()
            if rests and not (first and gone) or time.monotonic() >= end:
                break
            # A file is being saved right now: it may be half written, or gone until its new text gets its name. Nothing tells
            # when that is over, so it is looked at again, for a third of a second at most. The next question looks once more.
            time.sleep(STEP_S)
            first = False
        if changed or gone or back or self._early:
            self._follow(changed, gone, back)
        self._last = time.time_ns()

    # While nobody asks (`saved_files`)

    def take_saved(self, name: str) -> bool:
        """This loaded file has just been saved: take over its text and compile it. Whether there was a new one.

        A file that is gone, hidden, or made before something was cut out is left to the question. Raises NotNow if the server is busy
        or has no room for it beside the files that are there."""
        rt = self._rt
        self.locks_go_along()  # a hidden file may have got this name
        if name not in rt._mounted or not rt.tools.may_refresh(name) or self._cut_since():
            return False
        if name not in self._compare({name})[0]:
            return False
        self._ask_for_room(name)
        self._follow([name], [], [], ahead=True)
        return True

    def take_moved(self) -> bool:
        """Git is through with the files of the project: put out the loaded ones that it took away, or load one that it brought back."""
        rt = self._rt
        self.locks_go_along()
        if self._cut_since():
            return False
        _, gone, back, _ = self._compare(())
        back = [lid for lid in back if rt.tools.may_refresh(lid.partition("::")[0])]
        if gone:
            self._follow([], gone, [], ahead=True)
        elif back:
            self._ask_for_room(back[0])
            self._follow([], [], back[:1], ahead=True)
        return bool(gone or back)

    def _cut_since(self) -> bool:
        """The next question loads again what was made before a cut (`follow_cuts`). Until then nothing is made behind it."""
        rt = self._rt
        rt.tools.cuts.look()
        return any(rt._before_a_cut(h) for h in rt._active_engine_ids())

    def _ask_for_room(self, lid: str) -> None:
        rt = self._rt
        said = rt.adapter.metrics() if hasattr(rt.adapter, "metrics") else {}
        room = full_card.Room(said)
        if not room.known or said.get("flare_pending_requests") or int(said.get("flare_active_requests") or 0) > OnSave.MOST_BESIDE:
            raise NotNow
        with contextlib.suppress(OSError):
            tokens = estimate_tokens(self._text(lid.partition("::")[0]))
            if room.short(room.for_bricks([{"tokens": tokens}]) + room.for_answer(rt.room.answer)) > 0:
                raise NotNow

    def _compare(self, only: Optional[Collection[str]] = None) -> tuple[list[str], list[str], list[str], bool]:
        """Loaded files with another text on disk, loaded and parked files that are gone, those that are back, and whether
        all that is new has rested. A parked file with another text is no matter yet: `newer` looks when it comes back.
        `only`: compare the text of these files alone."""
        rt, root = self._rt, self._rt.workspace_root
        states: dict[str, Any] = {}
        texts: dict[str, tuple[bytes, bool, int]] = {}
        changed: list[str] = []
        rests = True

        def state(lid: str) -> Any:
            base = lid.partition("::")[0]
            if base not in states:
                states[base] = self._state(base)
            return states[base]

        gone = [
            lid for lid in (*rt._mounted, *rt._ram_warm)
            if state(lid) is None and lid in rt._handles and self._was_there(lid.partition("::")[0])
            and self._kept.get(lid) != (rt._content_shas.get(lid), None)
        ]
        back = [lid for lid in self._away if state(lid)]
        for lid in rt._mounted:
            if only is not None and lid not in only:
                continue
            now, sha = state(lid), rt._content_shas.get(lid)
            if not now or self._looked.get(lid) == (now, sha):
                continue
            base = lid.partition("::")[0]
            try:
                if base not in texts:
                    looked = time.time_ns()
                    raw = (root / base).read_bytes()
                    texts[base] = raw, self._state(base) == now and settled(max(now[:2]), looked), looked
                raw, rested, looked = texts[base]
                text = self._text(base, raw)
                same = self._is_loaded_text(lid, text) or self._kept.get(lid) == (sha, text_sha(plain(text)))
            except OSError as exc:
                if not isinstance(exc, CutWaits):
                    continue  # cannot be read just now: as before
                same = False
            except FileNotLoaded:
                same = False
            if same and rested:
                self._looked[lid] = now, sha
                if seen := renames.seen_now(root / base, text_of(raw)):
                    self._seen[base] = {**seen, "at": looked - TICK_NS}
            elif not same:
                changed.append(lid)
                rests = rests and rested
        return changed, gone, back, rests

    def locks_go_along(self) -> None:
        """The person hides a file by hand, in the rules file, and renames it, both before KVDeck was asked anything again. The rules know
        only names, and nobody had noted yet what file they mean (`hidden_marks`). This chat knows what the files were at
        its first question and when it loaded them: it is the same file if it has the same number and was made before that."""
        rt, root = self._rt, str(self._rt.workspace_root)
        if self._numbers is None:
            at = time.time_ns()
            self._numbers = {name: ((st.st_dev, st.st_ino), at) for name, st in self._files_now()}
            return
        names = [n for n in rt.rules.names_without_file() if n not in self._followed]
        if not names:
            return
        self._followed.update(names)
        # `at` lies a tick before the look, for texts. The number was read at the look itself: a file that was made just before, as by a model, had it then
        known = {**self._numbers, **{base: (tuple(seen["entry"]), seen["at"] + TICK_NS) for base, seen in self._seen.items()}}
        lost = {entry: (base, at) for base, (entry, at) in known.items()
                if any(f"{base}/".startswith(f"{n}/") for n in names) and not os.path.lexists(os.path.join(root, base))}
        found = {}
        for name, st in self._files_now() if lost else ():
            base, at = lost.get((st.st_dev, st.st_ino), ("", 0))
            if base and 0 < born(os.path.join(root, name), st) <= at and rt.tools.may_load(name):
                found[name] = base
        rt.rules.follow_all(found, known)

    def follow_what_was_told(self, files: Iterable[str]) -> None:
        """An answer or a note rests on these. One that was put out since and then got another name can be hidden under that one."""
        root, files = str(self._rt.workspace_root), set(files)
        self._rt.was.update({f: self._seen[f] for f in files if f in self._seen and f not in self._rt.renamed})
        gone = {f for f in files if f in self._seen and f not in self._asked_after and f not in self._rt.renamed and not os.path.lexists(os.path.join(root, f))}
        if gone:
            self._asked_after |= gone
            self._rt.renamed.update(self._new_names(gone))

    def _files_now(self) -> Iterator[tuple[str, os.stat_result]]:
        root = str(self._rt.workspace_root)
        for name in walk_names(root, _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]:
            with contextlib.suppress(OSError):
                if stat.S_ISREG((st := os.lstat(os.path.join(root, name))).st_mode):
                    yield name, st

    def _new_names(self, gone: Collection[str]) -> dict[str, str]:
        """Which of these files have another name now, if that is sure. How that is judged is Studio's (`renames`)."""
        rt, root = self._rt, str(self._rt.workspace_root)
        names_in = lambda path, text: IndexerRegistry().index_document(path, text).get("meta") or {}  # noqa: E731
        known = [
            (base, {**seen, "at": max(seen["at"], self._last - TICK_NS)}, names_in(base, rt._file_sources.get(base, "")), ())
            for base in gone if (seen := self._seen.get(base)) and rt.tools.may_refresh(base)
        ]
        if not known:
            return {}
        since = min(seen["at"] for _, seen, *_ in known)
        numbers = {tuple(seen["entry"]) for _, seen, *_ in known}
        loaded = {lid.partition("::")[0] for lid in rt._handles}
        new: dict[str, os.stat_result] = {}
        for name in walk_names(root, _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and name not in loaded and (st.st_ctime_ns >= since or (st.st_dev, st.st_ino) in numbers):
                new[name] = st

        def look(path: str) -> Optional[tuple[str, dict[str, Any]]]:
            try:
                text = text_of((rt.workspace_root / path).read_bytes())
            except OSError:
                return None
            return text, names_in(path, text)

        found = renames.find(known, new, lambda base: not os.path.lexists(os.path.join(root, base)), look)
        marks = {seen["mark"] for base, seen in self._seen.items() if base in loaded and base not in gone and "mark" in seen}
        return {
            old: to for old, seen, *_ in known if (to := found.get(old))
            and ((new[to].st_dev, new[to].st_ino) == tuple(seen["entry"]) or seen.get("mark") not in marks)  # else it may be a copy of the other
        }

    # What follows from it

    def _follow(self, changed: list[str], gone: list[str], back: list[str], ahead: bool = False) -> None:
        """`ahead`: nobody asks now. The person hears of it with the next question, together with what is found then."""
        rt, room = self._rt, self._rt.room
        needed, named = set(room._needed), lambda lids: _some(list(dict.fromkeys(shown_name(i.partition("::")[0]) for i in lids)))  # noqa: E731
        new_names = self._new_names({lid.partition("::")[0] for lid in gone})
        renamed, left = {}, []
        for lid in gone:
            base, sep, part = lid.partition("::")
            to = new_names.get(base, "")
            if to and rt.tools.may_load(to):  # judged as any other file, also if the person has loaded the old one by its name
                was_loaded = lid in rt._mounted
                self._rename(lid, to + sep + part)
                if was_loaded:
                    renamed[to + sep + part] = lid
                continue
            if lid in rt._mounted:
                left.append(lid)
                self._away[lid] = lid in rt._pinned
            self.put_out(lid)
            if to:
                room.tell(f"{shown_name(base)} is {shown_name(to)} now and is not loaded any more: {rt.tools.why_not(to)}")
                left = [i for i in left if i != lid]
                self._away.pop(lid, None)
        rt.renamed.update(new_names)
        for old, to in new_names.items():
            if old in rt.tools.known and rt.tools.may_load(to):
                rt.tools.known[to] = rt.tools.known.pop(old)

        order = [*renamed, *changed, *back]
        few = len(order) <= FEW
        order.sort(key=lambda i: (i not in needed, 0 if few else -rt.compactor.last_used(i)))
        end, full = time.monotonic() + SECONDS, False
        again, wait = [], []
        for n, lid in enumerate(order):
            if lid in changed and lid not in rt._mounted:
                continue  # it has made room for another one meanwhile, or the whole file came in the place of a part
            if (full or n and time.monotonic() > end) and lid not in needed:
                wait.append(lid)
                continue
            try:
                self._load_now(lid)
                again.append(lid)
            except (FileNotLoaded, OSError) as exc:
                self._not_loaded(lid, exc)
                full = full or isinstance(exc.__cause__, RuntimeError) and "context" not in str(exc.__cause__)  # no room, or no answer
            if lid not in needed:
                room._needed.discard(lid)  # the question did not ask for it
        self._let_wait([lid for lid in wait if lid in changed and lid in rt._mounted])
        waiting = [lid for lid in wait if lid not in rt._mounted]
        if parked := [lid for lid in waiting if lid in rt._handles]:
            room._aside.update(parked)
            room._in_a_line.update(parked)  # with the line below
            room._moves.append(parked)

        came = {**dict.fromkeys(left, "left"), **{i: "back" if i in back else "again" for i in again if i in changed or i in back}}
        for lid in [i for i, what in came.items() if what == "back" and self._early.get(i) == "left"]:
            del came[lid], self._early[lid]  # neither the person nor the model has heard that it was away
            with contextlib.suppress(ValueError):
                rt._pending_notices.remove(self._gone_line(lid.partition("::")[0]))
        came = {**self._early, **came}
        self._early = came if ahead else {}
        told = lambda what: [i for i, w in came.items() if w == what and i in (self._away if what == "left" else rt._mounted)] if not ahead else []  # noqa: E731
        news = [
            f"{named(lids)} {words}" for lids, words in (
                (told("again"), "changed on disk, read again"),
                (told("left"), "not on disk now. It comes back by itself when it is there again"),
                (told("back"), "on disk again, loaded again"),
            ) if lids
        ]
        if moved := {old.partition("::")[0]: to.partition("::")[0] for to, old in renamed.items()}:
            old, to = next(iter(moved.items()))
            news.append(f"{shown_name(old)} is {shown_name(to)} now, and stays loaded" + (f", and so do {len(moved) - 1} more" if len(moved) > 1 else ""))
        if later := [lid for lid in waiting if lid not in rt._handles]:  # the next question goes on with them
            rt._pending_notices.append(f"{named(later)} on disk again, not loaded yet. read shows one.")
        if waiting:
            news.append(f"{len(waiting)} more changed on disk and are not loaded now. Name one in a question and it is, /back loads all")
        if news:
            room.tell(". ".join(news) + ".")
        rt._pending_notices += [self._gone_line(b) for b in dict.fromkeys(i.partition("::")[0] for i in left)]
        rt._pending_notices += [f"[file_renamed {shown_name(old)}] Its name is {shown_name(to)} now." for old, to in moved.items()]

    @staticmethod
    def _gone_line(base: str) -> str:
        return f"[file_gone {shown_name(base)}] It is not on disk now, and not loaded any more."

    def _load_now(self, lid: str) -> dict[str, Any]:
        """Load a file with the text that it has on disk now. The notice for the model is that of an edit."""
        rt = self._rt
        base = lid.partition("::")[0]
        text = rt._text_now(lid) if "::" in lid else self._text(base)
        if lid not in rt._handles:
            return rt.mount_file_text(lid, text, pin=self._away.get(lid, False))
        res = rt.patch_file_text(lid, text)
        return rt.mount_file_text(lid, text) if res.get("skipped_cosmetic") else res  # only remarks or blanks are new: the model gets them too

    def _not_loaded(self, lid: str, exc: Exception) -> None:
        """What was changed is not loaded: neither the old text nor the new one. The person reads why."""
        rt = self._rt
        if lid in rt._handles:
            self.put_out(lid)
        self._away.pop(lid, None)
        line = str(exc) if isinstance(exc, (FileNotLoaded, CutWaits)) else f"{shown_name(lid)} is not loaded: {exc}"
        rt.room.tell(line)
        if rt.tools.may_refresh(lid.partition("::")[0]):  # a hidden name is not told to the model
            why = exc if isinstance(exc, CutWaits) else exc.__cause__
            rt._pending_notices.append(f"{shown_name(lid)} is not loaded any more. {WAITS}" if isinstance(why, WorkspaceSecurityError) else line)

    def put_out(self, lid: str) -> None:
        """Neither loaded nor parked any more, and no list names it. A bookmark that has its text keeps it."""
        rt = self._rt
        if lid in rt._mounted:
            rt.yoink_brick(lid, keep_in_ram=False)
        if lid in rt._handles:
            rt._drop_old_text(lid)

    def _let_wait(self, lids: Iterable[str]) -> None:
        """Take files off the card whose text is an old one. They come back as files do that a full card has put aside."""
        rt, some = self._rt, False
        for lid in lids:
            h, some = rt._handles[lid], True
            if rt.session_tree.is_handle_referenced(h):
                rt._park_whole([h], strip=rt.bridge.should_strip_on_offload(rt.adapter, is_tail=rt._mounted[-1] == lid))
            else:
                rt._evict_exact_handle_safe(h)
                rt._stripped_handles.add(h)  # compiled before its next use
            rt._mounted.remove(lid)
            rt._vram_handles.discard(h)
            rt._ram_handles.add(h)
            rt._ram_warm.add(lid)
        if some:
            rt._last_join_table = ""
            rt._sync_bus_view()

    def _rename(self, old: str, new: str) -> None:
        """A loaded or parked file goes on under its new name, parked. It is compiled again, since a brick names its file."""
        rt = self._rt
        if old in rt._mounted:
            self._let_wait([old])
        before, now = old.partition("::")[0], new.partition("::")[0]
        self._seen[now] = {**self._seen[before], **(renames.seen_now(rt.workspace_root / now, None) or {}), "at": time.time_ns() - TICK_NS}
        for by_name in (rt._handles, rt._file_sources, rt._file_revs):
            if old in by_name:
                by_name[new] = by_name.pop(old)  # type: ignore[attr-defined]
        rt._content_shas.pop(old, None)  # so that it does not count as loaded text
        for names in (rt._ram_warm, rt._pinned, rt.room._aside, rt.room._stay, rt.room._needed):
            if old in names:
                names.discard(old)
                names.add(new)

    # For what the person or the model brings back

    def newer(self, lid: str) -> bool:
        """Before a parked file comes back: whether the disk has another text of it. Raises FileNotLoaded if it is gone."""
        rt = self._rt
        base = lid.partition("::")[0]
        state, sha = self._state(base), rt._content_shas.get(lid)
        if state is None and self._was_there(base) and self._kept.get(lid) != (sha, None):
            self.put_out(lid)
            raise FileNotLoaded(lid, FileNotFoundError("it is not on disk any more."), alone=True)
        if not state:
            return False
        try:
            text = self._text(base)
        except CutWaits as exc:
            self.put_out(lid)
            raise FileNotLoaded(lid, WorkspaceSecurityError(exc.reason), alone=True) from exc
        except FileNotLoaded:
            self.put_out(lid)
            raise
        except OSError:
            return False
        same = self._is_loaded_text(lid, text) and self._has_its_name(lid) if "::" in lid else self.has_text(lid, text)
        return not same and self._kept.get(lid) != (sha, text_sha(plain(text)))

    def was_shown(self) -> None:
        """A question has gone out with the loaded files, so the model has their texts. That of a bookmark is an old one."""
        rt = self._rt
        for lid in rt._mounted:
            sha = rt._content_shas.get(lid)
            if sha and "::" not in lid and self._kept.get(lid, ("",))[0] != sha:
                rt.tools.known[lid] = sha

    # Bookmarks keep the text of then

    def keep_what_is_loaded(self) -> list[str]:
        """After a switch to another branch: its files have the text of then, on purpose, until the disk changes again.
        Returns the loaded files of which the disk has another text, or none."""
        rt = self._rt
        self._away.clear()
        self._kept.clear()
        other = []
        for lid in (*rt._mounted, *rt._ram_warm):
            base, sha = lid.partition("::")[0], rt._content_shas.get(lid)
            state = self._state(base)
            if state is None and self._was_there(base):
                self._kept[lid] = sha, None
            elif state:
                try:
                    text = self._text(base)
                except (OSError, FileNotLoaded):
                    continue
                if self._is_loaded_text(lid, text):
                    continue
                self._kept[lid] = sha, text_sha(plain(text))
            else:
                continue
            if lid in rt._mounted:
                other.append(lid)
        if other:
            names = _some(list(dict.fromkeys(shown_name(lid) for lid in other)))
            rt.room.tell(f"{names} the disk has another text now, or no such file. What is loaded is the text of this bookmark. /reload-brick FILE loads the one on disk.")
        return other

    def take_the_disk(self, lid: str) -> None:
        """The person asks for the text of now."""
        if self._kept.get(lid, ("", None))[1] is not None:
            del self._kept[lid]

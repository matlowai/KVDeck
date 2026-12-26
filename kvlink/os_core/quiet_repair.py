"""What the files of `kvdeck chat` are compiled behind by the studio's rule: a new file at once, loaded ones again while nobody
waits for an answer.

Which file, and behind what, is decided by `FrontStore.plan` in kvlink/studio/brick_fronts.py. A loaded file is compiled again
when a deleted line stands in its front, when it and a file much like it never read each other, when a file it shares wording
with has left, or when a file in its front is hidden by now. One file at a time: a line typed meanwhile waits for that one at
most. While the files behind old lines are too many to go along as text, the fewest that change this come first
(`after_edit.renew_first`), as in the studio.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional

from kvlink.join_table import estimate_tokens
from kvlink.studio import after_edit, brick_fronts as bf
from kvlink.studio.adapters import ServerBusyError
from kvlink.studio.on_save import NotNow

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

TRIES = 3  # so often in a row the same compile may fail, then the next line of the person starts it again


class QuietRepair:
    """Does nothing until a program says with `working()` when it is busy; the time after that is its own."""

    def __init__(self, runtime: "KVOSRuntime") -> None:
        self._rt = runtime
        self._lock = threading.RLock()  # held while a file is compiled
        self._working = 0
        self._door = threading.Lock()  # for the next number alone
        self._wanted = 0  # so many wait for the lock: whoever is in front of them stops after the file at hand
        self._rest = bf.OLD_LINES_SECONDS  # so long it is quiet before a file behind an old line is compiled again
        self._idle_since = 0.0
        self._timer: Optional[threading.Timer] = None
        self._closed = False
        self._store = bf.FrontStore(None)
        self._repairs: dict[str, list[float]] = {}
        self._made: dict[str, tuple[Any, dict[str, Any], dict[str, str]]] = {}  # brick -> how it was made, the same as a record, its texts
        self._failed: dict[tuple[str, str], int] = {}  # (brick, front) -> how often that compile failed

    @contextmanager
    def working(self) -> Iterator[None]:
        """Around everything that is done for the person: nothing is repaired meanwhile, and the quiet time starts after it."""
        with self._door:
            self._wanted += 1
        with self._lock:
            with self._door:
                self._wanted -= 1
            self._working += 1
            self._failed.clear()
            self._stop()
        try:
            yield
        finally:
            with self._lock:
                self._working -= 1
                self._idle_since, self._rest = time.monotonic(), bf.OLD_LINES_SECONDS
                if not self._working and len(self._rt._mounted) > 1:
                    self._arm(bf.REPAIR_SECONDS)
                if not self._working and not self._closed:
                    self._rt.saved.follow()

    @property
    def busy(self) -> bool:
        return bool(self._working or self._wanted or self._closed)

    @contextmanager
    def free_moment(self) -> Iterator[None]:
        """Around one file that is read or compiled ahead. Raises NotNow while something is done for the person."""
        with self._lock:
            if self.busy:
                raise NotNow
            yield

    def begin(self) -> None:
        """Files that were saved have taken their places: the quiet time starts anew."""
        with self.free_moment():
            self._stop()
            self._idle_since, self._rest = time.monotonic(), self._rt.saved.on_save.quiet(bf.OLD_LINES_SECONDS, bf.REPAIR_SECONDS)
            if len(self._rt._mounted) > 1:
                self._arm(bf.REPAIR_SECONDS)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop()

    def forget(self) -> None:
        """A file was forgotten: keep no text of it. The next plan is made of what is loaded then."""
        with self._lock:
            self._store = bf.FrontStore(None)
            self._made.clear()

    def _stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm(self, delay: float) -> None:
        """A timer, because idle means that nothing happens: there is no event to wait for."""
        if self._closed:
            return
        self._timer = threading.Timer(delay, self._when_idle)
        self._timer.daemon = True
        self._timer.start()

    def _when_idle(self) -> None:
        with self._lock:
            if self.busy or self._rt.saved.on_save.rests():
                return  # after the next line, or when the files that were just saved are in place (`begin`)
            try:
                delay = self.step(time.monotonic() - self._idle_since)
            except Exception:  # never a message in the middle of a line that is being typed; the next line starts it again
                return
            if delay is not None:
                self._arm(delay)

    def step(self, idle: float = bf.OLD_LINES_SECONDS) -> Optional[float]:
        """Compile the first file again that needs it. Returns the seconds until the next look, None when nothing is left."""
        rt = self._rt
        if not rt.capability().native_kv_bricks:
            return None
        if rt.saved.on_save.others_wait(rt.adapter):
            return bf.IDLE_SECONDS
        cuts = rt.tools.cuts.look()
        if any(rt._before_a_cut(h) for h in rt._active_engine_ids()):
            return None  # the next question loads these again without the cut part, see `follow_cuts`
        waiting: list[str] = []
        plan, texts, recs = self._plan(waiting=waiting)
        now = self._store.present({i: rec["body"] for i, (_, rec) in plan.items()})
        other = [i for i, (_, rec) in plan.items() if rec["front"] != recs[i]["front"]]
        due = [i for i in recs if self._store.has_old_lines(recs[i], now, texts)]
        old = [i for i in due if i not in {*other, *waiting}]
        alone = [i for i in waiting if i not in due]  # behind a file that has left: these never go as text here (`due`), so they stay in front
        later: list[float] = []
        for lid in dict.fromkeys((*other, *alone, *self._too_long_for_text(due, now), *waiting, *old)):
            rest = self._rest - idle if lid in old else bf.rest_left(self._repairs, lid)
            if rest > 0:
                later.append(rest)
                continue
            if lid not in other:
                plan, texts, _ = self._plan(again=lid, waiting=[])
            rec = plan[lid][1]
            handle = rt._handles[lid]
            front = tuple((str(p["id"]), texts[p["sha"]]) for p in rec["files"])
            if rec["front"] == recs[lid]["front"] or self._failed.get((handle, rec["front"]), 0) >= TRIES:
                continue
            if any(made.front == front for made in rt._others_mounted(lid).values()):
                continue  # a loaded file that is hidden by now is not in the plan, and the two would hide each other
            if lid not in old and not rt.saved.on_save.unasked:  # what only a save has started has a limit of its own (`OnSave.SHARE`)
                self._repairs[lid].append(time.monotonic())
            try:
                rt.room.for_a_better_place = lid not in other  # then no other file leaves a full card for it
                with rt.saved.on_save.renewing():
                    rt.compile_again(lid, front, cuts=cuts)
            except ServerBusyError:
                return None  # until the next line of the person: the old brick is good, and room comes only from what is done then
            except (RuntimeError, OSError):  # the old brick stays in use
                self._failed[handle, rec["front"]] = self._failed.get((handle, rec["front"]), 0) + 1
                return bf.IDLE_SECONDS
            finally:
                rt.room.for_a_better_place = False
            return rt.saved.on_save.pause(bf.REPAIR_SECONDS)
        return min(later, default=None)

    def _too_long_for_text(self, due: list[str], now: Mapping[str, str]) -> list[str]:
        rt = self._rt
        most = after_edit.most_text(rt._workspace_config.get(after_edit.SETTING), getattr(rt.adapter, "reading_speed", float)())
        text = {i: rt._compiled[rt._handles[i]].body for i in due}
        return after_edit.renew_first(due, {i: estimate_tokens(t) for i, t in text.items()}, most, self._store.holding_lost_lines(due, now, text.__getitem__))

    def due(self) -> tuple[dict[str, str], list[str]]:
        """The loaded files behind a line that has been deleted since, with their text, and the files that lost it. For the next question."""
        rt = self._rt
        with self._lock:
            now = {lid: made.body for lid, h in rt._handles.items() if lid in rt._mounted and (made := rt._compiled.get(h)) is not None}
            if not any(now.get(p, text) != text for lid in now for p, text in rt._compiled[rt._handles[lid]].front):
                return {}, []  # nothing was edited, as nearly always
            plan, texts, recs = self._plan(waiting=[])
            bodies = {i: rec["body"] for i, (_, rec) in plan.items()}
            present = self._store.present(bodies)
            due = [i for i in recs if self._store.has_old_lines(recs[i], present, texts)]
            return {i: now[i] for i in due}, self._store.changed_before(due, bodies)

    def holding_lost_lines(self, due: Mapping[str, str]) -> set[str]:
        """Of the files that `due` has just named, those that still have a line which a file in front of them has lost."""
        with self._lock:
            return self._store.holding_lost_lines(due, {i: rec["body"] for i, rec in self._store.recs.items()}, due.__getitem__)

    def front_of_new(self, lid: str, body: str) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
        """What a file that is not loaded yet is compiled behind, as (name, text), and the files in it that have left. That is the
        text the server read last, as far as it may be used, and behind it the loaded files that are missing there."""
        with self._lock:
            plan, texts, _ = self._plan(new=(lid, body), waiting=[], late_text=True)
        rec = plan[lid][1]
        return tuple((str(p["id"]), texts[p["sha"]]) for p in rec["files"]), frozenset(rec.get("left") or ())

    def may_stay(self, lid: str, text: str) -> bool:
        """Whether the text of a file that has left may go on standing in a front: nothing in it is hidden, cut out or changed by now."""
        if not self._rt.tools.may_refresh(lid.partition("::")[0]):
            return False
        now = self._text_now(lid)
        with self._lock:
            return not self._store.has_old_lines({"files": [{"id": lid, "sha": bf.sha(text)}]}, {lid: bf.sha(now)}, {bf.sha(t): t for t in (text, now)})

    def _text_now(self, lid: str) -> str:
        """The text with which a file would be loaded now. Empty if it is gone or nobody can say what a cut leaves of it."""
        try:
            return self._rt.body_now(lid)
        except (OSError, ValueError, RuntimeError):  # CutWaits is an OSError
            return ""

    def _record(self, handle: str, made: Any) -> tuple[dict[str, Any], dict[str, str]]:
        """How a brick was made, as the studio notes it, and the texts by hash. Worked out once: a front holds all files before its own."""
        have = self._made.get(handle)
        if have is None or have[0] is not made:
            texts: dict[str, str] = {}
            files = [bf.piece_of({"id": lid, "file": lid.partition("::")[0]}, text, texts) for lid, text in made.front]
            rec = bf.make_front(bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, made.slot0, texts), files, made.body, texts)[1]
            if made.left:
                rec["left"] = sorted(made.left)
            have = self._made[handle] = made, rec, texts
        return have[1], have[2]

    def _plan(
        self, *, new: Optional[tuple[str, str]] = None, **how: Any,
    ) -> tuple[dict[str, tuple[Any, dict[str, Any]]], dict[str, str], dict[str, dict[str, Any]]]:
        """The studio's plan for the files that are loaded now, the texts by hash, and the fronts the files have. `new`: with
        this file, as (name, text), behind them."""
        rt, texts = self._rt, {}
        seen = lambda lid: rt.tools.may_refresh(lid.partition("::")[0])  # noqa: E731
        made = {lid: c for lid, h in rt._handles.items() if (c := rt._compiled.get(h)) is not None}
        loaded = [lid for lid in rt._mounted if lid in made and seen(lid) and lid != (new or ("",))[0]]
        recs = {}
        for lid in loaded:
            recs[lid], more = self._record(rt._handles[lid], made[lid])
            texts.update(more)
        in_use = set(rt._handles.values())
        self._made = {h: kept for h, kept in self._made.items() if h in in_use}
        slot0 = bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, rt._t0_text, texts)
        bodies = {lid: made[lid].body for lid in loaded}
        others = {lid: bf.sha(c.body) for lid, c in made.items() if lid not in rt._mounted}
        if new:
            bodies[new[0]] = new[1]
            for lid in {str(p["id"]) for rec in recs.values() for p in rec["files"]}.difference(rt._mounted):
                now = self._text_now(lid) if seen(lid) else ""
                others[lid] = bf.sha(now)
                texts[others[lid]] = now
        self._store.hold(recs, texts, others)

        def may_see(p: Mapping[str, Any], text: str) -> bool:
            return p["id"] == bf.MAP_ID or seen(str(p["id"]))

        bricks = [{"id": lid, "file": lid.partition("::")[0]} for lid in bodies]
        return self._store.plan(bricks, bodies, slot0, texts, may_see=may_see, joined_before=loaded, **how), texts, recs

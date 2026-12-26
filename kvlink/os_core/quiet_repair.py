"""Compiles loaded files of `kvdeck chat` again while nobody waits for an answer.

Which file, and behind what, is the rule of the studio: `FrontStore.plan` in kvlink/studio/brick_fronts.py. A file is compiled
again when a deleted line stands in its front, when it and a file much like it never read each other, when a file it shares
wording with has left, or when a file in its front is hidden by now. One file at a time: a line typed meanwhile waits for
that one at most.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional

from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import ServerBusyError

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

TRIES = 3  # so often in a row the same compile may fail, then the next line of the person starts it again


class QuietRepair:
    """Does nothing until a program says with `working()` when it is busy; the time after that is its own."""

    def __init__(self, runtime: "KVOSRuntime") -> None:
        self._rt = runtime
        self._lock = threading.RLock()  # held while a file is compiled
        self._working = 0
        self._idle_since = 0.0
        self._timer: Optional[threading.Timer] = None
        self._closed = False
        self._store = bf.FrontStore(None)
        self._repairs: dict[str, list[float]] = {}
        self._failed: dict[tuple[str, str], int] = {}  # (brick, front) -> how often that compile failed

    @contextmanager
    def working(self) -> Iterator[None]:
        """Around everything that is done for the person: nothing is repaired meanwhile, and the quiet time starts after it."""
        with self._lock:
            self._working += 1
            self._failed.clear()
            self._stop()
        try:
            yield
        finally:
            with self._lock:
                self._working -= 1
                self._idle_since = time.monotonic()
                if not self._working and len(self._rt._mounted) > 1:
                    self._arm(bf.REPAIR_SECONDS)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop()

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
            if self._working or self._closed:
                return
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
        cuts = rt.tools.cuts.look()
        if any(rt._before_a_cut(h) for h in rt._active_engine_ids()):
            return None  # the next question loads these again without the cut part, see `follow_cuts`
        waiting: list[str] = []
        plan, texts, recs = self._plan(waiting=waiting)
        now = self._store.present({i: rec["body"] for i, (_, rec) in plan.items()})
        other = [i for i, (_, rec) in plan.items() if rec["front"] != recs[i]["front"]]
        old = [i for i in recs if i not in {*other, *waiting} and self._store.has_old_lines(recs[i], now, texts)]
        later: list[float] = []
        for lid in (*other, *waiting, *old):
            rest = bf.OLD_LINES_SECONDS - idle if lid in old else bf.rest_left(self._repairs, lid)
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
            if lid not in old:
                self._repairs[lid].append(time.monotonic())
            try:
                rt.room.for_a_better_place = lid not in other  # then no other file leaves a full card for it
                rt.compile_again(lid, front, cuts=cuts)
            except ServerBusyError:
                return None  # until the next line of the person: the old brick is good, and room comes only from what is done then
            except (RuntimeError, OSError):  # the old brick stays in use
                self._failed[handle, rec["front"]] = self._failed.get((handle, rec["front"]), 0) + 1
                return bf.IDLE_SECONDS
            finally:
                rt.room.for_a_better_place = False
            return bf.REPAIR_SECONDS
        return min(later, default=None)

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

    def _plan(self, **how: Any) -> tuple[dict[str, tuple[str, dict[str, Any]]], dict[str, str], dict[str, dict[str, Any]]]:
        """The studio's plan for the files that are loaded now, the texts by hash, and the fronts the files have."""
        rt, texts = self._rt, {}
        piece = lambda lid, text: bf.piece_of({"id": lid, "file": lid.partition("::")[0]}, text, texts)  # noqa: E731
        first = lambda text: bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, text, texts)  # noqa: E731
        seen = lambda lid: rt.tools.may_refresh(lid.partition("::")[0])  # noqa: E731
        made = {lid: c for lid, h in rt._handles.items() if (c := rt._compiled.get(h)) is not None}
        loaded = [lid for lid in rt._mounted if lid in made and seen(lid)]
        recs = {
            lid: bf.make_front(first(made[lid].slot0), [piece(*p) for p in made[lid].front], made[lid].body, texts)[1] for lid in loaded
        }
        slot0 = first(rt._t0_text)
        self._store.hold(recs, texts, {lid: bf.sha(c.body) for lid, c in made.items() if lid not in rt._mounted})

        def may_see(p: Mapping[str, Any], text: str) -> bool:
            return p["id"] == bf.MAP_ID or seen(str(p["id"]))

        bricks = [{"id": lid, "file": lid.partition("::")[0]} for lid in loaded]
        bodies = {lid: made[lid].body for lid in loaded}
        return self._store.plan(bricks, bodies, slot0, texts, may_see=may_see, joined_before=loaded, **how), texts, recs

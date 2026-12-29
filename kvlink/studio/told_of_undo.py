"""What the person has taken back of an answer, for the model.

An answer says "I changed calc.py". After Undo that is not so any more, but it still stands in the conversation, and the model builds on it.
So the answer carries the names of the files that Undo has set back (`stopping.as_told` says it), whichever way the person went: all of the
answer, single files, one step, and `Bring it back`. It stands in the receipt of the answer, so it is also there after a restart.
If it was the agent that took it back (`take_back`), the receipt says that too, and the answer in which it did so names the Undo.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, Optional

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

WHOLE, PART = "taken_back", "taken_back_in_part"  # in the receipt
BY_AGENT = "taken_back_by_agent"  # those of both that the agent took back itself
BEYOND = "beyond_undo"  # see `AgentRuns.beyond_undo`
TOOK = "took_back"  # in the receipt of the answer that did it: which Undo it was


class ToldOfUndo:
    def __init__(self, kernel: StudioKernel, files_of: Callable[[Mapping[str, Any]], Mapping[str, str]]) -> None:
        self._k, self._files_of = kernel, files_of
        self._early: dict[str, set[str]] = {}  # taken back while the answer was still being written

    def _touches(self, run: str, reverted: bool) -> set[str]:
        return {f for e in self._k.undo_stack if e.get("run") == run and bool(e["reverted"]) is reverted for f in self._files_of(e)}

    def back(self, run: str, files: Collection[str], by_agent: bool = False) -> None:
        """Under the kernel's lock, after the steps are marked. A file that another step of the answer has changed too is only partly as before."""
        if not files:
            return
        if self._turn(run) is None:
            self._early.setdefault(run, set()).update(files)
        else:
            part = {*files} & self._touches(run, False)
            self._write(run, {*files} - part, part, files, files if by_agent else ())

    def again(self, runs: Iterable[str], files: Collection[str], steps: bool) -> None:
        """`steps`: the steps stand again, so one that is still taken back counts."""
        for run in runs:
            self._write(run, (), {*files} & self._touches(run, True) if steps else (), files)

    def of_new(self, run: Optional[str]) -> dict[str, Any]:
        """For the receipt of an answer that is written down now. What the agent has changed again since stands."""
        with self._k._lock:
            early = self._early.pop(run or "", set()) - self._touches(run or "", False)
        return {"run": run, **({WHOLE: self._seen(early)} if early else {})} if run else {}

    def _turn(self, run: str) -> Optional[dict[str, Any]]:
        return next((t for thread in self._k.threads.values() for t in reversed(thread.get("turns") or ()) if (t.get("receipt") or {}).get("run") == run), None)

    def _seen(self, files: Collection[str]) -> list[str]:
        return sorted(f for f in files if self._k.model_may_see(f))

    def _write(self, run: str, whole: Collection[str], part: Collection[str], news: Collection[str], by_agent: Collection[str] = ()) -> None:
        turn = self._turn(run)
        if turn is None:
            return
        receipt = turn["receipt"]
        was = [receipt.get(key) for key in (WHOLE, PART, BY_AGENT)]
        for key, files in ((WHOLE, whole), (PART, part), (BY_AGENT, by_agent)):
            if names := self._seen({*(receipt.get(key) or ())} - {*news} | {*files}):
                receipt[key] = names
            else:
                receipt.pop(key, None)
        if was != [receipt.get(key) for key in (WHOLE, PART, BY_AGENT)]:
            self._k.time_machine.set_answer(str(turn["id"]), str(turn.get("assistant") or ""), receipt)

"""What answers have changed, for a person at a terminal (`/diff`): one part for each file, with the numbers of its lines, no wider than the screen."""
from __future__ import annotations

import difflib
import textwrap
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

from kvlink.shown_name import plain_text, shown_name
from kvlink.studio import undo_marks

AROUND = 2  # unchanged lines before and after a change, so that it can be placed
LEAST = 12  # lines that a file gets however many there are: one change with what stands around it
SCREENS = 3  # so far people scroll back; with more files than fit there, only their names are shown
ADDED, REMOVED, SAME, TITLE, NOTE = "added", "removed", "same", "title", "note"


class Change(NamedTuple):
    name: str
    was: str  # its name before, if it was moved
    before: Optional[str]  # None: there was no such file, or it is no text
    now: Optional[str]
    new: bool
    gone: bool
    since: bool  # somebody has changed it since the answer


def of_an_answer(kernel: Any, run: str) -> tuple[list[Change], int]:
    """What stands otherwise now than before this answer, for each file that it changed. And the number of new files that only a command made and
    Git ignores: what a build leaves, which nobody looks at one by one."""
    from kvlink.studio.agent_runs import _files_of

    runs, out = kernel.agent_runs, []
    with kernel._lock:
        files, steps = runs._changes(run)[0], runs._steps(run)
        made = [f for f, (data, left, _) in files.items() if data is None and left and all(f in (e["revert"].get("command") or ()) for e in steps if f in _files_of(e))]
        built = {f for f, ignored in zip(made, runs._not_of_the_project(made)) if ignored}
        moved = {new: old for e in steps for old, new in (e["revert"].get("moved") or {}).items() if old in files}
        for name, (data, left, _) in files.items():
            there = undo_marks.mark_now(kernel, name)
            if name in built or there == undo_marks.mark(data) or not there and name in moved.values():
                continue  # it is as before, or stands in the list under its new name
            before = files.get(moved.get(name, name), (data,))[0]
            out.append(Change(name, moved.get(name, ""), _text(before), runs._on_disk(name), data is None and name not in moved, not there,
                              left not in (there, undo_marks.STAYS)))
    return out, len(built)


def since_kept(kernel: Any) -> tuple[list[Change], int]:
    """The list "Changes" of the page: what the person has not kept yet. And the number of files that only a command made and Git ignores."""
    rows, out = kernel.agent_runs.waiting()["files"], []
    for row in (r for r in rows if not r.get("aside")):
        before, now = kernel.agent_runs.before_and_now(row["path"])
        out.append(Change(row["path"], row["was"], before, now, row["new"], row["gone"], False))
    return out, sum(bool(r.get("aside")) for r in rows)


def _text(data: Optional[bytes]) -> Optional[str]:
    from kvlink.studio.agent_runs import _as_text

    return _as_text(data)


def _rows(before: str, now: str) -> list[tuple[str, str]]:
    old, new = before.splitlines(), now.splitlines()
    out: list[tuple[str, str]] = []
    for group in difflib.SequenceMatcher(None, old, new).get_grouped_opcodes(AROUND):
        if out:
            out.append((NOTE, "     ..."))
        for what, a, b, c, d in group:
            if what == "equal":
                out += [(SAME, f"{n + 1:>6}   {plain_text(new[n])}") for n in range(c, d)]
                continue
            out += [(REMOVED, f"{n + 1:>6} - {plain_text(old[n])}") for n in range(a, b)]
            out += [(ADDED, f"{n + 1:>6} + {plain_text(new[n])}") for n in range(c, d)]
    return out


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _title(c: Change, rows: Sequence[tuple[str, str]]) -> str:
    more, less = (sum(kind == k for kind, _ in rows) for k in (ADDED, REMOVED))
    name = shown_name(c.name)
    if c.new:
        said = f"new, {_count(more, 'line')}"
    elif c.gone:
        said = f"deleted, {_count(less, 'line')}"
    else:
        said = " and ".join(filter(None, [f"{_count(more, 'line')} added" if more else "", f"{_count(less, 'line')} removed" if less else ""])) or "same lines"
        if c.was:
            said = f"moved from {shown_name(c.was)}" + (f", {said}" if rows else "")
    return f"{name}: {said}" + (". Changed again since, by you or another program" if c.since else "")


def shown(changes: Sequence[Change], *, width: int, height: int, whole: Callable[[str], str], cut: bool = True,
          style: Callable[[str, str], str] = lambda text, kind: text) -> str:
    """`whole`: how the person gets all of one file. Without `cut` nothing is left out."""
    out: list[str] = []
    all_rows = {c.name: _rows(c.before or "", c.now or "") if (c.before is not None or c.new) and (c.now is not None or c.gone) else None for c in changes}
    if names_only := cut and len(changes) * (LEAST + 2) > SCREENS * height:
        out.append(style(f"{len(changes)} files, too many to show at once. {whole('FILE')} shows one.", NOTE))
    room = max(LEAST, (height - 4) // max(1, len(changes)) - 2)
    for c in changes:
        rows = all_rows[c.name]
        if not names_only and out:
            out.append("")
        if rows is None:
            out.append(style(f"{shown_name(c.name)}: {'new' if c.new else 'deleted' if c.gone else 'changed'}. It is no text, so it is not shown.", TITLE))
            continue
        out.append(style(_title(c, rows), TITLE))
        if names_only:
            continue
        if not rows and not c.was:
            out.append(style("     Only the ends of its lines differ." if c.before or c.now else "     It is empty.", NOTE))
        used = 0
        for n, (kind, text) in enumerate(rows):
            fits = _fitting(kind, text, width, cut)
            if cut and used and used + len(fits) > room and len(rows) - n > 1:
                out.append(style(f"     ... {_count(len(rows) - n, 'more line')}. {whole(c.name)} shows all of it.", NOTE))
                break
            used += len(fits)
            out += [style(line, kind) for line in fits]
    return "\n".join(out)


def _fitting(kind: str, text: str, width: int, cut: bool) -> list[str]:
    """A changed line stays whole, on several rows if need be: the change can stand at its end. One around it is only there to find the place."""
    if len(text) <= width:
        return [text]
    if cut and kind == SAME:
        return [text[:max(width - 4, 1)] + " ..."]
    return textwrap.wrap(text, max(width, 20), subsequent_indent=" " * 9, break_on_hyphens=False)


def colours(on: bool) -> Callable[[str, str], str]:
    from . import tui

    codes: Mapping[str, tuple[str, ...]] = {ADDED: (tui.ANSI_GREEN,), REMOVED: (tui.ANSI_RED,), SAME: (tui.ANSI_DIM,), TITLE: (tui.ANSI_BOLD,), NOTE: (tui.ANSI_DIM,)}
    return lambda text, kind: tui._style(text, *codes[kind], enabled=on)

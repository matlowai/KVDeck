"""`/forget FILE` in `kvdeck chat`: a file leaves for good, as with Forget in the studio.

Taking a file out keeps it parked, and its text stands in front of what was compiled behind it. This takes both away: from the
memory of the chat, from its bookmarks and from the server. The files that stood behind it are compiled again without it. Notes about it
go too, in all kept conversations of the project (`forgotten_notes`). The file on the disk, what was said in the conversation and what the
record of turns has are not touched.

Only the person has this. There is no tool for it, and a program that speaks to the chat over `--mode rpc` is refused.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Mapping

from kvlink.folder_walk import PICTURE_LIMIT, walk_names
from kvlink.forgotten_notes import Forgetting, Found, Gone, KeptNotes, Note, in_other_files, names_one, notes_of, of_capsule, row_of, sort_out, text_on_disk
from kvlink.shown_name import name_behind, shown_name
from kvlink.studio.adapters import HeliosAdapter, _sanitize_brick_body_text, make_delimited_brick_prefix, sha12
from kvlink.studio.cuts import project_name, state_folder
from kvlink.studio.forget_elsewhere import line
from kvlink.studio.forgotten_since import not_heard
from kvlink.studio.graph import slugify_id
from kvlink.studio.kept import still_elsewhere
from kvlink.studio.servers import place
from kvlink.studio.undo_marks import same_file

from .session_tree import NotThere, leave_out
from .tools import _BASH_SCAN_SKIP_DIRS, FileNotLoaded

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

STAYS = ("The file itself stays on the disk. The conversation stays too, and its record on this computer, with what the model read, printed or noted. "
         "Answers that quote the file go to the model again with your next questions; /new begins without them.")


def _base(lid: str) -> str:
    return lid.partition("::")[0]


def _of(lid: Any, name: str) -> bool:
    """`name`: a file, then its parts too, or one part (`file::name`), or with nothing behind the colons the whole file without its parts."""
    return str(lid) == name[:-2] if name.endswith("::") else name in (str(lid), _base(str(lid)))


def forget(rt: "KVOSRuntime", typed: str) -> dict[str, Any]:
    """Take this file out for good, with its parts (`file::name`) and all that was compiled behind it."""
    if not typed:
        raise NotThere("Usage: /forget <file>")
    name = _base(name_behind(typed).removeprefix("./"))
    own, behind = _pieces(rt, name)
    older, sure = [old for old in rt.renamed if name in _names_after(rt, old)], _same_file(rt, name)
    names, apart = [name, *(n for n in older if n in sure)], [n for n in older if n not in sure]  # an older list has it under its old name, and there can be a new file of that name
    how, gone = _notes_that_go(rt, names)
    again_only = name in owed_here(rt).values()
    if not again_only and not own and not behind and name not in map(_base, rt._file_sources) and not gone.count and not gone.stay and not _kept_with(rt, name):
        raise NotThere(f"{shown_name(name)} is not known in this chat. Loaded: {', '.join(map(shown_name, rt._mounted)) or 'nothing'}.")

    bodies = [rt._compiled[h].body for h in own if h in rt._compiled]
    bodies += [text for h in behind for lid, text in rt._compiled[h].front if lid == name]
    opening = any(name in map(_base, rt._slot0s[t].texts) or any(p == rt.workspace_root / name for p in rt._slot0s[t].notes) for t in {rt._t0_text} & rt._slot0s.keys())
    _out_of_the_books(rt, name, own, behind)
    for old in names[1:]:
        for node in rt.session_tree.nodes.values():
            leave_out(node.kv_manifest, old, behind)
    not_written = rt.talk_place.forget_files(names, None, row_of(names, gone.texts, how.at))  # the files: from now on. The notes: those of then
    if not_written:  # then this chat has to leave them out by itself, as long as it runs
        for node in rt.session_tree.nodes.values():
            kept = node.kv_manifest
            kept["w0_snapshot"] = rt.compactor.board.without_forgotten(kept["w0_snapshot"], how.goes)
            kept["w0_capsules"] = [c for c in kept["w0_capsules"] if not how.goes(of_capsule(c))]
    rt.compactor.board.let_go(how.goes)
    rt._w0_capsules = [c for c in rt._w0_capsules if not how.goes(of_capsule(c))]
    _no_word_of(rt, names)
    again, not_loaded = _compile_again(rt, name, own, behind)
    settle(rt)
    rt._last_join_table = ""
    rt._sync_bus_view()
    rt._tell_neighbours()

    lines = [f"{shown_name(name)} is forgotten: it is not loaded or parked any more, and not on the model server. {STAYS}"]
    if left := list(owed_here(rt).values()).count(name):
        lines = [f"{shown_name(name)} is out of this chat: it is not loaded or parked any more. But {left} {'piece' if left == 1 else 'pieces'} with its text may still be on the model server, "
                 f"because it did not answer or an answer is being written. It is tried again with every question, and with /forget {shown_name(name)}. {STAYS}"]
    why = "" if not_written else rt.talk_place.theirs()
    if why:
        lines.append(not_heard(name, why))
    if _undo_has(rt, names):
        lines.append(f"KVDeck's page keeps earlier texts of {shown_name(name)} for Undo." + ("" if why else " They leave at its next start, or, if it is open now, with its next question."))
    if apart and _undo_has(rt, apart):
        lines.append(f"KVDeck's page keeps texts under {', '.join(map(shown_name, apart))} for Undo. {shown_name(name)} was called so before, and another file can have that name now, so they stay.")
    if again:
        lines.append(f"{len(again)} {'file that was' if len(again) == 1 else 'files that were'} stored behind it {'is' if len(again) == 1 else 'are'} stored anew.")
    if not_written:
        lines.append(f"This could not be written down ({not_written}). After a new start, /switch to an earlier conversation can load it and its notes again.")
    lines += gone.lines(name, f"/notes {shown_name(name)} shows {'it' if len(gone.stay) == 1 else 'them'}.")
    if opening:
        lines.append("It is also in the text that this chat began with, and stays there until you start another chat.")
    if isinstance(rt.adapter, HeliosAdapter):
        ns = rt.adapter.brick_ns
        names = [make_delimited_brick_prefix(i, ns=ns) for i in (name, slugify_id("ent", name))]
        body = sha12(_sanitize_brick_body_text(bodies[0])) if bodies else ""
        lines.append(still_elsewhere(rt.neighbours.who_has(rt.adapter.base_url, names, body), shown_name(name), not why))
    return {"ok": True, "forgotten": name, "read_again": again, "not_loaded": not_loaded, "output": "\n".join([*filter(None, lines), *not_loaded])}


def _pieces(rt: "KVOSRuntime", name: str) -> tuple[set[str], set[str]]:
    """The handles of this file and its parts, and of what was compiled behind it."""
    owner = {h: lid for lid, h in rt._handles.items()} | rt._handle_to_logical
    own = {h for h, lid in owner.items() if _of(lid, name)}
    return own, {h for h, made in rt._compiled.items() if h not in own and any(_of(lid, name) for lid, _ in made.front)}


def _no_word_of(rt: "KVOSRuntime", names: list[str]) -> None:
    rt._pending_notices, rt._dirty_diffs = ([line for line in lines if not names_one(Note(line), names)] for lines in (rt._pending_notices, rt._dirty_diffs))


# --- forgotten in another KVDeck of this project ---


def elsewhere(rt: "KVOSRuntime", asks: bool = True) -> None:
    """Before each request and each command: what was forgotten in another KVDeck after it was read here leaves this chat too, with one line.
    Notes need nothing: `ForgottenNotes` asks the same list. `asks`: a question follows, so the model server is asked again about what it still has.
    A command does not wait for that: a server that takes a connection and says nothing holds it for half a minute."""
    since, rt.looked_for_forgotten = rt.looked_for_forgotten, time.time()  # before the list is read
    here = {*rt._handles, *rt._mounted, *rt._ram_warm, *rt._file_sources}
    rt.read_at = {lid: rt.read_at.get(lid, since) for lid in here}  # it was not here at the last look, so it was loaded after that
    rows = rt.talk_place.own_rows()
    files, parts = rt.talk_place.forgotten(rows, whole=True), rt.talk_place.forgotten_parts(rows)
    loaded = {_base(lid) for lid in here}
    out: set[str] = set()
    for lid in here if files or parts else ():
        name, _, part = lid.partition("::")
        for n in _same_file(rt, name):
            if files.get(n, 0.0) > rt.read_at[lid]:
                out.add(name)
            elif parts.get((n, part), 0.0) > rt.read_at[lid]:  # a part that was forgotten by itself, or the whole file while parts of it stayed
                out.add(f"{name}::{part}")
    line_of = sorted({name.removesuffix("::") for name in out})
    if rt.forgotten_known != (known := {**files, **{f"{n}::{p}": at for (n, p), at in parts.items()}}):  # out already, but others were compiled behind it, or it is parked
        was = rt.forgotten_known or {}
        out |= {n for n, at in known.items() if at > was.get(n, 0.0) and (n.removesuffix("::") not in here if "::" in n else n not in loaded) and any(_pieces(rt, n))}
        rt.forgotten_known = known
        for name, at in known.items():
            for node in rt.session_tree.nodes.values():
                if node.timestamp <= at:
                    leave_out(node.kv_manifest, name.removesuffix("::"), parts=not name.endswith("::"))
    for name in sorted(out):
        own, behind = _pieces(rt, name)
        _out_of_the_books(rt, name, own, behind)
        _no_word_of(rt, [name.removesuffix("::")])
        _, not_loaded = _compile_again(rt, name, own, behind)
        for said in not_loaded:
            rt.room.tell(said)
    if out:
        rt._last_join_table = ""
        rt._sync_bus_view()
        if line_of:
            rt.room.tell(line(line_of))
    if asks:
        settle(rt)
    if out:
        rt._tell_neighbours()


# --- what the model server still has ---


def owed_here(rt: "KVOSRuntime") -> dict[str, str]:
    """Pieces with forgotten text that the server in use has not confirmed as gone, and whose text it is. What another server owes stays with that one's address."""
    address = str(getattr(rt.adapter, "base_url", "") or "")
    return rt.owed.get(place(address), {}) if address else {}


def settle(rt: "KVOSRuntime") -> None:
    """Try again. A server that does not answer is asked once."""
    owed = owed_here(rt)
    if not owed or not isinstance(rt.adapter, HeliosAdapter):
        return
    before = set(owed.values())
    for h in list(owed):
        if rt._evict_exact_handle_safe(h):
            owed.pop(h)
        elif rt.adapter.brick_rows() is None:
            break
    for name in sorted(before - set(owed.values())):
        rt.room.tell(f"{shown_name(name)} is gone from the model server too.")


def _undo_has(rt: "KVOSRuntime", names: Collection[str]) -> bool:
    """Whether the Undo list of KVDeck's page keeps a text of these files. It is only read; the page takes it out itself (`Elsewhere.start`)."""
    state = state_folder(rt.rules.audit_path)
    project = project_name(rt.workspace_root, state)
    for path, ask in ((state / f"undo_{project}.db", "SELECT said FROM steps WHERE texts != '[]'"), (state / "secrets" / f"kept_by_undo_{project}.db", "SELECT path || char(10) || COALESCE(came, '') FROM files")):
        if not Path(path).is_file():
            continue
        try:
            with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=2.0)) as db:
                said = [str(row) for (row,) in db.execute(ask)]
        except sqlite3.Error:
            return True  # nobody can tell
        if any(n in s.split("\n") or json.dumps(n) in s for n in names for s in said):
            return True
    return False


def _here(rt: "KVOSRuntime") -> list[Found]:
    """The notes of the open conversation."""
    board = rt.compactor.board.snapshot()
    return [Found(note, "this conversation", listed) for note, listed in notes_of(board)] + [Found(of_capsule(c), "this conversation", False) for c in rt._w0_capsules]


def _kept(rt: "KVOSRuntime") -> KeptNotes:
    state = state_folder(rt.rules.audit_path)
    return KeptNotes(rt.talk_place, state, project_name(rt.workspace_root, state))


def _notes_that_go(rt: "KVOSRuntime", names: list[str]) -> tuple[Forgetting, Gone]:
    loaded: dict[str, set[str]] = {}
    for made in rt._compiled.values():  # the older texts of an edited file too, as they stand in front of others
        for lid, text in made.front:
            loaded.setdefault(_base(lid), set()).add(text)
    for h, lid in ({h: lid for lid, h in rt._handles.items()} | rt._handle_to_logical).items():
        if h in rt._compiled:
            loaded.setdefault(_base(lid), set()).add(rt._compiled[h].content)
    for lid, text in rt._file_sources.items():
        loaded.setdefault(_base(lid), set()).add(text)

    def elsewhere(wanted: set[str]) -> set[str]:
        files = walk_names(str(rt.workspace_root), _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]
        return in_other_files(wanted, rt.workspace_root, (f for f in files if f not in names), lambda f: rt.tools.may_load(f) and not rt.tools.has_cut(f))

    how = Forgetting(names, [t for n in names for t in (*loaded.get(n, ()), text_on_disk(rt.workspace_root / n))],
                     lambda f: "\n".join(loaded.get(f) or [text_on_disk(rt.workspace_root / rt.renamed.get(f, f))]), elsewhere=elsewhere)
    return how, sort_out(how, _here(rt), _kept(rt))


def _kept_with(rt: "KVOSRuntime", name: str) -> bool:
    """An earlier part of this conversation had the file."""
    lists = (node.kv_manifest.get(key) or () for node in rt.session_tree.nodes.values() for key in ("mounted_bricks", "ram_warm_bricks", "behind"))
    return any(_base(str(lid)) == name for lids in lists for lid in lids)


def notes_shown(rt: "KVOSRuntime", typed: str) -> str:
    """`/notes`: those of this conversation. `/notes FILE`: all that name it, or were written while it was in front, whatever conversation they are in."""
    here = [f for f in _here(rt) if f.listed and not rt.forgotten_notes(f.note)]
    if not typed:
        return "\n".join(["Notes of this conversation:", *(f"- {f.note.text}" for f in here)]) if here else "This conversation has no notes."
    name = _base(name_behind(typed).removeprefix("./"))
    how, kept = Forgetting([name], (), lambda f: None), _kept(rt)
    found = {f.note.text: f for f in reversed([*here, *kept]) if f.listed and (how.rests(f.note) or names_one(f.note, [name])) and not rt.forgotten_notes(f.note)}
    lines = [f"- {f.note.text}  ({'yours, ' if f.note.own else ''}{f.where})" for f in reversed(found.values())]
    lines = [f"Notes that name {shown_name(name)}, or were written while it was in front of the model:", *lines] if lines else [f"No note names {shown_name(name)}, and none was written while it was in front of the model."]
    return "\n".join([*lines, *(f"Could not be read: {path}" for path in kept.not_read)])


def _same_file(rt: "KVOSRuntime", name: str) -> set[str]:
    return same_file([name], list(rt.renamed.items()), lambda n: (rt.workspace_root / n).exists())


def _names_after(rt: "KVOSRuntime", old: str) -> list[str]:
    """The names that a file had after this one."""
    out: list[str] = []
    while (old := rt.renamed.get(old, "")) and old not in out:
        out.append(old)
    return out


def _out_of_the_books(rt: "KVOSRuntime", name: str, own: set[str], behind: set[str]) -> None:
    """What the chat knows of the file besides its bricks. Bookmarks keep their other files."""
    mine = lambda lid: _of(lid, name)  # noqa: E731
    for node in rt.session_tree.nodes.values():
        leave_out(node.kv_manifest, name.removesuffix("::"), behind, parts=not name.endswith("::"))
    lids = {lid for lid in (*rt._handles, *rt._file_sources, *rt._mounted, *rt._ram_warm) if mine(lid)}
    rt._mounted[:] = [lid for lid in rt._mounted if not mine(lid)]
    for lid in lids:
        for books in (rt._handles, rt._content_shas, rt._file_sources, rt._file_revs, rt.memory_core.world.ast_hashes, rt.disk._seen,
                      rt.disk._looked, rt.disk._kept, rt.disk._away, rt.tools.known, rt.read_at):
            books.pop(lid, None)  # type: ignore[attr-defined]
        rt._ram_warm.discard(lid)
        rt._pinned.discard(lid)
        rt.room.forget(lid)
        rt.compactor.remove_tracking(lid)
        rt.hippocampal_index.remove_brick(lid)
        rt.cow_tracker.forget(lid, lid)
    rt.memory_core.world.brick_ids[:] = [lid for lid in rt.memory_core.world.brick_ids if not mine(lid)]
    rt.repairs.forget()


def _compile_again(rt: "KVOSRuntime", name: str, own: set[str], behind: set[str]) -> tuple[list[str], list[str]]:
    """Take all bricks with the text off the server, and compile those that are loaded without it. A parked one follows when it is needed.
    Returns the loaded files that were compiled anew, and why others were not."""
    made = {h: rt._compiled.pop(h) for h in own | behind if h in rt._compiled}  # first, so that nobody takes them for clean (`_others_need`)
    address = str(getattr(rt.adapter, "base_url", "") or "")
    silent = False  # it is not waited for once per piece; `settle` asks for all of them again
    for h in sorted(own | behind):
        if (silent or not rt._evict_exact_handle_safe(h)) and address and not h.startswith("text_api:"):
            rt.owed.setdefault(place(address), {})[h] = name.removesuffix("::")
            silent = silent or isinstance(rt.adapter, HeliosAdapter) and rt.adapter.brick_rows() is None
        rt._vram_handles.discard(h)
    for h in own:
        for books in (rt._handle_to_logical, rt._handle_tokens):
            books.pop(h, None)  # type: ignore[attr-defined]
        rt._ram_handles.discard(h)
        rt._stripped_handles.discard(h)
    in_use: Mapping[str, str] = {h: lid for lid, h in rt._handles.items()}
    for h in behind & in_use.keys():
        rt._compiled[h] = made[h]._replace(front=tuple(f for f in made[h].front if not _of(f[0], name)))
        if in_use[h] not in rt._mounted:
            rt._stripped_handles.add(h)
            rt._ram_handles.add(h)
    again, not_loaded = [], []
    for lid in [lid for lid in rt._mounted if rt._handles.get(lid) in behind]:
        old = rt._handles[lid]
        try:
            rt.mount_file_text(lid, rt._compiled[old].content)
            again.append(lid)
            for books in (rt._handle_to_logical, rt._handle_tokens, rt._compiled):
                books.pop(old, None)  # type: ignore[attr-defined]
        except (FileNotLoaded, OSError) as exc:
            if lid in rt._mounted:
                rt.yoink_brick(lid, keep_in_ram=False)
            not_loaded.append(str(exc))
    return again, not_loaded

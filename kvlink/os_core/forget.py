"""`/forget FILE` in `kvdeck chat`: a file leaves for good, as with Forget in the studio.

Taking a file out keeps it parked, and its text stands in front of what was compiled behind it. This takes both away: from the
memory of the chat, from its bookmarks and from the server. The files that stood behind it are compiled again without it. Notes about it
go too, in all kept conversations of the project (`forgotten_notes`). The file on the disk, what was said in the conversation and what the
record of turns has are not touched.

Only the person has this. There is no tool for it, and a program that speaks to the chat over `--mode rpc` is refused.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from kvlink.folder_walk import PICTURE_LIMIT, walk_names
from kvlink.forgotten_notes import Forgetting, Found, Gone, KeptNotes, Note, in_other_files, names_one, notes_of, of_capsule, row_of, sort_out, text_on_disk
from kvlink.shown_name import name_behind, shown_name
from kvlink.studio.adapters import HeliosAdapter, _sanitize_brick_body_text, make_delimited_brick_prefix, sha12
from kvlink.studio.cuts import project_name, state_folder
from kvlink.studio.graph import slugify_id
from kvlink.studio.kept import still_elsewhere

from .session_tree import NotThere, leave_out
from .tools import _BASH_SCAN_SKIP_DIRS, FileNotLoaded

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

STAYS = ("The file itself stays on the disk. The conversation stays too, and its record on this computer, with what the model read, printed or noted. "
         "Answers that quote the file go to the model again with your next questions; /new begins without them.")


def _base(lid: str) -> str:
    return lid.partition("::")[0]


def forget(rt: "KVOSRuntime", typed: str) -> dict[str, Any]:
    """Take this file out for good, with its parts (`file::name`) and all that was compiled behind it."""
    if not typed:
        raise NotThere("Usage: /forget <file>")
    name = _base(name_behind(typed).removeprefix("./"))
    owner = {h: lid for lid, h in rt._handles.items()} | rt._handle_to_logical
    own = {h for h, lid in owner.items() if _base(lid) == name}
    behind = {h for h, made in rt._compiled.items() if h not in own and any(_base(lid) == name for lid, _ in made.front)}
    names = [name, *(old for old in rt.renamed if name in _names_after(rt, old))]  # an older list has it under its old name
    how, gone = _notes_that_go(rt, names)
    if not own and not behind and name not in map(_base, rt._file_sources) and not gone.count and not gone.stay and not _kept_with(rt, name):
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
    rt._pending_notices, rt._dirty_diffs = ([line for line in lines if not names_one(Note(line), names)] for lines in (rt._pending_notices, rt._dirty_diffs))
    again, not_loaded = _compile_again(rt, name, own, behind)
    rt._last_join_table = ""
    rt._sync_bus_view()
    rt._tell_neighbours()

    lines = [f"{shown_name(name)} is forgotten: it is not loaded or parked any more, and not on the model server. {STAYS}"]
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
        lines.append(still_elsewhere(rt.neighbours.who_has(rt.adapter.base_url, names, body), shown_name(name)))
        rows = rt.adapter.brick_rows()
        if left := sum(h in rows for h in own | behind) if rows else 0:
            lines.append(f"The model server still has {left} {'piece' if left == 1 else 'pieces'} with its text, perhaps because an answer is being written. /forget {shown_name(name)} tries again.")
    return {"ok": True, "forgotten": name, "read_again": again, "not_loaded": not_loaded, "output": "\n".join([*filter(None, lines), *not_loaded])}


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


def _names_after(rt: "KVOSRuntime", old: str) -> list[str]:
    """The names that a file had after this one."""
    out: list[str] = []
    while (old := rt.renamed.get(old, "")) and old not in out:
        out.append(old)
    return out


def _out_of_the_books(rt: "KVOSRuntime", name: str, own: set[str], behind: set[str]) -> None:
    """What the chat knows of the file besides its bricks. Bookmarks keep their other files."""
    mine = lambda lid: _base(str(lid)) == name  # noqa: E731
    for node in rt.session_tree.nodes.values():
        leave_out(node.kv_manifest, name, behind)
    lids = {lid for lid in (*rt._handles, *rt._file_sources, *rt._mounted, *rt._ram_warm) if mine(lid)}
    rt._mounted[:] = [lid for lid in rt._mounted if not mine(lid)]
    for lid in lids:
        for books in (rt._handles, rt._content_shas, rt._file_sources, rt._file_revs, rt.memory_core.world.ast_hashes, rt.disk._seen,
                      rt.disk._looked, rt.disk._kept, rt.disk._away, rt.tools.known):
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
    for h in own | behind:
        rt._evict_exact_handle_safe(h)
        rt._vram_handles.discard(h)
    for h in own:
        for books in (rt._handle_to_logical, rt._handle_tokens):
            books.pop(h, None)  # type: ignore[attr-defined]
        rt._ram_handles.discard(h)
        rt._stripped_handles.discard(h)
    in_use: Mapping[str, str] = {h: lid for lid, h in rt._handles.items()}
    for h in behind & in_use.keys():
        rt._compiled[h] = made[h]._replace(front=tuple(f for f in made[h].front if _base(f[0]) != name))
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

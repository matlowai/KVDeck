"""What the person does by hand in the tree of the code view: a new file or folder, another name or place, delete. And replace in all files.

Each of them is one step of the undo list, and none writes over or deletes what is not known.

- A new name is a rename of the file system that never lands on something, so size and kind of a file do not matter. What Studio keeps for the file
  goes along as after a rename by another program (`StudioKernel._goes_along`), only that nothing has to be guessed. The steps before it name the
  file by its new name from then on, so the list of changes and Undo of an earlier save still know it.
- Delete puts the texts into the undo list first. What does not fit there is deleted only if the person says so once more (`_not_kept`).
- The step is on the disk before the first file is touched (`_noted`). If KVDeck is ended in the middle, the next start takes out of it what was
  not done (`after_a_stop`), and Undo brings back the rest.
- A hidden file stays hidden: the new name is in the rules before the file has it, and the page tells the person, with “Show it”.

Only the person comes here. The server refuses everybody else before it looks at a name.
"""
from __future__ import annotations

import base64
import contextlib
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, ContextManager, Iterable, Iterator, Mapping, Optional

from kvlink.shown_name import shown_name
from kvlink.studio import agent_runs, second_try, text_search, undo_marks
from kvlink.studio.guardrails import FILE_MODE_RANK, AccessDeniedByGuardrail
from kvlink.studio.undo_kept import FILES
from kvlink.studio.undo_shelf import _runs

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel


class No(Exception):
    """It was not done. The words are for the person."""

    def __init__(self, text: str, code: str = "NOT_POSSIBLE") -> None:
        super().__init__(text)
        self.code = code


def _place(k: StudioKernel, raw: Any) -> tuple[Path, str]:
    """Where this is, and its name in the project. A link is meant itself, not what it leads to."""
    parts = str(raw or "").replace(os.sep, "/").strip("/").split("/")
    if any(p in ("", ".", "..") or "\0" in p for p in parts):
        raise No(f"“{raw}” cannot be a name.", "BAD_NAME")
    place = Path(os.path.realpath(k.workspace_root.joinpath(*parts[:-1])), parts[-1])
    rel, g = k.guardrails.name_in_project(str(place)), k.guardrails
    if rel is None:
        raise No(f"{shown_name(raw)} is not in this project.", "BAD_NAME")
    if g.is_immutable_path(rel):
        raise No(f"{shown_name(rel)} belongs to Git or to KVDeck itself.")
    if not os.path.islink(place) and g.evaluate_path_mode(rel, own=True)[0] == "deny":
        raise No(f"A rule in your Guardrails keeps {shown_name(rel)} from everybody, also from this page.")
    return place, rel


def _why(e: OSError, rel: str) -> No:
    if isinstance(e, FileExistsError):
        return No(f"There is something called {shown_name(rel)} already.", "EXISTS")
    if isinstance(e, NotADirectoryError):
        return No(f"{shown_name(rel)}: a file on the way there is no folder.", "BAD_NAME")
    if isinstance(e, FileNotFoundError):
        return No(f"{shown_name(rel)} is not there any more.", "GONE")
    return No(f"{shown_name(rel)}: {e.strerror or e}.")


def _names_below(k: StudioKernel, place: Path, rel: str, sure: bool = True) -> tuple[list[str], dict[str, str], list[str]]:
    """Files, links with where they lead, and folders, all with what they are in the project. The thing itself is among them.
    `sure`: all or an error. Else a folder that cannot be read is there without what lies in it."""
    if place.is_symlink():
        return [], {rel: os.readlink(place)}, []
    if not place.is_dir():
        return [rel], {}, []
    files: list[str] = []
    links: dict[str, str] = {}
    folders: list[str] = []

    def stop(e: OSError) -> None:
        if sure:
            raise e
        folders.append(str(k.guardrails.name_in_project(e.filename)))

    for at, dirs, names in os.walk(place, onerror=stop):
        here = str(k.guardrails.name_in_project(at))
        folders.append(here)
        for n in (*dirs, *names):
            if os.path.islink(p := os.path.join(at, n)):
                links[f"{here}/{n}"] = os.readlink(p)
            elif n in names:
                files.append(f"{here}/{n}")
    return files, links, folders


def _keeps_from_all(k: StudioKernel, files: Iterable[str], rel: str) -> None:
    """What a rule of the person keeps from everybody is no more to be had through the folder that it lies in."""
    with k.guardrails.one_look():
        for f in files:
            if k.guardrails.evaluate_path_mode(f, own=True)[0] == "deny" and not k.guardrails.is_immutable_path(f):
                raise No(f"A rule in your Guardrails keeps {shown_name(f)} from everybody, also from this page. So {shown_name(rel)} stays as it is.")


def _make_folders(root: Path, folder: Path) -> list[str]:
    """Returns those that were not there, the upper ones first."""
    made: list[str] = []
    for f in [*reversed([p for p in folder.parents if p.is_relative_to(root)]), folder]:
        if not f.is_dir():
            try:
                f.mkdir()
            except OSError:
                _take_empty(root, made)
                raise
            made.append(f.relative_to(root).as_posix())
    return made


def _take_empty(root: Path, folders: Iterable[str]) -> None:
    """The deepest first. One with something in it stays."""
    for f in sorted(folders, reverse=True):
        with contextlib.suppress(OSError):
            os.rmdir(root / f)


@contextlib.contextmanager
def _noted(k: StudioKernel, kind: str, label: str, rev: Mapping[str, Any], files: list[str]) -> Iterator[dict[str, Any]]:
    """The step is in the undo list, also on the disk, before the first file is touched. Who does it says "done" in `begun` when nothing can fail any more.
    If it fails before that, the list is as it was. Under the kernel's lock."""
    was = k.undo_stack
    step = k._push_undo(kind, label, {**rev, "hand": True, "begun": "there"}, files, tell=False)
    done = False
    try:
        yield step
        done = True
    finally:
        done = step["revert"].pop("begun") == "done" or done
        if done:
            step["revert"]["begun"] = "there"  # as it is on the disk
            k.undo_kept.begun(step, "")
        else:
            k.undo_stack = was
            k.undo_kept.keep()
            k.undo_kept._said = dict.fromkeys(k.undo_kept._said, ("",))  # it may have pushed older ones off the disk: all are written again
            k.undo_kept.keep()
    k._tell_step(step)


def _news(k: StudioKernel, reason: str, **more: Any) -> None:
    """The model server gets what is new when no more of it comes, as after a save (`store_later`)."""
    with k._lock:
        k.bus_revision += 1
    with k.defer_kv_sync():
        k._try_sync_kv_nonfatal()
    if getattr(k.adapter, "supports_kv_bricks", False):
        k.store_when_quiet(tell=False)
    k.emit("state_sync", {"reason": reason, **more})


# --- a new file or folder ---


def make(k: StudioKernel, path: Any, folder: bool = False) -> dict[str, Any]:
    place, rel = _place(k, path)
    root = k.workspace_root
    with k._lock:
        if os.path.lexists(place):
            raise No(f"There is something called {shown_name(rel)} already.", "EXISTS")
        try:
            made = _make_folders(root, place if folder else place.parent)
        except OSError as e:
            raise _why(e, rel) from None
        if not folder:
            try:
                with open(place, "xb"):
                    pass
            except OSError as e:
                _take_empty(root, made)
                raise _why(e, rel) from None
            k._tell_commands({rel: b""}, {rel: None})
            k._note_number(rel, place)
            k._file_revisions[rel] = k._file_revisions.get(rel, 0) + 1
        files = [] if folder else [rel]
        step = k._push_undo("multi_file_commit", f"New {'folder' if folder else 'file'} {rel}", {
            "files": [{"path": f, "previous_bytes": None} for f in files], "wrote": {f: undo_marks.mark(b"") for f in files}, "made": made}, [rel])
    if not folder:
        k.index_file(rel, "")
    _news(k, "files_made")
    hidden = not folder and k.undo_kept._hidden(rel)
    return {"ok": True, "path": rel, "undo": step["id"], "text": f"{shown_name(rel)} is new." + (" It is hidden from models, a rule fits its name." if hidden else "")}


# --- another name or place ---


def rename(k: StudioKernel, path: Any, to: Any) -> dict[str, Any]:
    place, old = _place(k, path)
    if not os.path.lexists(place):
        raise No(f"{shown_name(old)} is not there any more.", "GONE")
    there, new = _place(k, to)
    if old == new:
        return {"ok": True, "path": new, "undo": None, "text": ""}
    if f"{new}/".startswith(f"{old}/"):
        raise No(f"{shown_name(old)} cannot go into itself.", "BAD_NAME")
    with k._lock:
        verb = "Renamed" if os.path.dirname(old) == os.path.dirname(new) else "Moved"
        step: dict[str, Any] = {}

        @contextlib.contextmanager
        def noted(rev: Mapping[str, Any]) -> Iterator[None]:
            with _noted(k, "file_move", f"{verb} {old} to {new}", {"from": old, "to": new, **rev}, [old, new]) as e:
                try:
                    yield
                finally:
                    e["revert"].update(done)
            step.update(e)

        done: dict[str, Any] = {}
        said, unload = _give_name(k, place, old, there, new, [e for e in k.undo_stack if not e["reverted"]], done, noted)
    k._unloaded(unload)
    _news(k, "files_renamed", renamed=[{"from": old, "to": new}])
    return {"ok": True, "path": new, "undo": step["id"], "text": " ".join([f"{shown_name(old)} is {shown_name(new)} now.", *said])}


def _give_name(k: StudioKernel, place: Path, old: str, there: Path, new: str, steps: Iterable[dict[str, Any]], done: dict[str, Any],
               noted: Callable[[Mapping[str, Any]], ContextManager[None]], open_before: Collection[str] = (), only: Mapping[str, Collection[str]] = {}) -> tuple[list[str], list[str]]:
    """The rename, and everything that goes along. Under the kernel's lock. Returns what to tell the person, and what the model server has to let go
    of (`_unloaded`), which nobody should wait for under the lock. `done` gets what Undo has to know. `noted`: the step is kept before the file is
    touched, and has `done` after it. `steps`: those of the undo list that mean this file or folder. `only`: of these steps just these names, the
    others in them were of other files. `open_before`: files that only their name of now hides, and that name was the rename that is taken back."""
    g, root = k.guardrails, k.workspace_root

    def then(name: str) -> str:
        return new + name[len(old):] if f"{name}/".startswith(f"{old}/") else name

    if g._blind():
        raise No("The rules for what models may see cannot be read now, so nobody can tell whether this file is hidden. Repair them first.")
    try:
        files, links, folders = _names_below(k, place, old)
    except OSError as e:
        raise _why(e, old) from None
    _keeps_from_all(k, files, old)
    _keeps_from_all(k, map(then, files), old)  # else nobody could give it its old name back
    with g.one_look():
        hides, may = g.hidden_by_name(), {n: g.evaluate_path_mode(n)[0] for n in files}
        hidden = [n for n in files if k.undo_kept._hidden(n)]
        # A tag in the file goes along by itself, all other reasons are about the name
        by_name = [n for n in hidden if n not in open_before and not k._heads.tags(root / n) & k._denied_tags(None)]
        rules = {then(n): n for n in ([old] if hides(old) and not open_before else g.named_below(old)) if n not in open_before and not hides(then(n))}
        rules.update({then(n): n for n in by_name if not hides(then(n)) and not any(f"{then(n)}/".startswith(f"{r}/") for r in rules)})
    if os.path.lexists(there) and not undo_marks.only_capitals(place, there):  # before a rule gets the name of somebody else's file
        raise No(f"There is something called {shown_name(new)} already.", "EXISTS")
    made = [f.relative_to(root).as_posix() for f in (*reversed(there.parent.parents), there.parent) if f.is_relative_to(root) and not f.is_dir()]
    done.update(made=made, number=os.lstat(place).st_ino, along={}, rules=list(rules), hidden=[then(n) for n in hidden], dark=[new] if not files and hides(new) and not hides(old) else [])  # a link, or an empty folder
    try:
        with noted(done):
            g.keep_hidden(rules)
            if open_now := [n for n in rules if not g.hidden_by_name()(n)]:  # a rule cannot say every name, as one with a "*" in it
                g.not_kept_hidden(rules)
                raise No(f"{shown_name(rules[open_now[0]])} is hidden from models, and KVDeck cannot keep it hidden under this name. Choose another one.")
            _make_folders(root, there.parent)
            undo_marks.new_name(place, there)
            done["begun"] = "done"
            return _follows(k, old, new, then, files, links, folders, hidden, may, steps, only, done)
    except OSError as e:
        if "begun" in done:  # it has its new name
            raise
        _take_empty(root, made)
        g.not_kept_hidden(rules)
        raise (_why(e, new) if isinstance(e, (FileExistsError, NotADirectoryError)) else _why(e, old)) from None


def _follows(k: StudioKernel, old: str, new: str, then: Callable[[str], str], files: list[str], links: Mapping[str, str], folders: list[str], hidden: list[str],
             may: Mapping[str, str], steps: Iterable[dict[str, Any]], only: Mapping[str, Collection[str]], done: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The file has its new name: what Studio keeps for it goes along."""
    g, rules = k.guardrails, done["rules"]
    k._tell_renamed({n: then(n) for n in (*files, *links, *(f"{f}/" for f in folders))})  # the folders as a command sees them
    known = [n for n in _known(k) if then(n) != n]
    with k.quietly():  # the person has just done it, so no line for each loaded file
        for n in known:
            _goes_along(k, n, then(n))
    for n in files:
        k._file_marks.pop(n, None)
    k._note_number(new, k.workspace_root / new)
    along = done["along"]
    for e in steps:
        mine = only.get(e["id"])
        if e["kind"] in FILES and (now := undo_marks.renamed_in(e, then if mine is None else lambda n, mine=mine: then(n) if n in mine else n)):
            along[e["id"]] = now
    with g.one_look():
        gone_dark = [n for n in files if n not in hidden and k.undo_kept._hidden(then(n))]
        looser = [n for n in files if n not in hidden and FILE_MODE_RANK.get(g.evaluate_path_mode(then(n))[0], 3) < FILE_MODE_RANK.get(may[n], 3)]
    if rules or gone_dark:
        k.agent_runs._keep(look=True)  # texts of hidden files are not kept on the disk
    dark = {*map(then, gone_dark)}
    done["dark"] = sorted(dark) or done["dark"]
    unload = k._unload([str(b["id"]) for b in k.active_bricks if dark.intersection([b.get("file"), *(b.get("members") or ())])])
    text = []
    if gone_dark:
        text.append("Models cannot see it any more, a rule fits its new name." if gone_dark == [old] else f"Models cannot see {agent_runs._some([*map(then, gone_dark)])} any more, a rule fits the new name.")
    if rules:
        text.append("It stays hidden from models." if rules == [new] else f"{agent_runs._some(rules)} stay hidden from models.")
    if looser:
        text.append(f"The rule by which agents may not change {agent_runs._some(looser)}, or ask first, was for the old name.")
    if any(g.get_rank_override(n) is not None for n in files):
        text.append("Its place for the reading limit was set for the old name.")
    return text, unload


def _known(k: StudioKernel) -> set[str]:
    """Every file for which Studio keeps something."""
    bricks = {str(f) for b in (*k.active_bricks, *k.vault_bricks.values()) for f in (b.get("file"), *(b.get("members") or ())) if f}
    with k.graph._lock:
        return {e.uri[7:] for e in k.graph.entities.values() if e.kind == "file" and e.uri.startswith("file://")} | bricks | set(k._away)


def _goes_along(k: StudioKernel, old: str, new: str) -> None:
    with k.graph._lock:  # a file that is gone had this name: the person has given it to another one now
        for i in [e.id for e in k.graph.entities.at(f"file://{new}")]:
            k.graph.remove_entity(i)
    k._away.pop(new, None)
    with contextlib.suppress(OSError, RuntimeError):  # then the text is searched for the cut, as after a rename by another program
        k._cuts.renamed(k._cut_path(old), k._cut_path(new))
    if (eid := k._goes_along(old, new)) is not None:
        k.record.renamed([{"id": eid, "from": old, "to": new}])
    if (mark := k._hidden_by_agent.pop(old, None)) is not None:
        k._hidden_by_agent[new] = mark


def names_in(step: Mapping[str, Any]) -> set[str]:
    """What a rename was about, for who asks whether an agent may hear of it."""
    rev = step["revert"]
    return {rev["from"], rev["to"], *rev["hidden"], *rev["dark"]}


def names_back(k: StudioKernel, step: Mapping[str, Any]) -> set[str]:
    """What Undo of a rename writes: the names that files lose and those that they get. For the question before an agent does it."""
    old, new = step["revert"]["from"], step["revert"]["to"]
    try:
        files = _names_below(k, k.workspace_root / new, new)[0]
    except OSError:
        files = []
    return {old, new, *files, *(old + f[len(new):] for f in files)}


# --- delete ---


def delete(k: StudioKernel, path: Any, look: bool = False, for_good: bool = False) -> dict[str, Any]:
    """`look`: only what the question before it has to say. `for_good`: the person has read that Undo cannot bring it back."""
    place, rel = _place(k, path)
    if not os.path.lexists(place):
        raise No(f"{shown_name(rel)} is not there any more.", "GONE")
    files, links, folders = _names_below(k, place, rel, sure=False)
    _keeps_from_all(k, files, rel)
    size, all_seen = 0, True
    try:
        all_seen = (files, links, folders) == _names_below(k, place, rel)
        size = sum(os.lstat(k.workspace_root / f).st_size for f in files)
        why = _not_kept(k, files, size)
    except OSError as e:
        why = f"{shown_name(e.filename and os.path.basename(e.filename) or rel)} cannot be read ({e.strerror})"
        all_seen = False
    what = shown_name(rel)
    if folders and not all_seen:
        what += " and everything in it"
    elif folders:
        n = len(files) + len(links)
        what += f" and the {n:,} files in it" if n > 1 else " and the file in it" if n else ", an empty folder"
    if look:
        them = "them" if len(files) + len(links) > 1 else "it"
        lasts = not files or size <= k.undo_kept.room() and not any(map(k.undo_kept._hidden, files))
        ask = (f"Delete {what} for good? Undo cannot bring {them} back: {why}." if why else
               f"Delete {what}? Undo brings {them} back{'' if lasts else ', but only until KVDeck ends'}.")
        return {"ok": True, "path": rel, "text": ask, "for_good": bool(why)}
    if why and not for_good:
        raise No(f"Undo cannot bring it back: {why}.", "NOT_KEPT")
    step = None
    if why:
        with k._lock:
            text = _for_good(k, place, files, links, folders, rel, what)
    else:
        step, text = _take(k, place, files, links, folders, rel, what)
    with k._lock:
        k._tell_commands({n: None for n in (*files, *links, *(f"{f}/" for f in folders)) if not os.path.lexists(k.workspace_root / n)}, {})
    with k.graph.many_files():
        for f in _known(k).intersection(files):
            with k._lock:
                if not os.path.lexists(k.workspace_root / f):
                    k._take_over(f, None)
                    k._index_file(f, "")
    _news(k, "files_deleted")
    k.guardrails.record_audit("file_delete", "human", rel, "allow", "By hand" if step else "By hand, for good")
    return {"ok": True, "path": rel, "undo": step and step["id"], "text": text, "stays": os.path.lexists(place)}


def _not_kept(k: StudioKernel, files: Collection[str], size: int) -> str:
    """Why Undo cannot hold these. Nothing: it can."""
    if size > agent_runs._room():
        return f"{size / 2**20:,.0f} MB are more than it may hold"
    with k.guardrails.one_look():
        for f in files:
            at = k.workspace_root / f
            if not stat.S_ISREG(os.lstat(at).st_mode):
                return f"{shown_name(f)} is a pipe or a device"
            if not os.access(at, os.R_OK):
                return f"{shown_name(f)} cannot be read"
            if k.guardrails.is_immutable_path(f):
                return f"{shown_name(f)} belongs to Git or to KVDeck itself"
    return ""


def _for_good(k: StudioKernel, place: Path, files: Collection[str], links: Collection[str], folders: Collection[str], rel: str, what: str) -> str:
    """As much as goes. Returns what to say."""
    root, stays = k.workspace_root, {}
    for f in (*files, *links):
        try:
            os.unlink(root / f)
        except FileNotFoundError:
            pass
        except OSError as e:
            stays[f] = e.strerror
    _take_empty(root, folders)
    if not os.path.lexists(place):
        return f"Deleted for good: {what}."
    stays.update({f: "it cannot be read" for f in folders if (root / f).is_dir() and not os.access(root / f, os.R_OK | os.X_OK)})
    first, why = next(iter(stays.items()), (rel, "something in it is new"))
    if all(os.path.lexists(root / f) for f in (*files, *links, *folders)):
        raise No(f"Nothing was deleted: {shown_name(first)} stays ({why}).")
    return f"Only a part of {shown_name(rel)} was deleted. {shown_name(first)}{f' and {len(stays) - 1:,} more stay' if len(stays) > 1 else ' stays'} ({why})."


def _take(k: StudioKernel, place: Path, files: Collection[str], links: Mapping[str, str], folders: Collection[str], rel: str, what: str) -> tuple[dict[str, Any], str]:
    """All of it goes, and is one step for Undo. What came into a folder meanwhile stays, with the folder."""
    from kvlink.studio.kernel import RevisionConflictError

    root = k.workspace_root
    for at in {os.path.dirname(n) for n in (*files, *links, *folders)}:  # before the first one goes
        if not os.access(root / at, os.W_OK | os.X_OK):
            raise No(f"Nothing was deleted: nothing in {shown_name(at) or 'this project'} may be changed (Permission denied).")
    rights = k.agent_runs._rights([*files, *folders])
    try:
        texts: dict[str, Optional[bytes]] = {f: (root / f).read_bytes() for f in files}
        rev = {"files": [{"path": f, "previous_bytes": data} for f, data in texts.items()], "wrote": dict.fromkeys(texts, ""), "rights": rights, "links": dict(links), "folders": list(folders)}
        with k._lock, _noted(k, "multi_file_commit", f"Deleted {what}", rev, [rel]) as step:
            try:
                k._put_files(dict.fromkeys(texts), texts)
            except (OSError, RevisionConflictError):  # those that had gone already are there again, as new files
                k.agent_runs._set_rights(rights)
                raise
            step["revert"]["begun"] = "done"
            for name, to in links.items():
                with contextlib.suppress(OSError):
                    if os.readlink(root / name) == to:
                        os.unlink(root / name)
            _take_empty(root, folders)
            stays = [f for f in folders if (root / f).is_dir()]
            step["revert"].update(links={n: to for n, to in links.items() if not os.path.lexists(root / n)}, folders=[f for f in folders if f not in stays])
    except RevisionConflictError as e:
        raise No(f"{shown_name(e.path)} changed in this moment. Nothing was deleted.", "CHANGED") from None
    except AccessDeniedByGuardrail as e:
        raise No(str(e)) from None
    except OSError as e:
        raise _why(e, rel) from None
    return step, f"Deleted: {what}." + (f" {shown_name(stays[0])} stays, something in it is new." if stays else "")


# --- replace in all files ---


def replace(k: StudioKernel, ask: Mapping[str, Any], waits_at: Any = None) -> Optional[dict[str, Any]]:
    """`ask`: what was searched, `put`, and `files` as `text_search.replaced` takes them. None: nobody waits any more, and nothing was done.
    `look` in it: only what the question before it has to say besides."""
    from kvlink.studio.kernel import RevisionConflictError

    files = {str(f["path"]): {"mark": str(f["mark"]), "hits": int(f["hits"]), "skip": [int(i) for i in f.get("skip") or ()]} for f in ask["files"]}
    how = {key: bool(ask.get(key)) for key in ("case", "word", "regex")}
    text_search.pattern(str(ask["query"]), **how)  # re.error says what is wrong with it
    for f in files:
        _place(k, f)
    if ask.get("look") is True:
        hidden = [f for f in files if k.undo_kept._hidden(f)]
        with contextlib.suppress(OSError):
            if sum(os.stat(k.workspace_root / f).st_size for f in files) > k.undo_kept.room():
                return {"ok": True, "text": "Undo brings the old text back, but only until KVDeck ends."}
        return {"ok": True, "text": f"For {agent_runs._some(hidden)} Undo works only until KVDeck ends." if hidden else ""}
    got = text_search.apart({"root": str(k.workspace_root), "files": files, "query": str(ask["query"]), "put": str(ask["put"]), **how}, waits_at)
    if got is None:
        return None
    left: dict[str, str] = got["left"]
    texts = {f: base64.b64decode(d["text"]) for f, d in got["done"].items()}
    was: dict[str, Optional[bytes]] = {}
    step = None
    with k._lock:
        while texts:
            try:
                was = {f: second_try._bytes_of(k.workspace_root / f) for f in texts}
                n = sum(got["done"][f]["n"] for f in texts)
                rev = {"files": [{"path": f, "previous_bytes": data} for f, data in was.items()], "wrote": {f: undo_marks.mark(data) for f, data in texts.items()}}
                with _noted(k, "multi_file_commit", f"Replaced {_places(n, len(texts))}", rev, list(texts)) as step:
                    k._put_files(texts, was, {f: files[f]["mark"] for f in texts})
                    step["revert"]["begun"] = "done"
                break
            except RevisionConflictError as e:  # in this very moment: the others go on
                for c in e.conflicts:
                    texts.pop(c["path"], None)
                    left[c["path"]] = "has changed since"
            except OSError as e:
                raise No(f"Nothing was replaced: a file could not be written ({e.strerror or e}).") from None
    n = sum(got["done"][f]["n"] for f in texts)
    if texts:
        with k.defer_kv_sync():
            k._show_files(texts)
        _news(k, "files_replaced")
    by_reason: dict[str, list[str]] = {}
    for f, why in left.items():
        by_reason.setdefault(why, []).append(f)
    stays = "".join(f" Left as {'it is' if len(names) == 1 else 'they are'}: {agent_runs._some(names, 4)} ({why})." for why, names in by_reason.items())
    return {"ok": True, "places": n, "files": len(texts), "left": left, "undo": step["id"] if texts else None, "text": f"Replaced: {_places(n, len(texts))}.{stays}"}


def _places(n: int, files: int) -> str:
    return f"{n:,} {'place' if n == 1 else 'places'} in {files:,} {'file' if files == 1 else 'files'}"


# --- Undo ---


def in_the_way(k: StudioKernel, step: Mapping[str, Any]) -> tuple[list[str], str]:
    """What keeps Undo from taking this step back, and how it is said, beside the marks of the texts that Undo looks at itself."""
    rev, root = step["revert"], k.workspace_root
    if step["kind"] == "file_move":
        old, new = rev["from"], rev["to"]
        if later := _went_on(k, step):
            return [new], later
        if not os.path.lexists(root / new):
            return [new], f"{shown_name(new)} is not there any more, so Undo cannot give it its old name back."
        if os.path.lexists(root / old) and undo_marks.mark_now(k, old) and not undo_marks.only_capitals(root / new, root / old):
            return [old], f"There is something else called {shown_name(old)} now, so {shown_name(new)} keeps its name."
        return [], ""
    if rev.get("made") and not rev.get("files"):
        folder = rev["made"][-1]
        with contextlib.suppress(OSError):
            return ([folder], f"There is something in {shown_name(folder)} now, so Undo leaves it.") if os.listdir(root / folder) else ([], "")
        return [folder], f"{shown_name(folder)} is not there any more."
    for name in (*(rev.get("links") or ()), *(f for f in rev.get("folders") or () if not (root / f).is_dir())):
        if os.path.lexists(root / name):
            return [name], f"There is something called {shown_name(name)} again, so Undo leaves it as it is."
    return [], ""


def _went_on(k: StudioKernel, step: Mapping[str, Any]) -> str:
    """A later step took the file away from this name, so whatever has the name now is another one."""
    at, new = step["revert"]["to"], step["revert"]["to"]
    here = next((i for i, e in enumerate(k.undo_stack) if e["id"] == step["id"]), len(k.undo_stack))
    for e in k.undo_stack[here + 1:]:
        rev = e["revert"]
        if e["reverted"] or e.get("lost"):
            continue
        if e["kind"] == "file_move" and f"{at}/".startswith(f"{rev['from']}/"):
            at = rev["to"] + at[len(rev["from"]):]
        elif at in (rev.get("moved") or {}):  # by a command
            at = rev["moved"][at]
        elif at == new and (at in (rev.get("folders") or ()) or at in (rev.get("links") or ()) or (rev.get("wrote") or {}).get(at) == ""):
            return f"{shown_name(new)} was deleted after this step. Take that back first."
    return f"{shown_name(new)} was renamed to {shown_name(at)} after this step. Take that back first." if at != new else ""


def name_back(k: StudioKernel, step: Mapping[str, Any]) -> str:
    """Returns what the person should hear of it."""
    from kvlink.studio.kernel import RevisionConflictError

    rev, at = step["revert"], next((i for i, e in enumerate(k.undo_stack) if e["id"] == step["id"]), len(k.undo_stack))
    old, new, root = rev["from"], rev["to"], k.workspace_root
    try:
        with k._lock:
            # The steps that got the new name then, and those that came later. An older one can mean another file that had this name before
            steps = [e for i, e in enumerate(k.undo_stack) if (i > at or e["id"] in rev["along"]) and not e["reverted"]]
            if (root / old).is_dir() and not (root / old).is_symlink() and not undo_marks.mark_now(k, old) and not undo_marks.only_capitals(root / new, root / old):
                _take_empty(root, [os.path.relpath(at, root) for at, _, _ in os.walk(root / old)])  # empty folders, as Undo of a save leaves them
            done: dict[str, Any] = {}
            unload = _give_name(k, root / new, new, root / old, old, steps, done, lambda _: contextlib.nullcontext(), rev["dark"], rev["along"])[1]
            step["revert"]["again"] = {key: value for key, value in done.items() if key != "begun"}  # for who takes this Undo back
            _take_empty(root, rev["made"])
            k.guardrails.not_kept_hidden(rev["rules"])
    except No as e:
        if e.code in ("EXISTS", "GONE"):
            raise RevisionConflictError(old if e.code == "EXISTS" else new, "the name from before", "another") from None
        raise OSError(0, str(e)) from None
    k._unloaded(unload)
    _news(k, "files_renamed", renamed=[{"from": new, "to": old}])
    return "Models can see it again" if any(not k.undo_kept._hidden(old + n[len(new):]) for n in rev["dark"]) else ""


def folders_back(k: StudioKernel, rev: Mapping[str, Any]) -> None:
    """After the texts of a step stand as before: the folders and links that went with them, and without those that came."""
    root = k.workspace_root
    for f in rev.get("folders") or ():
        (root / f).mkdir(parents=True, exist_ok=True)
    for name, to in (rev.get("links") or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileExistsError):
            os.symlink(to, root / name)
    _take_empty(root, rev.get("made") or ())


# --- KVDeck was ended in the middle ---


def after_a_stop(k: StudioKernel) -> None:
    """At the start: steps that were begun and not ended, by the person or by Undo of them. What of them is as before leaves the step, so that
    Undo has just the rest."""
    for e in list(k.undo_stack):
        with contextlib.suppress(OSError, LookupError, TypeError, ValueError, AttributeError):  # a damaged step is no reason not to start
            begun = e["revert"].pop("begun", None)
            if begun and not (_move_as_it_is(k, e, begun) if e["kind"] == "file_move" else _texts_as_they_are(k, e)):
                k.undo_stack = [other for other in k.undo_stack if other is not e]


def _move_as_it_is(k: StudioKernel, step: dict[str, Any], begun: str) -> bool:
    """False: the file has its old name, so there is nothing to take back. What Studio keeps for the file finds it as after a rename by another program."""
    rev, root, at = step["revert"], k.workspace_root, k.undo_stack.index(step)
    old, new = rev["from"], rev["to"]
    here, was = (os.path.lexists(root / n) for n in (new, old))
    if here and was and "number" in rev:  # one of them came by its name since the stop
        here = os.lstat(root / new).st_ino == rev["number"]
    if not here and was:
        if begun == "back":
            for i, e in enumerate(k.undo_stack):
                mine = rev["along"].get(e["id"])
                if e["kind"] in FILES and e["revert"] and (i > at or mine):
                    undo_marks.renamed_in(e, lambda n, mine=mine: old + n[len(new):] if f"{n}/".startswith(f"{new}/") and (mine is None or n in mine) else n)
        _take_empty(root, rev["made"])
        k.guardrails.not_kept_hidden(rev["rules"])
        return False
    if begun == "there" and here:
        for e in k.undo_stack[:at]:
            if e["kind"] in FILES and e["revert"] and (now := undo_marks.renamed_in(e, lambda n: new + n[len(old):] if f"{n}/".startswith(f"{old}/") else n)):
                rev["along"][e["id"]] = now
        rev["dark"] = [f for f in _names_below(k, root / new, new, sure=False)[0] if f not in rev["hidden"] and k.undo_kept._hidden(f)]
    return True


def _texts_as_they_are(k: StudioKernel, step: dict[str, Any]) -> bool:
    rev, root = step["revert"], k.workspace_root
    before, wrote, rights = k._files_before(step), rev["wrote"], rev.get("rights") or {}
    back = {f for f, data in before.items() if (now := undo_marks.mark_now(k, f)) != wrote[f] and now == undo_marks.mark(data)}
    # Somebody has written these since the stop. They would keep Undo from all others in the step, so they leave it, and what Undo knew of them lies on the shelf
    other = {f: data for f, data in before.items() if f not in back and undo_marks.mark_now(k, f) != wrote[f]}
    if other:
        k.shelf.add(step["label"], {f: (data, rights.get(f) or 0o644) for f, data in other.items() if data is not None})
        step["left"] = list(dict.fromkeys([*(step.get("left") or ()), *other]))
        back |= other.keys()
    back |= {f for f in rev.get("folders") or () if (root / f).is_dir()}
    back |= {f for f, to in (rev.get("links") or {}).items() if os.path.islink(root / f) and os.readlink(root / f) == to}
    k.agent_runs._set_rights({f: mode for f, mode in rights.items() if f in back and f not in other})
    for at in {os.path.dirname(f) for f in before}:  # each folder once, there can be thousands of files in it
        for left in (root / at).glob("*.kvstudio.*.tmp"):  # a text on its way
            with contextlib.suppress(OSError, IndexError, KeyError):
                f = f"{at}/{left.name}".lstrip("/").rsplit(".kvstudio.", 1)[0]
                if not _runs(left.name.split(".")[-3]) and not left.is_symlink() and undo_marks.mark(left.read_bytes()) in (wrote[f], undo_marks.mark(before[f])):
                    left.unlink()
    rev["files"] = [f for f in rev["files"] if f["path"] not in back]
    for key in ("wrote", "rights", "links"):
        rev[key] = {f: v for f, v in (rev.get(key) or {}).items() if f not in back}
    rev["folders"] = [f for f in rev.get("folders") or () if f not in back]
    return bool(rev["files"] or rev["links"] or rev["folders"])

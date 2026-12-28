"""Files that the model asks for while it answers are loaded, once, and stay: the next question and the next conversation use the same piece.

The tool then answers with one line in place of the text, and the text stands in front of the model with the next step of the same answer.
A search or a list stays short text in the answer that asked for it.

Who loaded a file stands on its piece (`fetched`); without it the person did. When room is needed, what only the model or KVDeck fetched
leaves first, longest unused first. A model puts away only such files. They stay stored as long as there is room, so that they come back unread.
"""
from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Optional

from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name, with_shown_names
from kvlink.studio import agent_room, cuts, whole_or_part
from kvlink.studio.guardrails import AccessDeniedByGuardrail

MODEL, AGENT = "the model", "the coding agent"
PUT_AWAY = "put_away"
READERS = frozenset(("read_workspace_file", "read_file"))
NOTES = frozenset(("kv.commit_turn", "kv.update_memory"))  # their result is the whole board, which stands in front of the model anyway
SHORT = READERS | NOTES | {"mem.search", "list_workspace_files", "list_files", "grep_code", "kv_mount_file", PUT_AWAY}
HOW_TO_READ = (
    "- `read_workspace_file(path, start_line?, end_line?)` — load a file: the whole text is in front of you from the next step on, and stays for later questions. "
    "Lines are for a very long file: you get just these, for this answer. Any other file is loaded whole all the same"
)
HOW_TO_PUT_AWAY = "- `put_away(paths)` — take files that you have loaded out of your sight when they are of no more use; reading one again brings it back at once"
NAMES = 60  # so many names of files that are ready; the search finds the others


def by(kernel: Any, brick: str) -> str:
    return next((str(b["fetched"]) for b in list(kernel.active_bricks) if b["id"] == brick and b.get("fetched")), "")


def all_of(kernel: Any) -> list[str]:
    return [str(b["id"]) for b in list(kernel.active_bricks) if b.get("fetched")]


def _names_of(brick: Mapping[str, Any]) -> list[str]:
    return [str(brick["file"])] if brick.get("file") else [str(m) for m in brick.get("members") or ()]


def _state(kernel: Any, rel: str) -> tuple[str, Optional[Mapping[str, Any]]]:
    """Whether this file is in front of the model: whole, as a part, or not. A part is what the person chose, and stays so."""
    with kernel._lock:
        here = [b for b in kernel.active_bricks if b.get("tier") not in ("T3", "W0") and rel in _names_of(b)]
        whole = next((b for b in here if b.get("kind") != "subdoc" and not b.get("sliced") and not b.get("cut_here_only")), None)
        if whole is not None:
            return "whole", whole
        away = [b for b in kernel.vault_bricks.values() if b.get("file") == rel]
        return ("part", here[0]) if here else ("part", None) if any(b.get("cut_here_only") for b in away) else ("", None)


def load(kernel: Any, path: str, view: Any, needed: Collection[str] = ()) -> Optional[dict[str, Any]]:
    """Load the whole file as its own piece. None: it cannot be one here (no store, no room, only a part of it may be seen), so it goes as text.

    `needed`: files of this answer, which do not leave for it."""
    if not kernel._adapter_holds_kv() or view.horizon_rank is not None or view.strip_summaries:
        return None
    try:
        text, rel = kernel.read_for_model(path, view)
    except (OSError, ValueError, AccessDeniedByGuardrail, cuts.CutUnclear):
        return None
    state, there = _state(kernel, rel)
    if state == "part":
        return None
    new = state == ""
    if new:
        if not text.strip() or not _room_for(kernel, estimate_tokens(text), {rel, *needed}):
            return None
        try:
            with kernel.steps_of_an_agent(by=MODEL), kernel.defer_kv_sync():
                there = kernel.mount_file(rel, actor=view.principal, view=view, by=MODEL)["brick"]
        except (OSError, ValueError, AccessDeniedByGuardrail, cuts.CutUnclear):  # hidden, cut or gone in this moment
            return None
    else:
        kernel._touch([str(there["id"])])  # type: ignore[index]
    return {"path": rel, "loaded": True, "new": new, "tokens": int(there["tokens"]), "content_hash": there.get("content_hash")}  # type: ignore[index]


def _room_for(kernel: Any, tokens: int, needed: Collection[str], leave: bool = True) -> bool:
    """Whether a file of this size fits, with `leave` if need be after files have left that only a model or KVDeck has fetched and nobody uses now."""
    context = int(kernel.adapter.health().get("max_model_len") or 0)
    most = agent_room.Room.of(context).files * 6 // 7 if context else 0  # as in `found_files.load_for`
    while True:
        with kernel._lock:
            held = sum(int(b.get("tokens") or 0) for b in kernel.active_bricks)
            in_use = set().union(*kernel._needed_now.values())
            may_go = sorted(
                (b for b in kernel.active_bricks if b.get("fetched") and not b.get("pinned") and b["id"] not in in_use and not needed & set(_names_of(b))),
                key=lambda b: kernel._used.get(b["id"], 0),
            )
        if (not most or held + tokens <= most) and kernel.room_for_one_more(tokens):
            return True
        if not may_go or not leave:
            return False
        take_out(kernel, [str(may_go[0]["id"])], MODEL)


def take_out(kernel: Any, ids: Iterable[str], who: str) -> list[str]:
    """Out of the sight of the model, not out of the store. Returns the files."""
    done = []
    with kernel.steps_of_an_agent(by=who), kernel.defer_kv_sync():
        for i in ids:
            name = next((_names_of(b) for b in list(kernel.active_bricks) if b["id"] == i), [])
            if kernel.evict_brick(i, actor="agent", exact_only=True).get("ok"):
                done += name
    return done


def put_away(kernel: Any, paths: Sequence[Any], view: Any) -> dict[str, Any]:
    done, not_done = [], []
    for path in paths:
        rel = str(path or "").strip().removeprefix("./")
        brick = next((b for b in list(kernel.active_bricks) if rel and (rel in _names_of(b) or b["id"] == rel)), None)
        if brick is None or not kernel._brick_visible(brick, view):
            not_done.append(f"{shown_name(rel)} is not loaded")
        elif not brick.get("fetched") or brick.get("pinned"):
            not_done.append(f"{shown_name(rel)} was loaded by the person, so it stays")
        else:
            done += take_out(kernel, [str(brick["id"])], MODEL)
    return {"put_away": done, "not_done": not_done}


def _whole(kernel: Any, tool: str, args: Mapping[str, Any], result: Mapping[str, Any], text: str) -> bool:
    """Whether to load the file: if most of it was asked for, or if that is cheaper than to come back for other lines and nothing has to leave for it."""
    tokens = estimate_tokens(text)
    if tokens <= whole_or_part.worth_whole(kernel) and _room_for(kernel, tokens, set(), leave=False):
        return True
    lines = max(1, text.count("\n") + 1)
    first, last = int(args.get("start_line") or 1), min(lines, int(args.get("end_line") or lines))
    chars = int(args.get("max_chars") or 0) if tool == "read_workspace_file" else 0
    return 2 * (last - first + 1) >= lines and (not chars or 2 * chars >= len(text))


def instead_of_text(kernel: Any, tool: str, args: Mapping[str, Any], res: dict[str, Any], view: Any, needed: Collection[str] = ()) -> dict[str, Any]:
    """The answer of a reading tool: if the file is worth it (`_whole`), it is loaded and the text is not in the answer."""
    rel = str((res.get("result") or {}).get("path") or "")
    try:
        text, rel = kernel.read_for_model(rel, view)
        if not _whole(kernel, tool, args, res["result"], text):
            return res
    except (OSError, ValueError, AccessDeniedByGuardrail, cuts.CutUnclear):
        return res
    kept = load(kernel, rel, view, needed)
    return res if kept is None else {**res, "result": kept}


def goes_as_text(tool: str, args: Mapping[str, Any], res: Mapping[str, Any]) -> bool:
    """A search, a list or a few lines stand in the answer itself. A whole file that could not be loaded is a piece of this answer, as before."""
    whole = tool in READERS and res.get("ok") and not (res.get("result") or {}).get("loaded") and args.get("start_line") is None and args.get("end_line") is None
    return tool in SHORT and not whole


def as_text(tool: str, args: Mapping[str, Any], res: Mapping[str, Any]) -> str:
    """What the model reads of it, behind its question."""
    r = res.get("result") or {}
    if not res.get("ok"):
        said = str(res.get("error"))
    elif r.get("loaded"):
        said = f"{shown_name(r['path'])} is loaded{'' if r.get('new') else ' already'}: the whole file, {r['tokens']:,} tokens, stands above among the loaded files."
    elif tool in NOTES:
        said = "Noted."
    elif tool == PUT_AWAY:
        said = f"Put away: {', '.join(map(shown_name, r['put_away'])) or 'nothing'}.{''.join(f' {w}.' for w in r['not_done'])}"
    elif tool == "mem.search":
        said = _hits(r)
    elif tool == "list_workspace_files":
        said = f"{r.get('count')} files\n{by_folder(r.get('files') or ())}"
    else:
        said = str(r.get("text") if r.get("text") is not None else r.get("content"))
    # The call in the very form in which it has to be written: a model copies what it sees. Behind another form it wrote calls in that one.
    return f"\n\n<tool_call>{json.dumps({'name': tool, 'arguments': with_shown_names(dict(args))}, ensure_ascii=False)}</tool_call>\n<tool_response>\n{said}\n</tool_response>\n"


def by_folder(files: Iterable[str]) -> str:
    """One line for each folder: half as long as a line for each file, and it is read again whenever a file is loaded."""
    folders: dict[str, list[str]] = {}
    for f in files:
        folder, _, name = f.rpartition("/")
        folders.setdefault(folder, []).append(shown_name(name))
    return "\n".join(f"{shown_name(d)}/: {' '.join(names)}" if d else " ".join(names) for d, names in folders.items())


def _hits(r: Mapping[str, Any]) -> str:
    rows = []
    for n, h in enumerate(r.get("hits") or (), int(r.get("skipped") or 0) + 1):
        names = ", ".join(map(str, h.get("matched_symbols") or ()))
        snippet = re.sub(r"\s+", " ", str(h.get("snippet") or "")).strip()
        rows.append(f"{n}. {shown_name(h['path'])}, lines {h.get('line_start')} to {h.get('line_end')}{f' ({names})' if names else ''}{', loaded' if h.get('already_mounted') else ''}: {snippet}")
    found, until = int(r.get("found") or 0), int(r.get("skipped") or 0) + len(rows)
    if found > until:
        rows.append(f"At least {found - until} more files match; skip={until} gives the next ones.")
    if r.get("note"):
        rows.append(str(r["note"]))
    return "\n".join(rows) or "Nothing was found."


def tokens_of(calls: Iterable[Mapping[str, Any]]) -> int:
    """Tokens that these calls have put in front of the model as pieces."""
    done = [r for c in calls if isinstance(r := c["result"].get("result"), Mapping) and r.get("loaded")]
    return sum(int(r.get("tokens") or 0) for r in done if r.get("new"))


def ready_line(names: Sequence[str], tools: bool = True) -> str:
    more = f"; and {len(names) - NAMES} more" if len(names) > NAMES else ""
    return f"READ BEFORE, NOT IN FRONT OF YOU NOW{' (read one again and it is there at once)' if tools else ''}: " + "; ".join(map(shown_name, names[-NAMES:])) + more

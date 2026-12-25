"""An old answer says which of its files have changed or were put away since.

Without that, a model that reads the conversation finds an answer that the files in front of it do not bear out, and calls it wrong or
invented, although it was right when it was given. The note stands at the answer itself. It is made anew for each question and is
kept nowhere. It comes and goes only when a loaded file changes, is put away or comes back. All that stands before the conversation
is then sent anew anyway, so the note costs a server's cached beginning nothing.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name

MOST_NAMES = 3
_READERS = ("read_workspace_file", "read_file", "kv.mount_subdoc")  # tools that give the text of one file

Then = tuple[tuple[str, str, Optional[str]], ...]  # (id of the brick, file, hash of its text; no hash: read with a tool)


def _then(kernel: Any, turn: Mapping[str, Any]) -> Then:
    """The files whose text the model had for this answer, as far as Studio has written it down."""
    from kvlink.studio.kernel import files_read_by

    receipt = turn.get("receipt") or {}
    seen = {i for r in receipt.get("round_receipts") or () for i in r.get("bricks_mounted") or ()}
    sent = set((receipt.get("answered_by") or {}).get("files") or ())
    files: dict[str, tuple[str, str, Optional[str]]] = {}
    for call in receipt.get("tool_calls") or ():
        result = call.get("result") or {}
        if call.get("name") in _READERS and result.get("ok"):
            files.update({f: ("", f, None) for f in files_read_by(str(call["name"]), call.get("arguments") or {}, result.get("result"))})
    frame = (kernel.time_machine.get_turn_frame(str(turn.get("id"))) or {}) if seen or sent else {}
    for b in (frame.get("world_inputs") or {}).get("bricks") or ():
        if b.get("file") and b.get("tier") != "W0" and (b.get("id") in seen or b["file"] in sent):
            files[b["file"]] = (str(b["id"]), str(b["file"]), str(b.get("content_hash") or ""))
    return tuple(files.values())


def _named(names: Sequence[str]) -> str:
    more = len(names) - MOST_NAMES
    return ", ".join(map(shown_name, names[:MOST_NAMES])) + (f" and {more} more" if more > 0 else "")


def note(then: Then, now: Mapping[str, tuple[str, str]], here: set[str], said: str) -> tuple[list[str], list[str]]:
    """(files that have changed, files that are gone). `now`: id of each loaded brick -> (file, hash). `here`: files that tools have
    read and whose text is still in front of the model. `said`: the question and its answer; if they name files, only those count."""
    loaded = {file: text for file, text in now.values()}
    texts = set(loaded.values())
    changed, gone = [], []
    about = {f for _, f, _ in then if f in said or f.rsplit("/", 1)[-1] in said}
    for brick, file, text in then:
        if about and file not in about:
            continue
        name, new = now.get(brick) or (file, loaded.get(file))
        if text is None:
            if file not in loaded and file not in here:
                gone.append(file)
        elif new is None:
            if text not in texts:
                gone.append(file)
        elif new != text:
            changed.append(name)
    return changed, gone


def as_told(kernel: Any, turns: Sequence[Mapping[str, Any]], view: Any, thread_id: str) -> list[Mapping[str, Any]]:
    """The turns as a model reads them. Files that this view may not see are not named."""
    known: dict[str, Then] = kernel.__dict__.setdefault("_texts_behind_turns", {})
    with kernel._lock:
        bricks = [*kernel.active_bricks, *(b for b in kernel.vault_bricks.values() if b.get("aside"))]
        now = {str(b["id"]): (str(b["file"]), str(b.get("content_hash") or "")) for b in bricks if b.get("file")}
        here = {f for b in bricks if b.get("thread_id") == thread_id for f in b.get("from_files") or ()}
    out = []
    for turn in turns:
        key = str(turn.get("id"))
        if key not in known:
            known[key] = _then(kernel, turn)
        changed, gone = (
            [f for f in files if kernel.is_path_visible_in_view(f, view)]
            for files in note(known[key], now, here, f"{turn.get('user')}\n{turn.get('assistant')}")
        ) if known[key] and turn.get("assistant") else ([], [])
        words = [f"{_named(changed)} changed"] * bool(changed) + [f"{_named(gone)} is no longer in front of you"] * bool(gone)
        if words:
            line = f"[Since this answer, {', and '.join(words)}. It was given from the text of that time.]"
            turn = {**turn, "assistant": f"{str(turn['assistant']).rstrip()}\n{line}"}
        out.append(turn)
    return out

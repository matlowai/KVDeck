"""What a model reads of old answers.

An answer that rests on a file which is hidden from models now is left out, whoever answers next. It rests on the files that the
model had in front of it, and on those behind the earlier answers that it read then: `behind` in the receipt of the turn. What the
person wrote always stays. Of the others the sentences are left out that repeat what the person has cut out of a file. (`without_hidden`)

An old answer says which of its files have changed or were put away since. (`as_told`)

Without that, a model that reads the conversation finds an answer that the files in front of it do not bear out, and calls it wrong or
invented, although it was right when it was given. The note stands at the answer itself. It is made anew for each question and is
kept nowhere. It comes and goes only when a loaded file changes, is put away or comes back. All that stands before the conversation
is then sent anew anyway, so the note costs a server's cached beginning nothing.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import cut_answers, kept_texts
from kvlink.studio.printed_lines import PREFIX

MOST_NAMES = 3
WITHHELD = "[This answer is left out here: it was given with a file that is hidden from models now.]"
UNSURE = " Answers after that are from before KVDeck wrote down what they rest on, so they may still repeat something of it."
_WILD = re.compile(r"[*?\[]")  # a rule for many files names none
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
        words = [f"This answer is old: {_named(changed)} changed after it. Where a changed file is loaded, that text is the current one."] * bool(changed)
        if gone:
            words.append(f"Since this answer, {_named(gone)} is no longer in front of you. The answer was given from the text of that time.")
        if words:
            line = f"[{' '.join(words)}]"
            turn = {**turn, "assistant": f"{str(turn['assistant']).rstrip()}\n{line}"}
        out.append(turn)
    return out


def _behind(kernel: Any, turn: Mapping[str, Any]) -> tuple[frozenset[str], frozenset[str], bool, bool]:
    """The files that this answer rests on, as far as Studio has written it down; those of them that it read with tools; whether it
    also had results of tools from earlier turns; and whether all is written down (since December 25, 2026)."""
    from kvlink.studio.kernel import files_read_by

    receipt = turn.get("receipt") or {}
    kernel.printed.from_receipt(receipt)
    look = receipt.get("second_look") or {}
    named = [receipt.get("behind"), (receipt.get("answered_by") or {}).get("files"), *([look.get("files"), look.get("behind")] if look.get("shown") else [])]
    files, read, earlier = {f for names in named for f in names or ()}, set(), False
    for call in receipt.get("tool_calls") or ():
        result = call.get("result") or {}
        read |= files_read_by(str(call.get("name")), call.get("arguments") or {}, result.get("result")) if result.get("ok") else set()
    seen = {i for r in receipt.get("round_receipts") or () for i in r.get("bricks_mounted") or ()}
    if seen and "behind" not in receipt:
        frame = kernel.time_machine.get_turn_frame(str(turn.get("id"))) or {}
        files |= {b["file"] for b in (frame.get("world_inputs") or {}).get("bricks") or () if b.get("file") and b.get("id") in seen}
        earlier = any(i.startswith("t3_") for i in seen)
    return frozenset(files | read), frozenset(read), earlier, "behind" in receipt and (not look.get("shown") or "behind" in look)


def rests_on(kernel: Any, turns: Sequence[Mapping[str, Any]]) -> list[tuple[frozenset[str], bool]]:
    """For each turn the files that its answer rests on, and whether these are all."""
    known: dict[str, Any] = kernel.__dict__.setdefault("_files_behind_turns", {})
    out, read_before = [], frozenset()
    for t in turns:
        key = str(t.get("id") or "")
        found = known.get(key) or _behind(kernel, t)
        if key:
            known[key] = found
        files, read, earlier, whole = found
        out.append((files | read_before if earlier else files, whole))
        read_before |= read
    return out


def with_files(kernel: Any, turns: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The turns, each with the files that its answer rests on. A run takes the answers along, and one of these files can be hidden meanwhile."""
    return [{**t, "rests_on": sorted(files)} if files else t for t, (files, _) in zip(turns, rests_on(kernel, turns))]


def kept(text: str, turn: Mapping[str, Any], head: str = "") -> str:
    """An answer of `with_files` for the talk of a run. `head`: the beginning of the text, which stays in any case."""
    return kept_texts.Kept(text, [kept_texts.Source(frozenset(turn.get("rests_on") or ()), None)], "answer", head)


def hidden_now(kernel: Any, files: Collection[str], view: Any, moved: Collection[str] = ()) -> set[str]:
    """Those of these files that this view may not see now, also under a name that they got later. `moved` as in `hidden_since`."""
    later = kernel.graph.names_now(files)
    hidden = set(kernel.hidden_since(view, set(files).union(*later.values()), moved=moved))
    return {f for f in files if f in hidden or later.get(f, set()) & hidden}


def may_name(kernel: Any, view: Any) -> Callable[[str], bool]:
    """Whether KVDeck may name this file to a model when it says what an old answer has done: not one that is hidden, that the person has forgotten, or
    out of which they have cut something."""
    now: list[kept_texts.Now] = []  # nothing is looked at as long as nobody asks

    def may(file: str) -> bool:
        if not now:
            now.append(kept_texts.Now(kernel, view, hidden_now))
        return not (now[0].gone([file]) or now[0].of([file]) or kernel.forgotten_since.any_of((file, *kernel.graph.names_now([file]).get(file, ())), 0.0))

    return may


SHOWN = "shown_since"  # in the store: file -> when the person has let models see it


def person_showed(kernel: Any, names: Iterable[str]) -> None:
    """These files were hidden from models until now. Answers from before say that there is no such file, and the model believes itself."""
    if names := [n for n in names if not _WILD.search(n) and (kernel.workspace_root / n).is_file()]:
        with kernel._lock:
            since = json.loads(kernel.time_machine.get_meta(SHOWN) or "{}")
            kernel.time_machine.set_meta(SHOWN, json.dumps({**since, **dict.fromkeys(names, time.time())}))


def hidden_by_name(policy: Mapping[str, Any]) -> set[str]:
    """What the rules of the person hide under a name of its own."""
    return {str(r.get("pattern")) for r in policy.get("rules") or () if r.get("mode") == "deny"} | {str(p) for p in policy.get("locked_paths") or ()}


def _with_shown(kernel: Any, turns: list[Mapping[str, Any]], view: Any) -> list[Mapping[str, Any]]:
    """The last answer from before the person showed a file says so, if it goes along. Only files that this view may see now."""
    news: dict[int, list[str]] = {}
    for name, at in json.loads(kernel.time_machine.get_meta(SHOWN) or "{}").items() if turns else ():
        before = [i for i, t in enumerate(turns) if t.get("assistant") not in (None, "", WITHHELD) and float(t.get("timestamp") or t.get("ts") or at) < at]
        if before and kernel.model_may_see(name, view):
            news.setdefault(before[-1], []).append(name)
    return [{**t, "assistant": f"{str(t['assistant']).rstrip()}\n[Since this answer you may see {_named(sorted(news[i]))}. Before, it was hidden from you, "
             "so what was said until here about what there is can be wrong.]"} if i in news else t for i, t in enumerate(turns)]


def without_hidden(kernel: Any, turns: Sequence[Mapping[str, Any]], view: Any, tell: bool = True) -> tuple[list[Mapping[str, Any]], set[str], str]:
    """The turns without the answers that rest on a file hidden since, and without what repeats something that the person has cut out of a file
    (`cut_answers`); the files behind the others; and a line for the person about what is left out, and about answers after that of which it is not known. `tell`: a model reads them, see `_with_shown`."""
    of = rests_on(kernel, turns)
    behind: set[str] = set().union(*(files for files, _ in of))
    hidden = hidden_now(kernel, behind, view) if behind else set()
    out, left_out, unsure = [], 0, ""
    for t, (files, whole) in zip(turns, of):
        if files & hidden:
            t, left_out = {**t, "assistant": WITHHELD}, left_out + 1
        elif left_out and not whole and t.get("assistant"):
            unsure = UNSURE
        out.append(t)
    out, cut_line = cut_answers.leave_out(kernel, out, [files for files, _ in of], lambda f: kernel.model_may_see(f, view))
    if tell:
        out = _with_shown(kernel, out, view)
    what = "An earlier answer is" if left_out == 1 else f"{left_out} earlier answers are"
    of_outputs = kernel.printed.hidden([f for f in hidden if f.startswith(PREFIX)]).values()
    because = sorted({f for f in hidden if not f.startswith(PREFIX)}.union(*of_outputs))
    line = f"{what} left out for the model: {_named(because)} {'is' if len(because) == 1 else 'are'} hidden from models now.{unsure}" if left_out else ""
    return out, behind - hidden, " ".join(filter(None, [line, cut_line]))

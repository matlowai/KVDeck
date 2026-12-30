"""Texts that are sent again with every step of an answer, each with the files that it came from.

What a tool gave is read once and then goes along with every later request of the same answer. If the person cuts something out of
a file meanwhile, what was read of this file before the cut must not go along any more. So each such text notes its files and the cuts that were
known when it was read (`Kept`), and right before a request is put together it is asked again (`Now`): if one of the files has a cut that is not
among them, a sentence stands in its place. Nothing is compared by words, so nothing else is left out, and nothing that is kept is written anew:
when the person takes the cut back, the text goes along again. Only the sentence for a command or a search compares: it says what was run as far as
that holds no word of what was cut out.

Some texts rest on that file and it is not noted: what the model has written itself, in this answer or an earlier one, and what a program printed
that does not name the file. Of those the sentences are left out that repeat what was cut out since they were written (`cut_answers`).

What the model thought (`thoughts`) goes whole or not at all: a sentence taken out of the middle of a thought would be missed by nobody.

If the person hides a file, the same holds for its text, for earlier answers of the conversation that rest on it, and for what the model has written
itself since it had it.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional, Sequence

from kvlink import written_calls
from kvlink.shown_name import shown_name
from kvlink.studio.printed_lines import PREFIX

DAMAGED = "damaged"  # among the known cuts: the list cannot be read, so nobody knows them
_KEEPS = ("path", "subdir", "terminal", "id", "brick_id")  # arguments of a call that hold a name and no text of a file
_WHAT_RAN = {"run_command": "command", "grep_code": "pattern"}  # the argument that says what to do again
_WORD = re.compile(r"[^\W_]+")


class Source(NamedTuple):
    files: frozenset[str]
    cuts: Optional[frozenset[str]]  # those known when it was read. None: here hiding counts, and not cutting


class Kept(str):
    """A text with its sources. What is put together from it is an ordinary text again, so `Now` is asked before that.

    `kind` says what it is, for the sentence in its place; `head` is what stays in front of that sentence. `what`: the command or the search
    that gave it, or the files that were changed in these steps, so that the model knows what to do again and what not."""

    sources: tuple[Source, ...]
    kind: str
    head: str
    what: tuple[str, ...]
    stands_for: tuple["Kept", ...] = ()  # of a sum-up: the thinking in whose place it stands. It goes along only if that would

    def __new__(cls, text: str, sources: Iterable[Source] = (), kind: str = "read", head: str = "", what: Iterable[str] = ()) -> "Kept":
        self = super().__new__(cls, text)
        self.sources, self.kind, self.head, self.what = tuple(sources), kind, head, tuple(what)
        return self


def known(kernel: Any) -> frozenset[str]:
    """The cuts that are known now, by the moment when they were made. Taken before a tool reads."""
    cuts = getattr(kernel, "_cuts", None)
    if cuts is None or cuts.empty():
        return frozenset()
    return frozenset(at for at, _ in cuts.made()) | ({DAMAGED} if cuts.damage is not None else set())


def files_of(arguments: Mapping[str, Any], result: Mapping[str, Any], read: Collection[str]) -> frozenset[str]:
    """The files whose text can stand in a call and in its result, also when it failed: then the result may quote the place."""
    named = [arguments.get("path"), result.get("path"), *(result.get("mutated_paths") or ())]
    return frozenset({*read, *(str(n) for n in named if n and isinstance(n, str))})


def has_words(arguments: Mapping[str, Any]) -> bool:
    """Whether the model wrote more into a call than names and numbers. Its result can repeat that."""
    return any(k not in _KEEPS and isinstance(v, (str, list, dict)) and v for k, v in arguments.items())


def as_asked(sources: Iterable[Source], arguments: Mapping[str, Any], now: Optional["Now"], had: Collection[str] = ()) -> list[Source]:
    """The sources of a call and its result. If words of the model are in it, it knew the cuts of its request and not those made while it wrote,
    and it rests on all files that the model had in front of it (`had`). `now`: the look for that request."""
    sources = list(sources)
    if not has_words(arguments):
        return sources
    if now is not None and now.looked:
        sources = [s if s.cuts is None else s._replace(cuts=s.cuts & now.cuts) for s in sources]
    return [*sources, Source(frozenset(had), None)] if had else sources


def what_ran(tool: str, arguments: Mapping[str, Any]) -> tuple[str, ...]:
    said = arguments.get(_WHAT_RAN.get(tool, ""))
    return (said.strip(),) if isinstance(said, str) and said.strip() else ()


def written(text: str, had: Collection[str], kind: str = "wrote", now: Optional["Now"] = None) -> str:
    """What the model wrote with these files in front of it. `now`: the look for the request that it answered."""
    knew = [Source(frozenset(), now.cuts)] if now is not None and now.looked else []
    return Kept(text, [Source(frozenset(had), None), *knew], kind) if text and (had or knew) else text


def like(old: Any, new: str) -> str:
    """`new` with the sources of `old`, in whose place it stands."""
    if not isinstance(old, Kept):
        return new
    text = Kept(new, old.sources, old.kind, old.head, old.what)
    text.stands_for = old.stands_for
    return text


def _texts_in(message: Mapping[str, Any]) -> list[Any]:
    return [message.get("content"), *((c.get("function") or {}).get("arguments") for c in message.get("tool_calls") or () if isinstance(c, Mapping))]


def made_of(new: str, messages: Iterable[Mapping[str, Any]], kind: str, head: str = "", what: Iterable[str] = ()) -> str:
    """A short note that was made of these messages: it rests on all that they rest on."""
    sources = {s for m in messages for t in _texts_in(m) if isinstance(t, Kept) for s in t.sources}
    return Kept(new, sources, kind, head, what) if sources else new


def _names(files: Collection[str]) -> str:
    return ", ".join(map(shown_name, sorted(files)))


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def _read(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return str(text)


def _words_in(kept: Any) -> str:
    """All texts and numbers in the arguments of calls, each on a line of its own."""
    if isinstance(kept, (dict, list)):
        return "\n".join(_words_in(v) for v in (kept.values() if isinstance(kept, dict) else kept))
    return "" if kept is None else str(kept)


def _repeats(text: str, words: Collection[str]) -> bool:
    """Whether one of these words stands in a text, also a part of it if that tells something."""
    def one_in(a: str, b: str) -> bool:
        return a in b and (len(a) >= 4 or not a.isalpha())

    return any(w == v or one_in(w, v) or one_in(v, w) for w in _words(text) for v in words)


def kind_of(tool: str, result: Mapping[str, Any]) -> str:
    if tool == "run_command" and "exit_code" in result or tool == "terminal" and result.get("ok"):
        return "ran"
    return "failed" if not result.get("ok") else "edited" if tool in ("edit_file", "write_file", "undo_last_answer") else "read"


class Now:
    """What has become of the sources of kept texts: one look, for one request. A text that may go along comes back as it is."""

    def __init__(self, kernel: Any, view: Any = None, hidden: Callable[[Any, Collection[str], Any], Collection[str]] = lambda *_: (),
                 typed: Callable[[], str] = str) -> None:
        """`hidden`: names those of some files that this view may not see now (`old_answers.hidden_now`). `typed`: all that the person has written in
        this conversation. It goes along anyway."""
        self._kernel, self._view, self._hidden = kernel, view, hidden
        self.looked = kernel is not None
        self.cuts = known(kernel)
        self._made = kernel._cuts.made() if self.cuts else []
        self._typed = typed
        self._answers = getattr(kernel, "cut_answers", None) if self.cuts else None
        self._state: Any = None  # of the answers, looked at once and only if it is needed
        self._under: dict[str, set[str]] = {}
        self._gone: dict[str, bool] = {}  # file -> whether it is hidden
        self._any_gone: dict[frozenset[str], bool] = {}
        self._along: set[frozenset[str]] = set()
        self._compared: set[str] = set()  # files that were read for `_words_of`
        self.met: dict[str, set[str]] = {}  # file -> its cuts that came after something was read of it
        self.hid: set[str] = set()  # files that are hidden, and something that the model had from them is left out

    def of(self, files: Iterable[str], but: Collection[str] = ()) -> dict[str, set[str]]:
        """{file: its cuts, without `but`}, for those of these files that have any. Also under a name that a file got later."""
        new = self.cuts.difference(but)
        if not new:
            return {}
        files = set(files)
        if DAMAGED in new:
            return {f: {DAMAGED} for f in files}
        if more := files - self._under.keys():
            later = self._kernel.graph.names_now(more)
            self._under.update({f: {self._kernel._cut_path(n) for n in (f, *later.get(f, ()))} for f in more})
        made = [(at, path) for at, path in self._made if at in new]
        found = {f: {at for at, path in made if path in self._under[f]} for f in files}
        return {f: cuts for f, cuts in found.items() if cuts}

    def cut_since(self, text: Any) -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for s in text.sources if isinstance(text, Kept) and self.cuts else ():
            for f, cuts in self.of(s.files, s.cuts).items() if s.cuts is not None else ():
                found.setdefault(f, set()).update(cuts)
        return found

    def gone(self, files: Iterable[str]) -> set[str]:
        """Those of these files that are hidden. Each is looked at once, so this says what was so when the request was put together."""
        files = set(files)
        if new := files - self._gone.keys():
            hidden = set(self._hidden(self._kernel, new, self._view))
            self._gone.update({f: f in hidden for f in new})
        return {f for f in files if self._gone[f]}

    def _hide(self, text: Any) -> None:
        """For the person: which hidden files this text rests on."""
        gone = self.gone(f for s in text.sources if s.cuts is None for f in s.files)
        self.hid.update(*self._kernel.printed.hidden([f for f in gone if f.startswith(PREFIX)]).values(), (f for f in gone if not f.startswith(PREFIX)))

    def _is_gone(self, name: str) -> bool:
        """The same for a name as the model has written it."""
        return bool(self.gone(self._kernel.in_the_project([name])))

    def rests_on_hidden(self, text: Any) -> bool:
        """If not, the files behind this text go along."""
        if not isinstance(text, Kept):
            return False
        for s in text.sources:
            if s.cuts is None:
                if s.files not in self._any_gone:
                    self._any_gone[s.files] = bool(self.gone(s.files))
                if self._any_gone[s.files]:
                    return True
        self._along.update(s.files for s in text.sources if s.cuts is None)
        return False

    def along(self) -> frozenset[str]:
        """The files behind all texts that this look has let through."""
        return frozenset().union(*self._along)

    def goes_along(self, text: Any) -> bool:
        return not self.rests_on_hidden(text) and not self.cut_since(text)

    def _thought_goes(self, text: Kept) -> bool:
        """What the model thought (`thoughts`) goes along whole or not at all: it quotes what it had in front of it, and nobody misses a sentence in it.
        Not if one of its files was hidden, cut or forgotten since, nor if it repeats what was cut out of any other file."""
        if self._kernel is None:
            return True
        if self.rests_on_hidden(text):
            self._hide(text)
            return False
        if cut := self.cut_since(text):
            for f, cuts in cut.items():
                self.met.setdefault(f, set()).update(cuts)
            return False
        files, at = {f for s in text.sources for f in s.files}, float(text.what[0]) if text.what else 0.0
        # also if the file was loaded again since: the person has taken out of it what was to be forgotten, and here it still stands
        if files and (later := getattr(self._kernel, "forgotten_since", None)) is not None and (
                later.ever(files.union(*self._kernel.graph.names_now(files).values()), at) or any(f.startswith(PREFIX) for f in files) and later.any_since(at)):
            return False
        if not all(map(self._thought_goes, text.stands_for)):
            return False
        if self._answers is None or (state := self._state or self._answers.look()) is None:
            return True
        self._state = state
        knew = self._knew(text) or frozenset()
        if any(at not in state.units and at not in knew for at in state.there):  # cut since, and nobody can compare it any more
            return False
        if found := self._answers.repeated(str(text), self._typed(), state=state):
            for at in found:
                self.met.setdefault(state.there[at][0], set()).add(at)
        return not found

    def __call__(self, text: Any) -> Any:
        if not isinstance(text, Kept):
            return text
        if text.kind == "thought":
            return text if self._thought_goes(text) else ""
        if self.rests_on_hidden(text):
            if text.kind == "answer":
                from kvlink.studio.old_answers import WITHHELD

                return f"{text.head}{WITHHELD}"
            put = self._in_place_of(text, "a file behind it is hidden from models now", False)
            if put != text:
                self._hide(text)
            return put
        if not (cut := self.cut_since(text)):
            return self._without_repeats(text)
        for f, cuts in cut.items():
            self.met.setdefault(f, set()).update(cuts)
        # What is told of a command or a search may hold no word of any newer cut, also of one in a file that has nothing to do with it.
        return self._in_place_of(text, f"the person has cut something out of {_names(cut)} since", self.cuts.difference(self._knew(text) or ()))

    @staticmethod
    def _knew(text: Kept) -> Optional[frozenset[str]]:
        """The cuts that were known when this was written. None: it says of itself that no cut counts for it."""
        known = [s.cuts for s in text.sources if s.cuts is not None]
        return frozenset.intersection(*known) if known else frozenset() if text.kind == "answer" else None

    def _said_without(self, said: str, text: Kept, why: str) -> str:
        """The words beside the calls of a reply (`text`), without what repeats something that was cut out since."""
        left = self._answers.left_of(said, self._typed(), self._knew(text) or (), state=self._state) if self._answers is not None and said else None
        return said if left is None else left.text or f"[What you wrote here is left out: {why}.]"

    def _without_repeats(self, text: Kept) -> str:
        """This text without the sentences that repeat something which was cut out after it was written."""
        if (knew := self._knew(text)) is None:
            return text
        if self._answers is None or self.cuts <= knew | {DAMAGED} or (state := self._state or self._answers.look()) is None:
            return text
        self._state = state
        body = whole = str(text)[len(text.head):] if text.startswith(text.head) else str(text)
        calls, said = [], ""  # type: ignore[var-annotated]
        if text.kind == "called":  # its words, not how JSON writes them: there a line end and the next word are one. What stays anyway does not count
            sent = _read(text)
            body = _words_in({k: v for k, v in sent.items() if isinstance(v, (str, list, dict)) and k not in _KEEPS} if isinstance(sent, dict) else sent)
        elif text.kind == "reply":
            calls, _, said = written_calls.read_reply(text)
            body = f"{said}\n{_words_in(calls)}" if calls else body
        if not (left := self._answers.left_of(body, self._typed(), knew, state=state)):
            return text
        for at in left.cuts:  # of `state`, which can know one that was made after this look began
            self.met.setdefault(state.there[at][0], set()).add(at)
        why = f"the person has cut something out of {self._answers.names(left.cuts)} since, and it repeats that"
        if text.kind == "called":
            return self._call_without(text, why)
        if calls:  # nothing may be taken out of the middle of a call
            put = self._said_without(said, text, why)
            if put != said and said in whole and not self._answers.repeated(_words_in(calls), self._typed(), knew, state):
                return whole.replace(said, put, 1)
            return f"{put.strip()}\n[The tool calls that you made here are left out: {why}.]".lstrip()
        if left.text is None:
            return self._in_place_of(text, why, left.cuts)
        return f"{str(text)[:len(text) - len(body)]}{left.text}"

    @staticmethod
    def _call_without(text: str, why: str) -> str:
        """A call as valid JSON: its names and numbers stay."""
        arguments = _read(text)
        stays = {k: v for k, v in (arguments if isinstance(arguments, dict) else {}).items() if not isinstance(v, (str, list, dict)) or k in _KEEPS}
        return json.dumps({**stays, "left_out": f"What you wrote here is left out: {why}."}, ensure_ascii=False)

    def _in_place_of(self, text: Kept, why: str, cuts: Any) -> str:
        """The sentence that stands there now. `cuts`: those because of which. False: a file is hidden."""
        if text.kind == "called":
            try:
                arguments = json.loads(text)
            except ValueError:
                arguments = None
            of = arguments if isinstance(arguments, dict) else {}
            stays = {k: v for k, v in of.items() if not isinstance(v, (str, list, dict)) or k in _KEEPS and (cuts or not self._is_gone(str(v)))}
            if stays == arguments or cuts and text.what and (cut := self._words_of(cuts)) is not None and not _repeats("\n".join(map(str, of.values())), cut):
                return str(text)
            return json.dumps({**stays, "left_out": f"What you wrote here is left out: {why}."}, ensure_ascii=False)
        if text.kind == "reply":  # the calls are written into the reply
            calls, _, said = written_calls.read_reply(text)
            if not cuts:
                return f"[What you wrote here{', with its tool calls,' if calls else ''} is left out: {why}.]"
            said = self._said_without(said, text, why)
            return f"{said.strip()}\n[The tool calls that you made here are left out: {why}.]".lstrip() if calls else str(text)
        ran = self._tells(text.what[0], cuts) if text.what and cuts and text.kind != "steps" else ""
        if text.kind == "steps":
            changed = [f for f in text.what if cuts or not self._is_gone(f)]
            what = f"{f'You changed {_names(changed)}. ' if changed else ''}What {'else ' if changed else ''}was read and done here is left out"
        elif text.kind == "read" and ran:
            return f"{text.head}[What the search for `{ran}` found is left out here: {why}. Search again if you need it.]"
        else:
            what = {
                "ran": f"The command {f'`{ran}` ' if ran else ''}ran. What it printed is left out here", "edited": "The change was made. What was said of it is left out here",
                "failed": "This call failed. What was said of it is left out here", "wrote": "What you wrote here is left out", "answer": "This answer is left out here",
            }.get(text.kind, "What was read here is left out")
        return f"{text.head}[{what}: {why}.{' Read it again if you need it.' if text.kind == 'read' and cuts else ''}]"

    def _tells(self, said: str, cuts: Collection[str]) -> str:
        """A command or search as far as it holds no word of what was cut out: whole, or else its first word, its options and its files, with "…"
        for the rest. Nothing if nobody knows any more what was cut out. Of several lines the first."""
        if (cut := self._words_of(cuts)) is None:
            return ""
        if not _repeats(said, cut):
            first, _, more = said.partition("\n")
            return f"{first} …" if more else first
        files = self._kernel.agent_runs.named(said)
        kept = [
            w if (i == 0 or w.startswith("-") or w.strip("'\"").removeprefix("./") in files) and (w.strip("'\"") in files or not _repeats(w, cut)) else "…"
            for i, w in enumerate(said.partition("\n")[0].split())]
        return "" if set(kept) == {"…"} else " ".join(w for i, w in enumerate(kept) if w != "…" or kept[i - 1 : i] != ["…"])

    def _words_of(self, cuts: Collection[str]) -> Optional[set[str]]:
        """The words of what was cut out then. None: it has none, or the file was changed since and nobody has looked before that."""
        there: dict[str, set[str]] = self._kernel.__dict__.setdefault("_words_cut_out", {})  # in memory only
        for path in {p for at, p in self._made if at in cuts and at not in there} - self._compared:
            self._compared.add(path)
            there.update({at: words for at, text in self._kernel._cuts.passages(path).items() if at not in there and (words := _words(text))})
        return set().union(*(there[at] for at in cuts)) if all(at in there for at in cuts) else None

    def messages(self, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """These messages as they may go along. Those that change are new ones, the kept ones stay as they are."""
        out = []
        for m in messages:
            m = {**m, "content": self(m["content"])} if "content" in m else dict(m)
            if "reasoning_content" in m:
                if thought := self(m["reasoning_content"]):
                    m["reasoning_content"] = thought
                else:
                    del m["reasoning_content"]
                    if not m.get("content") and not m.get("tool_calls"):  # some servers take no message without a word
                        m["content"] = "[What you thought here is left out.]"
            if any(isinstance(t, Kept) for t in _texts_in({"tool_calls": m.get("tool_calls")})):
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": self(c["function"].get("arguments"))}} for c in m["tool_calls"]]
            out.append(m)
        return out


def calls_from(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ids of the calls from the first message on that is not what it was (`Now.messages`). What the model thought from there on may
    repeat what is left out now."""
    first = next((i for i, (a, b) in enumerate(zip(before, after)) if _texts_in(a) != _texts_in(b)), len(after))
    return [str(c["id"]) for m in after[first:] for c in m.get("tool_calls") or () if c.get("id")]


def told(files: Collection[str]) -> str:
    """For the person, in the middle of an answer."""
    return f"You cut something out of {_names(files)}. The model goes on without what it had read there."


def told_hidden(files: Collection[str]) -> str:
    return f"{_names(files)} {'is' if len(files) == 1 else 'are'} hidden from models now. The model goes on without what it had read there."


class Transcript:
    """What the tools gave during one answer of the chat, piece by piece."""

    def __init__(self) -> None:
        self._pieces: list[str] = []

    def __iadd__(self, piece: str) -> "Transcript":
        self._pieces.append(piece)
        return self

    def now(self, now: Now) -> str:
        return "".join(map(now, self._pieces))

    def thinking_leaves(self, all_of_it: bool = False) -> int:
        """There is no room for all: what the model thought before its earlier calls goes, but not the last of it. So many letters."""
        old = [p for p in self._pieces if getattr(p, "kind", "") == "thought"][:None if all_of_it else -1]
        self._pieces = [p for p in self._pieces if not any(p is o for o in old)]
        return sum(map(len, old))

    def last_thought(self) -> str:
        return next((p for p in reversed(self._pieces) if getattr(p, "kind", "") == "thought"), "")

    def last_thought_shorter(self, most: int) -> int:
        """Of what the model thought before its last call only the end stays, `most` letters. So many letters left."""
        from kvlink.studio import thoughts

        i = next((i for i in range(len(self._pieces) - 1, -1, -1) if getattr(self._pieces[i], "kind", "") == "thought"), None)
        if i is None:
            return 0
        head = f"\n\n{thoughts.BEFORE_A_CALL}\n"
        if not (end := thoughts.shorter(like(old := self._pieces[i], old.removeprefix(head)), most)):
            return 0
        self._pieces[i] = like(old, f"{head}{end}")
        return len(old) - len(self._pieces[i])

    def leave_out_first(self, letters: int, line: str) -> None:
        """So many letters from the beginning go; `line` says so."""
        while self._pieces and letters >= len(self._pieces[0]):
            letters -= len(self._pieces.pop(0))
        if self._pieces and letters > 0:
            self._pieces[0] = like(self._pieces[0], self._pieces[0][letters:])
        self._pieces.insert(0, line)

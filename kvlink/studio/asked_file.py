"""The loaded files that a question points at go along with it once more, as text beside the question.

Files that are joined as they were stored are sometimes mixed up: the model gives the value of one under the name of another. With thirty
files that hold the same setting with different values, 968 of 984 answers were right without this and 984 with it (24 tries each, December
27, 2026). The file stays joined, and its text stands behind the conversation, right before the question. So what stands in front of it is
the same for the next question, whatever file that is about. With the text in place of the stored file as many answers were right, but then
another set of files is joined, and the server reads the whole conversation again.

One place decides, for the studio and for `kvdeck chat`: `Along.choose`. It comes after `after_edit` and gets what that has left of the time.
"""
from __future__ import annotations

import functools
import re
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional, Sequence

from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name
from kvlink.studio.full_card import named_in

SETTING = "asked_file"

# None of these may begin to look at each letter of a long line and read on to its end each time: Python lets nothing else run while a pattern
# looks, and a line of 40,000 characters without a blank stopped all of KVDeck for 7 seconds. So a path begins only behind a blank, and what
# is quoted ends where another quotation begins.
_QUOTED = re.compile(r"`([^`\n]+)`|\"([^\"\n]+)\"|“([^“”\n]+)”|„([^„“\n]+)“")
_PATH = re.compile(r"(?<!\S)\S*[/\\]\S*")
_PIECE = re.compile(r"[\w.-]+")  # of a path
_WORD = re.compile(r"\w+(?:[-.:]\w+)*")
# An underscore, a digit or a capital inside. Any long word was too much: of 41 ordinary questions about 5 and 30 files of two projects,
# 15 to 23 had a word like "should" or "without" that stands in one or two of the files, and none or one had a word of this kind.
_LIKE_CODE = re.compile(r"_|\d|[a-z][A-Z]|\(\)")
# "5 ideas", "in 150 words", "error 404", "1.5 pages": in an ordinary question that is a count and not a value. Under four digits, because with
# three as a value "in 150 words" and "404" pointed at 4 of 30 files each; ports, years and the like have four.
_COUNT = re.compile(r"\d(?:[-.:]?\d){0,2}")
# So many words are looked up one by one; for more it is quicker to take the files apart first (measured at 100 files of 20,000 characters).
_FEW = 60


class File(NamedTuple):
    id: str  # the brick it is stored in; a group of small files is one brick
    name: str
    text: str  # with its heading, as it stands in the message


def _like_code(word: str) -> bool:
    return bool(_LIKE_CODE.search(word)) and not _COUNT.fullmatch(word)


def words_of(question: str, names: Collection[str] = ()) -> list[str]:
    """The names and values in a question, without those that only belong to a path or to one of the file `names`.

    What stands in backticks is meant word for word. Double quotes stand around ordinary words too ("yes" or "no"), so there a single word
    has to look like code, as it has to without them."""
    ends = {n.lower() for f in names for n in (f, f.rsplit("/", 1)[-1])}
    quoted = [
        w.removesuffix("()") for m in _QUOTED.finditer(question)
        if (w := next(filter(None, m.groups())).strip()) and (m[1] or _like_code(w) or re.search(r"\s", w))
    ]
    others: list[str] = []
    for m in _WORD.finditer(_PATH.sub(" ", _QUOTED.sub(" ", question))):
        if m.group().lower() not in ends:
            others += dict.fromkeys([m.group(), *re.split(r"[.:]", m.group())])  # `client.retry_limit` may stand in no file, and `retry_limit` in one
    return list(dict.fromkeys([
        *(w for w in quoted if w and w.lower().removeprefix("./") not in ends), *filter(_like_code, others),
    ]))


def _having(words: Sequence[str], files: Sequence[File]) -> dict[str, list[File]]:
    """word -> the files in which it stands as a whole word."""
    out: dict[str, list[File]] = {w: [] for w in words}
    many = len(words) > _FEW
    parts = {w: set(re.findall(r"\w+", w)) if many else set() for w in words}
    for f in files:
        there = set(re.findall(r"\w+", f.text)) if many else set()
        for w in words:
            if parts[w] <= there and (parts[w] == {w} or w in f.text and re.search(rf"(?<!\w){re.escape(w)}(?!\w)", f.text)):
                out[w].append(f)
    return out


def named(question: str, loaded: Collection[str], there: Collection[str] = ()) -> list[str]:
    """The files that a question names, among those that are loaded, in whatever way, and those that are only `there` in the project.

    A file without an ending can have the name of a word ("run", "test"). If it is not loaded, only one written with its capitals is meant."""
    low = question.lower()
    pieces = {p.rstrip(".") for p in _PIECE.findall(low)}  # a project can have ten thousands of files: to look for each in a long text took a second
    others = []
    for f in there:
        end = f.rsplit("/", 1)[-1]
        if (small := end.lower()) in pieces or not _PIECE.fullmatch(small) and small in low:
            if f not in loaded and ("." in end or end != small and end in question):
                others.append(f)
    return named_in(question, {*loaded, *others})


def pointed_at(
    question: str, files: Sequence[File], fits: Callable[[Sequence[File]], bool], known: Callable[[], Collection[str]] = tuple,
) -> list[File]:
    """The files that go along: those that the question names, then those with a name or value of the question, while it `fits`.

    Named files go all together or not at all, and if they do not fit nothing goes: beside the question would stand a file that was not asked
    for. The same for all files that have a word. A word that more than half of the files have does not say which one is meant.
    `known`: every file that the question names and the asker may see, also one that is not among `files` because it goes as text already or
    is not loaded. If there is such a one, no file goes for a word: it would stand beside the question in place of the one that is named.
    """
    if len(files) < 2 or not question:
        return []  # there is no other one to mix it up with
    here = {f.name for f in files}
    names = set(named_in(question, here))
    go = [f for f in files if f.name in names]
    if go and not fits(go):
        return []
    having = sorted((h for h in _having(words_of(question, names), files).values() if h and 2 * len(h) <= len(files)), key=len)
    if having and not here.issuperset(known()):
        return go
    for has in having:
        more = [f for f in has if f not in go]
        if more and fits([*go, *more]):
            go += more
    return [f for f in files if f in go]


class Along:
    """One question, or one opening message of the coding agent: which files go along with it, and what their text has cost so far.

    Holds no text of a file. A step pays only when the server has to read the text again, as in `after_edit.Asker`.
    """

    def __init__(self, question: str = "", most_chars: Optional[int] = None, stays: bool = False) -> None:
        self.question = question
        self.stays = stays  # the message with the text stays in front while the files change, as that of the coding agent does
        self.most_chars = most_chars  # so much text the caller can take, None: as much as there is
        self.now: frozenset[tuple[str, str]] = frozenset()  # (brick, file) of what goes along with the request that is being made
        self.stands = False  # the message with their text is written: these and no others, as long as it stands
        self.spent = 0.0
        self._last: Any = None
        self._had = self.now
        self.info: dict[str, Any] = {}
        self.left_out = False  # the server had no room for a request with their text: none goes along with this question any more
        self._sent = False  # the message that was put together last has their text
        self._went: dict[str, Any] = {}  # `info` of the last request with their text that the server has let in
        self._known: Optional[Collection[str]] = None  # the files that the question names, looked up once

    def choose(
        self, files: Sequence[File], joined: Any, speed: float, seconds: float, room: Callable[[], float], chars: int = 0,
        known: Callable[[str], Collection[str]] = lambda question: (),
    ) -> None:
        """`joined`: what the server has in front of the message. `speed`: tokens a second, 0 when not known. `seconds`: what is left for all
        steps of this question. `room`: tokens of text that the card still takes, `chars`: characters that go along as text already.
        `known`: the files that a question names, as far as the asker may see them, whether they are among `files` or not."""
        self.now, self._sent = frozenset(), False
        if self.left_out:
            return

        def names() -> Collection[str]:
            if self._known is None:
                self._known = known(self.question)
            return self._known

        made_of = lambda some: (joined, frozenset((f.id, f.name, hash(f.text)) for f in some))  # noqa: E731
        go = [f for f in files if (f.id, f.name) in self._had]
        if not go or made_of(go) != self._last:
            free, size = functools.cache(room), functools.cache(lambda f: estimate_tokens(f.text))  # the server is asked once, a file counted once
            tokens = lambda some: sum(map(size, some))  # noqa: E731
            fits = lambda some: (  # noqa: E731
                speed > 0 and self.spent + tokens(some) / speed <= seconds and tokens(some) <= free()
                and (self.most_chars is None or chars + sum(len(f.text) for f in some) <= self.most_chars)
            )
            go = pointed_at(self.question, files, fits, names)
            if not go:
                self.info = self._went  # what was chosen for a request that did not leave is not in the receipt
                return
            took = tokens(go) / speed
            self.spent, self._last = self.spent + took, made_of(go)
            self.info = {"files": sorted({f.name for f in go}), "tokens": tokens(go), "seconds": round(took, 2)}
        self.now = self._had = frozenset((f.id, f.name) for f in go)

    def section(self, files: Iterable[File]) -> str:
        """What stands right before the question. `files`: the loaded files as the asker may see them now."""
        said = section([f for f in files if (f.id, f.name) in self.now], self.stays) if self.now else ""
        self._sent = bool(said)
        return said

    def went(self) -> None:
        """The server has let the request in."""
        if self._sent:
            self._went = self.info

    def refused(self) -> bool:
        """The server had no room for the request. True: it had this text, which is only an extra. It stays out from now on, and the request
        goes once more without it before any file leaves the card."""
        if not self._sent:
            return False
        self.left_out, self._sent, self.now, self._had, self.info = True, False, frozenset(), frozenset(), self._went
        return True

    def receipt(self) -> dict[str, Any]:
        return {SETTING: self.info} if self.info else {}


def section(files: Sequence[File], stays: bool = False) -> str:
    """The model has these files twice, and is told so: the list of loaded files in front of the conversation stays as it is and stays true.

    `stays`: files can change while the message with this text stands. Then it says from when the text is, and where the changes are."""
    if not files:
        return ""
    one = len(files) == 1
    when = ", as it was when this message was written," if stays else ","
    later = f" What you or others have changed in {'it' if one else 'them'} since then comes further below." if stays else ""
    said = (
        f"{'This loaded file is' if one else 'These loaded files are'} named in the request, or a name or value from it stands in {'it' if one else 'them'}. "
        f"You have {'it' if one else 'them'} in front of you already. Here is the same text once more{when} so that no other file is taken for {'it' if one else 'one of them'}.{later} "
        "The other loaded files are still there, as the list above says."
    )
    return f"### THE TEXT THAT THE REQUEST IS ABOUT\n{said}\n\n" + "\n\n".join(f.text.strip() for f in files) + "\n\n"


def files_of(bricks: Iterable[Mapping[str, Any]], text_of: Callable[[Mapping[str, Any]], str]) -> list[File]:
    """The files in these bricks. `text_of`: a brick with its heading, as it goes along as text."""
    out = []
    for b in bricks:
        if b.get("kind") == "crate":
            out += [File(str(b["id"]), str(m), f"### FILE: {shown_name(m)}\n{t}") for m, t in (b.get("member_contents") or {}).items()]
        elif b.get("file") and b.get("tier") not in ("T0", "W0") and b.get("kind") != "tool_output":
            out.append(File(str(b["id"]), str(b["file"]), text_of(b)))
    return out


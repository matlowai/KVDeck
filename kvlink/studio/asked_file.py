"""The loaded files that a question points at go along with it once more, as text beside the question.

Files that are joined as they were stored are sometimes mixed up: the model gives the value of one under the name of another. With thirty
files that hold the same setting with different values, 968 of 984 answers were right without this and 984 with it (24 tries each, December
27, 2026). The file stays joined, and its text stands behind the conversation, right before the question. So what stands in front of it is
the same for the next question, whatever file that is about. With the text in place of the stored file as many answers were right, but then
another set of files is joined, and the server reads the whole conversation again.

A file can be meant without being named (`meant`). "In that same file" brings nothing: that the question points at no file holds for "and in the
other one?" and "how many files are there?" too, and there the file of the question before would be the wrong one.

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
# A question of so many different words at most can mean a file by the words of its path. In a longer text such words stand together by accident.
# Tried with titles and texts of real issues and with subjects of commits, each with 30 files of its project of which none was the right one: a
# file came for 17 of 3,029 up to this length, for 42 of 834 with up to twice as many words, and for 109 of 929 longer ones.
_MOST_WORDS = 20
# Letters of the Latin alphabet, or of another one. Chinese and Japanese stand without a blank beside a name in Latin letters.
_NAME = re.compile(r"(?<![\w.-])[\w-]+(?:\.[\w-]+)+")  # words with a dot between them: worker.toml, worker.test.ts
_RUN = re.compile(r"[0-9a-z_\u00c0-\u024f\u1e00-\u1eff]+|[^\W0-9a-z_\u00c0-\u024f\u1e00-\u1eff]+")
_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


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


def _says(word: str) -> bool:
    """Two letters are "or", "de" or "in" in one language or another. They have to be there if the file has them in its name, and count for nothing."""
    return len(word) > 2 or not word.isascii()


def _cut(name: str) -> list[str]:
    return [w for w in re.split(r"[\W_]+", _HUMP.sub(" ", name).lower()) if w]


def _own_words(path: str) -> set[str]:
    """Of the file's name without its ending."""
    name = path.rpartition("/")[2]
    return set(_cut(name.rpartition(".")[0] or name))


def _folder_words(path: str) -> set[str]:
    return set(filter(_says, _cut(path.rpartition("/")[0])))


def _plain_words(question: str) -> set[str]:
    """Those that can be words of a path. None for a long text, and none out of a path or a name like worker.toml: that names a file, if perhaps not a loaded one."""
    words, text = set(), _PATH.sub(" ", question).lower()
    for m in _RUN.finditer(text):
        words.add(m.group().strip("_"))
        if len(words) > _MOST_WORDS:
            return set()
    return {m.group().strip("_") for m in _RUN.finditer(_NAME.sub(" ", text))}  # counted first: names make a text longer too


def fitting(question: str, paths: Iterable[str]) -> dict[str, int]:
    """The files that the words of a question fit: all of the file's own name and at least one of its folders. With how many words in all."""
    words, out = _plain_words(question), {}
    for path in paths if words else ():
        own = _own_words(path)
        if own <= words and any(map(_says, own)) and (there := (_folder_words(path) - own) & words):
            out[path] = sum(map(_says, own)) + len(there)
    return out


def _nearly(words: Collection[str], path: str) -> int:
    """As `fitting`, but one word may go on behind the other, and a folder is not needed: "the tests of the parser" can mean test_parser.py. Good
    enough to say that another file is perhaps not the one."""
    alike = lambda w, x: w == x or _says(w) and _says(x) and (x.startswith(w) or w.startswith(x))  # noqa: E731
    there = lambda some: {w for w in some if any(alike(w, x) for x in words)}  # noqa: E731
    own = _own_words(path)
    return sum(map(_says, own | there(_folder_words(path)))) if own and own == there(own) else 0


def meant(question: str, here: Collection[str], known: Callable[[], Collection[str]] = tuple, others: Callable[[], Collection[str]] = tuple) -> str:
    """The one file that a question means without naming it: "the staging settings of the worker" is deploy/staging/worker.py. "" if there is none.

    Only if no other file fits as well, and if the question names no file. The name alone is not enough: "Write a poem about the sea" is not
    about about.md. `known`: as in `pointed_at`. `others`: what `around` finds, as far as the asker may see it.
    """
    fit = {} if named_in(question, here) else fitting(question, here)
    if not fit:
        return ""
    best, words = max(fit, key=fit.__getitem__), _plain_words(question)
    if any(f != best and _nearly(words, f) >= fit[best] for f in here) or known():
        return ""
    there, own = [f for f in others() if f != best], _own_words(best)
    if any(own < _own_words(f) and _nearly(words, f) >= fit[best] for f in there):  # "the tests of the parser", and test_parser.py is not loaded
        return ""
    return "" if any(n >= fit[best] for n in fitting(question, there).values()) else best


def around(question: str, loaded: Collection[str], there: Iterable[str]) -> list[str]:
    """What `meant` has to know of all files: those that the words fit, and those whose name has all words of the name of such a loaded one and
    more. Near fits of the whole project would be too many: they stop a quarter of the right ones."""
    every = {*loaded, *there}
    fit, words, names = fitting(question, every), _plain_words(question), [_own_words(f) for f in fitting(question, loaded)]
    return [*fit, *(f for f in every if f not in fit and any(n < _own_words(f) for n in names) and _nearly(words, f))]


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
    question: str, files: Sequence[File], fits: Callable[[Sequence[File]], bool], known: Callable[[], Collection[str]] = tuple, means: str = "",
) -> list[File]:
    """The files that go along: those that the question names, or the one that it `means` (see `meant`), then those with a name or value of the
    question, while it `fits`.

    Named files go all together or not at all, and if they do not fit nothing goes: beside the question would stand a file that was not asked
    for. The same for all files that have a word. A word that more than half of the files have does not say which one is meant.
    `known`: every file that the question names and the asker may see, also one that is not among `files` because it goes as text already or
    is not loaded. If there is such a one, no file goes for a word: it would stand beside the question in place of the one that is named.
    """
    if len(files) < 2 or not question:
        return []  # there is no other one to mix it up with
    here = {f.name for f in files}
    names = set(named_in(question, here)) or {means} - {""}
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
        self._known: Optional[list[list[str]]] = None  # the files that the question names and those that its words fit, looked up once
        self.meant = ""  # the file among those that go along that the question does not name, but means

    def choose(
        self, files: Sequence[File], joined: Any, speed: float, seconds: float, room: Callable[[], float], chars: int = 0,
        known: Callable[[Callable[[Collection[str], Collection[str]], Iterable[str]]], Collection[str]] = lambda rule: (),
    ) -> None:
        """`joined`: what the server has in front of the message. `speed`: tokens a second, 0 when not known. `seconds`: what is left for all
        steps of this question. `room`: tokens of text that the card still takes, `chars`: characters that go along as text already.
        `known`: what a rule finds among the names of all loaded files and those that are only in the project, as far as the asker may see it."""
        self.now, self._sent = frozenset(), False
        if self.left_out:
            return

        def look(which: int) -> Collection[str]:
            if self._known is None:
                found: list[Collection[str]] = [(), ()]

                def rule(loaded: Collection[str], there: Collection[str]) -> set[str]:
                    found[:] = named(self.question, loaded, there), around(self.question, loaded, there)
                    return set().union(*found)

                seen = set(known(rule))
                self._known = [[f for f in some if f in seen] for some in found]
            return self._known[which]

        names, others = lambda: look(0), lambda: look(1)  # noqa: E731

        made_of = lambda some: (joined, frozenset((f.id, f.name, hash(f.text)) for f in some))  # noqa: E731
        go = [f for f in files if (f.id, f.name) in self._had]
        if not go or made_of(go) != self._last:
            free, size = functools.cache(room), functools.cache(lambda f: estimate_tokens(f.text))  # the server is asked once, a file counted once
            tokens = lambda some: sum(map(size, some))  # noqa: E731
            fits = lambda some: (  # noqa: E731
                speed > 0 and self.spent + tokens(some) / speed <= seconds and tokens(some) <= free()
                and (self.most_chars is None or chars + sum(len(f.text) for f in some) <= self.most_chars)
            )
            means = meant(self.question, {f.name for f in files}, names, others) if len(files) > 1 else ""
            go = pointed_at(self.question, files, fits, names, means)
            if not go:
                self.info = self._went  # what was chosen for a request that did not leave is not in the receipt
                return
            self.meant, took = means, tokens(go) / speed
            self.spent, self._last = self.spent + took, made_of(go)
            self.info = {"files": sorted({f.name for f in go}), "tokens": tokens(go), "seconds": round(took, 2)}
        self.now = self._had = frozenset((f.id, f.name) for f in go)

    def section(self, files: Iterable[File]) -> str:
        """What stands right before the question. `files`: the loaded files as the asker may see them now."""
        said = section([f for f in files if (f.id, f.name) in self.now], self.stays, self.meant) if self.now else ""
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


def section(files: Sequence[File], stays: bool = False, meant: str = "") -> str:
    """The model has these files twice, and is told so: the list of loaded files in front of the conversation stays as it is and stays true.

    `stays`: files can change while the message with this text stands. Then it says from when the text is, and where the changes are.
    `meant`: the one that the question does not name. What is said of it has to be true too."""
    if not files:
        return ""
    one = len(files) == 1
    when = ", as it was when this message was written," if stays else ","
    later = f" What you or others have changed in {'it' if one else 'them'} since then comes further below." if stays else ""
    why = f"{'This loaded file is' if one else 'These loaded files are'} named in the request, or a name or value from it stands in {'it' if one else 'them'}."
    if meant in {f.name for f in files}:
        why = "The request does not name this loaded file, but all words of its name and a word of its folders stand in it." if one else (
            f"All words of the name of {shown_name(meant)} and a word of its folders stand in the request, and a name or value from it stands in the other loaded files here."
        )
    said = (
        f"{why} "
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


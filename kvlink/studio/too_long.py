"""A server refuses a question because it is longer than its model takes: what it says about that, which files stay out of this
question, and what the person reads.

Only for servers that get the files as text. Every number comes from the refusal itself; how many letters a token has, too.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional, Sequence

from kvlink.shown_name import shown_name

# The words of SGLang, vLLM, llama.cpp, LM Studio and OpenAI. For any other the numbers themselves say which is which (`_by_our_count`).
_WINDOW = [re.compile(p, re.IGNORECASE) for p in (
    r"maximum context length (?:is|of) (\d+)", r"context length \((\d+) tokens\)", r"context size \((\d+) tokens\)",
    r"context length of only (\d+)", r"maximum allowed length \((\d+) tokens\)", r'"n_ctx"\s*:\s*(\d+)',
)]
_ASKED = [re.compile(p, re.IGNORECASE) for p in (
    r"(\d+) tokens from the input messages", r"(\d+) input tokens", r"\((\d+) in the messages", r"input length \((\d+) tokens\)",
    r"the input \((\d+) tokens\)", r"request \((\d+) tokens\)", r"messages resulted in (\d+)", r"keep the first (\d+) tokens", r'"n_prompt_tokens"\s*:\s*(\d+)',
)]
_ABOUT_LENGTH = re.compile(r"context[ _](?:length|size|window)|longer than the model|exceed_context|maximum allowed length", re.IGNORECASE)
_PERHAPS = re.compile(r"too long|too many tokens|exceed|longer than|greater than|at most|maximum|limit", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?![\w.]*\d)|(?<![\w.,])\d{3,}(?![\w]|[.,]\d)")


_LIMIT_BEFORE = re.compile(r"(?:max\w*|limit|at most|allowed|only|up to)\W+(?:\w+\W+){0,2}$", re.IGNORECASE)
_LIMIT_BEHIND = re.compile(r"^\W*(?:tokens?\W+)?(?:max|limit|allowed)", re.IGNORECASE)


class Said(NamedTuple):
    window: Optional[int]  # tokens that the server takes in all, answer included
    asked: Optional[int]  # tokens of the question with everything that goes along
    sure: bool = True  # the refusal is about length for certain


def _far(a: int, b: int) -> float:
    return abs(math.log(a / b)) if a > 0 and b > 0 else math.inf


def _by_our_count(body: str, count: int, answer: int, listed: Optional[int]) -> tuple[Optional[int], Optional[int]]:
    """Which of the numbers is the question, and which the length of the model. `count`: the tokens of the question as KVDeck counts them, four
    letters to a token; `answer`: what was asked for the answer; `listed`: the length in the server's list. Of all pairs that explain why
    it refused, the one nearest to `count` and `listed`. The question may stand there alone or with the answer added.
    """
    found = {int(m.group().replace(",", "")): m for m in _NUMBER.finditer(body)}
    numbers = [n for n in found if n != answer]
    limits = {n for n in numbers if _LIMIT_BEFORE.search(body[: found[n].start()]) or _LIMIT_BEHIND.search(body[found[n].end():])}
    pairs = []
    for shown in numbers:
        for more in (0, answer):
            asked = shown - more
            if (off := _far(asked, count)) > math.log(2):
                continue
            for window in numbers:
                if window != shown and asked != window < asked + answer:
                    pairs.append((off + (_far(window, listed) if listed else 0.0) + (0.1 if more else 0.0) + 0.2 * (shown in limits) + 0.2 * (window not in limits), window, asked))
    return min(pairs)[1:] if pairs else (None, None)


def read(status: int, body: str, count: int = 0, answer: int = 0, listed: Optional[int] = None) -> Optional[Said]:
    """What a refusal says about length. None: it is about something else. For `count`, `answer` and `listed` see `_by_our_count`."""
    if status not in (400, 413, 422):
        return None
    window, asked = (next((int(m.group(1)) for p in of if (m := p.search(body))), None) for of in (_WINDOW, _ASKED))
    if _ABOUT_LENGTH.search(body):
        if window is None or asked is None:
            by_count = _by_our_count(body, count, answer, listed)
            window, asked = window or by_count[0], asked or by_count[1]
        return Said(window, asked)
    if "token" not in body.lower() or not _PERHAPS.search(body):
        return None
    window, asked = _by_our_count(body, count, answer, listed)
    return Said(window, asked, sure=window is not None and asked is not None)


class TooLongError(ValueError):
    """The question does not fit into the model beside its answer. The words are for the person."""

    def __init__(self, said: Said, answer: int, letters: int, count: int = 0) -> None:
        """`letters`: of the question with all that goes along. `count`: its tokens as KVDeck counts them, if the server named no number."""
        self.window, self.asked, self.answer, self.letters = said.window, said.asked, int(answer), max(1, int(letters))
        self.count = int(count)
        self.server_said = ""  # word for word
        super().__init__(self.words())

    @property
    def over(self) -> Optional[int]:
        """Tokens that have to go. None: nobody knows, because the server named no number and by KVDeck's own count it would fit."""
        asked = self.asked or self.count
        over = 0 if self.window is None or not asked else asked + self.answer - self.window
        return max(1, over) if self.asked and self.window else over if over > 0 else None

    def tokens(self, letters: int) -> int:
        return round(letters * (self.asked or self.count) / self.letters)

    def room(self) -> str:
        if self.window is None:
            return "Its server does not say how much it takes."
        free = f", and {self.answer:,} of them stay free for its answer" if self.answer > 1 else ""
        return f"It takes {self.window:,} tokens in all{free}."

    def words(self, parts: Optional[Mapping[str, int]] = None, without: int = 0) -> str:
        """`parts`: what fills the question, name -> letters. `without`: so many loaded files were left out already."""
        said = f"This question is too long for the model{', even without the loaded files' if without else ''}. {self.room()}"
        if self.asked:
            said += f" The question with all that goes along has {self.asked:,}."
        parts = {name: n for name, n in (parts or {}).items() if n > 0}
        if not parts:
            return said
        if self.asked:
            said += f" Of these: {', '.join(f'{name} about {self.tokens(n):,}' for name, n in sorted(parts.items(), key=lambda p: -p[1]))}."
        return f"{said} {WAY_OUT[max(parts, key=parts.__getitem__)]}"


TALK, QUESTION, FOUND, OWN = "the conversation so far", "your question", "what was read and found for this answer", "KVDeck's own instructions and lists"
WAY_OUT = {
    TALK: "Start a new conversation: it begins empty, and the loaded files stay loaded.",
    QUESTION: "Ask it in a shorter form. A long text can be saved as a file in the project, and then you ask about parts of it.",
    FOUND: "Ask for less at once, or name the files or the part that you mean.",
    OWN: "This model has too little room for any question here. Choose another model, or start its server with a larger window (context length).",
}


MOST_BLIND = 4  # so often a server that names no numbers is asked again; the last time without any file


class LeftOut:
    """What stays out of one question, because the server takes no more. It stays loaded, and the next question begins with everything."""

    def __init__(self, order: Callable[[Sequence[Mapping[str, Any]]], list[Mapping[str, Any]]]) -> None:
        self._order = order  # bricks in the order in which they leave
        self.bricks: dict[str, Mapping[str, Any]] = {}
        self.times = self._blind = 0
        self._why: Optional[TooLongError] = None
        self._told: tuple[str, ...] = ()
        self._large: set[str] = set()  # files that do not fit even alone

    def leave(self, exc: TooLongError, bricks: Sequence[Mapping[str, Any]], letters: Callable[[Mapping[str, Any]], int]) -> bool:
        """Leaves out as many as are too many. False: nothing is there that could leave."""
        may_go = [b for b in self._order(bricks) if str(b["id"]) not in self.bricks]
        if not may_go:
            return False
        self.times, self._why = self.times + 1, exc
        blind = exc.asked is None
        self._blind += blind
        if blind and self._blind >= MOST_BLIND:
            go = list(may_go)
        elif exc.over is None or blind and self._blind > 1:  # it says no, but not by how much: half of them, then half of the rest
            go = may_go[: -(-len(may_go) // 2)]
        else:
            go, freed = [], 0
            for b in may_go:
                if freed >= exc.over:
                    break
                go.append(b)
                freed += exc.tokens(letters(b))
            for b in reversed(go[:-1]):  # one that matters more may stay after all, if a large one has made the room
                if freed - (size := exc.tokens(letters(b))) >= exc.over:
                    go.remove(b)
                    freed -= size
        self.bricks.update((str(b["id"]), b) for b in go)
        if exc.window:
            self._large |= {f for b in go if exc.tokens(letters(b)) > exc.window - exc.answer for f in files_of(b)}
        return True

    def go_on_from(self, before: "LeftOut") -> None:
        """The same files stay out as in the last question of this conversation: the server still has the others and need not read them again."""
        self.bricks, self._why, self._told, self._large = dict(before.bricks), before._why, before._told, set(before._large)

    def read_again(self, files: Collection[str]) -> None:
        """The model has asked for these: they go along with its next step."""
        for i in [i for i, b in self.bricks.items() if set(files_of(b)) & set(files)]:
            del self.bricks[i]

    def files(self) -> list[str]:
        return sorted({f for b in self.bricks.values() for f in files_of(b)})

    def without(self, loaded: Collection[str], read: Collection[str] = ()) -> dict[str, Any]:
        """For the receipt of the answer, in the form of `full_card.without`."""
        files = [f for f in self.files() if f not in read]
        return {"files": files, "of": len(set(loaded)), "text": f"Without {len(files)} of {len(set(loaded))} loaded files", "why": "length"} if files else {}

    def line(self, loaded: Collection[str]) -> str:
        """For the person, once for each list of files."""
        files = self.files()
        if not files or tuple(files) == self._told or self._why is None:
            return ""
        self._told = tuple(files)
        n, large = len(files), sorted(set(files) & self._large)
        said = (
            f"The model has no room for all loaded files in this question. {self._why.room()} This answer is made without {n} of {len(set(loaded))}: "
            f"{', '.join(map(shown_name, files if n < 5 else files[:3]))}{f' and {n - 3} more' if n > 4 else ''}. {'It stays' if n == 1 else 'They stay'} loaded."
        )
        if large:
            said += f" {', '.join(map(shown_name, large))} {'is' if len(large) == 1 else 'are, each alone,'} longer than the model takes; ask about a part."
        return said + (" To have one of the others in front of the model, name it in your question." if large else " To have one in front of the model, name it in your question.") * (n > len(large))


def files_of(brick: Mapping[str, Any]) -> list[str]:
    """The files whose text this is. For what a tool has read, the files behind it are not named: they may be there themselves."""
    if brick.get("kind") == "tool_output":
        return []
    return [str(f) for f in brick.get("members") or [brick.get("file") or brick.get("source_file")] if f]


def in_order(
    bricks: Iterable[Mapping[str, Any]], named: Collection[str], read: Collection[str], hits: Mapping[str, int], used: Mapping[str, int], this_answer: str = "",
) -> list[Mapping[str, Any]]:
    """What matters least for the question comes first: results of tools from earlier answers, then files that a search for the question
    does not find, then those it finds, the best last; files that this answer has read; files that the question names; pinned ones.

    `hits`: file -> place in the search, 0 is the best. `used`: brick -> the higher, the later it was used. `this_answer`: its conversation."""

    def place(b: Mapping[str, Any]) -> tuple[Any, ...]:
        files, best = set(files_of(b)), len(hits)
        best = min((hits[f] for f in files if f in hits), default=best)
        old = b.get("kind") == "tool_output" and int(b.get("age_turns") or 0) > 0
        rank = 0 if old else 4 if b.get("pinned") or b.get("tier") == "T2" else 3 if files & set(named) else 2 if files & set(read) or b.get("kind") == "tool_output" else 1
        return rank, -best, not b.get("fetched"), used.get(str(b["id"]), 0)

    return sorted((b for b in bricks if b.get("tier") not in ("T0", "W0")), key=place)

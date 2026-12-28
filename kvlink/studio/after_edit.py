"""What goes along with a question that comes right after an edit, before the quiet time has compiled the files behind it again.

A file is compiled behind the text of other files (`brick_fronts`). When a line in one of those is changed, the stored files behind it
still remember the old one. In 384 lists of who holds the old line and who the new one, asked right after a commit in decks of 10,000
tokens, 332 were right with the files as they were stored, 370 with the due ones as plain text and 366 with a note in front of the
edited file (full text: 362). The renewal in the quiet time ends all this.

As built, on 18 other sets of real commits in decks of 10,000 and 120,000 tokens, "text" had 429 of 440 such lists right and "off"
351, and of the lines to copy 274 and 275 of 284.

In large decks the due files are usually too many for that. Asked in the middle of a rename, 20 sets of real commits in 12 projects at
120,000 tokens, "text" then had 122 of 160 such lists right, "some" 144 and everything as plain text 145. So "some" is the default since
December 26, 2026.

The setting `after_edit`: "some" (the due files go as text while that is quick, and above that only those that still have a removed
line, see `which`), "text" (all of them or none), "note" (the same as "text", and above that a note), "off".
"""
from __future__ import annotations

import math
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name

SETTING = "after_edit"
# So long may the text of due files make one answer wait, all its steps together. One second is about where a person who waits loses
# the thread (Miller 1968, Nielsen 1993). It is a choice, not a measurement: with it the first word came after 0.8 instead of 0.4 s
# in decks of 10,000 tokens, and a deck of 120,000 would take 5 s. It is reckoned with the speed of the whole server: with eight
# questions at once the first word came about 2.5 s later, and 4.4 s with 13,568 tokens of text. Sharing the second among all
# questions was tried on December 26 and left out: only 3 of 24 got the text, and right answers come before the first word.
MOST_SECONDS = 1.0

# The model reads this in front of the text when only some of the due files go as text ("some")
SOME_LINE = "This is the present text of some of the loaded files. The other loaded files stand in front of this message, as they were stored."

Due = frozenset[tuple[str, str]]  # the bricks behind an old line, each with the hash of its text


class Asker:
    """One answer, or one opening message of the coding agent: what the text of due files has cost it so far.

    A step pays only when the server has to read the text again, that is when the joined files or the due ones have changed. An agent
    that edits in every step would pay with every step; after MOST_SECONDS in all, the files go as they are stored.
    """

    def __init__(self, most_chars: Optional[int] = None, along: Any = None) -> None:
        self.most_chars = most_chars  # so much text the caller can take, None: as much as there is
        self.along = along  # `asked_file.Along`: the files that the question points at. What is decided here does not depend on it
        self.fixed: Optional[frozenset[str]] = None  # the message with their text is written: these and no others, as long as it stands
        self.spent = 0.0
        self.last: Any = None  # what the last request with such text was made of
        self.infos: list[dict[str, Any]] = []
        self.some = False  # the last request took only some of the due files as text

    def takes(self, seconds: float, same: bool) -> bool:
        return same or self.spent + seconds <= MOST_SECONDS

    def pays(self, seconds: float, made_of: Any) -> None:
        if made_of != self.last:
            self.spent += seconds
            self.last = made_of

    def tell(self, info: Mapping[str, Any]) -> bool:
        """Keep what was done, for the person. True when it is something new."""
        known = [(i["how"], i["changed"]) for i in self.infos]
        if (info["how"], info["changed"]) in known:
            return False
        self.infos.append(dict(info))
        return True

    def receipt(self) -> dict[str, Any]:
        return {SETTING: {"note": " ".join(map(words, self.infos)), "steps": self.infos, "seconds": round(self.spent, 2)}} if self.infos else {}


def which(how: str, due: Sequence[str], fits: Callable[[Sequence[str]], bool], holding: Callable[[], Collection[str]]) -> list[str]:
    """The due files that go along as text with this question. The rule of the studio and of `kvdeck chat`.

    All of them if they fit. If not, with the setting "some": those that still have a line that a file in front of them has lost
    (`FrontStore.holding_lost_lines`), if these fit together. In large projects they are few. Else none, and everything goes as it is
    stored. On a card that is nearly full their text can be what makes the server turn a question away: with eight projects of 120,000
    tokens at once it did so for 4 of 16 questions, and for none without it. KVDeck asks again by itself.
    """
    if fits(due):
        return list(due)
    if how != "some":
        return []
    hold = holding()
    some = [i for i in due if i in hold]
    return some if some and fits(some) else []


def most_text(how: str, speed: float) -> float:
    """So many tokens of due files go along with a question. None with the setting on "off", or while nobody knows how fast the server reads."""
    return MOST_SECONDS * speed if how != "off" else 0.0


def renew_first(due: Sequence[str], tokens: Mapping[str, int], most: float, hold: Collection[str] = ()) -> list[str]:
    """The due files that the quiet time renews before all others: the fewest after which the rest can go along as text. The rule of the
    studio and of `kvdeck chat`. Empty when they all go already.

    They go all or none. Above the limit every question uses them as they are stored, old lines included, while files that wait for lost
    wording go as text anyway and cost only seconds. So the shortest way below the limit leaves the fewest wrong answers.
    `hold`: those that have a lost line themselves, as when one change runs through several files. All that we asked was about such files,
    so the harm is known for them, and they are few. They come before the rest: otherwise they would wait several times as long.
    `due` is in the order of the deck, and both parts of the answer are too: then a front goes on where the last one ended. The largest
    file first would mean reading nearly three times as much. Reckoned on real commits in decks of 60,000 and 120,000 tokens, December 26, 2026.
    """
    left = sum(tokens[i] for i in due)
    if left <= most:
        return []
    first = [i for i in due if i in hold]
    left -= sum(tokens[i] for i in first)
    more = set()
    for i in sorted((i for i in due if i not in hold), key=lambda i: -tokens[i]):
        if left <= most:
            break
        left -= tokens[i]
        more.add(i)
    return first + [i for i in due if i in more]


def _names(files: Collection[str]) -> str:
    """Several small files can be stored as one group, whose own name (`crate_...`) says nothing to a person."""
    few = [shown_name(f) for f in sorted(files) if not str(f).startswith("crate_")]
    groups = len(files) - len(few)
    more = [f"{len(few) - 3} more"] if len(few) > 3 else []
    more += [f"files in {groups} groups" if groups > 1 else "files in a group"] if groups else []
    named = ", ".join(few[:3])
    said = " and ".join([p for p in (named, *more) if p])
    return said if named else said.capitalize()


def about(seconds: Optional[float]) -> str:
    return "" if seconds is None or math.isinf(seconds) else f"{seconds:.1f} seconds" if seconds < 10 else f"{seconds:.0f} seconds"


def words(info: Mapping[str, Any]) -> str:
    """For the person: what went along, and why."""
    n, changed = int(info["files"]), list(info["changed"])
    files, were = (f"{n} loaded files", "were") if n != 1 else ("1 loaded file", "was")
    them, they, have = ("them", "they", "have") if n != 1 else ("it", "it", "has")
    first = f"{_names(changed) or 'A loaded file'} {'have' if len(changed) > 1 else 'has'} changed, and {files} {were} stored before that."
    later = "KVDeck stores " + them + " again when nothing else happens."
    if info["how"] == "text":
        return f"{first} So {they} went along as plain text this time, about {int(info['tokens']):,} tokens. {later}"
    long = f"As plain text {they} would have taken about {about(info['seconds'])}. " if about(info["seconds"]) and info["seconds"] > MOST_SECONDS else ""
    if info["how"] == "some":
        k = int(info["as_text"])
        went = f"the {k} of them that still have a removed line" if k != 1 else "the one of them that still has a removed line"
        return (
            f"{first} {long}So only {went} went along as plain text this time, about {int(info['tokens']):,} tokens, and the others as stored. "
            f"About those the answer may mix up old and new lines. {later}"
        )
    if info["how"] == "note":
        return f"{first} {long}So a few lines in front of the changed text say which other files still have the old lines. {later}"
    return f"{first} {long}So {they} went along as stored, and the answer may mix up old and new lines. {later}"

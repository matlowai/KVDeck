"""The thinking of the model stays in the history: what of it goes back, and when it must not.

The whole thinking of an answer lies with it on the disk (`turn_frames.thinking_text`), so it is there after a restart and in a branch, and Undo
takes it along with the answer. The receipt of the answer says which model thought it, when, and which letters of it belong to which step (`note`).

Thinking is full of quotes. So it goes back only through one door (`kept_texts.Now`, the kind "thought"), whole or not at all, and only if nothing
that the model had in front of it then was hidden, cut or forgotten since. And only the model that wrote it gets it: in its place in a request it
says "you thought this", and what a local model thought does not go to a service that way.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional, Sequence

from kvlink.join_table import estimate_tokens
from kvlink.model_settings import leaves_out_earlier_thinking
from kvlink.studio import agent_room, kept_texts

SETTING = "keep_thinking"
FULL, MATTERS, OFF = "full", "what_matters", "off"
FIELD = "reasoning_content"  # of an assistant message. An adapter whose server calls it something else gives it that name
NOTE = "thought"  # in the receipt of an answer. In it, beside the model, the time and the steps:
LET_READ = "let_read"  # the hidden files that a yes "until this answer ends" let the model read for it
PLACE = "at"  # the server it came from (`place`)

SUM_UP = "[Sum-up by KVDeck"  # how a text of `thought_sums` begins
BEFORE_IT_REPEATED = "\n[From here on your thinking repeated itself. That is left out.]"
LAST_PART = "[Your thinking was cut off by the limit for one answer. This is its last part.]\n"
LAST_PART_KEPT = "[Only the last part of it: there is no room for more.]\n"
BEFORE_A_CALL = "### WHAT YOU THOUGHT BEFORE THIS CALL"

_WORD = re.compile(r"\S+")
END = 12_000  # letters of a thought that a server without room gets: about 3,000 tokens, as of one that the output limit cut off
_FEW = 400  # letters: less of a thought says nothing, and to take off less is worth nothing
_SAME = 8  # so many words in a row that stood there before count as repeated


def begins_to_repeat(text: str) -> int:
    """Where the end of this text begins that says only what was said before: at least four of five of its words. Its length if there is none."""
    words = [(m.start(), m.group().casefold()) for m in _WORD.finditer(text)]
    seen: set[tuple[str, ...]] = set()
    again = []
    for i in range(len(words) - _SAME + 1):
        few = tuple(w for _, w in words[i : i + _SAME])
        again.append(few in seen)
        seen.add(few)
    at, repeated = len(text), 0
    for n, i in enumerate(range(len(again) - 1, -1, -1), 1):
        repeated += again[i]
        if again[i] and n >= _SAME and 5 * repeated >= 4 * n:
            at = words[i][0]
    return at


def shorter(text: str, most: int) -> str:
    """Of a thought that has no room: its end, where the decision stands. `most`: letters. Empty if it would not be shorter in earnest."""
    begins = next((len(head) for head in (LAST_PART_KEPT, LAST_PART) if text.startswith(head)), 0)
    if most < _FEW or len(text) - begins < most + _FEW:
        return ""
    return kept_texts.like(text, f"{LAST_PART_KEPT}{text[max(begins, last_part(text, most)):]}")


def last_part(text: str, most: int) -> int:
    """Where the last `most` letters begin, at a line if there is one."""
    if len(text) <= most:
        return 0
    at = len(text) - most
    line = text.find("\n", at)
    return line + 1 if 0 <= line < at + most // 2 else at


def step(text: str, number: int, begins: int, *, repeated: bool = False, cut: bool = False, call_at: Optional[int] = None, stopped: bool = False,
         most: int = 12_000) -> Optional[dict[str, Any]]:
    """What goes back of the thinking of one step: [`from`, `to`) in the thinking of the whole answer, where it begins at `begins`.

    `repeated`: the brake has ended it. `cut`: the limit of the output has. Neither goes back whole: of the first what stood before the repeating, of
    the second the last `most` letters, which are the furthest it had come. `stopped`: by the person, or the connection broke: whole, but not what it only
    said again and again. `call_at`: a call that nobody could read stands there in it."""
    a, b, how = 0, len(text) if call_at is None else call_at, ""
    if repeated or cut:
        end = begins_to_repeat(text[:b])
        if end < b:
            b, how = end, "repeated"
        elif cut or b > most:
            how = "cut"
        a = last_part(text[:b], most) if how == "cut" or cut else 0
        how = "cut" if a else how
    elif stopped and (end := begins_to_repeat(text[:b])) < b:
        b, how = end, "repeated"
    return {"round": number, "from": begins + a, "to": begins + b, **({"how": how} if how else {})} if text[a:b].strip() else None


def text_of(one: Mapping[str, Any], thinking: str) -> str:
    said, how = thinking[int(one.get("from") or 0) : int(one.get("to") or 0)], one.get("how")
    return f"{said}{BEFORE_IT_REPEATED}" if how == "repeated" else f"{LAST_PART}{said}" if how == "cut" else said


def moved(steps: Iterable[Mapping[str, Any]], letters: int, rounds: int) -> list[dict[str, Any]]:
    """The steps of a second run whose thinking stands behind that of a first."""
    return [{**s, "round": s["round"] + rounds, "from": s["from"] + letters, "to": s["to"] + letters} for s in steps]


def kept(text: str, files: Collection[str], cuts: Collection[str], at: float, number: int = 0) -> str:
    """Thinking with these files in front of the model, and the cuts that were made before it, for `kept_texts.Now`. `at`: when it was asked.
    `number`: of its step in the run."""
    return kept_texts.Kept(text, [kept_texts.Source(frozenset(files), None), kept_texts.Source(frozenset(files), frozenset(cuts))], "thought", what=(repr(float(at)), str(number)))


def step_of(text: Any) -> int:
    return int(text.what[1]) if isinstance(text, kept_texts.Kept) and len(text.what) > 1 else 0


def before_a_call(text: str, files: Collection[str], cuts: Collection[str], at: float) -> str:
    """For the chat, whose steps go as one text: in front of the result."""
    return kept(f"\n\n{BEFORE_A_CALL}\n{text.strip()}\n", files, cuts, at)


def goes_back(adapter: Any, model: str) -> bool:
    """Whether this server hands the thinking of earlier messages to the model."""
    takes = getattr(adapter, "takes_thinking", None)
    return bool(callable(takes) and takes(model))


def place(adapter: Any) -> str:
    """The server behind this adapter. All on this computer are one, whatever their port: what the model thought here stays here."""
    from kvlink.studio.agent_runs import on_this_computer

    address = str(getattr(adapter, "base_url", "") or "")
    return "" if not address or on_this_computer(address) else urllib.parse.urlsplit(address if "://" in address else f"//{address}").netloc.rpartition("@")[2].lower()


def chosen(kernel: Any) -> str:
    return str(kernel.config_store.get(SETTING))


class Earlier(NamedTuple):
    """For the earlier answers of a conversation: who reads them now, and how much of their thinking has room."""

    model: str
    place: str  # `place`
    how: str  # FULL or MATTERS
    as_text: bool  # where the talk goes as one text, no template takes out what this model's maker wants out


def for_model(kernel: Any, adapter: Any, model: str, *, as_text: bool) -> Optional[Earlier]:
    """None: nothing goes back, by the choice of the person or because the server does not take it."""
    how = chosen(kernel)
    if how == OFF or not goes_back(adapter, model) or as_text and leaves_out_earlier_thinking(model):
        return None
    return Earlier(model, place(adapter), how, as_text)


def _pieces(note: Mapping[str, Any], thinking: str, how: str) -> list[str]:
    steps = [s for s in note.get("steps") or () if isinstance(s, Mapping)]
    sums = [s for s in note.get("sums") or () if isinstance(s, Mapping) and s.get("text")] if how == MATTERS else []
    out, done = [], set()
    for s in steps:
        here = next((x for x in sums if x["first"] <= s["round"] <= x["last"]), None)
        if here is None:
            out.append(text_of(s, thinking).strip())
        elif here["first"] not in done:
            done.add(here["first"])
            out.append(str(here["text"]))
    return [t for t in out if t]


def with_thinking(kernel: Any, turns: Sequence[Mapping[str, Any]], view: Any, reader: Optional[Earlier], typed: Callable[[], str] = str) -> list[Mapping[str, Any]]:
    """These turns (`old_answers.without_hidden`), each with what the model thought for it (`thought`, a `Kept`), as far as it may go along now."""
    from kvlink.studio import old_answers

    if reader is None:
        return list(turns)
    wanted = [t for t in turns if (n := (t.get("receipt") or {}).get(NOTE)) and (n.get("model"), n.get(PLACE, "")) == (reader.model, reader.place) and not t.get("left_out") and t.get("assistant") != old_answers.WITHHELD]
    if not wanted:
        return list(turns)
    behind = {str(t["id"]): of for t, of in zip(turns, old_answers.rests_on(kernel, turns)) if t.get("id")}
    now = kept_texts.Now(kernel, view, old_answers.hidden_now, typed)
    texts = kernel.time_machine.thinking_of([str(t["id"]) for t in wanted])
    found: dict[str, str] = {}
    for t in wanted:
        key, note = str(t["id"]), t["receipt"][NOTE]
        (files, whole), at = behind[key], float(note.get("began") or 0.0)
        if not whole or not (said := "\n\n".join(_pieces(note, texts.get(key, ""), reader.how))):
            continue
        files, cuts = files.union(note.get(LET_READ) or ()), {i for i in now.cuts if i != kept_texts.DAMAGED and float(i) <= at}
        one = kept(said, files, cuts, at)
        if reader.how == MATTERS and note.get("sums"):
            one.stands_for = (kept("\n\n".join(_pieces(note, texts.get(key, ""), FULL)), files, cuts, at),)  # type: ignore[attr-defined]
        if now(one):
            found[key] = one
    return [{**t, "thought": found[str(t["id"])]} if str(t.get("id")) in found else t for t in turns]


def tokens(turns: Iterable[Mapping[str, Any]]) -> int:
    return sum(estimate_tokens(t["thought"]) for t in turns if t.get("thought"))


class Room:
    """Of one conversation: from which answer on the thinking goes along. When some of it has to leave, the oldest goes first, and a quarter of the
    room is made free at once: else some would leave with every question, and the server would read all behind it again."""

    def __init__(self) -> None:
        self._from = ""  # the first answer whose thinking goes along since some had to leave

    def fits(self, turns: Sequence[Mapping[str, Any]], most: Optional[int]) -> tuple[list[Mapping[str, Any]], int]:
        """The turns, and how many of them lost their thinking for room. `most`: tokens. None: nobody knows, so all goes."""
        having = [i for i, t in enumerate(turns) if t.get("thought")]
        if most is None or not having:
            return list(turns), 0
        first = next((i for i in having if turns[i].get("id") == self._from), None)
        first = 0 if first is None or tokens(turns) <= most * 3 // 4 else first
        if tokens(turns[first:]) > most:
            left = [i for i in having if i >= first]
            while left and tokens(turns[left[0]:]) > most * 3 // 4:
                left.pop(0)
            first = left[0] if left else len(turns)
        self._from = str(turns[first].get("id")) if 0 < first < len(turns) else ""
        out = [{k: v for k, v in t.items() if k != "thought"} if i < first else t for i, t in enumerate(turns)]
        gone = sum(i < first for i in having)
        if first == len(turns):  # not even that of the last answer: then its end, which is the furthest it had come
            i, text = having[-1], turns[having[-1]]["thought"]
            if said := text[last_part(text, 9 * most // 4) :]:  # three letters for a token, rather too few
                out[i], gone = {**turns[i], "thought": kept_texts.like(text, f"{LAST_PART_KEPT}{said}")}, gone - 1
        return out, gone


class Along:
    """The thinking of the earlier answers in one question of the chat."""

    def __init__(self, reader: Optional[Earlier], room: Room, window: Optional[int]) -> None:
        """`window`: tokens that the model takes at once. If the server does not say it, no thinking of earlier answers goes along: some of these servers
        drop the beginning of a long talk without a word (Ollama), and then thinking would push out what was said."""
        self._reader, self.room, self._prompt = reader if window else None, room, agent_room.Room.of(window).prompt if window else None
        self._lines: list[str] = []
        self.files = 0  # tokens of the joined files in front of the talk
        self.tokens = self.answers = self.gone = 0  # what goes along, of how many answers, and of how many it had no room
        self.refused_times, self.gone_all = 0, False

    def turns(self, kernel: Any, turns: Sequence[Mapping[str, Any]], view: Any, beside: Iterable[str]) -> list[Mapping[str, Any]]:
        """The turns with their thinking. `beside`: all other texts of the request, which come first."""
        if self._reader is None or self.gone_all or not turns:
            return list(turns)
        beside = list(beside)
        turns = with_thinking(kernel, turns, view, self._reader, lambda: "\n".join([*(str(t.get("user") or "") for t in turns), *beside[:1]]))
        most = None if self._prompt is None else max(0, self._prompt - self.files - sum(agent_room.sure(estimate_tokens(t)) for t in (*beside, *(f"{t.get('user')}{t.get('assistant')}" for t in turns))))
        turns, self.gone = self.room.fits(turns, most)
        self.tokens, self.answers = tokens(turns), sum(bool(t.get("thought")) for t in turns)
        return turns

    def lines(self) -> list[str]:
        """What the person has to hear, once."""
        lines, self._lines = self._lines, []
        return lines

    def refused(self, transcript: Optional[kept_texts.Transcript] = None) -> bool:
        """The server had no room for the question. True: thinking was in it, and the next try goes with less: first without that of earlier answers, then
        with the end of what was thought last in this one (`transcript`)."""
        if not self.tokens:
            if transcript is None:
                return False
            if transcript.thinking_leaves():
                self._lines.append(told_all())
            elif transcript.last_thought_shorter(END):
                self._lines.append(told_end())
            else:
                return False
            self.refused_times += 1
            return True
        self.refused_times, self.gone_all, self.gone, self.tokens, self.answers = self.refused_times + 1, True, self.gone + self.answers, 0, 0
        return True


def less(messages: Sequence[dict[str, Any]]) -> str:
    """The server has refused a request for its length: what the model thought leaves these messages, the last of it only as far as its end. What the person
    is told, or nothing if there was none."""
    having = [m for m in messages if m.get(FIELD)]
    for m in having[:-1]:
        del m[FIELD]
    if having and (end := shorter(having[-1][FIELD], END)):
        having[-1][FIELD] = end
        return told_end()
    return told_all() if len(having) > 1 else ""


def told(answers: int) -> str:
    """For the person, when room was short in the chat or at the beginning of a run."""
    return f"There is no room for all that the model thought before: what it thought for {'the oldest answer' if answers == 1 else f'the {answers} oldest answers'} does not go along any more. The answers themselves do."


def told_steps(first: int, last: int) -> str:
    return f"There is no room for all that the model thought before: what it thought in step{f's {first} to {last}' if last > first else f' {first}'} does not go along any more."


def told_all() -> str:
    return "There is no room for all that the model thought before: only what it thought last goes along."


def told_none() -> str:
    return "There is no room for what the model thought before: nothing of it goes along."


def told_end() -> str:
    return "There is no room for all that the model thought last: only the end of it goes along."

"""The note to an agent that only runs commands, round after round, and what the last tests said.

It is there against looking around without end (December 11, 2026). Until December 28 it said in every case "or everything passes, give your
answer". In 195 runs on real commits it came 205 times and 56 runs ended right behind it. Four of those had tests of their own task still failing,
and one said why it stopped: "Given the checkpoint pressure, I should answer now ... But the task isn't complete". 30 others ended well although
the last output had failures in it, because those tests failed without the change too. So the note names what was seen, and what each of the two
cases means.

One run took all its work back because of "tests that failed before your change too": the tests that a person wants to pass always did.
And runs spoke of a "limited budget" that nobody had set. In 13 recorded situations with failing tests, three to five replies each (December 29), the words of now led to
a limit in 1 of 13 and the ones before in 3 of 13; all went on with both, and in 14 with passing tests 43 and 48 of 100 replies were the answer.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Mapping, Optional, Sequence

from kvlink.studio import last_step
from kvlink.studio.asked_tests import Seen
from kvlink.studio.second_try import _COLOUR, is_test, read_result

ROUNDS = 4  # with only commands, once something has been edited: then most runs test and end
# Before the first edit an agent looks for the cause, by commands too: 26 of 195 runs came to four such rounds, 3 to eight. Chosen on half of
# the projects (2 of 89 runs come to eight), and the same on the others (1 of 106).
ROUNDS_BEFORE_AN_EDIT = 8

_PROGRESS = re.compile(r"^([.sxXFEu]+)[ \t]+\[[ \t]*\d+%\][ \t]*$", re.M)  # pytest -q -q ends without counts
_A_FAILURE = re.compile(r"^(?:(?:SUB)?FAILED|ERROR) \S+::|^E {3}", re.M)  # what `grep FAILED` or `head` leaves of an output
_OTHER_CODE = re.compile(r"\bgit\b[^;&|\n]*\b(?:stash|checkout|restore|worktree)\b")  # then the tests may have run without the agent's changes

IN_CIRCLES = (
    "[HARNESS CHECKPOINT] The last rounds brought nothing new: the same calls gave the same results, for the third time. If you wait for something, put `sleep` "
    "into the command, or look at your terminal with a longer `wait`. If the request asks for the repetition, go on. "
    "Else do something different, or give your answer: what is done, and what is missing."
)
LONGEST_PAUSE_S = 60.0  # between two rounds of a run in a circle. So a night of it costs the model server some hundred requests and not tens of thousands
AT_ONCE = 20  # rounds of the kind without a pause: "run the tests ten times" is honest work and must not take a minute longer (asked of a real model, it did)
GOES_ON_S = 3 * 86_400.0  # from Friday evening to Monday evening: whoever left a run to itself is back. Without anything new in all that time it ends

_EDITS = re.compile(r"\b(?:sed|perl|ruby)\s+(?:-\S+\s+)*-\w*i|\bpatch\b|\bgit\s+apply\b|\btee\b|(?<![0-9&])>>?(?!&)\s*(?!/dev/)|\bwrite_text\b|\bopen\([^)]*['\"][wa]")  # and a file was changed: a build writes files too

_HEAD = "[HARNESS CHECKPOINT] {} rounds in a row only ran commands. "
_NO_LIMIT = "That is only a note: there is no limit on rounds or time. "
_ONLY_LISTS = re.compile(r"\s--(?:co|collect-only|fixtures|markers|version|help)\b")  # pytest ends well then too, and has run nothing
_CHANGES = "If the request asks for changes and you know the fix, make it now. "


def is_edit(command: str, changed: bool) -> bool:
    """Whether a command after which files were different is one of the agent's edits. A build and a test write files too."""
    return changed and _EDITS.search(command) is not None


def tests_passed(command: str, output: str, exit_code: Optional[int], ended_well: Optional[bool] = None) -> Optional[bool]:
    """What an output says of the tests in it. None: it was no test, it ran on other code, or nobody can tell.

    `ended_well`: what their own exit codes say (`whose_code`). That counts more than the output, of which `tail` may have left the end of one run."""
    if _OTHER_CODE.search(command) or _ONLY_LISTS.search(command):
        return None
    if ended_well is not None:
        return ended_well
    if not is_test(command):
        return None
    if (found := read_result(output)) is not None:
        return not found.failed
    text = _COLOUR.sub("", output)
    lines = _PROGRESS.findall(text)
    if _A_FAILURE.search(text) or any(set(line) & set("FE") for line in lines):
        return False
    return True if lines and exit_code == 0 and re.search(r"\[100%\]\s*\Z", text) else None


class Circles:
    """Notices rounds in which nothing new comes. To repeat something can be right: tests that fail now and then, a build that is looked at again and
    again. So such a run is not ended (only after `GOES_ON_S`). The model gets a word, and after twenty more of the kind each round begins later, so that the server is not
    kept busy by it. Other than `last_step.Repeats`, which ends an answer in the chat, it compares with all rounds since a file was changed last."""

    def __init__(self) -> None:
        self._times: dict[tuple[str, str, str], int] = {}
        self._in_a_row = 0
        self._told = 0  # rounds since the word to the model, with that one
        self.since = 0.0  # when the first of these rounds ended (`time.time`)

    def after_round(self, came: Sequence[tuple[str, Any, str]], changed: bool, now: float) -> int:
        """The calls of a round as (tool, arguments, whole result). 0: it is no circle. 1: the model is to hear of it. More: how often it has gone on since."""
        if changed:
            self._times.clear()  # so what comes now is new
        keys = [(tool, json.dumps(args, sort_keys=True, default=str), last_step.hash_of(result)) for tool, args, result in came]
        new = not keys or any(key not in self._times for key in keys)
        for key in dict.fromkeys(keys):
            self._times[key] = self._times.get(key, 0) + 1
        if new:
            self._in_a_row = self._told = 0
            self.since = now
            return 0
        self._in_a_row += 1
        if self._told or self._in_a_row >= 2 and min(self._times[key] for key in keys) >= last_step.TIMES:
            self._told += 1
        return self._told

    @staticmethod
    def pause(told: int, took_s: float) -> float:
        """Seconds until the next request: none at first, then twice as many each time. What the calls took counts: who has put `sleep 60` into the command waits already."""
        return max(0.0, min(LONGEST_PAUSE_S, 2.0 ** min(told - AT_ONCE - 1, 10)) - took_s) if told > AT_ONCE else 0.0


def in_circles(calls: Sequence[Mapping[str, Any]], since: float, pause_s: float) -> str:
    """For the person."""
    what = ", ".join(dict.fromkeys(str((c.get("arguments") or {}).get("command") or (c.get("arguments") or {}).get("path") or c["name"])[:80] for c in calls))
    waits = f" KVDeck waits {pause_s:.0f} s before it asks the model again." if pause_s >= 1 else ""
    return f"Since {time.strftime('%H:%M', time.localtime(since))} the agent has only repeated itself, with the same result each time: {what}.{waits} Stop ends it."


class OnlyCommands:
    """Counts the rounds of one run, and keeps how the last tests went. `limited`: somebody has set a limit of rounds or time for it."""

    def __init__(self, limited: bool = False, seen: Optional[Seen] = None) -> None:
        self._limited = limited
        self._seen = seen  # the tests that the request names. What they said counts more than which tests ran last
        self._rounds = 0
        self._edited = False
        self._passed: Optional[bool] = None
        self._told: tuple[Any, int] = None, 0  # what the last note said of the tests, and how often in a row

    def ran(self, command: str, out: Mapping[str, Any], in_stash: bool = False) -> bool:
        """After each command, whether it was an edit. `in_stash`: the agent's changes lie in the stash, so tests say nothing of them."""
        edits = is_edit(command, bool(out.get("mutated_paths")))
        if edits:  # before what it may say of tests: `sed -i ... && pytest` tests the new code
            self.edited()
        said = None if in_stash else tests_passed(command, f"{out.get('stdout') or ''}\n{out.get('stderr') or ''}", out.get("exit_code"), out.get("tests_passed"))
        self._passed = self._passed if said is None else said
        return edits

    def edited(self) -> None:
        self._edited = True
        if self._passed:  # that was the code before. What failed counts as failing until it is seen to pass
            self._passed = None

    def after_round(self, commands: bool, edits: bool) -> Optional[str]:
        """The note, when it is due. As long as it would say the same again it comes after twice as many rounds each time: one run got it 23 times,
        word for word, and began to speak of a limit that does not exist."""
        self._rounds = self._rounds + 1 if commands and not edits else 0
        # "Everything passes" only if that is so of the tests that the request names: other green ones ran last in 24 of 694 real runs while those were red
        asked = self._seen.passed() if self._passed and self._seen is not None and self._seen.changes else True
        state = f"{self._passed} {asked}"
        times = self._told[1] if self._told[0] == state else 0
        if self._rounds < (most := (ROUNDS if self._edited else ROUNDS_BEFORE_AN_EDIT) * 2**times):
            return None
        self._rounds, self._told = 0, (state, times + 1)
        head, on = _HEAD.format(most), "" if self._limited else _NO_LIMIT
        if asked is False:
            return (
                f"{head}{on}Of the tests that the request asks for, these failed when they last ran: {self._seen.which()}. They have to pass, also if they failed before, "
                "and other tests that pass do not count for them: go on, find the cause and change the code. If the request asks a question, change nothing: answer it."
            )
        if asked is None:
            return (
                f"{head}{on}The request asks that these tests pass, and KVDeck has not seen them pass since your last change: {self._seen.names(self._seen.not_run())}. "
                "Run them. If they pass, change nothing more and give your answer."
            )
        if self._passed:
            return f"{head}{_CHANGES}If it asks a question, or everything passes, change nothing more and give your answer."
        if self._passed is None:
            return f"{head}{_CHANGES}If it asks a question, change nothing: answer it, or look on if something is still missing."
        return (
            f"{head}{on}The last tests that ran did not all pass. A test that the request asks for has to pass, also if it "
            "failed before: while one fails, go on, find the cause and change the code. If only other tests fail, and they fail without your change too, "
            "change nothing more and give your answer, and name them there. If the request asks a question, change nothing: answer it."
        )

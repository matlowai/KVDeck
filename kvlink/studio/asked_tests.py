"""Which tests a request wants to pass, and how they were last seen in the run that works on it.

KVDeck knew only whether "the last tests" passed, and those can be other ones: in 24 of 694 real runs it told the agent that it may end because
everything passes, while a test that the person had named was red. So this reads two things: the names and the test line in the request (`asked`), and from what each command
printed how those names ended (`Seen`). Both say nothing where it is not clear. A request that names no test, asks a question, or says that nothing
is to be run or changed is not judged at all.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from kvlink import whose_code
from kvlink.studio.second_try import _COLOUR, read_result

# `tests/test_a.py::TestB::test_c[x-1]`, `TestB.test_c`, `test_c[a b; c == 'd']`. A name with brackets may have anything in them, up to the end of its line
_NAME = re.compile(r"(?<![\w./:\[-])((?:[\w./-]+\.py::)?(?:\w+(?:::|\.))*test\w*(?:\[[^\n]*?\](?=[`'\"]?(?:[\s,;:.)]|$)))?)(?![\w(/=-]|\.\w)")
_IN_A_LIST = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+`?((?:[\w./-]+\.py::)?(?:\w+(?:::|\.))*test\w*\[.*\])`?[ \t]*$", re.M)  # what stands in brackets may hold brackets
_MORE = re.compile(r"^\s*(?:[-*]\s+)?(?:and|\+)\s+(\d+)\s+(?:more|others?)\b", re.M | re.I)
_TOGETHER = r"(?:[^.!?\n]|[.!?](?=\S)){0,120}?"  # in one sentence. A point inside a word ends none
_PASS = re.compile(  # "have to pass", "make X pass", "until the tests are green". Not "tests that pass today"
    r"\b(?:have|has|need|needs|ought|got)\s+to\s+(?:all\s+)?(?:pass|succeed|be\s+green)\b|\b(?:must|should|shall|will)\s+(?:all\s+|then\s+|now\s+)*(?:pass|succeed|be\s+green)\b"
    rf"|\b(?:make|makes|making|get|getting)\b{_TOGETHER}\b(?:pass|passing|green|work)\b|\b(?:until|so\s+that)\b{_TOGETHER}\b(?:pass|passes|green|succeed|succeeds)\b", re.I)
_FAILS = re.compile(r"\b(?:fail|fails|failing|failed|broken|breaks|red|crash(?:es|ing)?|errors?\s+out)\b", re.I)
_REPAIR = re.compile(r"(?:^|[.!?:;,\n]\s*|\b(?:please|and|then|to|you)\s+)(?:fix|repair|solve|correct|debug|resolve)\b", re.I)
_LEAVE = re.compile(  # then nothing of this is spoken of
    r"\b(?:do\s*n[o']t|don't|never|without|no\s+need\s+to|not\s+to)\s+(?:\w+\s+){0,3}?(?:run|execute|change|edit|modify|touch|fix|start|write|do)(?:ning|ing|ting)?\s+(?:any|the\s+tests?|tests?|it\b|this\b|code|commands?|files?|yet|nothing)"
    r"|\b(?:only|just)\s+(?:tell|explain|show|answer|describe|say|look|read)\b|\bno\s+(?:changes?|edits?|commands?)\b|\b(?:run|change)\s+nothing\b", re.I)
_ASKS = re.compile(r"^\W*(?:(?:and|so|but|ok|hey|hi)\W+)*(?:why|what|how|which|where|when|who|is|are|does|do|did|has|have|was|were|should|would)\b", re.I)
_TEST_WORD = re.compile(r"\btests?\b", re.I)
_NOT_THIS = re.compile(  # spoken of, and not asked for
    r"\b(?:leave\s+(?:it|them|that|this)|known\s+(?:failure|failing|to\s+fail|red)|not\s+(?:yours|mine|ours)|(?:in|on)\s+every\s+(?:tree|branch|machine|commit)|pre-?existing|ignore|skip|except|other\s+than|unless|e\.g\.|for\s+example|such\s+as|owns|named\s+after"
    r"|(?:still|today|already|now)\s+pass(?:es)?\b(?!\s+after))", re.I)
_WHOLE_LINE = re.compile(r"^\s*(?:[-*$>]\s+)?(?:[\w ,']{0,40}:\s*)?`?((?:\w+=\S+\s+)*(?:(?:uv|poetry|pdm|hatch|pipenv)\s+run\s+)?(?:\S*?python[\d.]*\s+-m\s+(?:pytest|unittest)|pytest|py\.test)\b[^`\n]*?)[`.]?\s*$", re.M)

_ONE = re.compile(r"^(?:(?:SUB)?FAILED|ERROR)\s+(.+?)\s*$", re.M)  # the short list at the end of pytest
_HEAD = re.compile(r"^_{3,} (?:ERROR at \w+ of )?(.+?) _{3,}$", re.M)  # over each failure
_LINE = re.compile(r"^(\S+\.py::.+?)\s+(PASSED|FAILED|ERROR|XPASS|XFAIL|SKIPPED)\b(?:\s+\[ *\d+%\])?", re.M)  # pytest -v
_OTHER_WAY = re.compile(r"^(?:\[gw\d+\] \[ *\d+%\] )?(PASSED|FAILED|ERROR) (\S+\.py::.+?)\s*$", re.M)  # pytest -v -n
_UNIT = re.compile(r"^(?:FAIL|ERROR): (\w+) \(([\w.]+)\)", re.M)
_UNIT_LINE = re.compile(r"^(\w+) \(([\w.]+)\)(?:[^\n]*\n)?[^\n]*?\.\.\. (ok|FAIL|ERROR)\b", re.M)
_VALUE = {"-k", "-m", "-o", "-c", "-p", "-n", "-W", "--maxfail", "--tb", "--deselect", "--ignore", "--ignore-glob", "--rootdir", "--timeout", "--durations", "-r", "--basetemp", "--confcutdir", "--import-mode", "--override-ini", "--cov", "--junitxml", "--junit-xml"}
_PART = {"--lf", "--last-failed", "--co", "--collect-only", "--sw", "--stepwise", "--ignore-glob", "-m", "--pyargs"}  # with these nobody can say from outside what ran
_NO_CODE = re.compile(r"\.(?:md|rst|txt|adoc)$|(?:^|/)(?:docs?|changes|changelog|newsfragments|news)/(?!.*\.py$)", re.I)


@dataclass(frozen=True)
class Asked:
    names: tuple[str, ...]  # as the person wrote them
    lines: tuple[str, ...]  # the person's own test commands
    more: int = 0  # "and 9 more"


def asked(request: str) -> Optional[Asked]:
    """None: it does not clearly ask that tests with a name pass. A name counts where the wish stands in the same sentence, or over the list that it is in:
    long requests also name tests that are to be left alone, that somebody has written, or that only stand in a command."""
    if _LEAVE.search(request):
        return None
    lines = tuple(dict.fromkeys(m.strip() for m in _WHOLE_LINE.findall(request)))
    names: dict[str, None] = {}
    more, over = 0, False  # `over`: the line above this list says that they have to pass
    repair = _REPAIR.search(request) is not None
    for line in request.split("\n"):
        if line.strip() and line.strip().strip("`$> ") not in lines:
            if (item := _IN_A_LIST.match(line)) or over and re.match(r"\s*(?:[-*+]|\d+[.)])\s", line):
                if over:
                    names.update(dict.fromkeys(filter(_is_name, [item[1]] if item else _NAME.findall(line)[:1])))
                    more += sum(map(int, _MORE.findall(line)))
                    continue
            elif over and (left := _MORE.findall(line)):
                more += sum(map(int, left))
                continue
            over = False
            for sentence in re.split(r"(?<=[.!?;])\s+", line):
                wants = _PASS.search(sentence) is not None or repair and _FAILS.search(sentence) is not None or _REPAIR.search(sentence) is not None and _TEST_WORD.search(sentence) is not None
                if not wants or _NOT_THIS.search(sentence) or sentence.rstrip().endswith("?") and _ASKS.search(sentence):
                    over = False
                    continue
                names.update(dict.fromkeys(filter(_is_name, _NAME.findall(sentence))))
                over = sentence.rstrip().endswith(":")
    return Asked(tuple(names), lines, more) if names else None


def _is_name(name: str) -> bool:
    last = re.split(r"::|\.(?=\w+(?:\[|$))", name)[-1].split("[")[0]
    return re.fullmatch(r"test\w*", last) is not None and ("_" in last or re.fullmatch(r"test[A-Z]\w*", last) is not None) and last not in {"test_", "test_files", "test_cases"}


def _parts(name: str) -> tuple[str, str, str]:
    """(its file or "", the classes before it as `A::B` or "", its own name with what stands in brackets)."""
    file, sep, rest = name.partition(".py::")
    file, rest = (f"{file}.py", rest) if sep else ("", name)
    head, bracket, inside = rest.partition("[")
    classes, _, own = head.replace("::", ".").rpartition(".")
    return file, classes.replace(".", "::"), own + bracket + inside


def _is(name: str, node: str) -> bool:
    """Whether `node`, as pytest writes it, perhaps with the message of the failure behind it, is this test, or one of its cases if the name has no brackets."""
    file, classes, own = _parts(name)
    where, sep, rest = node.partition(".py::")
    if not sep:
        where, rest = "", node
    if file and where and not (f"/{where}.py".endswith(f"/{file}") or f"/{file}".endswith(f"/{where}.py")):
        return False
    head = rest.split("[")[0].split(" ")[0].replace(".", "::")
    before, _, mine = head.rpartition("::")
    if classes and before and not f"::{before}".endswith(f"::{classes.rpartition('::')[2]}"):
        return False
    if "[" not in own:
        return mine == own
    at = len(before) + 2 if before else 0
    left = rest[at:]
    return left.startswith(own) and (len(left) == len(own) or left[len(own)] == " ")


@dataclass(frozen=True)
class _Run:
    """One run of tests, as far as its output shows it."""
    bad: tuple[str, ...]  # what failed, perhaps with its message
    good: tuple[str, ...]  # named as passed
    passed: int
    failed: int
    complete: bool  # every failure of it is named

    @staticmethod
    def of(output: str) -> _Run:
        text = _COLOUR.sub("", output).replace("\r\n", "\n")
        lines = [(n, how) for n, how in _LINE.findall(text)] + [(n, how) for how, n in _OTHER_WAY.findall(text) if how == "PASSED"]
        bad = [n for n in _ONE.findall(text) if not re.match(r"(?:collecting|not found)\b", n)] + [n for n, how in lines if how in ("FAILED", "ERROR")]
        bad += [f"{where}.{n}" if not where.endswith(f".{n}") else where for n, where in _UNIT.findall(text)]
        listed = len({n.split(" - ")[0] for n in bad})
        bad += [n for n in _HEAD.findall(text) if "summary" not in n]
        good = [n for n, how in lines if how == "PASSED"] + [f"{where}.{n}" if not where.endswith(f".{n}") else where for n, where, how in _UNIT_LINE.findall(text) if how == "ok"]
        counts = read_result(text)
        passed, failed = (counts.passed, counts.failed) if counts else (0, 0)
        return _Run(tuple(bad), tuple(good), passed, failed, counts is not None and listed >= failed)


@dataclass(frozen=True)
class _Part:
    """One pytest of a command."""
    targets: tuple[str, ...]  # files, folders, names
    only: str  # its -k
    without: tuple[str, ...]  # --ignore, --deselect
    unclear: bool  # something else narrows it
    stops: bool  # at the first failure, so nobody can tell of the rest


def _pytests(command: str) -> list[_Part]:
    found = []
    for part in re.split(r"&&|\|\||[;|\n]", re.sub(r"\d?>&?\s*[^\s;&|]+", " ", command)):
        words = whose_code.words_of(part.strip())
        if not words or words[0].rpartition("/")[2] not in ("pytest", "py.test"):
            continue
        targets, without, only, unclear, stops, rest = [], [], "", False, False, iter(words[1:])
        for w in rest:
            key, eq, value = w.partition("=")
            unclear |= key in _PART
            stops |= key in ("--maxfail", "--exitfirst") or re.fullmatch(r"-[qvsl]*x[qvsl]*", w) is not None
            if key in _VALUE:
                value = value if eq else next(rest, "")
                only = value if key == "-k" else only
                without += [value.removeprefix("./").rstrip("/")] * (key in ("--ignore", "--deselect"))
            elif not w.startswith("-"):
                targets.append(w.removeprefix("./").rstrip("/"))
        found.append(_Part(tuple(targets), only, tuple(without), unclear, stops))
    return found


def _in_it(target: str, file: str) -> bool:
    """Whether this file is the target or lies in it. One of the two can be named from another folder."""
    steps = target.split("/")
    return target == "." or any(file == t or file.startswith(f"{t}/") for t in ("/".join(steps[i:]) for i in range(len(steps)))) or target.endswith(".py") and file.endswith(f"/{target}")


def _covers(part: _Part, name: str, files: Sequence[str]) -> bool:
    """Whether it surely runs that test. `files`: where it can be, as far as anybody has said."""
    own = _parts(name)[2]
    if part.unclear or re.search(r"\bnot\b|\band\b", part.only):
        return False
    if part.only and not any(t and t in name for t in re.split(r"\s+or\s+|[()'\"\s]+", part.only)):
        return False
    if any(own.split("[")[0] in w if "::" in w else any(_in_it(w, f) for f in files) for w in part.without):
        return False
    if not part.targets:
        return True
    for t in part.targets:
        if "::" in t:
            at, _, node = t.partition("::")
            if _is(node, name) or _is(name, f"x.py::{node}"):
                return True
            if _parts(name)[1] == node and any(_in_it(at, f) for f in files):  # a whole class
                return True
        elif any(_in_it(t, f) for f in files):
            return True
    return False


class Seen:
    """How the tests that a request wants to pass were last seen, in one run of the agent."""

    def __init__(self, wanted: Asked) -> None:
        self.wanted = wanted
        self.changes = 0  # of the agent, to the project
        self._last: dict[str, tuple[bool, int]] = {}  # name: it passed, after how many changes
        self._files = {_parts(n)[0] for n in wanted.names} - {""}
        for line in wanted.lines:
            self._files |= {t.partition("::")[0] for part in _pytests(line) for t in part.targets}
        self._at_first: Optional[_Run] = None  # the person's own line before any change
        self._own: Optional[tuple[_Run, int]] = None  # the same line, last

    def changed(self, file: str = "") -> None:
        """The agent changed something. Not told of a text about the program: no test can fail by it."""
        self.changes += not _NO_CODE.search(file)

    def ran(self, command: str, output: str, passed: Optional[bool]) -> None:
        """After each command. `passed`: what is known of the tests in it (`round_notes.tests_passed`); None: nothing, or they ran without the agent's changes."""
        if passed is None:
            return
        run, parts = _Run.of(output), _pytests(command)
        for node in (*run.bad, *run.good):
            if ".py::" in node and any(_is(n, node) for n in self.wanted.names):
                self._files.add(node.partition("::")[0])
        for name in self.wanted.names:
            if any(_is(name, b) for b in run.bad):
                self._last[name] = False, self.changes
            elif any(_is(name, g) for g in run.good) or (passed and not run.bad or run.complete and not any(p.stops for p in parts)) and (run.passed or passed) and any(_covers(p, name, sorted(self._files)) for p in parts):
                self._last[name] = True, self.changes
        if self.wanted.lines and len(parts) == 1 and self._as_the_person(parts[0]):
            if not self.changes and self._at_first is None and run.failed:
                self._at_first = run
            if run.passed or run.failed:
                self._own = run, self.changes
        elif self._own and passed and not run.bad and all(any(_in_it(t, f) for p in parts if not (p.only or p.without or p.unclear) for t in p.targets) for f in self._files):
            self._own = run, self.changes  # more than the person's line, and all of it passed

    def _as_the_person(self, mine: _Part) -> bool:
        """Whether it runs just what the person's line runs."""
        return not mine.stops and any(len(theirs := _pytests(line)) == 1 and set(mine.targets) == set(theirs[0].targets) and (mine.only, mine.without, mine.unclear) == (theirs[0].only, theirs[0].without, theirs[0].unclear)
                   for line in self.wanted.lines)

    def red(self) -> list[str]:
        """Those that failed when they were last seen with a change of the agent in the files."""
        return [n for n in self.wanted.names if n in self._last and not self._last[n][0] and self._last[n][1]]

    def not_run(self) -> list[str]:
        """Those that nobody has seen since the last change, and that did not fail after one before."""
        red = set(self.red())
        return [n for n in self.wanted.names if n not in red and (n not in self._last or not self._last[n][0] or self._last[n][1] < self.changes)]

    def red_of_the_others(self) -> int:
        """At least so many more of them fail, without a name: those behind "- and 9 more", or where `tail` left only the count. Reckoned: the person's
        own line had F failures before any change, so F less all that were asked for may fail as before."""
        if self._at_first is None or self._own is None or not self._own[1]:
            return 0
        may = self._at_first.failed - len(self.wanted.names) - self.wanted.more
        return max(0, self._own[0].failed - may - len(self.red())) if may >= 0 else 0

    def passed(self) -> Optional[bool]:
        """All of them. None: nobody can tell, or a change came after it."""
        if self.red() or self.red_of_the_others():
            return False
        return None if self.not_run() else True

    def names(self, some: Sequence[str], most: int = 3) -> str:
        return ", ".join(some[:most]) + (f" and {len(some) - most} more" if len(some) > most else "")

    def which(self) -> str:
        """Those that fail, in a line."""
        red, rest = self.red(), self.red_of_the_others()
        return self.names(red) + (f"{' and ' if red else ''}at least {rest} more of them" if rest else "")

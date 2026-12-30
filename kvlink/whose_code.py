"""Whose exit code it is. A shell keeps only the code of the last program: `pytest | tail` ends with that of `tail`.

In 7,183 commands of real runs 3,687 were tests with a pipe behind them, and nearly every failing one was shown to the model as `exit=0`. So
KVDeck lets the shell itself write down how each part of a pipe ended (`Watch`) and reads that afterwards (`Codes`). Nothing else about
the command changes: not what it prints, not what `&&`, `$?`, `$_` and `PIPESTATUS` give inside it, not its own exit code. `pipefail` would change
what comes after `&&`.

What the shell does not tell from outside stays unknown and is not claimed: a pipe inside `( )`, `$( )`, a function or `sh -c`.
"""
from __future__ import annotations

import contextlib
import os
import re
import shlex
import signal
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# `python -m pytest`, not `grep pytest log`: what a program is called, its own first words
_TESTS = re.compile(r"(?:pytest|py\.test|unittest|vitest|jest|mocha|tox|nox|rspec|phpunit|ctest)|(?:cargo|go|deno|npm|pnpm|yarn|bun|make|mvn|gradlew?|dotnet|node)\s+(?:run\s+)?(?:--?)?(?:test|nextest|check)\b.*")
_MAY_BE_A_TEST = re.compile(r"test|jest|mocha|tox|nox|rspec|phpunit")  # too wide, and only a reason to look
_READS = {"grep", "egrep", "fgrep", "zgrep", "rg", "ag", "git grep"}
_COMPARES = {"diff", "cmp", "colordiff", "git diff"}
_ASKS = {"test", "[", "[[", "which", "command", "type", "pgrep"}
_LOOKS = _READS | {"ls", "find", "du", "cat", "head", "tail", "sed"}
_CUT_OFF = {("curl", 23), ("xargs", 125)}  # what these give when nobody reads on
_NO_MATCH, _DIFFERENT = ": no match", ": there are differences"
_BEFORE_IT = {"env", "nice", "nohup", "time", "command", "exec", "setsid", "stdbuf", "ionice", "sudo", "xvfb-run", "npx", "bunx", "uvx", "!"}
_TWO_WORDS = {"git", "cargo", "go", "deno", "npm", "pnpm", "yarn", "bun", "make", "mvn", "gradle", "gradlew", "dotnet", "docker", "pip", "uv", "poetry", "node"}
_RUNS_IT = {"uv", "poetry", "pipenv", "hatch", "pdm", "rye"}  # `uv run pytest`
# In these the watching itself could be seen or would take the place of something of the command's own.
# With any trap at the end, a shell that stops at an unknown variable (`set -u`, `${x?}`) gives a message more, and that of macOS ends with 0.
_LEAVE_IT = re.compile(r"\btrap\b|\bset\s+-\w*[xTvu]|nounset|\$\{\w+:?\?|xtrace|functrace|extdebug|BASH_EXECUTION_STRING|\bcompgen\b|\bdeclare\s+-[pfF]")
_TEXT = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n[\s\S]*?\n\s*\2(?=\n|$)")  # for a program (`<<'EOF'`)
_QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'")
_LIMIT = re.compile(r"(?:^|[;&|(\n]|\$\()\s*(?:\w+=\S*\s+)*timeout\s+(?:(?:-[ks]|--signal|--kill-after)[= ]?\S+\s+|-\S+\s+)*(\d+(?:\.\d+)?)([smhd]?)\s")
_FAILED = re.compile(r"^(?:E {3}|(?:SUB)?FAILED \S|ERROR \S+\.py\b|=+ (?:FAILURES|ERRORS) =+|[.sxXu]*[FE][.sxXuFE]*(?:\s+\[ *\d+%\])?$)", re.M)  # what `head` lets through of tests that failed
_A_PIPE = re.compile(r"(?<![|>])\|(?!\|)")
OWN_END_S = 10  # behind the time that a `timeout` in the command names, so that it can end its program and the rest of the line can still run
KEPT = 8  # last commands that the shell remembers: 7 parts was the longest pipe in those 7,183 commands. One with more parts gets no names
# What a command is called stands at its beginning. One that carries a whole file (`<<'EOF'`) would otherwise be written down with it.
_CHARS = 300
_LONGEST = 128 * 1024  # bytes of one argument, for Linux

# `_kvdeck_c CODES... $_` runs before each command and says how the one before it ended; `_kvdeck_l` is a ring of the last commands. It writes
# each kind of end once, so a loop does not fill the file. A loop in the shell itself gets 0.05 ms slower for each command in it.
# The names of the test programs are broken up (`j''est`): this text stands in the list of programs, and `pkill -f '[j]est'` in the command ended its own shell.
_SHELL = (
    f"_kvdeck_i=(0) _kvdeck_l=({'- ' * KEPT}) _kvdeck_w=('');"
    "_kvdeck_c(){ case $#:$1:${_kvdeck_l[_kvdeck_i]} in " + "|".join(f"2:0:*{w[0]}''{w[1:]}*" for w in _MAY_BE_A_TEST.pattern.split("|")) + ");;2:0:*)! :;esac&&{ "
    "local IFS=' ' n=$(($#-1)) a r;a=(\"${_kvdeck_l[@]:_kvdeck_i+1}\" \"${_kvdeck_l[@]:0:_kvdeck_i+1}\");IFS=$'\\037';"
    "r=\"${*:1:n}\"$'\\036'\"${a[*]: -n}\"$'\\035';[[ ${_kvdeck_w[0]} = *\"$r\"* ]]||{ _kvdeck_w[0]+=$r;[[ ! -e FILE ]]||builtin printf %s \"$r\" 2>/dev/null >>FILE;};};"
    f"_kvdeck_l[_kvdeck_i=(_kvdeck_i+1)%{KEPT}]=${{BASH_COMMAND:0:{_CHARS}}};}};"
    "_kvdeck_e(){ _kvdeck_c \"$@\";[[ ! -e FILE ]]||builtin printf E 2>/dev/null >>FILE;};"
    "if OLD&&[[ -z $(trap -p EXIT DEBUG) ]];then trap '_kvdeck_c \"${PIPESTATUS[@]}\" \"${_-}\"' DEBUG;"
    "trap '_kvdeck_e \"${PIPESTATUS[@]}\" \"${_-}\"' EXIT;fi;"
)


def _bare(command: str) -> str:
    """Without quoted text and without text for a program."""
    return _QUOTED.sub("''", _TEXT.sub(r"\3", command))


def words_of(command: str) -> list[str]:
    """The program and its arguments, without what stands before it: `A=1 timeout 60 python -m pytest x` is `pytest x`."""
    line = command.split("\n")[0]
    try:
        words = shlex.split(line)
    except ValueError:  # cut, or a quote that ends on a later line
        words = line.split()
    while words:
        w = words[0]
        name = w.rpartition("/")[2]
        if name == "command" and words[1:2] in (["-v"], ["-V"]):  # it asks whether there is such a program
            return words
        if re.match(r"\w+=", w) or name in _BEFORE_IT or w.startswith("("):
            words = words[1:] if not w.startswith("(") or w == "(" else [w.lstrip("("), *words[1:]]
        elif name == "timeout":
            words = words[1:]
            while words and (words[0].startswith("-") or re.fullmatch(r"[\d.]+[smhd]?", words[0])):
                words = words[2:] if words[0] in ("-k", "-s", "--signal", "--kill-after") else words[1:]
        elif name in _RUNS_IT and words[1:2] == ["run"]:
            words = words[2:]
        elif re.fullmatch(r"python[\d.]*w?", name):
            rest = words[1:]
            while rest and rest[0].startswith("-") and rest[0] not in ("-m", "-c", "-"):
                rest = rest[2:] if rest[0] in ("-X", "-W") else rest[1:]
            if rest[:1] == ["-m"] and len(rest) > 1:
                return rest[1:]
            return [name, *rest]
        else:
            return [name, *words[1:]]
    return []


def _program(command: str) -> str:
    words = words_of(command)
    if not words:
        return ""
    if words[0].startswith("python"):
        return " ".join(words[:2])
    if words[0] in _TWO_WORDS:
        rest = words[1:]
        while rest and rest[0].startswith("-"):  # `git -C folder status`
            rest = rest[2 if rest[0] in ("-C", "-c") else 1 :]
        return " ".join([words[0], *rest[:1]])
    return words[0]


def is_a_test(command: str) -> bool:
    words = [w for w in words_of(command) if not re.match(r"\d?[<>]", w)]
    return bool(words) and _TESTS.fullmatch(" ".join(words[:3])) is not None or bool(words) and _TESTS.fullmatch(words[0]) is not None


def is_an_answer(program: str, code: int) -> bool:
    """Codes that are no failure: `grep` found nothing, `diff` found a difference."""
    return code == 1 and program in _READS | _COMPARES | _ASKS


def is_no_failure(exit_of: str) -> bool:
    """The same from the words that the model got."""
    return exit_of.endswith((_NO_MATCH, _DIFFERENT))


def _stops_reading(command: str) -> bool:
    """`head`, `grep -q`, `sed 5q`: the program before it may be cut off by that, and Python then ends with 1 or 120 although nothing was wrong."""
    words = words_of(command)
    if not words:
        return False
    if words[0] in _READS:
        return any(re.match(r"-\w*[qm]|--quiet|--silent|--max-count", w) for w in words[1:])
    return words[0] in ("head", "less", "more") or words[0] == "sed" and any(re.search(r"\dq|[/;]\s*q\b", w) for w in words[1:]) or words[0] == "awk" and "exit" in command


def longest_limit(command: str) -> int:
    """The seconds that a `timeout 580 ...` in the command gives to a program. 0: there is none."""
    each = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
    return max((int(float(n) * each[unit]) for n, unit in _LIMIT.findall(_bare(command))), default=0)


def out_of_memory() -> Optional[int]:
    """How often this system has ended a program because its memory was full, in containers and limited groups too. None: it does not say."""
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    return None


def as_given(text: str) -> str:
    """The line of a shell as the agent gave it, wherever the system shows it: that of this command, or of another one that runs beside it."""
    if "_kvdeck_i=(0) " not in text:
        return text
    begins = _SHELL[: _SHELL.index("FILE")]
    # Where `ps` cuts its lines, often at 80 characters, the end is missing, and nobody can tell which command stood behind it
    cut = lambda m: "…" if begins.startswith(m[0]) or m[0].startswith(begins) else m[0]  # noqa: E731  # and not the text of this file
    return re.sub(r"_kvdeck_i=\(0\) .*", cut, re.sub(r"_kvdeck_i=\(0\) .*?' EXIT;fi;", "", text))


@dataclass(frozen=True)
class _End:
    """How one pipe ended, or one command alone."""

    codes: tuple[int, ...]
    names: tuple[str, ...]  # what each part was, "" where nobody can tell


@dataclass(frozen=True)
class Codes:
    code: int  # that of the program that matters. 0: nothing that matters failed
    shell: int  # what the shell itself gave back
    whose: str = ""  # for the reader, as "pytest" or "grep: no match". Empty: there is only one it can be, or nobody can tell
    failed: bool = False  # not for `grep` without a hit
    tests: Optional[bool] = None  # did all tests in it end well? None: there were none, or nobody can tell
    unsure: bool = False  # a test may have failed, or `head` has cut it off

    @property
    def shown(self) -> str:
        return f"exit={self.code}" + (f" ({self.whose})" if self.whose else "")

    def as_result(self) -> dict[str, Any]:
        """The fields that a tool gives back."""
        return {"exit_code": self.code, "exit_of": self.whose, "failed": self.failed, "tests_passed": self.tests, **({"shell_exit_code": self.shell} if self.shell != self.code else {})}


class Watch:
    """`w = Watch(command)`, then `Popen(["bash", "-lc", w.line])`, and `w.over(its code, what it printed)` once it has ended.

    Only a line with a pipe, or with tests and something else in it, is watched: of all others the shell's own code is the right one."""

    def __init__(self, command: str) -> None:
        self.command = self.line = command
        self._file = ""
        self._full = out_of_memory()
        bare = _bare(command).strip()
        if _LEAVE_IT.search(command) or not (_A_PIPE.search(bare) or _MAY_BE_A_TEST.search(bare) and re.search(r"[;&|\n]", bare)):
            return
        try:
            fd, self._file = tempfile.mkstemp(prefix="kvdeck_ends_")
            os.close(fd)
        except OSError:  # no room: then as without it
            return
        # bash 3 (macOS) loses PIPESTATUS by a trap, and before bash 5 `exec nosuch` ends with 0 behind one: there such a command is left alone
        fits = f"[ $BASH_VERSINFO -ge {5 if 'exec' in command else 4} ]" if "PIPESTATUS" in command or "exec" in command else ":"
        self.line = _SHELL.replace("OLD", fits).replace("FILE", shlex.quote(self._file)) + command
        if len(os.fsencode(self.line)) >= _LONGEST:
            self.line = command
            self.forget()

    def clean(self, text: str) -> str:
        """The shell quotes a line that it cannot read, and `ps` shows it whole."""
        return as_given(text)

    def over(self, shell: int, printed: str = "", cut_off: bool = False) -> Codes:
        """Whose code it is. `cut_off`: KVDeck ended the command. The file goes away here, and a shell that outlives this does not make it anew."""
        said = ""
        if self._file:
            with contextlib.suppress(OSError):
                said = Path(self._file).read_bytes().decode("utf-8", "replace")
            self.forget()
        full = self._full is not None and (out_of_memory() or 0) > self._full
        return read(self.command, shell, said, printed, full, cut_off)

    def forget(self) -> None:
        if self._file:
            with contextlib.suppress(OSError):
                os.unlink(self._file)
        self._file = ""


def _norm(text: str) -> str:
    return re.sub(r"\\\n|\s+", "", text)


def _in_line(line: str, parts: Sequence[str]) -> bool:
    """Whether the commands stand in the line like this, with `|` between them. Without spaces: the shell writes them a little differently."""
    at = line.find(parts[0])
    while at >= 0:
        end = at + len(parts[0])
        for before, part in zip(parts, parts[1:]):
            if len(before) > _CHARS / 2:  # its end was not written down
                end = line.find(f"|{part}", end)
            elif not line.startswith(f"|{part}", end):
                end = -1
            if end < 0:
                break
            end += 1 + len(part)
        else:
            return True
        at = line.find(parts[0], at + 1)
    return False


def _names(line: str, parts: Sequence[str], n: int) -> Optional[tuple[str, ...]]:
    """What the parts of a pipe with `n` parts were. `parts`: the last commands that this shell began. Only if they stand so in the line are they
    its parts: `(cd a; b) | c` has begun only `c` here, and the command before it had nothing to do with it. None: they are not."""
    each = [_norm(p) for p in parts]
    if len(each) == n and all(each) and _in_line(line, each):
        return tuple(parts)
    return None


def _one_of_two(line: str, part: str) -> tuple[str, str]:
    """`(cd a; b) | part` or `part | while read x; do ...`: which of the two it is."""
    p = re.escape(_norm(part))
    behind, before = re.search(rf"(?<!\|)\|{p}", line), re.search(rf"{p}\|(?!\|)", line)
    return ("", part) if behind and not before else (part, "") if before and not behind else ("", "")


def _alone(command: str, part: str) -> bool:
    """Whether a command stands in the line by itself, not in a pipe: while a pipe is begun, the shell still has the code of what was before it. Not
    in front of `( )` either: what that gives cannot be told from its code. Of a long one only the beginning is known: no pipe may follow at all."""
    letters = _norm(part)
    ends_here = r"(?=\s*(?:[;)}]|&(?!>)|\|\||\n|\Z|#))(?![;&|\s]*\()" if len(part) < _CHARS else r"(?![\s\S]*(?<![|>])\|(?!\|))"
    text = command.replace("\\\n", " ").replace("|&", "2>&1|")
    begins_here = re.compile(r"(?:\A|[;&({)!\n]|\|\||\b(?:then|do|else|elif|if|while|until|time)\s)\s*\Z")
    return bool(letters) and any(begins_here.search(text[: m.start()]) for m in re.finditer(r"\s*".join(map(re.escape, letters)) + ends_here, text))


def _ends(command: str, said: str) -> tuple[list[_End], bool]:
    """What the shell has written down, and whether it came to its end."""
    out: list[_End] = []
    line = _norm(command.replace("|&", "2>&1|"))
    for row in said.split("\x1d"):
        head, sep, tail = row.partition("\x1e")
        if not sep:
            continue
        try:
            codes = tuple(int(c) for c in head.split("\x1f"))
        except ValueError:
            continue
        parts = tail.split("\x1f") if tail else []
        if len(codes) == 1:
            if parts and _alone(command, parts[0]) and not _in_background(line, parts[0]):  # else it is a part of a pipe that is just being begun, or of the shell's own files (`.bash_logout`)
                out.append(_End(codes, (parts[0],)))
        elif names := _names(line, parts, len(codes)):
            out.append(_End(codes, names))
        elif not out or out[-1].codes != codes:  # else it is said once more, while the next pipe is begun
            out.append(_End(codes, _one_of_two(line, parts[-1]) if len(codes) == 2 and parts else ("",) * len(codes)))
    return out, said.endswith("E")


def _ended(code: int, full: bool) -> str:
    """Why a program was ended from outside, if its code says so."""
    if code in (137, -9):
        return "ended by the system, the memory was full" if full else "killed, signal 9"
    if code in (134, 135, 139, -6, -7, -11):
        return f"crashed, {signal.strsignal(code - 128 if code > 0 else -code) or 'by a signal'}"
    return ""


def _said(name: str, code: int, full: bool = False, long: bool = False) -> str:
    """One part for the reader. `long`: with the last file that it names, where the same program stands in the line more than once."""
    program = _program(name) or "a part of the pipe before the last"
    if long and (more := [w for w in words_of(name if len(name) < _CHARS else name.rpartition(" ")[0])[1:] if re.search(r"\w[/.:]\w|^\$|^\d+$", w) and "=" not in w and w not in ("/dev/null", *program.split()) and not re.match(r"-|\d?[<>&]", w)]):
        program = f"{program} {more[-1] if len(more[-1]) <= 80 else '...' + more[-1][-77:]}"
    if code == 1 and _program(name) in _READS:
        return f"{program}{_NO_MATCH}"
    if code == 1 and _program(name) in _COMPARES:
        return f"{program}{_DIFFERENT}"
    if why := _ended(code, full):
        return f"{program}: {why}"
    if code == 124 and (limit := longest_limit(f"{name} ")):
        return f"{program}: ended by the `timeout` in the command after {limit} s"
    return program


def _cut_by(end: _End, i: int, lines: Optional[int]) -> str:
    """The program behind part `i`, if that stopped reading and so may have ended it. `lines`: what the last part printed at most.
    In `python x | grep y | head -3` it is `head` too: `grep` was cut off by it, and then nobody read what Python wrote."""
    code, j = end.codes[i], i + 1
    if code not in (1, 120, 141) and (_program(end.names[i]), code) not in _CUT_OFF:
        return ""
    while j + 1 < len(end.codes) and not _stops_reading(end.names[j]) and (end.codes[j] == 141 or end.codes[j] in (1, 120) and _program(end.names[j]) not in _READS):
        j += 1
    behind = end.names[j]
    if not _stops_reading(behind):
        return ""
    if code != 141 and lines is not None and j == i + 1 and j + 1 == len(end.codes) and _program(behind) == "head":
        most = re.search(r"\s-(?:n\s*|-lines[= ])?(\d+)", behind)
        if lines < (int(most[1]) if most else 10):  # it has read everything
            return ""
    return _program(behind)


def _may_miss(command: str, code: int) -> bool:
    """`find / -name x 2>/dev/null | head`: whoever throws the messages away knows that some places cannot be read. In 3,009 recorded commands
    that was the reason of fewer than 20 codes, none of which mattered. For a program that does something it stays a failure.
    `xargs grep x` gives 123 if one of its calls found nothing."""
    if code == 123 and _program(command) == "xargs" and re.search(r"\b(?:[efz]?grep|rg)\b", command):
        return True
    return _program(command) in _LOOKS and re.search(r"(?:2|&)>\s*/dev/null", command) is not None


def _only_asks(command: str) -> bool:
    """`for f in *; do [ -f $f ] && echo $f; done | head`: the loop gives the 1 of its last `[`, and nobody can tell it from a failure. With tests in it, it counts."""
    return re.search(r"\b(?:[efz]?grep|rg|diff|cmp|test|which)\s|\[", _bare(command)) is not None and not _hides_tests(command, ())


def _in_background(line: str, part: str) -> bool:
    """Whether a command goes on behind the shell (`pytest &`). The shell has no code of it then, and shows that of the command before."""
    return re.search(re.escape(_norm(part)) + r"&(?![&>])", line) is not None


def _hides_tests(command: str, ends: Sequence[_End]) -> bool:
    """Whether tests stand in the line of which the shell has written nothing: in `( )`, or not reached."""
    seen = {_norm(n) for e in ends for n in e.names if n}
    return any(is_a_test(part) and not any(_norm(part).startswith(n[: _CHARS // 2]) for n in seen) for part in re.split(r"[;|\n()`{}]|(?<![<>])&(?!>)", _TEXT.sub(r"\3", command.replace("|&", "2>&1|"))))


def read(command: str, shell: int, said: str, printed: str = "", full: bool = False, cut_off: bool = False) -> Codes:
    """`said`: what the shell wrote down. `printed`: the output, which shows whether `head` got all that it could take. `full`: a program was ended
    for memory meanwhile. `cut_off`: the command did not come to its end."""
    if not said:  # it was not watched, or the shell itself was ended at once
        alone = not re.search(r"[;&|\n]", _bare(command).strip())
        program = _program(command) if alone else ""
        answer = is_an_answer(program, shell)
        why = "" if cut_off else _ended(shell, full)
        named = program and not cut_off and (answer or why or shell == 124 and longest_limit(command))
        return Codes(shell, shell, _said(command, shell, full) if named else why, shell != 0 and not answer, shell == 0 if is_a_test(command) and alone and not cut_off else None)

    ends, done = _ends(command, said)
    lost: list[tuple[str, int]] = []  # what failed and the shell does not say by its own code
    maybe: list[tuple[str, int, str]] = []  # tests that failed or were only cut off
    tests: list[bool] = []
    for end in ends:
        for i, (code, name) in enumerate(zip(end.codes, end.names)):
            last, test = i + 1 == len(end.codes), is_a_test(name)
            if not last and (reader := _cut_by(end, i, printed.count("\n"))) and not (test and _FAILED.search(printed)):
                if test:
                    maybe.append((name, code, reader))
                continue
            if test:
                tests.append(code == 0)
            if not name and not last and code == 1 and _only_asks(command):
                continue
            if code and code != (0 if last else 141) and not _may_miss(name, code) and not is_an_answer(_program(name), code) and (test or not last) and (name, code) not in lost:
                lost.append((name, code))
    passed = False if not all(tests) else True if tests and not maybe and done and not cut_off and not _hides_tests(command, ends) else None

    final = ends[-1] if done and ends else None
    name = final.names[-1] if final and final.codes[-1] == shell else ""
    if shell and final and not name and shell in final.codes:  # with `pipefail`
        name = final.names[max(i for i, c in enumerate(final.codes) if c == shell)]
    answer = is_an_answer(_program(name), shell)
    often = [_program(n) for e in ends for n in e.names if n]
    well = {n for e in ends for n, c in zip(e.names, e.codes) if n and not c}
    say = lambda n, c: _said(n, c, full, often.count(_program(n)) > 1) + (", in one of its runs" if n in well else "")  # noqa: E731  # tests, a repair, the same tests
    listed = lambda each, by: by.join(dict.fromkeys(each))  # noqa: E731
    if shell and not (answer and lost):
        first = _said(name, shell, full) if name else "" if cut_off else _ended(shell, full)
        before = listed((f"{say(n, c)} gave {c}" for n, c in lost if n != name), " and ")
        return Codes(shell, shell, "; ".join(filter(None, [first, before and f"before that {before}"])), not answer, passed, bool(maybe))
    if lost:
        lost.sort(key=lambda x: not is_a_test(x[0]))
        code = lost[0][1]
        return Codes(code, shell, listed((say(n, c) + (f" gave {c}" if c != code else "") for n, c in lost), "; "), True, passed, bool(maybe))
    if maybe:
        name, code, reader = maybe[0]
        what = "was cut off, because" if code == 141 else f"gave {code}, perhaps only because"
        return Codes(shell, shell, f"{_said(name, 0)} {what} {reader} stopped reading", False, None, True)
    return Codes(shell, shell, _said(name, shell, full) if shell and name else "", shell != 0 and not answer, passed)


def shown(result: Mapping[str, Any]) -> str:
    """`exit=1 (pytest)`, from what a tool gave back, for the person."""
    return f"exit={result.get('exit_code', 0)}" + (f" ({result['exit_of']})" if result.get("exit_of") else "")

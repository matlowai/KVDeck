"""What a command says by its words, for the coding agent that runs without a question for each one (`agent_runs`).

`harm`: the harm that a model does by mistake and that Undo does not take back: it deletes or writes outside the project, empties a folder named by a
variable that may be empty, takes the rights of the administrator, installs for the whole computer, ends programs that it did not start, or throws away
what only Git still has. Temporary folders are free for everybody.
`only_looks`: whether a command changes nothing, by what it calls.

Both read the words of the command line. What a script does, or code that is handed to `python3 -c`, is not looked at.
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator, NamedTuple, Optional

from kvlink.project_python import surroundings

_ODD = re.compile(r"(?<!\\)((?:\\\\)*)\\\n")  # a \ that joins two lines, not the second one of `\\`
_OPENS = re.compile(r"<<(-?)[ \t]*((?:'[^']*'|\"[^\"]*\"|\\.|[^\s;&|<>()'\"\\])+)")  # `<<EOF`, `<<-'EOF'`
_QUOTED = re.compile(r"\$'(?:[^'\\]|\\.)*'|'[^']*'", re.S)
_PIECE = re.compile(r"""((?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|\$\((?:[^()]|\([^()]*\))*\)|[<>]&|&>|>\||[^;&|\n'"\\]|['"\\])+)(&&|\|\||[;&|\n])?""", re.S)
_TOKEN = re.compile(r"""\d*>>?\|?|<|(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|\$\((?:[^()]|\([^()]*\))*\)|`[^`]*`|[^\s<>'"\\])+""", re.S)
_SET = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
_VARIABLE = re.compile(r"\$(?:([A-Za-z_]\w*)|\{([A-Za-z_]\w*)\})")
_BEFORE = frozenset("then do else if while until ! { ( time nohup exec command builtin env nice stdbuf xargs timeout".split())
_SHELLS = frozenset("sh bash zsh dash ksh".split())
_AS_ADMIN = frozenset("sudo doas su pkexec run0".split())
_ALL_ARE_CHANGED = frozenset("mv touch mkdir tee truncate chmod chown chgrp ln mkfifo".split())
_LAST_IS_WRITTEN = frozenset("cp install rsync".split())
_FOR_EVERYBODY = re.compile(
    r"(?:apt|apt-get|dnf|yum|zypper|apk|snap|flatpak|brew|port|choco|winget)\s+(?:\S+\s+)*?(?:install|remove|purge|uninstall|upgrade|add|del)\b|pacman\s+-[SRU]|"
    r"(?:npm|pnpm)\s+(?:\S+\s+)*?(?:install|i|add|uninstall|remove|rm|link)\s(?:.*\s)?(?:-g|--global)\b|(?:npm|pnpm)\s+(?:-g|--global)\s|yarn\s+global\s|"
    r"(?:cargo|go|gem|pipx)\s+install\b|uv\s+(?:tool\s+install|pip\s+install\s(?:.*\s)?--system)\b")
_GIT_LOSES = re.compile(r"git\s+(?:-[cC]\s+\S+\s+)*(?:stash\s+(?:drop|clear)|reflog\s+(?:expire|delete)|filter-(?:branch|repo)|update-ref\s+-d|gc\s(?:.*\s)?--prune=(?:now|all))\b")
_STOPS = re.compile(r"(?:(?:shutdown|reboot|poweroff|halt|mkfs(?:\.\w+)?)\b|crontab\s+(?!-l)|systemctl\s+(?:--\S+\s+)*(?!(?:status|list-\S+|show|cat|is-\S+)\b)\w)")


class _Text(NamedTuple):
    """A text that a program gets (`<<EOF`), by place: the sign, the end of its word, the first and the last letter, the end of the line that closes it."""
    at: int
    opened: int
    begins: int
    ends: int
    over: int
    quoted: bool


def as_a_shell(s: str) -> tuple[list[tuple[int, int, str]], list[_Text], bool]:
    """What a shell does not read as a command: comments and joined line ends, as cuts, and the texts for programs. And whether it waits for the rest."""
    cuts: list[tuple[int, int, str]] = []
    texts: list[_Text] = []
    waiting: list[tuple[re.Match[str], str]] = []
    inside: list[str] = []  # what is open: " for a text, ( for commands, + for a sum (`$((1 << 3))`: two of them), [ for `$[1 << 3]`
    i, end, in_a_word = 0, len(s), -1  # the last: right behind a `\ `, a `\;` or a joined word, where # begins no comment
    while i < end:
        now, c = inside[-1] if inside else "", s[i]
        if c == "\\":
            if s[i + 1:i + 2] == "\n":
                cuts.append((i, i + 2, ""))
            if s[i + 1:i + 2] != "\n" or i == in_a_word or i and s[i - 1] not in " \t\n;&|()":  # the word goes on behind a joined line end
                in_a_word = i + 2
            i += 2
        elif c == "$" and s.startswith(("$((", "$[", "$("), i) and now not in ("+", "["):
            opens = "++" if s.startswith("$((", i) else s[i + 1]
            inside.extend(opens)
            i += 1 + len(opens)
        elif now == '"' or now == "[":
            if c == ('"' if now == '"' else "]"):
                inside.pop()
            i += 1
        elif now == "+":
            if c in "()":
                inside.append("+") if c == "(" else inside.pop()
            i += 1
        elif m := _QUOTED.match(s, i):
            i = m.end()
        elif c == "'":
            return cuts, texts, True
        elif c == "#" and i != in_a_word and (i == 0 or s[i - 1] in " \t\n;&|()"):
            to = s.find("\n", i)
            cuts.append((i, i := end if to < 0 else to, ""))
        elif s.startswith("<<<", i):
            i += 3
        elif m := _OPENS.match(s, i):
            waiting.append((m, re.sub(r"\\(.)|['\"]", r"\1", m[2])))
            i = m.end()
        elif c == "\n" and waiting:
            for m, word in waiting:
                begins = at = i + 1
                while at <= end:
                    to = s.find("\n", at)
                    to = end if to < 0 else to
                    line = s[at:to].lstrip("\t") if m[1] else s[at:to]
                    if line == word or now == "(" and line.startswith(f"{word})"):
                        i = to - len(line) + len(word)
                        break
                    at = to + 1
                else:
                    return cuts, [*texts, _Text(m.start(), m.end(), begins, end, end, word != m[2])], True
                texts.append(_Text(m.start(), m.end(), begins, max(begins, at - 1), i, word != m[2]))
            waiting = []
        else:
            if s.startswith("((", i):
                inside.extend("++")
                i += 1
            elif c in '"(':
                inside.append(c)
            elif c == ")" and now == "(":
                inside.pop()
            i += 1
    return cuts, texts, bool(inside or waiting) or i > end


def _cut(s: str, cuts: list[tuple[int, int, str]]) -> str:
    out, at = [], 0
    for a, b, new in sorted(cuts):
        if a >= at:
            out += [s[at:a], new]
            at = b
    return "".join([*out, s[at:]])


def waits(text: str, loops: bool = True) -> bool:
    """Does a shell wait for more of this line? `loops`: also behind `for f in *; do`. Other shells than bash and sh have short forms without `done`."""
    cuts, texts, more = as_a_shell(text)
    bare = re.sub(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'", "''", _cut(text, [*cuts, *((t.begins, t.over, "") for t in texts)]), flags=re.S)
    begun, done = (len(re.findall(rf"(?:^|[;&|\n({{]|\b(?:do|then|else)\s)\s*(?:{words})\b", bare)) for words in ("for|while|until|if|case|select", "done|fi|esac"))
    return more or loops and begun > done or bool(re.search(r"(?:&&|\|\|?)\s*$", bare))


def without_texts(command: str) -> str:
    """Without the texts that are only written into a file (`cat > page.html <<'EOF'`). What a shell or a program gets that way stays."""
    cuts = []
    for t in as_a_shell(command)[1]:
        first = re.split(r"&&|\|\||[;|(]", command[command.rfind("\n", 0, t.at) + 1:t.at])[-1].split()
        if first and os.path.basename(first[0]) in ("cat", "tee") and not re.search(r"\|\s*\S", command[t.opened:t.begins]) and (t.quoted or not re.search(r"\$\(|`", command[t.begins:t.ends])):
            cuts += [(t.at, t.opened, " "), (t.begins - 1, t.over, "")]
    return _cut(command, cuts)


def harm(command: str, root: Path) -> str:
    """Why this one is asked about all the same, in words for the person. Empty: nothing of the kind is to be seen."""
    cuts, texts, _ = as_a_shell(command)
    for t in texts:
        line, rest = command[command.rfind("\n", 0, t.at) + 1:t.at], command[t.opened:t.begins]
        to_a_shell = re.search(r"(?:^|[\s;&|/])(?:ba|z|da|k)?sh(?:\s+-\S+)*\s*$", line) or re.search(r"\|\s*(?:\S*/)?(?:ba|z|da|k)?sh\b", rest)
        cuts += [(t.at, t.opened, " "), (t.begins - 1, t.over, "\n" + _ODD.sub(r"\1", command[t.begins:t.ends]) if to_a_shell else "")]
    here = Path(os.path.realpath(root))
    return next(_look(_cut(command, cuts), here, here, {}, 0), "")


def _look(text: str, root: Path, folder: Optional[Path], known: dict[str, Optional[str]], depth: int) -> Iterator[str]:
    """`folder`: where it runs; None if that is not known. `known`: variables that the command sets itself; None: set, and not to a text that stands here."""
    if depth > 4:
        return
    folders: list[Optional[Path]] = []
    for part, _ in _PIECE.findall(text):
        for inner in re.findall(r"\$\(((?:[^()]|\([^()]*\))*)\)|`([^`]*)`", re.sub(r"'[^']*'", "", part)):
            yield from _look(inner[0] or inner[1], root, folder, dict(known), depth + 1)
        words = _TOKEN.findall(part.strip().lstrip("({ "))
        behind = False  # behind `xargs`, `env` and the like, with options of their own
        while words and (words[0] in _BEFORE or _SET.fullmatch(words[0]) or behind and words[0].startswith("-")):
            if m := _SET.fullmatch(words[0]):
                value = _said(m[2], known)
                known[m[1]] = tempfile.gettempdir() + "/it" if "mktemp" in m[2] else value if value and "$" not in value and "`" not in value else None if value else ""
            behind = behind or words[0] in ("xargs", "env", "nice", "stdbuf", "timeout", "command", "time")
            words = words[2:] if words[0] == "timeout" and len(words) > 1 and not words[1].startswith("-") else words[1:]
        if not words:
            continue
        if words[0] == "for" and len(words) > 1:
            known[words[1]] = None
            continue
        args, to = [], []
        it = iter(words[1:] if not re.match(r"\d*[<>]", words[0]) else words)
        for w in it:
            if re.fullmatch(r"\d*>>?\|?", w):
                to.append(next(it, ""))
            elif w == "<":
                next(it, "")
            elif w.startswith("#"):
                break
            else:
                args.append(w.rstrip(")") if w.count(")") > w.count("(") else w)
        first = os.path.basename(_said(words[0], known))
        said = " ".join([first, *(_said(a, known) for a in args)])
        for w in to:
            if not re.fullmatch(r"&(?:\d+|-)", w) and (place := _outside(w, root, folder, known)):
                yield f"It writes {place}, which is outside of the project."
        if first in _AS_ADMIN:
            yield f"It runs with the rights of the administrator ({first})."
        if part.strip().startswith("("):
            folders.append(folder)
        if first in ("cd", "pushd", "popd"):
            where = _said(next((a for a in args if not a.startswith("-") or a == "-"), "~"), known)
            folder = None if folder is None or first == "popd" or "$" in where or where == "-" else Path(os.path.realpath(folder / os.path.expanduser(where)))
        if (first in _SHELLS and "-c" in args or first == "eval") and args:
            code = args[args.index("-c") + 1:][:1] if first in _SHELLS else args
            yield from _look(" ".join(_said(c, {}) for c in code), root, folder, dict(known), depth + 1)
        names = [a for a in args if not re.match(r"['\"]?-", a)]
        if first in ("rm", "rmdir", "shred", "unlink") or first == "find" and re.search(r"\s-(?:delete|exec(?:dir)?\s+rm)\b", said):
            yield from _deletes(first, args, names, root, folder, known)
        elif first in _ALL_ARE_CHANGED or first == "sed" and re.search(r"\s-(?:[a-zA-Z]*i|-in-place)", said):
            names = names[1:] if first in ("chmod", "chown", "chgrp", "sed") else names[-1:] if first == "ln" else names
            yield from (f"It changes {place}, which is outside of the project." for a in names if (place := _outside(a, root, folder, known)))
        elif first in _LAST_IS_WRITTEN and len(names) > 1 and ":" not in names[-1]:
            if place := _outside(names[-1], root, folder, known):
                yield f"It writes {place}, which is outside of the project."
        elif first in ("curl", "wget", "tar", "unzip", "git", "dd"):
            goal = {"curl": r"\s(?:-[a-zA-Z]*o|--output(?:-dir)?)[\s=]*(\S+)", "wget": r"\s(?:-[a-zA-Z]*[OP]|--output-document|--directory-prefix)[\s=]*(\S+)",
                    "tar": r"\s-?[a-zA-Z]*x.*\s(?:-C|--directory)[\s=]*(\S+)", "unzip": r"\s-d\s*(\S+)", "git": r"\sclone\s.*\s([~/.]\S*)$", "dd": r"\sof=(\S+)"}[first]
            if (m := re.search(goal, said)) and m[1] != "-" and (place := _outside(m[1], root, folder, known)):
                yield f"It writes {place}, which is outside of the project."
        if _FOR_EVERYBODY.match(said) or _pip(words[0], said, text, root):
            yield "It installs for your whole account or computer, not only in this project, and Undo does not reach that."
        if _GIT_LOSES.match(said):
            yield "It throws away work that only Git still has, and Undo does not reach that."
        if _STOPS.match(said):
            yield f"It changes how your computer runs ({first})."
        if first in ("kill", "pkill", "killall", "fuser") and not _its_own(first, [_said(a, known) for a in args], behind):
            yield "It ends programs that this agent did not start, or KVDeck cannot tell which."
        if part.count(")") > part.count("(") and folders:
            folder = folders.pop()


def _said(word: str, known: dict[str, Optional[str]]) -> str:
    """A word without its quotes, with the variables that are known."""
    if re.fullmatch(r"'[^']*'", word):  # not `'-'o'x''
        return word[1:-1]
    if "$" in word:
        values = {"HOME": str(Path.home()), "TMPDIR": tempfile.gettempdir(), "PWD": ".", **{k: v for k, v in known.items() if v}}
        word = _VARIABLE.sub(lambda m: values.get(m[1] or m[2], m[0]), word)
    return re.sub(r"\\(.)|['\"]", r"\1", word)


def _outside(word: str, root: Path, folder: Optional[Path], known: dict[str, Optional[str]], delete: bool = False) -> str:
    """The place, as it is called there, if it lies neither in the project nor in a temporary folder. Empty also if nobody can tell."""
    name = _said(word, known)
    if not name or "$" in name or "`" in name or folder is None and not name.startswith(("/", "~")):
        return ""
    fixed = re.split(r"[*?\[{]", name)[0]
    with contextlib.suppress(OSError, ValueError):
        place = Path(os.path.realpath((folder or root) / os.path.expanduser(fixed)))
        if place == root or root in place.parents or re.fullmatch(r"/dev/(?:null|zero|stdout|stderr|tty|fd/\d+)|/proc/self/fd/\d+", os.path.normpath(fixed or ".")):
            return ""
        for temp in {os.path.realpath(t) for t in ("/tmp", "/var/tmp", "/dev/shm", tempfile.gettempdir())}:
            if Path(temp) in place.parents or place == Path(temp) and not delete:
                return ""
        return name[:120]
    return ""


def _deletes(first: str, args: list[str], names: list[str], root: Path, folder: Optional[Path], known: dict[str, Optional[str]]) -> Iterator[str]:
    if first == "find":
        names = names[:next((i for i, a in enumerate(args) if a.startswith("-")), len(args))]
    whole = first in ("find", "rmdir") or any(re.match(r"-[a-zA-Z]*[rR]|--recursive", a) for a in args)
    for a in names:
        name = _said(a, known)
        m = _VARIABLE.match(name)
        if whole and m and name[m.end():].startswith("/") and known.get(m[1] or m[2], "") is not None:
            yield f"It deletes {name[:120]}. If {m[0]} is empty, that is a folder of your computer."
        elif place := _outside(a, root, folder, known, delete=True):
            yield f"It deletes {place}, which is outside of the project."
        elif whole and first == "rm" and folder is not None and "$" not in name and Path(os.path.realpath(folder / (re.sub(r"(?:^|(?<=/))\*$", "", name) or "."))) == root:
            yield "It deletes everything in the project."


def _pip(word: str, said: str, text: str, root: Path) -> bool:
    """`pip install` into the Python of the computer: none of a project is named or active here."""
    if not re.match(r"pip[\d.]*\s+(?:\S+\s+)*?(?:install|uninstall)\b|python[\d.]*\s+-m\s+pip\s+(?:\S+\s+)*?(?:install|uninstall)\b", said):
        return False
    inside = "/" in word or surroundings(root).get("VIRTUAL_ENV") or re.search(r"\bactivate\b|\bVIRTUAL_ENV=", text)
    return not (inside or re.search(r"\s(?:--target|-t|--prefix|--root|--dry-run|--help)\b", said))


def _its_own(first: str, args: list[str], behind: bool) -> bool:
    """Whether all programs that this ends were started from a shell of KVDeck. `kill %1` and `kill $!` can mean no others."""
    if first == "fuser":
        return not any(re.match(r"-[a-zA-Z]*k|--kill", a) for a in args)
    if first == "kill" and any(a in ("-l", "-L", "-0", "--list") for a in args):
        return True
    asked = [a for i, a in enumerate(args) if not re.fullmatch(r"-(?:\d+|(?:SIG)?[A-Z]{3,}\d?)|-s|--signal(?:=.*)?|--", a) and not (i and args[i - 1] in ("-s", "--signal"))]
    if first == "kill":
        pids = [a for a in asked if not re.fullmatch(r"%\S*|\$!", a)]
        return (bool(asked) or not behind) and all(a.lstrip("-").isdigit() and _ours(a.lstrip("-")) for a in pids)
    if any("$" in a for a in asked):
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        got = subprocess.run(["pgrep", *(["-x"] if first == "killall" else []), *(a for a in asked if a not in ("-e", "-q", "-w", "-v"))], capture_output=True, text=True, timeout=3)
        return got.returncode in (0, 1) and all(map(_ours, got.stdout.split()))
    return False


_started: dict[int, int] = {}  # sessions of the commands that KVDeck has run: number of the first program -> when that began


def started(pid: int) -> None:
    """KVDeck has begun a command, in a session of its own."""
    if stat := _stat(pid):
        _started[pid] = stat[3]


class Program(NamedTuple):
    above: int  # its parent
    group: int
    session: int
    start: int  # when it began, in ticks since the computer started
    over: bool  # it has ended, and only its parent has not looked yet


def _stat(pid: int) -> Optional[Program]:
    with contextlib.suppress(OSError, ValueError, IndexError):
        with open(f"/proc/{pid}/stat", "rb") as f:
            said = f.read().rpartition(b")")[2].split()
        return Program(int(said[1]), int(said[2]), int(said[3]), int(said[19]), said[0] == b"Z")
    return None


def _ours(pid: str) -> bool:
    """Whether a shell of KVDeck has started this program, or one above it. If those above have ended, its session or its group still tells it."""
    mark, at, seen = f"KVDECK_SHELL_OF={os.getpid()}".encode(), int(pid), set()
    if _stat(at) is None:
        return Path("/proc/self").exists() and not Path(f"/proc/{pid}").exists()  # it has ended already
    while at > 1 and at != os.getpid() and at not in seen and (stat := _stat(at)):
        seen.add(at)
        for first in stat[1:3]:
            leader = _stat(first)
            if first in _started and (leader is None or leader[3] == _started[first]):  # else the number belongs to another program now
                return True
        with contextlib.suppress(OSError):
            if mark in Path(f"/proc/{at}/environ").read_bytes().split(b"\0"):
                return True
        at = stat[0]
    return False


_LOOKS = frozenset("ls pwd which type whereis cat head tail wc file stat du df tree echo printf grep egrep fgrep rg cut diff cmp basename dirname realpath readlink "
                   "whoami uname id ps free nproc true false test [ cd find sort date sed git command".split())
# Long options also shortened, as the programs take them: `sort --out=a.txt`. `printf -v` and `test -v` run what stands in `a[$(...)]`.
_NOT_ONLY = {"find": r"\s-(?:delete|exec|ok|fprint|fls)", "sort": r"\s(?:-[a-zA-Z]*o|--o|--co)", "rg": r"\s--(?:pre|hostname-bin)\b", "date": r"\s(?:-s|--s|\d)",
             "tree": r"\s(?:-[a-zA-Z]*[oR]|--o)", "file": r"\s(?:-[a-zA-Z]*C|--co)", "printf": r"\s-v", "test": r"\s-v", "[": r"\s-v"}
_GIT_LOOKS = re.compile(r"git\s+(?!.*\s(?:--out|--ext|--op))(?:-C\s+\S+\s+|--no-pager\s+)*(?:(?:status|diff|log|show|rev-parse|ls-files|ls-tree|blame|describe|shortlog|cat-file|merge-base|rev-list)\b|"
                        r"grep\b(?!.*\s-(?:(?![ABCefm])\w)*O)|stash\s+(?:list|show)\b|branch(?:\s+(?:-[avr]+|--list|--all|--show-current))*\s*$|"
                        r"remote(?:\s+-v)?\s*$|tag(?:\s+(?:-l|--list))?\s*$|config\s+(?:--get|--list|-l)\b)")


_TO_THE_NET = re.compile(r"(?:/dev|~[+-])?/(?:tcp|udp)/[^/]*/[^/]*")  # bash itself connects: `cat < /dev/tcp/a.example/80`, also `cd /dev; cat < ~+/tcp/a.example/80`
_IN_QUOTES = re.compile(r"""\\.|\$['"]|'[^']*'|"(?:[^"\\]|\\.)*\"""", re.S)
# These say their version with `-v`. `pytest -v` runs the tests, and `cat a.sh | bash -v` runs a.sh.
_SAYS_VERSION = re.compile(r"node|npm|npx|pnpm|yarn|tsc|ruby|perl|php|lua|gcc|g\+\+|cc|clang|make|git|docker|python[\d.]* -V|pip[\d.]* -V|java -V|pytest -V|ssh -V|tmux -V")
# What writes, runs something, or becomes an option that nobody sees in the line: `sort ${HOME:+-o} a b`, `sort $no-o a b`, `sort {-o,a} b`, `sort $'-o' a b`. Or `ls ()(rm a)`. Not `$HOME`, `$?`, `{a,b}.py` and `--include=*.{a,b}`.
_MAKES_WORDS = re.compile(r"""[`>'"]|<[(<]|\$(?!(?!(?:IFS|_)\b)[A-Za-z_]\w*|\{(?!(?:IFS|_)\})\w+\}|[?$\#!\d]|[\s/.|;&,:}]|$)|(?:^|\s)(?:\{(?:\S*[{,}])?-|-[^\s=]*(?:\{|\$\{?[A-Za-z_\d!])|(?:\{(?:\S*,)?)?(?:\$(?:\{\w+\}|\w+|[?$\#!]))+[-{])|\(|[^\S \t\n]""")


# What a yes to read a hidden file covers until the answer ends: a list of what is allowed, not of what does harm. A word is plain, or in quotes as a whole.
_IN_QUOTES_WHOLE = r"""'[^']*'|"(?:[^"\\$`]|\\[^"])*\""""
_PLAIN_WORD = r"[\w./@%+=:,*?~^][\w./@%+=:,*?~^-]*"
_PLAIN = re.compile(rf"(?P<space>[ \t]+)|(?P<next>\|\||&&|[|;])|(?P<aside>2>&1|2>[ ]?/dev/null|<)(?=[ \t;|]|$)|(?P<word>{_PLAIN_WORD}|-[\w./@%+=:,*?-]*|{_IN_QUOTES_WHOLE})(?=[ \t;|]|&&|$)")
SHOWS = {  # program -> the options that it may have. None of these writes a file or starts a program. Not git: it starts what the settings of the project name
    "cat": r"-[nbsAETv]+", "head": r"-[qv]|-[nc]?\d+|-[nc]", "tail": r"-[qv]|-[nc]?\d+|-[nc]", "wc": r"-[lwcmL]+", "ls": r"-[\w]+", "echo": r"-.*", "cd": "", "pwd": "", "true": "",
    "cut": r"-[dfcb][\w,:.-]*", "sort": r"-[nrufVhb]+|-k[\d,.nr]+|-t[,:.]?", "diff": r"-[uUwbBqyNr\d]+", "cmp": r"-[bls]+", "stat": "", "file": "", "du": r"-[shabkm]+", "sed": "-n",
    **dict.fromkeys(("grep", "egrep", "fgrep"), r"-[a-zA-Z]*\d*|--(?:include|exclude|exclude-dir|color|context)=.*|--"), "rg": r"-[a-yA-Z]*\d*|--",
}


def reads_plainly(command: str) -> bool:
    """Whether this command does nothing but show something, in one of the few ways that we know. For a yes that holds on: a file goes out where a
    shell reads a line in another way than we do, so what is not known here asks again."""
    if "\n" in (line := command.strip(" \n")) or not only_looks(command):
        return False
    at, parts = 0, [[]]  # type: ignore[var-annotated]
    while at < len(line):
        if (m := _PLAIN.match(line, at)) is None:
            return False
        at = m.end()
        if m["next"]:
            parts.append([])
        elif m["word"]:
            parts[-1].append(m["word"])
    if not parts[-1] and len(parts) > 1 and line.endswith(";"):
        parts.pop()
    for program, *words in (part or [""] for part in parts):
        if program not in SHOWS or program != "echo" and any(w[1:2] == "-" for w in words if w[0] in "'\""):  # an option in quotes
            return False
        if not all(re.fullmatch(SHOWS[program], w) for w in words if w[0] == "-"):
            return False
        if any(re.search(r"/(?:dev|proc)\b|^['\"]?~[+-]", w) for w in words):  # `cat < /dev/tcp/a.example/80` connects, and `~+` is this folder
            return False
        if program in ("sort", "rg", "sed", "file", "diff") and any(w[0] in "*?" for w in words):  # that can stand for a file called `-oa.txt`
            return False
        if program == "sed" and (words[:1] != ["-n"] or len(words) < 2 or not re.fullmatch(r"(['\"]?)\d+(?:,\d+)?p\1", words[1])):
            return False
    return True


def only_looks(command: str) -> bool:
    """Whether each part of this command is known to change nothing. In doubt it is not."""
    cuts, _, more = as_a_shell(command)
    text = re.sub(r"(?<!\\)(?:\d?>&\d|(?:&|\d*)>{1,2}\s*/dev/null)(?=[ \t\n;|&]|$)", " ", _cut(command, cuts).strip(" \t\n"))
    # Without quotes, from left to right as a shell reads them: `"it's"; cat a > b; "it's"`. A sign that counts only outside of them becomes "." there.
    bare = _IN_QUOTES.sub(lambda m: "`" if m[0][0] == "$" else re.sub(r"\\.|(?<!\$)\(|[^\w$`(\[{}:-]" if m[0][0] == '"' else r"[^\w-]", ".", m[0].strip("'\"\\")), text)
    if more or not text or _MAKES_WORDS.search(bare):
        return False
    for part, _ in _PIECE.findall(text):
        words = _TOKEN.findall(part.strip())
        if not words:
            continue
        if any(a == "<" and _TO_THE_NET.fullmatch(_said(re.sub(r"\$(?:\w+|\{\w+\}|[?$#!])", "", b), {})) for a, b in zip(words, words[1:])):
            return False
        first, said = _said(words[0], {}), " ".join(re.sub(r"\s", "\0", _said(w, {})) or "\0" for w in words)  # each word stays one: `sed -n '1p ;w o' a`, `git -C '' rm log`
        if len(words) == 2 and re.fullmatch(r"[\w.+-]+", first) and (words[1] == "--version" or words[1] in ("-v", "-V") and _SAYS_VERSION.fullmatch(f"{first} -V" if words[1] == "-V" else first)):
            continue
        if first not in _LOOKS or first in _NOT_ONLY and re.search(_NOT_ONLY[first], said) or first == "git" and not _GIT_LOOKS.match(said):
            return False
        if first == "command" and not re.match(r"command\s+-[vV]\s", said) or first == "sed" and not re.fullmatch(r"sed\s+-n\s+\d+(?:,(?:\d+|\$))?p(?:\s+[^-\s]\S*)*", said):
            return False
    return True

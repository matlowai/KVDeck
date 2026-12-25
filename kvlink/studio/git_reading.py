"""Whether git only read in a shell command.

KVDeck can set files back, but not what git keeps: commits, the index, the stash, branches. So a command with git in it counts as
"changes something" unless every bit of it is understood and on the short lists below. Whatever is not understood is no reading.

What still counts as reading: `git status` and `git diff` may renew the times of files that git keeps in its index (never what is
staged), and git runs the programs that the person's own settings name for reading (a filter, `diff.external`, `core.fsmonitor`).
Not seen, as with every program: a program or a script in another language that calls git by itself. If it changes files, the watch
over the folder sees that.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# The word itself, not `.git`, `test_git.py`, `src/git/x.py` or `--git-dir`. Some systems do not tell GIT from git.
_GIT = re.compile(r"(?<![\w.-])git(?:\.exe)?(?![\w./@])", re.I)
_NAME = re.compile(r"[\w./+-]+")
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(?:\[.*?\])?\+?=")

# Words that can change what `git` means in the rest of the command, or that begin something that is not read here.
_OF_THE_SHELL = frozenset(
    ". alias bg bind break builtin caller case command compgen complete compopt continue coproc declare dirs disown do done elif else enable esac "
    "eval exec export false fc fg fi for function getopts hash help history if in jobs kill let local logout mapfile popd printf pushd read "
    "readarray readonly return select shift shopt source suspend then time times trap type typeset ulimit umask unalias unset until wait while { } [[".split()
) - {"false"}
_ONLY_TEXT = frozenset({"echo", "grep", "head", "tail", "wc", "cat"})  # they print, and run nothing

_LOOK = (
    "stat shortstat numstat dirstat summary name-only name-status patch no-patch patch-with-stat raw minimal patience histogram color no-color "
    "word-diff cached staged merge-base unified function-context ignore-all-space ignore-space-change ignore-space-at-eol ignore-blank-lines "
    "ignore-cr-at-eol find-renames find-copies no-renames diff-filter relative no-ext-diff no-textconv text binary exit-code quiet check no-index "
    "compact-summary abbrev full-index no-prefix"
)
_LOG = _LOOK + (
    " oneline graph decorate no-decorate all branches tags remotes format pretty date author committer grep since after until before max-count skip "
    "follow merges no-merges first-parent reverse abbrev-commit no-abbrev-commit topo-order date-order author-date-order left-right cherry-mark "
    "cherry-pick pickaxe-regex pickaxe-all invert-grep all-match regexp-ignore-case extended-regexp fixed-strings simplify-by-decoration "
    "full-history ancestry-path not count parents children cc root"
)
_LOOK_SHORT = r"[abcimpqrstuwzEFPR]|[nUMCB]?\d+%?|[MCnSGL]|[SG].+|L[\w,:/.+-]+"
_READING: dict[str, tuple[str, str]] = {  # the only options that are let through: the long ones, and a pattern for the short ones
    "status": ("short branch porcelain long show-stash untracked-files ignored no-renames find-renames ahead-behind no-ahead-behind column no-column",
               r"[sbvz]+|u(?:no|normal|all)?"),
    "diff": (_LOOK, _LOOK_SHORT),
    "show": (_LOG, _LOOK_SHORT),
    "log": (_LOG, _LOOK_SHORT),
    "rev-list": (_LOG, _LOOK_SHORT),
    "blame": ("porcelain line-porcelain show-email show-name show-number date since reverse first-parent ignore-rev root abbrev", r"[wlstpnfeMC]+|L|L[\w,:/.+-]+"),
    "grep": (
        "line-number ignore-case word-regexp count files-with-matches name-only files-without-match extended-regexp fixed-strings perl-regexp "
        "basic-regexp cached untracked no-index heading break show-function function-context and or not all-match max-depth max-count color no-color "
        "context after-context before-context only-matching text invert-match column recursive no-recursive quiet no-textconv full-name exclude-standard",
        r"[aceEFGhHiIlLnoPqrvwWpzABCm\d]+",
    ),
    "ls-files": ("cached deleted modified others ignored stage unmerged exclude exclude-standard full-name error-unmatch directory no-empty-directory eol abbrev",
                 r"[cdmoistuvxz]+"),
    "ls-tree": ("name-only name-status object-only full-name full-tree long abbrev", r"[rtdlz]+"),
    "cat-file": ("", r"[ptse]"),
    "rev-parse": (
        "show-toplevel show-prefix show-cdup show-superproject-working-tree git-dir absolute-git-dir git-common-dir git-path is-inside-work-tree "
        "is-inside-git-dir is-bare-repository is-shallow-repository abbrev-ref short verify quiet symbolic symbolic-full-name all branches tags remotes "
        "revs-only no-revs flags no-flags", r"q",
    ),
    "merge-base": ("all is-ancestor octopus independent fork-point", r"a"),
}
_WHOLE = (  # these change something as soon as another word follows
    re.compile(r"--version|version|remote|remote -v|stash list"),
    re.compile(r"branch(?: (?:--show-current|--list|--all|--remotes|-[arv]+))*"),
)


class _NotUnderstood(ValueError):
    pass


@dataclass
class _Word:
    text: str = ""
    sure: bool = True  # its beginning is known letter for letter, and nothing in it is filled in by the shell
    many: bool = False  # it can become several words: names of files, all with this beginning


@dataclass
class _Call:
    words: list[_Word] = field(default_factory=list)
    into: list[_Word] = field(default_factory=list)  # where its output goes, but for other outputs


def _calls(s: str, i: int, inside: bool, found: list[tuple[list[_Call], bool]]) -> int:
    """The calls of a piece of shell from `i` on, one list for each pipeline, with whether it stands in `$( )`. Returns where it ends."""
    line: list[_Call] = [_Call()]
    word: Optional[_Word] = None
    target = False  # the next word is the file of a `>`
    began = i
    first_open = -1  # where in the word the shell would look for file names

    def end_word() -> None:
        nonlocal word, target, first_open
        if word is not None:
            if first_open == 0 or first_open > 0 and word.text.startswith("-"):
                word.sure = False
            word.many = first_open >= 0
            (line[-1].into if target else line[-1].words).append(word)
            target = False
        elif target:
            raise _NotUnderstood
        word, first_open = None, -1

    def end_line() -> None:
        nonlocal line
        end_word()
        if len(line) > 1 and not all(c.words for c in line):
            raise _NotUnderstood
        found.append((line, inside))
        line = [_Call()]

    def filled_in(at: int) -> int:
        """`$` and what belongs to it."""
        assert word is not None
        word.sure = False
        if s.startswith("$(", at) and not s.startswith("$((", at):
            return _calls(s, at + 2, True, found)
        if m := re.compile(r"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\}|[?#@*$!0-9-])").match(s, at):
            return m.end()
        if s[at + 1:at + 2] in ("(", "{", "'", '"', "["):
            raise _NotUnderstood
        word.text += "$"
        return at + 1

    while i < len(s):
        c = s[i]
        if c in " \t":
            end_word()
        elif c == "#" and word is None:
            while i + 1 < len(s) and s[i + 1] != "\n":
                i += 1
        elif c in ";\n" or s.startswith(("&&", "||"), i):
            end_line()
            i += c in "&|"
        elif c == "|" and s[i + 1:i + 2] != "&":
            end_word()
            line.append(_Call())
        elif c == ")" and inside:
            end_line()
            return i + 1
        elif c in "<>" or s.startswith("&>", i):
            if word is not None and c in "<>" and s[began:i].isdigit():  # 2>
                word = None
            end_word()
            i += c == "&"
            if s.startswith(("<<", "<(", ">(", "<>"), i):
                raise _NotUnderstood
            if m := re.compile(r">&(?:\d|-)(?=[\s;|&)]|$)").match(s, i):
                i = m.end()
                continue
            i += s.startswith((">>", ">|"), i)
            if s[i + 1:i + 2] in ("&", "(", ">", "<"):
                raise _NotUnderstood
            target = True
        elif c in "&|()`":
            raise _NotUnderstood
        else:
            if word is None:
                word, began = _Word(), i
            if c == "'":
                end = s.find("'", i + 1)
                if end < 0:
                    raise _NotUnderstood
                word.text += s[i + 1:end]
                i = end
            elif c == '"':
                i += 1
                while s[i:i + 1] != '"':
                    if i >= len(s) or s[i] == "`":
                        raise _NotUnderstood
                    if s[i] == "$":
                        i = filled_in(i)
                        continue
                    if s[i] == "\\" and s[i + 1:i + 2] in ("$", "`", '"', "\\", "\n"):
                        i += 1
                        word.text += "" if s[i] == "\n" else s[i]
                    else:
                        word.text += s[i]
                    i += 1
            elif c == "\\":
                i += 1
                if i >= len(s):
                    raise _NotUnderstood
                word.text += "" if s[i] == "\n" else s[i]
                if s[i] == "\n" and not word.text:
                    word = None
            elif c == "$":
                i = filled_in(i)
                continue
            else:
                if c in "*?[{" or c == "~" and not word.text:
                    first_open = len(word.text) if first_open < 0 else first_open
                word.text += c
        i += 1
    if inside:
        raise _NotUnderstood
    end_line()
    return i


def _reads(call: _Call) -> bool:
    """One call of git."""
    words = [w.text for w in call.words[1:]]
    if any(w.many and before.text == "-C" for before, w in zip(call.words, call.words[1:])):
        return False
    if not all(w.sure for w in call.words) or any(_GIT.search(w) or re.search(r"%[-+ ]?G", w) for w in words):  # %G: a program checks the signature
        return False
    while words and words[0] in ("-C", "--no-pager", "-P", "--no-optional-locks"):
        words = words[2 if words[0] == "-C" else 1:]
    if any(p.fullmatch(" ".join(words)) for p in _WHOLE):
        return True
    if not words or words[0] not in _READING:
        return False
    long, short = _READING[words[0]]
    for w in words[1:]:  # also behind `--`: it may be the value of the option before it
        if w.startswith("--") and w != "--":
            if w[2:].split("=", 1)[0] not in long.split():
                return False
        elif w.startswith("-") and w not in ("-", "--") and not re.fullmatch(short, w[1:], re.S):
            return False
    return True


def _only_reads(command: str) -> bool:
    found: list[tuple[list[_Call], bool]] = []
    try:
        _calls(command, 0, False, found)
    except (_NotUnderstood, RecursionError):
        return False
    for line, inside in found:
        nowhere = all(w.sure and w.text == "/dev/null" for c in line for w in c.into)
        for call in line:
            words = call.words
            if not words:
                if call.into:
                    return False
                continue
            if words[0].text == "git" and words[0].sure:
                if not _reads(call) or any(not w.sure or w.text != "/dev/null" for w in call.into):
                    return False
                continue
            if any(_GIT.search(w.text) for w in (*words, *call.into)):  # git is spoken of. If that is only printed, nothing comes of it
                if inside or not nowhere or not all(c.words and c.words[0].sure and (c.words[0].text in _ONLY_TEXT or c.words[0].text == "git") for c in line):
                    return False
            first = next((n for n, w in enumerate(words) if not _ASSIGNMENT.match(w.text)), None)
            if first is None:  # it stays set for the rest of the command
                return False
            name = words[first]
            if not name.sure or not _NAME.fullmatch(name.text) and name.text not in ("[", ":") or name.text in _OF_THE_SHELL:
                return False
    return True


def _spoken_of(text: str) -> bool:
    return bool(_GIT.search(re.sub(r"\\\n|[\\'\"]", "", text)))


def git_state(folder: Path) -> list[tuple[str, int, int]]:
    """What git keeps of a project, to see whether a command changed it: commits, branches, tags, the stash, the index, the settings."""
    own = os.path.join(folder, ".git")
    places = [*(os.path.join(own, n) for n in ("HEAD", "index", "config", "packed-refs", "logs/HEAD"))]
    places += [os.path.join(at, n) for at, folders, files in os.walk(os.path.join(own, "refs")) for n in (*folders, *files)]
    out = []
    for place in sorted(places):
        try:
            st = os.stat(place)
        except OSError:
            continue
        out.append((place, st.st_mtime_ns, st.st_size))
    return out


def git_may_change(command: str, folder: Path) -> bool:
    """Whether git may have done more than read, in the command itself or in a shell script of the project that it names."""
    if _spoken_of(command) and not _only_reads(command):
        return True
    for part in re.split(r"[;&|\n]", command):
        if re.match(r"\s*(?:cat|head|tail|less|grep|rg|sed|awk|wc|ls|echo)\b", part):
            continue
        for name in _NAME.findall(re.sub(r"[\\'\"]", "", part)):
            try:
                path = folder / name
                if not path.is_file() or path.stat().st_size > 1_000_000:
                    continue
                text = path.read_bytes().decode("utf-8", "replace")
            except (OSError, ValueError):
                continue
            is_shell = path.suffix in (".sh", ".bash") or re.match(r"#!.*\b(?:ba|da|z|k)?sh\b", text)
            if is_shell and _spoken_of(text) and not _only_reads(text):
                return True
    return False

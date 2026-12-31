"""What a command printed, held against the files that are hidden from models. The same for the coding agent of the Studio and for `kvdeck chat`.

What was really printed decides, not the words of the command. Of a search (`grep -r`, `rg`, `git grep`) each line says which file it is from, and
of a change that git shows its head does, so what is from hidden files is left out and nobody is asked. For all other output `HiddenOutput.shown` names the hidden files whose text is in it.
By text: a program that changes a text before it prints it is not noticed.
"""
from __future__ import annotations

import contextlib
import filecmp
import fnmatch
import glob
import itertools
import mmap
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from kvlink import git_safe
from kvlink.folder_walk import PICTURE_LIMIT, walk_names
from kvlink.shown_name import shown_name
from kvlink.studio.key_texts import between, holds_keys, keys_in, not_keys, says_nothing, tells_something, value_of

LEFT_OUT = "[KVDeck left the output out: it holds text of a file that is hidden from models. The command ran.]"
MOST_LOOKED_AT = 5_000  # files one pattern of a command may name; each is held against the rules. For more the person is asked
MOST_BRACES = 200  # names that {a,b}{c,d}... stands for, the same way
HIDDEN_ROOM = 32 * 2**20  # so much text of hidden files is held against each output. Of one that is larger only the command tells
READ_S = 2.0  # so long a command waits at most until it is known what stands in files that models may see
NOTE_S = 0.5  # and so long until it is noted which of them it has shown
AN_END = 5_000  # characters. Of an output a model gets the beginning and the end, together less than this

# Opens the files whose text a line stands in: gets lines, says which of them models may read anyway.
Open = Callable[[Collection[str]], Collection[str]]


def lines_left_out(n: int) -> str:
    return f"[{n} line{'s' if n > 1 else ''} of files that are hidden from models {'are' if n > 1 else 'is'} left out here.]"


def hidden_meanwhile(n: int) -> str:
    """Why an answer ends here, for the person."""
    return f"Nothing was sent: of the files whose text is in this request, {n} {'were' if n > 1 else 'was'} hidden from models meanwhile. Ask again."


class HiddenMeanwhile(RuntimeError):
    def __init__(self, files: Collection[str]) -> None:
        super().__init__(hidden_meanwhile(len(files)))
        self.files = sorted(files)


class CutMeanwhile(RuntimeError):
    """A file was forgotten or cut while a request was put together. It can be put together again."""


def ends(text: str) -> str:
    """What of an output can reach the model: whole lines from its beginning and its end."""
    if len(text) <= 2 * AN_END:
        return text
    first, last = text[:AN_END].rpartition("\n")[0], text[-AN_END:].partition("\n")[2]
    return f"{first}\n[{len(text) - len(first) - len(last)} characters in the middle are left out here.]\n{last}"


def ends_without(stdout: str, stderr: str, shows: Callable[[str], Collection[str]]) -> Optional[tuple[str, str]]:
    """Both outputs without their middle, if text of hidden files stands only there: the model never gets the middle, so there is nothing to ask.
    `shows`: names the hidden files in a text. None: it stands in what the model gets too."""
    if max(len(stdout), len(stderr)) <= 2 * AN_END:
        return None
    looked_at = []
    for text in (stdout, stderr):
        less = ends(text)
        if less is not text and (of := list(_DIFF.finditer(text, 0, len(text) - AN_END))):  # the end can lie in the change of a hidden file, whose name stands far above
            first, middle, last = less.rpartition(" characters in the middle are left out here.]\n")
            looked_at += [first, f"{of[-1][0]}\n@@\n{last}"]
        else:
            looked_at.append(less)
    return None if shows("\n".join(looked_at)) else (ends(stdout), ends(stderr))


def files_shown(command: str, printed: str, files: "CommandFiles", there: Collection[str]) -> set[str]:
    """The files whose text is in what the model got of an output, `printed`, so that it is known what the answer rests on when one of them is hidden
    later. Looked at are those that the command or the output names. `there`: all that models may see. A program that names no file is not noticed."""
    said = {short for line in printed.splitlines() for short in (line.strip(), _IN_FRONT.sub("", line).strip()) if len(short) >= 12 and not _EVERYWHERE.fullmatch(short)}
    if not said:
        return set()
    names: dict[str, None] = {}
    for part, _, folders in files.pieces(command):
        words = part.split()
        if words and os.path.basename(words[0].strip("'\"")) not in ONLY_NAMES:
            names.update(dict.fromkeys(n for _, _, found in files.named(part, folders) for n in found or ()))
    root = f"{files.root}/"
    for word in {*re.findall(r"[^\s:;,'\"()<>|=]+", printed), *re.findall(r"^(.+?)[:-]\d+[:-]", printed, re.M)}:
        name = os.path.normpath(word.removeprefix(root)).replace(os.sep, "/")
        names.update(dict.fromkeys((name, name[2:]) if name[:2] in ("a/", "b/") else (name,)))
    out, until = set(), time.monotonic() + NOTE_S
    for name in names if not names.keys().isdisjoint(there) or not _SEARCHES.search(command) else there:  # `grep -h` names none
        if name in there:
            if time.monotonic() > until:
                break
            with contextlib.suppress(OSError):
                text = (files.root / name).read_bytes().decode("utf-8", "replace")
                if any(line in text for line in said):
                    out.add(name)
    return out


class CommandFiles:
    """The files that a command names, as far as its words show it."""

    def __init__(self, root: Path, rules: Any, may_see: Callable[[str], bool], skip_dirs: Collection[str], hidden: Optional[Collection[str]] = None) -> None:
        """`may_see`: whether a model may see this file. `hidden`: all hidden files, if they are known already."""
        self.root, self.rules, self.may_see, self._skip, self._hidden = root, rules, may_see, skip_dirs, hidden

    def pieces(self, command: str) -> Iterator[tuple[str, str, list[str]]]:
        """The commands in one line, each with what stands behind it (`&&`, `|`), and the folder in which it runs: `cd docs && rm a.md` is about
        docs/a.md. More than one folder where it is not sure that the `cd` will work."""
        pieces = re.split(r"([;&|\n]+)", _no_sums(re.sub(r"(?:&|\d*)>{1,2}\s*/dev/null\b", " ", command)))
        folders, outside, been = ["."], [], []
        for part, then in zip(pieces[::2], [*pieces[1::2], ""]):
            yield part, then, folders
            if re.match(r"\s*\(", part):  # `(cd docs && ls)`: behind the bracket it is the old folder again
                outside.append(folders)
            if re.match(r"[\s({]*(?:popd\b|cd\s+-\s*$)", part):  # back to one that it was in
                folders = list(dict.fromkeys([".", *been]))
            elif (goes := _GOES.match(part)) and then not in ("|", "|&", "&"):
                to = os.path.expanduser(re.sub(r"\\(.)", r"\1", goes[1].strip("'\"")))
                new = [os.path.normpath(os.path.join(f, to)) for f in folders]
                certain = then != "||" and "$" not in to and all(os.path.isdir(self.root / n) for n in new)  # os.path: a folder that may not be entered is no fault
                folders = new if certain else list(dict.fromkeys([".", folders[-1], new[-1]]))
                been += folders
            if outside and part.count(")") > part.count("("):
                folders = outside.pop()

    def in_project(self, folders: Iterable[str]) -> list[str]:
        """These folders by their names in the project, without those outside. A folder around the project stands for all of it."""
        root, out = self.root, []
        for folder in folders:
            with contextlib.suppress(PermissionError, OSError, ValueError, RuntimeError):
                around = root.resolve().is_relative_to((root / folder).resolve())
                out.append("." if around else self.rules.canonicalize_path(folder)[2])
        return out

    def named(self, part: str, folders: Sequence[str] = (".",)) -> Iterator[tuple[str, str, Optional[list[str]]]]:
        """The places in the project that a piece of a command names, each with ">" before it if it is written to, and the word that names
        them. None instead of the places: they are too many to look at each of them. `folders`: where the command runs (`pieces`)."""
        seen: list[str] = []
        for sign, raw, there in self._named(part, folders):
            seen += there or ()
            yield sign, raw, there
        if (m := _COMPARES.match(part)) and (also := self._compared(dict.fromkeys(seen), bool(m[1] or _EACH_FOLDER.search(part)), part)):
            yield "", "diff", also

    def _compared(self, places: Iterable[str], deep: bool, part: str) -> list[str]:
        """The hidden files whose text `diff` can show and that are not in its words: `diff old a.py` reads old/a.py, and `diff old new` what is in both."""
        words: list[str] = []
        with contextlib.suppress(ValueError):
            words = shlex.split(part, comments=True)
        options = [w for w in words if w[0:1] == "-" and w != "--no-index"]
        ordinary = bool(words) and all(_ORDINARY_DIFF.fullmatch(w) for w in options)  # with any other option we do not know that nothing of a file is shown
        if options in (["--name-only"], ["--name-status"], ["--stat"]) or ordinary and words[0] != "git" and any(w == "--brief" or re.fullmatch(r"-\w*q\w*", w) for w in options):
            return []  # it says only which files differ
        left_out = [b for a, b in zip(words, words[1:]) if a == "-x"] + [w[10:] for w in options if w.startswith("--exclude=")] if ordinary else []
        alone = any(w == "--new-file" or re.fullmatch(r"-\w*N\w*", w) for w in options)  # it shows also what is only on one side
        folders, files = [], []
        for p in places:
            (folders if os.path.isdir(self.root / p) else files).append(p)
        files = [f for f in files if os.path.basename(f) not in left_out]
        out = [n for d in folders for f in files if os.path.isfile(self.root / (n := os.path.normpath(f"{d}/{os.path.basename(f)}")))]
        for d in folders if len(folders) > 1 else ():
            for n in self._hidden_below(d):
                rest = os.path.relpath(n, d)
                others = [o for o in folders if o != d and os.path.isfile(self.root / o / rest)]
                if not (deep or os.sep not in rest) or not (others or alone) or any(fnmatch.fnmatchcase(one, x) for x in left_out for one in rest.split(os.sep)):
                    continue
                with contextlib.suppress(OSError):
                    if ordinary and others and all(filecmp.cmp(self.root / n, self.root / o / rest, shallow=False) for o in others):
                        continue  # the same on both sides: nothing of it is shown
                out.append(n)
        return out

    def _named(self, part: str, folders: Sequence[str]) -> Iterator[tuple[str, str, Optional[list[str]]]]:
        for sign, raw, name in self.words(part, folders):
            if not name or name.startswith("-") and "/" not in name:
                continue
            if m := _WHERE_IT_IS.match(name):  # `~-` is the folder before. That is mostly the project itself
                name, folders_now = name[m.end():].lstrip("/") or ".", [".", *folders] if m[1] else folders
            else:
                folders_now = folders
            found = [_below(f, os.path.expanduser(name)) for f in folders_now]
            if re.search(r"[*?\[{]", name):
                with contextlib.suppress(OSError, ValueError, re.error):
                    names = _braces(name)
                    if any(self._walks_outside(f, n) for f in folders_now for n in names):
                        yield sign, raw, None
                        continue
                    found = list(itertools.islice((_below(f, m) for f in folders_now for n in names for m in glob.iglob(n, root_dir=self.root / f, recursive=True)), MOST_LOOKED_AT + 1))
                    if len(found) > MOST_LOOKED_AT or len(names) >= MOST_BRACES:
                        yield sign, raw, None
                        continue
            there = []
            for one in found:
                with contextlib.suppress(PermissionError, OSError, ValueError, RuntimeError):  # not in this project
                    there.append(self.rules.canonicalize_path(one)[2])
                    if ".." in one and (real := self.rules.name_in_project(os.path.realpath(os.path.join(self.root, one)))) not in (None, there[-1]):
                        there.append(real)  # behind a link `..` is another folder than it looks: `link/../a.md`
            yield sign, raw, there

    def _walks_outside(self, folder: str, name: str) -> bool:
        """`/**/tree.py`: to see what of it is in the project, one would have to walk the whole computer. That took more than ten minutes (December 28, 2026)."""
        if not re.search(r"(?:^|/)\*\*(?:/|$)", name):
            return False
        begins = os.path.dirname(re.split(r"[*?\[]", name, maxsplit=1)[0])
        return not (self.root / folder / begins).resolve().is_relative_to(self.root.resolve())

    def words(self, part: str, folders: Sequence[str]) -> Iterator[tuple[str, str, str]]:
        """The words of a piece of a command that can be names: the ">" before each, the word as it stands there, and without its quotes. A name with
        spaces is in quotes, and so is much else. So it counts only if such a file or folder is there, or the folder in which it would be made."""
        for sign, raw in re.findall(r"(>?)\s*((?:\\[ (),;&'=:@]|[^\s<>()`=,:@;&|])+)", part):
            if re.search(r"\w|[*?.~/]", raw):
                yield sign, raw, re.sub(r"[\\'\"]", "", raw)
        for sign, raw in _WITH_QUOTES.findall(part):
            for said in (raw, *(m[0] for m in _IN_QUOTES.finditer(raw[1:-1]))):  # `python3 -c "open('my notes/a.md')"`
                name = re.sub(r"\\(.)|['\"]", r"\1", said)
                if not re.search(r"[\s(),;&=:@]", name) or "\n" in name or len(name) > 1000:
                    continue
                with contextlib.suppress(OSError, ValueError):
                    for place in (self.root / f / os.path.expanduser(name) for f in folders):
                        if os.path.lexists(place) or re.search(r"[*?\[]", name) and "/" in name or (sign or "/" in name) and os.path.isdir(place.parent):
                            yield sign, said, name
                            break

    def hidden_named(self, command: str, hides_keys: bool = False) -> list[str]:
        """The files hidden from models whose text this command can bring out, as far as its words show it: those that it names, and for a
        search through folders all that lie there. With `hides_keys`, of files that hold keys only those that it names itself: the keys come out
        in no case, and the rest only after a yes to exactly this file."""
        out: set[str] = set()
        keys: set[str] = set()
        for part, _, folders in self.pieces(re.sub(r"\\\n", "", command)):
            words = part.split()
            first = os.path.basename(words[0].strip("'\"")) if words else ""
            if first in ONLY_NAMES and not re.search(r"\$\(|`|<\(", part):
                continue
            through = first in ("rg", "ag", "ack") or first.endswith("grep") and re.search(r"\s-(?:[a-zA-Z]*[rR]|-(?:dereference-)?recursive)", part) or first == "git" and " grep " in part
            named = []
            for _, _, found in self.named(part, folders):
                if found is None:  # any of them may be among so many
                    out.update(self.all_hidden_in("."))
                named += found or ()
            places = [rel for rel in named if os.path.isdir(self.root / rel)]
            for folder in (places or self.in_project(folders)) if through else ():
                out.update(self.all_hidden_in(folder))
            hidden = {rel for rel in named if os.path.isfile(self.root / rel) and not self.may_see(rel)}
            out |= hidden
            keys.update(filter(holds_keys, hidden))
        return sorted(not_keys(out, hides_keys) | keys)

    def all_hidden_in(self, folder: str) -> list[str]:
        if self._hidden is not None:
            return [n for n in self._hidden if folder == "." or n.startswith(f"{folder}/")]
        return list(self._hidden_below(folder))

    def first_hidden_in(self, folder: str) -> str:
        """The first file below this folder that is hidden from models."""
        return next(self._hidden_below(folder), "")

    def _hidden_below(self, folder: str) -> Iterator[str]:
        inside = walk_names(str(self.root / folder), self._skip, PICTURE_LIMIT)[0]
        with self.rules.one_look():
            yield from [n for f in inside if not self.may_see(n := os.path.normpath(f"{folder}/{f}").replace(os.sep, "/"))]


class _Said(NamedTuple):
    """What of a hidden file is looked for in an output."""

    lines: list[tuple[str, str]]  # (the value of a setting, the line), "" for what is too short or no secret
    keys: list[str]
    all: frozenset[str]


class HiddenOutput:
    """Holds outputs against the texts of hidden files. A file is read again only when it has changed."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._said: dict[str, tuple[tuple[int, ...], _Said, str]] = {}
        self._unread: set[str] = set()

    def note(self, hidden: Iterable[str]) -> None:
        """Read these hidden files, those that have changed. Before a command too: it can delete or move what it prints."""
        room, self._unread = HIDDEN_ROOM, set()
        for name in sorted(hidden):
            try:
                st = os.stat(self.root / name)
                mark = st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino
                if st.st_size > room:
                    self._unread.add(name)
                    self._said.pop(name, None)
                    continue
                room -= st.st_size
                if name not in self._said or self._said[name][0] != mark:
                    text = (self.root / name).read_bytes().decode("utf-8", "replace")
                    self._said[name] = mark, _said(name, text), text
            except OSError:
                continue  # gone: what stood in it is still known

    # --- lines of a search ---

    def without_lines(self, command: str, output: str, hidden: Collection[str], folders: Iterable[str] = (".",)) -> tuple[str, int]:
        """The output of a search without its lines from hidden files, and how many these were. `folders`: where the command may have run."""
        if not hidden or not output.strip() or not _SEARCHES.search(command):
            return output, 0
        last = {name.rpartition("/")[2] for name in hidden}
        may_be = re.compile("|".join(map(re.escape, last))).search if len(last) <= 64 else bool  # only to be fast: with more names, looking for them takes longer than the rest
        if not may_be(output):
            return output, 0
        self.note(hidden)
        whose = self._whose(frozenset(hidden), last, folders)
        coloured = "\x1b" in output
        kept, out = [], 0
        for line in output.split("\n"):
            plain = _COLOUR.sub("", line) if coloured else line
            if may_be(plain) and any(self._is_from(name, rest, numbered) for name, rest, numbered in _from_file(plain, whose)):
                out += 1
            else:
                kept.append(line)
        if not out:
            return output, 0
        text = "\n".join(kept)
        return f"{text}{'' if not text or text.endswith(chr(10)) else chr(10)}{lines_left_out(out)}\n", out

    def _whose(self, hidden: frozenset[str], last: Collection[str], folders: Iterable[str]) -> Callable[[str], str]:
        """Which hidden file a search means by a name that it prints, "" for none. `last`: the names without their folders."""
        root = f"{self.root}{os.sep}"
        places = list(dict.fromkeys(os.path.normpath(os.path.join(root, f)) for f in (".", *folders)))
        known: dict[str, str] = {}

        def whose(printed: str) -> str:
            if printed.rpartition("/")[2] not in last:
                return ""
            if printed not in known:
                found = (os.path.normpath(os.path.join(p, os.path.expanduser(printed))) for p in places)
                known[printed] = next((n for f in found if (n := f.removeprefix(root).replace(os.sep, "/")) in hidden), "")
            return known[printed]

        return whose

    def _is_from(self, name: str, rest: str, numbered: bool) -> bool:
        """Whether what stands behind the name of a hidden file is its text. `a.py: 3 errors` of another program is not."""
        rest = rest.strip()
        if name not in self._said:  # too large, or not to be read
            return numbered
        _, said, text = self._said[name]
        return rest in said.all or (numbered or not rest.isdigit()) and len(rest) >= 3 and rest in text

    # --- changes that git shows ---

    def without_changes(self, output: str, command: str, files: CommandFiles, may_have: Collection[str] = ()) -> str:
        """What git shows (`git diff`, `git log -p`) without the changes of hidden files, each with one line that says so, and nobody is asked."""
        out, at = [], 0
        for m in _DIFF.finditer(output) if "diff --" in output else ():
            end = _end_of_change(output, m.end())
            if m.start() < at or output.find("\n@@", m.end(), end) < 0 or not (names := sorted(self._by_git(output[m.start():end], command, files, only_changes=True).difference(may_have))):
                continue
            out += [output[at:m.start()], f"[The change in {shown_name(names[0])} is left out here: the file is hidden from models.]\n"]
            at = end
        return "".join([*out, output[at:]]) if out else output

    # --- all other output ---

    def shown(self, output: str, hidden: Collection[str], stands_open: Open, command: str = "", files: Optional[CommandFiles] = None, hides_keys: bool = False, keys_out: bool = False,
              headings: bool = True) -> list[str]:
        """The hidden files whose text is in this output. By whole lines, and by the values of settings.

        What stands in a file that models may see is no secret (`.env.example`), nor is a plain word ("development") or an address on this
        computer, if the setting is not called a password, a key or the like. `command`, `files`: what git shows of an older version is told by
        the name that it prints, and what a hidden file holds that is too large to be read, by the name in the command. `hides_keys`: the texts of files that
        hold keys are taken out word by word, so these do not count. `keys_out`: this is what such files are looked for in after that. Then a line that
        says nothing (`"enabled": true`) does not count. `headings`: whether one line of a few plain words (`Introduction`) counts, when it is all that is found
        of a file. A value or a key always does, and so does every line of a file that is there to hold keys."""
        if not output.strip():
            return []
        self.note(hidden)
        there, found = Printed(output), set()
        for name in hidden:
            if name not in self._said:
                continue
            said = self._said[name][1]
            hits, plain = [key for key in said.keys if there.has(key)], set()
            for value, line in said.lines:
                if keys_out and says_nothing(line):
                    continue
                if value and there.has(value) and (not keys_out or re.search(between(value), output)):  # `sunflowers` in `sunflowerseed` is another word
                    hits.append(value)
                elif line and (line in there.lines or len(line) >= 20 and there.has(line)):
                    hits.append(line)
                    if not headings and _HEADING.fullmatch(line) and not holds_keys(name):
                        plain.add(line)
            if hits and self._some_secret(hits, stands_open, plain.difference(value for value, _ in said.lines)):
                found.add(name)
        if files is not None:
            found |= not_keys(self._by_git(output, command, files), hides_keys)
            if self._unread:
                found |= self._unread.intersection(files.hidden_named(command))
        return sorted(found)

    def _some_secret(self, hits: list[str], stands_open: Open, plain: Collection[str] = ()) -> bool:
        """Whether one of these lines stands in no file that models may see, and is no name of a file. A few first: mostly the first says it.
        `plain`: lines of which one alone says nothing."""
        hits = sorted({h for h in hits if not (len(h) < 1000 and os.path.lexists(os.path.join(self.root, h)))}, key=len, reverse=True)
        left: set[str] = set()
        for some in (hits[:8], hits[8:64], hits[64:]):
            left |= set(some).difference(stands_open(some)) if some else set()
            if len(left) > 1 or left.difference(plain):
                return True
        return False

    def _by_git(self, output: str, command: str, files: CommandFiles, only_changes: bool = False) -> set[str]:
        """Hidden files of which git shows an older text: a change in `git log -p`, `git show main:a.md`."""
        asked = set(_VERSION.findall(command)) if not only_changes and re.search(r"[^\W\d_]", output) else set()
        begins = list(_DIFF.finditer(output)) if "diff --" in output else []
        ends = [m.start() for m in begins[1:]] + [len(output)]
        changed = {n for m, end in zip(begins, ends) if output.find("\n@@", m.end(), end) >= 0 for n in m.groups() if n}
        if not asked and not changed:
            return set()
        folders = [self.root / f for _, _, folders in files.pieces(command) for f in folders]
        tops = {next((p for p in (f, *f.parents) if os.path.exists(p / ".git")), f) for f in map(Path, map(os.path.normpath, folders))}
        found = set()
        with files.rules.one_look():
            for name in asked | changed:
                for place in dict.fromkeys((*tops, *folders) if name in asked else tops):
                    rel = os.path.relpath(place / name, self.root).replace(os.sep, "/")
                    if not rel.startswith("../") and not files.may_see(rel):
                        found.add(rel)
        return found


def _end_of_change(output: str, at: int) -> int:
    """Where the change of one file ends that git shows. By the numbers of lines in `@@ -1,4 +1,6 @@`, since the title of the next commit, or what the
    next command printed, can stand behind it. Where these do not fit (`--word-diff`, a merge) only at the next file or commit."""
    until = _NEXT.search(output, at)
    until_at = until.start() if until else len(output)
    hunk = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@.*\n?")
    first = output.find("\n@@", at, until_at) + 1
    if not first:
        return until_at
    at = first
    while m := hunk.match(output, at):
        old, new, at = int(m[1] or 1), int(m[2] or 1), m.end()
        while (old > 0 or new > 0) and at < len(output):
            sign = output[at]
            if sign not in " +-\\\r\n":
                return max(at, until_at)
            old, new = old - (sign not in "+\\"), new - (sign not in "-\\")
            at = output.find("\n", at) + 1 or len(output)
        if output.startswith("\\ ", at):
            at = output.find("\n", at) + 1 or len(output)
    return at if at > first else until_at


def in_last_commit(root: Path, names: Iterable[str], lines: Collection[str]) -> set[str]:
    """Those of these lines that a file already had in the last commit. For files that a command has written: a formatter or a change of the branch
    leaves the other lines as they were, and only what a command has copied into a file is not open."""
    out: set[str] = set()
    until = time.monotonic() + READ_S
    for name in names:
        left = [line for line in lines if line not in out]
        if not left or time.monotonic() > until:
            break
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            now = (root / name).read_bytes()
            if any(line.encode() in now for line in left):  # else it cannot come from there
                old = git_safe.run(root, "cat-file", "blob", f"HEAD:./{name}")
                out.update(line for line in left if old.returncode == 0 and line.encode() in old.stdout)
    return out


class OpenFiles:
    """What models may read in the project, looked up only when a line of a hidden file was printed. Small files first, as long as `READ_S` allows."""

    def __init__(self, root: Path, sizes: Mapping[str, int], text_of: Optional[Callable[[str], Optional[str]]] = None, written: Collection[str] = ()) -> None:
        """`text_of`: for a file of which models see only a part, else None. `written`: files that commands have written, see `in_last_commit`."""
        self.root, self.text_of, self._written = root, text_of or (lambda name: None), written
        self._names = sorted(sizes, key=sizes.__getitem__)
        self._until: Optional[float] = None
        self._judged: dict[str, bool] = {}  # line -> open. The ends of an output are looked at again after the whole of it

    def __call__(self, lines: Collection[str]) -> set[str]:
        left = {line: line.encode() for line in lines if line not in self._judged}
        if left:
            self._until = self._until or time.monotonic() + READ_S
            opened = self._find(dict(left))
            self._judged.update((line, line in opened) for line in left)
        return {line for line in lines if self._judged[line]}

    def again(self) -> None:
        """A little more time, for a look at a part of the same output."""
        self._until = max(self._until or 0, time.monotonic() + NOTE_S)

    def _find(self, left: dict[str, bytes]) -> set[str]:
        lines = tuple(left)
        for name in self._names:
            if not left or time.monotonic() > (self._until or 0):
                break
            with contextlib.suppress(OSError, ValueError):
                part = self.text_of(name)
                if part is not None:
                    left = {line: raw for line, raw in left.items() if line not in part}
                    continue
                with open(self.root / name, "rb") as f:
                    if os.fstat(f.fileno()).st_size < 2**20:
                        data: Any = f.read()
                        left = {line: raw for line, raw in left.items() if data.find(raw) < 0}
                    else:
                        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                            left = {line: raw for line, raw in left.items() if data.find(raw) < 0}
        return set(lines).difference(left) | (in_last_commit(self.root, self._written, left) if left and self._written else set())


class Printed:
    """An output in which thousands of lines are looked for. Python would go through all of it for each line, 4 ms for 5 MB. So the output is
    cut into blocks once, and only a line whose blocks are all there is looked for."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = {line.strip() for line in text.splitlines()}
        self._blocks: dict[int, set[str]] = {}

    def has(self, line: str) -> bool:
        if len(self.text) > 50_000:  # for less, looking is faster than cutting
            size = 8 if len(line) >= 15 else 4  # one whole block lies in every line of twice this length less one
            if size not in self._blocks:
                self._blocks[size] = {self.text[i:i + size] for i in range(0, len(self.text), size)}
            blocks = self._blocks[size]
            if len(line) >= 2 * size - 1 and not any(all(line[i:i + size] in blocks for i in range(first, len(line) - size + 1, size)) for first in range(size)):
                return False
        return line in self.text


def _said(name: str, text: str) -> _Said:
    lines, every, own_kind = [], set(), holds_keys(name)
    for line in map(str.strip, text.splitlines()):
        every.add(line)
        if not re.search(r"[^\W_]", line) or _EVERYWHERE.fullmatch(line):  # a rule of dashes stands in the output of every second program
            continue
        setting = re.match(r"(?:export\s+)?([\w.-]+)\s*=\s*(.*)", line)
        value = value_of(setting[2]) if setting else ""
        if setting and _NO_SECRET.fullmatch(value) and ("://" in value or not _SECRET.search(setting[1])):  # `NEXTAUTH_URL=http://localhost:3000`
            continue
        if own_kind and setting and not tells_something(setting[1], value):  # `AWS_REGION=us-east-1`: the place alone stands in many outputs
            value = ""
        one = value if len(value) >= 8 else "", line if len(line) >= 12 else ""
        if any(one):
            lines.append(one)
    return _Said(list(dict.fromkeys(lines)), list(keys_in(name, text)) if holds_keys(name) else [], frozenset(every))


def _from_file(line: str, whose: Callable[[str], str]) -> Iterator[tuple[str, str, bool]]:
    """The ways to read a line of a search: (hidden file, its text, whether the number of the line stood between them).
    `a.py:3:text`, `a.py:text`, `a.py-4-text` beside a hit, `main:a.py:3:text`."""
    at, begin = line.find(":"), 0
    for _ in range(3):  # a name can have a colon, and git puts the version before it
        if at < 0:
            break
        for first in {0, begin}:
            if name := whose(line[first:at]):
                yield from _texts(name, line[at + 1:])
        begin, at = at + 1, line.find(":", at + 1)
    at = line.find("-")
    while 0 <= at < 4096:  # no path is longer
        for first in {0, line.find(":", 0, at) + 1}:
            if name := whose(line[first:at]):
                yield from _texts(name, line[at + 1:])
        at = line.find("-", at + 1)


def _texts(name: str, rest: str) -> Iterator[tuple[str, str, bool]]:
    yield name, rest, False
    for _ in range(2):  # the line, and with `--column` the place in it
        number = re.match(r"\d+[:-]", rest)
        if number is None:
            return
        rest = rest[number.end():]
        yield name, rest, True


_SEARCHES = re.compile(r"(?<![\w.-])(?:\w?grep|rg|ag|ack)(?![\w.-])")
_COLOUR = re.compile(r"\x1b\[[\d;]*[A-Za-z]")
_DIFF = re.compile(r"^diff --(?:git a/(.+?) b/(.+)|(?:cc|combined) (.+))$", re.M)
_NEXT = re.compile(r"^(?:diff --(?:git|cc|combined) |commit [0-9a-f]{7,40}\b|From [0-9a-f]{40} )", re.M)
_VERSION = re.compile(r"\bgit\s(?:[^;&|\n]*?\s)?(?:show|cat-file)\s(?:[^;&|\n]*?\s)?[^\s:;&|]*:(?:\./)?([^\s;&|'\"]+)")
# Before the text of a line: `a.py:3:`, `a.py-3-`, the number from `cat -n`, the sign of a change.
_IN_FRONT = re.compile(r"^(?:[^\s:]+[:-]\d+[:-](?:\d+:)?|[^\s:]+:|\s*\d+[\s:|]+|[+<>-] ?)")
# Lines that stand in half of all programs. One of them alone tells nothing of a file.
_EVERYWHERE = re.compile(r"""(?:from\s+[\w.]+\s+)?import\s+[\w.*,{}( ]+(?:\s+from\s+['"][^'"]*['"])?;?|\#\s*include\s*[<"][^>"]*[>"]|\#!.*|\#.{0,4}coding[:=].*
    |if\ __name__\ ==\ ['"]__main__['"]:|logger\ =\ logging\.getLogger\(__name__\)|(?:async\ )?def\ (?:main|__init__|setUp|tearDown)\([\w, ]*\)(?:\ ->\ \w+)?:|@(?:property|staticmethod|classmethod|dataclass|override)
    |(?:return|raise|except|continue|break|pass|else|finally|try)\b[\ :]*(?:None|True|False|self|NotImplementedError|Exception|ValueError|KeyError|OSError|RuntimeError|TypeError)?(?:\ as\ \w+)?(?:\(\))?[:;]?
    |['"]use\ strict['"];?|<!DOCTYPE\ html>|\W*(?:SPDX-License-Identifier|Licensed\ under\ the|Permission\ is\ hereby\ granted)\b.*""", re.X | re.I)
# Up to three words ("Table of contents"), as a heading or in a list, in letters of which a word has several: in Chinese one "word" can be a whole sentence.
_HEADING = re.compile(r"[\s#*=-]*[A-Za-zÀ-ӿ'’]+(?:[ -][A-Za-zÀ-ӿ'’]+){0,2}[\s#*=:.-]*")
_NO_SECRET = re.compile(r"[A-Za-z]*|(?:[a-z]+://)?(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?(?:/[a-z/]*)?")
_SECRET = re.compile(r"key|token|secret|pass|pwd|cred|auth|private|salt|seed|pin|dsn", re.I)
ONLY_NAMES = frozenset("echo printf ls test [ wc stat md5sum sha1sum sha256sum du".split())  # they do not show the text of the files that they name

# A step into a folder, also `cd -P docs` and `pushd docs`, and with its output sent somewhere.
_GOES = re.compile(r"""[\s({]*(?:(?:builtin|command)\s+)?(?:cd|pushd)\s+(?:-[LPe@n]+\s+|--\s+)*('[^']*'|"[^"]*"|(?:[^\s'"\\<>-]|\\.)(?:[^\s'"\\<>]|\\.)*)\s*(?:\d*>{1,2}\s*[^\s<>]+\s*)*$""")
_IN_QUOTES = re.compile(r"""'[^']*'|"(?:[^"\\]|\\.)*\"""")
_WITH_QUOTES = re.compile(r"""(>?)\s*((?:[^\s'"<>();&|`]*(?:'[^']*'|"(?:[^"\\]|\\.)*"))+[^\s'"<>();&|`]*)""")
_QUOTED = re.compile(r"""\\.|(?:(?<=\s)|^)#[^\n]*|'[^']*'|"(?:[^"\\]|\\.)*\"""")
_COMPARES = re.compile(r"\s*(?:\S*/)?(?:(?:s|color)?diff|(git)\s(?:.*\s)?diff\s(?:.*\s)?--no-index)\s")
_ORDINARY_DIFF = re.compile(r"-[abBdEiNpqrstTuwZ\d]+|-x|-U\d*|--(?:brief|recursive|new-file|unified(?:=\d+)?|exclude=.*|color(?:=\w+)?)")
_EACH_FOLDER = re.compile(r"\s(?:-[a-zA-Z]*r|--rec)")
# The folder in which it runs, in other words.
_WHERE_IT_IS = re.compile(r"(?:~\+|\$PWD|\$\{PWD\}|/proc/(?:self|thread-self|\$\$)/cwd|(~-|\$OLDPWD|\$\{OLDPWD\}))(?=/|$)")
_LONE_STAR = re.compile(r"(?<![^\W\d])(?<![./*-])\*+(?![./*-])(?![^\W\d])")
# Here a star in quotes is a list of files all the same: what is in the quotes is run, or it is a pattern of names. Or it is not sure where the quotes end.
_STAR_COUNTS = re.compile(r"\$\(|\$'|`|<<|(?:^|[^\w.-])(?:(?:ba|z|da|fi|k)?sh|eval|watch|su|find|git\s+rm)\s|\b(?:system|popen|subprocess|child_process|i?glob)\b")


def _no_sums(command: str) -> str:
    """Without stars in quotes that no letter, dot or slash touches: in `python3 -c "print(2 * 3)"` and `select * from users` they name no files."""
    if _STAR_COUNTS.search(command):
        return command
    quoted = [m.span() for m in _QUOTED.finditer(command)]
    return _LONE_STAR.sub(lambda m: " " if any(a < m.start() < b for a, b in quoted) else m[0], command)


def _below(folder: str, name: str) -> str:
    return name if folder == "." else os.path.join(folder, name)


def _braces(name: str) -> list[str]:
    m = re.search(r"\{([^{}]*,[^{}]*)\}", name)
    return [n for alt in m.group(1).split(",") for n in _braces(name[:m.start()] + alt + name[m.end():])][:MOST_BRACES] if m else [name]

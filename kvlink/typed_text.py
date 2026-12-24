"""What a person types into a chat reaches the model as it was typed: line breaks, indentation and all."""
from __future__ import annotations

import re
from typing import Callable

_AT_WORD = re.compile(r'(?<!\S)@(?:"([^"\n]+)"|(\S+))')
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$", re.M)
_AFTER_FILE = ",;:"  # belongs to the sentence, not to the file name
_CLOSING = ".?!)"  # ends a sentence and stays
_FILE_ENDING = re.compile(r"\.\w{1,10}\Z")
_NO_PATH = re.compile(r"[()\[\]{}<>\"'`=]")
_CODE_NAMES = re.compile(r"[\w.]+\Z")


def as_typed(text: object) -> str:
    """The text without empty lines before it and white space behind it. The first line keeps its indentation."""
    return re.sub(r"\A(?:[^\S\n]*\n)+", "", str(text or "")).rstrip()


def fenced(text: str) -> list[tuple[int, int]]:
    """Where the fenced code blocks of a Markdown text begin and end. A block without an end goes on to the end."""
    out, open_ = [], None
    for m in _FENCE.finditer(text):
        if open_ is None:
            if m[1][0] == "~" or "`" not in m[2]:
                open_ = m
        elif m[1][0] == open_[1][0] and len(m[1]) >= len(open_[1]) and not m[2].strip():
            out.append((open_.start(), m.end()))
            open_ = None
    return out + ([(open_.start(), len(text))] if open_ is not None else [])


def looks_like_a_file(word: str) -> bool:
    """Worth a message when it cannot be mounted. Decorators, addresses and package names are not."""
    if _NO_PATH.search(word) or not _FILE_ENDING.search(word):
        return False
    return "/" in word or not _CODE_NAMES.match(word) or word.count(".") == 1 and word.rsplit(".", 1)[1].lower() in _ENDINGS


_ENDINGS = frozenset(
    "py pyi ipynb js mjs cjs ts tsx jsx json jsonl yaml yml toml ini cfg md txt rst csv tsv html css scss sh sql rs go c h"
    " cc cpp hpp java kt rb php swift lua xml svg log lock tex".split()
)


def load_named_files(text: str, mount: Callable[[str], Exception | None]) -> tuple[str, list[tuple[str, Exception | None]]]:
    """Mount every `@path/to/file` or `@"name with blanks.md"`. The name stays in the sentence, only the `@` goes.

    A word counts at the start or behind white space, with a dot or slash in it, and not inside a fenced code block. One
    that cannot be mounted stays as it was typed. `mount` returns None, or why not. The list says what was tried: files
    that were mounted, and those that look like files and were not. A text of nothing but files only loads them: it is empty then.
    """
    code = fenced(text)
    out, besides, done, tried = [], [], 0, []
    for m in _AT_WORD.finditer(text):
        word, quoted = m[1] or m[2], m[1] is not None
        if any(a <= m.start() < b for a, b in code) or not ("/" in word or "." in word):
            continue
        name = word if quoted else word.rstrip(_AFTER_FILE)
        end = m.end() if quoted else m.start() + 1 + len(name)
        error = mount(name) if name else ValueError("no name")
        if error is not None and not quoted and (short := name.rstrip(_AFTER_FILE + _CLOSING)) and short != name:
            again = mount(short)
            if again is None or looks_like_a_file(short):
                error, name, end = again, short, m.start() + 1 + len(short)
        if error is not None:
            if "\\" not in name and looks_like_a_file(name.replace(" ", "_") if quoted else name):
                tried.append((name, error))
            continue
        tried.append((name, None))
        before = text[done:m.start()]
        out += [before, text[m.start() + 1 : end]]
        besides.append(before)
        done = end
    if besides and not "".join([*besides, text[done:]]).strip(_AFTER_FILE + " \t\r\n"):
        return "", tried
    return "".join(out) + text[done:], tried

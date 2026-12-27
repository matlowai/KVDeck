"""`python3 -c "..."` and `node -e "..."`: whether the program in a command writes, by its own words.

A command that starts with python or node counts as one that only reads, since most of them are tests and small looks at a file. If the program
stands in the command and says that it writes, the files that this piece of the command names count as written to, as with `cp` or `>`. Then those
with a rule, and those that run by themselves later, are asked about; all others are not. A program in a file is not looked into, nor is a name that
the program puts together itself.
"""
from __future__ import annotations

import re

_QUOTES = r"""'[^']*'|\$'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\""""
_PROGRAM = re.compile(
    r"""(?<![\w./-])(?:[^\s'"]*/)?(?:python3?|node)"""
    r"""(?:\s+(?:-[XW]\s+|(?:-r|--require|--import|--loader)[\s=]+)[^\s'"]+|\s+-(?!-?(?:c|e|p|pe|eval|print)\b)(?![A-Za-z]*c[\s'"])[^\s'"]+)*"""  # `-B`, `-X utf8`
    rf"""\s+(?:-[A-Za-z]*c|-e|-p|-pe|--eval|--print)[\s=]*((?:{_QUOTES}|\\.|[^\s'"\\;&|<>()])*)""", re.S)
_QUOTED = re.compile(rf"\\.|(?:(?<=\s)|^)#[^\n]*|{_QUOTES}", re.S)
_IN_BRACKETS = r"(?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*"  # `open(os.path.join(os.getcwd(), 'a'), 'w')`
_WRITES = re.compile(
    rf"""\bopen\({_IN_BRACKETS},\s*(?:mode\s*=\s*)?['"](?:[rbt]*[wax]|[rbt]*\+)"""  # open(name, "w")
    r"""|\.open\(\s*(?:mode\s*=\s*)?['"](?:[rbt]*[wax]|[rbt]*\+)"""  # Path(name).open("w")
    r"""|\.(?:write_text|write_bytes|touch|unlink|symlink_to|hardlink_to|mkdir|rmdir|chmod|extractall|to_(?:csv|json|excel|parquet|pickle))\("""
    r"""|\.rename\((?!\s*(?:columns|index|mapper)\s*=)|\bPath\([^()]*\)\.replace\(|\binplace\s*=\s*(?:True|1)|\burlretrieve\("""
    r"""|\b(?:shutil\.(?:copy\w*|move|rmtree|unpack_archive|chown)|os\.(?:open|makedirs|mkdir|rmdir|removedirs|chmod|chown|rename|renames|replace|remove|unlink|symlink|link|truncate|system|popen|exec\w+|spawn\w+)|subprocess\.\w+)\("""
    r"""|\b(?:writeFile|appendFile|copyFile|rename|unlink|rm|rmdir|mkdir|chmod|cp|symlink|link|truncate|open)Sync\("""
    r"""|\bpromises\.(?:rename|unlink|rm|rmdir|mkdir|chmod|cp|symlink|link|truncate|open)\(|\bfs['"]?\)?\.(?:rename|unlink|rm|rmdir|mkdir|chmod|cp|symlink|link|truncate|open)\("""
    r"""|\b(?:writeFile|appendFile|copyFile|createWriteStream|execSync|execFileSync|spawn|spawnSync)\(|child_process""")


def _text(word: str) -> str:
    """What a shell makes of the word in which the program stands."""
    def one(m: re.Match[str]) -> str:
        if m[0][0] == "'":
            return m[0][1:-1]
        if m[0][0] == "\\":
            return m[0][1:]
        return re.sub(r"\\(.)", lambda c: "\n" if c[1] == "n" and m[0][0] == "$" else c[1], m[0].lstrip("$")[1:-1], flags=re.S)

    return re.sub(rf"{_QUOTES}|\\.", one, word, flags=re.S)


def writes(command: str) -> bool:
    """Whether a one-line program in this command says that it writes, deletes, or starts another program."""
    return any(_WRITES.search(_text(m[1])) for m in _PROGRAM.finditer(command))


def in_one_piece(command: str) -> str:
    """The command with no sign in such a program at which a shell would begin a new command: `;` in quotes belongs to the program."""
    quoted: list[tuple[int, int]] = []

    def one(m: re.Match[str]) -> str:
        if any(a < m.start() < b for a, b in quoted) or re.search(r"\$\(|`", re.sub(r"\$?'[^']*'", "", m[1])):  # a text about python, or the shell runs something in it
            return m[0]
        return m[0][:m.start(1) - m.start()] + re.sub(r"[;&|\n]+", " ", m[1])

    if _PROGRAM.search(command):
        quoted = [m.span() for m in _QUOTED.finditer(command)]
        return _PROGRAM.sub(one, command)
    return command

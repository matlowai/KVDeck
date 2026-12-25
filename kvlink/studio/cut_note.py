"""Text for a model that does not fit: cut it at the end of a line and say so.

A cut that is not said makes a model believe that it has seen everything. Text that fits comes back unchanged.
"""
from __future__ import annotations

from kvlink.shown_name import shown_name

MARK = "[Cut here:"


def cut_at_line(text: str, max_chars: int, *, of: str = "this text", more: str = "") -> str:
    """Whole lines of `text` within `max_chars`, then a note of what is left out.

    A line that could not be shown whole even alone is shown from its beginning, and the note says that.
    In `more`, `{next}` stands for the number of the first line that is not shown whole.
    """
    s = str(text or "")
    if len(s.rstrip("\n")) <= max_chars:
        return s[:max_chars]  # nothing but line ends is lost
    earlier = ""  # the note of a cut made before this one stays
    body, newline, last = s.rpartition("\n")
    if newline and last.startswith(MARK):
        s, earlier = body, "\n" + last
        if len(s) <= max_chars:
            return s + earlier
    total = s.count("\n") + (0 if s.endswith("\n") else 1)
    end = s.rfind("\n", 0, max_chars + 1)
    line_end = s.find("\n", end + 1)
    line_len = (len(s) if line_end < 0 else line_end) - end - 1
    if end <= 0 or line_len > max_chars:
        shown = s[:max_chars]
        number = shown.count("\n") + 1
        start = shown.rfind("\n") + 1
        line_end = s.find("\n", start)
        line_len = (len(s) if line_end < 0 else line_end) - start
        note = f"only the first {max_chars - start} of {line_len} characters of line {number} of {of} are shown."
        if number < total:
            note += f" The lines after it are not shown." if earlier else f" Lines {number + 1} to {total} are not shown."
        following = number
    else:
        shown = s[:end]
        following = shown.count("\n") + 2
        upto = "the end of what was left" if earlier else str(total)
        note = f"lines {following} to {upto} of {of} are not shown."
    if more:
        note += " " + more.replace("{next}", str(following))
    return f"{shown}\n{MARK} {note}]{earlier}"


def cut_middle(text: str, max_chars: int, *, head_ratio: float = 0.35) -> str:
    """The output of a command: whole lines from its beginning and its end, and between them which lines are missing and how to see them."""
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    room = max(0, max_chars - 220)  # the note
    end = s.rfind("\n", 0, int(room * head_ratio)) + 1
    start = s.find("\n", len(s) - (room - end)) + 1
    if not start or start >= len(s):  # one line longer than all there is room for
        start = len(s) - (room - end)
    first, last, total = s.count("\n", 0, end) + 1, s.count("\n", 0, start), s.count("\n") + (not s.endswith("\n"))
    if last < first or start and s[start - 1] != "\n":
        note = f"{start - end} of {len(s)} characters of this output are not shown, from line {first} on."
    else:
        note = f"lines {first} to {last} of {total} of this output are not shown."
    return f"{s[:end]}{MARK} {note} To see them, run the command again and pass its output through `sed -n '{first},{max(first, last)}p'`.]\n{s[start:]}"


def read_window(path: str, numbered: str, *, first: int, last: int, total: int, max_chars: int) -> str:
    """What the coding agent gets for `read_file` with a line range. `numbered` is a header line and the numbered lines."""
    if len(numbered) <= max_chars:
        return ""
    head = numbered.find("\n")
    end = numbered.rfind("\n", 0, max_chars + 1)
    if end > head:
        shown = numbered[:end]
        upto = first + shown.count("\n") - 1
        title = f"L{first}..{upto}"
        note = ""
    else:  # the first line of the range does not fit by itself
        shown = numbered[:max_chars]
        upto = first
        start = head + 1
        line_end = numbered.find("\n", start)
        length = (len(numbered) if line_end < 0 else line_end) - start
        title = f"L{first}..{first}, only the beginning of line {first}"
        note = (f"Line {first} is too long to show whole: only its first {max_chars - start} of {length} characters "
                "are shown, and read_file cannot show the rest of it. ")
    if upto < last:
        note += (f"Lines {upto + 1} to {last} of the range you asked for are not shown. "
                 f"Read on with start_line={upto + 1}. ")
    shown = shown.replace(f"(lines {first}..{last} of ", f"(lines {first}..{upto} of ", 1)
    return f"[READ_WINDOW {shown_name(path)} {title}]\n{shown}\n{MARK} {note}The file has {total} lines.]"

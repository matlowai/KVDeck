"""What an answer really did, in one line at its end: counted from the results of the tools, never from the words of the model.

A model sometimes writes that it has changed a file or that all tests pass, and nothing of it has run."""
from __future__ import annotations

import re
from typing import Any, Mapping

from kvlink.shown_name import shown_name

NOTHING = "No tool ran for this answer: no file was read or changed, and no command was run."
NAMED = 6  # files; the rest is a number
_PARTS = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'|(\|\||&&|\|&?|;|\n)", re.S)


def _short(command: str) -> str:
    """The end of a command, where the test run stands. Of one that ends with a text for a program (`<<'EOF'`, `-c "` and lines) the beginning."""
    lines = [p.strip() for p in command.split("\n") if p.strip()] or [""]
    line = lines[-1]
    if len(lines) > 1 and (not re.search(r"\w\w", line) or re.search(rf"<<-?\s*['\"]?{re.escape(line)}\b", command)):
        line = f"{lines[0]} ..."
    return shown_name(line if len(line) <= 90 else "..." + line[-87:])


def _piped(command: str) -> bool:
    """Whether the code at the end is that of `tail` in `pytest | tail`."""
    last = [m[1] for m in _PARTS.finditer(command) if m[1]]
    return bool(last) and last[-1] in ("|", "|&")


def _names(files: list[str]) -> str:
    more = f" and {len(files) - NAMED} more" if len(files) > NAMED else ""
    return ", ".join(map(shown_name, files[:NAMED])) + more


class WhatHappened:
    """Takes the events of an answer and says at its end what they come to."""

    def __init__(self) -> None:
        self.tools = 0
        self.changed: dict[str, str] = {}  # file -> "changed", "new" or "deleted"
        self.took_back = False  # what an earlier answer had changed (`undo_last_answer`)
        self.commands: list[tuple[str, Any, bool, Any, bool]] = []  # command, exit code, stopped before its end, whose code it is (None: not known), failed

    def _is(self, path: str, what: str) -> None:
        before = self.changed.get(path)
        if what == "deleted" and before == "new":
            del self.changed[path]
        else:
            self.changed[path] = "new" if what == "changed" and before == "new" else "changed" if what == "new" and before == "deleted" else what

    def takes(self, ev: Mapping[str, Any]) -> None:
        """The second name of each tool is that of Studio's agent (`studio_agent`)."""
        if ev.get("type") != "tool_result":
            return
        self.tools += 1
        tool, res = ev.get("tool"), ev.get("result") if isinstance(ev.get("result"), Mapping) else {}
        after = res.get("rescan") or {}  # Studio: the look at the folder after a command
        for paths, what in (
            (res.get("created_files") or after.get("created"), "new"),
            (res.get("refreshed_files") or [c["path"] for c in after.get("changed") or () if c["path"] not in after["created"]], "changed"),
            (res.get("deleted_files") or after.get("deleted"), "deleted"),
        ):
            for path in paths or ():
                self._is(str(path), what)
        self.took_back = self.took_back or tool == "undo_last_answer" and bool(res.get("mutated_paths"))
        if tool in ("bash", "run_command"):
            if "exit_code" in res:  # without one it was refused and did not run
                self.commands.append((str(res.get("command") or ""), res["exit_code"], bool(res.get("aborted") or res.get("timed_out")), res.get("exit_of"), bool(res.get("failed", res["exit_code"] != 0))))
        elif res.get("ok") and res.get("path") and (tool == "write" or tool == "edit" and res.get("replaced")):
            self._is(str(res["path"]), "new" if res.get("created") else "changed")
        elif res.get("ok") and tool in ("write_file", "edit_file"):
            for path in res.get("mutated_paths") or ():  # none: the text stood there already
                self._is(str(path), "new" if res.get("classification") == "CREATED" else "changed")

    def line(self) -> str:
        if not self.tools:
            return NOTHING
        files = [
            f"{len(names)} {'file' if len(names) == 1 else 'files'} {what} ({_names(names)})"
            for what in ("changed", "new", "deleted") if (names := sorted(p for p, w in self.changed.items() if w == what))
        ]
        said = (", ".join(files) or "no file changed") + ("; the change of an earlier answer was taken back" if self.took_back else "")
        if not self.commands:
            return f"What was really done: {said}; no command was run."
        command, code, stopped, whose, _ = self.commands[-1]
        failed = sum(bad for *_, bad in self.commands)
        n = len(self.commands)
        end = "was stopped" if stopped else f"ended with exit code {code}{f' ({whose})' if whose else ' (that of its last part)' if whose is None and _piped(command) else ''}"
        runs = "1 command run" if n == 1 else f"{n} commands run, {failed or 'none'} of them with an error; the last"
        return f"What was really done: {said}; {runs}: `{_short(command)}` {end}."

    def event(self) -> dict[str, Any]:
        """`short`: for the window, where a plain question should not carry a whole sentence."""
        return {
            "type": "what_happened", "text": self.line(), **({} if self.tools else {"short": "No file was read or changed, and no command was run."}), "files": dict(sorted(self.changed.items())),
            "commands": [{"command": c, "exit_code": code, "aborted": stopped} for c, code, stopped, *_ in self.commands],
        }

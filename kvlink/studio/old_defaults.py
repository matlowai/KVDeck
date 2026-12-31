"""Files that hold a former default as if somebody had chosen it: the rules, those for connected tools, and at the end the brake for thinking.

Rules files from before agents could write in the whole project.

KVDeck shipped "read-only" then, with five folders of its own as the exception, and Studio writes all rules into the file as soon
as the person changes any of them. So such a file says "read-only" although nobody chose it. Two things tell it from a choice:
the version (files with version 2 were written after the change, so there it is one), and the five shipped lines, which nobody
writes by hand. Whoever wrote a file by hand keeps what it says.
"""
from __future__ import annotations

from typing import Any, Mapping

RULES_VERSION = 2

_WRITABLE = [{"pattern": f"{folder}/**", "mode": "rw"} for folder in ("src", "kvlink", "studio", "tests", "chapters")]
_SHIPPED = [*_WRITABLE, {"pattern": "docs/**", "mode": "ro"}]


def _version(rules: Mapping[str, Any]) -> int:
    try:
        return int(rules.get("version") or 1)
    except (TypeError, ValueError):
        return 1


def without_old_default(rules: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """The rules without what only repeats the old shipped setting, and whether there was such a thing."""
    out = dict(rules)
    if _version(rules) >= RULES_VERSION:
        return out, False
    own = list(rules.get("rules") or [])
    if all(line in own for line in _WRITABLE) and rules.get("default_file_mode", "ro") == "ro":
        out.update(default_file_mode="rw", rules=[r for r in own if r not in _SHIPPED])
        return out, True
    if "default_file_mode" not in rules and any(r.get("mode") == "rw" for r in own):
        out["default_file_mode"] = "ro"  # somebody listed by hand where an agent may write, so not elsewhere
    return out, False


def agent_writes(default: str, old: bool) -> str:
    """One line for the page with the rules."""
    if default != "rw":
        return "Agents ask before each write, except where a rule below allows it."
    return (
        ("Changed with an update: your file said read-only only because KVDeck shipped it so. " if old else "")
        + "Agents write in this project without asking, and Undo takes it back. They ask before files that run by themselves later, "
        "such as .vscode, git hooks and CI. To be asked before each write, choose ro."
    )


_SHIPPED_FOR_MCP = {"default_tool_mode": "confirm", "allowed_auto_tools": ["list_tables", "describe_schema", "get_issue"]}


def without_old_mcp_rule(rules: Mapping[str, Any]) -> dict[str, Any]:
    """The rules without the question before each connected tool that KVDeck shipped until December 31, 2026 and wrote into every rules file: nobody
    chose it, and no choice on the page could end it. Whoever changed one of the two, or added something, keeps what the file says."""
    own = rules.get("mcp_policy")
    if not isinstance(own, Mapping) or {k: v for k, v in own.items() if k != "default_tool_ttl_turns"} != _SHIPPED_FOR_MCP:  # that one has nothing to do with asking
        return dict(rules)
    return {**rules, "mcp_policy": {k: v for k, v in own.items() if k not in _SHIPPED_FOR_MCP}}


BRAKE_MARK = "loop_breaker_default"  # in a settings file: the shipped mode of the KVDeck that wrote it


def chosen_brake(saved: Mapping[str, Any]) -> Any:
    """`loop_breaker_mode` from a settings file, None if nobody has chosen one. "monitor" was shipped until December 27, 2026, and was
    written with every other setting, so without the mark it is no choice."""
    mode = saved.get("loop_breaker_mode")
    return None if mode == "monitor" and BRAKE_MARK not in saved else mode

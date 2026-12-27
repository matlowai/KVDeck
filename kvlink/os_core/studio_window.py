"""The window of `kvdeck chat` in front of Studio's coding agent. So far only with `KVDECK_CHAT_AGENT=studio`.

The screen is the usual one (`tui.KVDeckTUI`). Behind it stands one `StudioAgent` for all questions of the window, so they are one conversation
of Studio's, with its files. The person sits here, so rights are those of the page: writes and commands go by the person's settings, and what
these want asked is asked here.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, TextIO

from kvlink.shown_name import shown_name
from kvlink.studio.cuts import CutUnclear
from kvlink.switches import by_command
from kvlink.talk_place import TalkPlace

from .backend_discovery import backend_error_message
from .studio_agent import SWITCH, StudioAgent

COMMANDS = (
    ("/mount FILE", "load a file"),
    ("/forget FILE", "take a loaded file out for good, with all that was stored behind it"),
    ("/bus", "show what is loaded"),
    ("/undo", "take back the last step: what an answer changed in the project, or a file that was loaded"),
    ("/new", "begin a new conversation; loaded files stay"),
    ("/think", "show or hide what the model thinks"),
    ("/model", "show the model and where questions go"),
    ("/settings [NAME on|off]", "show or change a setting"),
    ("/quit", "end"),
)
ELSEWHERE = f"is not in this window yet. The older agent has it: start kvdeck chat without {SWITCH}=studio"


class StudioWindow(StudioAgent):
    """Has what `KVDeckTUI` needs of a `KVOSRuntime`."""

    agent_loop = None
    own_commands = True  # every command but those of the screen comes here
    after_a_stop = "Stopped. What was done until then stays, and is in the conversation."

    def __init__(self, workspace: Path, adapter: Any, place: TalkPlace, *, keep: bool = True) -> None:
        super().__init__(workspace, adapter, keep=keep, person=True)
        self.place, self.keep = place, keep
        self.repairs = SimpleNamespace(working=contextlib.nullcontext)
        self.conversation = SimpleNamespace(at_start=lambda: "")

    def abort(self) -> None:
        """`run_agent_loop` has ended the answer itself."""

    def to_be_loaded(self, *_: Any) -> None:
        """Changing the model is not in this window yet."""

    def run_agent_loop(self, question: str, *, max_tokens: int) -> Iterator[dict[str, Any]]:
        try:
            with contextlib.closing(super().run_agent_loop(question, max_tokens=max_tokens)) as events:  # type: ignore[type-var]
                for ev in events:
                    if ev["type"] == "tool_result" and str(ev["result"].get("error") or "").startswith("Human rejected"):  # these words are for the model
                        ev = {**ev, "result": {**ev["result"], "error": "you said no, so it was not run"}}
                    yield ev
        finally:
            self.note(self.place, self.keep)

    def _files(self) -> list[dict[str, Any]]:
        k = self.kernel
        return [b for b in list(k.active_bricks) if not k._is_auto_anchor(b)]

    def status_summary(self) -> dict[str, Any]:
        from .cli import _window_of

        files = self._files()
        held = sum(int(b.get("est_tokens") or 0) or len(str(b.get("content") or "")) // 4 for b in files)
        return {"adapter": str(getattr(self.adapter, "name", "")), "model": str(getattr(self.adapter, "default_model", "") or ""), "mounted_bricks": len(files),
                "context_fill_pct": round(100 * held / max(1, _window_of(self.adapter)), 1)}

    def help_lines(self) -> list[tuple[str, str]]:
        return list(COMMANDS)

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        name, _, arg = line.strip().removeprefix("/").partition(" ")
        do = getattr(self, f"_do_{name.lower()}", None)
        if do is None:
            return {"ok": False, "error": f"/{shown_name(name)} {ELSEWHERE}"}
        try:
            return {"ok": True, "output": do(arg.strip())}
        except (CutUnclear, PermissionError, FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
        except (OSError, RuntimeError) as exc:
            if (said := backend_error_message(str(getattr(self.adapter, "base_url", "") or ""), exc)) is None:
                raise
            return {"ok": False, "error": said}

    def _do_mount(self, arg: str) -> str:
        if not arg:
            raise ValueError("Usage: /mount FILE")
        return f"Loaded {shown_name(self.load([arg])[0])}."

    def _do_forget(self, arg: str) -> str:
        if not arg:
            raise ValueError("Usage: /forget FILE")
        with contextlib.suppress(Exception):
            arg = self.kernel.guardrails.canonicalize_path(arg)[1]
        brick = next((b for b in [*self._files(), *self.kernel.vault_bricks.values()] if arg in (b.get("file"), b.get("source_file"))), None)
        if brick is None:
            raise ValueError(f"{shown_name(arg)} is not loaded. /bus shows what is.")
        res = self.kernel.forget_brick(str(brick["id"]))
        said = str(res.get("error") or f"{shown_name(arg)} is forgotten. {res.get('stays') or ''}")
        return "\n".join(filter(None, (said, res.get("soon"), res.get("elsewhere"))))

    def _do_bus(self, _: str) -> str:
        return "\n".join(shown_name(str(b.get("file") or b.get("title") or b["id"])) for b in self._files()) or "No file is loaded."

    def _do_undo(self, _: str) -> str:
        if self.keep and not self.kernel.undo_kept.alone:
            said = " Another KVDeck works on this project and keeps the steps; here only those of this window can be taken back."
        else:
            said = ""
        res = self.kernel.undo_event()
        if not res.get("ok"):
            raise ValueError(f"{res.get('error')}.{said}" if res.get("error") else "Nothing was taken back.")
        stays = [str(s) for s in res.get("stays") or ()]
        return f"Taken back: {res['label']}{'. Not taken back: ' + '; '.join(stays) if stays else ''}{said}"

    def _do_new(self, _: str) -> str:
        self.tid = ""
        return "New conversation. The files stay loaded."

    def _do_model(self, arg: str) -> str:
        if arg:
            raise ValueError(f"Changing the model {ELSEWHERE}. Or end this window and start it with --model NAME.")
        at = str(getattr(self.adapter, "base_url", "") or "")
        return f"{shown_name(self.status_summary()['model'] or 'The model of the server')} answers{f', at {at}' if at else ''}. {self.where_text_goes()}".rstrip()

    def _do_settings(self, arg: str) -> str:
        return by_command(self.kernel.guardrails.switches, arg)


def talk(agent: StudioWindow, args: argparse.Namespace, in_s: TextIO, out_s: TextIO) -> int:
    from .tui import KVDeckTUI

    if agent.keep and not agent.kernel.undo_kept.alone:
        print("KVDeck is open for this project a second time, its page or another window. Each has its own files loaded, a file that you forget in one "
              "stays loaded in the other until that is started again, and only the first keeps the steps for Undo.", file=sys.stderr)
    return KVDeckTUI(agent, stdin=in_s, stdout=out_s, max_tokens=int(args.max_tokens), ansi=False if args.no_tui else None, show_think=bool(args.show_think)).run_repl()

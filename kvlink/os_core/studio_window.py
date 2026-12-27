"""The window of `kvdeck chat` in front of Studio's coding agent. So far only with `KVDECK_CHAT_AGENT=studio`.

The screen is the usual one (`tui.KVDeckTUI`). Behind it stands one `StudioAgent` for all questions of the window, so they are one conversation
of Studio's, with its files. The person sits here, so rights are those of the page: writes and commands go by the person's settings, and what
these want asked is asked here.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import signal
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, TextIO

from kvlink.shown_name import plain_text, shown_name
from kvlink.studio.cuts import CutUnclear
from kvlink.switches import by_command
from kvlink.talk_place import TalkPlace

from .backend_bridge import resolve_model_id
from .backend_discovery import backend_error_message
from .studio_agent import SWITCH, StudioAgent, _held

COMMANDS = (
    ("/mount FILE", "load a file"),
    ("/forget FILE", "take a loaded file out for good, with all that was stored behind it"),
    ("/bus", "show what is loaded"),
    ("/undo", "take back all that the last answer changed in the project, or the file that was loaded last"),
    ("/redo", "bring back what /undo has just taken back in the project"),
    ("/new", "begin a new conversation; loaded files stay"),
    ("/think", "show or hide what the model thinks"),
    ("/model", "show the model and where questions go"),
    ("/settings [NAME on|off]", "show or change a setting; /settings commands ask|auto: whether the agent asks before each command"),
    ("/quit", "end"),
)
ELSEWHERE = f"is not in this window yet. The older agent has it: start kvdeck chat without {SWITCH}=studio"
OF_THE_OLDER = frozenset((  # `KVOSRuntime.handle_slash_command`
    "soul wrap rewind ask status mcp check canary core tree talks fork switch bookmark diff-branch gc ast-mount yoink notes reload-brick back reload compact compact-auto watch"
).split())


LAST = 60  # letters of the last question in the first screen, so that it stays one line


def _broke(exc: BaseException) -> str:
    """An error of KVDeck itself, short, with the place for a report."""
    at = traceback.extract_tb(exc.__traceback__)[-1:]
    where = f" ({Path(at[0].filename).name}, line {at[0].lineno})" if at else ""
    return f"KVDeck broke off: {type(exc).__name__}: {plain_text(' '.join(str(exc).split()))}{where}."


class StudioWindow(StudioAgent):
    """Has what `KVDeckTUI` needs of a `KVOSRuntime`."""

    agent_loop = None
    own_commands = True  # every command but those of the screen comes here
    after_a_stop = "Stopped. What was done until then stays, and is in the conversation."

    def __init__(self, workspace: Path, adapter: Any, place: TalkPlace, *, keep: bool = True) -> None:
        super().__init__(workspace, adapter, keep=keep, person=True)
        self.place, self.keep = place, keep
        self.repairs = SimpleNamespace(working=contextlib.nullcontext)
        self.conversation = SimpleNamespace(at_start=self._at_start)
        self._refused: set[str] = set()  # runs of which /undo has taken back what it could; the next one goes to the step before
        self._can_come_back = ""  # what the last /undo took back

    def _at_start(self) -> str:
        """For the first screen: which conversation this is."""
        if turns := (self.kernel.threads.get(self.tid) or {}).get("turns") or []:
            last = plain_text(" ".join(str(turns[-1].get("user") or "").split()))
            return (f"This conversation goes on: {len(turns)} question{'s' * (len(turns) > 1)} so far, the last: {last[:LAST]}{' ...' * (len(last) > LAST)}\n"
                    "/new begins a new one.")
        return "New conversation. kvdeck chat -c goes on with the last one." if self.keep and _held(self.place) else ""

    def abort(self) -> None:
        """`run_agent_loop` has ended the answer itself."""

    def to_be_loaded(self, *_: Any) -> None:
        """Changing the model is not in this window yet."""

    def run_agent_loop(self, question: str, *, max_tokens: int) -> Iterator[dict[str, Any]]:
        at_a_question = False
        try:
            with contextlib.closing(super().run_agent_loop(question, max_tokens=max_tokens)) as events:  # type: ignore[type-var]
                for ev in events:
                    if ev["type"] == "question":
                        def stop(ends: Callable[[], None] = ev["stop"]) -> None:
                            nonlocal at_a_question
                            at_a_question = True
                            ends()

                        ev = {**ev, "stop": stop}
                    elif ev["type"] == "tool_result" and (error := str(ev["result"].get("error") or "")):  # its words are for the model
                        if error.startswith("Human rejected"):
                            error = f"you {'stopped' if at_a_question else 'said no'}, so it was not run"
                        elif error.startswith("AccessDeniedByGuardrail"):
                            error = "KVDeck keeps this file from the agent: a rule of yours, or its own list of files with passwords (/settings)"
                        ev = {**ev, "result": {**ev["result"], "error": error.partition("\n")[0]}}
                    if ev["type"] == "tool_result" and ev.get("tool") == "terminal" and (out := str(ev["result"].get("raw_text") or "").partition("\n")[2]):
                        yield {"type": "tool_output", "tool": "terminal", "delta": f"{plain_text(out)}\n"}  # the page has a panel for it
                    yield ev
        except Exception as exc:
            if self._about_the_server(exc) is not None:
                raise  # the screen says it in words
            yield {"type": "last_step", "text": f"{_broke(exc)} What was done until then stays. You can ask again."}  # one answer less, and not the window
        finally:
            self.note(self.place, self.keep)

    def _files(self) -> list[dict[str, Any]]:
        k = self.kernel
        return [b for b in list(k.active_bricks) if not k._is_auto_anchor(b)]

    def _model(self) -> str:
        with contextlib.suppress(Exception):  # the server is away
            return resolve_model_id(self.adapter) or ""
        return str(getattr(self.adapter, "default_model", "") or "")

    def status_summary(self) -> dict[str, Any]:
        from .cli import _window_of

        files = self._files()
        held = sum(int(b.get("est_tokens") or 0) or len(str(b.get("content") or "")) // 4 for b in files)
        return {"adapter": str(getattr(self.adapter, "name", "")), "model": self._model(), "mounted_bricks": len(files),
                "context_fill_pct": round(100 * held / max(1, _window_of(self.adapter)), 1)}

    def help_lines(self) -> list[tuple[str, str]]:
        return list(COMMANDS)

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        name, _, arg = line.strip().removeprefix("/").partition(" ")
        do = getattr(self, f"_do_{name.lower()}", None)
        if do is None:
            return {"ok": False, "error": f"/{shown_name(name)} {ELSEWHERE}" if name.lower() in OF_THE_OLDER else f"Unknown command: /{shown_name(name)}. /help shows them all."}
        try:
            return {"ok": True, "output": do(arg.strip())}
        except (CutUnclear, PermissionError, FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": self._about_the_server(exc) or _broke(exc)}

    def _about_the_server(self, exc: BaseException) -> Optional[str]:
        return backend_error_message(str(getattr(self.adapter, "base_url", "") or ""), exc) if isinstance(exc, (OSError, RuntimeError)) else None

    def _do_mount(self, arg: str) -> str:
        if not arg:
            raise ValueError("Usage: /mount FILE")
        folder = False
        with contextlib.suppress(OSError, ValueError):
            folder = self.kernel.guardrails.canonicalize_path(arg)[0].is_dir()
        if folder:
            raise ValueError(f"{shown_name(arg)} is a folder. /mount loads one file; or ask, and the agent opens what it needs.")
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
        """All of an answer at once: half of its changes taken back would be a state that nobody made."""
        said = " Another KVDeck works on this project and keeps the steps; here only those of this window can be taken back." if self.keep and not self.kernel.undo_kept.alone else ""
        runs = self.kernel.agent_runs
        with self.kernel._lock:
            step = next((e for e in reversed(self.kernel.undo_stack) if not e["reverted"] and not e.get("aside") and e.get("run") not in self._refused), None)
            run = str((step or {}).get("run") or "")
            files = set(runs._changes(run)[0]) if run else set()
        if files:
            res = runs.undo(run)
            if not res["ok"] or res.get("stays"):
                self._refused.add(run)
            if not res["ok"]:
                raise ValueError(f"{res['error']} /undo again goes to the step before.{said}")
            self._can_come_back = str((runs._back or {}).get("run") or "")
            self._mark_turn(run, sorted(files - set(res["stays"])))
            return f"{res['text']} /redo brings it back.{said}"
        res = self.kernel.undo_event()  # a file that was loaded, or a step without an answer
        if not res.get("ok"):
            raise ValueError(("There is nothing to take back" if step is None else str(res.get("error") or "Nothing was taken back").rstrip(".")) + f".{said}")
        stays = [str(s) for s in res.get("stays") or ()]
        what = re.sub(r"^Mounted (.*) \(T\d\)", r"Loaded \1", str(res["label"]))
        return f"Taken back: {what}{'. Not taken back: ' + '; '.join(stays) if stays else ''}.{said}"

    def _do_redo(self, _: str) -> str:
        undo, self._can_come_back = self._can_come_back, ""
        res = self.kernel.agent_runs.again(undo) if undo else {"ok": False, "error": "There is nothing to bring back."}
        if not res["ok"]:
            raise ValueError(str(res["error"]))
        run = undo.partition(" ")[0]
        self._refused.discard(run)
        self._mark_turn(run, [])
        return f"Brought back. {res['text']}".rstrip()

    def _mark_turn(self, run: str, files: list[str]) -> None:
        """So that the model does not tell of changes that are not there any more (`stopping.as_told`)."""
        with self.kernel._lock:
            turn = next((t for thread in self.kernel.threads.values() for t in thread.get("turns") or () if (t.get("receipt") or {}).get("run") == run), None)
            if turn is not None:
                turn["receipt"]["taken_back"] = [f for f in files if self.kernel.model_may_see(f)]
        if turn is not None:
            self.kernel.time_machine.set_answer(str(turn["id"]), str(turn.get("assistant") or ""), turn["receipt"])

    def _do_new(self, _: str) -> str:
        self.tid = ""
        return "New conversation. The files stay loaded."

    def _do_model(self, arg: str) -> str:
        if arg:
            raise ValueError(f"Changing the model {ELSEWHERE}. Or end this window and start it with --model NAME.")
        at = str(getattr(self.adapter, "base_url", "") or "")
        there = True
        with contextlib.suppress(Exception):
            there = bool(self.adapter.health().get("live", True))
        does = "answers" if there else "does not answer now"
        return f"{shown_name(self._model() or 'The model of the server')} {does}{f', at {at}' if at else ''}. {self.where_text_goes()}".rstrip()

    def _do_settings(self, arg: str) -> str:
        said = arg.lower().split()
        if said[:1] == ["commands"]:
            if len(said) > 2 or said[1:] and said[1] not in ("ask", "auto"):
                raise ValueError("Say /settings commands ask or /settings commands auto.")
            if said[1:]:
                self.kernel.update_studio_config({"agent_commands": said[1]})
            return self._commands()
        return by_command(self.kernel.guardrails.switches, arg) + ("" if said else f"\n{self._commands()} Change it with /settings commands ask|auto.")

    def _commands(self) -> str:
        """The setting "Commands of the coding agent" of the page."""
        if self.kernel.config_store.get("agent_commands") == "ask":
            return "commands: ask. The agent asks before each command, except those that only look."
        return "commands: auto. The agent runs its commands without asking, except those that may do harm outside of the project."


def talk(agent: StudioWindow, args: argparse.Namespace, in_s: TextIO, out_s: TextIO) -> int:
    from .tui import KVDeckTUI

    if agent.keep and not agent.kernel.undo_kept.alone:
        print("KVDeck is open for this project a second time, its page or another window. Each has its own files loaded, a file that you forget in one "
              "leaves the other too, and only the first keeps the steps for Undo.", file=sys.stderr)
    with contextlib.redirect_stdout(out_s):  # `run` sends what the kernel prints elsewhere; the arrow keys and the earlier questions need the real one
        return _screen(KVDeckTUI(agent, stdin=in_s, stdout=out_s, max_tokens=int(args.max_tokens), ansi=False if args.no_tui else None, show_think=bool(args.show_think)), agent)


def _screen(tui: Any, agent: StudioWindow) -> int:
    with _closed_from_outside(tui):
        rc = tui.run_repl()
        if runs := agent.in_terminals():
            tui._write(f"Ended with this window: {', '.join(runs)}.\n")
        return rc


@contextlib.contextmanager
def _closed_from_outside(tui: Any) -> Iterator[None]:
    """Whoever closes the terminal, or ends the program from outside, in the middle of an answer: it ends as with Ctrl+C, and `-c` finds the question
    and what was done. Without this the signal ends the program at once, and the conversation knows nothing of it."""
    def gone(*_: Any) -> None:
        tui._write = tui._write_sync_frame = lambda *_: None  # there is no screen any more
        tui._read_line = lambda *_: None
        raise KeyboardInterrupt

    before: list[tuple[int, Callable[..., Any] | int | None]] = []
    for name in ("SIGHUP", "SIGTERM"):
        with contextlib.suppress(AttributeError, ValueError, OSError):  # Windows, or not the main thread
            before.append((getattr(signal, name), signal.signal(getattr(signal, name), gone)))
    try:
        yield
    finally:
        for number, handler in before:
            signal.signal(number, handler if handler is not None else signal.SIG_DFL)

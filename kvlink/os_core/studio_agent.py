"""`kvdeck chat -p` with Studio's coding agent instead of the terminal's own. Off for everybody: `KVDECK_CHAT_AGENT=studio` switches it on.

It opens Studio's kernel on the folder, without a server or a page, asks one question, and hands on what happens under the names that
`-p` and `--mode json` have (`run_one_shot`). The conversation is kept with Studio's, and what was changed can be taken back there with Undo.

Rights as `-p` has them: files are written and commands run without a question. The text of a hidden file does not reach the model, also not
through a command. With the setting "Commands of the coding agent" on "ask", only commands that look run, because nobody sits here to answer.

What the page had open stays as it was: its conversation, the files loaded in it, its notes.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Optional, Sequence, TextIO

from kvlink.shown_name import shown_name
from kvlink.studio.adapters import CloudAdapter
from kvlink.studio.cloud_models import OPENAI, is_official
from kvlink.typed_text import as_typed

from .agent_loop import NO_ANSWER
from .backend_discovery import backend_error_message
from .runtime import KVOSRuntime
from .what_happened import WhatHappened

SWITCH = "KVDECK_CHAT_AGENT"
NO_END_S = 7 * 86_400.0  # `-p` has no clock, and the kernel wants a number. A socket takes at most 24 days
# Not there yet. Each of them limits the agent, or names something of the other one, so it is said and not passed over.
NOT_YET = {
    "continue_session": "-c", "session": "--session", "tools": "--tools", "exclude_tools": "--exclude-tools", "no_tools": "--no-tools", "offline": "--offline",
    "no_context_files": "--no-context-files", "core": "--core", "rules_dir": "--rules-dir", "expose_kv_tools": "--expose-kv-tools", "oracle_model": "--oracle-model",
    "vram_budget": "--vram-budget",
}
_NAMES = {"token": "content", "reasoning": "think", "tool_parse_error": "parse_error_r4"}
_INSIDE = ("mount", "loop_telemetry", "entropy")  # for the instruments of the page
_LONG = ("updated_content", "for_model")  # whole files, and an output for the second time


def wanted(args: argparse.Namespace) -> bool:
    """Whether this call is for Studio's agent: the switch is on, and one question is asked."""
    choice = os.environ.get(SWITCH, "").strip().lower()
    if choice not in ("", "studio", "terminal"):
        print(f"{SWITCH}={shown_name(choice)} is not known, so the terminal's own agent answers. Known: studio, terminal.", file=sys.stderr)
    return choice == "studio" and args.mode != "rpc" and (args.print_mode or args.mode == "json")


def cannot(args: argparse.Namespace, adapter: Any) -> str:
    """Why Studio's agent does not take this call, or nothing."""
    typed = [flag for name, flag in NOT_YET.items() if getattr(args, name, None)]
    typed += ["--watch-mode"] * (args.watch_mode != "off") + ["--no-agent-loop"] * (not args.agent_loop)
    typed += [f"--soul {args.soul}"] * (args.soul != "strict_systems_engineer")
    if typed:
        return f"Studio's agent does not know {', '.join(typed)} here yet. Nothing was asked. Without {SWITCH}=studio the terminal's own agent answers."
    if isinstance(adapter, CloudAdapter) or is_official(OPENAI, str(getattr(adapter, "base_url", "") or "")):
        return f"Studio's agent works with a model server of your own, not with a cloud service. Nothing was asked. Without {SWITCH}=studio the terminal's own agent answers."
    return ""


class StudioAgent:
    """Has what `run_one_shot` needs of a `KVOSRuntime`."""

    where_text_goes = KVOSRuntime.where_text_goes
    oracle_adapter = None

    def __init__(self, workspace: Path, adapter: Any, *, keep: bool = True) -> None:
        from kvlink.studio.kernel import StudioKernel

        self.adapter = adapter
        self.kernel = k = StudioKernel(workspace, adapter=adapter, auto_persist=keep)
        k.deck._still += 1  # never taken back: which files the page had loaded is not written anew from here
        # Nobody sits here to answer.
        k.request_tool_approval_blocking = lambda *_, **__: False  # type: ignore[method-assign]
        k.was_answered = lambda *_: False  # type: ignore[method-assign]
        self._started: list[Any] = []  # commands, for the line about what they left running
        over = k.terminals.command_over
        k.terminals.command_over = lambda command: (self._started.append(command), over(command))[1]  # type: ignore[method-assign]
        self.tools = SimpleNamespace(left_running=self._left_running)

    def _left_running(self) -> str:
        from kvlink.studio.terminals import CommandOver

        them, self._started = self._started, []
        return CommandOver.one_line(them)

    def reset_abort(self) -> None:
        """Each question has a run of its own."""

    def is_there(self, name: str) -> bool:
        with contextlib.suppress(Exception):
            return bool(name.strip()) and self.kernel.guardrails.canonicalize_path(name)[0].is_file()
        return False

    def load(self, names: Sequence[str]) -> list[str]:
        """The files that the person has named with `@`, loaded as with a click on the page. A hidden one is refused."""
        k, loaded = self.kernel, []
        for name in names:
            if not self.is_there(name):
                raise FileNotFoundError(f"Workspace file not found: {shown_name(name)}")
            rel = k.guardrails.canonicalize_path(name)[1]
            if not k.model_may_see(rel):
                raise PermissionError(f"{shown_name(rel)} is not loaded: it is hidden from models.")
            loaded.append(str(k.mount_file(rel)["brick"].get("file") or rel))
        return loaded

    def _conversation(self, question: str) -> str:
        """A new one, open in here only: the page finds the one that it had."""
        k = self.kernel
        tid = str(k.create_thread(title=question.strip().partition("\n")[0], select=False)["id"])
        with k._lock:
            k.active_thread_id = tid
            k.working_memory.reset()
        return tid

    def run_agent_loop(self, question: str, *, max_tokens: int) -> Iterator[dict[str, Any]]:
        """One question. Ctrl+C ends it as Stop on the page does: what was done until then is kept and told."""
        k, tid, happens = self.kernel, self._conversation(question), queue.Queue()
        seen = self._look(tid)
        may_ask = k.config_store.get("agent_commands") == "ask"

        def work() -> None:
            try:
                for event in k.run_coding_agent_turn(
                    question, thread_id=tid, max_tokens=max_tokens, timeout_s=NO_END_S, auto_approve_writes=True,
                    auto_approve_commands=not may_ask, interactive_approvals=may_ask,
                ):
                    happens.put(seen.look(*event))
                happens.put(None)
            except BaseException as exc:
                happens.put(exc)

        thread = threading.Thread(target=work, name="studio-agent", daemon=True)
        thread.start()
        stopped: Optional[KeyboardInterrupt] = None
        told, over = _Told(), False
        try:
            while not over:
                try:
                    event = happens.get()
                except KeyboardInterrupt as exc:
                    if stopped is not None:  # asked twice: go now
                        raise
                    stopped = exc
                    seen.stop()
                    continue
                over = event is None or isinstance(event, BaseException)
                if isinstance(event, BaseException):
                    yield from told.at_the_end()
                    raise event
                if event is not None:
                    yield from told.takes(*event)
            if line := self._left_running():
                yield {"type": "left_running", "text": line}
            if stopped is not None:
                raise stopped
        finally:
            if not over:  # whoever listened has gone
                seen.stop()
            if stopped is None or over:
                thread.join()

    def _look(self, tid: str) -> SimpleNamespace:
        """A hand on the run: what its tools give back, whole, and the rule that no text of a hidden file goes along with an output."""
        k, seen = self.kernel, SimpleNamespace(runner=None, stopped=False, out=None)

        def look(name: str, data: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
            """Called with each event, in the thread of the run. There is one before the first tool."""
            if seen.runner is None and (runner := k._active_coding_runners.get(tid)) is not None:
                box = runner.toolbox
                if box.auto_approve_commands:
                    box.may_show = ()  # else a command run without a question shows the model what the person would see
                execute = box.execute

                def and_note(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
                    seen.out = execute(name, args)
                    return seen.out

                box.execute, seen.runner = and_note, runner
                if seen.stopped:
                    runner.abort()
            if name == "tool_call":
                seen.out = None  # what comes from here to its result belongs to this call
            elif name == "tool_result":  # none was noted: the call was answered without running, as an edit that the same answer has twice
                out = seen.out if seen.out is not None else {key: data.get(key) for key in ("ok", "summary", "mutated_paths")}
                return name, {**data, "result": {key: v for key, v in out.items() if key not in _LONG}}
            return name, dict(data)

        def stop() -> None:
            seen.stopped = True
            if (runner := seen.runner or k._active_coding_runners.get(tid)) is not None:
                runner.abort()

        seen.look, seen.stop = look, stop
        return seen

    def close(self) -> None:
        self.kernel.close()


class _Told:
    """The events of Studio's agent under the names that `kvdeck chat` has."""

    def __init__(self) -> None:
        self.done, self.round, self.said, self.whole, self.ended = WhatHappened(), 0, "", "", False

    def at_the_end(self) -> Iterator[dict[str, Any]]:
        if self.done.tools and not self.ended:  # stopped by an error
            yield self.done.event()

    def takes(self, name: str, data: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        if (number := int(data.get("round") or 0)) > self.round:
            self.round, self.said = number, ""
            yield {"type": "round_start", "round": number, "max_rounds": None}
        if name == "done":
            yield from self._ends(data)
            return
        if name in _INSIDE:
            return
        ev: dict[str, Any] = {"type": _NAMES.get(name, name), **{key: v for key, v in data.items() if key != "thread_id"}}
        if name == "token":
            self.said += str(data.get("delta") or "")
            self.whole += str(data.get("delta") or "")
        elif name == "tool_stream":
            ev = {"type": "tool_output", "round": data.get("round"), "tool": data.get("tool"), "delta": data.get("chunk")}
        elif name == "tool_result":
            self.done.takes(ev)
        elif name == "context_relief" and (text := data.get("text") or data.get("action") == "left_out" and data.get("honest_label")):
            ev.update(type="card_full", text=text)
        yield ev

    def _ends(self, data: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        final, ok = str(data.get("final_text") or ""), bool(data.get("ok"))
        words = "" if final.strip() in self.whole else final[len(os.path.commonprefix([self.said, final])):]  # why it has ended stands only there
        if not final.strip() and not ok and not data.get("aborted"):
            words = final = NO_ANSWER
        if words.strip():
            yield {"type": "content", "delta": f"\n\n{words.strip()}" if self.said.strip() else words.strip()}
        yield self.done.event()
        self.ended = True
        keys = ("rounds", "failure_reason", "aborted", "tool_events", "thread_id", "turn_id", "mean_gen", "max_gen", "cutoffs", "think_tokens", "total_gen",
                "prompt_tokens", "cached_tokens", "bricks_mounted", "unreadable_tool_calls", "wall_s")
        yield {"type": "loop_done", "ok": ok, "final_text": final, **{key: data.get(key) for key in keys}}


def run(args: argparse.Namespace, adapter: Any, in_s: TextIO, out_s: TextIO, *, say_where: bool = False) -> int:
    from .cli import parse_positional_prompt_args, run_one_shot

    if line := cannot(args, adapter):
        print(line, file=sys.stderr)
        return 2
    with contextlib.redirect_stdout(sys.stderr):  # the kernel has things to say at its start; standard output is for the answer
        agent = StudioAgent(Path(args.workspace).resolve(), adapter, keep=not args.no_session)
        k = agent.kernel
        try:
            names, words = parse_positional_prompt_args(args.prompt_args, agent.is_there)
            piped = "" if getattr(in_s, "isatty", lambda: True)() else in_s.read().strip()
            try:
                files = agent.load(names)
            except (PermissionError, FileNotFoundError, ValueError) as exc:
                print(exc, file=sys.stderr)
                return 2
            except (OSError, RuntimeError) as exc:
                if (said := backend_error_message(str(getattr(adapter, "base_url", "") or ""), exc)) is None:
                    raise
                print(said, file=sys.stderr)
                return 2
            question = "\n\n".join(filter(None, [*(f"[Attached file: {shown_name(f)}]" for f in files), as_typed(words), piped]))
            if not question:
                return 0
            if where := agent.where_text_goes(only_by_variable=not say_where):
                print(where, file=sys.stderr)
            try:
                return run_one_shot(agent, question, mode=args.mode, max_tokens=int(args.max_tokens), stdout=out_s)  # type: ignore[arg-type]
            except KeyboardInterrupt:
                print("Stopped.", file=sys.stderr)
                return 130
        finally:
            if not k.undo_kept.alone and not args.no_session and any(e.get("run") for e in k.undo_stack):
                print("KVDeck's page is open on this project. It cannot take back what was changed here; Git can.", file=sys.stderr)
            agent.close()

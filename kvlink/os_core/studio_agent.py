"""One question to `kvdeck chat` (`-p`, `--mode json`, or a question behind the command) is answered by Studio's coding agent.

It opens Studio's kernel on the folder, without a server or a page, asks the question, and hands on what happens under the names that
`-p` and `--mode json` have (`run_one_shot`). The conversation is kept with Studio's, and what was changed can be taken back there with Undo.

The window of `kvdeck chat` has the same agent behind it (`studio_window`).

Rights as `-p` has them: files are written and commands run without a question. `--no-tools`, `--tools` and `--exclude-tools` hold where a
tool would run (`CodingToolbox.allowed_tools`), whatever the model calls. The text of a hidden file does not reach the model, also not
through a command. With the setting "Commands of the coding agent" on "ask", only commands that look run, because nobody sits here to answer.

What the page had open stays as it was: its conversation, the files loaded in it, its notes.

The terminal's older agent (`agent_loop`) answers where an option asks for something that only it has (`needs_the_older`), and always with
`KVDECK_CHAT_AGENT=old`. A conversation goes on (`-c`) with the agent that held it.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Optional, Sequence, TextIO

from kvlink.shown_name import plain_text, shown_name
from kvlink.studio import agent_runs, going_on, kept_texts, stopping, take_back, talks
from kvlink.studio.adapters import CloudAdapter
from kvlink.studio.cloud_models import OPENAI, is_official
from kvlink.studio.cuts import CutUnclear
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.talk_place import TalkPlace
from kvlink.typed_text import as_typed
from kvlink.studio.tool_registry import SKILL_DESCRIPTION_CHARS

from .agent_loop import NO_ANSWER
from .backend_discovery import backend_error_message
from .discovery import discover_context_files, discover_skills, render_context_files_section, render_skill_index
from .runtime import KVOSRuntime
from .what_happened import WhatHappened

SWITCH = "KVDECK_CHAT_AGENT"
OLDER = ("old", "terminal")
TALKS = "studio_talks.jsonl"  # beside the talks of the older agent: which of Studio's conversations were held in the terminal, and when
# The names of the tools as `--tools` and `--mode json` have had them, and what does the same here.
GROUPS = {
    "read": ("read_file", "list_files", "grep_code", "mem_search"), "write": ("write_file", "undo_last_answer"), "edit": ("edit_file",), "bash": ("run_command", "terminal"),
    "mem.search": ("mem_search",),
}
OWN = frozenset({"list_files", "grep_code", "mem_search", "read_file", "edit_file", "write_file", "undo_last_answer", "run_command", "terminal", "kv_w0_pin", "kv_w0_unpin", "kv_offload"})
OF_THE_OLDER = frozenset({"consult_oracle", "mcp_discover", "mcp_call", "ast.mount", "kv.yoink", "kv.reload", "kv.update_memory", "kv.commit_turn"})
_TOOLS = {"read_file": "read", "write_file": "write", "edit_file": "edit", "run_command": "bash"}
_NAMES = {"token": "content", "reasoning": "think", "tool_parse_error": "parse_error_r4"}
_INSIDE = ("mount", "loop_telemetry", "entropy")  # for the instruments of the page
NO_WORD = "(The model server has given no answer, not a word. What was done so far stays. Ask again.)"
SHOWN = 40  # lines of a file in a question; the number of the others is said
_LONG = ("updated_content", "for_model")  # whole files, and an output for the second time


def _listed(raw: Optional[str]) -> Optional[list[str]]:
    return None if raw is None else [name for part in raw.split(",") if (name := part.strip())]


def _part(title: str, text: str, most: Optional[int] = None) -> str:
    lines = [f"  {line}" for line in plain_text(text).split("\n")]
    if lines[-1] == "  ":
        lines.pop()
    more = len(lines) - most if most else 0
    return "\n".join([title, *(lines[:most] if more > 0 else lines), *([f"  ... and {more:,} more lines"] if more > 0 else [])])


def _meant(names: Sequence[str]) -> frozenset[str]:
    return frozenset(tool for name in names for tool in GROUPS.get(name, (name,)))


def only_tools(args: argparse.Namespace) -> Optional[frozenset[str]]:
    """The tools that may run. None: the person has not limited them."""
    allowed, without = _listed(args.tools), _listed(args.exclude_tools)
    if args.no_tools:
        return frozenset()
    if allowed is None and not without:
        return None
    gone = _meant(without or ())
    if gone & {"write_file", "edit_file"}:  # whoever names one of these wants the agent to leave files alone, or some ways to change them. Before this tool that was all of them
        gone |= {take_back.TOOL}
    return (OWN if allowed is None else _meant(allowed) & OWN) - gone


def one_question(args: argparse.Namespace) -> bool:
    """Else it is the window."""
    return bool(args.print_mode or args.mode == "json" or any(a.strip() for a in args.prompt_args))


def wanted(args: argparse.Namespace) -> bool:
    """Whether Studio's agent shall answer: unless the person has chosen the older one, and not for a program that talks to KVDeck line by line."""
    choice = os.environ.get(SWITCH, "").strip().lower()
    if choice not in ("", "studio", *OLDER):
        print(f"{SWITCH}={shown_name(choice)} is not known, so the usual agent answers. Known: old.", file=sys.stderr)
    return choice not in OLDER and args.mode != "rpc"


def _own_tools_there(place: TalkPlace) -> str:
    """Tools that the person has given the older agent in this project."""
    for file in (place.project / "mcp.json", place.project / ".kv_os" / "mcp.json"):
        with contextlib.suppress(OSError, ValueError):
            said = json.loads(file.read_bytes())
            if isinstance(said, dict) and any(said.values()):
                return shown_name(file.relative_to(place.project).as_posix())
    return ".kv_os/extensions" if any((place.project / ".kv_os" / "extensions").glob("*.py")) else ""


def _own_commands_there(place: TalkPlace) -> str:
    """Commands and skills of the person's own in KVDeck's folder, which Studio's agent must not read. Those in .kvdeck and .agents it has too."""
    return next((f".kv_os/{name}" for name in ("prompts", "skills") if any((place.project / ".kv_os" / name).rglob("*.md"))), "")


def needs_the_older(args: argparse.Namespace, adapter: Any, place: TalkPlace) -> list[str]:
    """What of this call only the older agent can do."""
    typed = [flag for name, flag in (("session", "--session"), ("core", "--core"), ("rules_dir", "--rules-dir"), ("expose_kv_tools", "--expose-kv-tools"),
                                     ("oracle_model", "--oracle-model"), ("vram_budget", "--vram-budget")) if getattr(args, name) not in (None, False, "")]
    typed += ["--watch-mode"] * (args.watch_mode != "off") + ["--no-agent-loop"] * (not args.agent_loop)
    typed += ["--soul"] * (args.soul != "strict_systems_engineer") + ["--adapter"] * (args.adapter in ("transformers", "pytorch"))
    if adapter is not None and not hasattr(adapter, "health"):  # handed over by a program
        typed.append("the adapter")
    if isinstance(adapter, CloudAdapter) or is_official(OPENAI, str(getattr(adapter, "base_url", "") or "")):
        typed.append("a cloud service")  # Studio's agent has not been tried with a real one
    typed += ["--sidecar"] * bool(args.sidecar and args.sidecar != os.environ.get("KVDECK_SIDECAR_URL"))
    allowed = _listed(args.tools)
    typed += ["--tools"] * bool(allowed and not args.no_tools and any(name not in GROUPS and name not in OWN for name in allowed))
    if place.in_project and not args.no_session:
        typed.append("talks kept in the project")
    if not args.no_tools and allowed is None and (own := _own_tools_there(place)):
        typed.append(own)
    if not one_question(args) and (own := _own_commands_there(place)):
        typed.append(own)
    return typed


def why_the_older(args: argparse.Namespace, adapter: Any, place: TalkPlace) -> str:
    """For the older window, when somebody types a command of the newer one there."""
    if os.environ.get(SWITCH, "").strip().lower() in OLDER:
        return f"{SWITCH}=old is set"
    if why := needs_the_older(args, adapter, place):
        return f"it is needed for: {', '.join(why)}"
    return "it has held this conversation. kvdeck chat without -c begins one with the newer agent"


def refused(args: argparse.Namespace) -> str:
    """A name behind `--exclude-tools` that no tool has: whoever typed `bsh` believes that no command can run."""
    odd = [name for name in _listed(args.exclude_tools) or () if name not in GROUPS and name not in OWN | OF_THE_OLDER]
    if not odd or args.no_tools:
        return ""
    return f"--exclude-tools: there is no tool {', '.join(map(shown_name, odd))}. Nothing was asked. Known: {', '.join([*GROUPS, *sorted(OWN)])}."


def _held(place: TalkPlace) -> list[tuple[float, str, str]]:
    """Studio's conversations that were held in the terminal, the newest first: when, its number, and the folder's path at that time."""
    out: dict[str, tuple[float, str, str]] = {}
    for folder in place.places():
        with contextlib.suppress(OSError):
            for line in (folder / TALKS).read_bytes().splitlines():
                with contextlib.suppress(ValueError, TypeError, KeyError):  # a line that broke off
                    row = json.loads(line)
                    tid = str(row["thread"])
                    out[tid] = max(out.get(tid, (0.0, "", "")), (float(row["at"]), tid, str(row.get("folder") or "")))
    return sorted(out.values(), reverse=True)


def _note(place: TalkPlace, tid: str, at: float) -> None:
    with contextlib.suppress(OSError):  # the conversation itself is kept; only -c will not find it
        place.note()
        place.folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(place.folder / TALKS, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write((json.dumps({"thread": tid, "at": at, "folder": str(place.project)}) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())


def newer_one(args: argparse.Namespace, adapter: Any, place: TalkPlace) -> str:
    """For `-c` with the older agent, which cannot open a conversation of Studio's."""
    held = _held(place)
    if not held or place.taken and place.taken.at > held[0][0]:
        return ""
    goes_on = "This goes on with the one before it" if place.taken else "A new one begins"
    if args.mode != "rpc":
        how = f"That one goes on without: {', '.join(needs_the_older(args, adapter, place) or [f'{SWITCH}=old'])}"
    else:
        how = "That one goes on with: kvdeck chat -c"
    return f"The last conversation here was held with Studio's coding agent and is kept with Studio's. {goes_on}. {how}"


class ForTheOlder(Exception):
    """Only the older agent can do this, and nothing has been asked yet."""


class StudioAgent:
    """Has what `run_one_shot` needs of a `KVOSRuntime`."""

    where_text_goes = KVOSRuntime.where_text_goes
    oracle_adapter = None

    def __init__(self, workspace: Path, adapter: Any, *, keep: bool = True, person: bool = False, place: Optional[TalkPlace] = None) -> None:
        """`person`: somebody sits here, reads the events, and answers those of type "question". `place`: where `-c` finds the conversation."""
        from kvlink.studio.kernel import StudioKernel

        self.only: Optional[frozenset[str]] = None  # the tools that may run
        self.reads_notes = True  # AGENTS.md and CLAUDE.md
        self.tid = ""  # the conversation that goes on, or the one that was begun
        self.kernel = k = StudioKernel(workspace, adapter=adapter, auto_persist=keep)
        k.store_for_agent()
        k.read_ahead.agent_only = True  # nobody asks the page's chat from here
        k.deck._still += 1  # never taken back: which files the page had loaded is not written anew from here
        self.lines = going_on.Lines(k)  # a question is on the disk from the moment it is asked, and one that KVDeck was killed over is taken in here
        self.open_here = talks.Open(k, talks.WINDOW)
        self.person, self.place = person, place if keep else None
        self._last_call: Mapping[str, Any] = {}  # what the model wanted in its last call
        self._happens: Optional[queue.Queue[Any]] = None  # of the question that is being answered
        self._untold: list[str] = []  # came between two questions
        self._during: Optional[list[str]] = None  # what the page would show while a command of the window works
        emit = k.emit

        def and_ask(name: str, data: dict[str, Any], **more: Any) -> dict[str, Any]:
            if name == "approval_required" and person and self._happens is not None:
                self._happens.put(("question", data))
            if name == "notice" and (data.get("left_the_deck") or data.get("from_disk")):  # the page shows it by itself
                if (now := self._happens) is not None:
                    now.put(("context_relief", {"text": data["text"]}))
                else:
                    self._untold.append(data["text"])
            elif name == "notice" and self._during is not None and not data.get("quiet") and data.get("text"):
                self._during.append(str(data["text"]))
            return emit(name, data, **more)

        k.emit = and_ask  # type: ignore[method-assign]
        if not person:
            k.store_when_quiet = lambda: None  # type: ignore[method-assign]  # one question, and then this ends: no next one would find the files stored
            k.request_tool_approval_blocking = lambda *_, **__: False  # type: ignore[method-assign]
            k.was_answered = lambda *_: False  # type: ignore[method-assign]
        if person:
            k.before_storing = lambda name: self._happens.put(("reads", {"file": name})) if self._happens is not None else None
        self._told_running: list[str] = []
        self._started: list[Any] = []  # commands, for the line about what they left running
        over = k.terminals.command_over
        k.terminals.command_over = lambda command: (self._started.append(command), over(command))[1]  # type: ignore[method-assign]
        self.tools = SimpleNamespace(left_running=self._left_running)

    @property
    def adapter(self) -> Any:
        """The model server that answers now. The person can change it."""
        return self.kernel.adapter

    def _left_running(self) -> str:
        from kvlink.studio.terminals import CommandOver

        them, self._started = self._started, []
        said, runs = [CommandOver.one_line(them)], self.in_terminals()
        if runs and runs != self._told_running:
            what = f"Still running in {'a terminal' if len(runs) == 1 else 'terminals'} of the agent: {', '.join(runs)}."
            said.append(f"{what} {'It ends' if len(runs) == 1 else 'They end'} {'when you leave this window, or ask the agent to end it' if self.person else 'now, with this question. The window of kvdeck chat keeps it as long as it is open'}.")
        self._told_running = runs
        return "\n".join(filter(None, said))

    def in_terminals(self) -> list[str]:
        """What the agent has left running where nobody sees it: here is no panel with its terminals."""
        out = []
        for t in self.kernel.terminals.all():
            with contextlib.suppress(Exception):  # it ends in this moment
                if t.ended is None and (runs := t.runs() or t.goes_on()):
                    out.append(f"`{shown_name(runs)}`")
        return out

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
            if why := k.guardrails.refuses_by_name(name):
                raise PermissionError(f"{shown_name(name)} is not loaded: {why}")
            if not k.model_may_see(rel):  # hidden or locked, and the person names it: Studio's agent leaves its text out all the same, the older one sends it
                if self.tid:
                    raise PermissionError(f"{shown_name(name)} is not loaded: your Guardrails or KVDeck's own list hide it from models. Without -c it goes along.")
                raise ForTheOlder
            loaded.append(str(k.mount_file(rel)["brick"].get("file") or rel))
            k.forgotten_since.loaded_again(loaded[-1])  # the kernel notes it only where the page's files are kept
        return loaded

    def goes_on(self, tid: str) -> None:
        """An earlier conversation with its files and notes, as `StudioKernel.select_thread` opens it, but only in here."""
        k, mark = self.kernel, f"terminal {tid}"
        if self.tid:
            k._persist_thread_context(self.tid)  # with the files that it has now
        with k.steps_of_an_agent(who=mark):  # the files that come with it are no steps for Undo
            with k._lock:
                if tid in k.threads:
                    k.threads[tid].update(k.time_machine.read_again(tid))  # the page may have it open, with other files by now
                k.active_thread_id = self.tid = tid
                thr = copy.deepcopy(k.threads[tid])
            k._fronts.open_thread(tid)
            k._restore_bricks_for_context(
                project_id=None, mounted_targets=[*(thr.get("mounted_brick_ids") or []), *k._thread_files(tid)[1]], hot_target=thr.get("hot_brick_id"),
                w0_snapshot=thr.get("w0_snapshot"))
        with k._lock:
            k.undo_stack = [e for e in k.undo_stack if e.get("who") != mark]
        k.time_machine.opened(tid, k.working_memory.snapshot())
        self.open_here.now(tid)

    def _for_model(self, path: Path) -> tuple[Optional[str], str]:
        """A file that the program itself looks up: what a model may have of it, and its name in the project. None: as it is, for it lies outside."""
        k = self.kernel
        if not path.is_relative_to(k.workspace_root):
            return None, ""
        try:
            return k.read_for_model(path.relative_to(k.workspace_root).as_posix())
        except Exception:  # it is not for models
            return "", ""

    def skills(self) -> list[Any]:
        """The SKILL.md files of the project (.kvdeck/skills, .agents/skills), as the older agent finds them."""
        return discover_skills(self.kernel.workspace_root, cut_text=lambda path: self._for_model(path)[0], description_chars=SKILL_DESCRIPTION_CHARS)

    def _notes(self) -> str:
        """What the project says to agents, as the older agent sends it: AGENTS.md and CLAUDE.md, also from the folders above. With the files that
        it is from, so that it is made again when the person cuts something out of one or hides it."""
        k = self.kernel
        told: set[str] = set()  # not at `self` before it is whole: the reading ahead makes these notes in another thread, perhaps beside a question
        cuts = kept_texts.known(k)

        def text(path: Path) -> Optional[str]:
            said, rel = self._for_model(path)
            if rel:
                told.add(rel)
            return said

        name = shown_name(k.workspace_root.name)
        where = f"Paths begin in the top folder of the project, and commands run in it: `src/a.py`, not `{name}/src/a.py`."  # else some models put its name in front
        there = [s for s in self.skills() if not k.guardrails.person_hides(s.path)]
        skills = render_skill_index(there)
        notes = where
        if self.reads_notes:
            notes += "\n\n" + render_context_files_section(discover_context_files(k.workspace_root, hidden=k.guardrails.person_hides, cut_text=text))
        if skills:
            notes += "\n\n" + skills
        self._told_files = told
        files = frozenset({*told, *(s.rel_path for s in there)})
        return kept_texts.Kept(notes, [kept_texts.Source(files, cuts), kept_texts.Source(files, None)])

    def deleted(self) -> str:
        """If the conversation that is open here was deleted elsewhere: a sentence about it, and none is open any more."""
        self.lines.look()
        if not self.tid or not (why := talks.why_gone(self.kernel, self.tid)):
            return ""
        self.tid = ""
        self.open_here.now("")
        return why

    def _conversation(self, question: str) -> str:
        """The one that goes on, or a new one, open in here only: the page finds the one that it had."""
        k = self.kernel
        if self.tid:
            return self.tid
        self.tid = tid = str(k.create_thread(title=question.strip().partition("\n")[0], select=False)["id"])
        with k._lock:
            k.active_thread_id = tid
            k.working_memory.reset()
        self.open_here.now(tid)
        return tid

    def run_agent_loop(self, question: str, *, max_tokens: int) -> Iterator[dict[str, Any]]:
        """One question. Ctrl+C ends it as Stop on the page does: what was done until then is kept and told."""
        if why := self.deleted():
            yield {"type": "last_step", "text": f"{why} Your question was not sent. If you ask it again, it begins a new conversation."}
            return
        k, tid, happens = self.kernel, self._conversation(question), queue.Queue()
        self._happens = happens
        if self.place is not None:
            _note(self.place, tid, time.time())  # now, for `-c` after a power cut
        with contextlib.suppress(OSError):  # the question looks again
            k.read_changed_files()  # before the agent works: after that nobody can tell who has changed a file, and the person does not hear of it
        while self._untold:
            happens.put(("context_relief", {"text": self._untold.pop(0)}))
        answer = stopping.Answer(tid)  # Stop also ends the waiting for a yes
        seen = self._look(tid, answer)
        may_ask = k.config_store.get("agent_commands") == "ask"

        def work() -> None:
            with stopping.belongs_to(answer):  # its connections too, or a server that only keeps the line open would hold up the first Ctrl+C
                answers()

        def answers() -> None:
            try:
                with self.lines.begin(answer, question, "coding_agent") as line:
                    try:
                        for event in k.run_coding_agent_turn(
                            question, thread_id=tid, max_tokens=max_tokens, auto_approve_writes=not self.person,
                            auto_approve_commands=not may_ask and not self.person, interactive_approvals=may_ask or self.person,
                            only_tools=self.only, project_notes=self._notes,
                        ):
                            line.say(*event)
                            now = seen.look(*event)
                            for receipt in seen.receipts():
                                happens.put(("round_done", receipt))
                            happens.put(now)
                    except Exception as exc:
                        line.error = str(exc) or type(exc).__name__  # for the question, if nothing else is kept of this answer
                        raise
                happens.put(None)
            except BaseException as exc:
                happens.put(exc)

        thread = threading.Thread(target=work, name="studio-agent", daemon=True)
        thread.start()
        stopped: Optional[KeyboardInterrupt] = None
        told, over = _Told(k.workspace_root), False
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
                if event is not None and event[0] == "question":
                    if stopped is None and (question := self._question(event[1])):
                        def stop() -> None:  # Ctrl+C at the question
                            nonlocal stopped
                            stopped = KeyboardInterrupt()
                            seen.stop()

                        yield {**question, "stop": stop}
                elif event is not None and not (event[0] == "live" and stopped is not None):  # after Ctrl+C nobody wants the rest of it
                    if event[0] == "tool_call":
                        self._last_call = event[1].get("arguments") or {}
                    yield from told.takes(*event)
            if self.person and (why := self.deleted()):  # while it was answered
                yield {"type": "card_full", "text": f"{why}{' This answer is not kept.' if why == talks.DELETED else ''}"}
            if line := self._left_running():
                yield {"type": "left_running", "text": line}
            if stopped is not None:
                raise stopped
        finally:
            if not over:  # whoever listened has gone
                seen.stop()
            if stopped is None or over:
                thread.join()
            self._happens = None

    def _question(self, data: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """What the kernel asks the person, in words, with the way to answer. None: it is not open any more."""
        k = self.kernel
        with k._lock:
            asked = k.pending_approvals.get(str(data.get("approval_id") or ""))
            if asked is None or asked["status"] != "pending":
                return None
            args, whole = dict(asked["arguments"]), bool(asked.get("run_id"))
        whole_text = ""
        if asked["tool_name"] == agent_runs.COMMAND:
            text = f"May this command run?\n  {plain_text(args.get('command'))}" + (f"\n{asked['why']}" if asked.get("why") else "")
        elif asked["tool_name"] == agent_runs.OUTPUT:
            text = (f"What this command printed holds text of {agent_runs.all_names(args['holds text of'])}, hidden from models. May the model read it?\n"
                    f"  {plain_text(args.get('command'))}\n{asked.get('why') or ''}").rstrip()
        elif asked["tool_name"] == take_back.TOOL:
            text = f"May {shown_name(str(args['path']))} be written? {plain_text(args['text'])}"
        elif "text" in args and "path" in args:
            old, new = (str(self._last_call.get(name) or "") for name in ("old_text", "new_text"))
            edit = args["text"] == f"Instead of:\n{old}\n\nThis:\n{new}"  # as `CodingToolbox.edit_file` writes it: each part is shortened for itself
            parts = [("Instead of:", old), ("This:", new)] if edit else [("It would be:", str(args["text"]))]
            head = f"May {shown_name(str(args['path']))} be written?"
            text = "\n".join([head, *(_part(title, body, SHOWN // len(parts)) for title, body in parts)])
            whole_text = "\n".join([head, *(_part(title, body) for title, body in parts)])
        else:
            text = f"May this be done? {shown_name(asked['tool_name'])}\n  {plain_text(json.dumps(args, ensure_ascii=False))}"

        def answer(said: str) -> None:
            if said:
                k._resolve_approval(asked["id"], said != "no", asked["call_id"], asked["args_sha256"], said == "all" and whole)
            else:  # nobody is there: the kernel takes it as not answered
                asked["_event"].set()

        return {"type": "question", "about": "command" if whole else "one", "text": text, "whole": whole_text if whole_text != text else "", "answer": answer}

    def _look(self, tid: str, answer: Any) -> SimpleNamespace:
        """A hand on the run: what its tools give back, whole, and the rule that no text of a hidden file goes along with an output."""
        k, seen = self.kernel, SimpleNamespace(runner=None, stopped=False, out=None, told=0)

        def look(name: str, data: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
            """Called with each event, in the thread of the run. There is one before the first tool."""
            if seen.runner is None and (runner := k._active_coding_runners.get(tid)) is not None:
                box = runner.toolbox
                box.read_files |= self._told_files
                if self.person and (happens := self._happens) is not None:
                    box.on_live = lambda line: happens.put(("live", {"chunk": line}))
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
                if seen.stopped and int(out.get("exit_code") or 0) < 0:  # Ctrl+C has ended the command
                    out = {**out, "aborted": True}
                return name, {**data, "result": {key: v for key, v in out.items() if key not in _LONG}}
            return name, dict(data)

        def receipts() -> list[dict[str, Any]]:
            """Of the requests that have ended since the last look."""
            rows = list((seen.runner.so_far.get("round_timings") or ()) if seen.runner is not None else ())
            new, seen.told = rows[seen.told:], len(rows)
            return new

        def stop() -> None:
            seen.stopped = True
            answer.stop()
            if (runner := seen.runner or k._active_coding_runners.get(tid)) is not None:
                runner.abort()

        seen.look, seen.stop, seen.receipts = look, stop, receipts
        return seen

    def note(self, place: TalkPlace, keep: bool) -> None:
        """For `-c`: this conversation was held here."""
        if keep and (turns := (self.kernel.threads.get(self.tid) or {}).get("turns")):
            _note(place, self.tid, float(turns[-1].get("timestamp") or 0))

    def close(self) -> None:
        self.open_here.close()
        self.kernel.close()


class _Told:
    """The events of Studio's agent under the names that `kvdeck chat` has."""

    def __init__(self, root: Path) -> None:
        self.done, self.round, self.said, self.whole, self.ended = WhatHappened(), 0, "", "", False
        self.root, self.results = root, []  # type: ignore[var-annotated]
        self.live = False  # the output of the command that runs is on the screen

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
        if name == "round_done":
            keys = ("round", "model", "ttft_ms", "total_ms", "prompt_tokens", "cached_tokens", "completion_tokens", "think_tokens", "tok_per_s", "finish_reason", "cutoff")
            yield {"type": "done", **{key: data[key] for key in keys if key in data}}
            return
        ev: dict[str, Any] = {"type": _NAMES.get(name, name), **{key: v for key, v in data.items() if key != "thread_id"}}
        if name == "token":
            self.said += str(data.get("delta") or "")
            self.whole += str(data.get("delta") or "")
        elif name == "live":
            self.live = True
            ev = {"type": "tool_output", "round": self.round, "tool": "bash", "delta": plain_text(data.get("chunk"))}
        elif name == "tool_stream":
            if self.live:  # the person has seen all of it while the command ran
                return
            ev = {"type": "tool_output", "round": data.get("round"), "tool": data.get("tool"), "delta": data.get("chunk")}
        elif name == "tool_result":
            self.live = False
            self.done.takes(ev)
            ev["result"] = _as_before(str(data.get("tool") or ""), ev["result"], self.root)
            self.results.append(ev["result"])
        elif name == "context_relief" and (text := data.get("text") or (data.get("action") in ("left_out", "changed_elsewhere") or data.get("first")) and data.get("honest_label")):
            ev.update(type="card_full", text=text)
        if (tool := ev.get("tool")) in _TOOLS:
            ev.update(tool=_TOOLS[tool], studio_tool=tool)
        yield ev

    def _ends(self, data: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        final, ok = str(data.get("final_text") or ""), bool(data.get("ok"))
        words = "" if "".join(final.split()) in "".join(self.whole.split()) else final[len(os.path.commonprefix([self.said, final])):]  # why it has ended stands only there
        if not final.strip() and not ok and not data.get("aborted"):
            words = final = NO_ANSWER if data.get("total_gen") else NO_WORD
        if words.strip():
            yield {"type": "content", "delta": f"\n\n{words.strip()}" if self.said.strip() else words.strip()}
        yield self.done.event()
        self.ended = True
        keys = ("rounds", "failure_reason", "aborted", "tool_events", "thread_id", "turn_id", "mean_gen", "max_gen", "cutoffs", "think_tokens", "total_gen",
                "prompt_tokens", "cached_tokens", "bricks_mounted", "unreadable_tool_calls", "wall_s", "max_rounds_reached")
        said = {key: data.get(key) for key in keys}
        tools = said["tool_events"] or []
        results = self.results if len(self.results) == len(tools) else [None] * len(tools)
        said["tool_events"] = [{**e, "tool": _TOOLS.get(e.get("tool"), e.get("tool")), "result": r} for e, r in zip(tools, results)]
        said.update(last_step="", follow_ups_executed=0, telemetry={"runs": said["rounds"], **{key: said[key] for key in ("mean_gen", "max_gen", "cutoffs")}})
        yield {"type": "loop_done", "ok": ok, "final_text": final, **said}


def _as_before(tool: str, result: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """The fields that programs know from `--mode json`, beside Studio's."""
    out = {**result}
    if tool in _TOOLS:
        out["tool"] = _TOOLS[tool]
    if tool == "run_command" and "exit_code" in out:
        after = out.get("rescan") or {}
        out.setdefault("aborted", False)
        out.update(created_files=after.get("created") or [], deleted_files=after.get("deleted") or [],
                   refreshed_files=[c["path"] for c in after.get("changed") or () if c["path"] not in (after.get("created") or ())])
    elif tool in _TOOLS and out.get("ok") and out.get("path"):
        with contextlib.suppress(OSError):
            out.setdefault("bytes", (root / str(out["path"])).stat().st_size)
        if tool == "edit_file":
            out.setdefault("replaced", int(bool(out.get("mutated_paths"))))
        elif tool == "write_file":
            out.setdefault("created", out.get("classification") == "CREATED")
        else:
            out.setdefault("snippet", out.get("raw_text"))
    return out


def _to_go_on(place: TalkPlace, k: Any) -> Optional[str]:
    """For `-c`: the last conversation of the terminal, if it is one of Studio's. "": there is none at all. None: it is one of the older agent."""
    talk = place.newest()
    for at, tid, folder in _held(place):
        if talk and talk.at > at:
            return None
        if tid in k.threads and not k._is_gone(tid):
            return tid
        if folder != str(place.project):
            print(f"The last conversation was held when this folder was {shown_name(folder)}. Studio does not find it now. "
                  f"{'This goes on with an older one.' if talk else 'A new one begins.'}", file=sys.stderr)
            break
    else:
        return None if talk else ""
    place.said.clear()
    return None if talk else ""


def _first_time(place: TalkPlace) -> bool:
    """Whether this person knows the window only with the agent from before. Asked once: from then on a file beside the talks says that they were told."""
    told = place.folder.parents[1] / "newer_agent_told"
    if told.exists() or not (any(told.parent.glob("*/.kv_os/session*.jsonl")) or any(told.parent.glob("*/.kv_os/sessions/*.jsonl")) or any(place.talks())):
        return False
    with contextlib.suppress(OSError):
        told.parent.mkdir(parents=True, exist_ok=True)
        told.touch(mode=0o600)
    return True


def run(args: argparse.Namespace, adapter: Any, in_s: TextIO, out_s: TextIO, *, say_where: bool = False) -> Optional[int]:
    """The exit code, or None: this one is for the older agent, and nothing has been asked yet."""
    from .cli import parse_positional_prompt_args, run_one_shot

    folder = Path(args.workspace).resolve()
    place = TalkPlace(folder)
    if (line := refused(args)) and not _own_tools_there(place):  # also where the older agent answers: it would pass over the name
        print(line, file=sys.stderr)
        return 2
    if why := needs_the_older(args, adapter, place):
        if os.environ.get(SWITCH, "").strip().lower() == "studio":
            print(f"{SWITCH}=studio: the older agent answers all the same, because of: {', '.join(why)}.", file=sys.stderr)
        return None
    if args.continue_session and args.no_session:
        print("With --no-session no earlier conversation is opened, so -c is left out.", file=sys.stderr)
        args.continue_session = False
    if args.continue_session and not _held(place) and any(place.talks()):
        return None
    with contextlib.redirect_stdout(sys.stderr):  # the kernel has things to say at its start; standard output is for the answer
        window = not one_question(args)
        if window:
            from .studio_window import StudioWindow, talk

            agent: StudioAgent = StudioWindow(folder, adapter, place, keep=not args.no_session)
        else:
            agent = StudioAgent(folder, adapter, keep=not args.no_session, place=place)
        k = agent.kernel
        agent.only, agent.reads_notes = only_tools(args), not args.no_context_files
        try:
            if args.continue_session:
                if (tid := _to_go_on(place, k)) is None:
                    return None
                if tid:
                    agent.goes_on(tid)
                else:
                    print(*place.said, sep="\n", file=sys.stderr)
            if window:
                agent.is_new = not args.no_session and _first_time(place)  # type: ignore[attr-defined]
                return talk(agent, args, in_s, out_s)  # type: ignore[arg-type]
            names, words = parse_positional_prompt_args(args.prompt_args, agent.is_there)
            try:
                files = agent.load(names)
            except ForTheOlder:
                return None
            except (CutUnclear, PermissionError, FileNotFoundError, ValueError) as exc:
                print(f"{shown_name(exc.target)} is not loaded: {exc.reason[:1].lower()}{exc.reason[1:]}" if isinstance(exc, AccessDeniedByGuardrail) else exc, file=sys.stderr)
                return 2
            except (OSError, RuntimeError) as exc:
                if (said := backend_error_message(str(getattr(adapter, "base_url", "") or ""), exc)) is None:
                    raise
                print(said, file=sys.stderr)
                return 2
            piped = ""
            if not getattr(in_s, "isatty", lambda: True)():
                with contextlib.suppress(OSError):
                    piped = in_s.read().strip()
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
            agent.note(place, not args.no_session)
            if not window and not k.undo_kept.alone and not args.no_session and any(e.get("run") for e in k.undo_stack):
                print("Another KVDeck works on this project, its page or another question. So Undo does not have what was changed here; Git can take it back.", file=sys.stderr)
            agent.close()

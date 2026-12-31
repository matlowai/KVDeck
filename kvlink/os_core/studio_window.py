"""The window of `kvdeck chat` in front of Studio's coding agent. With `KVDECK_CHAT_AGENT=old` it has the older one.

The screen is the usual one (`tui.KVDeckTUI`). Behind it stands one `StudioAgent` for all questions of the window, so they are one conversation
of Studio's, with its files. The person sits here, so rights are those of the page: writes and commands go by the person's settings, and what
these want asked is asked here.
"""
from __future__ import annotations

import argparse
import contextlib
import queue
import re
import shutil
import signal
import sys
import textwrap
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, TextIO

from kvlink.shown_name import plain_text, shown_name
from kvlink.studio import load_here, read_ahead, talks, thought_sums, thoughts, told_of_undo
from kvlink.studio.adapters import AUTO_COMPOSE_MODE, COMPOSE_MODES, split_model_spec
from kvlink.studio.cuts import CutUnclear
from kvlink.studio.loading import Loader
from kvlink.switches import by_command
from kvlink.talk_place import TalkPlace

from .backend_bridge import resolve_model_id
from . import changes_shown, load_in_chat
from .backend_discovery import backend_error_message, model_at_home
from .discovery import discover_prompt_templates, expand_prompt_template, load_skill_body
from .runtime import KVOSRuntime
from .studio_agent import SWITCH, StudioAgent

COMMANDS = (
    ("/diff", "show what the last answer changed. /diff all: everything since you last kept it. /diff FILE: all of one file"),
    ("/undo", "take back all that the last answer changed in the project, or the file that was loaded last"),
    ("/redo", "bring back what /undo has just taken back in the project"),
    ("/keep", "you have seen all that /diff all shows, also from other conversations, and keep it: /diff all begins anew, and /undo leaves it alone"),
    ("/talks [NUMBER]", "show the conversations of this project, or go on with one of them"),
    ("/new", "begin a new conversation; loaded files stay"),
    ("/tree", "show the questions of this conversation with their numbers, and what branches off from it"),
    ("/fork [NUMBER]", "go on in a copy of this conversation, whole or up to that question. The one before stays as it is"),
    ("/rewind [NUMBER]", "take the last question and its answer out of the conversation, or all behind that number. /undo brings them back"),
    ("/notes [FILE]", "show what the agent has noted in this conversation, or only what is about FILE"),
    ("/load FILE", "put a file in front of the model from the start. The agent also finds and reads files by itself"),
    ("/files", "show what is loaded. /files join: how these are joined, and how else they can be"),
    ("/yoink FILE", "put a loaded file away; /back FILE loads it again, /back alone those that had to leave a full card"),
    ("/forget FILE", "take a loaded file out for good, with all that was stored behind it"),
    ("/model [NUMBER or NAME]", "show the models that can answer, or change to one"),
    ("/think", "show or hide what the model thinks"),
    ("/thinking [full|what_matters|off]", "what the model gets back of its own earlier thinking: all, only what matters, or nothing"),
    ("/status", "show which model answers, how full its room is, and how commands run"),
    ("/settings [NAME on|off]", "show or change a setting; /settings commands ask|auto: whether the agent asks before each command; "
                                "/settings read_ahead on|off: whether the server reads the beginning of your next question while nobody waits"),
    ("/check", "run the checks of this project (.kvstudio/class.json). /canary checks the model server"),
    ("/quit", "end"),
)
ELSEWHERE = f"is not in this window yet. The older agent has it: start {SWITCH}=old kvdeck chat"
IS_NEW = (f"New: this window has the coding agent of KVDeck Studio, which answers single questions already. "
          f"Conversations from before: kvdeck chat -c goes on with the last one. The agent from before: {SWITCH}=old kvdeck chat")
OF_THE_OLDER = frozenset("ask bookmark diff-branch gc ast-mount compact-auto watch".split())  # `KVOSRuntime.handle_slash_command`
_NO_CORE = "The agent of this window has no souls and no memory core. What it should know about you and the project goes into AGENTS.md or CLAUDE.md, which it gets with each question."
NOT_NEEDED = {  # commands of the older window for which there is nothing to connect: what is so instead
    "soul": f"{_NO_CORE} The older agent has them: start {SWITCH}=old kvdeck chat",
    "core": f"{_NO_CORE} The older agent has them: start {SWITCH}=old kvdeck chat",
    "wrap": f"There is nothing to wrap up here: each answer is kept at once, and /talks or kvdeck chat -c goes on with a conversation. {_NO_CORE}",
    "compact": "There is nothing to shorten by hand here. A question takes your earlier questions and answers along, as far as there is room, and not all that was read and run for them. "
               "/rewind takes the last ones out, /new begins without any.",
    "mcp": f"The agent of this window does not call the tools of MCP servers. Those that are set on the page are for the page's chat. The older agent calls them: start {SWITCH}=old kvdeck chat",
    "reload": "There is nothing to load again here: AGENTS.md, CLAUDE.md, skills and commands of your own are read anew with each question.",
}
CAME_LATER = frozenset("tree fork rewind notes yoink back status check canary thinking".split()) | NOT_NEEDED.keys()  # a command of the person with such a name was there first


LAST = 60  # letters of the last question in the first screen, so that it stays one line
SAYS_ENOUGH = 20  # letters of a first question. After a shorter one ("hi") the list shows the last question too
ENDS = 3  # lines of the last answer when a conversation goes on: enough to know where one was
SAME = {"mount": "load", "bus": "files", "talk": "talks", "switch": "talks", "models": "model", "note": "notes", "reload-brick": "back"}  # the names in the older window, and slips


def _broke(exc: BaseException) -> str:
    """An error of KVDeck itself, short, with the place for a report."""
    at = traceback.extract_tb(exc.__traceback__)[-1:]
    where = f" ({Path(at[0].filename).name}, line {at[0].lineno})" if at else ""
    return f"KVDeck broke off: {type(exc).__name__}: {plain_text(' '.join(str(exc).split()))}{where}."


class StudioWindow(StudioAgent):
    """Has what `KVDeckTUI` needs of a `KVOSRuntime`."""

    agent_loop = None
    is_new = False  # the person knows the window with the older agent only
    own_commands = True  # every command but those of the screen comes here
    after_a_stop = "Stopped. What was done until then stays, and is in the conversation."

    def __init__(self, workspace: Path, adapter: Any, place: TalkPlace, *, keep: bool = True) -> None:
        super().__init__(workspace, adapter, keep=keep, person=True, place=place)
        self.at, self.keep = place, keep
        self.ansi = False
        self.kernel.loader = Loader(self.kernel.servers, OfWindow(self.kernel))  # as the page's, but the person sits here
        self._models_shown: list[dict[str, Any]] = []  # the list that the person has seen, for its numbers
        self._talks_shown: list[str] = []
        self.repairs = SimpleNamespace(working=contextlib.nullcontext)
        self.conversation = SimpleNamespace(at_start=self._at_start)
        self._told_late: dict[str, str] = {}  # run -> what /undo has said that perhaps the person did (`AgentRuns.late_state`). The next one takes that too
        self._refused: set[str] = set()  # runs of which /undo has taken back what it could; the next one goes to the step before
        self._brought: set[str] = set()  # what the agent had taken back, and /undo or /redo has brought back as far as it could
        self._can_come_back = self._went = ""  # what the last /undo took back, and its files

    def _at_start(self) -> str:
        """For the first screen: which conversation this is."""
        if said := self._goes_on_words():
            return f"{said}\n/new begins a new one, /talks shows them all."
        rows = self._list() if self.keep else []
        if rows and self._broke_off(rows[0].id) is not None:
            return f"New conversation. In the last one KVDeck was ended in the middle of its answer to: {_begin(rows[0].last)}\n/talks 1 goes on there, with what was done until then."
        return "New conversation. /talks shows the earlier ones and goes back to one." if rows else ""

    def _broke_off(self, tid: str) -> Optional[dict[str, Any]]:
        """What is known of its last answer, if KVDeck was ended in the middle of it."""
        turns = (self.kernel.threads.get(tid) or {}).get("turns") or [{}]
        stopped = (turns[-1].get("receipt") or {}).get("stopped") or {}
        return stopped if stopped.get("ended") else None

    def _goes_on_words(self) -> str:
        turns = (self.kernel.threads.get(self.tid) or {}).get("turns") or []
        if not turns:
            return ""
        said = [f"This conversation goes on: {len(turns)} question{'s' * (len(turns) > 1)} so far, the last: {_begin(turns[-1].get('user'))}"]
        if end := [line for line in plain_text(turns[-1].get("assistant")).splitlines() if line.strip()][-ENDS:]:
            said += ["The end of its answer:", *(f"  {_begin(line, 2 * LAST)}" for line in end)]
        if (broke := self._broke_off(self.tid)) is not None:
            left = {*(broke.get("files") or ())} - {*((turns[-1].get("receipt") or {}).get("taken_back") or ())}
            undo = bool(left) and any(e.get("run") == run and not e["reverted"] for e in self.kernel.undo_stack) if (run := (turns[-1].get("receipt") or {}).get("run")) else False
            by_agent = bool((turns[-1].get("receipt") or {}).get(told_of_undo.BY_AGENT))
            can = (f"{'The agent has' if by_agent else 'You have'} taken back since what it changed. " if broke.get("files") and not left else "") + 'Say "go on"' + (", or /undo takes back what the answer changed" if undo else "")
            no = "/undo cannot take back what it changed: another KVDeck was open on this project, and only the first one keeps the steps." if left and not undo else ""
            if self._agent_took_back():
                can, no = 'It had taken back the change of an earlier answer. Say "go on", or /undo brings that change back', ""
            said.append(" ".join(filter(None, ["KVDeck was ended in the middle of the last answer.", str(broke.get("done") or ""), f"{can}.", no])))
        return "\n".join(said)

    def first_lines(self) -> list[str]:
        """For the first screen: where this is, and what will happen when somebody types."""
        k = self.kernel
        asks = k.config_store.get("agent_commands") == "ask"
        new = [] if self.keep and self._list() else [
            f"Project: {shown_name(k.workspace_root)}",
            "Ask about it, or say what you want changed. The agent finds the files by itself and changes them. "
            f"It {'asks before it runs a command' if asks else 'runs commands without asking, unless one can do harm outside of the project'}.",
            f"/diff shows what an answer changed, /undo takes it back.{'' if asks else ' /settings commands ask: you are asked before each command.'}",
        ]
        return [*new, *([IS_NEW] if self.is_new else []), "Type a question. /help shows every command, Ctrl-C stops an answer, /quit ends."]

    def abort(self) -> None:
        """`run_agent_loop` has ended the answer itself."""

    # What `/model` says and finds is that of the older window, and the list is the page's.
    bridge = SimpleNamespace(resolve_model_id=resolve_model_id)
    local_models, to_be_loaded, _one_of_the_list = KVOSRuntime.local_models, KVOSRuntime.to_be_loaded, KVOSRuntime._one_of_the_list
    _models_in_words, _where_in_words, questions_go_to = KVOSRuntime._models_in_words, KVOSRuntime._where_in_words, KVOSRuntime.questions_go_to

    @property
    def servers(self) -> Any:
        return self.kernel.servers

    def capability(self) -> SimpleNamespace:
        return SimpleNamespace(adapter_name="The model of the server")

    def own_loader(self) -> tuple[Loader, Any]:
        return self.kernel.loader, self.kernel.loader.host

    def _files_in_words(self) -> str:
        """What becomes of the loaded files after a change of the model."""
        if not (n := len(self._files())):
            return ""
        stored = getattr(self.adapter, "name", "") in ("helios", "llama_cpp")
        return f" {'The loaded file goes' if n == 1 else f'The {n} loaded files go'} along{'' if stored else ' as text'}."

    def run_agent_loop(self, question: str, *, max_tokens: int) -> Iterator[dict[str, Any]]:
        at_a_question = False
        self._told_late.clear()  # "/undo again" meant the next thing that is typed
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
                        elif "The person said no to this change" in error:
                            error = "you said no, so it was not changed"
                        elif "Nobody answered the question whether this may be written" in error:
                            error = "nobody answered the question, so it was not changed"
                        elif "nobody can be asked now" in error:
                            error = "you stopped, so it was not changed" if at_a_question else "this needs your yes, and you could not be asked now, so it was not changed"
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
            self.note(self.at, self.keep)

    def _files(self) -> list[dict[str, Any]]:
        k = self.kernel
        return [b for b in list(k.active_bricks) if not k._is_auto_anchor(b) and b.get("tier") != "W0"]  # nor the notes of the agent

    def _model(self) -> str:
        with contextlib.suppress(Exception):  # the server is away
            return resolve_model_id(self.adapter) or ""
        return str(getattr(self.adapter, "default_model", "") or "")

    def status_summary(self) -> dict[str, Any]:
        from .cli import _window_of

        files = self._files()
        held = sum(int(b.get("est_tokens") or 0) or len(str(b.get("content") or "")) // 4 for b in files)
        share = round(100 * held / max(1, _window_of(self.adapter)), 1)
        return {"adapter": str(getattr(self.adapter, "name", "")), "model": self._model(), "mounted_bricks": len(files), "context_fill_pct": share,
                "room": f"{f'{share:.0f}' if share >= 1 else 'under 1'}% of the model's room" if files else ""}

    def help_lines(self) -> list[tuple[str, str]]:
        return list(COMMANDS)

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        name, _, arg = line.strip().removeprefix("/").partition(" ")
        name = SAME.get(name.lower(), name)
        do = getattr(self, f"_do_{name.lower()}", None)
        if (do is None or name.lower() in CAME_LATER) and (own := self._own_command(name.lower(), arg.strip())) is not None:
            return own
        if do is None and (why := NOT_NEEDED.get(name.lower())):
            return {"ok": True, "output": _wrapped(why) if self.ansi else why}
        if do is None:
            return {"ok": False, "error": f"/{shown_name(name)} {ELSEWHERE}" if name.lower() in OF_THE_OLDER else f"Unknown command: /{shown_name(name)}. /help shows them all."}
        try:
            self._during = []
            said = do(arg.strip())
            said = "\n".join([said, *(line for line in dict.fromkeys(self._during) if line not in said)])
            return {"ok": True, "output": said if name.lower() in ("diff", "tree") or not self.ansi else _wrapped(said)}
        except (CutUnclear, PermissionError, FileNotFoundError, ValueError) as exc:
            why = str(exc)
        except Exception as exc:
            why = self._about_the_server(exc) or _broke(exc)
        finally:
            self._during = None
        return {"ok": False, "error": _wrapped(why) if self.ansi else why}

    def _own_command(self, name: str, arg: str) -> Optional[dict[str, Any]]:
        """`/NAME` for a text of the person in .kvdeck/prompts, and `/skill:NAME`: what it says is the question."""
        k = self.kernel
        if name.startswith("skill:"):
            found: Any = next((s for s in self.skills() if f"skill:{s.name}".lower() == name), None)
            if found is None:
                return {"ok": False, "error": f"There is no skill {shown_name(name[6:])} in this project."}
        else:
            found = discover_prompt_templates(k.workspace_root, cut_text=lambda path: self._for_model(path)[0]).get(name)
        if found is None:
            return None
        if why := k.guardrails.person_forbids(found.path):
            return {"ok": False, "error": f"/{shown_name(name)} is not loaded: {why}"}
        if name.startswith("skill:"):
            said = f"{load_skill_body(found, cut_text=lambda path: self._for_model(path)[0])}\n\n{arg}".strip()
        else:
            said = expand_prompt_template(found, arg)
        return {"ok": True, "output": said, "expanded_prompt": said}

    def _about_the_server(self, exc: BaseException) -> Optional[str]:
        return backend_error_message(str(getattr(self.adapter, "base_url", "") or ""), exc) if isinstance(exc, (OSError, RuntimeError)) else None

    def _do_load(self, arg: str) -> str:
        if not arg:
            raise ValueError("Say which file: /load FILE")
        folder = False
        with contextlib.suppress(OSError, ValueError):
            folder = self.kernel.guardrails.canonicalize_path(arg)[0].is_dir()
        if folder:
            raise ValueError(f"{shown_name(arg)} is a folder. /load takes one file; or ask, and the agent opens what it needs.")
        return f"Loaded {shown_name(self.load([arg])[0])}."

    def _do_forget(self, arg: str) -> str:
        if not arg:
            raise ValueError("Say which file: /forget FILE")
        with contextlib.suppress(Exception):
            arg = self.kernel.guardrails.canonicalize_path(arg)[1]
        brick = next((b for b in [*self._files(), *self.kernel.vault_bricks.values()] if arg in (b.get("file"), b.get("source_file"))), None)
        if brick is None:
            if (self.kernel.workspace_root / arg).is_file() and not self.kernel.model_may_see(arg):  # it is never loaded, and a yes to read it ends with the answer
                raise ValueError(f"{shown_name(arg)} is hidden from models and not loaded. What an answer has told about it stays in this conversation; /new begins one without it.")
            raise ValueError(f"{shown_name(arg)} is not loaded. /files shows what is.")
        res = self.kernel.forget_brick(str(brick["id"]))
        said = str(res.get("error") or f"{shown_name(arg)} is forgotten. {res.get('stays') or ''}")
        return "\n".join(filter(None, (said, res.get("soon"), res.get("elsewhere"))))

    def _do_yoink(self, arg: str) -> str:
        with contextlib.suppress(Exception):
            arg = self.kernel.guardrails.canonicalize_path(arg)[1]
        brick = next((b for b in self._files() if arg and arg in (b.get("file"), b.get("title"))), None)
        if brick is None:
            raise ValueError(f"{shown_name(arg)} is not loaded. /files shows what is." if arg else "Say which file: /yoink FILE")
        self.kernel.evict_brick(str(brick["id"]), exact_only=True)
        return f"Put {shown_name(arg)} away. /back {shown_name(arg)} loads it again."

    def _do_back(self, arg: str) -> str:
        """A file that was put away, or those that had to leave a full card, as the line on the page brings them back."""
        k = self.kernel
        if arg.lower() not in ("", "all", "list"):
            return self._do_load(arg)
        aside = k.files_aside(k.resolve_view(None, actor="human"))
        if not aside:
            return "No file had to leave the card. /back FILE loads one that you have put away."
        if arg.lower() == "list":
            return "\n".join(["Loaded, but not on the card now:", *(f"  {shown_name(f)}" for f in aside)])
        return str(k.bring_back(aside)["text"])

    def _do_files(self, arg: str) -> str:
        if arg.split()[:1] == ["join"]:
            return self._join(" ".join(arg.split()[1:]))
        if arg:
            raise ValueError("/files shows what is loaded and takes no more words but join, which shows or changes how files are joined.")
        return "\n".join(shown_name(str(b.get("file") or b.get("title") or b["id"])) for b in self._files()) or "No file is loaded."

    def _join(self, how: str) -> str:
        """The setting of the page for how loaded files are joined, `compose_mode`."""
        k = self.kernel
        known = (AUTO_COMPOSE_MODE, *COMPOSE_MODES)
        if how and how not in known:
            raise ValueError(f"{shown_name(how)} is no way to join files. There are: {', '.join(known)}. Nothing was changed.")
        if how:
            k.update_studio_config({"compose_mode": how})
        return f"Loaded files are joined with: {k.compose_setting()} (now {k._mode_for(len(k._files_on_card()) + 1)})\nChoices: {', '.join(known)}. /files join NAME changes it."

    def _do_status(self, _: str) -> str:
        s, turns = self.status_summary(), self._turns()
        files = s["mounted_bricks"]
        return "\n".join((
            f"Model: {shown_name(s['model'].rsplit('/', 1)[-1]) or 'unknown, the server does not say'} at {getattr(self.adapter, 'base_url', '') or 'no address'}",
            f"Loaded: {files} file{'s' * (files != 1)}{f', ' + s['room'] if files else ''}",
            f"This conversation: {len(turns)} question{'s' * (len(turns) != 1)}",
            self._commands(),
        ))

    def _do_check(self, arg: str) -> str:
        """The checks of the project, as "Check" on the page. The older window had a helper look at a file, which is a question here."""
        if arg:
            raise ValueError(f"/check runs the checks of the project and takes no file. To have {shown_name(arg)} looked at, ask for it.")
        res = self.kernel.check_project()
        if not res["checks"]:
            return "\n".join(filter(None, [str(res["damage"] or ""), "This project has no checks (.kvstudio/class.json). To have the changes of the agent looked at, ask for it: Look at your changes again. What is wrong with them?"]))
        found = [f"{shown_name(f['path'])}: {plain_text(f['text'])}" for f in res["findings"]]
        return "\n".join(filter(None, [str(res["damage"] or ""), *found, f"{len(res['checks'])} check{'s' * (len(res['checks']) != 1)}, {len(found) or 'nothing'} found."]))

    def _do_canary(self, _: str) -> str:
        from .boot_canary import run_boot_canary

        return run_boot_canary(str(getattr(self.adapter, "base_url", "") or ""), sidecar_url=None).format_cli()

    # --- the questions of this conversation ---

    def _turns(self) -> list[dict[str, Any]]:
        return list((self.kernel.threads.get(self.tid) or {}).get("turns") or ())

    def _up_to(self, arg: str, usual: int) -> int:
        """How many questions stay: the number that the person has typed."""
        there = len(self._turns())
        if not there:
            raise ValueError("This conversation has no question yet.")
        if arg and not (arg.isdigit() and int(arg) <= there):
            raise ValueError(f"There is no question {shown_name(arg)} in this conversation. /tree shows them with their numbers.")
        return int(arg) if arg else there + usual

    def _do_tree(self, arg: str) -> str:
        if arg:
            raise ValueError("/tree takes no more words. /talks NUMBER goes on with another conversation, /fork NUMBER with a copy of this one.")
        rows = self._list()
        self._talks_shown = [t.id for t in rows]  # the numbers below
        width, thr = shutil.get_terminal_size().columns, self.kernel.threads.get(self.tid) or {}
        turns = self._turns()
        if not turns:
            return "This conversation has no question yet."

        def named(tid: Any) -> str:
            n = next((n for n, t in enumerate(rows, 1) if t.id == tid), 0)
            return f"{_begin(rows[n - 1].name if rows[n - 1].questions == 1 else f'{rows[n - 1].name} ... {rows[n - 1].last}', max(width - 40, 12))} (/talks {n})" if n else ""

        lines = []
        if of := named(thr.get("parent_id")):
            lines.append(f"Branched off behind question {thr.get('fork_turn_index') or 0} of: {of}")
        for n, turn in enumerate(turns, 1):
            lines.append(f"{n:>4}  {_begin(turn.get('user'), max(width - 8, 12))}")
            lines += [f"        branched off: {name}" for t in rows if (other := self.kernel.threads.get(t.id) or {}).get("parent_id") == self.tid and other.get("fork_turn_index") == n and (name := named(t.id))]
        return "\n".join(["This conversation:", *lines, f"/fork {len(turns)} goes on from there in a copy, /rewind {len(turns) - 1} takes out what is behind it."])

    def _do_fork(self, arg: str) -> str:
        """As a branch on the page. The page finds the conversation that it had."""
        k, gone = self.kernel, self.deleted()
        n, there = self._up_to(arg, 0), len(self._turns())
        before, mark = [str(b["file"]) for b in self._files() if b.get("file")], f"fork {self.tid}"
        with k.steps_of_an_agent(who=mark):  # the files that come with it are no steps for /undo
            name = next((t.name for t in self._list() if t.id == self.tid), "")
            self.tid = str(k.fork_thread(self.tid, turn_count=n, on_page=False, title=f"Branch from question {n}: {_begin(name)}")["id"])
            if n == there:  # with what was loaded since the last answer
                here = {str(b.get("file")) for b in self._files()}
                for file in (f for f in before if f not in here):
                    with contextlib.suppress(CutUnclear, PermissionError, FileNotFoundError):  # gone or hidden since: it stays out
                        self.load([file])
        with k._lock:
            k.undo_stack = [e for e in k.undo_stack if e.get("who") != mark]
        k.time_machine.opened(self.tid, k.working_memory.snapshot())
        self.open_here.now(self.tid)
        what = "all of it" if n == there else f"its first {n} questions" if n > 1 else "its first question" if n else "nothing of it"
        files = "" if n == there else " The files of the project stay as they are now."
        return f"{gone}{' ' * bool(gone)}You go on in a copy of the conversation, with {what}.{files} The one before stays as it was: /tree names both."

    def _do_rewind(self, arg: str) -> str:
        """As "Rewind" on the page: the conversation, and not what its answers have changed in the project."""
        k, gone = self.kernel, self.deleted()
        n, turns = self._up_to(arg, -1), self._turns()
        out = turns[n:]
        if not out:
            return f"Question {n} is the last one, so nothing was taken out."
        k.rewind_thread(self.tid, n)
        self.open_here.now(self.tid)
        said = f"{'The last question and its answer are' if len(out) == 1 else f'The last {len(out)} questions and their answers are'} taken out of the conversation. /undo brings {'it' if len(out) == 1 else 'them'} back."
        runs = [str((t.get("receipt") or {}).get("run") or "") for t in out]
        if files := sorted({f for run in runs if run for f in k.agent_runs._changes(run)[0]}):
            said += f" What {'it has' if len(out) == 1 else 'they have'} changed in the project stays: {_some(files)}. For that, /undo comes before /rewind."
        return f"{gone}{' ' * bool(gone)}{said}"

    def _do_notes(self, arg: str) -> str:
        """The working memory, as the page shows it under "Notes"."""
        board = self.kernel.working_memory.without_forgotten(self.kernel.working_memory.snapshot())
        notes, about = list(board["pinned_items"]), ""
        if arg:
            with contextlib.suppress(Exception):
                arg = self.kernel.guardrails.canonicalize_path(arg)[1]
            behind, about = board.get("behind") or {}, f" about {shown_name(arg)}"
            notes = [it for it in notes if arg in (behind.get(it.get("id")) or ()) or arg.rsplit("/", 1)[-1] in str(it.get("text"))]
        if not notes:
            return f"This conversation has no notes{about}."
        return "\n".join([f"Notes of this conversation{about}:", *(f"- {plain_text(it.get('text'))}" for it in notes)])

    # --- what answers have changed ---

    def _last_step(self) -> Optional[dict[str, Any]]:
        """What /undo takes back next, and /diff shows. Not what the person has kept."""
        from kvlink.studio.agent_runs import _files_of

        def kept(e: dict[str, Any]) -> bool:
            return bool(e.get("run")) and bool(its := _files_of(e).keys()) and its <= {*(e.get("run_kept") or ())}

        return next((e for e in reversed(self.kernel.undo_stack) if not e["reverted"] and not e.get("aside") and e.get("run") not in self._refused and not kept(e)), None)

    def _asked(self, run: str) -> str:
        """The question whose answer this was, and whether it stands in another conversation."""
        turn = self.kernel.agent_runs.told._turn(run) if run else None
        if turn is None:
            return ""
        here = any((t.get("receipt") or {}).get("run") == run for t in self._turns())  # a branch has it too
        return f"\u201c{_begin(turn.get('user'))}\u201d{'' if here else ', in another conversation'}"

    def _agent_took_back(self) -> str:
        """The Undo by which the last answer here took back an earlier one, as long as nobody has brought that back."""
        turns = self._turns()
        undo = str((turns[-1].get("receipt") or {}).get(told_of_undo.TOOK) or "") if turns else ""
        turn = self.kernel.agent_runs.told._turn(undo.partition(" ")[0]) if undo else None
        return undo if undo not in self._brought and turn is not None and (turn.get("receipt") or {}).get(told_of_undo.BY_AGENT) else ""

    def _do_diff(self, arg: str) -> str:
        k = self.kernel
        all_of_it, _, name = arg.partition(" ") if arg.split()[:1] == ["all"] else ("", "", arg)
        if all_of_it:
            changes, aside = changes_shown.since_kept(k)
            title, nothing = "Changed by the agent since you last kept its changes:", "The agent has changed nothing since you last kept its changes."
        else:
            with k._lock:  # not a file that was loaded last: the last answer that changed something
                run = next((str(e["run"]) for e in reversed(k.undo_stack) if e.get("run") and not e["reverted"] and k.agent_runs._changes(str(e["run"]))[0]), "")
            changes, aside = changes_shown.of_an_answer(k, run) if run else ([], 0)
            title = f"Changed by the answer to {self._asked(run) or 'the last question that changed something'}:"
            nothing = ("The files that the last answer changed are as they were before it." if run else
                       "All that answers have changed was taken back or kept." if any(e.get("run") for e in k.undo_stack) else "No answer has changed a file yet.")
        if name := name.strip():
            with contextlib.suppress(Exception):
                name = k.guardrails.canonicalize_path(name)[1]
            changes, aside = [c for c in changes if c.name == name], 0
            if not changes and not all_of_it and any(c.name == name for c in changes_shown.since_kept(k)[0]):
                return self._do_diff(f"all {name}")
            nothing = f"The agent has not changed {shown_name(name)} since you last kept its changes, or it is as before."
        built = f"{aside:,} new file{'s' * (aside > 1)} that commands made and Git ignores {'are' if aside > 1 else 'is'} left out here." if aside else ""
        if not changes:
            return built or nothing
        size = shutil.get_terminal_size()
        text = changes_shown.shown(changes, width=size.columns, height=size.lines, cut=not name, style=changes_shown.colours(self.ansi),
                                   whole=lambda file: f"/diff {'all ' * bool(all_of_it)}{shown_name(file)}")
        return "\n".join(filter(None, [f"{title}\n", text, built and f"\n{built}"])) + "\n"

    def _do_keep(self, _: str) -> str:
        names = [r["path"] for r in self.kernel.agent_runs.waiting()["files"]]
        if not names:
            return "There is nothing new to keep."
        self.kernel.agent_runs.keep_files(names)
        return f"Kept: {_some(names)}. /diff all begins anew from here, and /undo leaves these changes alone."

    def _do_undo(self, _: str) -> str:
        """All of an answer at once: half of its changes taken back would be a state that nobody made."""
        if undo := self._agent_took_back():  # that is what the last answer did. Else this would take back an older answer, and nobody asked for that
            res = self.kernel.agent_runs.again(undo)
            if not res["ok"] or res.get("text"):  # it cannot do more, and must not stand in front of the older steps for ever
                self._brought.add(undo)
            if not res["ok"]:
                raise ValueError(f"{res['error']} /undo again goes to the step before.")
            return f"The last answer had taken back the change of an earlier one. That change stands again. {res['text']}".rstrip()
        said = " Another KVDeck works on this project and keeps the steps; here only those of this window can be taken back." if self.keep and not self.kernel.undo_kept.alone else ""
        runs = self.kernel.agent_runs
        runs.ran_on.look(runs.ran_on.later_than(0))  # a build of the last answer may have written only since: then that answer is the one to take back
        while True:
            with self.kernel._lock:
                step = self._last_step()
                run = str((step or {}).get("run") or "")
                files = set(runs._changes(run)[0]) if run else set()
            late, but = runs.would_go(run, late=True) if run else (set(), "")
            if files or not run or not step["revert"].get("late") or late:
                break
            self._refused.add(run)  # what is left of it perhaps the person did, and it is nothing that Undo could take back
        if on := runs.ran_on.names(i for i in runs.ran_on.later_than(step["ts"] if step else 0) if i != run):
            said = f" {', '.join(f'“{n}”' for n in on)}, which a later answer started, still runs and can write.{said}"
        why = ""
        if late and files:  # its own changes go first, if Undo can take any of them now
            own, why = runs.would_go(run)
            files = files if own else set()
        state = runs.late_state(run) if late else ""
        if state and not files and self._told_late.get(run) != state:
            self._told_late[run] = state
            if not (told := runs.late_text(run)):  # a server writes into its log in this moment
                return f"Nothing was taken back now: {', '.join(f'“{n}”' for n in runs.ran_on.names([run])) or 'a program'} is writing. End it first, or try again.{said}"
            return f"Nothing was taken back now. {' '.join(filter(None, [why, told, but]))} /undo again takes that back.{said}"
        if files or state:
            res, more = runs.undo(run) if files else runs.undo_late(run, state), ""
            if files:
                late, but = runs.would_go(run, late=True)
                state = runs.late_state(run) if late else ""  # before the words: what is noted in this moment is not in them, and is told of the next time
                more = f"{runs.late_text(run)} {but}".strip() if state else ""
            if more:
                self._told_late[run] = state
            elif not res["ok"] or res.get("stays"):
                self._refused.add(run)
            if not res["ok"]:
                raise ValueError(f"{res['error']} /undo again {'takes that back too' if more else 'goes to the step before'}.{said}")
            files = files or {*res["back"]}
            self._can_come_back = str((runs._back or {}).get("run") or "")
            self._went = _some(sorted(files - {*(res.get("stays") or ())}))
            of = f" It was changed by the answer to {asked}." if (asked := self._asked(run)).endswith("conversation") else ""
            return f"{res['text']}{of} /redo brings it back.{f' {more} /undo again takes that back too.' if more else ''}{said}"
        newest = next((e for e in reversed(self.kernel.undo_stack) if not e["reverted"] and not e.get("aside")), None)
        res = self.kernel.undo_event(None if step is newest else step["id"]) if step else {"ok": False}  # a file that was loaded, or a step without an answer
        if not res.get("ok"):
            raise ValueError(("There is nothing to take back" if step is None else str(res.get("error") or "Nothing was taken back").rstrip(".")) + f".{said}")
        if step["kind"] == "thread_rewind":
            return f"Brought back: what /rewind had taken out of the conversation.{said}"
        stays = [str(s) for s in res.get("stays") or ()]
        what = re.sub(r"^Mounted (.*) \(T\d\)", r"\1 is not loaded any more", str(res["label"]))
        return f"Taken back: {what}{'. Not taken back: ' + '; '.join(stays) if stays else ''}.{said}"

    def _do_redo(self, _: str) -> str:
        if undo := self._agent_took_back():
            self._can_come_back, self._went = undo, ""
        self._told_late.clear()  # the agent's own changes stand again, and /undo takes those first
        undo, self._can_come_back = self._can_come_back, ""
        res = self.kernel.agent_runs.again(undo) if undo else {"ok": False, "error": "There is nothing to bring back."}
        if not res["ok"]:
            raise ValueError(str(res["error"]))
        run = undo.partition(" ")[0]
        self._refused.discard(run)
        return f"Brought back{f': {self._went}' if self._went else ''}. {res['text']}".rstrip()

    def _do_new(self, _: str) -> str:
        gone = self.deleted()
        before, files = bool((self.kernel.threads.get(self.tid) or {}).get("turns")), self._files()
        if self.tid:
            self.kernel._persist_thread_context(self.tid)  # with the files that it has now
        self.tid = ""
        self.open_here.now("")
        return (f"{gone}{' ' * bool(gone)}New conversation.{f' What is loaded stays loaded: {_some([_name(b) for b in files])}.' if files else ''}"
                f"{' /talks shows the one before and goes back to it.' if before else ''}")

    # --- the conversations ---

    def _list(self) -> list[talks.Talk]:
        self.lines.look()
        return talks.all_of(self.kernel)

    def _do_talks(self, arg: str) -> str:
        if arg.lower() not in ("", "all"):
            return self._go_to(arg)
        rows, size = self._list(), shutil.get_terminal_size()
        older = ("\nEarlier ones were held with the older agent. It shows them: start KVDECK_CHAT_AGENT=old kvdeck chat, and there /talks."
                 if self.keep and any(self.at.talks()) else "")
        if not rows:
            return f"There is no conversation in this project yet.{older}"
        self._talks_shown = [t.id for t in rows]
        most = len(rows) if arg else max(size.lines - 6, 5)  # one screen
        there, answers = self.open_here.others(), self.lines.elsewhere()
        lines = []
        for n, t in enumerate(rows[:most], 1):
            where = " (answering now)" if t.id in answers else {talks.PAGE: " (on the page)", talks.WINDOW: " (in another window)"}.get(there.get(t.id, ""), "")
            head = f"{'>' if t.id == self.tid else ' '}{n:>3}  {_when(t.at):<13} {t.questions:>3} question{'s' if t.questions > 1 else ' '}  "
            name = t.name if len(t.name) >= SAYS_ENOUGH or t.questions == 1 else f"{t.name} ... {t.last}"
            lines.append(f"{head}{_begin(name, max(size.columns - len(head) - len(where) - 5, 12))}{where}")
        more = f"\n     and {len(rows) - most} older ones: /talks all" if len(rows) > most else ""
        here = " The one with > is open here." if self.tid in self._talks_shown[:most] else ""
        other = next((n for n, t in enumerate(rows, 1) if t.id != self.tid), 0)
        how = f"\n/talks {other} goes on with number {other}." if other else "\n"
        return "Conversations of this project, the newest first:\n" + "\n".join(lines) + f"{more}{how}{here if other else here.strip()}{older}"

    def _go_to(self, arg: str) -> str:
        shown = self._talks_shown or [t.id for t in self._list()]
        if not arg.isdigit() or not 0 < int(arg) <= len(shown):
            raise ValueError(f"There is no conversation {shown_name(arg)} in the list. /talks shows it.")
        tid, k = shown[int(arg) - 1], self.kernel
        if tid == self.tid:
            return "This conversation is open already."
        gone = self.deleted()
        if tid not in k.threads or k._is_gone(tid):
            raise ValueError(f"{gone}{' ' * bool(gone)}This conversation is not there any more. /talks shows what is.")
        before = {str(b["id"]) for b in self._files()}
        self.goes_on(tid)
        files = self._files()
        names = _some([_name(b) for b in files])
        if not files:
            deck = "No file is loaded in it."
        elif {str(b["id"]) for b in files} == before:
            deck = f"Loaded as before: {names}."
        else:
            deck = f"The files of this conversation are loaded now: {names}."
        gone = [f for f in k._thread_files(tid)[1] if not (k.workspace_root / f).exists()]
        lines = [self._goes_on_words(), deck + (f" Not there any more: {_some(gone)}." if gone else "")]
        if tid in self.lines.elsewhere():
            lines.append("Another KVDeck is just answering in it. Wait for its end before you ask here: two answers at once do not know of each other.")
        elif where := self.open_here.others().get(tid):
            lines.append(f"It is also open {'on the page' if where == talks.PAGE else 'in another window'}. What is asked there is known here with your next question.")
        return "\n".join(lines)

    # --- the model ---

    def _do_model(self, arg: str) -> str:
        if arg.lower() in ("", "look"):
            said = self._models_in_words(others=arg.lower() == "look")
            at = str(getattr(self.adapter, "base_url", "") or "")
            away = bool(at) and self.kernel.servers.state(at) != "runs"
            if away:
                said = said.replace(" answers now.", " is chosen.", 1)
            stores = "Where files are stored, the model reads a loaded file once and not again with each question." if "files are stored" in said else ""
            return "\n".join(filter(None, [f"The model server at {at} does not answer now." if away else "", said, stores, self.where_text_goes()]))
        if arg.split()[0].lower() == "unload":  # with a name the screen has asked already, if a person types there (`KVDeckTUI._loads_a_model`)
            how = "/model unload ends a model that KVDeck has loaded; name it by its number or name, as /model shows them."
            raise ValueError(f"{how} {load_in_chat.ONLY_A_PERSON.replace('load it', 'do that', 1)} Nothing was changed.")
        if "--base-url" in arg.split():
            raise ValueError("Another address is not taken here yet, and nothing was changed. kvdeck chat -c --backend ADDRESS goes on with this conversation there, or add the server on the page once: then /model shows it.")
        row = self._one_of_the_list(arg)
        if row is None:
            at = str(getattr(self.adapter, "base_url", "") or "")
            name = "" if split_model_spec(arg)[0] and "/" not in arg else model_at_home(at, arg).name if at else ""
            if not name:
                raise ValueError(f"No model in the list fits {shown_name(arg)}. /model shows them. Nothing was changed. "
                                 f"Models of a cloud service cannot be chosen in this window yet; the older one can: KVDECK_CHAT_AGENT=old kvdeck chat --model SERVICE/NAME")
            row = {"id": "", "backend_url": at, "model_id": name, "adapter": getattr(self.adapter, "name", "")}
        now = self._model()
        res = self.kernel.select_backend({"backbone_id": row["id"], "backend_url": row["backend_url"], "model_id": row["model_id"], "adapter": row["adapter"]})
        new = str(res["model_id"]).rsplit("/", 1)[-1]
        return f"{shown_name(new)} answers {'as before' if res['model_id'] == now else 'from now on'}.{self._files_in_words()}{self._where_in_words(' now')}"

    def _do_settings(self, arg: str) -> str:
        said = arg.lower().split()
        if said[:1] == ["commands"]:
            if len(said) > 2 or said[1:] and said[1] not in ("ask", "auto"):
                raise ValueError("Say /settings commands ask or /settings commands auto.")
            if said[1:]:
                self.kernel.update_studio_config({"agent_commands": said[1]})
            return self._commands()
        if said[:1] == ["thinking"]:
            return self._do_thinking(" ".join(said[1:]))
        if said[:1] in (["read_ahead"], ["read-ahead"]):
            if len(said) > 2 or said[1:] and said[1] not in ("on", "off"):
                raise ValueError("Say /settings read_ahead on or /settings read_ahead off. Nothing was changed.")
            if said[1:]:
                self.kernel.update_studio_config({read_ahead.SETTING: said[1]})
            return self._read_ahead()
        more = "" if said else f"\n{self._commands()} Change it with /settings commands ask|auto.\n{self._do_thinking('')}\n{self._read_ahead()} Change it with /settings read_ahead on|off."
        return by_command(self.kernel.guardrails.switches, arg) + more

    def _do_thinking(self, arg: str) -> str:
        """The setting "What the model gets back of its own thinking" of the page."""
        word = {"all": thoughts.FULL, "important": thoughts.MATTERS, "matters": thoughts.MATTERS, "none": thoughts.OFF}.get(arg.lower(), arg.lower().replace(" ", "_"))
        if word and word not in (thoughts.FULL, thoughts.MATTERS, thoughts.OFF):
            raise ValueError("Say /thinking full, /thinking what_matters or /thinking off. Nothing was changed.")
        if word:
            self.kernel.update_studio_config({thoughts.SETTING: word})
        now = thoughts.chosen(self.kernel)
        said = {
            thoughts.FULL: "all that the model thought in earlier steps and answers goes back to it. When room gets short, the oldest leaves first.",
            thoughts.MATTERS: "of longer thinking a sum-up goes back to the model, made beside the work. Until it is there the whole thinking goes along.",
            thoughts.OFF: "nothing that the model thought before goes back to it.",
        }[now]
        adapter, there = self.kernel.adapter, ""
        if now != thoughts.OFF and not thoughts.goes_back(adapter, self._model()):
            there = " The server that answers now does not take it, so nothing goes back."
        elif now != thoughts.OFF:
            if now == thoughts.MATTERS and not thought_sums.can_be_made(adapter):
                there = " With the server that answers now no sum-up is made, because it keeps only one text at a time: the whole thinking goes along."
            if not self.kernel._window(adapter, adapter.health() or {}):
                there += " It does not say how much its model takes, so only the thinking of the running answer goes back."
        return f"thinking: {now}. From the next question on {said}{there} Change it with /thinking full|what_matters|off. /think only shows or hides it here."

    def _read_ahead(self) -> str:
        """The setting "Read ahead in the quiet time" of the page."""
        if self.kernel.config_store.get(read_ahead.SETTING) == "off":
            return "read_ahead: off. The server reads the beginning of your next question when you ask it."
        return ("read_ahead: on. After an answer, while nobody waits, the server already reads the beginning of your next question. "
                "For this the graphics card or the processor works for some seconds, on a slow computer for minutes.")

    def _commands(self) -> str:
        """The setting "Commands of the coding agent" of the page."""
        if self.kernel.config_store.get("agent_commands") == "ask":
            return "commands: ask. The agent asks before each command, except those that only look."
        return "commands: auto. The agent runs its commands without asking, except those that may do harm outside of the project."


def _wrapped(text: str) -> str:
    """Sentences broken between words and not in the middle of one."""
    width = shutil.get_terminal_size().columns - 1
    return "\n".join(line if len(line) <= width else textwrap.fill(line, width, subsequent_indent=" " * (len(line) - len(line.lstrip())), break_long_words=False, break_on_hyphens=False)
                     for line in text.split("\n"))


def _begin(text: Any, most: int = LAST) -> str:
    """The beginning of a question, on one line."""
    line = plain_text(" ".join(str(text or "").split()))
    return line if len(line) <= most else f"{line[:most].rstrip()} ..."


def _some(names: list[str], most: int = 4) -> str:
    return ", ".join(map(shown_name, names[:most])) + (f" and {len(names) - most} more" if len(names) > most else "")


def _name(brick: dict[str, Any]) -> str:
    return str(brick.get("file") or brick.get("title") or brick["id"])


def _when(at: float) -> str:
    then, now = time.localtime(at), time.localtime()
    if then[:3] == now[:3]:
        return time.strftime("today %H:%M", then)
    return time.strftime("%b %d, %H:%M" if then[0] == now[0] else "%b %d, %Y", then)


class OfWindow(load_here.OfStudio):
    """The page's way to load a model, for the one who types here (`load_in_chat.ask_and_load`)."""

    def __init__(self, kernel: Any) -> None:
        super().__init__(kernel)
        self.who = f"the chat in project {kernel.workspace_root.name}"
        self.news: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()

    def watched(self) -> bool:
        return True  # the chat waits in front of the person

    def tell(self) -> None:
        super().tell()
        self.news.put(None)


def talk(agent: StudioWindow, args: argparse.Namespace, in_s: TextIO, out_s: TextIO) -> int:
    from .tui import KVDeckTUI

    if agent.keep and not agent.kernel.undo_kept.alone:
        print("KVDeck is open for this project a second time, its page or another window. Each has its own files loaded, a file that you forget in one "
              "leaves the other too, and only the first keeps the steps for Undo.", file=sys.stderr)
    with contextlib.redirect_stdout(out_s):  # `run` sends what the kernel prints elsewhere; the arrow keys and the earlier questions need the real one
        tui = KVDeckTUI(agent, stdin=in_s, stdout=out_s, max_tokens=int(args.max_tokens), ansi=False if args.no_tui else None, show_think=bool(args.show_think))
        agent.ansi = tui.ansi
        return _screen(tui, agent)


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

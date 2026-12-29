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
from kvlink.studio import load_here, talks
from kvlink.studio.adapters import split_model_spec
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
    ("/load FILE", "put a file in front of the model from the start. The agent also finds and reads files by itself"),
    ("/files", "show what is loaded"),
    ("/forget FILE", "take a loaded file out for good, with all that was stored behind it"),
    ("/model [NUMBER or NAME]", "show the models that can answer, or change to one"),
    ("/think", "show or hide what the model thinks"),
    ("/settings [NAME on|off]", "show or change a setting; /settings commands ask|auto: whether the agent asks before each command"),
    ("/quit", "end"),
)
ELSEWHERE = f"is not in this window yet. The older agent has it: start {SWITCH}=old kvdeck chat"
IS_NEW = (f"New: this window has the coding agent of KVDeck Studio, which answers single questions already. "
          f"Conversations from before: kvdeck chat -c goes on with the last one. The agent from before: {SWITCH}=old kvdeck chat")
OF_THE_OLDER = frozenset((  # `KVOSRuntime.handle_slash_command`
    "soul wrap rewind ask status mcp check canary core tree fork switch bookmark diff-branch gc ast-mount yoink notes reload-brick back reload compact compact-auto watch"
).split())


LAST = 60  # letters of the last question in the first screen, so that it stays one line
SAYS_ENOUGH = 20  # letters of a first question. After a shorter one ("hi") the list shows the last question too
ENDS = 3  # lines of the last answer when a conversation goes on: enough to know where one was
SAME = {"mount": "load", "bus": "files", "talk": "talks", "models": "model"}  # the names in the older window, and slips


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
        self._refused: set[str] = set()  # runs of which /undo has taken back what it could; the next one goes to the step before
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
            can = ("You have taken back since what it changed. " if broke.get("files") and not left else "") + 'Say "go on"' + (", or /undo takes back what the answer changed" if undo else "")
            no = "/undo cannot take back what it changed: another KVDeck was open on this project, and only the first one keeps the steps." if left and not undo else ""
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
            self.note(self.at, self.keep)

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
        share = round(100 * held / max(1, _window_of(self.adapter)), 1)
        return {"adapter": str(getattr(self.adapter, "name", "")), "model": self._model(), "mounted_bricks": len(files), "context_fill_pct": share,
                "room": f"{f'{share:.0f}' if share >= 1 else 'under 1'}% of the model's room" if files else ""}

    def help_lines(self) -> list[tuple[str, str]]:
        return list(COMMANDS)

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        name, _, arg = line.strip().removeprefix("/").partition(" ")
        name = SAME.get(name.lower(), name)
        do = getattr(self, f"_do_{name.lower()}", None)
        if do is None and (own := self._own_command(name.lower(), arg.strip())) is not None:
            return own
        if do is None:
            return {"ok": False, "error": f"/{shown_name(name)} {ELSEWHERE}" if name.lower() in OF_THE_OLDER else f"Unknown command: /{shown_name(name)}. /help shows them all."}
        try:
            self._during = []
            said = do(arg.strip())
            said = "\n".join([said, *(line for line in dict.fromkeys(self._during) if line not in said)])
            return {"ok": True, "output": said if name.lower() == "diff" or not self.ansi else _wrapped(said)}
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
            raise ValueError(f"{shown_name(arg)} is not loaded. /files shows what is.")
        res = self.kernel.forget_brick(str(brick["id"]))
        said = str(res.get("error") or f"{shown_name(arg)} is forgotten. {res.get('stays') or ''}")
        return "\n".join(filter(None, (said, res.get("soon"), res.get("elsewhere"))))

    def _do_files(self, arg: str) -> str:
        if arg:  # `/bus join NAME` of the older window
            raise ValueError(f"/files shows what is loaded and takes no more words. How files are joined is set on the page, or by the older agent: {SWITCH}=old kvdeck chat")
        return "\n".join(shown_name(str(b.get("file") or b.get("title") or b["id"])) for b in self._files()) or "No file is loaded."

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
        here = any(t is turn for t in (self.kernel.threads.get(self.tid) or {}).get("turns") or ())
        return f"\u201c{_begin(turn.get('user'))}\u201d{'' if here else ', in another conversation'}"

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
        said = " Another KVDeck works on this project and keeps the steps; here only those of this window can be taken back." if self.keep and not self.kernel.undo_kept.alone else ""
        runs = self.kernel.agent_runs
        with self.kernel._lock:
            step = self._last_step()
            run = str((step or {}).get("run") or "")
            files = set(runs._changes(run)[0]) if run else set()
        if files:
            res = runs.undo(run)
            if not res["ok"] or res.get("stays"):
                self._refused.add(run)
            if not res["ok"]:
                raise ValueError(f"{res['error']} /undo again goes to the step before.{said}")
            self._can_come_back = str((runs._back or {}).get("run") or "")
            self._went = _some(sorted(files - {*(res.get("stays") or ())}))
            of = f" It was changed by the answer to {asked}." if (asked := self._asked(run)).endswith("conversation") else ""
            return f"{res['text']}{of} /redo brings it back.{said}"
        newest = next((e for e in reversed(self.kernel.undo_stack) if not e["reverted"] and not e.get("aside")), None)
        res = self.kernel.undo_event(None if step is newest else step["id"]) if step else {"ok": False}  # a file that was loaded, or a step without an answer
        if not res.get("ok"):
            raise ValueError(("There is nothing to take back" if step is None else str(res.get("error") or "Nothing was taken back").rstrip(".")) + f".{said}")
        stays = [str(s) for s in res.get("stays") or ()]
        what = re.sub(r"^Mounted (.*) \(T\d\)", r"\1 is not loaded any more", str(res["label"]))
        return f"Taken back: {what}{'. Not taken back: ' + '; '.join(stays) if stays else ''}.{said}"

    def _do_redo(self, _: str) -> str:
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
        return by_command(self.kernel.guardrails.switches, arg) + ("" if said else f"\n{self._commands()} Change it with /settings commands ask|auto.")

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

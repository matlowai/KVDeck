""""Unload X and load Y?" in `kvdeck chat`: the question at the terminal, the person's yes, and the waiting (`studio/loading.py` does the work).

The yes counts only from a person who types at a terminal: not from a pipe, not with `-p`, not from a program that speaks JSON, not in a chat that
an agent has started. So `person_types` is asked before anything else, and only the typing loop (`tui.py`) and the start of the chat (`cli.py`) come here.
Somebody who has the person's own terminal in hand, or a shell without limits, can start and end servers without KVDeck; this gives them nothing new.
"""
from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from kvlink.studio import servers, started_by
from kvlink.studio.adapters import HeliosAdapter, body_of
from kvlink.studio.loading import Loader, NotNow, short

if TYPE_CHECKING:
    from kvlink.os_core.runtime import KVOSRuntime

ONLY_A_PERSON = "Only a person can load it: with /model in a `kvdeck chat` that they have opened in a terminal themselves, or on KVDeck's page, in the menu with the models."


def person_types(stdin: Any, stdout: Any) -> bool:
    """Whether somebody sits at a terminal here, and no agent has opened it."""
    try:
        if not (stdin is sys.stdin and stdin.isatty() and stdout.isatty()):
            return False
    except (AttributeError, ValueError):  # no terminal, or closed
        return False
    above = started_by.above_us()
    if any(p.name in started_by.AGENTS for p in above):
        return False
    marks = [int(v) for k in started_by.MARKS if (v := os.environ.get(k, "")).isdigit()]  # as they were given to this program, and to those above it
    return not any(started_by._runs(m) for m in (*marks, *(m for p in above for m in started_by._marks(p.pid))))


class Waits:
    """What a chat tells the loader about itself. The loader works in a thread of its own; what changes this chat is done in the thread that types."""

    def __init__(self, who: str) -> None:
        self.who = who
        self.news: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()

    def in_use(self) -> tuple[str, str]:
        return "", ""

    def files(self) -> int:
        return 0

    def others(self, address: str) -> Mapping[str, bool]:
        return {}

    def busy(self, address: str) -> Optional[bool]:
        """Only Flare says it. This chat asks nothing while it asks the person."""
        said = HeliosAdapter(base_url=address).metrics()
        active, waiting = said.get("flare_active_requests"), said.get("flare_pending_requests")
        return None if active is None else bool(active or waiting)

    def reads_in(self, address: str, model: str) -> Optional[float]:
        return None

    def working(self) -> str:
        return ""

    def hold(self, given_up: threading.Event) -> bool:
        return not given_up.is_set()  # who waits here asks nothing

    def let_go(self) -> None:
        pass

    def watched(self) -> bool:
        return True  # the chat waits in front of the person

    def tell(self) -> None:
        self.news.put(None)

    def goes_to(self, address: str, adapter: str, model: str) -> None:
        raise NotImplementedError

    def change(self, address: str, adapter: str, model: str) -> None:
        done, wrong = threading.Event(), []

        def do() -> None:
            try:
                self.goes_to(address, adapter, model)
            except BaseException as exc:  # Ctrl+C too: the loader waits for a word
                wrong.append(str(exc) or type(exc).__name__)
            finally:
                done.set()

        self.news.put(do)
        done.wait()
        if wrong:
            raise RuntimeError(wrong[0])


class OfChat(Waits):
    def __init__(self, runtime: "KVOSRuntime") -> None:
        super().__init__(f"the chat in project {runtime.workspace_root.name}")
        self.runtime = runtime

    def in_use(self) -> tuple[str, str]:
        at = str(getattr(body_of(self.runtime.adapter), "base_url", "") or "")
        return (at, str(self.runtime.bridge.resolve_model_id(self.runtime.adapter) or "")) if at and servers.here(at) else ("", "")

    def files(self) -> int:
        return len(self.runtime._mounted)

    def others(self, address: str) -> Mapping[str, bool]:
        return self.runtime.neighbours.users(address)

    def goes_to(self, address: str, adapter: str, model: str) -> None:
        from kvlink.os_core.cli import _window_of  # that module comes here

        self.runtime.choose_model(f"{adapter}/{model}", base_url=address)
        self.runtime._names_of_before = True  # also at the same address: it is another program, which knows none of the files
        self.runtime.context_window_tokens = max(4096, _window_of(body_of(self.runtime.adapter)))


class OfStart(Waits):
    """Before the chat has begun: it starts anew afterwards, and finds the server as the one that was chosen last."""

    def __init__(self, workspace: Path, wanted: str) -> None:
        super().__init__(f"the chat in project {workspace.name}")
        self.workspace, self.wanted = workspace, wanted  # the address of the model that is asked about
        self.goes_on = False  # whether this question has brought it, and not only the old one back

    def goes_to(self, address: str, adapter: str, model: str) -> None:
        servers.remember(self.workspace, address, adapter, model)
        self.goes_on = servers.place(address) == servers.place(self.wanted)


def _doing(now: Mapping[str, Any]) -> str:
    new, old, phase = short(now.get("model") or ""), short(now.get("old") or ""), now.get("phase")
    what = {
        "checks": f"KVDeck looks whether {new} can be loaded" if new else f"KVDeck looks at {old}",
        "waits_for_end": f"{new} is loaded as soon as {old} has ended. End it where it was started",
        "ends": f"{short(now.get('ends') or old)} is being unloaded",
        "loads": f"{new} is being loaded",
        "back": f"{old} is being loaded again",
    }.get(str(phase), "KVDeck waits")
    return f"{what}, {now.get('seconds', 0):.0f} s. " + ("Ctrl+C: end it now, without waiting." if phase == "ends" else "Ctrl+C cancels." if now.get("can_cancel") else "")


def ask_and_load(loader: Loader, host: Waits, row_id: str, *, unload: bool, ask: Callable[[str], str], write: Callable[[str], None]) -> str:
    """The question, the person's answer, and what came of it in words. `ask`: "yes", "beside", "no", or "" if nobody is there."""
    why, seen = "", None
    while True:
        try:
            q = seen or loader.question(row_id, at_this_computer=True, unload=unload, why=why)
            how = [] if not q["command"] else [f"{'It is started so' if q['confirmed'] else 'KVDeck has not started it with this command before'}:", q["command"]]
            write("\n".join(["", *q["lines"], *how, q["title"], ""]))
            said = ask(q["beside"])
            if said not in ("yes", "beside"):
                return "Nothing was changed."
            seen = loader.yes(q["token"], at_this_computer=True, beside=said == "beside")
            if seen:
                continue  # something has changed since the question: it says what
        except NotNow as exc:
            return str(exc)
        now = _wait(loader, host, write)
        loader.seen()
        if not now.get("again"):
            return str(now.get("said") or "")
        why = str(now.get("why") or "")


def _wait(loader: Loader, host: Waits, write: Callable[[str], None]) -> dict[str, Any]:
    shown = ""
    while True:
        try:
            now = loader.state()
            if "phase" not in now:
                write("\r\033[K" if shown else "")
                loader.wait()
                return now
            line = _doing(now)
            if line != shown:
                write(f"\r\033[K{line}")
                shown = line
            try:
                do = host.news.get(timeout=1.0)  # the seconds go on by the clock; everything else comes as news
            except queue.Empty:
                continue
            if do is not None:
                do()
        except KeyboardInterrupt:
            now = loader.state()
            if now.get("phase") == "ends":
                loader.end_now()
            elif now.get("phase"):
                loader.cancel(now["phase"])


def at_the_start(workspace: Path, *, named: str, typed: str, read: Callable[[str], str], write: Callable[[str], None]) -> bool:
    """No model server answers, and a person sits here: a model that KVDeck can load. False: there is none, or the person does not want it.
    `named`: the address that they have typed; then only a model there. `typed`: the model that they have named."""
    known = servers.Known()
    known.look()
    rows = [r for r in known.rows()[0] if servers.here(r["backend_url"]) and (not named or servers.place(r["backend_url"]) == servers.place(named))]
    if typed and not typed.isdigit():
        rows = [dict(r) for r in servers.find(rows, typed)]
    rows = [r for r in rows if r["state"] == servers.RUNS and not r.get("missing") or r.get("can_load") and r["state"] != servers.LOADS]
    if not any(r.get("can_load") and r["state"] != servers.RUNS for r in rows):
        return False
    row = rows[0]
    if len(rows) > 1:
        write("No model answers at the usual address. Which one shall answer?\n" + "".join(
            f"  {n}  {short(r['model_id'] or r['name'])}: {servers.about(r)}\n" for n, r in enumerate(rows, 1)))
        number = read("Its number, or Enter for none> ").strip()
        if not (number.isdigit() and 0 < int(number) <= len(rows)):
            return False
        row = rows[int(number) - 1]
    if row["state"] == servers.RUNS:
        servers.remember(workspace, row["backend_url"], row["adapter"], row["model_id"])
        return True
    with contextlib.suppress(Exception):  # what was typed before the question was there is no answer to it
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    host = OfStart(workspace, row["backend_url"])
    loader = Loader(known, host)
    write(ask_and_load(loader, host, row["id"], unload=False, ask=lambda beside: _yes_or_no(read, beside), write=write) + "\n")
    return host.goes_on  # not whether some server is remembered: after a no the chat would begin anew and ask again


def _yes_or_no(read: Callable[[str], str], beside: str) -> str:
    known = {"y": "yes", "yes": "yes", "n": "no", "no": "no", **({"b": "beside"} if beside else {})}
    while True:
        said = read(f"y (yes), b ({beside}), n (no)> " if beside else "y (yes) or n (no)> ").strip().lower()
        if said in known:
            return known[said]


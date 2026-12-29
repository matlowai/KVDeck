""""Unload X and load Y?" in `kvdeck chat`: in a real terminal, with small real programs as model servers. And all doors that must not lead there."""
from __future__ import annotations

import ast
import json
import os
import pty
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest

import kvlink
from kvlink.os_core import load_in_chat
from kvlink.studio import servers, starts
from test_loading import pid_of
from test_starts import at, free_port, until

pytestmark = pytest.mark.skipif(not starts.possible(), reason="needs /proc")

ROOT = Path(kvlink.__file__).parents[1]
# The chat must not stand below the program that runs these tests: that may itself have been started by an agent.
ALONE = """
import os, signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_DFL)  # a run of the tests in the background passes on that Ctrl+C is ignored
above = os.getpid()
if os.fork():
    os._exit(0)
while os.getppid() == above:
    time.sleep(0.01)
if sys.argv[1] == "terminal":
    import fcntl, termios
    os.setsid(); fcntl.ioctl(int(sys.argv[2]), termios.TIOCSCTTY, 0)
print(os.getpid(), file=open(sys.argv[3], "w"), flush=True)
os.execv(sys.executable, [sys.executable, *sys.argv[4:]])
"""
CHAT = "from kvlink.os_core.cli import main; raise SystemExit(main())"


class Chat:
    """`kvdeck chat` with a terminal of its own. `into`/`out`: a file or pipe instead of the terminal."""

    def __init__(self, folder: Path, env: dict[str, str], *more: str, into: Any = None, out: Any = None, below: Optional[Path] = None) -> None:
        self.ours, its = pty.openpty()
        self.text, note = "", folder / "pid"
        note.unlink(missing_ok=True)
        words = ["-c", CHAT, "chat", "--workspace", str(folder / "ws"), *more]
        if below:  # a program that has started the chat
            words = [str(below), *words]
        subprocess.run([sys.executable, "-c", ALONE, "terminal", str(its), str(note), *words], env=env, cwd=folder, pass_fds=(its,), check=True, timeout=30,
                       stdin=its if into is None else into, stdout=its if out is None else out, stderr=its if out is None else subprocess.DEVNULL)
        os.close(its)
        until(lambda: note.exists() and note.read_text().strip())
        self.pid = int(note.read_text())

    def reads(self, what: str, seconds: float = 40.0) -> str:
        """All until `what` stands there."""
        end = time.monotonic() + seconds
        while what not in self.text:
            left = end - time.monotonic()
            assert left > 0, f"never came: {what!r}, but: {self.text[-1500:]}"
            if select.select([self.ours], [], [], left)[0]:
                try:
                    said = os.read(self.ours, 65536)
                except OSError:  # it has ended
                    said = b""
                assert said, f"ended before {what!r}: {self.text[-1500:]}"
                self.text += re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x01|\x02", "", said.decode(errors="replace"))
        got, _, self.text = self.text.partition(what)
        return got + what

    def rest(self, seconds: float = 40.0) -> str:
        """All until it ends."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and select.select([self.ours], [], [], end - time.monotonic())[0]:
            try:
                said = os.read(self.ours, 65536)
            except OSError:
                break
            self.text += said.decode(errors="replace")
        return self.text

    def types(self, text: str) -> None:
        os.write(self.ours, text.encode())

    def ends(self) -> None:
        try:
            os.killpg(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.close(self.ours)


@pytest.fixture(autouse=True)
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from kvlink.studio import loading

    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "home" / ".config" / "kvdeck" / "servers.json")
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    yield
    for one in loading.running():
        for pid in loading.programs_of(one):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


@pytest.fixture()
def ports(tmp_path: Path) -> dict[str, int]:
    """Two models that can be loaded, `one` at an address that the chat is given."""
    flare = tmp_path / "engine" / "flare"
    flare.parent.mkdir()
    flare.write_text(f"#!{sys.executable}\n" + Path(__file__).with_name("small_flare.py").read_text(encoding="utf-8"), encoding="utf-8")
    flare.chmod(0o755)
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.py").write_text("\n".join(f"VALUE_{i} = {i}" for i in range(200)))
    out = {"one": free_port(), "two": free_port()}
    servers.settings_file().parent.mkdir(parents=True)
    servers.settings_file().write_text(json.dumps({"servers": [
        {"address": at(p), "model": m, "start": f"{flare} run {m} --port {p} --fails-if {tmp_path / f'no_{m}'} --silent {1.5 if m == 'two' else 0}"} for m, p in out.items()]}))
    return out


@pytest.fixture()
def env(tmp_path: Path) -> dict[str, str]:
    mine = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "KVDECK_", "ANTHROPIC", "OPENAI"))}
    return {**mine, "HOME": str(tmp_path / "home"), "KVLINK_STATE_DIR": str(tmp_path / "state"), "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
            "SMALL_FLARE_PATH": os.pathsep.join([str(ROOT), str(Path(__file__).parent)]), "TERM": "xterm", "KVDECK_BACKEND_URL": ""}


@pytest.fixture()
def chat(tmp_path: Path, env: dict[str, str]) -> Iterator[Callable[..., Chat]]:
    made: list[Chat] = []

    def start(*more: str, **how: Any) -> Chat:
        made.append(Chat(tmp_path, {**env, **how.pop("env", {})}, *more, **how))
        return made[-1]

    yield start
    for one in made:
        one.ends()


def begins(chat: Callable[..., Chat], ports: dict[str, int], **how: Any) -> Chat:
    """The chat at the start, with `one` loaded by its first question."""
    c = chat("--backend", at(ports["one"]), **how)
    c.reads("Load one?")
    c.reads("n (no)> ")
    c.types("y\n")
    c.reads("one answers from now on.")
    c.reads("kvdeck> ")
    return c


BOTH_WINDOWS = pytest.mark.parametrize("agent, along", [("studio", "The loaded file goes along."), ("old", "reads the loaded files with your next question")])


@BOTH_WINDOWS
def test_from_the_start_to_another_model_and_back(chat: Callable[..., Chat], ports: dict[str, int], agent: str, along: str) -> None:
    c = begins(chat, ports, env={"KVDECK_CHAT_AGENT": agent})
    first = pid_of(ports["one"])
    c.types("/mount a.py\n")
    c.reads("kvdeck> ")
    c.types("/model two\n")
    said = c.reads("n (no)> ")
    assert "Unload one and load two?" in said and "Your loaded file is read again." in said and f"run two --port {ports['two']}" in said and "not started it with this command before" in said
    c.types("what?\n")
    c.reads("n (no)> ")  # only y and n are answers
    c.types("n\n")
    assert "Nothing was changed." in c.reads("kvdeck> ") and pid_of(ports["one"]) == first and not pid_of(ports["two"])
    c.types("/model two\n")
    c.reads("n (no)> ")
    c.types("y\n")
    said = c.reads("kvdeck> ")
    assert "two is being loaded" in said and "Ctrl+C cancels." in said and "two answers from now on." in said and along in said
    assert not pid_of(ports["one"]) and pid_of(ports["two"])
    c.types("Who are you?\n")
    assert "I am two." in c.reads("kvdeck> ")
    c.types("/model unload two\n")
    assert "Unload two?" in c.reads("n (no)> ")
    c.types("y\n")
    assert "two is unloaded." in c.reads("kvdeck> ") and not pid_of(ports["two"])


@BOTH_WINDOWS
def test_ctrl_c_brings_the_old_one_back(chat: Callable[..., Chat], ports: dict[str, int], agent: str, along: str) -> None:
    c = begins(chat, ports, env={"KVDECK_CHAT_AGENT": agent})
    c.types("/mount a.py\n")
    c.reads("kvdeck> ")
    c.types("/model two\n")
    c.reads("n (no)> ")
    c.types("y\n")
    c.reads("two is being loaded")
    c.types("\x03")
    assert "Cancelled, two was not loaded." in c.reads("one answers again.")
    assert along in c.reads("kvdeck> ")
    assert pid_of(ports["one"]) and not pid_of(ports["two"])
    c.types("Who are you?\n")
    said = c.reads("kvdeck> ")
    assert "I am one." in said and "brick" not in said.lower()  # the same address, but another program: it knows none of the files


def test_ctrl_c_at_the_question_is_a_no(chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    c = begins(chat, ports)
    c.types("/model two\n")
    c.reads("n (no)> ")
    time.sleep(0.5)  # a Ctrl+C in the very moment when Python begins to wait for the keyboard is seen only with the next key, at every prompt
    c.types("\x03")
    assert "Nothing was changed." in c.reads("kvdeck> ") and pid_of(ports["one"])


def test_a_yes_that_was_there_before_the_question_is_none(chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    """As in a pasted text: its next line is no answer to a question that nobody has seen."""
    c = begins(chat, ports)
    c.types("/model two\ny\n")
    time.sleep(1.5)
    c.types("\x03")
    c.reads("kvdeck> ")
    time.sleep(0.5)
    assert pid_of(ports["one"]) and not pid_of(ports["two"])


def test_at_the_start_a_no_ends_it_as_before(chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    c = chat("--backend", at(ports["one"]))
    c.reads("n (no)> ")
    c.types("n\n")
    assert "The chat was not started." in c.rest() and not pid_of(ports["one"])


@pytest.mark.parametrize("answer", ["n", "a start that fails"])
def test_at_the_start_nothing_is_asked_twice_although_another_model_is_remembered(answer: str, tmp_path: Path, chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    """`one` runs at an address that this project has used last; the person has typed the address of `two`, where nobody answers."""
    begins(chat, ports).types("/quit\n")
    assert servers.remembered(tmp_path / "ws")[0]["model"] == "one"
    (tmp_path / "no_two").touch()
    c = chat("--backend", at(ports["two"]))
    asked = c.reads("n (no)> ")
    assert "Load two?" in asked or "Unload one and load two?" in asked
    c.types("n\n" if answer == "n" else "y\n")
    said = c.rest()
    assert "The chat was not started." in said and "load two?" not in said.lower() and ("no room on the card" in said) == (answer != "n")
    assert not pid_of(ports["two"])


def test_at_the_start_one_of_several_is_chosen(chat: Callable[..., Chat], ports: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    c = chat()  # it looks at the usual ports first
    said = c.reads("> ")
    if "Its number" not in said:
        pytest.skip("a model server runs at a usual port of this computer")
    assert "1  one: can be loaded" in said and "2  two: can be loaded" in said
    c.types("2\n")
    c.reads("Load two?")
    c.types("y\n")
    c.reads("two answers from now on.")
    c.reads("kvdeck> ")
    assert pid_of(ports["two"]) and not pid_of(ports["one"])


# --- doors that must not lead there ---

AGENTS_WAY = {"KVDECK_CHAT_AGENT": "old"}  # `-p` with the terminal's older agent
WORDS = [("-p", "/model two"), ("-p", "--canary", "hello"), ("--mode", "json", "hello"), ("--mode", "json"), ("--mode", "rpc"), ("hello",)]


def nothing_was_loaded(ports: dict[str, int], said: str) -> None:
    assert not any(pid_of(p) for p in ports.values()), said
    assert "Load one?" not in said and "Unload" not in said


@pytest.mark.parametrize("more", [{}, AGENTS_WAY], ids=["usual", "with the older agent"])
@pytest.mark.parametrize("words", WORDS, ids=" ".join)
def test_no_question_at_the_start_without_an_open_window(words: tuple[str, ...], more: dict[str, str], chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    c = chat("--backend", at(ports["one"]), *words, env=more)
    c.types("y\n1\ny\n")
    time.sleep(1.5)
    c.types("\x04")
    nothing_was_loaded(ports, c.rest(20))


@pytest.mark.parametrize("where", ["both", "in", "out"])
def test_no_question_at_the_start_through_a_pipe(where: str, tmp_path: Path, chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    (tmp_path / "typed").write_text("y\n/model two\ny\n")
    with open(tmp_path / "typed") as into, open(tmp_path / "said", "w") as out:
        c = chat("--backend", at(ports["one"]), into=into if where != "out" else None, out=out if where != "in" else None)
        c.types("y\n")
        until(lambda: not Path(f"/proc/{c.pid}").exists(), 30)
    nothing_was_loaded(ports, c.rest(1) + (tmp_path / "said").read_text())


def under_an_agent(folder: Path) -> Path:
    """A program with an agent's name that starts the chat in the person's terminal."""
    agent = folder / "claude"
    agent.write_text("import subprocess, sys\nraise SystemExit(subprocess.run([sys.executable, *sys.argv[1:]]).returncode)\n")
    return agent


@pytest.fixture()
def one_runs(ports: dict[str, int], env: dict[str, str]) -> Iterator[dict[str, int]]:
    """`one` was started by somebody else, so the chat opens without a question."""
    flare = json.loads(servers.settings_file().read_text())["servers"][0]["start"].split()[0]
    p = subprocess.Popen([flare, "run", "one", "--port", str(ports["one"])], env=env)
    until(lambda: starts.listened(at(ports["one"])))
    yield ports
    p.kill()
    p.wait()


@pytest.mark.parametrize("who", ["an agent above", "a shell of KVDeck's agent"])
def test_no_question_for_an_agent_with_a_terminal(who: str, tmp_path: Path, chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    how: dict[str, Any] = {"below": under_an_agent(tmp_path)} if who == "an agent above" else {"env": {"KVDECK_SHELL_OF": str(os.getpid())}}
    c = chat("--backend", at(ports["one"]), **how)
    c.types("y\n")
    said = c.rest(20)
    assert "The chat was not started." in said
    nothing_was_loaded(ports, said)


@pytest.mark.parametrize("who", ["an agent above", "a shell of KVDeck's agent", "a person"])
def test_the_open_chat_asks_only_a_person(who: str, tmp_path: Path, chat: Callable[..., Chat], one_runs: dict[str, int]) -> None:
    how: dict[str, Any] = {"an agent above": {"below": under_an_agent(tmp_path)}, "a person": {}}.get(who, {"env": {"KVDECK_SHELL_OF": str(os.getpid())}})
    c = chat("--backend", at(one_runs["one"]), **how)
    c.reads("kvdeck> ")
    c.types("/model two\n")
    if who == "a person":  # the same chat, so it is the agent that makes the difference
        assert "Load two when you have ended one?" in c.reads("n (no)> ")
        c.types("y\n")
        c.reads("two is loaded as soon as one has ended.")
        time.sleep(1)
        assert not pid_of(one_runs["two"])
        os.kill(pid_of(one_runs["one"]), signal.SIGKILL)  # the person ends it where they have started it
        c.reads("two answers from now on.")
        return
    said = c.reads("kvdeck> ")
    assert "two is not loaded. Only a person can load it" in said
    c.types("/model unload one\n")
    c.reads("Only a person can do that")
    nothing_was_loaded({"two": one_runs["two"]}, said)


@pytest.mark.parametrize("agent", ["", "studio"])
def test_programs_that_speak_to_the_chat_get_no_question(tmp_path: Path, env: dict[str, str], one_runs: dict[str, int], agent: str) -> None:
    """A pipe into the open chat, and the language for programs, with all commands that lead to `/model`."""
    env = {**env, "KVDECK_CHAT_AGENT": agent}
    kvdeck = [sys.executable, "-c", CHAT, "chat", "--workspace", str(tmp_path / "ws"), "--backend", at(one_runs["one"])]
    said = subprocess.run(kvdeck, input="/model two\ny\n/model unload one\ny\n", env=env, capture_output=True, text=True, timeout=60).stdout
    rpc = [{"type": "switch_model", "model": "two"}, {"type": "slash", "command": "/model two"}, {"type": "slash", "command": "y"}, {"type": "slash", "command": "/model unload one"}]
    told = subprocess.run([*kvdeck, "--mode", "rpc"], input="".join(json.dumps({"id": str(i), **r}) + "\n" for i, r in enumerate(rpc)), env=env, capture_output=True, text=True, timeout=60).stdout
    for text in (said, told):
        assert "Only a person can load it" in text and "Only a person can do that" in text
        nothing_was_loaded({"two": one_runs["two"]}, text)
    assert starts.listened(at(one_runs["one"]))


def test_the_question_of_the_terminal_has_two_doors() -> None:
    """Whoever adds a call has to name it here: is it a person who types?"""
    calls: dict[str, set[str]] = {}
    for file in (ROOT / "kvlink").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
            if name in ("ask_and_load", "at_the_start", "_loads_a_model", "Loader"):
                calls.setdefault(name, set()).add(file.name)
    assert calls == {"ask_and_load": {"load_in_chat.py", "tui.py"}, "at_the_start": {"cli.py"}, "_loads_a_model": {"tui.py"}, "Loader": {"kernel.py", "load_in_chat.py", "loading.py", "studio_window.py", "tui.py"}}  # studio_window makes one for tui.py and asks nothing itself


def test_who_types(monkeypatch: pytest.MonkeyPatch) -> None:
    class Terminal:
        def isatty(self) -> bool:
            return True

    here = Terminal()
    monkeypatch.setattr(sys, "stdin", here)
    monkeypatch.setattr(load_in_chat.started_by, "above_us", lambda: [])
    for mark in load_in_chat.started_by.MARKS:
        monkeypatch.delenv(mark, raising=False)
    assert load_in_chat.person_types(here, Terminal())
    assert not load_in_chat.person_types(Terminal(), Terminal())  # not the keyboard of this program
    assert not load_in_chat.person_types(here, object())
    monkeypatch.setenv("KVDECK_SHELL_OF", str(os.getpid()))
    assert not load_in_chat.person_types(here, Terminal())
    monkeypatch.setenv("KVDECK_SHELL_OF", "4194304")  # that agent has ended: a terminal that it once opened keeps the mark for ever
    assert load_in_chat.person_types(here, Terminal())


def test_lines_that_came_before_the_question_are_kept_for_later(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.os_core.tui import KVDeckTUI

    tui, waiting = KVDeckTUI.__new__(KVDeckTUI), ["y", "yes"]
    tui._typed_ahead = []
    tui._more_waits = lambda seconds: bool(waiting)
    tui._read_line = lambda prompt: "n"
    monkeypatch.setattr("builtins.input", lambda *_: waiting.pop(0))
    assert tui._yes_to_loading("") == "no" and tui._typed_ahead == ["y", "yes"]


def test_the_window_with_studios_agent_loads_and_unloads_as_the_page_does(chat: Callable[..., Chat], ports: dict[str, int]) -> None:
    """One question that says what is unloaded and what is loaded, and after the yes the new model answers here."""
    c = begins(chat, ports, env={"KVDECK_CHAT_AGENT": "studio"})
    c.types("/load a.py\n")
    c.reads("kvdeck> ")
    c.types("/model\n")
    said = c.reads("kvdeck> ")
    assert re.search(r"> \d+  one", said) and "can be loaded" in said
    c.types("/model two\n")
    said = c.reads("n (no)> ")
    assert "Unload one and load two?" in said and "Your loaded file is read again." in said
    c.types("n\n")
    assert "Nothing was changed." in c.reads("kvdeck> ") and pid_of(ports["one"]) and not pid_of(ports["two"])
    c.types("/model two\n")
    c.reads("n (no)> ")
    c.types("y\n")
    said = c.reads("kvdeck> ")
    assert "two answers from now on." in said and "KVDeck | two | 1 file loaded" in said and not pid_of(ports["one"]) and pid_of(ports["two"])
    c.types("Who are you?\n")
    assert "I am two." in c.reads("kvdeck> ")
    c.types("/model unload two\n")
    assert "Unload two?" in c.reads("n (no)> ")
    c.types("y\n")
    assert "two is unloaded." in c.reads("kvdeck> ") and not pid_of(ports["two"])

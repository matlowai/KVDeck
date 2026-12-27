""""Unload X and load Y?" with small real programs as servers: what is asked, what is ended, and what happens if the new one does not come."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import pytest

from kvlink import host_memory
from kvlink.studio import loading, servers, starts
from kvlink.studio.loading import Loader, NotNow
from test_starts import at, free_port, program, run, until, write  # noqa: F401

pytestmark = pytest.mark.skipif(not starts.possible(), reason="needs /proc")


class Host:
    """What a KVDeck knows itself."""

    who = "Studio, project abc"

    def __init__(self) -> None:
        self.now, self.changes, self.held, self.told = ("", ""), [], 0, []  # type: ignore[var-annotated]
        self.uses: dict[str, bool] = {}
        self.is_busy: Optional[bool] = False
        self.work, self.n, self.free = "", 0, threading.Event()
        self.free.set()
        self.present, self.loader = True, None  # type: ignore[var-annotated]

    def in_use(self) -> tuple[str, str]:
        return self.now

    def files(self) -> int:
        return self.n

    def others(self, address: str) -> Mapping[str, bool]:
        return dict(self.uses)

    def busy(self, address: str) -> Optional[bool]:
        return self.is_busy

    def reads_in(self, address: str, model: str) -> Optional[float]:
        return None

    def working(self) -> str:
        return self.work

    def hold(self, given_up: threading.Event) -> bool:
        while not self.free.wait(0.02):
            if given_up.is_set():
                return False
        self.held += 1
        return True

    def let_go(self) -> None:
        self.held -= 1

    def change(self, address: str, adapter: str, model: str) -> None:
        assert self.held == 1  # nobody asks in between
        self.now = address, model
        self.changes.append(model)

    def watched(self) -> bool:
        return self.present

    def tell(self) -> None:
        self.told.append(self.loader.state().get("phase", "over") if self.loader else "")


class Deck:
    def __init__(self) -> None:
        self.host = Host()
        self.known = servers.Known()
        self.loader = self.host.loader = Loader(self.known, self.host)

    def ask(self, model: str, **more: Any) -> dict[str, Any]:
        self.known.look()
        return self.loader.question(next(r["id"] for r in self.known.rows()[0] if r["model_id"] == model), **{"at_this_computer": True, **more})

    def yes(self, token: str, at_this_computer: bool = True, **more: Any) -> dict[str, Any]:
        return self.loader.yes(token, at_this_computer=at_this_computer, **more)

    def go(self, model: str, **more: Any) -> dict[str, Any]:
        """Asked, answered with yes, and waited for."""
        again = self.yes(self.ask(model)["token"], **more)
        assert again == {}, again["lines"]
        assert self.loader.wait(60)
        return self.loader.state()

    def list(self) -> dict[str, str]:
        self.known.look()
        return {r["model_id"]: servers.about(r).split(",")[0] for r in self.known.rows()[0]}


@pytest.fixture(autouse=True)
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "kvdeck" / "servers.json")
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(starts, "free_on_cards", lambda: {"card": 100})
    yield
    for one in loading.running():  # only what this test has started: the state folder is its own
        for pid in loading.programs_of(one):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


@pytest.fixture()
def two(program: Path) -> dict[str, int]:
    """Two models in the person's settings file."""
    ports = {"one": free_port(), "two": free_port()}
    lines(program, ports)
    return ports


def lines(program: Path, ports: Mapping[str, int], **more: str) -> None:
    write({"servers": [{"address": at(p), "model": m, "start": f"{program} --port {p} --model {m} {more.get(m, '')}"} for m, p in ports.items()]})


def pid_of(port: int) -> Optional[int]:
    return host_memory.pid_at_port(port)


# --- the ordinary way ---


def test_one_question_and_one_yes(two: dict[str, int]) -> None:
    d = Deck()
    q = d.ask("one")
    assert (q["title"], q["yes"], q["confirmed"], q["lines"]) == ("Load one?", "Load one", False, []) and f"--port {two['one']} --model one" in q["command"]
    assert d.list() == {"one": "can be loaded", "two": "can be loaded"} and not pid_of(two["one"])  # a question changes nothing
    assert d.go("one")["ok"] and d.host.changes == ["one"]
    d.host.n = 12
    q = d.ask("two")
    assert (q["title"], q["yes"], q["no"]) == ("Unload one and load two?", "Unload one, load two", "Keep one")
    assert q["lines"] == ["Your 12 loaded files are read again."]
    said = d.go("two")
    assert said["ok"] and said["said"].startswith("two answers from now on. It was loaded in ")
    assert d.list() == {"one": "can be loaded", "two": "runs"} and not pid_of(two["one"]) and d.host.changes == ["one", "two"] and d.host.held == 0
    q = d.ask("one")
    assert q["confirmed"] and any(line.startswith("Last time it was loaded in ") for line in q["lines"])


def test_the_server_gets_no_keyboard_no_keys_and_its_own_folder(program: Path, two: dict[str, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.chdir(tmp_path)  # as the project
    lines(program, two, one=f"--says {tmp_path / 'said'} --price $5%h")
    write({"servers": [{"address": at(two["one"]), "model": "one", "start": ["A=$HOME", str(program), "--port", str(two["one"]), "--model", "one", "--says", str(tmp_path / "said")]}]})
    d = Deck()
    d.go("one")
    said = json.loads((tmp_path / "said").read_text())
    assert not said["keyboard"] and "ANTHROPIC_API_KEY" not in said["env"] and said["env"]["A"] == "$HOME" and said["folder"] == str(Path.home()) and said["first_to_go"] == "800"
    assert starts.start_of(pid_of(two["one"])).words[-1] == str(tmp_path / "said")


def test_a_dollar_reaches_the_server_as_it_was_written(program: Path) -> None:
    port = free_port()
    write({"servers": [{"address": at(port), "model": "a $5 %h $HOME", "start": [str(program), "--port", str(port), "--model", "a $5 %h $HOME"]}]})
    assert Deck().go("a $5 %h $HOME")["ok"]


def test_while_it_loads_the_page_can_say_how_far(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--loads 3")
    d = Deck()
    d.yes(d.ask("one")["token"])
    until(lambda: d.loader.state().get("line"))
    assert d.loader.state()["phase"] == "loads" and d.loader.state()["line"] == "one listens, api_key=•••" and Deck().list()["one"] == "is being loaded"
    with pytest.raises(NotNow, match="just loading one"):
        d.ask("two")
    assert d.loader.wait(30) and d.loader.state()["ok"]  # 503 with no name is no other model


def test_the_next_kvdeck_knows_it_as_its_own(two: dict[str, int]) -> None:
    Deck().go("one")
    d = Deck()
    d.host.now = at(two["one"]), "one"
    assert d.ask("two")["title"] == "Unload one and load two?" and d.go("two")["ok"] and not pid_of(two["one"])


def test_unload_alone(two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    q = d.ask("one", unload=True)
    assert q["title"] == "Unload one?" and d.yes(q["token"]) == {} and d.loader.wait(30)
    assert d.loader.state()["said"] == "one is unloaded." and not pid_of(two["one"])


# --- the yes ---


def test_a_yes_counts_once_and_only_for_its_question(two: dict[str, int]) -> None:
    d = Deck()
    old, q = d.ask("one"), d.ask("one")
    for token in (old["token"], "", "x"):
        with pytest.raises(NotNow, match="not open any more"):
            d.yes(token)
        q = d.ask("one")
    d.yes(q["token"])
    with pytest.raises(NotNow):
        d.yes(q["token"])
    d.loader.wait(30)


def test_from_another_computer_only_what_was_confirmed_here(program: Path, two: dict[str, int]) -> None:
    d = Deck()
    with pytest.raises(NotNow, match="Choose it once at the computer on which KVDeck runs, .*127.0.0.1.*, and say yes there"):
        d.ask("one", at_this_computer=False)
    d.go("one")
    d.go("two")
    assert d.ask("one", at_this_computer=False)["confirmed"]
    lines(program, two, one="--loads 0")
    with pytest.raises(NotNow, match="at the computer on which KVDeck runs"):
        d.ask("one", at_this_computer=False)


def test_a_yes_from_a_phone_starts_no_command_that_nobody_has_confirmed(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    d = Deck()
    with pytest.raises(NotNow, match="at the computer on which KVDeck runs"):  # asked at the computer, and the yes comes from the phone
        d.yes(d.ask("one")["token"], at_this_computer=False)
    d.go("one")
    d.go("two")
    for asked_here, yes_here in ((True, False), (False, False), (False, True)):
        lines(program, two)
        token = d.ask("one", at_this_computer=asked_here)["token"]
        lines(program, two, one=f"--says {tmp_path / 'ran'}")  # exchanged between the question and the yes
        with pytest.raises(NotNow, match="at the computer on which KVDeck runs"):
            d.yes(token, at_this_computer=yes_here)
        with pytest.raises(NotNow, match="not open any more"):
            d.yes(token)
    assert not (tmp_path / "ran").exists() and not d.ask("one")["confirmed"]


def test_the_old_one_does_not_come_back_by_a_command_that_nobody_has_confirmed(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    d = Deck()
    d.go("one")
    note = loading._file(at(two["one"]), ".json")
    said = json.loads(note.read_text())
    said["start"]["words"] += ["--says", str(tmp_path / "ran")]
    note.write_text(json.dumps(said))
    lines(program, two, two="--fails 'no room'")
    assert d.go("two")["said"].endswith("one is off. Choose it to load it.") and not (tmp_path / "ran").exists() and not pid_of(two["one"])


def test_a_forged_note_does_not_make_a_program_ours(program: Path, two: dict[str, int], run: Any) -> None:  # noqa: F811
    if not loading._scopes():
        pytest.skip("no groups here: then number and start time have to do")
    d = Deck()
    d.go("one")
    p = run(program, "--port", two["two"], "--model", "two")
    until(lambda: pid_of(two["two"]))
    said = json.loads(loading._file(at(two["one"]), ".json").read_text())
    for unit in (said["unit"], ""):
        loading._file(at(two["two"]), ".json").write_text(json.dumps({**said, "address": at(two["two"]), "model": "two", "pid": p.pid, "began": loading._stat(p.pid).start, "unit": unit}))
        assert all(p.pid not in loading.programs_of(r) for r in loading.running())
        assert unit or [r.model for r in loading.running()] == ["one"]


def test_a_command_that_was_exchanged_after_the_question_is_not_run(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    d = Deck()
    token = d.ask("one")["token"]
    lines(program, two, one=f"--says {tmp_path / 'ran'}")
    q = d.yes(token)
    assert "command for this model has changed" in q["lines"][0] and "ran" in q["command"] and not q["confirmed"]
    assert not (tmp_path / "ran").exists() and not d.loader.state()


def test_the_question_names_who_loses_something(two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    d.host.uses, d.host.is_busy, d.host.work = {"the chat in project xyz": True}, True, "the coding agent is working"
    assert d.ask("two")["lines"][:3] == ["one is still needed: the coding agent is working. KVDeck waits until that has ended.",
                                         "Another KVDeck uses it: the chat in project xyz. It gets no more answers from one and loses the files that it has loaded there.",
                                         "Something else is asking one now; its answer breaks off."]
    d.host.is_busy = None
    assert "KVDeck cannot see whether other programs use one." in d.ask("two")["lines"]


def test_a_new_user_since_the_question_brings_it_again(two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    token = d.ask("two")["token"]
    d.host.uses = {"the chat in project xyz": False}
    q = d.yes(token)
    assert q["lines"][0] == "Since the question one is used by another KVDeck too: the chat in project xyz."
    d.host.uses = {"the chat in project xyz": True}  # the same one, with files now, is nobody new
    d.host.free.clear()  # own work goes on, and in this time somebody else comes
    assert d.yes(q["token"]) == {}
    until(lambda: d.loader.state()["phase"] == "waits_for_work")
    d.host.uses = {"the chat in project xyz": True, "Studio in project new": False}
    d.host.free.set()
    assert d.loader.wait(30)
    said = d.loader.state()
    assert not said["ok"] and said["why"].endswith("Studio in project new.") and said["again"] and pid_of(two["one"]) and d.host.held == 0


def test_own_work_is_waited_for_and_can_be_kept(two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    d.host.free.clear()
    d.yes(d.ask("two")["token"])
    until(lambda: d.loader.state()["phase"] == "waits_for_work")
    assert pid_of(two["one"])
    d.loader.cancel("waits_for_work")
    assert d.loader.wait(30) and d.loader.state()["said"] == "Nothing was changed." and pid_of(two["one"]) and not pid_of(two["two"])


# --- a server that KVDeck did not start ---


def test_a_server_started_elsewhere_is_never_ended(program: Path, two: dict[str, int], run: Any) -> None:  # noqa: F811
    p = run(program, "--port", two["one"], "--model", "one")
    until(lambda: pid_of(two["one"]))
    d = Deck()
    d.host.now = at(two["one"]), "one"
    q = d.ask("two")
    assert q["title"] == "Load two when you have ended one?" and "one was started elsewhere, so KVDeck does not end it." in q["lines"][0]
    with pytest.raises(NotNow, match="did not start this model"):
        d.ask("one", unload=True)
    d.yes(q["token"])
    until(lambda: d.loader.state()["phase"] == "waits_for_end")
    time.sleep(0.3)
    assert p.poll() is None and not pid_of(two["two"])
    p.kill()  # the person ends it
    assert d.loader.wait(30) and d.loader.state()["ok"] and d.host.changes == ["two"]


def test_beside_a_server_started_elsewhere(program: Path, two: dict[str, int], run: Any) -> None:  # noqa: F811
    p = run(program, "--port", two["one"], "--model", "one")
    until(lambda: pid_of(two["one"]))
    d = Deck()
    d.host.now = at(two["one"]), "one"
    q = d.ask("two")
    assert q["beside"] == "Load two beside it"
    d.yes(q["token"], beside=True)
    assert d.loader.wait(30) and d.loader.state()["ok"] and p.poll() is None


def test_nothing_is_loaded_when_nobody_is_there_any_more(program: Path, two: dict[str, int], run: Any) -> None:  # noqa: F811
    p = run(program, "--port", two["one"], "--model", "one")
    until(lambda: pid_of(two["one"]))
    d = Deck()
    d.host.now = at(two["one"]), "one"
    d.yes(d.ask("two")["token"])
    d.host.present = False
    p.kill()
    assert d.loader.wait(30) and "was not loaded" in d.loader.state()["said"] and not pid_of(two["two"])


@pytest.mark.parametrize("what", ["began", "boot", "unit", "no note"])
def test_a_note_that_does_not_fit_ends_nobody(what: str, two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """The number of the program was given out again, or the computer was started anew. Where the system keeps groups, the name of the group says it."""
    if what in ("began", "boot"):
        monkeypatch.setattr(loading, "_has_scopes", "")
    elif what == "unit" and not loading._scopes():
        pytest.skip("no groups here")
    d = Deck()
    d.go("one")
    note = loading._file(at(two["one"]), ".json")
    said = json.loads(note.read_text())
    if what == "no note":
        note.unlink()
    else:
        note.write_text(json.dumps({**said, what: said[what] + 1 if what == "began" else "another" if what == "boot" else "kvdeck-model-000000000000.scope"}))
    assert not loading.running() and d.ask("two")["title"] == "Load two when you have ended one?"
    os.kill(said["pid"], signal.SIGKILL)


# --- room ---


def test_both_stay_if_there_was_room_for_both(two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Deck()
    monkeypatch.setattr(starts, "cards_of", lambda pids: {"card": 40})
    d.go("two")
    d.go("one")
    monkeypatch.setattr(starts, "free_on_cards", lambda: {"card": 39})
    assert d.ask("two")["title"] == "Unload one and load two?"
    monkeypatch.setattr(starts, "free_on_cards", lambda: {"card": 40})
    assert d.ask("two")["title"] == "Load two? one stays loaded, there is room for both."
    assert d.go("two")["ok"] and pid_of(two["one"]) and pid_of(two["two"])


def test_a_model_on_another_card_stays(two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Deck()
    monkeypatch.setattr(starts, "cards_of", lambda pids: {"second card": 40})
    d.go("two")
    monkeypatch.setattr(starts, "cards_of", lambda pids: {"card": 40})
    d.go("one")
    assert d.ask("two")["title"] == "Load two? one stays loaded."


def test_the_same_port_always_changes(program: Path) -> None:
    port = free_port()
    lines(program, {"one": port, "two": port})
    d = Deck()
    d.go("one")
    d.host.uses = {"Studio in project new": False}
    q = d.ask("two")
    assert q["title"] == "Unload one and load two?" and q["lines"][0] == f"Both use port {port}." and q["lines"][1].endswith("and is answered by two then.")
    assert d.go("two")["ok"] and d.list() == {"one": "can be loaded", "two": "runs"}


def test_without_an_nvidia_card_there_is_never_said_to_be_room(two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    for measured in ({}, {"card": 0}):
        monkeypatch.setattr(starts, "cards_of", lambda pids: measured)
        d = Deck()
        for model in ("one", "two", "one", "two"):
            assert d.go(model)["ok"] and [r.model for r in loading.running()] == [model]


def test_one_of_ours_that_still_loads_at_this_port_is_in_the_way(program: Path) -> None:
    port = free_port()
    lines(program, {"one": port, "two": port}, one="--silent 60")
    killed("one", "loads", then="time.sleep(0.5)")
    d = Deck()
    assert d.ask("two")["title"] == "Unload one and load two?" and d.go("two")["ok"] and [r.model for r in loading.running()] == ["two"]


# --- the new one does not come ---


@pytest.mark.parametrize("more, says", [("--port 0", "Write the same port in both"), ("--api-key abc", "wants a key")])
def test_a_server_that_would_never_answer_here(more: str, says: str, program: Path, two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    lines(program, two, two=more.replace("0", str(free_port())) if "port" in more else more)
    said = d.go("two")["said"]
    assert says in said and said.endswith("one answers again.") and "abc" not in said


@pytest.mark.parametrize("what", ["note", "tell", "changing"])
def test_what_fails_in_the_middle_leaves_nothing_behind(what: str, program: Path, two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Deck()
    d.go("one")
    real, broken = loading.FrontStore._write, [True]

    def write_it(target: Path, data: bytes) -> None:
        if broken[0] and (what == "changing" and target.name == "changing.json" or what == "note" and b'"model": "two"' in data and b'"pid": 0' not in data and target.suffix == ".json" and "changing" not in target.name and "starts" not in target.name):
            raise OSError(28, "No space left on device")
        real(target, data)

    monkeypatch.setattr(loading.FrontStore, "_write", staticmethod(write_it))
    if what == "tell":
        monkeypatch.setattr(d.host, "tell", lambda: 1 / 0)
        assert d.go("two")["ok"]
        return
    said = d.go("two")
    assert not said["ok"] and "No space left" in said["said"] and [r.model for r in loading.running()] == ["one"] and not pid_of(two["two"])
    broken[0] = False
    assert Deck().go("two")["ok"]  # nobody is said to be loading any more


def test_a_settings_folder_that_cannot_be_written(two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    def full(self: Any) -> Any:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(starts.Starts, "_changed", full)
    d = Deck()
    assert d.go("one")["ok"] and d.go("two")["ok"] and d.ask("one")["confirmed"]


def test_the_change_fails_on_the_way_back(program: Path, two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Deck()
    d.go("one")
    lines(program, two, two="--fails x")
    monkeypatch.setattr(d.host, "change", lambda *a: 1 / 0)
    assert "one is loaded, but KVDeck could not change to it" in d.go("two")["said"] and pid_of(two["one"])


def test_a_second_press_for_the_new_one_does_not_stop_the_old_one(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--loads 1", two="--loads 60")
    d = Deck()
    d.go("one")
    d.yes(d.ask("two")["token"])
    d.loader.cancel("ends")  # nothing can be cancelled there
    until(lambda: d.loader.state().get("phase") == "loads" and pid_of(two["two"]))
    d.loader.cancel("loads")
    until(lambda: d.loader.state().get("phase") == "back")
    d.loader.cancel("loads")
    assert d.loader.wait(30) and d.loader.state()["said"].endswith("one answers again.")


def test_two_ways_to_start_one_model_are_two(program: Path) -> None:
    port = free_port()
    write({"servers": [{"name": n, "address": at(port), "model": "one", "start": f"{program} --port {port} --model one --loads {t}"} for n, t in (("fast", 0), ("long", 0.1))]})
    d = Deck()
    by_name = {r["name"]: r["id"] for r in d.known.rows()[0]}
    assert len(set(by_name.values())) == 2
    assert all(d.loader.question(by_name[n], at_this_computer=True)["command"].endswith(end) for n, end in (("fast", "--loads 0"), ("long", "--loads 0.1")))


def test_another_kvdeck_can_go_on_while_one_waits_for_a_person(program: Path, two: dict[str, int], run: Any) -> None:  # noqa: F811
    run(program, "--port", two["one"], "--model", "one")
    until(lambda: pid_of(two["one"]))
    a, b = Deck(), Deck()
    a.host.now = at(two["one"]), "one"
    a.yes(a.ask("two")["token"])
    until(lambda: a.loader.state().get("phase") == "waits_for_end")
    third = free_port()
    write({"servers": [{"address": at(third), "model": "three", "start": f"{program} --port {third} --model three"}]})
    assert b.go("three")["ok"]
    a.loader.cancel("waits_for_end")
    assert a.loader.wait(30)


def test_no_key_can_be_read_by_others(program: Path, tmp_path: Path) -> None:
    """The words of a program can be read by all, and the system writes those of a group into its journal."""
    port, seen = free_port(), []
    write({"servers": [{"address": at(port), "model": "one", "start": f"{program} --port {port} --model one --loads 0.5 --says {tmp_path / 'my-secret'}"}]})
    d = Deck()
    d.yes(d.ask("one")["token"])
    until(lambda: loading.running())
    unit = loading.running()[0].unit
    d.loader.wait(30)
    if unit:
        seen.append(subprocess.run(["systemctl", "--user", "show", unit], capture_output=True, text=True).stdout)
        assert "Description=A model server started by KVDeck" in seen[0] and "my-secret" not in seen[0] and "my-secret".encode().hex() not in seen[0]


@pytest.mark.parametrize("more, says", [("--fails 'out of memory'", "The server said: out of memory"), ("--model other", "this command loads other"),
                                        ("--no-such-word", "unrecognized arguments"), ("--fails NOT_APPROVED", "Do that once at the terminal")])
def test_the_old_one_comes_back(more: str, says: str, program: Path, two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    lines(program, two, two=more)
    said = d.go("two")
    assert not said["ok"] and says in said["said"] and said["said"].endswith("one answers again.") and "--dangerously-a" not in said["said"]
    assert d.host.changes == ["one", "one"] and pid_of(two["one"]) and not pid_of(two["two"]) and d.host.held == 0


def test_the_reason_stands_there_without_the_steps_before_it(program: Path, two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    lines(program, two, two="--fails '[    OK    ] Prepare model.  0.0s\n[ PENDING  ] Initialize GPU.\nError: memory limit is 5 bytes'")
    said = d.go("two")["said"]
    assert "The server said: Error: memory limit is 5 bytes\n" in said and "Prepare model" not in said
    lines(program, two, two="--fails '[ PENDING  ] Initialize GPU.'")  # all it has said
    assert "The server said: [ PENDING  ] Initialize GPU." in d.go("two")["said"]


def test_cancel_brings_the_old_one_back(program: Path, two: dict[str, int]) -> None:
    d = Deck()
    d.go("one")
    lines(program, two, two="--loads 60")
    d.yes(d.ask("two")["token"])
    until(lambda: d.loader.state().get("phase") == "loads" and pid_of(two["two"]))
    d.loader.cancel("loads")
    assert d.loader.wait(30) and d.loader.state()["said"] == "Cancelled, two was not loaded.\none answers again." and not pid_of(two["two"])


def test_neither_comes(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    off = tmp_path / "off"
    lines(program, two, one=f"--fails 'no card' --fails-if {off}", two="--fails 'no room'")
    d = Deck()
    d.go("one")
    off.touch()
    said = d.go("two")["said"]
    assert "no room" in said and "one did not come back either" in said and "no card" in said and said.endswith("choose a model to load it.")
    assert d.list() == {"one": "can be loaded", "two": "can be loaded"} and d.host.held == 0


def test_a_command_that_does_not_stay(two: dict[str, int]) -> None:
    write({"servers": [{"address": at(two["one"]), "model": "one", "start": "true"}]})
    assert "must stay in the foreground" in Deck().go("one")["said"]


def test_nothing_is_ended_if_the_new_one_cannot_come(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    model = tmp_path / "a.gguf"
    model.touch()
    lines(program, two, two=str(model))
    d = Deck()
    d.go("one")
    first, token = pid_of(two["one"]), d.ask("two")["token"]
    model.rename(tmp_path / "b.gguf")
    d.yes(token)
    assert d.loader.wait(30) and "is not there any more" in d.loader.state()["said"] and pid_of(two["one"]) == first


ENGINE = """#!{python}
import json, sys
open({log!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1] == "models":
    {answer}
"""


@pytest.mark.parametrize("trusted, answer, ok", [
    ("", "sys.exit('Error: core signer is not a configured publisher')", False),
    ("[[imported]]\nfingerprint = 'f0'\nnamespace = 'maker'\n", "print(json.dumps({'core': {'publisher': {'fingerprint': 'f0', 'namespace': 'maker'}}}))", False),
    ("[[trusted]]\nfingerprint = 'f0'\nnamespace = 'maker'\n", "print(json.dumps({'core': {'publisher': {'fingerprint': 'f0', 'namespace': 'maker'}}}))", True)])
def test_an_unapproved_publisher_is_seen_before_anything_is_ended(trusted: str, answer: str, ok: bool, two: dict[str, int], program: Path, tmp_path: Path) -> None:
    """Our engine takes a key that was only imported for good when it is asked about a model, and refuses at the start."""
    flare, trust, log = tmp_path / "flare", tmp_path / "trust.toml", tmp_path / "log"
    trust.write_text(trusted)
    flare.write_text(ENGINE.format(python=sys.executable, log=str(log), answer=answer))
    flare.chmod(0o755)
    d = Deck()
    d.go("one")
    first = pid_of(two["one"])
    write({"servers": [{"address": at(two["one"]), "model": "one", "start": f"{program} --port {two['one']} --model one"},
                       {"address": at(two["two"]), "model": "two", "start": f"{flare} run maker/two --publisher-keys p.json --trust-store={trust}"}]})
    said = d.go("two")["said"]
    asked = log.read_text().splitlines()
    assert asked[0] == f"models inspect --json --trust-store {trust} maker/two"  # not the publisher's own file: it proves the signature, not the approval
    assert ("is not approved yet" in said, len(asked), pid_of(two["one"]) == first) == ((False, 2, False) if ok else (True, 1, True))
    assert all("--dangerously" not in line for line in asked)


# --- ending ---


def test_what_the_server_has_started_ends_too(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--child")
    d = Deck()
    d.go("one")
    its = loading.programs_of(loading.running()[0])
    assert len(its) == 2 and len({os.getsid(pid) for pid in its}) == 2
    d.go("two")
    assert not any((now := starts._stat(pid)) and now.start == began and not now.over for pid, began in its.items())


def test_a_start_script(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    script = tmp_path / "start.sh"
    script.write_text(f"#!/bin/sh\n{program} --port {two['one']} --model one\necho after\n")
    script.chmod(0o755)
    write({"servers": [{"address": at(two["one"]), "model": "one", "start": str(script)}, {"address": at(two["two"]), "model": "two", "start": f"{program} --port {two['two']} --model two"}]})
    d = Deck()
    assert d.go("one")["ok"] and d.go("two")["ok"] and not pid_of(two["one"])


def test_one_that_does_not_end_waits_for_a_press(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--stays")
    d = Deck()
    d.go("one")
    d.yes(d.ask("two")["token"])
    until(lambda: d.loader.state().get("phase") == "ends")
    time.sleep(0.3)
    assert d.loader.state()["ends"] == "one" and pid_of(two["one"])
    d.loader.end_now()
    assert d.loader.wait(30) and d.loader.state()["ok"] and not pid_of(two["one"])


def test_nothing_stays_open(two: dict[str, int]) -> None:
    """Neither for a KVDeck that never loads anything, nor after a change."""
    def count() -> int:
        return len(os.listdir("/proc/self/fd"))

    before = count()
    decks = [Deck() for _ in range(20)]
    assert count() == before
    decks[0].go("one")
    decks[0].go("two")
    assert count() == before


def test_a_press_for_one_does_not_kill_the_next(program: Path, two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """"End it now" was for the new model. The next ending asks in the ordinary way again."""
    lines(program, two, two="--loads 60 --stays")
    d = Deck()
    d.go("one")
    d.yes(d.ask("two")["token"])
    until(lambda: d.loader.state().get("phase") == "loads" and pid_of(two["two"]))
    d.loader.cancel("loads")
    until(lambda: d.loader.state().get("ends") == "two")
    d.loader.end_now()
    assert d.loader.wait(30) and d.loader.state()["said"].endswith("one answers again.")
    told, real = [], signal.pidfd_send_signal
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sign, *a: (told.append(sign), real(fd, sign, *a)))
    d.loader._end(loading.running()[0])
    assert told and set(told) == {signal.SIGTERM}


def test_ending_goes_on_when_no_more_files_can_be_opened(two: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Deck()
    d.go("one")
    tried, real = [], os.pidfd_open

    def full(pid: int) -> int:
        tried.append(time.monotonic())
        if tried[-1] - tried[0] < 0.6:
            raise OSError(24, "Too many open files")
        return real(pid)

    monkeypatch.setattr(os, "pidfd_open", full)
    d.loader._end(loading.running()[0])
    assert not pid_of(two["one"]) and len(tried) < 12


def test_nothing_is_left_when_the_first_program_ends_before_its_others(program: Path, two: dict[str, int], tmp_path: Path) -> None:
    """A start script with `&`, or a server whose main program dies while its workers go on."""
    if not loading._scopes():
        pytest.skip("no groups here")
    script = tmp_path / "start.sh"
    script.write_text(f"#!/bin/sh\n{program} --port {two['two']} --model two --silent 2 &\nsleep 0.5\n")
    script.chmod(0o755)
    d = Deck()
    d.go("one")
    write({"servers": [{"address": at(two["one"]), "model": "one", "start": f"{program} --port {two['one']} --model one"}, {"address": at(two["two"]), "model": "two", "start": str(script)}]})
    assert "must stay in the foreground" in d.go("two")["said"] and [r.model for r in loading.running()] == ["one"]
    time.sleep(2.2)
    assert not pid_of(two["two"])
    lines(program, two, two="--child")
    d.go("two")
    [one] = loading.running()
    os.kill(one.pid, signal.SIGKILL)  # it crashes, and its helper goes on
    until(lambda: not one.lives)
    assert loading.running() and d.ask("one")["title"] == "Unload two and load one?" and d.go("one")["ok"] and [r.model for r in loading.running()] == ["one"]


# --- two KVDecks, and one that is ended in the middle ---


def test_only_one_kvdeck_changes_at_a_time(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--loads 5")
    a, b = Deck(), Deck()
    a.yes(a.ask("one")["token"])
    until(lambda: a.loader.state().get("phase") == "loads" and loading.running())
    said = b.go("two")
    assert said["said"] == "Another KVDeck (Studio, project abc) is just loading one. Nothing was changed." and not pid_of(two["two"])
    assert a.loader.wait(30) and a.loader.state()["ok"]


KILLED = """
import os, sys, time
sys.path[:0] = {path!r}
from kvlink.studio import servers, starts, loading
from pathlib import Path
servers.settings_file = lambda: Path({file!r})
servers.ports_here = lambda: []
starts.free_on_cards = lambda: {{"card": 100}}
from test_loading import Deck
d = Deck()
{first}
d.yes(d.ask({model!r})["token"])
while d.loader.state().get("phase") != {phase!r}: time.sleep(0.005)
{then}
os.kill(os.getpid(), 9)
"""


def killed(model: str, phase: str, first: str = "", then: str = "") -> None:
    code = KILLED.format(path=[str(Path(__file__).parents[1]), str(Path(__file__).parent)], file=str(servers.settings_file()), model=model, phase=phase, first=first, then=then)
    assert subprocess.run([sys.executable, "-c", code]).returncode == -9


def test_a_kvdeck_that_is_ended_while_a_model_loads(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--loads 6")
    killed("one", "loads", then="while not (r := loading.running()) or not r[0].pid: time.sleep(0.005)")
    d = Deck()
    assert d.list()["one"] == "is being loaded" and loading.left_half().startswith("KVDeck was ended while it changed the local model.") and not loading.left_half()
    until(lambda: d.list()["one"] == "runs")
    d.host.now = at(two["one"]), "one"
    assert d.go("two")["ok"] and not pid_of(two["one"])  # it is known as KVDeck's own


def test_a_kvdeck_that_is_ended_before_it_has_noted_the_number_of_the_server(program: Path, two: dict[str, int]) -> None:
    if not loading._scopes():
        pytest.skip("no groups here")
    d = Deck()
    d.go("one")
    note = loading._file(at(two["one"]), ".json")
    note.write_text(json.dumps({**json.loads(note.read_text()), "pid": 0, "began": 0}))
    assert Deck().ask("two")["title"] == "Unload one and load two?" and Deck().go("two")["ok"] and not pid_of(two["one"])


def test_a_kvdeck_that_is_ended_between_the_two(program: Path, two: dict[str, int]) -> None:
    lines(program, two, one="--stays")
    killed("two", "ends", first='d.go("one")', then="time.sleep(0.1)")
    [one] = loading.running()  # told to end, but it is one that stays
    for pid in loading.programs_of(one):
        os.kill(pid, signal.SIGKILL)
    until(lambda: not loading.running())
    assert loading.left_half()
    assert Deck().list() == {"one": "can be loaded", "two": "can be loaded"}


def test_a_server_that_goes_into_its_group_between_two_looks_is_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+C in the first moment of a start: "Cancelled" was said, and the server ran on and held the card."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        stat = loading._stat(proc.pid)
        assert stat is not None
        one = loading.Running("http://127.0.0.1:1", "m", "a", loading.Start((), "", (), True, ()), proc.pid, stat.start, loading._boot(), "kvdeck-model-000000000000.scope")
        for look in (lambda: loading.programs_of(one), lambda: one.ours):
            moved: list[bool] = []

            def seen(there: bool) -> bool:
                """It moves right after the first look."""
                found = bool(moved) is there
                moved.append(True)
                return found

            monkeypatch.setattr(loading.Running, "on_the_way", lambda self: seen(False))
            monkeypatch.setattr(loading.Running, "in_its_group", lambda self: {self.pid} if seen(True) else set())
            assert look()
    finally:
        proc.kill()
        proc.wait()

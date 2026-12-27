""""Unload X and load Y?" in a whole Studio: over the page's route, with the files that are loaded. Servers are small real programs."""
from __future__ import annotations

import ast
import http.client
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import kvlink
from kvlink.studio import loading, local_work, servers, starts, stopping
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kept import Neighbours
from kvlink.studio.server import create_server, nobody_answers
from test_another_local_model import NAMES, ask, source
from test_loading import pid_of, place  # noqa: F401
from test_starts import at, free_port, until, write

pytestmark = pytest.mark.skipif(not starts.possible(), reason="needs /proc")


class Studio:
    def __init__(self, folder: Path, port: int) -> None:
        (folder / "ws").mkdir(parents=True)
        for n, name in enumerate(NAMES):
            (folder / "ws" / name).write_text(source(name, 10 * n + 7))
        self.http = create_server(port=0, workspace=folder / "ws", state_dir=folder / "state", adapter_override=HeliosAdapter(base_url=at(port)))
        self.kernel = self.http.kernel
        for name in NAMES:
            self.kernel.mount_file(name)
        self.page = self.kernel.subscribe_events()
        self.address = f"127.0.0.1:{self.http.server_port}"
        self.headers = {"Content-Type": "application/json", "X-Studio-Human-Token": self.kernel.guardrails.human_token, "Host": self.address, "Origin": f"http://{self.address}"}
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()

    def post(self, body: dict[str, Any], path: str = "/api/studio/local_model", **headers: str) -> tuple[int, dict[str, Any]]:
        c = http.client.HTTPConnection(self.address, timeout=30)
        c.request("POST", path, json.dumps(body), {**self.headers, **headers})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def row(self, model: str) -> str:
        self.kernel.look_for_servers()
        return next(r["id"] for r in self.kernel.known_servers()[0] if r["model_id"] == model)

    def ask_for(self, model: str, **more: Any) -> dict[str, Any]:
        code, said = self.post({"ask": self.row(model), **more})
        assert code == 200, said
        return said["question"]

    def go(self, model: str) -> dict[str, Any]:
        assert self.post({"yes": self.ask_for(model)["token"]})[1]["question"] == {}
        assert self.kernel.loader.wait(60)
        return self.post({})[1]["state"]

    def said(self) -> list[dict[str, Any]]:
        out = []
        while not self.page.empty():
            out.append(self.page.get())
        return out


@pytest.fixture()
def ports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    flare = tmp_path / "engine" / "flare"
    flare.parent.mkdir()
    flare.write_text(f"#!{sys.executable}\n" + Path(__file__).with_name("small_flare.py").read_text(encoding="utf-8"), encoding="utf-8")
    flare.chmod(0o755)
    monkeypatch.setenv("SMALL_FLARE_PATH", os.pathsep.join([str(Path(kvlink.__file__).parents[1]), str(Path(__file__).parent)]))
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)
    out = {"one": free_port(), "two": free_port()}
    write({"servers": [{"address": at(p), "model": m, "start": f"{flare} run {m} --port {p} --fails-if {tmp_path / f'no_{m}'} --silent {0.3 if m == 'two' else 0}"} for m, p in out.items()]})
    return out


@pytest.fixture()
def studio(tmp_path: Path, ports: dict[str, int]) -> Iterator[Studio]:
    s = Studio(tmp_path / "s", ports["one"])
    yield s
    s.http.shutdown()
    s.http.server_close()
    s.kernel.close()


def stored(s: Studio) -> bool:
    return not s.kernel._not_stored()


def test_one_yes_changes_the_model_and_the_files_are_read_again(studio: Studio, ports: dict[str, int]) -> None:
    assert studio.go("one")["ok"]
    assert ask(studio.kernel) == "I am one." and stored(studio)
    q = studio.ask_for("two")
    assert q["title"] == "Unload one and load two?" and "Your 3 loaded files are read again." in q["lines"]
    studio.said()
    assert studio.go("two")["ok"]
    until(lambda: stored(studio))
    assert ask(studio.kernel) == "I am two." and not pid_of(ports["one"]) and len(studio.kernel._files_on_card()) == 3
    assert {r["model_id"]: r["state"] for r in studio.kernel.servers.rows()[0] if r["model_id"] in ("one", "two")} == {"one": "off", "two": "runs"}  # nobody has looked again
    assert any(e[1].get("reason") == "loading" for e in studio.said())


def test_the_old_one_comes_back_with_its_files_by_itself(studio: Studio, ports: dict[str, int], tmp_path: Path) -> None:
    studio.go("one")
    ask(studio.kernel)
    first = pid_of(ports["one"])
    (tmp_path / "no_two").touch()
    said = studio.go("two")
    assert not said["ok"] and "no room on the card" in said["said"] and said["said"].endswith("one answers again.") and pid_of(ports["one"]) not in (None, first)
    until(lambda: stored(studio))  # nobody has done anything
    adapter = studio.kernel.adapter
    held = {b["brick_id"] for b in adapter._get_json("/v1/kv/bricks")[1]["bricks"]}  # and the server says so too
    assert set(studio.kernel._active_helios_ids.values()) <= held and len(held) >= 3
    assert ask(studio.kernel) == "I am one."


def test_a_question_meanwhile_waits_and_is_answered_by_the_new_one(studio: Studio, ports: dict[str, int]) -> None:
    studio.go("one")
    said: list[str] = []
    studio.post({"yes": studio.ask_for("two")["token"]})
    until(lambda: studio.kernel.local_work.held_by_another())
    several = [threading.Thread(target=lambda: said.append(ask(studio.kernel))) for _ in range(4)]
    for t in several:
        t.start()
    for t in several:
        t.join(60)
    assert said == ["I am two."] * 4


def test_a_question_that_waits_can_be_stopped(studio: Studio) -> None:
    work, answers, over = studio.kernel.local_work, stopping.Answers(), threading.Event()

    def one() -> None:
        with answers.begin("t", "a"):
            work.begin("an answer is being written")
            over.set()

    assert work.hold(threading.Event())
    try:
        threading.Thread(target=one).start()
        assert not over.wait(0.3)
        answers.stop("a")
        assert over.wait(5) and not work.now()
    finally:
        work.let_go()


def test_work_of_now_is_waited_for_and_what_it_starts_itself_is_not_held(studio: Studio) -> None:
    """An agent has helpers. If these waited for the change, and the change for the agent, nothing would ever go on."""
    work, given_up, held = studio.kernel.local_work, threading.Event(), []
    agent = work.begin("the coding agent is working")
    t = threading.Thread(target=lambda: held.append((work.hold(given_up), work.let_go())))
    t.start()
    helper = work.begin("a helper is reading")
    agent.over()
    t.join(0.3)
    assert t.is_alive()
    helper.over()
    t.join(5)
    assert held == [(True, None)]
    last = work.begin("x")
    t = threading.Thread(target=lambda: held.append(work.hold(given_up)))
    t.start()
    given_up.set()
    work.look_again()
    t.join(5)
    assert held[1:] == [False] and last


def test_nobody_else_changes_the_server_meanwhile(studio: Studio, ports: dict[str, int]) -> None:
    studio.go("one")
    ready, go_on = threading.Event(), threading.Event()

    def loads() -> None:
        studio.kernel.local_work.hold(threading.Event())
        ready.set()
        go_on.wait(20)
        studio.kernel.local_work.let_go()

    t = threading.Thread(target=loads)
    t.start()
    ready.wait(5)
    code, said = studio.post({"backbone_id": studio.row("one")}, "/api/studio/backend/select")
    go_on.set()
    t.join()
    assert code == 400 and said["error"] == str(local_work.BeingLoaded())


def test_who_else_is_at_the_server_is_named(studio: Studio, ports: dict[str, int]) -> None:
    studio.go("one")
    other = Neighbours(studio.kernel.kept.neighbours._folder, "chat", Path("/x/other"))
    other.write(at(ports["one"]).replace("127.0.0.1", "localhost"), [], ["sl_ent_a_py_1_2_3_4"])
    assert "Another KVDeck uses it: the chat in project other. It gets no more answers from one and loses the files that it has loaded there." in studio.ask_for("two")["lines"]
    other.close(True)
    assert not any("Another KVDeck" in line for line in studio.ask_for("two")["lines"])


# --- who may say yes ---


@pytest.mark.parametrize("body", [{"ask": "ROW"}, {"yes": "TOKEN"}, {"cancel": "loads"}, {"end_now": True}, {"forget": "ROW"}, {}])
def test_only_the_page_of_the_person(body: dict[str, Any], studio: Studio, ports: dict[str, int]) -> None:
    row, token = studio.row("one"), studio.ask_for("one")["token"]
    body = json.loads(json.dumps(body).replace("ROW", row).replace("TOKEN", token))
    for change in ({"X-Studio-Human-Token": ""}, {"Origin": "http://evil.example"}, {"Content-Type": "text/plain"}):
        code, said = studio.post(body, **change)
        assert code in (403, 415), said
    assert studio.post({**body, "actor": "agent"})[0] == 403
    assert not studio.kernel.loader.state() and not pid_of(ports["one"])


def test_the_place_of_the_person_is_seen_by_the_route(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kvlink.studio.server.StudioRequestHandler._at_this_computer", lambda self: False)
    code, said = studio.post({"ask": studio.row("one")})
    assert code == 409 and "at the computer on which KVDeck runs" in said["error"]


def test_a_command_in_the_request_is_nothing(studio: Studio, ports: dict[str, int], tmp_path: Path) -> None:
    token = studio.ask_for("one")["token"]
    studio.post({"yes": token, "start": f"touch {tmp_path / 'ran'}", "command": f"touch {tmp_path / 'ran'}"})
    assert studio.kernel.loader.wait(30) and pid_of(ports["one"]) and not (tmp_path / "ran").exists()


def test_the_yes_has_no_other_door() -> None:
    """Whoever adds a call of `yes` or of the steps behind it has to name it here: is it a person who presses?"""
    root, found = Path(kvlink.__file__).parent / "studio", set()
    for file in root.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in ("loader", "Loader"):
                found.add(f"{file.relative_to(root).as_posix()}:{node.attr}")
    assert found == {"kernel.py:loader", "kernel.py:Loader", "server.py:loader"}
    calls = {f.name: len(re.findall(r"loader\.yes\(", f.read_text(encoding="utf-8"))) for f in root.parent.rglob("*.py")}
    assert {name: n for name, n in calls.items() if n} == {"server.py": 1, "load_in_chat.py": 1}  # that one: test_load_in_the_terminal.py


# --- the start ---


def test_the_terminal_names_what_can_be_loaded(ports: dict[str, int]) -> None:
    known = servers.Known()
    assert known.can_be_loaded() == ["one", "two"]
    assert nobody_answers({"live": False}, at(9), known.can_be_loaded()) == (
        f"No model server answers at {at(9)}. KVDeck can load one or two: choose it in the page, under the name of the model at the box for your question.")
    assert "How to start one" in nobody_answers({"live": False}, at(9)) and not nobody_answers({"live": True}, at(9), ["one"])


def test_a_seen_model_can_be_taken_off_the_list(studio: Studio, ports: dict[str, int]) -> None:
    studio.go("one")
    write({"servers": []})
    assert [r["model_id"] for r in studio.kernel.known_servers()[0]] == ["one"]
    loading.running()
    for one in loading.running():
        studio.kernel.loader._end(one)
    row = studio.row("one")
    studio.post({"forget": row})
    assert not studio.kernel.known_servers()[0]

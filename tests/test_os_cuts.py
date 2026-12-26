"""A passage that the person cut out of a file in the studio stays out of `kvdeck chat` and `kvdeckd` too: of what is
compiled, of what tools and searches answer, and no model writes over it. The cut is made by the real studio."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.os_core import kvdeckd
from kvlink.os_core.cli import main
from kvlink.os_core.tools import compute_line_hash
from kvlink.studio import cuts
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel
from test_cuts import Model, cut, no_graphics_card  # noqa: F401
from test_os_brick_fronts import Engine, chat, serve, typed  # noqa: F401

SECRET = "    key = 'hunter2-very-long'\n"
MORE = "".join(f"def plain_{i}(z):\n    return z - {i}\n\n\n" for i in range(400))
CODE = f"import os\n\n\ndef first(x):\n    return x + 1\n\n\ndef opens_the_door(y):\n    note = 'before'\n{SECRET}    return y * 7919\n\n\n{MORE}"
# another file under the same name: where the passage stood cannot be told
LOST = "import json\n\n\ndef quite(another):\n" + SECRET.replace("hunter2", "hunter3") + "".join(f"\n\ndef row_{i}():\n    return 'something else {i}'\n" for i in range(50))


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: Any) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KVLINK_STATE_DIR", raising=False)
    return tmp_path / "home"


def cut_in_the_studio(ws: Path, *names: str, what: str = SECRET) -> None:
    k = StudioKernel(ws, adapter=Model())
    for name in names:
        k.mount_file(name)
        assert cut(k, what, name)["ok"]
    k._save_persisted_snapshots()
    k.close()


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "door.py").write_text(CODE)
    (root / "open.py").write_text("def open_word(): return 1\n")
    cut_in_the_studio(root, "door.py")
    return root


@pytest.fixture
def start(monkeypatch: Any) -> Iterator[Callable[..., Any]]:
    made = []

    def new(folder: Path, **options: Any) -> Any:
        engine, adapter = Engine(), HeliosAdapter(base_url="http://127.0.0.1:9")
        monkeypatch.setattr(adapter, "_post", engine.post)
        rt: Any = KVOSRuntime(folder, adapter, offline=True, enable_time_machine=False, **options)
        rt.engine = engine
        made.append(rt)
        return rt

    yield new
    for rt in made:
        rt.close()


def loaded(rt: Any) -> str:
    return str(rt.engine.held[rt._handles["door.py"]][1])


def tool(rt: Any, name: str, **args: Any) -> dict:
    return rt.agent_loop.dispatch_tool(name, args)


def daemon(rt: Any) -> KVDeckDaemon:
    return KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")


def after_a_switch(rt: Any, ws: Path) -> Any:
    node = rt.session_tree.append_node(kind="turn", kv_manifest={"mounted_bricks": ["door.py"]})
    return rt.switch_session(node.node_id)


def a_slice_after_a_switch(rt: Any, ws: Path) -> Any:
    name = "door.py::opens_the_door"
    node = rt.session_tree.append_node(kind="turn", kv_manifest={"mounted_bricks": [name]})
    res = rt.switch_session(node.node_id)
    rt._handles["door.py"] = rt._handles[name]
    return res


def pi_edits(rt: Any, ws: Path) -> Any:
    (ws / "door.py").write_text(CODE + "# more\n")
    return daemon(rt).handle_tool_after({"tool_name": "edit", "input": {"path": "door.py"}})


def pi_runs_a_command(rt: Any, ws: Path) -> Any:
    first = tool(rt, "read", path="door.py")
    (ws / "door.py").write_text(CODE + "# more\nx = 2\n")
    return first, daemon(rt).handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})


def pi_beams_back(rt: Any, ws: Path) -> Any:
    d = daemon(rt)
    tool(rt, "read", path="door.py")
    d.handle_beam_save({"label": "one"})
    rt.yoink_brick("door.py", keep_in_ram=False)
    return d.handle_beam_restore({"pattern": "one"})


WAYS: dict[str, Callable[[Any, Path], Any]] = {
    "/mount": lambda rt, ws: rt.handle_slash_command("/mount door.py"),
    "read": lambda rt, ws: tool(rt, "read", path="door.py"),
    "read with hashes": lambda rt, ws: tool(rt, "read", path="door.py", hashline=True),
    "edit elsewhere": lambda rt, ws: tool(rt, "edit", path="door.py", old_text="return x + 1", new_text="return x + 2"),
    "a command changes it": lambda rt, ws: tool(rt, "bash", command="echo 'x = 3' >> door.py"),
    "a command changes a line above": lambda rt, ws: tool(rt, "bash", command="sed -i 's/import os/import os, re/' door.py"),
    "/ast-mount": lambda rt, ws: rt.handle_slash_command("/ast-mount opens_the_door --budget 60000"),
    "whole text from a program": lambda rt, ws: rt.mount_file_text("door.py", CODE),
    "switch": after_a_switch, "switch, a slice": a_slice_after_a_switch,
    "daemon mount": lambda rt, ws: daemon(rt).handle_mount({"paths": ["door.py"]}),
    "Pi reads": lambda rt, ws: daemon(rt).handle_tool_before({"tool_name": "read", "input": {"path": "door.py"}}),
    "Pi edits": pi_edits, "Pi runs a command": pi_runs_a_command, "Pi beams back": pi_beams_back,
}


@pytest.mark.parametrize("way", WAYS)
def test_it_stays_out_whatever_way_the_file_comes(ws: Path, start: Any, way: str) -> None:
    rt = start(ws, oracle_fn=lambda *a, **k: "Yes.")
    res = WAYS[way](rt, ws)
    if way == "/ast-mount":
        name = next(n for n in rt._mounted if n.startswith("door.py"))
        rt._handles["door.py"] = rt._handles[name]
    text = loaded(rt)
    assert "plain_1" in text or way in ("switch, a slice", "/ast-mount") and "opens_the_door" in text
    assert cuts.MARKS.search(text)
    assert "hunter2" in (ws / "door.py").read_text()
    said = json.dumps(rt.engine.requests) + str(res) + rt.build_two_plane_prompt("Well?").t0_prefix_text + rt.build_live_memory_tail("Well?")
    assert "hunter2" not in said and "hunter2" not in "".join(rt._file_sources.values())


def test_a_quiet_repair_waits_until_the_cut_is_followed(ws: Path, start: Any) -> None:
    for i, name in enumerate(("one.py", "two.py", "three.py")):
        (ws / name).write_text("".join(f"mode_{n} = {n}\n" for n in range(40)) + f"only_{i} = 'word {i}'\n")
    rt = start(ws)
    for name in ("one.py", "two.py", "three.py"):
        rt.tools.read(name)
    rt.tools.write("two.py", (ws / "two.py").read_text() + "x = 1\n")
    rt.tools.write("two.py", (ws / "two.py").read_text().replace("only_1", "other_1"))  # three.py holds a line that is gone
    cut_in_the_studio(ws, "one.py", what="only_0 = 'word 0'\n")  # while the chat runs
    sent = len(rt.engine.extracts)
    assert rt.repairs.step() is None and len(rt.engine.extracts) == sent
    rt.follow_cuts()  # as before every question
    while rt.repairs.step() is not None:
        pass
    assert len(rt.engine.extracts) > sent and "only_0" not in str(rt.engine.extracts[sent:]) and "other_1" in str(rt.engine.held[rt._handles["three.py"]][0])


def test_nothing_is_compiled_twice_for_a_cut(ws: Path, start: Any) -> None:
    rt = start(ws)
    d = daemon(rt)
    tool(rt, "read", path="door.py")
    n = len(rt.engine.extracts)
    assert d.handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})["refreshed_paths"] == []
    d.handle_tool_before({"tool_name": "read", "input": {"path": "door.py"}})
    tool(rt, "bash", command="true")
    assert len(rt.engine.extracts) == n


def test_one_line_for_a_file_that_cannot_go_along(ws: Path, serve: Any, capsys: Any) -> None:  # noqa: F811
    engine, url = serve()
    (ws / "picture.png").write_bytes(b"\x89PNG\x00\x00")
    chat(ws, url, "-p", "@door.py What is in it?")
    asked = len(engine.requests)
    assert asked and "What is in it?" in json.dumps(engine.requests)
    capsys.readouterr()
    for words, said in (("@gone.py Why?", "not found"), ("@picture.png", "binary"), ("@../x.py", "x.py"), (f"@{'n' * 5000}", "")):
        end = main(["chat", "--workspace", str(ws), "--backend", url, "--no-canary", "-p", words], stdin=io.StringIO(), stdout=io.StringIO())
        err = capsys.readouterr().err
        assert end == 2 and said in err and len(err.strip().splitlines()) == 1, (words[:20], err[-300:])
    assert len(engine.requests) == asked


@pytest.mark.parametrize("tier", ["kv_native", "text_api"])
def test_a_chat_from_the_terminal(ws: Path, serve: Any, tier: str) -> None:  # noqa: F811
    engine, url = serve()
    chat(ws, url, "--tier", tier, "-p", "@door.py", "Well?")
    engine.script = [[("read", {"path": "door.py"}), ("mem.search", {"query": "opens_the_door key"})], None]
    chat(ws, url, "--tier", tier, "--no-tui", typed="/mount door.py\nWell?\n/quit\n")
    sent = json.dumps(engine.requests)
    assert "EXCISED" in sent and "plain_1" in sent and "hunter2" not in sent


def test_searches(ws: Path, start: Any) -> None:
    rt = start(ws)
    assert "hunter2" not in str(tool(rt, "mem.search", query="hunter2")["hits"])
    assert "door.py" in str(tool(rt, "mem.search", query="opens_the_door")["hits"])
    cut_in_the_studio(ws, "open.py", what="open_word")  # while the chat runs
    assert "open_word" not in str(tool(rt, "mem.search", query="open_word")["hits"])
    (ws / "door.py").write_text(LOST)
    assert "door.py" not in [h["path"] for h in tool(rt, "mem.search", query="row_1")["hits"]] and "door.py" not in rt.ast_index.files


def test_an_edit_keeps_the_text_of_the_person(ws: Path, start: Any) -> None:
    heard: list[Any] = []
    rt = start(ws)
    rt.tools._on_before_edit = lambda *a: heard.append(a)
    assert tool(rt, "edit", path="door.py", old_text="return x + 1", new_text="return x + 2")["ok"]
    assert (ws / "door.py").read_text() == CODE.replace("return x + 1", "return x + 2")
    assert "x + 2" in str(heard) and "hunter2" not in str(heard)  # this goes to the watcher, which is a model too
    before = (ws / "door.py").read_text()
    for args, said in (
        ({"old_text": "note = 'before'", "new_text": "note = 1"}, cuts.NEAR),
        ({"old_text": "key = 'hunter2-very-long'", "new_text": "key = 1"}, "Exact target string not found"),
        ({"old_text": "return", "new_text": "x"}, "Target string matched 402 times"),
        ({"hashline_edits": [{"anchor": f"1:{compute_line_hash('import os')}", "new_text": "import re"}]}, "The person cut something out of this file. Change it with old_text"),
    ):
        res = tool(rt, "edit", path="door.py", **args)
        assert not res["ok"] and res["error"].startswith(said) and "hunter2" not in str(res)
    res = tool(rt, "write", path="door.py", content="x = 1\n")
    assert res["error"] == cuts.WHOLE.format("edit") and (ws / "door.py").read_text() == before
    assert tool(rt, "write", path="new.py", content="x = 1\n")["ok"] and tool(rt, "write", path="open.py", content="x = 1\n")["ok"]


def test_a_copy_and_a_new_name_take_the_cut_along(ws: Path, start: Any) -> None:
    rt = start(ws)
    res = tool(rt, "bash", command="cp door.py copy.py; mv door.py moved.py")
    assert res["created_files"] == ["copy.py", "moved.py"]
    assert "hunter2" not in json.dumps(rt.engine.requests) and len([e for e in rt.engine.extracts if "EXCISED" in e["body_text"]]) == 2


def test_a_cut_that_cannot_be_placed(ws: Path, start: Any, serve: Any, capsys: Any) -> None:  # noqa: F811
    rt = start(ws)
    tool(rt, "read", path="door.py")
    (ws / "lost.py").write_text(LOST)
    res = tool(rt, "bash", command="cat lost.py > door.py")
    assert "door.py is not loaded: " in res["not_loaded"][0] and "Open this folder in KVDeck Studio" in res["not_loaded"][0]
    assert rt._mounted == []
    for name, args in (("read", {}), ("edit", {"old_text": "import json", "new_text": "x"})):
        assert tool(rt, name, path="door.py", **args)["error"] == cuts.WAITS
    assert rt.handle_slash_command("/mount door.py")["error"].startswith("door.py is not loaded: ")
    assert rt.handle_slash_command("/check door.py")["error"].startswith("door.py is not loaded: ")
    assert "door.py is not loaded: " in after_a_switch(rt, ws)["not_loaded"][0]
    assert "door.py is not loaded: " in a_slice(rt)["not_loaded"][0]
    d = daemon(rt)
    assert "is not loaded" in d.handle_mount({"paths": ["door.py"]})["error"] and "is not loaded" in d.handle_check({"target": "door.py"})["error"]
    assert not d.handle_tool_before({"tool_name": "read", "input": {"path": "door.py"}}).get("mounted")
    _, url = serve()
    assert main(["chat", "--workspace", str(ws), "--backend", url, "--no-canary", "-p", "@door.py", "Well?"], stdin=io.StringIO(), stdout=io.StringIO()) == 2
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def a_slice(rt: Any) -> dict:
    node = rt.session_tree.append_node(kind="turn", kv_manifest={"mounted_bricks": ["door.py::first"]})
    return rt.switch_session(node.node_id)


def test_pi_changes_a_file_so_that_its_cut_cannot_be_placed(ws: Path, start: Any) -> None:
    rt = start(ws)
    d = daemon(rt)
    d.handle_tool_before({"tool_name": "read", "input": {"path": "door.py"}})
    (ws / "door.py").write_text(LOST)
    said = d.handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})
    assert "door.py is not loaded: " in said["declarative_notice"] and rt._mounted == []
    assert d.handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})["declarative_notice"] is None  # once


@pytest.mark.parametrize("how", ["damaged", "gone", "elsewhere"])
def test_the_list_of_cuts(ws: Path, home: Path, start: Any, serve: Any, capsys: Any, monkeypatch: Any, how: str) -> None:  # noqa: F811
    folder = home / ".local/state/kvlink"
    files = [f for f in (folder / "cuts").iterdir() if f.suffix in (".json", ".key")]
    if how == "elsewhere":
        folder.rename(home / "moved")
        monkeypatch.setenv("KVLINK_STATE_DIR", str(home / "moved"))
        rt = start(ws)
        assert tool(rt, "read", path="door.py")["ok"] and cuts.MARKS.search(loaded(rt))
        return
    for f in files:
        f.write_text("{}") if how == "damaged" else f.unlink()
    engine, url = serve()
    (ws / "AGENTS.md").write_text("AGENTS_WORD")
    out = typed(ws, url, "/mount open.py")
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "so no file is loaded" in err[0]
    assert "open.py is not loaded: " in out and "open_word" not in str(engine.requests) and "AGENTS_WORD" not in str(engine.requests)


def test_the_list_is_damaged_while_a_chat_runs(ws: Path, home: Path, start: Any, serve: Any) -> None:  # noqa: F811
    lists = [f for f in (home / ".local/state/kvlink/cuts").iterdir() if f.suffix == ".json"]
    good, before = lists[0].read_bytes(), {n: (ws / n).read_bytes() for n in ("door.py", "open.py")}
    engine, url = serve()
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False)
    for name in ("door.py", "open.py"):
        assert tool(rt, "read", path=name)["ok"]
    lists[0].write_text("{}")
    said = [ev["text"] for _ in range(2) for ev in rt.run_turn("Well?") if ev["type"] == "card_full"]
    assert len(said) == 1 and "The list of cuts is damaged" in said[0]  # one sentence, whatever the number of files
    assert rt._mounted == [] and "hunter2" not in str(engine.requests)
    for name, args in (("write", {"content": "x"}), ("edit", {"old_text": "1", "new_text": "2"}), ("edit", {"hashline_edits": [{"anchor": "1:ab", "new_text": ""}]})):
        res = tool(rt, name, path="open.py", **args)
        assert not res["ok"] and "cannot be read now" in res["error"] and "cut something out of this file" not in res["error"]
    assert lists[0].read_text() == "{}" and {n: (ws / n).read_bytes() for n in before} == before  # nothing is written over
    lists[0].write_bytes(good)
    assert tool(rt, "read", path="open.py")["ok"] and tool(rt, "read", path="door.py")["ok"] and "hunter2" not in str(engine.requests)
    rt.close()


def test_files_that_the_program_looks_up_itself(ws: Path, start: Any) -> None:
    def body(word: str) -> str:
        return f"---\nname: {word}\ndescription: about {word}\n---\n" + "".join(f"Line {i} for {word} here.\n" for i in range(20)) + f"SECRET of {word} is long enough.\n" + "The end of it all.\n" * 3
    for name, word in (("AGENTS.md", "agents"), (".kvdeck/skills/one/SKILL.md", "one"), (".kvdeck/prompts/two.md", "two")):
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text(body(word))
        cut_in_the_studio(ws, name, what=f"SECRET of {word} is long enough.")
    rt = start(ws)
    rt.ensure_t0_anchor()
    assert "Line 3 for agents" in rt._t0_text and "SECRET" not in rt._t0_text
    for line in ("/skill:one", "/two"):
        got = rt.handle_slash_command(line)["expanded_prompt"]
        assert "Line 3 for" in got and "SECRET" not in got


def test_the_checks(ws: Path, start: Any, monkeypatch: Any) -> None:
    from kvlink.os_core import red_teamer

    asked: list[str] = []
    real = red_teamer.run_blind_red_team_check

    def check(*a: Any, **k: Any) -> Any:
        asked.append(str((a, k)))
        return real(*a, **k)
    monkeypatch.setattr(red_teamer, "run_blind_red_team_check", check)
    monkeypatch.setattr(kvdeckd, "run_blind_red_team_check", check)
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one"]):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)
    (ws / "door.py").write_text(CODE.replace("note = 'before'", "note = 'changed'"))
    (ws / "open.py").write_text("def open_word(): return 2\n")
    rt = start(ws)
    assert rt.handle_slash_command("/check door.py")["ok"] and "verdict" in daemon(rt).handle_check({"target": "door.py"})
    assert all("EXCISED" in a for a in asked) and len(asked) == 2
    daemon(rt).handle_check({})
    assert "open_word" in asked[2] and "hunter2" not in str(asked)


def test_an_agent_in_a_folder_of_its_own(ws: Path, start: Any) -> None:
    from kvlink.os_core.pi_agent_orchestrator import PiKVOSv3Orchestrator

    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    rt = start(ws)
    orch = PiKVOSv3Orchestrator(ws, initial_sources={n: (ws / n).read_text() for n in ("door.py", "open.py")}, mutable_paths={"open.py"})
    orch.attach_runtime(rt)
    lane = Engine()
    adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
    adapter._post = lane.post  # type: ignore[method-assign]
    steps = [[{"type": "tool_calls", "tool_calls": [
        {"id": "1", "name": "read", "arguments": {"path": "door.py"}}, {"id": "2", "name": "bash", "arguments": {"command": "echo 'x = 1' >> open.py"}},
    ]}, {"type": "done"}],
             [{"type": "content", "delta": "Done."}, {"type": "done"}]]
    adapter.stream_completion = lambda **k: iter(steps.pop(0))  # type: ignore[method-assign]
    assert orch.run_isolated_lane("one", "Well?", adapter=adapter)["edited_paths"] == ["open.py"]
    assert "hunter2" not in json.dumps(lane.requests) and (ws / "door.py").read_text() == CODE


def test_line_ends_of_windows(ws: Path, start: Any) -> None:
    (ws / "win.py").write_bytes(CODE.replace("\n", "\r\n").replace("hunter2", "hunter3").encode())
    cut_in_the_studio(ws, "win.py", what=SECRET.replace("\n", "\r\n").replace("hunter2", "hunter3"))
    rt = start(ws)
    assert tool(rt, "edit", path="win.py", old_text="return x + 1\n", new_text="return x + 2\n")["ok"]
    assert "hunter3" not in json.dumps(rt.engine.requests) and "x + 2" in json.dumps(rt.engine.requests)
    assert (ws / "win.py").read_bytes() == CODE.replace("return x + 1", "return x + 2").replace("\n", "\r\n").replace("hunter2", "hunter3").encode()
    assert "hunter3" not in str(rt.handle_slash_command("/ast-mount first opens_the_door")) + json.dumps(rt.engine.requests)


def test_without_cuts_nothing_else_is_read(tmp_path: Path, start: Any, monkeypatch: Any) -> None:
    ws = tmp_path / "plain"
    ws.mkdir()
    (ws / "a.py").write_bytes(b"x = 1\r\ny = '\xff'\r\n")
    rt = start(ws)
    monkeypatch.setattr(cuts.CutList, "apply", lambda *a: pytest.fail("there is nothing to cut"))
    assert tool(rt, "read", path="a.py")["ok"] and tool(rt, "mem.search", query="x")["ok"]
    assert not (tmp_path / "home/.local/state/kvlink/cuts").exists()


# --- a cut that is made while the chat runs, and a list that cannot be opened ---


def sent_now(rt: Any) -> str:
    return "".join(str(rt.engine.held.get(i)) for i in rt._active_engine_ids())


def whole_project(tmp_path: Path, code: str = CODE) -> Path:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/door.py").write_text(code)
    (tmp_path / "ws/open.py").write_text("def open_word(): return 1\n")
    return tmp_path / "ws"


def ask(rt: Any) -> None:
    with contextlib.suppress(OSError):  # there is no server for the answer
        list(rt.run_turn("Well?"))


def pi_asks(rt: Any) -> None:
    daemon(rt).handle_prepare_turn({"messages": [{"role": "user", "content": "Well?"}]})


def reload(rt: Any) -> None:
    assert tool(rt, "kv.reload", path="door.py")["ok"] and "door.py" in rt._mounted


@pytest.mark.parametrize("what", ["whole", "slice"])
@pytest.mark.parametrize("then", [ask, pi_asks])
def test_the_next_question_does_not_carry_the_passage(tmp_path: Path, start: Any, then: Any, what: str, monkeypatch: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    rt.handle_slash_command("/mount door.py" if what == "whole" else "/ast-mount opens_the_door --budget 60000")
    tool(rt, "read", path="open.py")
    mounted = list(rt._mounted)
    assert "hunter2" in sent_now(rt)
    cut_in_the_studio(ws, "door.py")
    then(rt)
    assert "hunter2" not in sent_now(rt) and "note = 'before'" in sent_now(rt) and rt._mounted == mounted
    monkeypatch.setattr(rt, "mount_file_text", lambda *a, **k: 1 / 0)
    then(rt)  # once is enough


def test_files_that_stand_behind_the_one_with_the_cut(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    tool(rt, "read", path="door.py")
    tool(rt, "read", path="open.py")
    rt.yoink_brick("door.py")
    reload(rt)
    assert rt._mounted == ["open.py", "door.py"]
    cut_in_the_studio(ws, "door.py")
    ask(rt)
    assert "hunter2" not in sent_now(rt)


def test_a_slice_is_taken_from_the_lines_of_the_present_text(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    rt.handle_slash_command("/ast-mount opens_the_door --budget 60000")
    cut_in_the_studio(ws, "door.py", what="    return x + 1\n")
    (ws / "door.py").write_text("# a line\n" * 60 + CODE)
    ask(rt)
    assert "x + 1" not in sent_now(rt) and "return y * 7919" in sent_now(rt)


def test_a_parked_file_comes_back_without_the_passage(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    tool(rt, "read", path="door.py")
    node = rt.bookmark_session("one").node_id
    rt.yoink_brick("door.py")
    rt.bookmark_session("two")
    cut_in_the_studio(ws, "door.py")
    reload(rt)
    assert "hunter2" not in sent_now(rt)
    rt.yoink_brick("door.py")
    assert rt.switch_session(node)["mounted_bricks"] == ["door.py"] and "hunter2" not in sent_now(rt) and "7919" in sent_now(rt)


def test_a_slice_from_before_the_cut_goes_when_the_file_is_read_again(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    rt.handle_slash_command("/ast-mount opens_the_door --budget 60000")
    cut_in_the_studio(ws, "door.py")
    tool(rt, "read", path="door.py")
    assert "hunter2" not in sent_now(rt)


def test_a_loaded_file_whose_cut_got_lost_is_taken_out(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    tool(rt, "read", path="door.py")
    cut_in_the_studio(ws, "door.py")
    (ws / "door.py").write_text(LOST)
    rt.follow_cuts()
    assert rt._mounted == [] and rt._pending_notices == [f"door.py is not loaded any more. {cuts.WAITS}"]


@pytest.mark.parametrize("shut", ["cuts", "."])
def test_a_list_that_cannot_be_opened_does_not_stop_a_project_without_cuts(tmp_path: Path, home: Path, start: Any, shut: str) -> None:
    ws, folder = whole_project(tmp_path), home / ".local/state/kvlink"
    (folder / "cuts").mkdir(parents=True)
    rt = start(ws, state_dir=tmp_path / "state")
    (folder / shut).chmod(0)  # as after a start with sudo
    try:
        for name, args in (("read", {}), ("edit", {"old_text": "z - 300", "new_text": "z - 3"}), ("write", {"content": "x = 1\n"})):
            assert tool(rt, name, path="door.py", **args)["ok"], name
        said = rt.tools.damage()
        assert len(said) == 1 and "cannot be read (PermissionError: " in said[0]
    finally:
        (folder / shut).chmod(0o700)
    assert rt.tools.damage() == []


@pytest.mark.parametrize("known", ["from the saved sets", "from the list, read before"])
def test_a_list_that_cannot_be_opened_stops_a_project_with_cuts(ws: Path, home: Path, tmp_path: Path, start: Any, known: str) -> None:
    folder = home / ".local/state/kvlink"
    rt = start(ws, state_dir=tmp_path / "state")
    if known.startswith("from the list"):
        rt.tools.has_cut("door.py")
        for saved in folder.glob("snapshots_*.json"):
            saved.unlink()
    (folder / "cuts").chmod(0)
    try:
        for _ in range(2):
            assert not tool(rt, "read", path="door.py")["ok"] and "no file is loaded" in rt.tools.damage()[0]
    finally:
        (folder / "cuts").chmod(0o700)


def test_a_check_says_which_files_it_left_out(ws: Path, start: Any) -> None:
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one"]):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)
    (ws / "door.py").write_text(CODE.replace("z - 300", "z - 3"))
    d, line = daemon(start(ws)), "Not in this check, because something is cut out of it: door.py."
    res = d.handle_check({})
    assert not res["ok"] and res["error"] == line
    (ws / "open.py").write_text("def open_word(): return 2\n")
    assert d.handle_check({})["summary"].endswith(line)
    assert line not in str(d.handle_check({"target": "open.py"}))
    (ws / "door.py").write_text(CODE)
    assert line not in d.handle_check({})["summary"]


def test_without_any_cut_no_real_path_is_looked_up(tmp_path: Path, start: Any, monkeypatch: Any) -> None:
    rt = start(whole_project(tmp_path))
    monkeypatch.setattr(Path, "resolve", lambda *a, **k: 1 / 0)
    assert rt.tools.cut_text(rt.workspace_root / "door.py") is None and rt.tools.cut_state("door.py") == 0


# --- the text before all files: names of files, and with /ast-mount lines of them ---


def test_the_text_before_the_files_is_made_anew_after_a_cut(tmp_path: Path, start: Any) -> None:
    """/ast-mount of two files puts lines of both into the text before all files, and that text used to stay."""
    ws = whole_project(tmp_path)
    rt = start(ws)
    rt.handle_slash_command("/ast-mount opens_the_door open_word --budget 60000")
    assert set(rt._mounted) == {"door.py::opens_the_door", "open.py"} and "hunter2" in rt._t0_text
    rt.yoink_brick("open.py")
    node = rt.bookmark_session("one").node_id
    cut_in_the_studio(ws, "door.py")
    ask(rt)
    assert "hunter2" not in rt._t0_text + sent_now(rt) and "7919" in sent_now(rt)
    assert rt.reload_brick("open.py")["ok"] and "hunter2" not in sent_now(rt)  # it was parked, made behind the old text
    assert rt.switch_session(node)["ok"] and "hunter2" not in rt._t0_text + sent_now(rt)


def test_a_cut_elsewhere_leaves_the_text_before_the_files(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    (ws / "other.py").write_text(CODE)
    rt = start(ws)
    tool(rt, "read", path="open.py")
    before = rt._t0_text, list(rt._active_engine_ids())
    cut_in_the_studio(ws, "other.py")
    ask(rt)
    assert (rt._t0_text, rt._active_engine_ids()) == before


def test_a_cut_in_the_instructions_of_the_project(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    (ws / "AGENTS.md").write_text(f"Be kind.\n{SECRET}Be quick.\n")
    rt = start(ws)
    tool(rt, "read", path="open.py")
    assert "hunter2" in sent_now(rt)
    cut_in_the_studio(ws, "AGENTS.md")
    ask(rt)
    assert "hunter2" not in sent_now(rt) and "Be kind." in sent_now(rt) and "open_word" in sent_now(rt)


@pytest.mark.parametrize("then", [ask, pi_asks])
def test_a_slice_after_a_cut_and_a_change_on_disk(tmp_path: Path, start: Any, then: Any) -> None:
    ws = whole_project(tmp_path)
    rt = start(ws)
    rt.handle_slash_command("/ast-mount opens_the_door open_word --budget 60000")
    cut_in_the_studio(ws, "door.py")
    for more in ("# a line\n" * 60, "# a line\n" * 61):
        (ws / "door.py").write_text(more + CODE)
        then(rt)
        assert "hunter2" not in rt._t0_text + sent_now(rt) and "7919" in sent_now(rt)


def test_instructions_with_a_cut_from_before_their_first_use_and_once_is_enough(tmp_path: Path, start: Any, monkeypatch: Any) -> None:
    ws = whole_project(tmp_path)
    (ws / "AGENTS.md").write_text(f"Be kind.\n{SECRET}Be quick.\n")
    rt = start(ws)  # they are read here, and go into a text only with the first question
    cut_in_the_studio(ws, "AGENTS.md")
    tool(rt, "read", path="open.py")
    ask(rt)
    assert "hunter2" not in sent_now(rt) and "Be kind." in sent_now(rt)
    before = rt._t0_text, list(rt._active_engine_ids())
    cut_in_the_studio(ws, "door.py", what="    return x + 1\n")
    ask(rt)
    assert (rt._t0_text, rt._active_engine_ids()) == before
    monkeypatch.setattr(rt, "_renew_slot0", lambda: 1 / 0)
    ask(rt)


def test_a_cut_in_the_description_of_a_skill(tmp_path: Path, start: Any) -> None:
    ws = whole_project(tmp_path)
    (ws / ".agents/skills/good").mkdir(parents=True)
    (ws / ".agents/skills/good/SKILL.md").write_text("---\ndescription: opens with hunter2-very-long\n---\nBODY\n")
    rt = start(ws)
    tool(rt, "read", path="open.py")
    assert "hunter2" in sent_now(rt)
    cut_in_the_studio(ws, ".agents/skills/good/SKILL.md", what="hunter2-very-long")
    ask(rt)
    assert "hunter2" not in sent_now(rt) and "open_word" in sent_now(rt)

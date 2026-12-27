"""Limits of the terminal chat and of the Pi service that lost work without a word. A pretended model, no network, no GPU."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.os_core import cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import OpenAIFallbackAdapter


class Model(OpenAIFallbackAdapter):
    """Answers from a list, the last one again and again, and keeps what it was asked."""

    def __init__(self, replies: list[str], window: int = 1_048_576) -> None:
        super().__init__(base_url="http://unused.invalid", default_model="m", max_model_len=window)
        self.replies, self.asked = list(replies), []

    def health(self) -> dict[str, Any]:
        return {"live": True, "ok": True, "model_id": "m"}

    def stream_completion(self, model_id: str = "", messages: Any = (), checkpoint_id: Any = None, tail_only: bool = False, **_: Any) -> Iterator[dict[str, Any]]:
        sent = self.build_completion_payload(model_id, list(messages), checkpoint_id=checkpoint_id, tail_only=tail_only)["messages"]
        self.asked.append("\n".join(str(m.get("content")) for m in sent))
        yield {"type": "content", "delta": self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]}
        yield {"type": "done", "finish_reason": "stop"}


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


def run(folder: Path, replies: list[str], window: int = 1_048_576, **how: Any) -> tuple[Model, list[dict[str, Any]]]:
    model = Model(replies, window)
    rt = KVOSRuntime(folder, model, offline=True, enable_time_machine=False, state_dir=folder.parent / "state", context_window_tokens=window, **how)
    try:
        return model, list(rt.run_agent_loop("Read all notes, then say the codes"))
    finally:
        rt.close()


@pytest.fixture()
def notes(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(12):
        (ws / f"note{i:02}.txt").write_text(f"The code of note {i} is CODE{i:02}X.\n")
    return ws


READ_ALL = [call("read", path=f"note{i:02}.txt") for i in range(12)]


def test_what_the_first_rounds_found_is_still_there_in_the_last(notes: Path) -> None:
    model, _ = run(notes, [*READ_ALL, "Done."])
    last = model.asked[-1]
    assert "(ROUNDS 1..12)" in last
    assert [i for i in range(12) if f"CODE{i:02}X" not in last] == []


def test_a_small_model_is_told_which_rounds_are_missing(notes: Path) -> None:
    for f in notes.iterdir():
        f.write_text(f.read_text() + "word " * 800)
    model, _ = run(notes, [*READ_ALL, "Done."], window=8_000)
    last = model.asked[-1]
    observed = last.split("### TOOL OBSERVATIONS")[1]
    assert "CODE11X" in observed and "CODE00X" not in observed and len(observed) < 8_000 * 4
    first_kept = int(re.search(r"#### Round (\d+)", observed)[1])
    assert f"[Rounds 1 to {first_kept - 1} are not shown any more" in observed


def test_the_end_of_the_rounds_is_said(notes: Path) -> None:
    model = Model(READ_ALL[:3] + [call("read", path="note03.txt")])
    rt = KVOSRuntime(notes, model, offline=True, enable_time_machine=False, state_dir=notes.parent / "state", max_loop_rounds=4)
    out = io.StringIO()
    try:
        cli.run_one_shot(rt, "Read all notes", stdout=out, stderr=out)
        kept = rt.session_tree.nodes[rt.session_tree.head_id].assistant_text
    finally:
        rt.close()
    assert "Stopped after 4 rounds" in out.getvalue() and "Stopped after 4 rounds" in kept


def test_a_range_that_was_asked_for_comes_whole_where_there_is_room(notes: Path) -> None:
    (notes / "long.py").write_text("".join(f"value_{i} = {i}\n" for i in range(600)))
    ask = [call("read", path="long.py", start_line=1, end_line=600), "Done."]
    model, _ = run(notes, ask)
    assert "value_300 = 300" in model.asked[-1]
    small, _ = run(notes, ask, window=8_000)
    assert "value_300 = 300" not in small.asked[-1] and "chars omitted" in small.asked[-1]


def test_a_short_question_is_sent_as_before(notes: Path) -> None:
    model, _ = run(notes, [READ_ALL[0], "Done."])
    assert "not shown any more" not in model.asked[-1] and "Stopped" not in model.asked[-1]


@pytest.mark.parametrize("files", [200, 1000])
def test_the_list_of_files_says_that_there_are_more(tmp_path: Path, files: int) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(files):
        (ws / f"f{i:04}.py").write_text("")
    model, _ = run(ws, ["Hi."])
    asked = model.asked[0]
    assert "f0199.py" in asked and "f0200.py" not in asked
    assert ("there are more" in asked) == (files > 200)


def test_pi_hears_the_window_of_the_server(tmp_path: Path) -> None:
    from kvlink.os_core.kvdeckd import KVDeckDaemon

    rt = KVOSRuntime(tmp_path, Model(["x"], 32_768), offline=True, enable_time_machine=False)
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    try:
        d._backend_max_model_len = 32_768
        assert d.get_status()["context_window"] == 32_768
        d._backend_max_model_len = None
        assert d.get_status()["context_window"] == 1_048_576
    finally:
        rt.close()


@pytest.mark.parametrize("git", [False, True])
def test_beam_back_brings_back_every_file(tmp_path: Path, git: bool) -> None:
    import subprocess
    from kvlink.os_core.kvdeckd import KVDeckDaemon

    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(260):
        (ws / f"f{i:04}.txt").write_text("old\n")
    (ws / "a_large.txt").write_text("old\n" * 80_000)
    if git:
        for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "x"]):
            subprocess.run(["git", *c], cwd=ws, check=True)
    rt = KVOSRuntime(ws, Model(["x"]), offline=True, enable_time_machine=False, state_dir=tmp_path / "state")
    d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9")
    try:
        d.handle_beam_save({"label": "one"})
        for name in ("f0001.txt", "f0250.txt", "a_large.txt"):
            (ws / name).write_text("new\n")
            d.handle_tool_after({"tool_name": "write", "tool_call_id": name, "input": {"path": name}, "is_error": False, "cwd": str(ws)})
        back = d.handle_beam_restore({"pattern_id": "latest"})
        assert back["ok"]
        still = [n for n in ("f0001.txt", "f0250.txt", "a_large.txt") if (ws / n).read_text() == "new\n"]
        assert still == [] or all(n in json.dumps(back) for n in still), (still, {k: v for k, v in back.items() if k != "status"})
    finally:
        rt.close()

"""Limits of Studio that lost work or told something wrong. A pretended model, no network, no GPU."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel


class Model(OpenAIFallbackAdapter):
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


@pytest.fixture()
def studio(tmp_path: Path):
    ws, made = tmp_path / "ws", []
    ws.mkdir()

    def make(replies: list[str], window: int = 1_048_576) -> StudioKernel:
        k = StudioKernel(workspace_root=ws, adapter=Model(replies, window), state_dir=tmp_path / f"state{len(made)}")
        made.append(k)
        return k

    yield ws, make
    for k in made:
        k.time_machine.close()


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


def test_every_call_of_a_reply_runs(studio) -> None:
    ws, make = studio
    for i in range(12):
        (ws / f"n{i:02}.md").write_text(f"CODE{i:02}X\n")
    k = make(["\n".join(call("read_workspace_file", path=f"n{i:02}.md") for i in range(12)), "Done."])
    events = list(k.stream_chat("Read all twelve notes"))
    ran = [p["arguments"]["path"] for e, p in events if e == "tool_call"]
    assert ran == [f"n{i:02}.md" for i in range(12)]
    assert [i for i in range(12) if f"CODE{i:02}X" not in k.adapter.asked[-1]] == []


def test_a_reply_that_never_stops_calling_is_cut_and_the_model_is_told(studio) -> None:
    ws, make = studio
    k = make(["\n".join(call("read_workspace_file", path=f"n{i:04}.md") for i in range(300)), "Done."])
    ran = [1 for e, _ in k.stream_chat("Go") if e == "tool_call"]
    assert len(ran) == 100 and "200 more tool calls" in k.adapter.asked[-1]


def test_a_comment_is_kept_whole(studio) -> None:
    ws, make = studio
    (ws / "a.md").write_text("one\n")
    k = make(["x"])
    text, quote = "word " * 2_000 + "END", "quoted " * 200 + "END"
    k.add_comment(path="a.md", text=text, quote=quote, actor="human")
    kept = k.list_comments(path="a.md", actor="human")
    row = (kept.get("comments") if isinstance(kept, dict) else kept)[0]
    assert row["text"] == text and row["quote"] == quote


@pytest.mark.parametrize("which", ["helper", "scout"])
def test_a_helper_gets_the_files_it_was_given(studio, which: str) -> None:
    ws, make = studio
    names = [f"m{i}.py" for i in range(9)]
    for i, n in enumerate(names):
        (ws / n).write_text(f"first_{i} = 1\n" + "x = 1  # filler\n" * 2_000 + f"last_{i} = 1\n")
    k = make(["Found."])
    run = lambda k: (k.run_transient_subagent(task="compare", paths=names) if which == "helper" else k.run_blindspot_scout(task="compare", scout_paths=names))
    run(k)
    asked = k.adapter.asked[-1]
    assert [i for i in range(9) if f"first_{i} =" not in asked] == [] and [i for i in range(9) if f"last_{i} =" not in asked] == []
    small = make(["Found."], window=100_000)  # not all of it fits beside the answer
    run(small)
    asked = small.adapter.asked[-1]
    assert [i for i in range(9) if f"first_{i} =" not in asked] == [] and asked.count("[Cut here:") == 9 and len(asked) < 4 * (100_000 - 65_536)


def test_nobody_answered_is_not_no(studio, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, make = studio
    from kvlink.studio.coding_tools import CodingToolbox

    k = make(["x"])
    box = CodingToolbox(k, interactive_approvals=True)
    box.turn_deadline = time.perf_counter() + 1.2
    waited: list[float] = []
    real = k.request_tool_approval_blocking

    def ask(tool: str, args: Any, timeout_s: float = 60.0) -> Any:
        waited.append(timeout_s)
        return real(tool, args, timeout_s=min(timeout_s, 1.0))

    monkeypatch.setattr(k, "request_tool_approval_blocking", ask)
    box.turn_deadline = time.perf_counter() + 900
    res = box.run_command(command="echo hi")
    assert waited == [60.0]  # no time of its own: what the kernel has as its default, which is this one here
    assert res["denied"] and "rejected" not in res["error"] and "Nobody answered" in res["error"]

    def no() -> None:
        while not (open_ := [a for a in k.pending_approvals.values() if a["status"] == "pending"]):
            time.sleep(0.01)
        open_[0]["status"] = "rejected"
        open_[0]["_event"].set()

    t = threading.Thread(target=no)
    t.start()
    res = box.run_command(command="echo hi")
    t.join()
    assert "Human rejected" in res["error"]


def test_the_model_hears_of_every_skill_and_every_file_that_was_taken_out(studio) -> None:
    ws, make = studio
    for i in range(70):
        d = ws / ".agents" / "skills" / f"skill{i:02}"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: skill{i:02}\ndescription: does thing {i}\n---\n")
    for i in range(30):
        (ws / f"t{i:02}.md").write_text(f"text {i}\n")
    k = make(["x"])
    told = k.tool_registry.build_compact_directory()["directory_text"]
    assert [i for i in range(70) if f"skill{i:02}" not in told] == []
    for i in range(30):
        k.evict_brick(k.mount_file(f"t{i:02}.md")["brick"]["id"])
    list(k.stream_chat("Hello"))
    line = next(l for l in k.adapter.asked[-1].splitlines() if l.startswith("TAKEN_OUT"))
    assert "t29.md" in line and ("t00.md" in line or "6 more" in line)


def test_a_large_file_that_nobody_touched_is_not_called_changed(studio) -> None:
    ws, make = studio
    big = "".join(f"line {i}\n" for i in range(40_000))
    (ws / "big.txt").write_text(big)
    k = make(["Hi."])
    k.mount_file("big.txt")
    done = [p for e, p in k.stream_chat("Hello") if e == "done"][-1]
    frame = k.time_machine.get_thread_frames(k.active_thread_id)[-1]["frame_id"]

    def drift() -> dict[str, Any]:
        return next(d for d in _rows(k.inspect_turn_frame(frame)) if d.get("file") == "big.txt")

    assert done["ok"] and drift()["statuses"] == ["unchanged"]
    (ws / "big.txt").write_text(big.replace("line 39999\n", "line 39999 changed\n"))
    row = drift()
    assert "+line 39999 changed" in row["diff_preview"] and "-line 39999" in row["diff_preview"] and "-line 30000" not in row["diff_preview"]


def _rows(x: Any) -> Iterator[dict[str, Any]]:
    if isinstance(x, dict):
        if "statuses" in x:
            yield x
        for v in x.values():
            yield from _rows(v)
    elif isinstance(x, list):
        for v in x:
            yield from _rows(v)

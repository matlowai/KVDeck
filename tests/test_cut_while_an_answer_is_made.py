"""What was read of a file before the person cut something out of it does not go along with the next step of the same answer. The same for a
file that is hidden meanwhile, also for an earlier answer that rests on it. The answer goes on, no tool runs twice, and a cut elsewhere
changes nothing.

CPU only. The real kernel, the real coding run and the real chat, with a pretended model.
"""
from __future__ import annotations

import copy
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

import pytest

from kvlink.studio import fetched, kept_texts, second_try
from kvlink.studio.adapters import AnthropicAdapter, _ReplyMemory
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_ab import CodingABCoordinator
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter

MARK, LINE = "Cobalt_Finch_73", "silver chestnut"
MEMO = f"# Instructions\n{LINE}\n{MARK}\nEnd of note.\n" + "".join(f"The ash number {i} grows by the river.\n" for i in range(20))
OTHER = "# Other\nbirch hill\nmaple\n"


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


class Says:
    """Answers with these steps, one after the other: a text, or calls of tools and texts in front of them. Keeps what it was sent."""

    name, model_id, supports_brick_ids = "scripted_test", "WARMIND-Qwen4-35B-A3B-DUO", False

    def __init__(self, *steps: Any) -> None:
        self.steps, self.sent, self.forgotten = list(steps), [], []

    def health(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {"live": True, "ok": True, "adapter": self.name, "model_id": self.model_id, "models": [self.model_id]}

    def capabilities(self) -> dict[str, Any]:
        return {}

    def vram_map(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {"bricks": [], "pages": [], "pages_used": 0, "total_pages": 1024}

    def extract_brick(self, brick_id: str, body_text: str, **kw: Any) -> dict[str, Any]:
        return {"ok": True, "helios_brick_id": brick_id, "tokens": max(1, len(body_text) // 4), "pages": 1, "extract_ms": 0}

    def mount_bricks(self, brick_ids: Any, **kw: Any) -> dict[str, Any]:
        return {"ok": True, "checkpoint_id": "stub", "brick_ids": brick_ids}

    def evict_brick(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {"ok": True, "evicted": 1}

    def forget_thinking(self, ids: list[str]) -> None:
        self.forgotten.append(list(ids))

    def stream_completion(self, *, messages: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        self.sent.append(copy.deepcopy(messages))
        step = self.steps.pop(0) if self.steps else "Done."
        yield {"type": "content", "delta": step if isinstance(step, str) else "".join(c if isinstance(c, str) else f"<tool_call>{json.dumps(c)}</tool_call>" for c in step)}
        yield {"type": "done", "finish_reason": "stop", "closed_think": True}

    def said(self, at: int = -1) -> str:
        return json.dumps(self.sent[at], ensure_ascii=False)


class WithBricks(FrontAdapter):
    """The same on a server that stores files: what it has joined is part of what it was sent."""

    model_id, health, said, forget_thinking = Says.model_id, Says.health, Says.said, Says.forget_thinking

    def __init__(self, *steps: Any) -> None:
        super().__init__()
        self.steps, self.sent, self.forgotten = list(steps), [], []

    def stream_completion(self, *, messages: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict[str, Any]]:
        joined = [t for h in brick_ids or self.joined for t in self.made.get(h, ())]
        yield from Says.stream_completion(self, messages=[*messages, {"role": "joined", "content": "\n".join(joined)}], **kw)


@pytest.fixture()
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kvlink.studio import adapters

    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": ""})
    ws, made = tmp_path / "ws", []
    ws.mkdir()
    (ws / "memo.md").write_text(MEMO)
    (ws / "other.md").write_text(OTHER)

    def make(*steps: Any, kind: Any = Says) -> StudioKernel:
        made.append(StudioKernel(ws, adapter=kind(*steps), state_dir=tmp_path / "state"))
        return made[-1]

    yield make
    for k in made:
        k.close()


def cut(k: StudioKernel, name: str = "memo.md", text: str = MARK) -> list[str]:
    whole = (k.workspace_root / name).read_text()
    at = whole.index(text)
    res = k.cut_from_editor(name, at, at + len(text), text)
    assert res["ok"], res
    return res["cut_ids"]


def hide(k: StudioKernel, name: str = "memo.md") -> None:
    g = k.guardrails
    k.update_guardrails_policy({**g.get_policy(), "locked_paths": [name]}, headers={"X-Studio-Human-Token": g.human_token}, actor="human")


def works(k: StudioKernel, mode: str, after: dict[int, Callable[[], Any]], question: str = "Look at the memo.", **kw: Any) -> list[tuple[str, dict[str, Any]]]:
    """A coding run. `after`: what the person does after the so many-th result of a tool."""
    n, events = 0, []
    for name, data in k.run_coding_agent_turn(question, context_mode=mode, auto_approve_writes=True, auto_approve_commands=True, **kw):
        events.append((name, data))
        if name == "tool_result":
            n += 1
            after.get(n, lambda: None)()
    assert events[-1][0] == "done" and events[-1][1].get("ok"), events[-1]
    return events


def lines(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [d.get("honest_label") or d.get("text") or "" for n, d in events if n in ("context_relief", "card_full") and d.get("action", "left_out") == "left_out"]


MODES = ["kv_os", "legacy"]


@pytest.mark.parametrize("mode", MODES)
def test_what_was_read_before_the_cut_does_not_go_along(studio: Any, mode: str) -> None:
    k = studio([call("read_file", path="memo.md")], [call("list_files")], "Done.")
    events = works(k, mode, {1: lambda: cut(k)})
    assert MARK in str(k.read_file("memo.md", actor="human")) and len(k.adapter.sent) == 3
    for at in (1, 2):
        assert MARK not in k.adapter.said(at) and LINE not in k.adapter.said(at)
        assert "the person has cut something out of memo.md since. Read it again if you need it.]" in k.adapter.said(at)
    assert [d["tool"] for n, d in events if n == "tool_call"] == ["read_file", "list_files"]
    assert lines(events) == ["You cut something out of memo.md. The model goes on without what it had read there."]  # once


@pytest.mark.parametrize("mode", MODES)
def test_reading_again_gives_the_rest(studio: Any, mode: str) -> None:
    k = studio([call("read_file", path="memo.md")], [call("read_file", path="memo.md")], "Done.")
    works(k, mode, {1: lambda: cut(k)})
    assert MARK not in k.adapter.said() and LINE in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_elsewhere_changes_no_letter(studio: Any, mode: str) -> None:
    steps = ([call("read_file", path="memo.md")], [call("grep_code", pattern="silver")], "Done.")
    plain, k = studio(*copy.deepcopy(steps)), studio(*copy.deepcopy(steps))
    works(plain, mode, {})
    first = [json.loads(plain.adapter.said(i))[-1 if mode == "legacy" else 3] for i in (1, 2)]
    events = works(k, mode, {1: lambda: cut(k, "other.md", "maple")})
    assert [json.loads(k.adapter.said(i))[-1 if mode == "legacy" else 3] for i in (1, 2)] == first and not lines(events)
    assert MARK in k.adapter.said() and k.adapter.forgotten == []


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_that_was_there_before_leaves_nothing_out(studio: Any, mode: str) -> None:
    k = studio([call("read_file", path="memo.md")], [call("edit_file", path="memo.md", old_text="number 15 grows", new_text="number 15 stands")], "Done.")
    cut(k)
    events = works(k, mode, {})
    assert LINE in k.adapter.said() and "number 15 stands" in k.adapter.said() and "cut something out of memo" not in k.adapter.said() and not lines(events)


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_that_is_taken_back(studio: Any, mode: str) -> None:
    k, ids = studio([call("read_file", path="memo.md")], [call("list_files")], "Done."), []
    works(k, mode, {1: lambda: ids.extend(cut(k)), 2: lambda: k.put_cut_back(ids)})
    assert MARK not in k.adapter.said(1) and MARK in k.adapter.said(2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("step, said", [
    (call("edit_file", path="memo.md", old_text=f"{MARK}\nEnd", new_text=f"{MARK}!\nEnd"), "The change was made. What was said of it is left out here"),
    (call("edit_file", path="memo.md", old_text=f"{MARK} and more", new_text="x"), "This call failed. What was said of it is left out here"),
    (call("run_command", command=f"grep -n {MARK} memo.md"), "The command `grep -n … memo.md` ran. What it printed is left out here"),
    (call("grep_code", pattern=MARK), "What was read here is left out"),
])
def test_calls_and_results_of_every_kind(studio: Any, mode: str, step: dict[str, Any], said: str) -> None:
    k = studio([step], [call("list_files")], "Done.")
    works(k, mode, {1: lambda: cut(k, text=MARK)})
    assert MARK in str(step) and MARK not in k.adapter.said(1) and MARK not in k.adapter.said(2) and said in k.adapter.said()
    for m in k.adapter.sent[-1]:
        for c in m.get("tool_calls") or ():
            assert isinstance(json.loads(c["function"]["arguments"]), dict)


def test_what_a_terminal_showed(studio: Any) -> None:
    k = studio([call("terminal", type="cat memo.md", wait=3)], [call("list_files")], "Done.")
    works(k, "kv_os", {2: lambda: cut(k)})
    assert MARK in k.adapter.said(1) and MARK not in k.adapter.said(2) and "The command ran." in k.adapter.said(2)


def test_a_loaded_file_in_the_opening_message(studio: Any) -> None:
    k = studio([call("list_files")], [call("list_files")], "Done.")
    k.mount_file("memo.md")
    events = works(k, "kv_os", {1: lambda: cut(k)})
    assert MARK in k.adapter.said(0) and MARK not in k.adapter.said(1) and MARK not in k.adapter.said(2) and len(lines(events)) == 1


def test_steps_that_were_folded(studio: Any) -> None:
    k = studio([call("run_command", command="cat memo.md; grep Cobalt memo.md")], *([call("read_file", path="other.md")] for _ in range(3)), "Done.")

    def fold() -> None:
        policy = next(iter(k._active_coding_runners.values())).policy
        policy._compact_older_tail_turns(keep_recent_turns=1, force=True)
        assert MARK in policy._folded_step_notes[0]

    works(k, "kv_os", {2: fold, 3: lambda: cut(k)})
    assert MARK in k.adapter.said(2) and "EARLIER COMPLETED STEPS" in k.adapter.said(3)
    assert MARK not in k.adapter.said(3) and "- [What was read and done here is left out: the person has cut something out of memo.md since.]" in k.adapter.said(3)


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_in_the_last_moment_does_not_end_the_run(studio: Any, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    k, real, sends = studio([call("read_file", path="memo.md")], "Done."), StudioKernel.send_to_model, []

    def late(self: StudioKernel, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        sends.append(1)
        if len(sends) == 2:
            cut(self)
        return real(self, *a, **kw)

    monkeypatch.setattr(StudioKernel, "send_to_model", late)
    events = works(k, mode, {})
    assert len(sends) == 3 and len(k.adapter.sent) == 2 and MARK not in k.adapter.said() and len(lines(events)) == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("when", ["after a tool", "in the last moment"])
def test_an_earlier_answer_whose_file_is_hidden_while_the_agent_works(studio: Any, monkeypatch: pytest.MonkeyPatch, mode: str, when: str) -> None:
    k = studio([call("read_file", path="memo.md")], f"It says {MARK}.")
    works(k, mode, {})
    k.adapter.steps, k.adapter.sent = [[call("list_files", pattern="other*")], "Done."], []
    real, sends = StudioKernel.send_to_model, []

    def late(self: StudioKernel, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        sends.append(1)
        if len(sends) == 2:
            hide(self)
        return real(self, *a, **kw)

    if when == "in the last moment":
        monkeypatch.setattr(StudioKernel, "send_to_model", late)
    works(k, mode, {1: lambda: hide(k)} if when == "after a tool" else {}, "And now?")
    assert MARK in k.adapter.said(0) and MARK not in k.adapter.said(1) and "Look at the memo." in k.adapter.said(1)
    assert "it was given with a file that is hidden from models now" in k.adapter.said(1) and len(k.adapter.sent) == 2


def test_the_person_hears_that_an_earlier_answer_is_left_out(studio: Any) -> None:
    k = studio([call("read_file", path="memo.md")], f"It says {MARK}.")
    works(k, "kv_os", {})
    hide(k)
    first, second = works(k, "kv_os", {}, "And now?"), works(k, "kv_os", {}, "And then?")
    assert MARK not in k.adapter.said() and lines(first) == ["An earlier answer is left out for the model: a file that stood behind is hidden from models now."]
    assert not lines(second)


HIDDEN = "memo.md is hidden from models now. The model goes on without what it had read there."


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("when", ["after a tool", "in the last moment", "while it waits for its turn"])
def test_a_file_that_the_run_itself_has_read_is_hidden(studio: Any, monkeypatch: pytest.MonkeyPatch, mode: str, when: str) -> None:
    """The run goes on without the file and without what the model wrote with it. What it does after that stays in front of it."""
    k = studio(
        [call("read_file", path="other.md")], [call("read_file", path="memo.md")],
        [f"The code is {MARK}. ", call("write_file", path="config.py", content=f"CODE = '{MARK}'\n"), call("run_command", command=f"echo {MARK}"), call("grep_code", pattern="birch")],
        [call("run_command", command="echo still here"), call("write_file", path="new.py", content="A = 1\n")], [call("list_files")], "Done.")
    real, sends = StudioKernel.send_to_model, []

    def late(self: StudioKernel, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        sends.append(1)
        if len(sends) == 4:
            hide(self)
        return real(self, *a, **kw)

    def waits(self: StudioKernel, name: str, data: dict[str, Any], **kw: Any) -> Any:  # what is said after the request was put together and before it leaves
        if name == "timeline_span_start" and "<think> R4" in data["label"]:
            hide(self)
        return emit(self, name, data, **kw)

    emit = StudioKernel.emit
    if when == "in the last moment":
        monkeypatch.setattr(StudioKernel, "send_to_model", late)
    elif when == "while it waits for its turn":
        monkeypatch.setattr(StudioKernel, "emit", waits)
    events = works(k, mode, {5: lambda: hide(k)} if when == "after a tool" else {})
    assert MARK in k.adapter.said(2) and len(k.adapter.sent) == 6
    for at in (3, 4, 5):
        said = k.adapter.said(at)
        assert MARK not in said and LINE not in said and "a file behind it is hidden from models now" in said and "birch hill" in said
        assert "The change was made" in said and '"path": "config.py"' in said.replace('\\"', '"') or mode == "legacy"
    for at in (4, 5):
        assert "echo still here" in k.adapter.said(at) and "A = 1" in k.adapter.said(at)
    assert lines(events) == [HIDDEN]  # once
    k.adapter.sent.clear()
    works(k, mode, {}, "And now?")
    assert "it was given with a file that is hidden from models now" in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_a_file_that_was_hidden_before_leaves_nothing_out(studio: Any, mode: str) -> None:
    """The model hears that it was refused, also with the next step."""
    k = studio([call("read_file", path="memo.md"), call("run_command", command="cat memo.md; echo so far")], [call("list_files")], "Done.")
    hide(k)
    events = works(k, mode, {})
    assert "left out here: a file" not in k.adapter.said() and "left_out" not in k.adapter.said() and not lines(events) and "so far" in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_an_answer_in_the_middle_of_a_run(studio: Any, mode: str) -> None:
    """The person writes while the model gives its answer, so the run goes on behind it."""
    k = studio([call("read_file", path="memo.md")], f"It says {MARK}.", [call("list_files")], "Done.")
    events, wrote = [], []
    for name, data in k.run_coding_agent_turn("Look", context_mode=mode, auto_approve_writes=True):
        events.append((name, data))
        if name == "token" and not wrote:
            wrote.append(k.write_to_coding_agent(k.active_thread_id, "And the other files?"))
        if name == "tool_result" and wrote:
            hide(k)
    assert MARK in k.adapter.said(2) and len(k.adapter.sent) == 4 and MARK not in k.adapter.said() and "What you wrote here is left out" in k.adapter.said()


def test_a_loaded_file_is_hidden(studio: Any) -> None:
    k = studio([call("write_file", path="config.py", content=f"CODE = '{MARK}'\n")], [call("list_files")], "Done.")
    k.mount_file("memo.md")
    events = works(k, "kv_os", {1: lambda: hide(k)})
    assert MARK in k.adapter.said(0) and MARK not in k.adapter.said(1) and "config.py" in k.adapter.said(1) and lines(events) == [HIDDEN]
    assert len(k.adapter.forgotten[0]) == 1  # what it thought in front of the file


@pytest.mark.parametrize("noted", [True, False])
def test_both_sides_of_a_comparison(studio: Any, noted: bool) -> None:
    """`noted`: answers from before their files were noted name them only in what their tools did."""
    k = studio()
    ab = CodingABCoordinator(k)
    for lane in ("left", "right"):
        k.adapter.steps, k.adapter.sent = [[call("read_file", path="memo.md")], f"It says {MARK}."], []
        assert list(ab.run_ab_turn("Look at the memo.", target=lane, execution_mode="sequential"))[-1][0] == "ab_done"
    asked = {lane: ab._get_kernel_for_dir(Path(ab._session[d])) for lane, d in (("left", "dir_a"), ("right", "dir_b"))}
    for t in ab._session["turns"] if not noted else ():
        (t["left"] or t["right"]).pop("behind")
    for lane, kernel in asked.items():
        prior, behind, _ = ab._prior_turns_for_lane(lane, kernel)
        assert MARK in str(prior) and behind == {"memo.md"}
        hide(kernel)
        prior, behind, _ = ab._prior_turns_for_lane(lane, kernel)
        assert MARK not in str([t["assistant"] for t in prior]) and prior[0]["user"] == "Look at the memo." and not behind


# --- The chat ---------------------------------------------------------------------------------------


def chat(k: StudioKernel, after: dict[int, Callable[[], Any]], **kw: Any) -> list[tuple[str, dict[str, Any]]]:
    n, events = 0, []
    for name, data in k.stream_chat("What does the memo say?", **kw):
        events.append((name, data))
        if name == "tool_result":
            n += 1
            after.get(n, lambda: None)()
    return events


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("step", [call("read_workspace_file", path="memo.md"), call("grep_code", pattern="Cobalt"), call("grep_code", pattern="chestnut")])
def test_the_chat_between_two_steps(studio: Any, mode: str, step: dict[str, Any]) -> None:
    k = studio([step], [call("read_workspace_file", path="other.md")], "Done.", kind=WithBricks if mode == "kv_os" else Says)
    events = chat(k, {1: lambda: cut(k, text=f"{LINE}\n{MARK}")}, context_mode=mode)
    assert len(k.adapter.sent) == 3 and "birch hill" in k.adapter.said()
    assert MARK not in k.adapter.said(1) and MARK not in k.adapter.said(2)
    if mode == "kv_os" and step["name"] == "read_workspace_file":  # it was loaded, and there it stands with its gap
        assert "since" not in k.adapter.said() and "End of note." in k.adapter.said() and "memo.md is loaded" in k.adapter.said() and not lines(events)
    else:
        assert "cut something out of memo.md since" in k.adapter.said()
        assert lines(events) == ["You cut something out of memo.md. The model goes on without what it had read there."]


@pytest.mark.parametrize("mode", MODES)
def test_the_chat_says_what_was_searched_for(studio: Any, mode: str) -> None:
    k = studio([call("grep_code", pattern="silver")], "Done.", kind=WithBricks if mode == "kv_os" else Says)
    chat(k, {1: lambda: cut(k)}, context_mode=mode)
    assert "[What the search for `silver` found is left out here: the person has cut something out of memo.md since. Search again if you need it.]" in k.adapter.said()


def test_a_result_that_is_kept_as_a_piece_of_the_chat(studio: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetched, "load", lambda *a, **kw: None)  # there is no room to load it
    k = studio([call("read_workspace_file", path="memo.md")], "Done.", "Done.", kind=WithBricks)
    chat(k, {}, context_mode="kv_os")
    assert MARK in str([b.get("content") for b in k.active_bricks if b.get("tier") == "T3"])
    tid = k.active_thread_id

    def pieces() -> str:
        with k._chat_scope(tid, False):
            return str([b.get("content") for b in k.filter_bricks_for_view(k.active_bricks, k.model_view(tid))])

    assert MARK in pieces()
    ids = cut(k)
    assert MARK not in pieces()
    k.put_cut_back(ids)
    assert MARK in pieces()
    cut(k)
    chat(k, {}, context_mode="kv_os", thread_id=tid)
    assert MARK not in k.adapter.said()


class CutsWhile(Says):
    """The person cuts while the model writes its second answer."""

    do: Any = None

    def stream_completion(self, *, messages: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        for i, event in enumerate(super().stream_completion(messages=messages, **kw)):
            yield event
            if i == 0 and len(self.sent) == 2:
                self.do()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("step", [
    call("edit_file", path="memo.md", old_text=f"{MARK}\nEnd", new_text=f"{MARK}!\nEnd"), call("grep_code", pattern=f"{MARK}|silver"),
    call("run_command", command=f"grep -c {MARK} memo.md"),
])
def test_a_cut_while_the_model_writes_its_call(studio: Any, mode: str, step: dict[str, Any]) -> None:
    k = studio([call("read_file", path="memo.md")], [step], [call("list_files")], "Done.", kind=CutsWhile)
    k.adapter.do = lambda: cut(k)
    works(k, mode, {})
    assert MARK in k.adapter.said(1) and MARK not in k.adapter.said(2) and MARK not in k.adapter.said(3)


def test_a_cut_while_the_chat_writes_its_call(studio: Any) -> None:
    k = studio([call("read_workspace_file", path="memo.md")], [call("grep_code", pattern=f"{MARK}|silver")], "Done.", kind=CutsWhile)
    k.adapter.do = lambda: cut(k)
    chat(k, {}, context_mode="legacy")
    assert MARK in k.adapter.said(1) and MARK not in k.adapter.said(2)


@pytest.mark.parametrize("mode", MODES)
def test_a_file_read_after_the_cut_stays_although_its_call_was_written_before(studio: Any, mode: str) -> None:
    k = studio([call("list_files")], [call("read_file", path="memo.md")], [call("list_files")], "Done.", kind=CutsWhile)
    k.adapter.do = lambda: cut(k)
    works(k, mode, {})
    assert LINE in k.adapter.said() and MARK not in k.adapter.said()


# --- What was printed -------------------------------------------------------------------------------

DOORS = "# Doors of the house\nPIN: 4711\nThe garden is behind it.\n"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", [
    "grep PIN memo.md", "awk 'NR==2' memo.md", "python3 -c \"print(open('memo.md').read()[21:30])\"", "grep -rn PIN .", "grep -r PIN *", "git diff", "sed -n 2p < memo.md",
    "cd docs && grep -rn PIN .", "cat memo.md | head -2 | tail -1",
])
def test_a_short_line_that_a_command_printed(studio: Any, mode: str, command: str) -> None:
    k = studio([call("run_command", command=command)], [call("list_files")], "Done.")
    root, name = k.workspace_root, "docs/memo.md" if "docs" in command else "memo.md"
    (root / "docs").mkdir()
    (root / name).write_text("# Doors of the house\nThe garden is behind it.\n")
    if command == "git diff":
        for args in (["init", "-q"], ["add", "."]):
            subprocess.run(["git", "-c", "init.defaultBranch=main", *args], cwd=root, check=True)
    (root / name).write_text(DOORS)
    works(k, mode, {1: lambda: cut(k, name, "PIN: 4711")})
    assert "4711" not in k.adapter.said(1) and "4711" not in k.adapter.said(2)
    assert "What it printed is left out here" in k.adapter.said()


def test_the_output_of_a_command_about_other_files_stays(studio: Any) -> None:
    k = studio([call("run_command", command="ls; cat other.md")], [call("list_files")], "Done.")
    events = works(k, "kv_os", {1: lambda: cut(k)})
    assert "birch hill" in k.adapter.said() and "left out here" not in k.adapter.said() and not lines(events)


@pytest.mark.parametrize("command, passage, told", [
    ("grep -n silver memo.md", MARK, "grep -n silver memo.md"),
    (f"grep -n {MARK} memo.md", MARK, "grep -n … memo.md"),
    ("grep -n Cobalt memo.md", MARK, "grep -n … memo.md"),
    ("grep -n 'Finch_7' memo.md | head -3", MARK, "grep -n … memo.md …"),
    ("cat memo.md\necho done", MARK, "cat memo.md …"),
    ("python3 - <<'E'\nprint('silver chestnut')\nE", LINE, "python3 - …"),
    ("chestnut", LINE, ""),
    ("echo a\nby memo.md", "by", "echo …"),
])
def test_what_is_said_of_a_command(studio: Any, command: str, passage: str, told: str) -> None:
    k = studio()
    source = kept_texts.Source(frozenset({"memo.md"}), kept_texts.known(k))
    text = kept_texts.Kept("out", [source], "ran", what=kept_texts.what_ran("run_command", {"command": command}))
    arguments = kept_texts.Kept(json.dumps({"command": command}), [source], "called", what=text.what)
    cut(k, text=passage)
    now = kept_texts.Now(k)
    assert now(text) == f"[The command {f'`{told}` ' if told else ''}ran. What it printed is left out here: the person has cut something out of memo.md since.]"
    clean = told.split(" …")[0] == command.partition("\n")[0]
    assert (now(arguments) == arguments) == clean and (clean or json.loads(now(arguments)).keys() == {"left_out"})


@pytest.mark.parametrize("looked_before", [True, False])
def test_what_was_cut_out_is_changed_after_that(studio: Any, looked_before: bool) -> None:
    """The passage of then is compared, or else nothing is said of the command."""
    k = studio()
    text = kept_texts.Kept("out", [kept_texts.Source(frozenset({"memo.md"}), kept_texts.known(k))], "ran", what=(f"grep -n {MARK} memo.md",))
    cut(k)
    if looked_before:
        kept_texts.Now(k)(text)
    (k.workspace_root / "memo.md").write_text(MEMO.replace(MARK, "Another_Bird_12"))
    said = kept_texts.Now(k)(text)
    assert MARK not in said and ("`grep -n … memo.md`" in said) == looked_before


# --- A cut that is not new ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", ["mv memo.md later.md", "cp memo.md later.md"])
def test_an_older_cut_goes_along_to_another_name(studio: Any, mode: str, command: str) -> None:
    k = studio([call("read_file", path="memo.md")], [call("run_command", command=command)], [call("read_file", path="later.md")], [call("list_files")], "Done.")
    k.list_files(actor="human")
    cut(k)
    events = works(k, mode, {})
    assert not lines(events) and "cut something out" not in k.adapter.said() and k.adapter.said().count(LINE) == 2 and MARK not in k.adapter.said()
    assert "later.md" in k._cuts.ids().values()


class Room(Says):
    """Says how much it takes. Then a file that was read whole is not given a second time."""

    def health(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {**super().health(), "max_model_len": 262_144}


LONG = MEMO + "".join(f"More of it, line {i} of the long memo.\n" for i in range(800))


def test_reading_it_again_after_the_cut_was_made_anew(studio: Any) -> None:
    k = studio([call("read_file", path="memo.md")], *([call("read_file", path="memo.md")] for _ in range(3)), "Done.", kind=Room)
    (k.workspace_root / "memo.md").write_text(LONG)
    ids = cut(k)
    works(k, "kv_os", {1: lambda: (k.put_cut_back(ids), cut(k))})
    assert LINE in k.adapter.said(1) or "Read it again if you need it" in k.adapter.said(1)
    assert "line 799 of the long memo" in k.adapter.said(2) and "YOU HAVE READ THIS FILE WHOLE ABOVE" in k.adapter.said(3)


def test_reading_it_again_after_it_was_hidden_and_shown(studio: Any) -> None:
    k = studio([call("read_file", path="memo.md")], *([call("list_files")] for _ in range(2)), [call("read_file", path="memo.md")], "Done.", kind=Room)
    (k.workspace_root / "memo.md").write_text(LONG)
    before = k.guardrails.get_policy()
    show = lambda: k.update_guardrails_policy(before, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")  # noqa: E731
    works(k, "kv_os", {1: lambda: hide(k), 2: show})
    assert LINE not in k.adapter.said(1) and LINE in k.adapter.said(2) and "YOU HAVE READ THIS FILE WHOLE ABOVE" in k.adapter.said()


# --- Folded steps, notes and the second try -----------------------------------------------------------


def policy_of(k: StudioKernel) -> Any:
    return next(iter(k._active_coding_runners.values())).policy


def test_the_task_stays_when_the_history_was_folded(studio: Any) -> None:
    """The older layout keeps the first line of each message in one summary, the task too."""
    k = studio([call("read_file", path="other.md")], [call("run_command", command="cat memo.md | grep Cobalt")], *([call("list_files")] for _ in range(4)), "Done.")
    works(k, "legacy", {4: lambda: policy_of(k).relieve(), 5: lambda: cut(k)}, question="Repair the bridge in other.md.")
    assert "COMPACTED HISTORY" in k.adapter.said(4) and "Cobalt" in k.adapter.said(4)
    assert "Cobalt" not in k.adapter.said(5) and "What was read and done here is left out" in k.adapter.said(5) and "Repair the bridge" in k.adapter.said(5)


def test_folded_steps_name_the_files_that_were_changed(studio: Any) -> None:
    k = studio([call("write_file", path="new.py", content="A = 1\n" * 200), call("run_command", command="cat memo.md")], *([call("list_files")] for _ in range(3)), "Done.")
    works(k, "kv_os", {3: lambda: policy_of(k)._compact_older_tail_turns(keep_recent_turns=1, force=True), 4: lambda: cut(k)})
    assert "- [You changed new.py. What else was read and done here is left out: the person has cut something out of memo.md since.]" in k.adapter.said()


def test_what_stands_in_a_first_message_of_steps(studio: Any) -> None:
    """Without numbers of calls the steps, the last outputs and the notices of changed files stand in the first message."""
    k = studio()
    runner = CodingAgentRunner(k, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
    policy, box = runner.policy, runner.toolbox
    policy.start_request("Look")
    box.execute("read_file", {"path": "memo.md"})
    did = call("run_command", command=f"sed -i 's/{MARK}/{MARK}_b/' memo.md; cat memo.md")
    policy.record_tool_outcome(did, box.execute(did["name"], did["arguments"]), sources=box.last_sources)
    assert MARK in str(policy.round_trace) and MARK in str(policy.command_t3_outputs) and "memo.md" in policy.mutation_notices
    read = call("grep_code", pattern="silver|Cobalt")
    policy.record_tool_outcome(read, box.execute(read["name"], read["arguments"]), sources=box.last_sources)
    said = lambda: json.dumps(policy.compose().messages, ensure_ascii=False)  # noqa: E731
    parts = ("[file_changed memo.md", "### LATEST COMMAND OUTPUTS", "### RECENT STEPS")
    assert all(p in said() for p in parts) and said().count(MARK) >= 3
    cut(k, text=f"{MARK}_b")
    assert MARK not in said() and all(p in said() for p in parts[1:]) and "The change was made" in said()


@pytest.mark.parametrize("mode", MODES)
def test_what_the_first_try_did(studio: Any, mode: str) -> None:
    k = studio([call("read_file", path="memo.md")], "Done.", [call("list_files")], "Done.")
    runner = CodingAgentRunner(k, mode=mode, auto_approve_writes=True, auto_approve_commands=True)
    list(runner.run("Look"))
    test = SimpleNamespace(command="python3 -m pytest", output=f"assert '{MARK}'", result=SimpleNamespace(failed=1))
    edit = call("edit_file", path="memo.md", old_text=MARK, new_text="x")

    seen: list[str] = []
    for name, _ in runner._run("Look", after_start=lambda: second_try.show_first_try(runner, [edit], test)):
        if name == "tool_result":
            seen.append(k.adapter.said())
            cut(k)
    assert MARK in seen[0] and "list_files" in k.adapter.said() and MARK not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("how", ["cut", "hidden"])
def test_what_the_project_says_to_agents(studio: Any, mode: str, how: str) -> None:
    """`AGENTS.md` stands in the system text of a whole question."""
    k = studio([call("list_files")], [call("list_files")], "Done.")
    (k.workspace_root / "AGENTS.md").write_text(MEMO)
    made = []

    def notes() -> str:
        cuts = kept_texts.known(k)
        try:
            text, files = k.read_for_model("AGENTS.md")[0], frozenset({"AGENTS.md"})
        except (FileNotFoundError, AccessDeniedByGuardrail):
            text, files = "", frozenset()
        made.append(1)
        return kept_texts.Kept(f"The project says:\n{text}", [kept_texts.Source(files, cuts), kept_texts.Source(files, None)])

    events = works(k, mode, {1: lambda: cut(k, "AGENTS.md") if how == "cut" else hide(k, "AGENTS.md")}, project_notes=notes)
    assert MARK in k.adapter.said(0) and MARK not in k.adapter.said(1) and MARK not in k.adapter.said(2) and "The project says:" in k.adapter.said(2)
    assert (LINE in k.adapter.said(2)) == (how == "cut") and len(made) == 2 and len(lines(events)) == 1


@pytest.mark.parametrize("loaded", [True, False])
def test_thinking_is_forgotten_when_a_file_is_hidden(studio: Any, loaded: bool) -> None:
    """Also when only an earlier answer rests on it."""
    k = studio([call("read_file", path="memo.md")], f"It says {MARK}.")
    works(k, "kv_os", {})
    for b in [b for b in k.active_bricks if b.get("file") == "memo.md" and not loaded]:
        assert k.evict_brick(b["id"], actor="human")["ok"]
    k.adapter.steps, k.adapter.sent = [[call("list_files")], [call("list_files")], "Done."], []
    works(k, "kv_os", {1: lambda: hide(k)}, "And now?")
    ids = [c["id"] for m in k.adapter.sent[1] for c in m.get("tool_calls") or ()]
    assert MARK in k.adapter.said(0) and MARK not in k.adapter.said(1) and k.adapter.forgotten == [ids]


def test_the_view_is_taken_anew_with_the_request(studio: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Else, with a reading position that moves in this moment, it would be put together again until the time is over."""
    k, real, sends = studio([call("read_file", path="other.md")], "Done."), StudioKernel.send_to_model, []
    k.mount_file("memo.md")

    def late(self: StudioKernel, adapter: Any, view: Any, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        sends.append(view)
        if len(sends) == 2:
            hide(self)
        assert len(sends) < 5
        return real(self, adapter, view, *a, **kw)

    monkeypatch.setattr(StudioKernel, "send_to_model", late)
    works(k, "kv_os", {})
    assert len(sends) == 3 and sends[1] is not sends[2]


@pytest.mark.parametrize("mode", MODES)
def test_the_chat_without_a_cut_there(studio: Any, mode: str) -> None:
    steps = ([call("read_workspace_file", path="memo.md")], [call("read_workspace_file", path="other.md")], "Done.")
    plain, k = studio(*copy.deepcopy(steps)), studio(*copy.deepcopy(steps))
    chat(plain, {}, context_mode=mode, ephemeral=True)
    events = chat(k, {2: lambda: cut(k, "other.md", "maple")}, context_mode=mode, ephemeral=True)
    assert k.adapter.sent[:2] == plain.adapter.sent[:2] and MARK in k.adapter.said() and "maple" not in k.adapter.said() and len(lines(events)) == 1


# --- The parts --------------------------------------------------------------------------------------


def test_the_first_results_leave_when_there_is_no_room(studio: Any) -> None:
    k, t = studio(), kept_texts.Transcript()
    old = kept_texts.Source(frozenset({"memo.md"}), kept_texts.known(k))
    for text in ("one " * 10, "two " * 10, MARK * 3):
        t += kept_texts.Kept(text, [old])
    t.leave_out_first(50, "[less]\n")
    assert t.now(kept_texts.Now(k)) == "[less]\n" + ("two " * 10)[10:] + MARK * 3
    cut(k)
    assert MARK not in t.now(kept_texts.Now(k)) and t.now(kept_texts.Now(k)).startswith("[less]\n[What was read here")


def test_a_renamed_file(studio: Any) -> None:
    k = studio([call("read_file", path="memo.md")], [call("run_command", command="mv memo.md later.md")], [call("read_file", path="later.md")], [call("list_files")], "Done.")
    k.mount_file("memo.md")
    k.list_files(actor="human")
    works(k, "kv_os", {2: lambda: k.list_files(actor="human"), 3: lambda: cut(k, "later.md")})  # the page follows the new name
    assert MARK in k.adapter.said(2) and MARK not in k.adapter.said(4)


def test_thinking_is_forgotten_once_and_only_from_there_on(studio: Any) -> None:
    k = studio([call("read_file", path="other.md")], [call("read_file", path="memo.md")], [call("list_files")], [call("list_files")], [call("list_files")], "Done.")
    works(k, "kv_os", {3: lambda: cut(k)})
    ids = [c["id"] for m in k.adapter.sent[-1] for c in m.get("tool_calls") or ()]
    assert len(ids) == 5 and k.adapter.forgotten == [ids[2:3]]  # the third step was thought of with the memo in front, the fourth without


def test_the_service_gets_no_thinking_from_before_the_cut() -> None:
    a = AnthropicAdapter.__new__(AnthropicAdapter)
    a._memory = _ReplyMemory()
    made = [{"id": f"toolu_{i}", "given_id": f"toolu_{i}", "name": "read_file", "arguments": {}} for i in range(2)]
    for c in made:
        a._memory.keep("claude-haiku-4-5", [c], {"blocks": [{"type": "thinking", "thinking": MARK, "signature": "s"}]})
    a._memory.forget(["toolu_1"])
    assert len(a._memory) == 1 and a._memory._chars > 0 and callable(AnthropicAdapter(api_key="x").forget_thinking)


def test_it_costs_nothing_without_a_cut(studio: Any) -> None:
    k = studio()
    source = kept_texts.Source(frozenset({"memo.md"}), kept_texts.known(k))
    talk = [{"role": "tool", "content": kept_texts.Kept("x" * 2000, [source])} for _ in range(2000)]
    began = time.perf_counter()
    assert kept_texts.Now(k).messages(talk) == talk and time.perf_counter() - began < 0.2
    cut(k)
    began = time.perf_counter()
    assert "x" * 9 not in str(kept_texts.Now(k).messages(talk)) and time.perf_counter() - began < 0.5

"""What was hidden after an answer comes to no model by way of a renamed file, a search, a turn that was put away, or a swarm; a Forget that is finished
later leaves what was written since. Pretended servers. No network, no key, no GPU."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import old_answers
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel, files_read_by
from kvlink.studio.pilot_actions import Party
from kvlink.studio.pilots import Pilots
from kvlink.studio.pilot_work import No
from test_stop_answer import Model

CODE = "MARZIPAN"


@pytest.fixture()
def near() -> Any:
    m = Model()
    yield m
    m.http.shutdown()
    m.http.server_close()


@pytest.fixture()
def k(tmp_path: Path, near: Model, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/diary.md").write_text(f"The code is {CODE}.\n")
    kernel = StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url=near.url, api_key="k"), state_dir=tmp_path / "state")
    kernel.pilots = Pilots(kernel)
    yield kernel
    kernel.pilots.close()
    kernel.close()


def says(m: Model, *texts: str) -> None:
    m.scripts = [[("text", t), ("end",)] for t in texts]


def ask(k: StudioKernel, text: str, mode: str = "kv_os") -> dict[str, Any]:
    for _ in k.stream_chat(text, thread_id=k.active_thread_id, context_mode=mode, enable_tools=False):
        pass
    return k.threads[k.active_thread_id]["turns"][-1]


def hide(k: StudioKernel, pattern: str) -> None:
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": pattern, "mode": "deny"}]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def rename_and_hide(k: StudioKernel) -> None:
    k.evict_brick("diary.md", actor="human")
    (k.workspace_root / "attic").mkdir()
    (k.workspace_root / "diary.md").rename(k.workspace_root / "attic/old.md")
    k.list_files(actor="human")
    hide(k, "attic/**")


def test_an_agent_from_outside_after_a_rename(k: StudioKernel, near: Model) -> None:
    says(near, f"It is {CODE}.", "I do not know.")
    k.mount_file("diary.md")
    who = k.pilots.rights.who_is("agent", "key")
    k.pilots._name_here(who, "Codex")
    agent = Party("Codex", "pilot", who, None, "asks")
    text, data = k.pilots.do(agent, "ask", {"question": "What is the code?"})
    assert CODE in text and k.pilots._goes_along(who)["asked"] == [data["id"]]
    rename_and_hide(k)
    with pytest.raises(No, match="hidden from models since"):
        k.pilots.do(agent, "result", {"id": data["id"]})
    assert k.pilots._goes_along(who)["asked"] == []
    near.asked.clear()
    k.pilots.do(agent, "ask", {"question": "And again?"})
    assert near.asked and CODE not in json.dumps(near.asked)


def test_what_a_tool_brought_in_after_a_rename(k: StudioKernel) -> None:
    k.mount_file("diary.md")
    k.active_bricks.append({"id": "t3_one", "entity_id": "t3_one", "title": "Tool result", "file": None, "from_files": ["diary.md"], "tier": "T3", "kind": "tool_output",
                            "residency": "TEXT_ONLY", "rev": 1, "tokens": 32, "content": f"The code is {CODE}.\n", "meta": {}})

    def seen() -> bool:
        return any(b["id"] == "t3_one" for b in k.filter_bricks_for_view(k.active_bricks, k.model_view(k.active_thread_id)))

    assert seen()
    rename_and_hide(k)
    assert not seen()


def test_what_the_coding_agent_found_with_a_search(k: StudioKernel, near: Model) -> None:
    near.scripts = [[("call", "mem_search", {"query": CODE}), ("end",)], [("text", f"It is {CODE}."), ("end",)], [("text", "Yes."), ("end",)]]
    k.list_files(actor="human")
    for _ in k.run_coding_agent_turn("Find the code", thread_id=k.active_thread_id, context_mode="legacy"):
        pass
    assert k.threads[k.active_thread_id]["turns"][-1]["receipt"]["behind"] == ["diary.md"]
    hide(k, "diary.md")
    near.asked.clear()
    ask(k, "Say it again")
    assert CODE not in json.dumps(near.asked) and old_answers.WITHHELD in json.dumps(near.asked)


def test_every_name_of_the_search_counts() -> None:
    for name in ("mem.search", "mem_search"):
        assert files_read_by(name, {}, {"ok": True, "hits": [{"path": "diary.md"}]}) == {"diary.md"}


@pytest.mark.parametrize("save", [False, True])
def test_a_turn_that_was_put_away(k: StudioKernel, near: Model, save: bool) -> None:
    says(near, f"It is {CODE}.", f"Again: {CODE}.", "Fine.", "Fine.")
    k.mount_file("diary.md")
    ask(k, "What is the code?")
    k.evict_brick("diary.md", actor="human")
    turn = ask(k, "Once more?")  # it has read only the first answer
    brick = dict(k.vault_bricks.pop(k.page_out_turn(k.active_thread_id, turn["id"], save_episode=save)["episode_id"]), tier="T1")
    k.active_bricks.append(brick)

    def seen() -> bool:
        return any(CODE in str(b.get("content")) for b in k.filter_bricks_for_view(k.active_bricks, k.model_view(k.active_thread_id)))

    assert brick["from_files"] == ["diary.md"] and seen()
    hide(k, "diary.md")
    near.asked.clear()
    ask(k, "What was it?")
    assert not seen() and near.asked and CODE not in json.dumps(near.asked)
    if save:
        assert not k.is_entity_visible_in_view(k.graph.get_entity(brick["id"]), k.model_view(k.active_thread_id))


def test_a_lane_of_a_swarm_names_its_files(k: StudioKernel, near: Model) -> None:
    says(near, f"It is {CODE}.", "Fine.")
    k.mount_file("diary.md")
    run = k.run_swarm_fanout("What is the code?", [{"id": "a", "brick_ids": [b["id"] for b in k.active_bricks if b.get("file")]}])
    k.evict_brick("diary.md", actor="human")
    k.vault_bricks.clear()  # it left for good, between the answer and the choice
    k.promote_swarm_lane(run["run_id"], "a")
    assert k.threads[k.active_thread_id]["turns"][-1]["receipt"]["behind"] == ["diary.md"]
    hide(k, "diary.md")
    near.asked.clear()
    ask(k, "Sum it up")
    assert near.asked and CODE not in json.dumps(near.asked)


def test_a_lane_of_a_swarm_reads_nothing_of_the_conversation(k: StudioKernel, near: Model) -> None:
    says(near, f"It is {CODE}.", "Nothing.")
    k.mount_file("diary.md")
    ask(k, "What is the code?")
    k.evict_brick("diary.md", actor="human")
    near.asked.clear()
    k.run_swarm_fanout("Repeat it", [{"id": "a", "brick_ids": []}])
    assert near.asked and CODE not in json.dumps(near.asked)


def test_a_forget_that_is_finished_later_leaves_what_was_written_since(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ws").mkdir()
    file = tmp_path / "ws/ash.md"
    file.write_text("old text\n")

    def start() -> StudioKernel:
        return StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9", api_key="k"), state_dir=tmp_path / "state")

    def full(*a: Any, **kw: Any) -> None:
        raise OSError(28, "No space left on device")

    k = start()
    k.mount_file("ash.md")
    k.write_file("ash.md", "old text, second\n", actor="human")
    with monkeypatch.context() as m:
        m.setattr(k.undo_kept, "_fit", full)
        brick = next(b["id"] for b in k.active_bricks if b.get("file") == "ash.md")
        assert not k.forget_brick(brick)["ok"] and "undo" in k.forget_left.left[brick]["what"]
    k.write_file("ash.md", "draft 1\n", actor="human")
    k.write_file("ash.md", "draft 2\n", actor="human")
    k.close()
    k = start()
    assert k.undo_event()["ok"] and file.read_text() == "draft 1\n"
    k.undo_event()
    k.undo_event()
    assert "old text\n" != file.read_text()  # what was forgotten does not come back
    k.close()

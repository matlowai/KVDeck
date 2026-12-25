"""After a run of the coding agent the chat's model sees the agent's list of tools. Those that read work in the chat too, and show it
no more than the chat's own. And a stored file that another Studio has taken off the server is stored again. No network, no GPU.
"""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import HIDE, WORD, k, says, text_of  # noqa: F401

LOOKING = (
    lambda: says("read_file", path="src/x.md"),
    lambda: says("grep_code", pattern="ash number|TEXT"),
    lambda: says("grep_code", pattern=".", subdir="src", max_matches=200),
    lambda: says("list_files", subdir="src"),
)


def results(k: StudioKernel, *answers: str, **how: Any) -> list[dict[str, Any]]:  # noqa: F811
    k.adapter.answers = [*answers, "Done."]
    return [p for n, p in k.stream_chat("Look.", **how) if n == "tool_result"]


def test_the_agents_reading_tools_read(k: StudioKernel) -> None:  # noqa: F811
    read, part, found, listed = results(
        k, says("read_file", path="src/plain.md") + says("read_file", path="one.md", start_line=6, end_line="6")
        + says("grep_code", pattern="ONE-TEXT") + says("list_files", subdir="src", pattern="*.md"),
    )
    assert (read["result"].get("loaded") or "SRC/PLAIN-TEXT" in read["result"]["text"]) and read["result"]["path"] == "src/plain.md"
    assert part["result"].get("loaded") or "lines 6..6" in part["result"]["text"] and "ONE-TEXT" not in part["result"]["text"]
    assert found["result"]["files"] == ["one.md"] and "one.md:7: ONE-TEXT" in found["result"]["text"]
    assert set(listed["result"]["text"].split()) == {"src/plain.md", "src/x.md"}
    assert "SRC/PLAIN-TEXT" in text_of(k)  # the model has it


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("how", HIDE)
def test_what_is_hidden_from_the_chat_stays_hidden(k: StudioKernel, how: str, private: bool) -> None:  # noqa: F811
    made = HIDE[how](k)
    thread = {"thread_id": made["id"]} if isinstance(made, dict) and "id" in made else {}
    found = results(k, "".join(look() for look in LOOKING), ephemeral=private, **thread)
    assert len(found) == 4 and not found[0]["ok"] and all(r["ok"] for r in found[1:])
    assert WORD not in json.dumps(found) + text_of(k) and "x.md" not in json.dumps([r["result"] for r in found[1:]])
    assert "src/plain.md" in found[3]["result"]["text"]


def test_a_view_that_sees_less_than_the_conversation_counts(k: StudioKernel) -> None:  # noqa: F811
    from kvlink.studio.guardrails import CallerView

    found = results(k, "".join(look() for look in LOOKING), view=CallerView(principal="agent", view_id="agent", extra_deny_tags=("twist",)))
    assert not found[0]["ok"] and WORD not in json.dumps(found) + text_of(k)


def test_nothing_of_the_agent_that_changes_something_runs(k: StudioKernel) -> None:  # noqa: F811
    was = (k.workspace_root / "one.md").read_text()
    found = results(
        k, says("write_file", path="one.md", content="x") + says("edit_file", path="one.md", old_text="ONE", new_text="x") + says("run_command", command="rm one.md"),
    )
    assert [r["status"] for r in found] == ["unknown_tool"] * 3 and "changes none and runs no commands" in found[0]["error"]
    assert (k.workspace_root / "one.md").read_text() == was and not k.pending_approvals


def test_the_chat_says_whose_tools_stand_at_the_beginning(k: StudioKernel) -> None:  # noqa: F811
    def listed() -> list[str]:
        block = k._build_tools_prompt_block()
        assert ("coding agent's and do not work here" in block) == ("`read_file(path" in block)
        return [name for name in ("read_file", "list_files", "grep_code") if f"- `{name}(" in block]

    assert listed() == []
    CodingAgentRunner(k, mode="kv_os")
    assert bool(listed()) == ("<tools>" in (k._default_brick_system_prompt or ""))
    k._default_brick_system_prompt = "x <tools> y"
    assert listed() == ["read_file", "list_files", "grep_code"]
    with k._chat_scope("t", True):  # a private question has them too
        assert listed() == ["read_file", "list_files", "grep_code"]


def test_a_tool_that_the_person_forbids_stays_forbidden(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(k.guardrails, "get_webmcp_tier", lambda name: "deny" if name == "read_file" else "auto")
    assert results(k, says("read_file", path="one.md"))[0]["status"] == "denied"


def test_a_brick_that_another_studio_has_taken_off_is_stored_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import test_on_save as t

    k = t.make(tmp_path, monkeypatch, on=False)
    try:
        ad, real, gone = k.adapter, k.adapter.stream_completion, []

        def answer(*a: Any, brick_ids: Any = None, **kw: Any) -> Any:
            if not gone:  # between the look at the list and the question
                gone.append(brick_ids[0])
                k.server.post("/v1/kv/evict", {"brick_ids": [gone[0]]})
                said = json.dumps({"error": {"message": f'unknown brick_id "{gone[0]}" in BrickRegistry'}}).encode()
                raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(said))  # type: ignore[arg-type]
            assert brick_ids[0] in {b["brick_id"] for b in k.server.bricks()["data"]["bricks"]}
            return real(*a, brick_ids=brick_ids, **kw)

        def other(*a: Any, brick_ids: Any = None, **kw: Any) -> Any:
            raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(b"too long"))  # type: ignore[arg-type]

        monkeypatch.setattr(ad, "stream_completion", answer)
        assert t.ask(k)[-1][1]["ok"] and gone and k.server.bodies
        monkeypatch.setattr(ad, "stream_completion", other)  # any other refusal is told as it is
        with pytest.raises(urllib.error.HTTPError) as seen:
            t.ask(k)
        assert seen.value.read() == b"too long"
    finally:
        k.close()

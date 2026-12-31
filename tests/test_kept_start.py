"""The server is told where the request stops being the same as the last one. No network, no GPU: a pretended server that counts words."""
from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink import kept_start
from kvlink.studio import adapters
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter

from test_hidden_from_models import by_tag, page, rule
from test_os_brick_fronts import serve  # noqa: F401
from test_terminal_conversation import kvdeck

FILES = ("one.md", "two.md", "src/x.md", "three.md")


@pytest.fixture(autouse=True)
def small_ones_count_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The projects here are small."""
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", 1)


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serve: Any) -> Iterator[StudioKernel]:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for name in FILES:
        (ws / name).write_text(page(f"SECRET{name[:-3].upper()}"))
    engine, url = serve()
    made = StudioKernel(ws, adapter=HeliosAdapter(url), state_dir=tmp_path / "state",
                        guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
    made.engine = engine  # type: ignore[attr-defined]
    for name in FILES:
        made.mount_file(name)
    yield made
    made.close()


def ask(k: StudioKernel, text: str, tid: str = "", **more: Any) -> dict[str, Any]:
    list(k.stream_chat(text, thread_id=tid or f"t{len(k.engine.chats)}", as_it_is=True, **{"enable_tools": False, "ephemeral": not tid, **more}))
    return k.engine.chats[-1]


def pieces(k: StudioKernel, request: dict[str, Any]) -> list[str]:
    """What stands before each kept place, found again from the numbers in the request."""
    text = request["messages"][-1]["content"]
    count = lambda t: len(k.engine.ids(t))  # noqa: E731
    places = [i for i in range(1, len(text)) if text[i - 1] == "\n" and not text[i].isspace()]
    return [next(text[:i] for i in places if count(text[:i]) == n) for n in request["message_boundaries"]]


def test_all_before_the_question_is_kept_and_only_that(k: StudioKernel) -> None:
    one, two = ask(k, "What is in one.md?"), ask(k, "And in\ntwo.md?")
    assert one["force_boundary_snapshots"] is True and one["message_boundaries"] == two["message_boundaries"]
    before = pieces(k, one)[-1]
    for request, question in ((one, "What is in one.md?"), (two, "And in\ntwo.md?")):
        assert request["messages"][-1]["content"] == f"{before}### USER REQUEST\n{question}"


def test_the_next_question_of_a_conversation_finds_what_was_there(k: StudioKernel) -> None:
    tid = k.create_thread(title="talk")["id"]
    asked = [ask(k, f"Question {n}?", tid) for n in range(3)]
    for was, now in zip(asked, asked[1:]):
        kept = [p for p in pieces(k, was) if now["messages"][-1]["content"].startswith(p)]
        assert kept and "END LIVE LINKAGE" in kept[-1]
    third = asked[2]["messages"][-1]["content"]
    longest = max((p for p in pieces(k, asked[1]) if third.startswith(p)), key=len)
    assert "User: Question 0?" in longest, "the first question and its answer are not read a third time"


def test_the_persons_instructions_stand_in_front_and_are_counted(k: StudioKernel) -> None:
    request = ask(k, "Hm?", system_prompt_override="Answer in\nFrench.")
    text = request["messages"][-1]["content"]
    assert text.startswith("\n### INSTRUCTIONS\nAnswer in\nFrench.\n") and pieces(k, request)[-1] == text.removesuffix("### USER REQUEST\nHm?")


def changed(k: StudioKernel) -> None:
    k.write_file("src/x.md", page("OTHERWORDS"), actor="human")


def cut(k: StudioKernel) -> None:
    text = (k.workspace_root / "src/x.md").read_text()
    at = text.index("SECRETSRC/X-TEXT")
    assert k.cut_from_editor("src/x.md", at, at + 16, "SECRETSRC/X-TEXT")["ok"]


def taken_out(k: StudioKernel) -> None:
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "src/x.md"))


@pytest.mark.parametrize("happens", [changed, by_tag, lambda k: rule(k, locked_paths=["src/x.md"]), cut, taken_out],
                         ids=["changed", "hidden by a tag", "locked", "cut", "taken out"])
def test_what_was_kept_with_a_file_is_not_found_once_the_file_is_another(k: StudioKernel, happens: Any) -> None:
    """The server finds a kept reading by the stored files and by every token before it. After this at least one of both is another."""
    was = ask(k, "What?")
    happens(k)
    now = ask(k, "What?")
    root = lambda r: r["kvlink_brick_ids"]  # noqa: E731
    assert root(now) != root(was)
    joined = "".join(text for _, text in k.engine.joined)
    assert "SECRETSRC/X-TEXT" not in joined + now["messages"][-1]["content"]
    if happens is not changed and happens is not cut:
        assert all("src/x.md" not in p.replace("TAKEN_OUT", "\0").split("\0")[0] for p in pieces(k, now))


def test_a_short_list_is_read_again(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    last = ask(k, "What?")["message_boundaries"][-1]
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", last + 1)
    assert not {"message_boundaries", "force_boundary_snapshots"} & set(ask(k, "What?"))
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", last)
    assert ask(k, "What?")["message_boundaries"][-1] == last


def test_a_server_that_does_not_count_tokens_is_not_told(tmp_path: Path, serve: Any) -> None:  # noqa: F811
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "one.md").write_text(page("ONE"))
    engine, url = serve(tokenizer=False)
    kvdeck(ws, url, typed="/mount one.md\nHello?\n/quit\n", way="bricks")
    assert engine.chats and not {"message_boundaries", "force_boundary_snapshots"} & set(engine.chats[-1])


def test_a_question_goes_out_when_the_counting_fails(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    ask(k, "Once.")
    k.adapter._read_as.clear()
    real = k.adapter._post
    monkeypatch.setattr(k.adapter, "_post", lambda path, *a, **kw: (500, {"error": "no"}) if path == "/tokenize" else real(path, *a, **kw))
    assert "message_boundaries" not in ask(k, "Twice.")


def test_the_window_of_kvdeck_chat_tells_it_too(tmp_path: Path, serve: Any) -> None:  # noqa: F811
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("one.md", "two.md"):
        (ws / name).write_text(page(name))
    engine, url = serve()
    kvdeck(ws, url, typed="/mount one.md\n/mount two.md\nFirst?\nSecond?\n/quit\n", way="bricks")
    first, second = engine.chats
    same = [re.split("### (?:PRIOR CONTEXT|ACTIVE USER REQUEST)", c["messages"][0]["content"])[0] for c in engine.chats]
    assert first["message_boundaries"] == second["message_boundaries"] and first["force_boundary_snapshots"] and same[0] == same[1]


def test_the_older_agent_of_kvdeck_chat_tells_it_too(tmp_path: Path, serve: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("one.md", "two.md"):
        (ws / name).write_text(page(name))
    engine, url = serve()
    kvdeck(ws, url, typed="/mount one.md\n/mount two.md\nFirst?\nSecond?\nThird?\n/quit\n", way="bricks")
    count = lambda t: len(engine.ids(t))  # noqa: E731
    texts = [c["messages"][-1]["content"] for c in engine.chats]
    first, second, _ = [c["message_boundaries"] for c in engine.chats]
    assert count(texts[0][: texts[0].rindex("### USER REQUEST\nFirst?")]) in first, "for another first question"
    was = texts[1][: texts[1].index("### LIVE MEMORY TABLE")]
    assert second[0] == count(was) and texts[2].startswith(was) and "User: First?" in was


def test_only_stored_files_bring_it_into_a_request() -> None:
    """vLLM, llama.cpp and cloud services never get these two fields: their adapters do not take the places at all."""
    for other in (adapters.OpenAIFallbackAdapter, adapters.OpenRouterAdapter, LlamaCppAdapter):
        assert "kept_at" not in inspect.signature(other.stream_completion).parameters
    payload = HeliosAdapter("http://127.0.0.1:9").build_completion_payload("m", [{"role": "user", "content": "a\nb"}])
    assert not {"message_boundaries", "force_boundary_snapshots"} & set(payload)


def test_the_places() -> None:
    text = "one\n\n  two\nthree\n\n"
    assert text[kept_start.last_line(text) :] == "three\n\n" and text[kept_start.last_line(text, 11) :].startswith("  two") is False
    assert kept_start.last_line("only one line") is None and kept_start.last_line("") is None
    assert kept_start.usable(text, [None, 0, 3, 4, 5, text.index("three"), text.index("three"), len(text), 99]) == [text.index("three")]
    assert kept_start.one_message([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]) == "u"
    assert kept_start.one_message([{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]) is None
    json.dumps(kept_start.usable(text, [11]))


def test_a_new_conversation_does_not_put_the_same_files_together_again(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    planned: list[int] = []
    real = k._plan_fronts
    monkeypatch.setattr(k, "_plan_fronts", lambda *a, **kw: (planned.append(1), real(*a, **kw))[1])
    ask(k, "One?", "a")
    before = len(planned)
    one, two = ask(k, "Two?", "a"), ask(k, "Three?", "b")
    assert len(planned) == before and one["kvlink_brick_ids"] == two["kvlink_brick_ids"]


def test_the_tool_results_of_another_conversation_stay_out_of_it(k: StudioKernel) -> None:
    tid = k.create_thread(title="mine")["id"]
    ask(k, "One?", tid)
    with k._chat_scope(tid):
        k.mount_ephemeral_t3(brick_id="t3_grep", title="grep", content="ONLY-FOR-ME " + "x " * 2000)

    def sees(tid: str) -> bool:
        request = ask(k, "What did the tool say?", tid)  # looked up at once: the server lets go of it with a question that may not see it
        return "ONLY-FOR-ME" in "".join(k.engine.held[i][1] for i in request["kvlink_brick_ids"]) + request["messages"][-1]["content"]

    other = k.create_thread(title="other")["id"]
    assert [sees(tid), sees(other), sees(tid), sees(other)] == [True, False, True, False]

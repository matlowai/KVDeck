"""`kvdeck chat` sends the conversation so far with each question. Pretended servers, no network, no GPU."""
from __future__ import annotations

import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core.cli import main
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio.adapters import OpenAIFallbackAdapter

from test_os_brick_fronts import serve  # noqa: F401

FIRST, SECOND = "My colour is teal.", "Which colour did I name?"


class Texts:
    """A server that takes text: the language of OpenAI, of Claude, or of Gemini. It answers from a list, then "Noted."."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []
        self.says: list[str] = []
        self.room = 1_048_576
        me = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path != "/v1/models":
                    return self.send_error(404)
                self.answer("application/json", json.dumps({"data": [{"id": "m", "max_model_len": me.room}]}))

            def do_POST(self) -> None:
                me.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                text = me.says.pop(0) if me.says else "Noted."
                if "/v1/messages" in self.path:
                    rows: list[Any] = [
                        {"type": "message_start", "message": {"usage": {"input_tokens": 1}}},
                        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
                        {"type": "content_block_stop", "index": 0},
                        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                        {"type": "message_stop"},
                    ]
                elif "GenerateContent" in self.path:
                    rows = [{"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}]
                else:
                    rows = [{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}]
                self.answer("text/event-stream", "".join(f"data: {json.dumps(r)}\n\n" for r in rows) + "data: [DONE]\n\n")

            def answer(self, kind: str, text: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()


@pytest.fixture()
def texts() -> Iterator[Texts]:
    server = Texts()
    yield server
    server.server.shutdown()
    server.server.server_close()


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")  # this is about the window's agent; a single question goes to Studio's
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "notes.txt").write_text("The river is long.\n")
    return tmp_path / "ws"


WAYS = {"bricks": ["--adapter", "helios", "--tier", "kv_native"], "text": ["--adapter", "openai"], "claude": ["--adapter", "anthropic", "--model", "claude-sonnet-4-5"], "gemini": ["--adapter", "gemini", "--model", "gemini-3-pro"]}


def kvdeck(ws: Path, url: str, *args: str, typed: str | None = None, way: str = "text") -> str:
    """The program itself, asked in the full window (`typed`) or once."""
    out = io.StringIO()
    main(["--workspace", str(ws), "--backend", url, "--no-tui", *WAYS[way], *args], stdin=io.StringIO(typed or ""), stdout=out)
    return out.getvalue()


def said(request: dict[str, Any]) -> list[tuple[str, str]]:
    """What a server got, as (who, text), without the instructions."""
    rows = [(m["role"], m.get("content") or m.get("parts")) for m in request.get("messages") or request["contents"] if m["role"] != "system"]
    return [("assistant" if r == "model" else r, c if isinstance(c, str) else "".join(p["text"] for p in c)) for r, c in rows]


@pytest.mark.parametrize("way", ["text", "claude", "gemini"])
def test_in_the_window_a_question_has_those_before_it(ws: Path, texts: Texts, way: str) -> None:
    kvdeck(ws, texts.url, typed=f"{FIRST}\n{SECOND}\n/quit\n", way=way)
    one, two = texts.asked
    assert len(said(one)) == 1 and "teal" in said(one)[0][1]
    assert said(two)[:2] == [("user", FIRST), ("assistant", "Noted.")] and len(said(two)) == 3
    assert said(two)[2][1].endswith(f"### USER REQUEST\n{SECOND}") and "teal" not in said(two)[2][1]



def test_claude_keeps_the_conversation_and_the_others_get_no_mark(ws: Path, texts: Texts) -> None:
    """Claude keeps what stands in front of a mark. A later question finds it only if all of that is still the same, to the letter."""
    def kept(request: dict[str, Any]) -> tuple[list[tuple[str, str]], int]:
        rows = [("system", b) for b in request["system"]] + [(m["role"], b) for m in request["messages"] for b in ([{"text": m["content"]}] if isinstance(m["content"], str) else m["content"])]
        marks = [i for i, (_, b) in enumerate(rows) if "cache_control" in b]
        return [(role, b["text"]) for role, b in rows[: marks[-1] + 1]], len(marks)

    typed = f"{FIRST}\n{SECOND}\nAnd now?\nAnd then?\n/quit\n"
    kvdeck(ws, texts.url, typed=typed, way="claude")
    before: list[tuple[str, str]] = []
    for n, request in enumerate(texts.asked):
        front, marks = kept(request)
        assert front[: len(before)] == before and marks <= 4 and len([r for r, _ in front if r != "system"]) == 2 * n  # all earlier questions and answers, and not the new one
        before = front
    assert len(texts.asked) == 4
    texts.asked.clear()
    for way in ("text", "gemini"):
        kvdeck(ws, texts.url, typed=typed, way=way)
    assert len(texts.asked) == 8 and '"cache' not in json.dumps(texts.asked)


def test_behind_stored_files_it_comes_first_and_no_file_is_read_again(ws: Path, serve: Any) -> None:  # noqa: F811
    engine, url = serve()
    kvdeck(ws, url, typed=f"/mount notes.txt\n{FIRST}\n{SECOND}\nAnd now?\n/quit\n", way="bricks")
    one, two, three = engine.chats
    compiled = [path for path, _ in engine.requests[: engine.requests.index(("/v1/chat/completions", one))] if path == "/v1/kv/extract"]
    assert len([p for p, _ in engine.requests if p == "/v1/kv/extract"]) == len(compiled) and compiled
    assert one["kvlink_brick_ids"] == two["kvlink_brick_ids"] == three["kvlink_brick_ids"]
    was = f"### CONVERSATION SO FAR\nUser: {FIRST}\nAssistant: Done."
    (_, asked), (_, later) = said(two)[-1], said(three)[-1]
    assert "teal" in said(one)[-1][1] and "CONVERSATION SO FAR" not in said(one)[-1][1]
    assert asked.startswith(f"{was}\n\n### LIVE MEMORY TABLE: WHAT IS LOADED NOW\nIN FRONT OF YOU: ") and later.startswith(f"{was}\n\nUser: {SECOND}\nAssistant: Done.\n\n### LIVE")


def test_asked_once_it_goes_on_only_with_c(ws: Path, texts: Texts) -> None:
    kvdeck(ws, texts.url, "-p", FIRST)
    kvdeck(ws, texts.url, "-c", "-p", SECOND)
    assert said(texts.asked[-1])[0] == ("user", FIRST)
    kvdeck(ws, texts.url, "-p", "Something else.")
    assert len(said(texts.asked[-1])) == 1 and "teal" not in str(texts.asked[-1])
    kvdeck(ws, texts.url, "-c", "-p", "And that?")
    assert [t for _, t in said(texts.asked[-1])][:2] == ["Something else.", "Noted."] and "teal" not in str(texts.asked[-1])


def test_the_same_through_kvdeck_chat(ws: Path, texts: Texts) -> None:
    def chat(*args: str) -> list[tuple[str, str]]:
        assert main(["chat", "--workspace", str(ws), "--backend", texts.url, "--no-canary", *args], stdin=io.StringIO(), stdout=io.StringIO()) == 0
        return said(texts.asked[-1])

    chat("-p", FIRST)
    assert chat("-c", "-p", SECOND)[:2] == [("user", FIRST), ("assistant", "Noted.")] and len(chat("-p", "Hello.")) == 1


def test_the_window_says_what_goes_on(ws: Path, texts: Texts) -> None:
    assert "onversation" not in kvdeck(ws, texts.url, typed=f"{FIRST}\n/quit\n")
    assert "New conversation. kvdeck chat -c goes on with the last one." in kvdeck(ws, texts.url, typed="/quit\n")
    seen = kvdeck(ws, texts.url, "-c", typed=f"{SECOND}\n/new\nHello.\n/quit\n")  # the one without a question has not taken its place
    assert "This conversation goes on: 1 question so far." in seen
    assert said(texts.asked[-2])[0] == ("user", FIRST) and len(said(texts.asked[-1])) == 1
    assert "2 questions so far" not in kvdeck(ws, texts.url, "-c", typed="/quit\n")


class Model(OpenAIFallbackAdapter):
    def __init__(self, window: int = 1_048_576) -> None:
        super().__init__(base_url="http://unused.invalid", default_model="m", max_model_len=window)
        self.asked: list[list[dict[str, Any]]] = []
        self.says: list[str] = []
        self.while_writing: Callable[[], None] = lambda: None

    def stream_completion(self, model_id: str = "", messages: Any = (), **_: Any) -> Iterator[dict[str, Any]]:
        self.asked.append(list(messages))
        yield {"type": "content", "delta": self.says.pop(0) if self.says else "Noted."}
        self.while_writing()
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture()
def start(ws: Path) -> Iterator[Callable[..., Any]]:
    running: list[KVOSRuntime] = []

    def new(window: int = 1_048_576, **how: Any) -> Any:
        rt: Any = KVOSRuntime(ws, Model(window), offline=True, enable_time_machine=False, no_context_files=True, context_window_tokens=window, **how)
        running.append(rt)
        return rt

    yield new
    for rt in running:
        rt.close()


def ask(rt: Any, text: str, loop: bool = True) -> str:
    events = list(rt.run_agent_loop(text) if loop else rt.run_turn(text))
    return "\n".join(ev["text"] for ev in events if ev["type"] == "card_full")


def before(rt: Any) -> list[str]:
    """What the last request had in front of its question."""
    return [m["content"] for m in rt.adapter.asked[-1] if m["role"] != "system"][:-1]


def test_a_fork_has_the_conversation_of_its_branch(start: Any) -> None:
    rt = start()
    ask(rt, FIRST)
    here = rt.session_tree.head_id
    ask(rt, "My number is seven.")
    assert rt.handle_slash_command(f"/fork {here} other")["ok"]
    ask(rt, SECOND)
    assert before(rt) == [FIRST, "Noted."]
    ask(rt, "And?", loop=False)
    assert before(rt) == [FIRST, "Noted.", SECOND, "Noted."]


def test_every_round_of_tools_has_it_once(start: Any) -> None:
    rt = start()
    ask(rt, FIRST)
    rt.adapter.says = ['<tool_call>{"name": "read", "arguments": {"path": "notes.txt"}}</tool_call>', "Teal."]
    ask(rt, SECOND)
    assert [str(m).count("My colour is teal") for m in rt.adapter.asked] == [1, 1, 1]
    ask(rt, "Thanks.")
    assert before(rt) == [FIRST, "Noted.", SECOND, "Teal."]


@pytest.mark.parametrize("loop", [True, False])
def test_a_stopped_answer_stays_in_it(start: Any, loop: bool) -> None:
    rt = start()
    rt.adapter.says = ["Teal is a <tool_call>{"]
    rt.adapter.while_writing = rt.abort
    ask(rt, FIRST, loop)
    rt.adapter.while_writing = lambda: None
    rt.reset_abort()
    ask(rt, SECOND, loop)
    assert before(rt) == [FIRST, "Teal is a\n\n[The person stopped this answer here.]"]


def test_after_ctrl_c_the_correction_knows_the_question(start: Any) -> None:
    rt = start()

    def ctrl_c() -> None:
        rt.adapter.while_writing = lambda: None
        raise KeyboardInterrupt

    rt.adapter.while_writing = ctrl_c
    KVDeckTUI(rt, stdin=io.StringIO(f"{FIRST}\nIt is green.\n/quit\n"), stdout=io.StringIO(), ansi=False).run_repl()
    assert before(rt) == [FIRST, "Noted.\n\n[The person stopped this answer here.]"] and "It is green." in rt.adapter.asked[-1][-1]["content"]


def test_what_was_added_while_it_ran_belongs_to_the_question(start: Any) -> None:
    rt = start()
    rt.adapter.while_writing = lambda: len(rt.adapter.asked) == 1 and rt.steer("In German, please.")
    ask(rt, FIRST)
    ask(rt, SECOND)
    assert before(rt)[0] == f"{FIRST}\n\nIn German, please."


def test_without_room_the_oldest_leave_and_both_are_told(start: Any) -> None:
    rt = start(window=200_000)
    told = [ask(rt, f"Question {i:02}: " + "word " * 6_000) for i in range(16)]
    kept = [int(m) for m in re.findall(r"Question (\d+)", "".join(before(rt)))]
    assert kept == list(range(kept[0], 15)) and kept[0] > 0 and len(kept) >= 3
    line = f"[The first {kept[0]} questions and their answers are not shown: this model has no room for them.]"
    assert before(rt)[0].startswith(line)
    assert f"it does not see the first {kept[0]} questions and their answers any more" in "\n".join(told)
    assert sum(bool(t) for t in told) < 8  # not with each question: some room is made at once
    assert all(sum(len(m["content"]) for m in asked) // 4 < 200_000 - 65_536 for asked in rt.adapter.asked)
    stays = [sum(a == b for a, b in zip(x[1:-1], y[1:-1])) == len(x) - 2 for x, y in zip(rt.adapter.asked, rt.adapter.asked[1:])]
    assert sum(stays) >= len(stays) - 4  # else the server would read it all anew


def test_many_files_do_not_push_out_a_short_conversation(start: Any) -> None:
    rt = start(window=100_000)
    ask(rt, FIRST)
    assert ask(rt, SECOND + " word" * 90_000) == "" and before(rt) == [FIRST, "Noted."]


def test_after_a_change_of_the_model_its_window_counts(ws: Path, texts: Texts, start: Any) -> None:
    rt = start(window=100_000)
    ask(rt, FIRST)
    assert rt.handle_slash_command(f"/model openai/m --base-url {texts.url}")["ok"] and rt.context_window_tokens == 1_048_576
    ask(rt, SECOND)
    assert said(texts.asked[-1])[0] == ("user", FIRST)


def test_an_attached_file_stands_in_it_by_name(ws: Path, texts: Texts) -> None:
    kvdeck(ws, texts.url, "-p", "@notes.txt", FIRST)
    assert "The river is long." in said(texts.asked[0])[0][1]
    kvdeck(ws, texts.url, "-c", "-p", SECOND)
    assert said(texts.asked[1])[0] == ("user", f"[Attached file: notes.txt]\n\n{FIRST}") and "river" not in str(texts.asked[1]["messages"][1:])


def test_switch_takes_what_tree_shows_and_a_wrong_id_does_not_end_the_chat(ws: Path, texts: Texts) -> None:
    for text in (FIRST, "Another one."):
        kvdeck(ws, texts.url, "-p", text)
    shown = re.search(rf"(tu_[0-9a-f]+) \(turn\): {re.escape(FIRST[:20])}", kvdeck(ws, texts.url, typed="/tree\n/quit\n"))
    assert shown and len(shown[1]) < len("tu_12345678")
    out = kvdeck(ws, texts.url, typed=f"/switch tu_nothing\n/switch\n/tree fork tu_nothing\n/diff-branch a b\n/switch tu_\n/switch {shown[1]}\n{SECOND}\n/quit\n")
    assert out.count("There is no 'tu_nothing' here. /tree shows the ids") == 2 and "There is no 'a' here" in out and "Which one?" in out and "Goodbye" in out
    assert [t for _, t in said(texts.asked[-1])][0] == FIRST and "Another one." not in str(texts.asked[-1])


def test_an_id_that_fits_several_names_them(start: Any) -> None:
    tree = start().session_tree
    for n in ("tu_12345678", "tu_12399999"):
        tree.nodes[n] = tree.head
    assert tree.resolve_ref("tu_1234") == "tu_12345678"
    with pytest.raises(KeyError) as several:
        tree.resolve_ref("tu_123")
    assert str(several.value) == "tu_123 is the beginning of several: tu_12345678, tu_12399999"


def test_a_first_question_goes_out_as_before(start: Any) -> None:
    rt = start()
    ask(rt, FIRST)
    (instructions, question), = rt.adapter.asked
    assert [instructions, question] == rt._last_two_plane_prompt.messages and "CONVERSATION" not in str(rt.adapter.asked)

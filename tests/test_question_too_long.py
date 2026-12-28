"""A server that gets the files as text says that a question is too long. Then some files stay out of it, and it is asked again.

The real Studio, client and coding agent against a pretended server that counts every request and refuses in the words of real ones.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kvlink.studio import too_long
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

FLOOR = 65_536
LETTERS = 3.6  # to a token, a little less than KVDeck reckons with

# As Muse on SGLang says it (December 26, 2026), as vLLM and llama.cpp do, in words nobody has seen, and without any number.
SGLANG = "Requested token count exceeds the model's maximum context length. This model's maximum context length is {w} tokens on this server. You requested a total of {t} tokens: {a} tokens from the input messages and {m} tokens for the completion."
SGLANG_INPUT = "Input length ({a} tokens) exceeds the maximum allowed length ({w} tokens). This model's maximum context length is {w} tokens on this server. Use a shorter input or enable --allow-auto-truncate."
VLLM = "'max_tokens' or 'max_completion_tokens' is too large: {m}. This model's maximum context length is {w} tokens and your request has {a} input tokens ({m} > {w} - {a})."
LLAMA = "request ({a} tokens) exceeds the available context size ({w} tokens), try increasing it"
OTHER = "Too many tokens: {t} wanted, limit {w}"
OTHER_COMMAS = "The prompt is too long: {a:,} tokens, at most {w:,} with the answer"
SILENT = "The prompt is too long for the context window."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, body: str) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body.encode())))
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        srv = self.server
        said = {"id": "m", **({"max_model_len": srv.listed} if srv.listed else {})}
        self.reply(200, json.dumps({"data": [said]})) if self.path == "/v1/models" else self.reply(404, "")

    def do_POST(self) -> None:
        srv, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        a, m = int(sum(len(x["content"]) for x in body["messages"]) / LETTERS), body["max_tokens"]
        if srv.listed is None and m > srv.window:
            srv.refused.append(body)
            return self.reply(400, json.dumps({"message": f"max_completion_tokens is too large: {m}.This model supports at most {srv.window} completion tokens."}))
        if a + m > srv.window:
            srv.refused.append(body)
            words = SGLANG_INPUT if srv.words == SGLANG and a > srv.window else srv.words
            return self.reply(400, json.dumps({"object": "error", "message": words.format(w=srv.window, a=a, m=m, t=a + m), "code": 400}))
        srv.taken.append({**body, "tokens": a})
        said = srv.says.pop(0) if srv.says else "Fine."
        self.reply(200, f"data: {json.dumps({'choices': [{'delta': {'content': said}, 'finish_reason': 'stop'}]})}\n\ndata: [DONE]\n\n")


@pytest.fixture
def server(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.window, srv.listed, srv.words, srv.refused, srv.taken, srv.says = 124_624, 131_072, SGLANG, [], [], []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def studio(tmp_path, server):
    made = []

    def make(count: int = 24, letters: int = 11_000) -> StudioKernel:
        ws = tmp_path / "ws"
        ws.mkdir()
        for i in range(count):
            line = f"def part_{i}(river):  # BODY-{i} grows by the water\n    return river + {i}\n"
            (ws / f"f{i}.py").write_text((line * (letters // len(line) + 1))[:letters])
        guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json")
        k = StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{server.server_port}"), state_dir=tmp_path / "state", guardrails=guard)
        for i in range(count):
            k.mount_file(f"f{i}.py")
        made.append(k)
        return k

    yield make
    for k in made:
        k.close()


def ask(k, question: str, **how) -> dict:
    events = list(k.stream_chat(question, enable_tools=how.pop("tools", False), **how))
    done = next(e for name, e in events if name == "done")
    return {"text": done["turn"]["assistant"], "receipt": done["receipt"], "lines": [e["text"] for name, e in events if name == "card_full"]}


def there(body: dict, count: int = 24) -> set[int]:
    text = "".join(m["content"] for m in body["messages"])
    return {i for i in range(count) if f"BODY-{i} " in text}


@pytest.mark.parametrize("words", [SGLANG, SGLANG_INPUT, VLLM, LLAMA, OTHER, OTHER_COMMAS, SILENT])
def test_every_question_is_answered_with_as_many_files_as_fit(studio, server, words) -> None:
    server.words = words
    k = studio()
    first = ask(k, "How are saves stored?")  # the first question of a conversation: "New chat" was no way out
    out = first["receipt"]["without"]
    assert first["text"] == "Fine." and server.taken[-1]["max_tokens"] >= FLOOR
    assert there(server.taken[-1]) == {i for i in range(24) if f"f{i}.py" not in out["files"]}
    if words != SILENT:  # it named its numbers: not one file more than needed
        assert server.taken[-1]["tokens"] + FLOOR + 11_000 / LETTERS > server.window - 1_500
        assert len(server.refused) <= 3
    assert out["why"] == "length" and len([line for line in first["lines"] if f" without {len(out['files'])} of 24: " in line and all(f in line for f in out["files"][:3])]) == 1
    assert len(k.loaded_files(k.model_view())) == 24  # they stay loaded
    for n in range(3):
        assert ask(k, f"And the next one, {n}?")["text"] == "Fine."
    assert ask(k, "Another conversation", thread_id="other")["text"] == "Fine."


def test_the_next_question_goes_on_with_the_same_files_unless_it_needs_another(studio, server) -> None:
    """The server need not read them again, is not asked in vain, and the person does not read the same line twice."""
    k = studio()
    first = ask(k, "What does f0.py do?")
    out, refused = first["receipt"]["without"]["files"], len(server.refused)
    again = ask(k, "And what else?")
    assert again["receipt"]["without"]["files"] == out and not again["lines"]
    assert len(there(server.taken[-1])) == 24 - len(out) and all(there(b) == there(server.taken[-1]) for b in server.refused[refused:])  # at most for a shorter answer
    assert server.taken[-1]["messages"][1]["content"] == server.taken[-2]["messages"][1]["content"]  # word for word, so it is kept there
    named = ask(k, f"And what does {out[0]} do?")
    assert out[0] not in named["receipt"]["without"]["files"] and named["lines"]
    needed = out[0] if out[0] in named["receipt"]["without"]["files"] else named["receipt"]["without"]["files"][0]
    found = ask(k, f"Where is BODY-{needed[1:-3]} and part_{needed[1:-3]}?")  # found by the search, not named
    assert needed not in found["receipt"]["without"]["files"]
    k.unmount_file("f23.py") if hasattr(k, "unmount_file") else k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "f23.py"))
    ask(k, "What now?")
    assert len(there(server.taken[-1])) >= len(there(server.taken[0]))  # chosen anew, not one fewer


def test_what_the_question_names_goes_along_and_pinned_files_leave_last(studio, server) -> None:
    k = studio()
    with k._lock:
        next(b for b in k.active_bricks if b.get("file") == "f1.py")["pinned"] = True
    ask(k, "What does f0.py do?")
    assert {0, 1} <= there(server.taken[-1])
    server.window = FLOOR + 6_500  # room for one file
    ask(k, "What does f0.py do?")
    assert there(server.taken[-1]) == {1}


def test_the_model_is_told_and_can_have_a_file_all_the_same(studio, server) -> None:
    k = studio()
    ask(k, "How are saves stored?", tools=True)
    aside = next(line for line in server.taken[-1]["messages"][-1]["content"].split("\n") if line.startswith("PUT ASIDE"))
    out = min(set(range(24)) - there(server.taken[-1]))
    assert f"f{out}.py" in aside and "read_workspace_file" in aside
    server.says = [f'<tool_call>{json.dumps({"name": "read_workspace_file", "arguments": {"path": f"f{out}.py"}})}</tool_call>', "Read."]
    said = ask(k, "How are saves stored?", tools=True)
    assert said["text"].endswith("Read.") and out in there(server.taken[-1]) and f"f{out}.py" not in said["receipt"]["without"]["files"]


def test_the_shorter_length_is_remembered_while_the_server_runs(studio, server) -> None:
    k = studio()
    assert k.adapter.health()["max_model_len"] == 131_072
    ask(k, "One?")
    assert k.adapter.health()["max_model_len"] == 124_624 == k.adapter._resolve_max_model_len("m")
    server.listed = 200_000  # started again, with another size
    assert k.adapter.health()["max_model_len"] == 200_000
    ask(k, "Two?")
    assert k.adapter.health()["max_model_len"] == 124_624
    url, k.adapter.base_url = k.adapter.base_url, "http://127.0.0.1:9"
    assert not k.adapter.health()["live"]  # it has ended
    k.adapter.base_url = url
    assert k.adapter.health()["max_model_len"] == 200_000


def test_a_server_that_names_no_length_in_its_list(studio, server) -> None:
    server.listed = None
    k = studio()
    assert ask(k, "How are saves stored?")["text"] == "Fine." and server.taken[-1]["max_tokens"] >= FLOOR
    assert k.adapter.health()["max_model_len"] == 124_624


def test_exactly_the_usual_answer_still_fits(server) -> None:
    """59,040 tokens and 65,536 for the answer are 124,576 of 124,624: refused before, for 128 spare tokens of our own."""
    a = OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{server.server_port}")
    text = "x" * round(59_040 * LETTERS)
    assert "".join(e.get("delta", "") for e in a.stream_completion("m", [{"role": "user", "content": text}])) == "Fine."
    assert server.taken[-1]["max_tokens"] == FLOOR


@pytest.mark.parametrize("window", [16_384, 32_768, 60_000])
def test_a_small_model_leaves_files_out_and_keeps_room_for_its_answer(studio, server, window) -> None:
    server.window = server.listed = window
    k = studio()
    said = ask(k, "How are saves stored?")
    assert said["text"] == "Fine." and server.taken[-1]["max_tokens"] >= window // 4 - 128 and there(server.taken[-1])


def test_one_file_that_is_longer_than_the_model_takes(studio, server) -> None:
    k = studio(count=2, letters=400_000)
    said = ask(k, "What is in f0.py?")
    assert said["text"] == "Fine." and not there(server.taken[-1], 2)
    assert "longer than the model takes; ask about a part" in said["lines"][-1] and "name it in your question" not in said["lines"][-1]


def test_a_conversation_that_is_too_long_by_itself_says_so_and_a_new_one_works(studio, server) -> None:
    k = studio(count=3)
    server.says = ["A long answer. " * 20_000]
    ask(k, "Write a story.")
    with pytest.raises(ValueError) as e:
        ask(k, "And then?")
    said = str(e.value)
    assert "even without the loaded files" in said and "the conversation so far about 8" in said and "Start a new conversation" in said
    assert "124,624" in said and "65,536" in said and "Refusing" not in said and "HTTP" not in said
    assert ask(k, "Another one", thread_id="other")["text"] == "Fine."


def test_a_question_that_is_too_long_by_itself(studio, server) -> None:
    k = studio(count=1)
    with pytest.raises(ValueError, match="your question about 8.*saved as a file"):
        ask(k, "word " * 60_000)


def test_a_model_without_room_for_any_question_says_what_helps(studio, server) -> None:
    server.window = server.listed = 66_600  # 1,064 tokens beside the answer
    k = studio(count=2)
    with pytest.raises(ValueError, match="too little room for any question here. Choose another model, or start its server with a larger window"):
        ask(k, "Hello?", tools=True)


@pytest.mark.parametrize("words", [SGLANG, SILENT])
def test_the_coding_agent_goes_on_with_fewer_files(studio, server, words) -> None:
    server.words, server.window = words, 90_000  # far less than the list says
    k = studio()
    events = list(k.run_coding_agent_turn("Look at the saves", max_rounds=2))
    assert server.refused and server.taken and server.taken[-1]["max_tokens"] >= FLOOR
    assert not [e for name, e in events if name == "error"]
    told = [e for name, e in events if name == "context_relief" and e.get("action") == "left_out"]
    assert told and len(there(server.taken[-1])) == 24 - len(set(told[-1]["files"]))


def test_the_coding_agent_says_what_helps_when_nothing_can_leave(studio, server) -> None:
    k = studio(count=1)
    with pytest.raises(ValueError, match="your question about 8.*saved as a file"):
        list(k.run_coding_agent_turn("word " * 60_000, max_rounds=2))


@pytest.mark.parametrize("body, count, answer, listed, window, asked", [
    ("limit 8192, got 12000 tokens (too long)", 11_000, 4_096, None, 8_192, 12_000),
    ("Requested 137,120 tokens, the maximum is 124,624", 71_222, FLOOR, 131_072, 124_624, 71_584),
    ("prompt is too long: 200103 tokens > 199999 maximum", 190_000, 1_000, None, 199_999, 200_103),
    ("Prompt length 5000 is greater than max_seq_len 4096 (tokens)", 4_600, 1_024, 4_096, 4_096, 5_000),
])
def test_numbers_are_found_in_words_that_nobody_has_listed(body, count, answer, listed, window, asked) -> None:
    said = too_long.read(400, body, count, answer, listed)
    assert (said.window, said.asked, said.sure) == (window, asked, True)


@pytest.mark.parametrize("status, body", [
    (400, "Unrecognized request argument supplied: top_k"), (400, "temperature must be at most 2"), (404, "context length 5 tokens"), (500, "context length"),
    (400, "chat_template_kwargs is not permitted"),
])
def test_a_refusal_about_something_else_is_none_about_length(status, body) -> None:
    assert too_long.read(status, body, 1_000, FLOOR, 131_072) is None

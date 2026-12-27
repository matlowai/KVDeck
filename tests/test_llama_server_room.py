"""llama.cpp's server looks only whether the question fits. A model that thinks was cut off after 111 tokens there, with 65,536 wanted (seen with
the real one, December 26, 2026). KVDeck counts before it asks. The server here does the same as the real one, in small."""
from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from kvlink.studio import too_long
from kvlink.studio.adapters import OpenAIFallbackAdapter

from test_question_too_long import FLOOR, LETTERS, LLAMA, Handler, ask, studio, there  # noqa: F401


class Llama(Handler):
    def do_GET(self) -> None:
        srv = self.server
        srv.asked.append(self.path)
        if self.path == "/v1/models":
            return self.reply(200, json.dumps({"data": [{"id": "qwen4", "owned_by": srv.owner, "meta": {"n_ctx_train": 1_048_576}}]}))
        self.reply(200, json.dumps({"default_generation_settings": {"n_ctx": srv.window}})) if self.path == "/props" else self.reply(404, "")

    def do_POST(self) -> None:
        srv, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        srv.asked.append(self.path)
        if self.path == "/apply-template" and srv.counts:
            return self.reply(200, json.dumps({"prompt": "".join(m["content"] for m in body["messages"])}))
        if self.path == "/tokenize" and srv.counts:
            return self.reply(200, json.dumps({"tokens": [1] * int(len(body["content"]) / srv.letters)}))
        if self.path != "/v1/chat/completions":
            return self.reply(404, "")
        a = int(sum(len(m["content"]) for m in body["messages"]) / srv.letters)
        if a >= srv.window:
            srv.refused.append(body)
            return self.reply(400, json.dumps({"error": {"code": 400, "message": LLAMA.format(a=a, w=srv.window), "type": "exceed_context_size_error", "n_prompt_tokens": a, "n_ctx": srv.window}}))
        srv.taken.append({**body, "tokens": a, "room": srv.window - a})
        self.reply(200, f"data: {json.dumps({'choices': [{'delta': {'content': 'Fine.'}, 'finish_reason': 'stop'}]})}\n\ndata: [DONE]\n\n")


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    srv: Any = ThreadingHTTPServer(("127.0.0.1", 0), Llama)
    srv.window, srv.owner, srv.counts, srv.letters, srv.refused, srv.taken, srv.asked = 124_624, "llamacpp", True, LETTERS, [], [], []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def adapter(server: Any, model: str = "qwen4") -> OpenAIFallbackAdapter:
    return OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{server.server_port}", default_model=model)


def send(a: OpenAIFallbackAdapter, letters: int, **how: Any) -> None:
    list(a.stream_completion("qwen4", [{"role": "user", "content": "x" * letters}], **how))


@pytest.mark.parametrize("counts", [True, False])
def test_files_stay_out_so_that_the_answer_has_its_room(studio: Any, server: Any, counts: bool) -> None:  # noqa: F811
    """`counts`: an older server cannot count for us. Then KVDeck's own count of four letters to a token has to do."""
    server.counts = counts
    k = studio()
    first = ask(k, "How are saves stored?")
    sent, out = server.taken[-1], first["receipt"]["without"]
    assert first["text"] == "Fine." and out["why"] == "length" and len(server.taken) == 1
    assert sent["room"] >= (FLOOR if counts else FLOOR * 0.9) and sent["max_tokens"] >= FLOOR
    assert there(sent) == {i for i in range(24) if f"f{i}.py" not in out["files"]} and len(there(sent)) > 10
    if counts:
        assert sent["max_tokens"] <= sent["room"] and sent["room"] < FLOOR + 5_000  # and not more files than needed
    assert ask(k, "And the next one?")["text"] == "Fine."


def test_a_question_that_leaves_no_room_by_itself_is_not_asked(server: Any) -> None:
    with pytest.raises(too_long.TooLongError) as said:
        send(adapter(server), int(100_000 * LETTERS))
    assert not server.taken and "takes 124,624 tokens in all, and 65,536 of them stay free for its answer" in str(said.value) and "has 100,000" in str(said.value)


def test_a_text_with_few_letters_to_a_token_is_counted_and_not_guessed(server: Any) -> None:
    """Numbers, or Chinese: by four letters to a token this one would fit twice."""
    server.letters = 1.2
    with pytest.raises(too_long.TooLongError):
        send(adapter(server), 100_000)
    assert not server.taken


def test_a_short_question_costs_no_counting(server: Any) -> None:
    send(adapter(server), 2_000)
    assert len(server.taken) == 1 and "/tokenize" not in server.asked


def test_other_servers_look_themselves_and_are_not_asked_to_count(server: Any) -> None:
    server.owner = "vllm"
    send(adapter(server), int(100_000 * LETTERS))
    assert len(server.taken) == 1 and not {"/apply-template", "/tokenize"} & set(server.asked)


def test_a_small_window_is_shared_as_after_a_refusal(server: Any) -> None:
    server.window = 32_768
    long = int(30_000 * LETTERS)
    send(adapter(server), long)  # whoever cannot leave anything out gets what there is
    assert server.taken[-1]["max_tokens"] <= 32_768 - 30_000
    with pytest.raises(too_long.TooLongError) as said:
        send(adapter(server), long, can_shorten=True)
    assert "8,192 of them stay free" in str(said.value) and len(server.taken) == 1

"""One very long thought neither ends a run nor drives out what was said and done: of it the end stays, where the decision stands.

CPU only. The real kernel over HTTP to a small pretended server, which refuses what is too long for it as vLLM and llama.cpp do.
"""
from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import kept_texts, thoughts
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel

from test_cut_while_an_answer_is_made import call, lines, studio  # noqa: F401

DECISION = "So it is decided: the option goes before the variable."


class Server:
    """Each step is (what it thinks, what it says or the one call)."""

    def __init__(self, owner: str = "vllm", window: int = 262_144, says: bool = True) -> None:
        self.owner, self.window, self.says, self.model = owner, window, says, "m1"
        self.steps: list[Any] = []
        self.sent: list[dict[str, Any]] = []
        mine = self

        class Answers(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def gives(self, code: int, what: Any) -> None:
                body = json.dumps(what).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self.gives(200, {"object": "list", "data": [{"id": mine.model, "owned_by": mine.owner, **({"max_model_len": mine.window} if mine.says and mine.owner == "vllm" else {})}]})
                elif self.path == "/props" and mine.owner == "llamacpp" and mine.says:
                    self.gives(200, {"default_generation_settings": {"n_ctx": mine.window}})
                else:
                    self.gives(404, {"error": "no"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    return self.gives(404, {"error": "no"})
                mine.sent.append(body)
                size, asks = len(json.dumps(body["messages"])) // 4, int(body.get("max_tokens") or 0)
                if mine.owner == "vllm" and size + asks > mine.window:
                    return self.gives(400, {"error": {"code": 400, "type": "BadRequestError", "message": f"This model's maximum context length is {mine.window} tokens. However, you requested {size + asks} tokens ({size} in the messages, {asks} in the completion). Please reduce the length of the messages or completion."}})
                if mine.owner == "llamacpp" and size > mine.window:
                    return self.gives(400, {"error": {"code": 400, "type": "exceed_context_size_error", "message": f"request ({size} tokens) exceeds the available context size ({mine.window} tokens), try increasing it", "n_prompt_tokens": size, "n_ctx": mine.window}})
                thinks, does = mine.steps.pop(0) if mine.steps else ("", "Done.")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                said = [{"reasoning_content": thinks[i : i + 4_000]} for i in range(0, len(thinks), 4_000)]
                said.append({"content": does} if isinstance(does, str) else {"tool_calls": [{"index": 0, "id": f"c{len(mine.sent)}", "type": "function", "function": {"name": does["name"], "arguments": json.dumps(does["arguments"])}}]})
                for delta in said:
                    self.wfile.write(f"data: {json.dumps({'model': mine.model, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n".encode())
                self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop' if isinstance(does, str) else 'tool_calls'}]})}\n\ndata: [DONE]\n\n".encode())

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_port}"

    def __enter__(self) -> "Server":
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a: Any) -> None:
        self._http.shutdown()
        self._http.server_close()

    def kernel(self, tmp_path: Path, knows: str = "m1") -> StudioKernel:
        (tmp_path / "ws").mkdir()
        for i in range(4):
            (tmp_path / f"ws/f{i}.txt").write_text(f"FILE{i} {words(700, i)} END{i}\n")
        return StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url=self.url, default_model=knows), state_dir=tmp_path / "state")

    def said(self, i: int = -1) -> str:
        return json.dumps(self.sent[i]["messages"], ensure_ascii=False)


def words(n: int, seed: Any) -> str:
    r = random.Random(str(seed))
    return " ".join(f"{r.choice('alpha beta gamma delta river stone cloud paper light seven copper'.split())}{r.randrange(10**4)}" for _ in range(n))


SIZES = pytest.mark.parametrize("window, tokens", [(131_072, 35_000), (131_072, 58_000), (262_144, 100_000), (65_537, 45_000), (40_961, 30_000), (32_768, 7_000), (32_768, 30_000)])
OWNERS = pytest.mark.parametrize("owner", ["vllm", "llamacpp"])


@OWNERS
@SIZES
def test_in_a_run(tmp_path: Path, owner: str, window: int, tokens: int) -> None:
    with Server(owner, window) as s:
        k = s.kernel(tmp_path)
        s.steps = [("short", call("read_file", path=f"f{i}.txt")) for i in range(3)] + [(f"{words(tokens * 4 // 10, 'b')} {DECISION}", call("read_file", path="f3.txt")), ("", call("list_files")), ("", "Done.")]
        events = list(k.run_coding_agent_turn("Do it.", auto_approve_writes=True, auto_approve_commands=True))
        k.close()
        last = s.said()
        assert events[-1][1]["ok"] and not s.steps
        assert all(f"END{i}" in last for i in range(4)) and "FOLDED" not in last and DECISION in last  # nothing of the talk has left for it
        assert s.sent[-1]["max_tokens"] > window // 4
        told = [line for line in lines(events) if "no room for all that the model thought" in line]
        assert (not told or told[-1] == thoughts.told_end()) and len(told) == len(set(told)) and not any("themselves do" in line for line in told)


@pytest.mark.parametrize("says", [True, False])
@OWNERS
@SIZES
def test_in_one_answer_of_the_chat(tmp_path: Path, owner: str, says: bool, window: int, tokens: int) -> None:
    with Server(owner, window, says) as s:
        k = s.kernel(tmp_path)
        s.steps = [("a", call("read_workspace_file", path="f0.txt")), (f"{words(tokens * 4 // 10, 'b')} {DECISION}", call("read_workspace_file", path="f1.txt")), ("", call("read_workspace_file", path="f2.txt")), ("", "Done.")]
        events = list(k.stream_chat("Do it.", context_mode="legacy"))
        k.close()
        assert events[-1][1]["ok"] and events[-1][1]["turn"]["assistant"].endswith("Done.") and not s.steps
        assert all(f"END{i}" in s.said() for i in range(3))
        assert s.sent[-1]["max_tokens"] > window // 4 or not says and owner == "llamacpp"  # that one names its window only when it refuses


@OWNERS
@pytest.mark.parametrize("tokens", [58_000, 120_000])
def test_in_a_run_in_the_linear_mode(tmp_path: Path, owner: str, tokens: int) -> None:
    with Server(owner, 131_072) as s:
        k = s.kernel(tmp_path)
        s.steps = [("short", call("read_file", path=f"f{i}.txt")) for i in range(3)] + [(f"{words(tokens * 4 // 10, 'b')} {DECISION}", call("read_file", path="f3.txt")), ("", "Done.")]
        events = list(k.run_coding_agent_turn("Do it.", context_mode="legacy", auto_approve_writes=True, auto_approve_commands=True))
        k.close()
        assert events[-1][1]["ok"] and not s.steps and all(f"END{i}" in s.said() for i in range(4)) and DECISION in s.said()
        assert (thoughts.told_end() in lines(events)) == (tokens > 100_000)  # the shorter one has room there


@pytest.mark.parametrize("ask", ["agent", "chat"])
def test_behind_stored_files_the_same(studio: Any, ask: str) -> None:  # noqa: F811
    from kvlink.studio.too_long import Said, TooLongError
    from test_cut_while_an_answer_is_made import works
    from test_thinking_stays import ThinksWithBricks, chat

    big = f"{words(20_000, 'b')} {DECISION}"
    k = studio((big, [call("list_workspace_files" if ask == "chat" else "list_files")]), ("", "Done."), kind=ThinksWithBricks)
    k.adapter.supports_brick_ids = True
    k.mount_file("memo.md")
    real, refused = k.adapter.stream_completion, []

    def refuses(*, messages: Any, brick_ids: Any = None, **kw: Any) -> Any:
        if len(json.dumps(messages)) > 100_000:
            refused.append(bool(brick_ids))
            raise TooLongError(Said(window=9, asked=9), 9, 9)
        yield from real(messages=messages, brick_ids=brick_ids, **kw)

    k.adapter.stream_completion = refuses
    events = chat(k, "kv_os") if ask == "chat" else works(k, "kv_os", {})
    assert events[-1][1]["ok"] and refused == [True] and DECISION in k.adapter.said() and thoughts.LAST_PART_KEPT.strip() in k.adapter.said()
    assert thoughts.told_end() in lines(events)


def test_the_end_of_a_thought() -> None:
    text = thoughts.kept(f"{words(5_000, 1)}\n{DECISION}", {"a.py"}, set(), 5.0, 3)
    less = thoughts.shorter(text, 3_000)
    assert less.startswith(thoughts.LAST_PART_KEPT) and less.endswith(DECISION) and len(less) < 3_200
    assert isinstance(less, kept_texts.Kept) and less.sources == text.sources and less.what == text.what  # it goes through the same door
    again = thoughts.shorter(less, 1_000)
    assert again.count(thoughts.LAST_PART_KEPT.strip()) == 1 and again.endswith(DECISION)
    assert thoughts.shorter("short", 1_000) == "" and thoughts.shorter(text, 10) == ""

"""An agent's tool calls reach Claude and Gemini as calls, with their results, and never break a request.

Groundwork: no program of KVDeck sends such messages to these two services yet. Studio's agent writes them but uses other
adapters; the terminal's agent uses these adapters but writes calls and results as text. Here Studio's agent loop is put
together with them by hand and runs against a small HTTP server on this computer that speaks each provider's own stream and
refuses what the provider's documentation says it refuses. No network, no GPU.
`tests/test_cloud_first_question.py` and `tests/test_cloud_trouble.py` use the same servers.
"""
from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
import urllib.error
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, OpenAIFallbackAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import StudioKernel

STRICT = "claude-opus-5-6"  # checks that nothing in front of its thinking has changed
OLDER = "claude-opus-4-6"  # does not
GEMINI = "gemini-3.8-flash"
THINKING = ("thinking", "redacted_thinking")


# The models that the servers have, with the most output tokens that each allows.
CLAUDE_MODELS = {
    **dict.fromkeys(("claude-sonnet-5-6", "claude-opus-5-6", "claude-opus-5", "claude-opus-4-7", "claude-opus-4-6"), 128_000),
    "claude-haiku-4-5": 64_000, "claude-opus-4-5-20251101": 64_000,
}
GEMINI_MODELS = dict.fromkeys(("gemini-3.8-flash", "gemini-2.5-flash-lite"), 65_536)


class Refused(Exception):
    """What the real service answers with an error, mostly with status 400."""

    def __init__(self, why: str, status: int = 400) -> None:
        super().__init__(why)
        self.status = status


def need(ok: Any, why: str, status: int = 400) -> None:
    if not ok:
        raise Refused(why, status)


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"call": name, "args": args}


# --- Claude ---


class Claude:
    """`POST /v1/messages`, after the pages on tool use, thinking and the prefix check of platform.claude.com."""

    def __init__(self) -> None:
        self.sealed: dict[str, dict[str, Any]] = {}  # signature -> what it is bound to
        self.runs: dict[str, list[dict[str, Any]]] = {}  # first signature of a reply -> its thinking blocks
        self.got_back: list[int] = []  # thinking blocks in each request
        self.models = dict(CLAUDE_MODELS)
        self.stop: dict[str, Any] = {}  # another end than the usual one

    @staticmethod
    def version(model: str) -> tuple[int, int]:
        major, minor = re.fullmatch(r"claude-[a-z]+-(\d)(?:-(\d))?", model).groups()  # type: ignore[union-attr]
        return int(major), int(minor or 0)

    @staticmethod
    def before(body: dict[str, Any], message: int, block: Optional[int]) -> str:
        """All that stands before a block, without thinking and cache marks, as the service compares it."""
        def bare(blocks: Any) -> Any:
            return [{k: v for k, v in b.items() if k != "cache_control"} for b in blocks if b["type"] not in THINKING]

        earlier = [[m["role"], m["content"] if isinstance(m["content"], str) else bare(m["content"])] for m in body["messages"][:message]]
        own = bare(body["messages"][message]["content"][:block]) if block else []
        return json.dumps([bare(body.get("system") or []), body.get("tools") or [], earlier, own], sort_keys=True)

    def check(self, body: dict[str, Any]) -> None:
        need(body["model"] in self.models, f"model: {body['model']}", 404)
        most = self.models[body["model"]]
        need(body["max_tokens"] <= most, f"max_tokens: {body['max_tokens']} > {most}, which is the maximum allowed number of output tokens for {body['model']}")
        need(not {"temperature", "top_p", "top_k"} & set(body), "sampling parameters")
        need((body.get("tool_choice") or {}).get("type", "auto") in ("auto", "none"), 'tool_choice: type "tool" and "any" are not supported for this model.')
        version = self.version(body["model"])
        kind = (body.get("thinking") or {}).get("type")
        need(kind != "enabled" or version <= (4, 6), '"thinking.type.enabled" is not supported for this model.')
        need(kind != "adaptive" or version >= (4, 6), "adaptive thinking is not supported on this model")
        messages = body["messages"]
        need(messages and messages[0]["role"] == "user", "first message must use the user role")
        need(messages[-1]["role"] == "user" or version < (4, 6), "This model does not support assistant message prefill.")
        for tool in body.get("tools") or []:
            need(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", tool["name"]), "tools.name: pattern")
        ids: set[str] = set()
        open_calls: list[str] = []
        for at, m in enumerate(messages):
            where = f"messages.{at}"
            need(m["role"] in ("user", "assistant"), f"{where}.role")
            content = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"]
            need(content, f"{where}: all messages must have non-empty content")
            results = [b for b in content if b["type"] == "tool_result"]
            need(sorted(open_calls) == sorted(b["tool_use_id"] for b in results),
                 f"{where}: `tool_use` ids were found without `tool_result` blocks immediately after, or the other way round")
            need(content[: len(results)] == results, f"{where}: tool_result blocks must come first")
            open_calls = []
            for b in content:
                if b["type"] == "text":
                    need(b["text"].strip(), f"{where}: text content blocks must be non-empty")
                elif b["type"] == "tool_result":
                    need(m["role"] == "user", f"{where}: tool_result in an assistant message")
                    need(not b.get("is_error") or b.get("content"), f"{where}: content cannot be empty if `is_error` is true")
                elif b["type"] == "tool_use":
                    need(m["role"] == "assistant", f"{where}: tool_use in a user message")
                    need(re.fullmatch(r"[a-zA-Z0-9_-]+", b["id"]), f"{where}.id: pattern")
                    need(b["id"] not in ids, f"{where}: `tool_use` ids must be unique")
                    need(1 <= len(b["name"]) <= 200, f"{where}.name")
                    need(isinstance(b["input"], dict), f"{where}.input: Input should be a valid dictionary")
                    ids.add(b["id"])
                    open_calls.append(b["id"])
                else:
                    need(b["type"] in THINKING, f"{where}: {b['type']}")
            need(not (set(b["type"] for b in content) & {"tool_use", "tool_result"}) or body.get("tools"), f"{where}: tools: Field required")
        need(not open_calls, "`tool_use` ids were found without `tool_result` blocks immediately after")
        self.check_thinking(body, version)

    def check_thinking(self, body: dict[str, Any], version: tuple[int, int]) -> None:
        last = None
        count = 0
        for at, m in enumerate(body["messages"]):
            blocks = m["content"] if isinstance(m["content"], list) else []
            run = [b for b in blocks if b["type"] in THINKING]
            if not run:
                continue
            count += len(run)
            need(m["role"] == "assistant", "thinking blocks may only be in `assistant` messages")
            seal = run[0].get("signature") or run[0].get("data")
            need(seal in self.runs, f"messages.{at}: Invalid `signature` in `thinking` block")
            need(run == self.runs[seal], "`thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified.")
            bound = self.sealed[seal]
            assert bound["model"] == body["model"], "the adapter has mixed up two models"
            if version > (5, 0):
                same = bound["before"] == self.before(body, at, blocks.index(run[0])) and (last is None or bound["last"] == last)
                need(same, f"messages.{at}: Invalid `signature` in `thinking` block. The block is bound to a different conversation.")
            last = run[-1].get("signature") or run[-1].get("data")
        self.got_back.append(count)

    def reply(self, body: dict[str, Any], parts: list[Any]) -> list[dict[str, Any]]:
        """`parts`: calls and text, in front of them an empty thinking block, as newer models send it, and a redacted one."""
        seals = [uuid.uuid4().hex, uuid.uuid4().hex]
        thought = [{"type": "thinking", "thinking": "", "signature": seals[0]}, {"type": "redacted_thinking", "data": seals[1]}]
        earlier = [b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"] if b["type"] in THINKING]
        last = (earlier[-1].get("signature") or earlier[-1].get("data")) if earlier else None
        self.runs[seals[0]] = thought
        self.sealed[seals[0]] = {"model": body["model"], "before": self.before(body, len(body["messages"]), None), "last": last}
        events: list[dict[str, Any]] = [{"type": "message_start", "message": {"usage": {"input_tokens": 10}}}]
        events += [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": seals[0]}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": thought[1]},
            {"type": "content_block_stop", "index": 1},
        ]
        for i, part in enumerate(parts, 2):
            if isinstance(part, str):
                start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": part}
            else:
                start = {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:20]}", "name": part["call"], "input": {}}
                delta = {"type": "input_json_delta", "partial_json": part.get("raw", json.dumps(part["args"]))}
            events += [{"type": "content_block_start", "index": i, "content_block": start},
                       {"type": "content_block_delta", "index": i, "delta": delta}, {"type": "content_block_stop", "index": i}]
        stop = "tool_use" if any(isinstance(p, dict) for p in parts) else "end_turn"
        if not body.get("stream"):
            texts = [{"type": "text", "text": p} for p in parts]
            return [{"type": "message", "role": "assistant", "content": [*thought, *texts], "stop_reason": stop, "stop_details": None,
                     "usage": {"input_tokens": 10, "output_tokens": 5}, **self.stop}]
        return [*events, {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 5}}, {"type": "message_stop"}]


# --- Gemini ---


class Gemini:
    """`streamGenerateContent`, after the pages on function calling and thought signatures of ai.google.dev."""

    def __init__(self) -> None:
        self.signed: dict[str, Any] = {}
        self.got_back: list[int] = []  # real signatures in each request
        self.models = dict(GEMINI_MODELS)

    def check(self, body: dict[str, Any]) -> None:
        need(body["model"] in self.models, f"models/{body['model']} is not found for API version v1beta, or is not supported for generateContent.", 404)
        most, asked = self.models[body["model"]], body["generationConfig"]["maxOutputTokens"]
        need(asked <= most, f"Unable to submit request because it has a maxOutputTokens value of {asked} but the supported range is from 1 (inclusive) to {most + 1} (exclusive).")
        contents = body["contents"]
        need(contents and contents[-1]["role"] == "user", "the last turn may not be one of the model")
        waiting: list[dict[str, Any]] = []
        real = 0
        for at, c in enumerate(contents):
            need(c["role"] in ("user", "model") and c["parts"], f"contents[{at}]")
            need(at == 0 or contents[at - 1]["role"] != c["role"], f"contents[{at}]: roles must alternate")
            answers = [p["functionResponse"] for p in c["parts"] if "functionResponse" in p]
            need(len(answers) == len(waiting), "the number of function response parts is not that of the function call parts of the turn before")
            need([(a["name"], a.get("id")) for a in answers] == [(w["name"], w.get("id")) for w in waiting], "name and id must match the call")
            for a in answers:
                need(isinstance(a["response"], dict), "function_response.response")
            need(not answers or len(answers) == len(c["parts"]), "instructions belong into the function response, not beside it")
            waiting = []
            for p in c["parts"]:
                kinds = set(p) - {"thoughtSignature"}
                need(len(kinds) == 1 and kinds <= {"text", "functionCall", "functionResponse"}, f"part {sorted(p)}")
                need("text" not in p or p["text"].strip(), "empty text")
                if "functionCall" not in p:
                    continue
                fc = p["functionCall"]
                need(c["role"] == "model" and at > 0, "a function call comes after a turn of the user")
                need(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", fc["name"]) and isinstance(fc["args"], dict), "function_call")
                given = p.get("thoughtSignature")
                need(waiting or given or body["model"] == "gemini-2.5-flash-lite", f"Function call {fc['name']} in the {at}. content block is missing a thought_signature")
                if given and given != "skip_thought_signature_validator":
                    need(self.signed.get(given) == [body["model"], fc], "Thought signature is not valid")
                    real += 1
                waiting.append(fc)
            need(not waiting or body.get("tools"), "function calls without tools")
        self.got_back.append(real)

    ids = True

    def reply(self, body: dict[str, Any], parts: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        first = True
        for part in parts:
            if isinstance(part, str):
                out.append({"text": part})
                continue
            fc = {"name": part["call"], "args": part["args"], **({"id": uuid.uuid4().hex[:8]} if self.ids else {})}
            out.append({"functionCall": fc})
            if first:  # of calls side by side only the first has one
                seal = uuid.uuid4().hex
                self.signed[seal] = [body["model"], fc]
                out[-1]["thoughtSignature"] = seal
                first = False
        rows = [{"candidates": [{"content": {"role": "model", "parts": [p]}}]} for p in out]
        return [*rows, {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}}]


class OpenAI:
    """Any local model earlier in the talk. Its ids are of a kind that Claude does not take, and the same in every reply."""

    def check(self, body: dict[str, Any]) -> None:
        pass

    def reply(self, body: dict[str, Any], parts: list[Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i, part in enumerate(parts):
            delta = {"content": part} if isinstance(part, str) else {"tool_calls": [
                {"index": i, "id": f"functions.{part['call']}:{i}", "function": {"name": part["call"], "arguments": json.dumps(part["args"])}}]}
            rows.append({"choices": [{"index": 0, "delta": delta}]})
        return [*rows, {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]


class Service:
    """One port for all three. `replies` are given one after the other, to whoever asks."""

    def __init__(self) -> None:
        self.claude, self.gemini, self.openai = Claude(), Gemini(), OpenAI()
        self.replies: list[list[Any]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.refused: list[str] = []
        self.keys: list[Optional[str]] = []  # that came with each request
        self.always: Optional[tuple[int, bytes]] = None  # status and body for every request
        self.edit_rows: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] = lambda rows: rows
        self.object_to: Callable[[dict[str, Any]], Optional[str]] = lambda body: None
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return None

            def do_GET(self) -> None:
                self.send_error(404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])), parse_constant=lambda c: 1 / 0)
                if self.path == "/v1/messages":
                    who: Any = service.claude
                elif ":streamGenerateContent" in self.path:
                    who = service.gemini
                    body["model"] = self.path.split("/models/")[1].split(":")[0]
                else:
                    who = service.openai
                service.requests.append((type(who).__name__, body))
                service.keys.append(self.headers.get("x-api-key") or self.headers.get("x-goog-api-key"))
                if service.always:
                    self.send_response(service.always[0])
                    self.send_header("Content-Length", str(len(service.always[1])))
                    self.end_headers()
                    self.wfile.write(service.always[1])
                    return
                try:
                    if why := service.object_to(body):
                        raise Refused(why)
                    who.check(body)
                    rows = who.reply(body, service.replies.pop(0))
                except Refused as e:
                    service.refused.append(str(e))
                    kind = {400: "invalid_request_error", 404: "not_found_error"}[e.status]
                    said = json.dumps({"type": "error", "error": {"type": kind, "message": str(e)}}).encode()
                    if who is service.gemini:
                        status = {400: "INVALID_ARGUMENT", 404: "NOT_FOUND"}[e.status]
                        said = json.dumps({"error": {"code": e.status, "message": str(e), "status": status}}).encode()
                    self.send_response(e.status)
                    self.send_header("Content-Length", str(len(said)))
                    self.end_headers()
                    self.wfile.write(said)
                    return
                self.send_response(200)
                if who is service.claude and not body.get("stream"):
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(rows[0]).encode())
                    return
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"".join(b"data: " + json.dumps(r).encode() + b"\n\n" for r in service.edit_rows(rows)))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class CloudCase(unittest.TestCase):
    def setUp(self) -> None:
        td = tempfile.TemporaryDirectory(prefix="kvdeck_cloud_tools_")
        self.addCleanup(td.cleanup)
        self.ws, self.state = Path(td.name) / "ws", Path(td.name) / "state"
        self.ws.mkdir()
        (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")
        (self.ws / "other.py").write_text("B = 1\n", encoding="utf-8")
        self.service = Service()
        self.addCleanup(self.service.close)

    def adapter(self, model: str) -> Any:
        kind = AnthropicAdapter if model.startswith("claude") else GeminiAdapter if model.startswith("gemini") else OpenAIFallbackAdapter
        return kind(base_url=self.service.url, api_key="none", default_model=model)

    def runner(self, model: str, **kw: Any) -> CodingAgentRunner:
        kernel = StudioKernel(workspace_root=self.ws, adapter=self.adapter(model), state_dir=self.state)
        self.addCleanup(kernel.time_machine.close)
        return CodingAgentRunner(kernel, model_id=model, auto_approve_writes=True, auto_approve_commands=True, **kw)

    def go(self, runner: CodingAgentRunner, replies: list[list[Any]], at: Callable[[str, dict[str, Any]], None] = lambda n, p: None):
        self.service.replies = list(replies)
        events = []
        for name, payload in runner.run("Set A to 2 in words.py"):
            events.append((name, payload))
            at(name, payload)
        self.assertEqual(self.service.refused, [])
        return events

    def ask(self, adapter: Any, model: str, messages: list[dict[str, Any]], tools: Any) -> list[dict[str, Any]]:
        self.service.replies = [["Good."]]
        out = list(adapter.stream_completion(model_id=model, messages=messages, tools=tools))
        self.assertEqual(self.service.refused, [])
        return out

    def last(self) -> list[dict[str, Any]]:
        body = self.service.requests[-1][1]
        return body.get("messages") or body["contents"]


THREE_STEPS = [
    ["I look first.", call("read_file", path="words.py"), call("read_file", path="other.py")],
    [call("edit_file", path="words.py", old_text="A = 7", new_text="A = 2")],  # there is no such line
    [call("edit_file", path="words.py", old_text="A = 1", new_text="A = 2")],
    ["A is now 2."],
]


class TestTheAgent(CloudCase):
    def test_claude_three_steps(self) -> None:
        for model in (STRICT, OLDER, "claude-opus-5", "claude-haiku-4-5"):
            with self.subTest(model):
                (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")
                self.service.claude.got_back.clear()
                done = self.go(self.runner(model), THREE_STEPS)[-1][1]
                self.assertTrue(done["ok"])
                self.assertEqual((self.ws / "words.py").read_text(encoding="utf-8"), "A = 2\n")
                question, first, read, second, missed, third, made = self.last()
                self.assertIn("Set A to 2", question["content"])
                self.assertEqual([b["type"] for b in first["content"]], [*THINKING, "text", "tool_use", "tool_use"])
                self.assertEqual([b["input"] for b in first["content"][3:]], [{"path": "words.py"}, {"path": "other.py"}])
                self.assertEqual([b["tool_use_id"] for b in read["content"]], [b["id"] for b in first["content"][3:]])
                self.assertIn("A = 1", read["content"][0]["content"])
                self.assertIn("B = 1", read["content"][1]["content"])
                self.assertEqual([b.get("is_error") for m in (read, missed, made) for b in m["content"]], [None, None, True, None])
                self.assertEqual(second["content"][-1]["input"]["old_text"], "A = 7")
                self.assertEqual(self.service.claude.got_back, [0, 2, 4, 6])

    def test_gemini_three_steps(self) -> None:
        for ids in (True, False):  # 2.5 gave no ids
            with self.subTest(ids=ids):
                (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")
                self.service.gemini.ids = ids
                self.service.gemini.got_back.clear()
                done = self.go(self.runner(GEMINI), THREE_STEPS)[-1][1]
                self.assertTrue(done["ok"])
                _, first, read, second, missed, third, made = self.last()
                self.assertEqual([p["functionCall"]["args"] for p in first["parts"][1:]], [{"path": "words.py"}, {"path": "other.py"}])
                self.assertEqual("id" in first["parts"][1]["functionCall"], ids)
                self.assertIn("B = 1", read["parts"][1]["functionResponse"]["response"]["output"])
                self.assertEqual(list(missed["parts"][0]["functionResponse"]["response"]), ["error"])
                self.assertEqual(list(made["parts"][0]["functionResponse"]["response"]), ["output"])
                self.assertEqual(self.service.gemini.got_back, [0, 1, 2, 3])

    def test_a_failed_command_is_marked(self) -> None:
        for model in (STRICT, GEMINI):
            for command, failed in (("exit 3", True), ("echo exit=1", False)):
                with self.subTest(model=model, command=command):
                    self.go(self.runner(model), [[call("run_command", command=command)], ["Done."]])
                    said = json.dumps(self.last()[-1])
                    self.assertEqual('"is_error": true' in said or '"error":' in said, failed, said)

    def test_a_tool_that_does_not_exist(self) -> None:
        # The call stays in the history though no such tool is declared.
        for model in (STRICT, GEMINI):
            with self.subTest(model):
                self.go(self.runner(model), [[call("look_around", x=1)], ["Then not."]])
                self.assertIn("Unknown tool", json.dumps(self.last()[-1]))

    def test_a_notice_between_a_call_and_its_result(self) -> None:
        # One call that KVDeck can read and one it cannot: it says so before the tool has answered.
        broken = '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>'
        for model in (STRICT, GEMINI):
            with self.subTest(model):
                runner = self.runner(model)
                self.go(runner, [[broken, call("read_file", path="words.py")], ["Done."]])
                self.assertEqual([m["role"] for m in runner.policy.session_tail][:3], ["assistant", "user", "tool"])
                text = json.dumps(self.last()[-1])
                self.assertLess(text.index("A = 1"), text.index("TOOL_PARSE_ERROR"))

    def test_a_stopped_run(self) -> None:
        for model in (STRICT, OLDER, GEMINI):
            with self.subTest(model):
                runner = self.runner(model)
                started = []

                def stop(name: str, payload: dict[str, Any]) -> None:
                    if name == "tool_call":
                        started.append(payload)
                        if len(started) == 2:
                            runner.abort()

                self.go(runner, [THREE_STEPS[0]], stop)
                self.assertEqual([m["role"] for m in runner.policy.session_tail], ["assistant", "tool"])  # two calls, one result
                runner.policy.apply_amendment("Go on.")
                self.ask(runner.kernel.adapter, model, runner.policy.compose().messages, runner.policy.openai_tools)
                said = json.dumps(self.last()[-1])
                self.assertEqual(said.count("There is no result for this call"), 1)
                self.assertIn("A = 1", said)

    def test_a_shortened_history(self) -> None:
        # Long results, so KVDeck folds old steps into notes. Where a notice stood between a long call and its result, only
        # the call is folded and the result stays behind.
        (self.ws / "long.py").write_text("X = 'some words to fill the line'\n" * 300, encoding="utf-8")
        broken = '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>'
        steps: list[list[Any]] = [
            [broken, call("write_file", path="new.py", content="Y = 2\n" * 200)] if i == 1
            else [call("read_file", path="long.py", start_line=1 + i, end_line=200 + i)] for i in range(14)
        ]
        for model in (STRICT, OLDER, GEMINI):
            with self.subTest(model):
                (self.service.gemini if model == GEMINI else self.service.claude).got_back.clear()
                runner = self.runner(model, compact_high_water=9000, compact_scope="tail")
                self.go(runner, [*steps, ["Done."]])
                self.assertTrue(runner.policy._folded_step_notes)
                self.assertLess(len(self.last()), 2 * len(steps))
                self.assertIn("Result of an earlier call of write_file", json.dumps(self.last()))
                back = (self.service.gemini if model == GEMINI else self.service.claude).got_back
                self.assertGreater(max(back), 2)
                self.assertGreater(sum(back[-3:]), 0)  # right after a cut there may be none, then again

    def test_another_model_goes_on(self) -> None:
        for first, then in (("local", STRICT), ("local", GEMINI), (STRICT, GEMINI), (GEMINI, STRICT), (STRICT, OLDER), (OLDER, STRICT)):
            with self.subTest(first=first, then=then):
                (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")
                runner = self.runner(first)
                one, two = runner.kernel.adapter, self.adapter(then)
                results = []

                def swap(name: str, payload: dict[str, Any]) -> None:
                    results.append(name) if name == "tool_result" else None
                    if len(results) in (3, 4):  # after the second step, and back after the third
                        runner.kernel.adapter, runner.model_id = (two, then) if len(results) == 3 else (one, first)

                done = self.go(runner, THREE_STEPS, swap)[-1][1]
                self.assertTrue(done["ok"])
                self.assertEqual((self.ws / "words.py").read_text(encoding="utf-8"), "A = 2\n")
                history = self.service.requests[-2][1]
                turns = history.get("messages") or history["contents"]
                self.assertEqual(len(turns), 5)  # the question, two steps, two answers

    def test_a_second_try_begins_with_the_first(self) -> None:
        # What `second_try` puts behind the question: calls that no model of this request has made.
        from kvlink.studio import second_try

        class Test:
            command, output = "pytest -q", "1 failed"

            class result:
                failed = 1

        for model in (STRICT, GEMINI):
            with self.subTest(model):
                runner = self.runner(model)
                runner.policy.start_request("Set A to 2 in words.py")
                second_try.show_first_try(runner, [{"name": "edit_file", "arguments": {"path": "words.py", "old_text": "A", "new_text": "B"}}], Test())  # type: ignore[arg-type]
                self.ask(runner.kernel.adapter, model, runner.policy.compose().messages, runner.policy.openai_tools)
                self.assertIn("1 failed", json.dumps(self.last()[-1]))


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "", "parameters": {"type": "object", "properties": {}}}}]


def said(*calls: tuple[str, str, Any], text: str = "") -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": [
        {"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]}


def result(call_id: str, text: str, name: str = "read_file") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": text}


class TestOddHistories(CloudCase):
    def both(self, messages: list[dict[str, Any]], tools: Any = TOOLS) -> dict[str, list[dict[str, Any]]]:
        out = {}
        for model in (STRICT, "claude-haiku-4-5", GEMINI, "gemini-2.5-flash-lite"):
            with self.subTest(model):
                self.ask(self.adapter(model), model, [{"role": "system", "content": "S"}, *messages], tools)
                out[model] = self.last()
        return out

    def test_arguments_that_are_no_object(self) -> None:
        raw = ['{"path": "a', "", "[1]", '{"x": NaN}', {"path": "b"}, None]
        got = self.both([{"role": "user", "content": "Hi"}, said(*((f"c{i}", "read_file", r) for i, r in enumerate(raw))),
                         *(result(f"c{i}", "ok") for i in range(len(raw)))])
        want = [{"_raw_arguments": '{"path": "a'}, {}, {"value": [1]}, {"x": "NaN"}, {"path": "b"}, {}]
        self.assertEqual([b["input"] for b in got[STRICT][1]["content"]], want)
        self.assertEqual([p["functionCall"]["args"] for p in got[GEMINI][1]["parts"]], want)

    def test_ids_and_names_of_another_kind(self) -> None:
        turn = [said(("functions.read:0", "my.tool/x", "{}"), ("", "read_file", "{}")), result("functions.read:0", "one"), result("", "two")]
        got = self.both([{"role": "user", "content": "Hi"}, *turn, *turn])
        ids = [b["id"] for m in got[STRICT] if m["role"] == "assistant" for b in m["content"]]
        self.assertEqual(ids, ["functions_read_0", "call", "functions_read_0_2", "call_2"])
        self.assertEqual([b["content"] for b in got[STRICT][-1]["content"]], ["one", "two"])

    def test_results_and_calls_without_each_other(self) -> None:
        got = self.both([
            result("gone", "old text"), said(("a", "read_file", "{}"), ("b", "read_file", "{}")), {"role": "user", "content": "A notice"},
            result("b", "B"), result("b", "B again"), result("a", ""), said(("c", "read_file", "{}")),
        ])
        first, _, answers, _, last = got[STRICT]
        self.assertIn("no longer shown]\nold text", first["content"])
        self.assertEqual([(b["type"], b.get("content")) for b in answers["content"][:2]], [("tool_result", None), ("tool_result", "B")])
        self.assertIn("A notice", answers["content"][2]["text"])
        self.assertIn("B again", answers["content"][3]["text"])
        self.assertTrue(last["content"][0]["is_error"])

    def test_no_empty_text_and_no_two_turns_of_one_side(self) -> None:
        got = self.both([
            said(("a", "read_file", "{}"), text="  "), result("a", "A"), {"role": "assistant", "content": ""},
            {"role": "user", "content": ""}, {"role": "user", "content": "One"}, {"role": "assistant", "content": "Yes"},
            said(("b", "read_file", "{}"), text="And"), result("b", "B"), {"role": "user", "content": "Two"}, {"role": "user", "content": "Three"},
        ])
        self.assertEqual([m["role"] for m in got[STRICT]], ["user", "assistant"] * 2 + ["user"])
        self.assertEqual(got[STRICT][0]["content"], "Continue.")
        # What the person says after a run that had stopped does not become part of the file's text.
        self.assertEqual(got[GEMINI][-3]["parts"][0]["functionResponse"]["response"], {"output": "B"})
        self.assertEqual(got[GEMINI][-1]["parts"], [{"text": "Two"}, {"text": "Three"}])

    def test_without_any_tool_calls_become_text(self) -> None:
        got = self.both([{"role": "user", "content": "Hi"}, said(("a", "read_file", '{"path": "x"}')), result("a", "A")], tools=None)
        self.assertEqual(got[STRICT][1]["content"], '[Called read_file with {"path": "x"}]')
        self.assertEqual(got[STRICT][2]["content"], "[Result of read_file]\nA")


class TestWhatIsRemembered(CloudCase):
    def step(self, adapter: Any, model: str, messages: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
        """One round as the agent makes it; the call and a result are put behind `messages`."""
        self.service.replies.append([call("read_file", path="x")])
        events = list(adapter.stream_completion(model_id=model, messages=messages, tools=TOOLS, **kw))
        made = next(e for e in events if e["type"] == "tool_calls")["tool_calls"]
        messages.append(said(*((c["id"], c["name"], json.dumps(c["arguments"])) for c in made)))
        messages.extend(result(c["id"], "X") for c in made)
        return events

    def test_only_while_all_before_it_is_as_it_was(self) -> None:
        for model, after in ((STRICT, [0, 2, 0, 2]), (OLDER, [0, 2, 4, 6])):
            with self.subTest(model):
                adapter, self.service.claude.got_back = self.adapter(model), []
                messages = [{"role": "user", "content": "Hi"}]
                self.step(adapter, model, messages)
                self.step(adapter, model, messages)
                messages[0] = {"role": "user", "content": "Hi there"}
                self.step(adapter, model, messages)
                self.step(adapter, model, messages)  # only what was thought after the change
                self.assertEqual(self.service.refused, [])
                self.assertEqual(self.service.claude.got_back, after)

    def test_no_gap(self) -> None:
        adapter = self.adapter(STRICT)
        messages = [{"role": "user", "content": "Hi"}]
        for _ in range(4):
            self.step(adapter, STRICT, messages)
        del adapter._memory._kept[(STRICT, messages[3]["tool_calls"][0]["id"])]  # the second of four
        self.step(adapter, STRICT, messages)
        self.assertEqual(self.service.refused, [])
        self.assertEqual(self.service.claude.got_back, [0, 2, 4, 6, 4])

    def test_another_adapter_knows_nothing_and_is_still_right(self) -> None:
        for model in (STRICT, OLDER, GEMINI):
            with self.subTest(model):
                messages = [{"role": "user", "content": "Hi"}]
                self.step(self.adapter(model), model, messages)
                self.step(self.adapter(model), model, messages)  # after a restart
                self.assertEqual(self.service.refused, [])

    def test_a_refusal_of_it_is_answered_without_it(self) -> None:
        for model in (STRICT, GEMINI):
            with self.subTest(model):
                self.service.refused.clear()
                adapter = self.adapter(model)
                messages = [{"role": "user", "content": "Hi"}]
                self.step(adapter, model, messages)
                seen = len(self.service.requests)
                strange = lambda b: "Invalid `signature`" if re.search(r'"(thoughtSignature|signature)": "[0-9a-f]{32}"', json.dumps(b)) else None  # noqa: E731
                self.service.object_to = strange
                self.step(adapter, model, messages)
                self.assertEqual((len(self.service.refused), len(self.service.requests) - seen), (1, 2))
                self.service.object_to = lambda body: None

    def test_other_refusals_are_told_with_their_text(self) -> None:
        for model in (STRICT, GEMINI):
            with self.subTest(model):
                self.service.object_to = lambda body: "The signature of the universe is wrong"
                seen = len(self.service.requests)
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.step(self.adapter(model), model, [{"role": "user", "content": "Hi"}])
                self.assertIn(b"universe", e.exception.read())
                self.assertEqual(len(self.service.requests) - seen, 1)

    def test_it_is_bounded_and_shows_nothing(self) -> None:
        from kvlink.studio.adapters import _ReplyMemory

        memory = _ReplyMemory(most=20, most_chars=2000)
        made = lambda i: [{"id": f"c{i}", "given_id": f"c{i}", "name": "t", "arguments": {}}]  # noqa: E731

        def work(n: int) -> None:
            for i in range(200):
                memory.keep("m", made(n * 1000 + i), {"signatures": ["secret"]})
                memory.find("m", made(n * 1000 + i - 3))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(memory), 20)
        self.assertEqual(memory._chars, sum(size for size, _ in memory._kept.values()))
        memory.keep("m", made(1), {"signatures": ["x" * 1900]})
        self.assertLess(len(memory), 20)
        self.assertIsNotNone(memory.find("m", made(1)))
        self.assertIsNone(memory.find("other", made(1)))
        self.assertNotIn("secret", repr(memory))

    def test_events_do_not_show_it(self) -> None:
        for model in (STRICT, GEMINI):
            with self.subTest(model):
                events = json.dumps(self.step(self.adapter(model), model, [{"role": "user", "content": "Hi"}]))
                for seal in (*self.service.claude.runs, *self.service.gemini.signed):
                    self.assertNotIn(seal, events)


class TestThinkingBudget(CloudCase):
    def test_a_budget_only_where_it_is_taken(self) -> None:
        budget = {"type": "enabled", "budget_tokens": 9000}
        for model, want in (("claude-haiku-4-5", budget), (OLDER, budget), ("claude-opus-4-7", {"type": "adaptive"}), (STRICT, {"type": "adaptive"})):
            with self.subTest(model):
                adapter = AnthropicAdapter(base_url=self.service.url, api_key="none", default_model=model, thinking_budget_tokens=9000)
                self.ask(adapter, model, [{"role": "user", "content": "Hi"}], TOOLS)
                self.assertEqual(self.service.requests[-1][1]["thinking"], want)

    def test_names(self) -> None:
        from kvlink.studio.adapters import _claude_version

        for name, want in {
            "claude-3-7-sonnet-20250219": (3, 7), "claude-opus-4-20250514": (4, 0), "claude-sonnet-4-5-20250929": (4, 5),
            "anthropic.claude-opus-4-6-v1:0": (4, 6), "claude-opus-5": (5, 0), "claude-fable-5-1": (5, 1), "my-model": None,
        }.items():
            self.assertEqual(_claude_version(name), want, name)


class TestTheOthers(CloudCase):
    def test_openai_requests_keep_the_agents_own_form(self) -> None:
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}, said(("a:1", "read_file", '{"x": ')), result("a:1", "")]
        self.ask(self.adapter("local"), "local", messages, TOOLS)
        self.assertEqual(self.last(), messages)


if __name__ == "__main__":
    unittest.main()

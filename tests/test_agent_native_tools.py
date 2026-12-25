"""The coding agent sends tools the way each backend can take them, and never calls an unread tool call a success.

The replies are recorded from real servers (Muse Glimmer on SGLang, Qwen4 on Flare), replayed through the real
adapters. No network, no GPU.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from kvlink.studio.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    HeliosAdapter,
    HybridOracleAdapter,
    OpenAIFallbackAdapter,
)
from kvlink.studio.agent_policy import CodingAgentRunner, adapter_sends_native_tools, find_unreadable_tool_call
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter

# Recorded: Muse, asked without a `tools` field, writes its own format into the visible answer.
MUSE_ATEM = (
    "Adding `slugify` to textkit \u2014 first checking the current module and tests."
    "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n"
    "<atem:parameter name=\"path\">textkit/words.py</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
)
MUSE_CUT = MUSE_ATEM[: MUSE_ATEM.index("</atem:parameter>")]  # the same, broken off
MUSE_BARE = (
    "Fixing the even-count median \u2014 inspecting the implementation and its test."
    "<|start|>assistant to=read_file<|message|>path: src/tally.py<|eom|>"
    "<|start|>assistant to=read_file<|message|>path: tests/test_tally.py"
)
QWEN_XML = "<function=read_file>\n<parameter=path>\nsrc/tally.py\n</parameter>\n</function>"


def sse(*deltas: dict[str, Any], finish: str = "stop") -> list[bytes]:
    """The chunk layout both servers stream."""
    rows = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    rows.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    rows.append({"choices": [], "usage": {"prompt_tokens": 1736, "completion_tokens": 135}})
    return [b"data: " + json.dumps(r).encode() + b"\n" for r in rows] + [b"data: [DONE]\n"]


def say(text: str) -> list[bytes]:
    return sse({"role": "assistant", "content": ""}, {"content": text})


def native(name: str, args: dict[str, Any], cid: str = "call_8e7b0377") -> list[bytes]:
    # Flare sends the name first and the arguments in a later chunk.
    return sse(
        {"role": "assistant", "content": ""},
        {"tool_calls": [{"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": ""}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(args)}}]},
        finish="tool_calls",
    )


class _Reply:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines

    def __enter__(self) -> "_Reply":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __iter__(self):
        return iter(self.lines)


class AgentCase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="kvdeck_native_tools_")
        self.addCleanup(self._td.cleanup)
        self.ws = Path(self._td.name) / "ws"
        self.ws.mkdir()
        (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")

    def kernel(self, adapter: Any) -> StudioKernel:
        k = StudioKernel(workspace_root=self.ws, adapter=adapter, state_dir=Path(self._td.name) / "state")
        self.addCleanup(k.time_machine.close)
        return k

    def run_agent(self, replies: list[list[bytes]], *, mode: str = "kv_os", kernel: Any = None, **kw: Any):
        adapter = OpenAIFallbackAdapter(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576)
        k = kernel or self.kernel(adapter)
        sent: list[dict[str, Any]] = []
        queue = list(replies)

        def urlopen(req: Any, timeout: float = 0) -> _Reply:
            sent.append(json.loads(req.data))
            return _Reply(queue.pop(0))

        with mock.patch("kvlink.studio.adapters.urllib.request.urlopen", urlopen):
            runner = CodingAgentRunner(k, mode=mode, model_id="m", auto_approve_writes=True, **kw)
            events = list(runner.run("Set A to 2 in words.py"))
        self.assertEqual(events[-1][0], "done")
        return events[-1][1], sent, events


class TestWhoGetsNativeTools(AgentCase):
    def test_the_adapter_decides_not_its_name(self) -> None:
        url = "http://unused.invalid"
        local = HeliosAdapter(base_url=url)
        for adapter in (
            OpenAIFallbackAdapter(base_url=url),
            AnthropicAdapter(),
            GeminiAdapter(),
            local,
            HybridOracleAdapter(local, OpenAIFallbackAdapter(base_url=url)),
        ):
            with self.subTest(adapter.name):
                self.assertTrue(adapter_sends_native_tools(adapter))

    def test_no_native_tools_when_the_call_cannot_carry_them(self) -> None:
        # llama.cpp's stream call has no `tools` argument, so saying "use the declared tools" would be untrue.
        self.assertFalse(adapter_sends_native_tools(LlamaCppAdapter(base_url="http://unused.invalid")))
        self.assertFalse(adapter_sends_native_tools(object()))

    def test_no_native_tools_when_the_adapter_says_no(self) -> None:
        class Plain(OpenAIFallbackAdapter):
            def capabilities(self) -> dict[str, Any]:
                return {**super().capabilities(), "supports_native_tool_calls": False}

            capability = None  # type: ignore[assignment]

        self.assertFalse(adapter_sends_native_tools(Plain(base_url="http://unused.invalid")))

    def test_an_adapter_that_says_nothing(self) -> None:
        class Named:
            def stream_completion(self, *, tools: Any = None) -> None: ...

        class CatchAll:
            def stream_completion(self, **kwargs: Any) -> None: ...

        self.assertTrue(adapter_sends_native_tools(Named()))
        self.assertFalse(adapter_sends_native_tools(CatchAll()))

    def test_text_backend_gets_tools_but_no_brick_prompt(self) -> None:
        k = self.kernel(OpenAIFallbackAdapter(base_url="http://unused.invalid", max_model_len=1_048_576))
        p = CodingAgentRunner(k, mode="kv_os").policy
        self.assertTrue(p._use_native_tools)
        self.assertFalse(p._tools_in_bricks)
        self.assertNotIn("<tools>", p._brick_sys_prompt)
        self.assertIsNone(k._default_brick_system_prompt)

    def test_brick_backend_still_writes_tools_into_t0(self) -> None:
        k = self.kernel(HeliosAdapter(base_url="http://unused.invalid"))
        p = CodingAgentRunner(k, mode="kv_os").policy
        self.assertTrue(p._tools_in_bricks)
        self.assertIn("<tools>", p._brick_sys_prompt)
        self.assertEqual(k._default_brick_system_prompt, p._brick_sys_prompt)


class TestRuns(AgentCase):
    EDIT = {"path": "words.py", "old_text": "A = 1", "new_text": "A = 2"}

    def test_native_edit_then_finish(self) -> None:
        done, sent, _ = self.run_agent([native("edit_file", self.EDIT), say("A is now 2.")])
        self.assertTrue(done["ok"])
        self.assertEqual((self.ws / "words.py").read_text(encoding="utf-8"), "A = 2\n")
        self.assertIn("edit_file", [t["function"]["name"] for t in sent[0]["tools"]])
        self.assertNotIn("<tool_call>", sent[0]["messages"][0]["content"])
        call, result = sent[1]["messages"][-2:]
        self.assertEqual((call["role"], result["role"]), ("assistant", "tool"))
        self.assertEqual(call["tool_calls"][0]["id"], result["tool_call_id"])

    def test_request_and_tools_survive_mounted_files(self) -> None:
        k = self.kernel(OpenAIFallbackAdapter(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576))
        for n in ("one.py", "two.py"):
            (self.ws / n).write_text("X = 1\n" * 300, encoding="utf-8")
            k.mount_file(n)
        done, sent, _ = self.run_agent([say("Nothing to do.")], kernel=k)
        self.assertTrue(done["ok"])
        text = json.dumps(sent[0]["messages"])
        self.assertIn("Set A to 2 in words.py", text)
        self.assertTrue(sent[0]["tools"])
        self.assertNotIn("<tools>", text)

    def test_unreadable_call_is_retried_and_can_recover(self) -> None:
        for text in (MUSE_CUT, MUSE_BARE):
            with self.subTest(text[:30]):
                (self.ws / "words.py").write_text("A = 1\n", encoding="utf-8")
                done, sent, events = self.run_agent([say(text), native("edit_file", self.EDIT), say("A is now 2.")])
                self.assertTrue(done["ok"])
                self.assertEqual(done["unreadable_tool_calls"], 1)
                self.assertEqual(done["failure_reason"], "")
                told = sent[1]["messages"][-1]
                self.assertEqual(told["role"], "user")
                self.assertIn("nothing ran", told["content"])
                self.assertIn("not as text", told["content"])
                # The broken markup must not come back as an example to copy.
                self.assertNotIn("function_calls>", json.dumps(sent[1]["messages"]))
                self.assertTrue(next(p for n, p in events if n == "tool_parse_error")["will_retry"])

    def test_a_call_in_the_form_of_the_models_maker_runs(self) -> None:
        for text in (MUSE_ATEM.replace("textkit/words.py", "words.py"), QWEN_XML.replace("src/tally.py", "words.py")):
            with self.subTest(text[:30]):
                done, sent, events = self.run_agent([say(text), say("A is 1.")])
                self.assertEqual((done["ok"], done["unreadable_tool_calls"], len(sent)), (True, 0, 2))
                self.assertEqual([p["ok"] for n, p in events if n == "tool_result"], [True])
                self.assertNotIn("function_calls>", json.dumps(sent[1]["messages"]))

    def test_a_call_that_is_only_quoted_does_not_run(self) -> None:
        said = "A call looks like this:\n```\n<tool_call>\n" + QWEN_XML.replace("src/tally.py", "words.py") + "\n</tool_call>\n```\nNothing to do."
        done, sent, events = self.run_agent([say(said)])
        self.assertEqual((done["ok"], len(sent), [n for n, _ in events if n == "tool_result"]), (True, 1, []))

    def test_twice_in_a_row_ends_as_failed(self) -> None:
        for mode in ("kv_os", "legacy"):
            with self.subTest(mode):
                done, sent, events = self.run_agent([say(MUSE_CUT), say(MUSE_BARE)], mode=mode)
                self.assertFalse(done["ok"])
                self.assertEqual(done["failure_reason"], "unreadable_tool_call")
                self.assertIn("could not read, twice in a row", done["final_text"])
                self.assertEqual(done["unreadable_reply"], MUSE_BARE)
                self.assertEqual(len(sent), 2)
                self.assertFalse([p for n, p in events if n == "tool_parse_error"][-1]["will_retry"])

    def test_a_good_call_in_between_gives_a_new_retry(self) -> None:
        done, _, _ = self.run_agent([
            say(MUSE_CUT), native("read_file", {"path": "words.py"}), say(MUSE_CUT),
            native("edit_file", self.EDIT), say("Done."),
        ])
        self.assertTrue(done["ok"])
        self.assertEqual(done["unreadable_tool_calls"], 2)

    def test_malformed_json_twice_ends_as_failed(self) -> None:
        bad = '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>'
        self.assertFalse(self.run_agent([say(bad), say(bad)])[0]["ok"])

    def test_no_rounds_left_is_not_a_success(self) -> None:
        done, _, _ = self.run_agent([say(MUSE_CUT)], max_rounds=1)
        self.assertFalse(done["ok"])
        self.assertEqual(done["failure_reason"], "unreadable_tool_call")
        self.assertNotIn("twice", done["final_text"])

    def test_server_says_tool_calls_but_sends_none(self) -> None:
        done, _, _ = self.run_agent([sse({"content": "Reading."}, finish="tool_calls")] * 2)
        self.assertFalse(done["ok"])

    def test_call_left_inside_the_thinking(self) -> None:
        lost = sse({"reasoning_content": "I need the file. " + QWEN_XML})
        done, sent, _ = self.run_agent([lost, say("A is already 1.")])
        self.assertTrue(done["ok"])
        self.assertEqual(len(sent), 2)


class TestFinder(unittest.TestCase):
    def test_answers_that_only_talk_about_calls(self) -> None:
        for text in (
            "The parser now accepts `<function_calls>` too.",
            "Example:\n```xml\n<invoke name=\"x\">\n```\nAll tests pass.",
            "I moved to=user handling into one place.",
            '{"name": "Ada", "arguments": 3}',
            "",
        ):
            self.assertIsNone(find_unreadable_tool_call(text, ["read_file"]), text)

    def test_calls(self) -> None:
        for text in (
            '{"name": "read_file", "arguments": {"path": "a.py"}}',
            '```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```',
            "```xml\n<function_calls><invoke name=\"read_file\"></invoke></function_calls>\n```",
            '[TOOL_CALLS][{"name": "read_file"}]',
        ):
            self.assertIsNotNone(find_unreadable_tool_call(text, ["read_file"]), text)
        self.assertEqual(MUSE_ATEM[: find_unreadable_tool_call(MUSE_ATEM)][-6:], "tests.")


if __name__ == "__main__":
    unittest.main()

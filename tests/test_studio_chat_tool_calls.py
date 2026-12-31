"""Chat tools: the model's own call format, the streamed text, the tool list and who sees a result.

The replies below show the forms the model uses. No GPU and no network.
"""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.written_calls import WrittenCalls

FOCUS = {"name": "cockpit.focus_view", "arguments": {"door": "code"}}
NATIVE = "<|start|>assistant to=tool_call<|message|>"

# name -> (reply as streamed by the model, text the user should see, calls to run)
CAPTURED = {
    "tagged": (
        '<tool_call>{"name": "cockpit.focus_view", "arguments": {"door": "code"}}</tool_call>Code editor opened.',
        "Code editor opened.",
        [FOCUS],
    ),
    "native_no_end": (
        'Opening the code editor for you.' + NATIVE + '{"name": "cockpit.focus_view", "arguments": {"door": "code"}}',
        "Opening the code editor for you.",
        [FOCUS],
    ),
    "native_around_tags": (
        'Bringing it up.' + NATIVE + '<tool_call>\n{"name": "cockpit.focus_view", "arguments": {"door": "code"}}\n</tool_call>Done.',
        "Bringing it up.Done.",
        [FOCUS],
    ),
    "native_named_recipient": (
        'Reading it.<|start|>assistant to=read_workspace_file<|message|>'
        '<tool_call>{"name": "read_workspace_file", "arguments": {"path": "src/retry_policy.py"}}</tool_call>',
        "Reading it.",
        [{"name": "read_workspace_file", "arguments": {"path": "src/retry_policy.py"}}],
    ),
    "native_bare_arguments": (
        'Checking.<|start|>assistant to=list_workspace_files<|message|>{"prefix": "docs/"}<|eom|>',
        "Checking.",
        [{"name": "list_workspace_files", "arguments": {"prefix": "docs/"}}],
    ),
    "three_calls": (
        'Checking the docs folder.' + NATIVE + '{"name": "list_workspace_files", "arguments": {"prefix": "docs/"}}<|eom|>'
        + NATIVE + '{"name": "read_workspace_file", "arguments": {"path": "docs/launch_checklist.md"}}<|eom|>'
        + NATIVE + '{"name": "read_workspace_file", "arguments": {"path": "docs/meeting_notes.md"}}',
        "Checking the docs folder.",
        [
            {"name": "list_workspace_files", "arguments": {"prefix": "docs/"}},
            {"name": "read_workspace_file", "arguments": {"path": "docs/launch_checklist.md"}},
            {"name": "read_workspace_file", "arguments": {"path": "docs/meeting_notes.md"}},
        ],
    ),
    "cut_closing_tag": (
        'Opening.<tool_call>{"name": "cockpit.focus_view", "arguments": {"door": "code"}}</to',
        "Opening.",
        [FOCUS],
    ),
}

# Real answers that only mention the markup: shown unchanged, nothing runs.
MENTIONS = [
    'The model writes this:\n```\n' + NATIVE + '{"name": "mem.search", "arguments": {}}\n```\nThen it stops.',
    'Wrap it as `<tool_call>{"name": "x", "arguments": {}}</tool_call>` and end with `<|eom|>`.',
    "```xml\n<tool_call>\n{...}\n</tool_call>\n```",
    "Is 3 < 4? Yes, and a <b>tag</b> too. assistant to= nobody.",
    "Write <tool_call> before the JSON.",
    "a <",
]


def run_filter(reply, size):
    filt = WrittenCalls()
    shown = "".join(filt.feed(reply[i : i + size]) for i in range(0, len(reply), size)) + filt.flush()
    return shown, filt


class StreamFilterTests(unittest.TestCase):
    def test_captured_replies_at_every_split_size(self):
        for name, (reply, visible, calls) in CAPTURED.items():
            for size in range(1, len(reply) + 1):
                shown, filt = run_filter(reply, size)
                self.assertEqual((shown, filt.calls, bool(filt.errors)), (visible, calls, False), f"{name} size {size}")

    def test_mentions_survive(self):
        for reply in MENTIONS:
            for size in (1, 2, 3, 7, len(reply)):
                shown, filt = run_filter(reply, size)
                self.assertEqual((shown, filt.calls), (reply, []), f"size {size}: {reply!r}")

    def test_cut_off_call_is_hidden_and_reported(self):
        shown, filt = run_filter("Reading." + NATIVE + '{"name": "read_workspace_file", "argu', 5)
        self.assertEqual((shown, filt.calls, bool(filt.errors)), ("Reading.", [], True))

    def test_text_before_a_call_is_not_held_back(self):
        self.assertEqual(WrittenCalls().feed("Opening the editor. <|sta"), "Opening the editor. ")


class ScriptedAdapter(OpenAIFallbackAdapter):
    """Replies are chosen by the request text, round by round, streamed in 7-character pieces."""

    def __init__(self, scripts):
        super().__init__(base_url="http://127.0.0.1:1", default_model="scripted")
        self.scripts, self.prompts, self.rounds = scripts, [], {}

    def health(self):
        return {"live": True, "model_id": "scripted"}

    def stream_completion(self, model_id, messages, checkpoint_id=None, tail_only=False, max_tokens=262144, **_):
        # The body that would be sent: a text backend gets the mounted bricks from the adapter.
        sent = self.build_completion_payload(
            model_id=model_id, messages=messages, checkpoint_id=checkpoint_id, tail_only=tail_only, max_tokens=max_tokens
        )
        prompt = "\n".join(str(m.get("content")) for m in sent["messages"])
        key = next(k for k in self.scripts if k in str(messages[-1]["content"]).rsplit("### USER REQUEST", 1)[-1])
        self.prompts.append((key, prompt))
        n = self.rounds.get(key, 0)
        self.rounds[key] = n + 1
        reply = self.scripts[key][min(n, len(self.scripts[key]) - 1)]
        for i in range(0, len(reply), 7):
            yield {"type": "content", "delta": reply[i : i + 7]}
        yield {"type": "done", "completion_tokens": 9, "finish_reason": "stop"}


def call(name, **arguments):
    return NATIVE + json.dumps({"name": name, "arguments": arguments})


class ChatToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ws = self.root / "ws"
        (ws / "docs").mkdir(parents=True)
        (ws / "docs" / "a.md").write_text("Launch owner: MARMALADE\n", encoding="utf-8")
        (ws / "docs" / "b.md").write_text("Freeze date: PERSIMMON\n", encoding="utf-8")
        self.ws = ws

    def kernel(self, **scripts):
        self.adapter = ScriptedAdapter(scripts)
        return StudioKernel(
            workspace_root=self.ws,
            adapter=self.adapter,
            state_dir=self.root / "state",
            guardrails=GuardrailsEngine(self.ws, audit_path=self.root / "state" / "audit.jsonl", floor_path=self.root / "floor.json"),
        )

    @staticmethod
    def chat(kernel, message, **kwargs):
        events = list(kernel.stream_chat(message, context_mode="kv_os", **kwargs))
        shown = "".join(p["delta"] for n, p in events if n == "content")
        return shown, [p for n, p in events if n == "tool_result"], events

    def tool_bricks(self, kernel):
        return [b for b in kernel.active_bricks if b.get("kind") == "tool_output"]

    def test_native_call_runs_and_markup_never_streams(self):
        k = self.kernel(read=["Reading." + call("read_workspace_file", path="docs/a.md"), "The owner is MARMALADE."])
        shown, results, _ = self.chat(k, "read", thread_id="t1")
        self.assertEqual(shown, "Reading.\n\nThe owner is MARMALADE.")
        self.assertEqual([r["status"] for r in results], ["completed"])

    def test_result_stays_in_the_thread_that_asked(self):
        k = self.kernel(
            first=[call("read_workspace_file", path="docs/a.md"), "ok"],
            second=[call("read_workspace_file", path="docs/b.md"), "ok"],
            other=["ok"],
            again=["ok"],
        )
        self.chat(k, "first", thread_id="t1")
        self.chat(k, "second", thread_id="t2")
        self.chat(k, "other", thread_id="t3")
        other = [p for key, p in self.adapter.prompts if key == "other"][0]
        self.assertNotIn("MARMALADE", other)
        self.assertNotIn("PERSIMMON", other)
        self.assertNotIn("t3_read_workspace_file", other)
        second = [p for key, p in self.adapter.prompts if key == "second"][-1]
        self.assertIn("PERSIMMON", second)
        self.assertNotIn("MARMALADE", second)
        self.assertNotIn("MARMALADE", k.compose_chat_context("x", thread_id="t9")["messages"][-1]["content"])

    def test_asking_thread_still_has_its_result_next_turn(self):
        k = self.kernel(first=[call("read_workspace_file", path="docs/a.md"), "ok"], again=["ok"])
        self.chat(k, "first", thread_id="t1")
        self.chat(k, "again", thread_id="t1")
        self.assertIn("MARMALADE", self.adapter.prompts[-1][1])

    def test_ui_tool_stores_no_brick(self):
        k = self.kernel(open=[call("cockpit.focus_view", door="code"), "Opened."])
        k.webmcp_tools["cockpit.focus_view"] = {"name": "cockpit.focus_view", "policy_tier": "auto", "inputSchema": {}}
        threading.Timer(0.05, self.answer_ui, (k,)).start()
        shown, results, _ = self.chat(k, "open", thread_id="t1")
        self.assertEqual((shown, results[0]["ok"], self.tool_bricks(k)), ("Opened.", True, []))

    def answer_ui(self, kernel):
        for call_id in list(kernel._pending_webmcp) or [None]:
            if call_id is None:
                threading.Timer(0.05, self.answer_ui, (kernel,)).start()
            else:
                kernel.submit_webmcp_result(call_id, {"ok": True})

    def test_incognito_keeps_nothing(self):
        k = self.kernel(
            SECRETWORD=[
                call("read_workspace_file", path="docs/a.md")
                + "<|eom|>"
                + call("kv.update_memory", ops=[{"op": "add", "section": "verified_facts", "text": "SECRETWORD"}])
                + "<|eom|>"
                + call("kv_mount_file", path="docs/b.md"),
                "done",
            ],
            other=["ok"],
        )
        _, results, _ = self.chat(k, "SECRETWORD", thread_id="p1", ephemeral=True)
        self.assertEqual([r["status"] for r in results], ["completed", "blocked_incognito", "blocked_incognito"])
        self.assertEqual(self.tool_bricks(k), [])
        self.chat(k, "other", thread_id="t2")
        self.assertNotIn("SECRETWORD", self.adapter.prompts[-1][1])
        self.assertNotIn("MARMALADE", self.adapter.prompts[-1][1])
        for path in [*(self.root / "state").rglob("*"), *(self.ws / ".kvstudio").rglob("*")]:
            if path.is_file():
                data = path.read_bytes()
                self.assertNotIn(b"SECRETWORD", data, path)
                self.assertNotIn(b"MARMALADE", data, path)

    def test_unknown_tool_is_refused_without_asking_anyone(self):
        k = self.kernel(go=[call("edit_file", path="docs/a.md") + "<|eom|>" + call("run_command", cmd="ls"), "ok"])
        _, results, _ = self.chat(k, "go", thread_id="t1")
        self.assertEqual([r["status"] for r in results], ["unknown_tool", "unknown_tool"])
        self.assertEqual(k.pending_approvals, {})

    def test_prompt_lists_only_chat_tools_with_allowed_values(self):
        k = self.kernel()
        k.webmcp_tools["cockpit.focus_view"] = {
            "name": "cockpit.focus_view",
            "policy_tier": "auto",
            "inputSchema": {"properties": {"door": {"enum": ["code", "arena"]}, "focus_ref": {"type": "string"}}},
        }
        block = k._build_tools_prompt_block()
        self.assertIn("cockpit.focus_view(door?: code|arena)", block)  # `focus_ref` is an entry of a work list, and there is none
        k.cockpit_actions = SimpleNamespace(registry=SimpleNamespace(has_a_list=lambda: True))
        self.assertIn("cockpit.focus_view(door?: code|arena, focus_ref?)", k._build_tools_prompt_block())
        for absent in ("tools.describe", "tools.search", "run_command", "grep_code", "Coding Core"):
            self.assertNotIn(absent, block)
        with k._chat_scope("t1", True):
            private = k._build_tools_prompt_block()
        self.assertIn("read_workspace_file", private)
        self.assertNotIn("kv.update_memory", private)
        self.assertNotIn("kv_mount_file", private)


if __name__ == "__main__":
    unittest.main()

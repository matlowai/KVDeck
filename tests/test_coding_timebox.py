"""Exercise elapsed-time limits without inference or sleep-based races."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_ab import CodingABCoordinator
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.pi_bridge import PiRpcSession
from test_kvos3_v3_upgrades import _MockBrickAdapter


TOOL = '<tool_call>{"name":"list_files","arguments":{}}</tool_call>'


class CodingTimeboxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.adapter = _MockBrickAdapter()
        self.k = StudioKernel(root, adapter=self.adapter, state_dir=root / "state")

    def test_default_allows_answer_after_64_tools(self):
        n = 0

        def stream(**kwargs):
            nonlocal n
            n += 1
            tool = TOOL.replace("{}", '{"limit": %d}' % n)  # another one each time: the same one three times over is told to stop
            yield {"type": "content", "delta": tool if n <= 64 else "Finished"}
            yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}

        self.adapter.stream_completion = stream
        runner = CodingAgentRunner(self.k)
        self.assertIsNone(runner.max_rounds)
        self.assertIsNone(runner.timeout_s)
        receipt = list(runner.run("Continue"))[-1][1]
        self.assertEqual(receipt["rounds"], 65)
        self.assertTrue(receipt["ok"])
        self.assertFalse(receipt["timed_out"] or receipt["max_rounds_reached"])

    def test_deadline_closes_stream_before_another_action(self):
        now = [1.0]
        closed = []

        def stream(timeout_s=None, **kwargs):
            self.assertEqual(timeout_s, 12.0)
            try:
                yield {"type": "content", "delta": TOOL}
                now[0] += 12.0
                yield {"type": "done", "completion_tokens": 9}
            finally:
                closed.append(True)

        self.adapter.stream_completion = stream
        runner = CodingAgentRunner(self.k, timeout_s=12)
        with patch("kvlink.studio.agent_policy.time", wraps=time) as clock:
            clock.perf_counter.side_effect = lambda: now[0]
            events = list(runner.run("Check"))
        receipt = events[-1][1]
        self.assertEqual(closed, [True])
        self.assertFalse(any(e == "tool_call" for e, _ in events))
        self.assertEqual(events[-2][0], "timeout")
        self.assertTrue(receipt["timed_out"])
        self.assertFalse(receipt["ok"] or receipt["aborted"] or receipt["max_rounds_reached"])
        self.assertEqual(receipt["cutoffs"], 0)
        self.assertEqual(receipt["final_text"], "")

    def test_deadline_while_yielding_tool_call_blocks_execution(self):
        now = [1.0]

        def stream(**kwargs):
            yield {"type": "content", "delta": TOOL}
            yield {"type": "done", "completion_tokens": 10}

        self.adapter.stream_completion = stream
        runner = CodingAgentRunner(self.k, timeout_s=10)
        with patch("kvlink.studio.agent_policy.time", wraps=time) as clock, patch.object(runner.toolbox, "execute") as execute:
            clock.perf_counter.side_effect = lambda: now[0]
            events = runner.run("Check")
            for name, _ in events:
                if name == "tool_call":
                    now[0] = 11.0
                    break
            receipt = list(events)[-1][1]
            execute.assert_not_called()
        self.assertTrue(receipt["timed_out"])

    def test_expired_command_never_launches(self):
        runner = CodingAgentRunner(self.k, auto_approve_commands=True)
        runner.toolbox.turn_deadline = time.perf_counter() - 1
        with patch("kvlink.studio.coding_tools.subprocess.Popen") as spawn:
            out = runner.toolbox.run_command(command="echo should-not-run")
            spawn.assert_not_called()
        self.assertFalse(out["ok"])

    def test_a_command_that_hangs_leaves_time_for_the_answer(self):
        """Seen with real reports: a test run that hung took all that was left, and the run ended without a word about what it had done."""
        asked = []

        def stream(**kwargs):
            asked.append([str(m.get("content")) for m in kwargs["messages"]])
            if len(asked) == 1:
                yield {"type": "content", "delta": '<tool_call>{"name":"run_command","arguments":{"command":"echo begun; sleep 60","timeout":900}}</tool_call>'}
            else:
                yield {"type": "content", "delta": "The repair is written. The tests hung, so they are not proven."}
            yield {"type": "done", "completion_tokens": 9, "finish_reason": "stop"}

        self.adapter.stream_completion = stream
        receipt = list(CodingAgentRunner(self.k, timeout_s=10, auto_approve_commands=True).run("Repair it"))[-1][1]
        self.assertTrue(receipt["ok"])
        self.assertFalse(receipt["timed_out"])
        self.assertIn("not proven", receipt["final_text"])
        self.assertEqual(len(asked), 2)
        told = "\n".join(asked[1])
        self.assertIn("begun", told)  # what it had printed until then
        self.assertIn("the rest of the time is for your answer", told)
        self.assertIn("Give your answer now", told)

    def test_no_command_starts_in_the_time_for_the_answer(self):
        box = CodingAgentRunner(self.k, auto_approve_commands=True).toolbox
        box.turn_s, box.turn_deadline = 900.0, time.perf_counter() + 80
        with patch("kvlink.studio.coding_tools.subprocess.Popen") as spawn:
            out = box.run_command(command="echo should-not-run")
            spawn.assert_not_called()
        self.assertFalse(out["ok"])
        self.assertIn("Give your answer now", out["error"])

    def test_a_short_command_is_not_told_about_the_time(self):
        box = CodingAgentRunner(self.k, auto_approve_commands=True).toolbox
        box.turn_s, box.turn_deadline = 900.0, time.perf_counter() + 500
        out = box.run_command(command="sleep 5", timeout=1)
        self.assertTrue(out["timed_out"])
        self.assertNotIn("your answer", out["raw_text"])

    def test_bad_time_limits(self):
        for seconds in (0, -1, True, float("nan"), float("inf"), "900"):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                CodingAgentRunner(self.k, timeout_s=seconds)

    def test_pi_timeout_aborts_and_finishes_with_receipt(self):
        session = Mock()
        session._turn_counter = 0
        session.pi_version = "fixture"
        session.max_tokens = 65536
        with patch("kvlink.studio.pi_bridge.time", wraps=time) as clock:
            clock.perf_counter.return_value = 1.0
            events = PiRpcSession.run_turn(session, "Check", timeout_s=3)
            self.assertEqual(next(events)[0], "mount")
            clock.perf_counter.return_value = 4.0
            receipt = list(events)[-1][1]
        session.abort.assert_called_once()
        self.assertTrue(receipt["timed_out"])
        self.assertFalse(receipt["ok"])

    def test_ab_forwards_timeout_without_a_round_limit(self):
        coord = CodingABCoordinator(self.k)
        self.addCleanup(coord.close)
        with patch.object(coord, "_run_left_lane", return_value=iter([("done", {"ok": True})])) as left:
            list(coord.run_ab_turn("Check", target="left", timeout_s=45))
            self.assertEqual(left.call_args.kwargs["timeout_s"], 45)
            self.assertIsNone(left.call_args.kwargs["max_rounds"])

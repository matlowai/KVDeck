"""Matched Studio trial controls. No GPU needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.coding_ab import CodingABCoordinator, check_trial_opening
from kvlink.studio.kernel import StudioKernel
from test_kvos3_v3_upgrades import _MockBrickAdapter


class MatchedTrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "source"
        self.source.mkdir()
        (self.source / "example.txt").write_text("before")
        adapter = _MockBrickAdapter()
        adapter.base_url = "http://127.0.0.1:8010"
        self.kernel = StudioKernel(self.source, adapter=adapter, state_dir=root / "state")
        self.enterContext(patch("kvlink.studio.coding_ab.detect_pi_binary",
                                return_value=dict(path="/opt/pi", available=True, version="fixture")))

    def test_tool_declarations_and_dispatch(self):
        runner = CodingAgentRunner(self.kernel, trial_id="first", auto_approve_writes=True)
        self.assertEqual({s["name"] for s in runner.policy.tool_specs},
                         {"list_files", "read_file", "edit_file", "write_file"})
        with patch.object(runner.toolbox, "run_command") as shell:
            for name in ("run_command", "grep_code", "kv_offload", "mem.search", "unknown"):
                self.assertTrue(runner.toolbox.execute(name, {})["denied"])
            shell.assert_not_called()
        second = CodingAgentRunner(self.kernel, trial_id="second")
        self.assertNotEqual(runner.policy._brick_sys_prompt, second.policy._brick_sys_prompt)
        self.assertIn("run_command", {s["name"] for s in CodingAgentRunner(self.kernel).policy.tool_specs})

    def test_pair_and_pi_tools(self):
        ab = CodingABCoordinator(self.kernel)
        self.addCleanup(ab.close)
        t = ab.configure({"matched_trial": True})["session"]
        a, b = Path(t["dir_a"]), Path(t["dir_b"])
        self.assertEqual(len({a,b,self.source}), 3)
        (a / "example.txt").write_text("new")
        self.assertEqual((b / "example.txt").read_text(), "before")
        self.assertEqual((self.source / "example.txt").read_text(), "before")
        with patch("kvlink.studio.coding_ab.PiRpcSession") as rpc:
            ab._ensure_pi_session(b)
            self.assertEqual(rpc.call_args.kwargs["tools"], "read,edit,write,ls")
        with self.assertRaises(ValueError):
            ab.configure({"right_engine":"legacy_builtin"})
        with self.assertRaises(ValueError):
            list(ab.run_ab_turn("test", target="right"))
        with self.assertRaises(ValueError):
            list(ab.run_ab_turn("test", execution_mode="parallel"))
        ab._session["turns"] = [{"opening_check":"missing usage"}]
        with self.assertRaises(ValueError):
            list(ab.run_ab_turn("test"))

    def test_shell_is_explicit_and_symmetric(self):
        ab = CodingABCoordinator(self.kernel)
        self.addCleanup(ab.close)
        with self.assertRaises(ValueError):
            ab.configure({"matched_trial": True, "allow_shell": "false"})
        t = ab.configure({"matched_trial": True, "allow_shell": True})["session"]
        with patch("kvlink.studio.coding_ab.PiRpcSession") as rpc:
            ab._ensure_pi_session(Path(t["dir_b"]))
            self.assertEqual(rpc.call_args.kwargs["tools"], "read,edit,write,ls,bash")
        runner = CodingAgentRunner(self.kernel, trial_id=t["trial_id"], trial_shell=t["allow_shell"])
        self.assertEqual({s["name"] for s in runner.policy.tool_specs},
                         {"list_files", "read_file", "edit_file", "write_file", "run_command"})
        with patch.object(runner.toolbox, "run_command") as shell:
            runner.toolbox.execute("run_command", {"command": "true"})
            shell.assert_called_once()
        self.assertTrue(runner.toolbox.execute("mem.search", {})["denied"])

    def test_settings_locked_during_stream(self):
        ab = CodingABCoordinator(self.kernel)
        self.addCleanup(ab.close)
        ab.configure({"matched_trial": True})
        stream = ab.run_ab_turn("test")
        self.assertEqual(next(stream)[0], "ab_start")
        with self.assertRaises(ValueError):
            ab.configure({"reset": True})
        with self.assertRaises(ValueError):
            next(ab.run_ab_turn("overlap"))
        stream.close()
        self.assertNotIn("trial_id", ab.configure({"reset": True})["session"])

    def test_opening_checks(self):
        l = dict(ok=True, round_timings=[dict(cached_tokens=64,mounted_tokens=64,server_prompt_tokens=100)])
        r = dict(ok=True, engine="pi_cli", pi_rpc_turn=1, cache_reads_by_call=[0, 120])
        self.assertEqual(check_trial_opening(l,r), "pass")
        for first in (None, 1):
            self.assertNotEqual(check_trial_opening(l,dict(r,cache_reads_by_call=[first])), "pass")
        for cached in (0, None, 80):
            l["round_timings"][0]["cached_tokens"] = cached
            self.assertNotEqual(check_trial_opening(l,r), "pass")

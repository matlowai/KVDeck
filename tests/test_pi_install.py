"""Installation selection must never launch an arbitrary file or substitute a baseline."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kvlink.studio.local_work import LocalWork
from kvlink.studio.coding_ab import CodingABCoordinator
from kvlink.studio.pi_bridge import PiRpcSession, installed_pi


class PiSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pkg = self.root / "trusted pi"
        self.bin = self.pkg / "dist/cli.js"
        self.bin.parent.mkdir(parents=True)
        self.bin.write_text("#!/bin/sh\nexit 1\n")
        self.bin.chmod(0o755)
        (self.pkg / "package.json").write_text(json.dumps({
            "name": "@earendil-works/pi-coding-agent", "version": "1.9.0",
            "bin": {"pi": "dist/cli.js"},
        }))
        self.link = self.root / "pi"
        self.link.symlink_to(self.bin)
        self.enterContext(patch.dict(os.environ, KVLINK_PI_ROOTS=str(self.pkg)))
        self.enterContext(patch("kvlink.studio.coding_ab.detect_pi_binary", return_value={"available": False}))
        self.kernel = SimpleNamespace(agent_limit_s=lambda: None, workspace_root=self.root, state_dir=self.root / "state",
                                      adapter=SimpleNamespace(base_url="http://127.0.0.1:8010"),
                                      on_other_server=[], local_work=LocalWork(lambda: None))

    def test_custom_path_and_reload(self):
        ab = CodingABCoordinator(self.kernel)
        with patch("subprocess.Popen", side_effect=AssertionError("probe executed a program")):
            status = ab.configure({"pi_binary": str(self.link), "right_engine": "pi_cli"})
            self.assertEqual(status["pi"]["version"], "1.9.0")
            self.assertEqual(status["pi"]["path"], str(self.bin))
            self.assertEqual(CodingABCoordinator(self.kernel).get_status()["pi"], status["pi"])
            with self.assertRaises(ValueError):
                ab.configure({"pi_binary": "/missing/pi", "reset": True})
            self.assertEqual(ab.get_status()["session"], status["session"])
        with patch("kvlink.studio.coding_ab.PiRpcSession") as rpc:
            ab._ensure_pi_session(self.root)
            self.assertEqual(rpc.call_args.kwargs["pi_binary"], str(self.bin))
            ab.configure({"right_engine": "legacy_builtin"})
            rpc.return_value.close.assert_called_once()

    def test_missing_after_save_does_not_run_either_lane(self):
        ab = CodingABCoordinator(self.kernel)
        ab.configure({"pi_binary": str(self.link), "right_engine": "pi_cli"})
        self.bin.chmod(0o644)
        self.assertFalse(ab.get_status()["pi"]["available"])
        with self.assertRaises(ValueError):
            list(ab.run_ab_turn("test", target="both"))
        self.assertEqual(ab.get_status()["session"]["turns"], [])
        ab.configure({"right_engine": "legacy_builtin"})

    def test_reject_non_pi_and_untrusted_paths(self):
        for path in ("pi", "/usr/bin/python3", str(self.pkg), str(self.link) + " --flag"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                installed_pi(path)
        with patch.dict(os.environ, KVLINK_PI_ROOTS=""):
            with self.assertRaises(ValueError):
                installed_pi(str(self.link))
        (self.pkg / "package.json").write_text('{"name":"other"}')
        with self.assertRaises(ValueError):
            installed_pi(str(self.link))

    def test_rpc_cache_counts_keep_zero_and_missing_distinct(self):
        session = Mock(pi_version="fixture", max_tokens=65536, _turn_counter=0)
        session._ev_queue.get.side_effect = [
            {"type": "message_end", "message": {"role": "assistant", "usage": usage}}
            for usage in ({"cacheRead": 0}, {"cacheRead": 2030}, {})
        ] + [{"type": "agent_end"}]
        receipt = list(PiRpcSession.run_turn(session, "test"))[-1][1]
        self.assertEqual(receipt["pi_rpc_turn"], 1)
        self.assertEqual(receipt["cache_reads_by_call"], [0, 2030, None])
        self.assertEqual(receipt["cache_read_tokens"], 2030)

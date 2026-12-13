"""Focused CPU-only regressions for Pilot Change #1 (standalone Flare adapter correctness)."""
from __future__ import annotations

import asyncio
import unittest

from kvlink_flare_adapter.client import AsyncFlareClient, FlareClient
from kvlink_flare_adapter.laws import HARD_MIN_MAX_TOKENS, ensure_warm_manifold_floor


class TestFlareClientFinalPayloadFloor(unittest.TestCase):
    def test_extra_body_cannot_bypass_max_tokens_or_max_completion_tokens_floor(self) -> None:
        client = FlareClient()
        msgs = [{"role": "user", "content": "hi"}]

        for bad_extra in (
            {"max_tokens": 1024},
            {"max_tokens": 65535},
            {"max_tokens": 0},
            {"max_tokens": None},
            {"max_tokens": False},
            {"max_tokens": "65536"},
            {"max_completion_tokens": 1024},
            {"max_completion_tokens": 65535},
            {"max_completion_tokens": 0},
            {"max_completion_tokens": None},
            {"max_completion_tokens": True},
            {"max_completion_tokens": "65536"},
        ):
            with self.subTest(extra_body=bad_extra):
                with self.assertRaises(ValueError):
                    client.build_chat_payload(msgs, extra_body=bad_extra)

        # Valid overrides >= 65536 pass cleanly for both fields.
        ok_payload = client.build_chat_payload(
            msgs,
            max_tokens=HARD_MIN_MAX_TOKENS,
            extra_body={"max_tokens": 70000, "max_completion_tokens": 69632},
        )
        self.assertEqual(ok_payload["max_tokens"], 70000)
        self.assertEqual(ok_payload["max_completion_tokens"], 69632)

    def test_async_client_enforces_extra_body_floor_before_offloading(self) -> None:
        async_client = AsyncFlareClient()
        msgs = [{"role": "user", "content": "hi"}]

        for bad_extra in ({"max_tokens": 512}, {"max_completion_tokens": 512}):
            with self.subTest(extra_body=bad_extra):
                with self.assertRaises(ValueError):
                    asyncio.run(async_client.chat_completion(msgs, extra_body=bad_extra))


class TestFlareLawsEmptyFileIndexing(unittest.TestCase):
    def test_ensure_warm_manifold_floor_preserves_file_identity_after_empty_files(self) -> None:
        mounted_files = [
            ("empty.py", ""),
            ("a.py", "# alpha module\ndef alpha_only():\n    return 1\n"),
            ("b.py", "# beta module\ndef beta_only():\n    return 2\n"),
        ]
        warm = ensure_warm_manifold_floor("Short header.", mounted_files, min_tokens=160)
        summary_lines = [ln for ln in warm.splitlines() if "summary:" in ln]
        self.assertTrue(summary_lines, "Expected AST summary fallback lines to be emitted")
        a_summaries = [ln for ln in summary_lines if "[a.py]" in ln]
        b_summaries = [ln for ln in summary_lines if "[b.py]" in ln]
        self.assertTrue(a_summaries and b_summaries)
        for ln in a_summaries:
            self.assertIn("def alpha_only", ln)
            self.assertNotIn("def beta_only", ln)
        for ln in b_summaries:
            self.assertIn("def beta_only", ln)
            self.assertNotIn("def alpha_only", ln)


if __name__ == "__main__":
    unittest.main()

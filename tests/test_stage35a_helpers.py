"""Zero-GPU unit tests for Stage 35A exposure scoring and zero-canary-leak scaling repo invariants."""
from __future__ import annotations

import math
import unittest

from experiments.python.exp_stage35a_composable_rag_scaling import build_scaled_repo
from kvlink.join_table import build_balanced_brick0, build_rich_join_table


class _DummyTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        return {"input_ids": list(range(max(1, len(text) // 4)))}


class TestStage35AInvariants(unittest.TestCase):
    def test_scaled_repo_zero_canary_leak_in_t0_and_binder(self) -> None:
        tok = _DummyTokenizer()
        for target in (6144, 8192, 32768):
            files, probes = build_scaled_repo(target, tok)
            self.assertEqual(len(files), 8)
            self.assertEqual(len(probes), 6)
            t0 = build_balanced_brick0(files, repo="acme/composable-rag")
            binder = build_rich_join_table(files, header_label="LIVE LINKAGE JOIN-TABLE", max_entries=128, min_files=2)
            for pr in probes:
                if len(pr["expected"]) >= 4:
                    self.assertNotIn(pr["expected"], t0)
                    self.assertNotIn(pr["expected"], binder)

    def test_exposure_bits_bounds(self) -> None:
        n = 100
        self.assertAlmostEqual(math.log2(n) - math.log2(1), 6.643856, places=4)
        self.assertAlmostEqual(math.log2(n) - math.log2(50), 1.0, places=4)
        self.assertAlmostEqual(math.log2(n) - math.log2(100), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()

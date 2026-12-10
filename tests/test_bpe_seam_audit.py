"""Zero-GPU unit tests for `kvlink.bpe_seam` (Closes GitHub Issue #2 cross-tokenizer BPE seam audit)."""
from __future__ import annotations

import unittest

from kvlink.bpe_seam import (
    BpeValidPagePadder,
    audit_tokenizer_seams,
    check_seam_legality,
    fingerprint_whitespace_merges,
)


class _GreedyMergeTokenizer:
    """Deterministic greedy longest-match tokenizer simulating real BPE / SentencePiece merge hazards.

    Merges `\n\n`, `\n\n\n`, `  `, `    `, `\t\t`, `\n#`, and optional SentencePiece `▁` prefix pairs
    so naive `[nl]*r` or `[" "]*r` padding fails round-trip legality exactly like Qwen4 / Llama-3 / Gemma.
    """

    def __init__(self, *, merges: tuple[str, ...], sp_prefix: bool = False) -> None:
        self.sp_prefix = sp_prefix
        base_vocab = [
            "<unk>", "\n", " ", "\t", "\u2581", "#", ";", ".", "-", "=", ":", ",", "/", "_", "~", "|", "^", "@",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
            "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
            "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "(", ")", "{", "}", "[", "]", "`", "+", "*", "'", '"',
        ]
        # Add realistic multi-char tokens + whitespace merges
        tokens = list(dict.fromkeys(base_vocab + list(merges)))
        self._s2i = {s: i for i, s in enumerate(tokens)}
        self._i2s = {i: s for i, s in enumerate(tokens)}
        self._sorted = sorted(tokens[1:], key=len, reverse=True)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        work = text.replace(" ", "\u2581") if self.sp_prefix else text
        out: list[int] = []
        i = 0
        n = len(work)
        while i < n:
            matched = False
            for tok in self._sorted:
                if work.startswith(tok, i):
                    out.append(self._s2i[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(0)
                i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        raw = "".join(self._i2s.get(int(i), "") for i in ids)
        return raw.replace("\u2581", " ") if self.sp_prefix else raw


class TestBpeSeamAudit(unittest.TestCase):
    def _make_bpe_sim(self) -> _GreedyMergeTokenizer:
        return _GreedyMergeTokenizer(
            merges=(
                "\n\n\n\n", "\n\n\n", "\n\n",
                "    ", "   ", "  ", "\t\t",
                "\n###", "\n#", "\n  ", "\n ", " #", " -", " .", " =",
                "###", "FILE", "return", "value", "class", "def", "import", "next", "module",
            )
        )

    def _make_sentencepiece_sim(self) -> _GreedyMergeTokenizer:
        # Simulates Gemma / SentencePiece aggressive `▁` metaspace + newline + `#` boundary merges
        return _GreedyMergeTokenizer(
            merges=(
                "\n\n\n", "\n\n", "\u2581\u2581\u2581\u2581", "\u2581\u2581", "\t\t",
                "\n#", "\n\u2581", "\u2581\u2581#", "\u2581#", "\u2581-", "\u2581.", "\u2581;", "//",
                "\u2581return", "\u2581class", "\u2581def", "\u2581import", "\u2581FILE",
                "###", "FILE", "return", "class", "def", "import",
            ),
            sp_prefix=True,
        )

    def test_naive_newline_and_space_padding_triggers_seam_poison_while_padder_cures_100pct(self) -> None:
        tok = self._make_bpe_sim()
        fp = fingerprint_whitespace_merges(tok.encode)
        self.assertTrue(fp["'\\n\\n'"]["merged_single"])
        self.assertTrue(fp["'  '"]["merged_single"])

        audit = audit_tokenizer_seams(
            "sim-bpe-qwen-like",
            tok.encode,
            tok.decode,
            left_texts=("    return value\n", "    return value\n\n", "class Worker:", "    pass   "),
            right_texts=("\n### FILE: next.py\n", "### FILE: next.py\n", "def f():\n", "  const x = 1;\n"),
            remainders=(1, 2, 3, 7, 15, 63),
        )
        # Naive newline & space padding fail massively due to merged `\n\n` and `  `
        self.assertLess(audit["strategies"]["naive_nl"]["full_valid_pct"], 20.0)
        self.assertGreater(audit["strategies"]["naive_nl"]["double_nl_pct"], 80.0)
        self.assertLess(audit["strategies"]["naive_space"]["full_valid_pct"], 25.0)

        # Two-sided BpeValidPagePadder achieves 100.0% full 3-way legality and 0.0% unmerged `[nl, nl]`!
        two = audit["strategies"]["bpe_valid_two_sided"]
        self.assertEqual(two["full_valid_pct"], 100.0)
        self.assertEqual(two["double_nl"], 0)

    def test_sentencepiece_like_merges_cured_by_two_sided_padder(self) -> None:
        tok = self._make_sentencepiece_sim()
        audit = audit_tokenizer_seams(
            "sim-sentencepiece-gemma-like",
            tok.encode,
            tok.decode,
            left_texts=("    return value\n", "    return value\n\n", "}\n", "    return (a + b)"),
            right_texts=("\n### FILE: next.py\n", "### FILE: next.py\n", "import os\n", "\n\nclass A:\n"),
            remainders=(1, 2, 3, 11, 63, 127),
        )
        two = audit["strategies"]["bpe_valid_two_sided"]
        self.assertEqual(two["full_valid_pct"], 100.0)
        self.assertEqual(two["double_nl"], 0)
        # Left-only padding can leave right-seam `[nl, nl]` when next brick starts with `\n`
        left_only = audit["strategies"]["bpe_valid_left_only"]
        self.assertGreaterEqual(two["right_valid_pct"], left_only["right_valid_pct"])

    def test_page_alignment_exact_for_64_and_128_page_sizes(self) -> None:
        tok = self._make_bpe_sim()
        padder = BpeValidPagePadder(tok.encode, tok.decode)
        right_ids = tok.encode("\n### FILE: target.py\ndef solve():\n    return 1\n")
        for page_tokens in (64, 128):
            for base_txt in ("def f():\n    return 1\n", "x = 42", "class A:\n    pass\n\n"):
                ids = tok.encode(base_txt)
                padded = padder.pad(ids, page_tokens, right_tokens=right_ids)
                self.assertEqual(len(padded) % page_tokens, 0)
                self.assertEqual(padded[: len(ids)], ids)
                chk = check_seam_legality(tok.encode, tok.decode, ids, padded[len(ids):], right_ids)
                self.assertTrue(chk.full_valid)
                self.assertFalse(chk.has_unmerged_double_nl)
                # Independent full-sequence re-encode check (not self-graded on 4-token window alone)
                full_text = tok.decode(ids) + tok.decode(padded[len(ids):]) + tok.decode(right_ids)
                self.assertEqual(tok.encode(full_text), list(padded) + list(right_ids))

    def test_edge_guards_and_strict_mode(self) -> None:
        tok = self._make_bpe_sim()
        padder = BpeValidPagePadder(tok.encode, tok.decode)
        self.assertEqual(padder.pad([], 64), [])
        self.assertEqual(len(padder.pad([], 64, pad_empty=True)), 64)
        with self.assertRaises(ValueError):
            padder.pad([1, 2], 0)
        with self.assertRaises(ValueError):
            padder.pad([1, 2], -8)

        # Pathological 1-token vocab where no candidate can round-trip: strict=True must fail closed
        def tiny_enc(s: str) -> list[int]:
            return [0] * len(s)

        def tiny_dec(ids: list[int]) -> str:
            return "a" * len(ids)

        strict_padder = BpeValidPagePadder(tiny_enc, tiny_dec)
        with self.assertRaises(RuntimeError):
            strict_padder.build_pad_tokens([0], 5, right_tokens=[0], strict=True)
        fallback = strict_padder.build_pad_tokens([0], 5, right_tokens=[0], strict=False)
        self.assertEqual(len(fallback), 5)


if __name__ == "__main__":
    unittest.main()

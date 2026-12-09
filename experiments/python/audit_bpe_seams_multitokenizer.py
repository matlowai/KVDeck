#!/usr/bin/env python3
"""Cross-Tokenizer Two-Sided BPE Seam Legality Audit (Closes GitHub Issue #2 & Paper #3 Gate #2).

Audits naive padding (`[nl]*r`, `[" "]*r`, `["\\t"]*r`), raw concatenation, left-only
`BpeValidPagePadder`, and two-sided `BpeValidPagePadder` across real production tokenizers:
  - Qwen4 (248k BPE)
  - Inkling 2 Mini (200k TMLv0 BPE)
  - Qwen3 / Qwen2.5 (152k BPE)
  - Meta-Llama-3 (128k Tiktoken-BPE)
  - Ai2 Olmicro 2.7B (100k Tiktoken-BPE)
  - Any user-supplied HF repo / local `tokenizer.json` (e.g. Gemma 4 262k SentencePiece/BPE)

Zero GPU required (pure CPU, fast `tokenizers` / `transformers` fast Rust tokenizer backend).
Saves a clean, portable JSON receipt (zero host paths) for Paper #3 and `docs/BPE_SEAM_AUDIT.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kvlink.bpe_seam import (
    DEFAULT_LEFT_ENDINGS,
    DEFAULT_RIGHT_STARTS,
    audit_tokenizer_seams,
)


def _load_tokenizer_fns(spec: str) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str], int, str]:
    """Load `(encode_ordinary, decode_no_special, vocab_size, backend)` from a JSON file or HF dir/repo."""
    p = Path(spec)
    if p.is_file() and p.suffix == ".json":
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        tok = Tokenizer.from_file(str(p))

        def enc(s: str) -> list[int]:
            return [int(x) for x in tok.encode(s, add_special_tokens=False).ids]

        def dec(ids: list[int]) -> str:
            return tok.decode([int(x) for x in ids], skip_special_tokens=False)

        return enc, dec, int(tok.get_vocab_size()), "tokenizers.Tokenizer"

    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    tok = AutoTokenizer.from_pretrained(spec, trust_remote_code=("olmicro" in spec.lower()))

    def enc_hf(s: str) -> list[int]:
        return [int(x) for x in tok.encode(s, add_special_tokens=False)]

    def dec_hf(ids: list[int]) -> str:
        return tok.decode([int(x) for x in ids], skip_special_tokens=False)

    return enc_hf, dec_hf, int(len(tok)), "transformers.AutoTokenizer"


def _load_real_code_boundaries(dataset_path: Optional[Path] = None) -> tuple[list[str], list[str]]:
    """Extract realistic file endings & starts from SWE-bench / RepoQA if present, else use built-ins."""
    lefts = list(DEFAULT_LEFT_ENDINGS)
    rights = list(DEFAULT_RIGHT_STARTS)
    if dataset_path and dataset_path.exists():
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        seen_l: set[str] = set(lefts)
        seen_r: set[str] = set(rights)
        for task in data[:6]:
            for br in task.get("file_bricks", [])[:4]:
                if len(br) >= 80:
                    tail = br[-80:]
                    head = br[:80]
                    if tail not in seen_l and len(lefts) < 20:
                        lefts.append(tail)
                        seen_l.add(tail)
                    if head not in seen_r and len(rights) < 20:
                        rights.append(head)
                        seen_r.add(head)
    return lefts, rights


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-tokenizer two-sided BPE seam legality audit (Issue #2).")
    ap.add_argument(
        "--tokenizer",
        action="append",
        required=True,
        help="Repeatable `display_name=path_or_repo_id` specification.",
    )
    ap.add_argument("--swebench-json", default="", help="Optional path to swebench_verified_exec.json for real code endings.")
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "experiments/results/issue2_multitokenizer_bpe_seam_audit.json"),
    )
    args = ap.parse_args()

    swe_path = Path(args.swebench_json) if args.swebench_json else None
    left_texts, right_texts = _load_real_code_boundaries(swe_path)
    # Cover key remainders across both 64-token (Qwen4/Olmicro/Llama) and 128-token (Inkling/Gemma4) pages!
    remainders = (1, 2, 3, 4, 7, 15, 31, 63, 64, 95, 127)

    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    print(f"[BPE SEAM AUDIT] left_boundaries={len(left_texts)} x right_boundaries={len(right_texts)} x {len(remainders)} remainders", flush=True)

    for spec in args.tokenizer:
        if "=" not in spec:
            raise ValueError(f"Expected `name=path`, got {spec!r}")
        name, path_or_id = spec.split("=", 1)
        t0 = time.perf_counter()
        enc, dec, vocab_sz, backend = _load_tokenizer_fns(path_or_id)
        res = audit_tokenizer_seams(
            name,
            enc,
            dec,
            left_texts=left_texts,
            right_texts=right_texts,
            remainders=remainders,
        )
        res["vocab_size"] = vocab_sz
        res["loader"] = backend
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        rows.append(res)

        st = res["strategies"]
        print(
            f"  [{name:<24s} vocab={vocab_sz:7d}] "
            f"raw_illegal={res['raw_concat_seams']['illegal_pct']:5.1f}% | "
            f"naive_nl={st['naive_nl']['full_valid_pct']:5.1f}% (dbl_nl={st['naive_nl']['double_nl_pct']:5.1f}%) | "
            f"naive_sp={st['naive_space']['full_valid_pct']:5.1f}% | "
            f"left_only={st['bpe_valid_left_only']['full_valid_pct']:5.1f}% (dbl_nl={st['bpe_valid_left_only']['double_nl_pct']:4.1f}%) | "
            f"two_sided={st['bpe_valid_two_sided']['full_valid_pct']:5.1f}% (dbl_nl={st['bpe_valid_two_sided']['double_nl_pct']:4.1f}%) "
            f"({res['elapsed_s']:.1f}s)",
            flush=True,
        )

    receipt = {
        "benchmark": "issue2_multitokenizer_bpe_seam_audit",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_left_boundaries": len(left_texts),
        "n_right_boundaries": len(right_texts),
        "remainders": list(remainders),
        "cases_per_strategy_per_tokenizer": len(left_texts) * len(right_texts) * len(remainders),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "tokenizers": rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} ({len(rows)} tokenizers audited in {receipt['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

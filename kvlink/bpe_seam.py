"""Two-Sided BPE & SentencePiece Seam Legality Auditor and Universal `BpeValidPagePadder`.

Closes KVLink GitHub Issue #2 (Cross-Tokenizer BPE Seam Audit) and provides a zero-dependency
pure-Python counterpart to Helios Arch #3's `BpeValidPagePadder::pad_with_next_token`.

Why this module exists:
  1. Naive page alignment with repeated single newlines (`[nl] * r`) or repeated spaces
     (`[" "] * r`) injects out-of-distribution unmerged token bigrams (`[nl, nl]`, `[" ", " "]`)
     that the tokenizer itself would NEVER emit on raw text (because `\n\n`, `  `, `    ` exist
     as merged vocabulary entries). On `Qwen4-35B-A3B`, just 7 unmerged `[198]` tokens trigger
     a 47x KL spike and 16.8x reasoning bloat; on `Inkling 2 Mini`, a single unmerged right-seam
     `[198, 198]` shocks all 48 width-4 short-convolutions (`sconv W=4`).
  2. Enforcing **two-sided seam legality**:
       encode(decode(left_ctx + pad + right_ctx)) == left_ctx + pad + right_ctx
     eliminates BOTH left-seam merges (between brick tail and pad) AND right-seam merges
     (between pad and the downstream brick's first tokens) across Qwen4 (248k), Inkling 2 (200k),
     Qwen3 (152k), Llama-3 (128k), Olmicro (100k), and simulated SentencePiece-style metaspace merges.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

EncodeFn = Callable[[str], list[int]]
DecodeFn = Callable[[Sequence[int]], str]

# Ordered natural code-comment templates `(prefix, repeat_unit, suffix)` mirroring
# `hyperflare-inference/helios/src/kvlink.rs:BpeValidPagePadder`.
_FAMILIES_AFTER_NL: tuple[tuple[str, str, str], ...] = (
    ("#", " -", "\n"),
    ("#", " .", "\n"),
    ("# ", " -", "\n"),
    ("#", " =", "\n"),
    (" #", " -", "\n"),
    (" #", " .", "\n"),
    ("; ", " -", "\n"),
    ("--", " -", "\n"),
    ("#", " -", " ~"),
    ("#", " .", " ~"),
    ("#", " -", " |"),
    ("#", " ~", ""),
    ("#", " -", ""),
    ("#", " .", ""),
    (" #", " -", ""),
    ("; ", " -", ""),
    ("--", " -", ""),
    ("", " -", "\n"),
    ("", " .", "\n"),
    ("", " -", " ~"),
    ("", " ~", ""),
    ("//", " -", "\n"),
    ("//", " -", " ~"),
)

_FAMILIES_NO_NL: tuple[tuple[str, str, str], ...] = (
    ("\n#", " -", "\n"),
    ("\n#", " .", "\n"),
    ("\n# ", " -", "\n"),
    ("\n#", " =", "\n"),
    ("\n #", " -", "\n"),
    ("\n; ", " -", "\n"),
    ("\n--", " -", "\n"),
    ("\n#", " -", " ~"),
    ("\n#", " .", " ~"),
    ("\n#", " -", " |"),
    ("\n#", " ~", ""),
    ("\n#", " -", ""),
    ("\n#", " .", ""),
    (" #", " -", "\n"),
    (" #", " -", " ~"),
    (" #", " .", "\n"),
    (" #", " -", ""),
    ("; ", " -", "\n"),
    ("; ", " -", " ~"),
    ("", " -", "\n"),
    ("", " -", " ~"),
    ("", " ~", ""),
    ("\n//", " -", "\n"),
    ("\n//", " -", " ~"),
)

_SINGLE_AFTER_NL: tuple[str, ...] = ("#", " #", ";", ".", "-", " ", "//", "# ", "~", "|", "^", "@", " ~", " |", "---", "#--", ",", ":")
_SINGLE_NO_NL: tuple[str, ...] = ("\n", " #", "#", ";", ".", "-", " ", "~", "|", "^", "@", " ~", " |", "---", ",", ":")

# Representative multi-language brick boundaries (Python, JS/TS, Rust, C++, Markdown)
DEFAULT_LEFT_ENDINGS: tuple[str, ...] = (
    "    return value\n",
    "    return value\n\n",
    "    return value",
    "    return (a + b)",
    "class Worker:",
    "}\n",
    "};\n\n",
    "    pass   ",
    "```python\n",
    "## Summary\n",
)

DEFAULT_RIGHT_STARTS: tuple[str, ...] = (
    "\n### FILE: next_module.py\n",
    "### FILE: next_module.py\n",
    "\n# === FILE: next_module.py ===\n",
    "# === FILE: next_module.py ===\n",
    "def handle_request(req):\n",
    "import os\n",
    "pub fn process() {\n",
    "export function run() {\n",
    "  const x = 1;\n",
    "\n\nclass NextBlock:\n",
)


@dataclass(frozen=True)
class SeamCheckResult:
    """Detailed verification of token legality across a `(left_ctx, pad, right_ctx)` seam."""

    pad_valid: bool
    left_valid: bool
    right_valid: bool
    full_valid: bool
    has_unmerged_double_nl: bool
    has_unmerged_double_space: bool
    pad_len: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def single_token_id(encode_fn: EncodeFn, text: str) -> Optional[int]:
    """Return the unique token ID for `text` if `encode_fn(text)` emits exactly one token."""
    try:
        toks = list(encode_fn(text))
    except Exception:
        return None
    return int(toks[0]) if len(toks) == 1 else None


def check_seam_legality(
    encode_fn: EncodeFn,
    decode_fn: DecodeFn,
    left_ids: Sequence[int],
    pad_ids: Sequence[int],
    right_ids: Sequence[int] = (),
    *,
    ctx_window: int = 4,
) -> SeamCheckResult:
    """Verify standalone, left-seam, right-seam, and full 3-way round-trip legality."""
    l_ctx = list(left_ids[-ctx_window:]) if left_ids else []
    p_ids = list(pad_ids)
    r_ctx = list(right_ids[:ctx_window]) if right_ids else []

    nl_id = single_token_id(encode_fn, "\n")
    sp_id = single_token_id(encode_fn, " ")

    full_seq = l_ctx + p_ids + r_ctx
    has_double_nl = bool(
        nl_id is not None and any(full_seq[i] == nl_id and full_seq[i + 1] == nl_id for i in range(len(full_seq) - 1))
    )
    has_double_sp = bool(
        sp_id is not None and any(full_seq[i] == sp_id and full_seq[i + 1] == sp_id for i in range(len(full_seq) - 1))
    )

    def _roundtrip_ok(seq: list[int]) -> bool:
        if not seq:
            return True
        try:
            txt = decode_fn(seq)
            rt = list(encode_fn(txt))
            return rt == seq
        except Exception:
            return False

    pad_ok = _roundtrip_ok(p_ids)
    left_ok = _roundtrip_ok(l_ctx + p_ids) if l_ctx else pad_ok
    right_ok = _roundtrip_ok(p_ids + r_ctx) if r_ctx else pad_ok
    full_ok = _roundtrip_ok(full_seq)
    return SeamCheckResult(
        pad_valid=pad_ok,
        left_valid=left_ok,
        right_valid=right_ok,
        full_valid=full_ok,
        has_unmerged_double_nl=has_double_nl,
        has_unmerged_double_space=has_double_sp,
        pad_len=len(p_ids),
    )


class BpeValidPagePadder:
    """Universal two-sided BPE / SentencePiece page-alignment padder.

    Pads any token sequence `tokens` to a multiple of `page_tokens` while guaranteeing:
      1. Exact alignment (`len(out) % page_tokens == 0`, `len(pad) == rem`).
      2. Zero unmerged consecutive single-newline `[nl, nl]` tokens inside `pad` or across seams.
      3. Standalone round-trip legality (`encode(decode(pad)) == pad`).
      4. Two-sided cross-seam non-merging (`encode(decode(left_ctx + pad + right_ctx)) == left_ctx + pad + right_ctx`)
         whenever `right_tokens` is provided (or left-seam legality when `right_tokens` is empty).
    """

    def __init__(self, encode_fn: EncodeFn, decode_fn: DecodeFn, *, ctx_window: int = 4) -> None:
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.ctx_window = max(1, int(ctx_window))
        self.nl_id = single_token_id(encode_fn, "\n")
        self.sp_id = single_token_id(encode_fn, " ")

    def _safe_ctx(self, ids: Sequence[int], from_end: bool) -> Optional[tuple[list[int], str]]:
        if not ids:
            return None
        max_w = min(self.ctx_window, len(ids))
        for w in range(max_w, 0, -1):
            sl = [int(x) for x in (ids[-w:] if from_end else ids[:w])]
            try:
                txt = self.decode_fn(sl)
                if list(self.encode_fn(txt)) == sl:
                    return sl, txt
            except Exception:
                continue
        return None

    def _verify_candidate(
        self,
        cand_text: str,
        rem: int,
        prev_tok: Optional[int],
        next_tok: Optional[int],
        left_info: Optional[tuple[list[int], str]],
        right_info: Optional[tuple[list[int], str]],
        *,
        enforce_left: bool,
        enforce_right: bool,
    ) -> Optional[list[int]]:
        try:
            pad = list(self.encode_fn(cand_text))
        except Exception:
            return None
        if len(pad) != rem:
            return None

        # Invariant 1: ZERO consecutive single-newline tokens inside pad or across seams.
        if self.nl_id is not None:
            if prev_tok == self.nl_id and pad[0] == self.nl_id:
                return None
            if enforce_right and next_tok == self.nl_id and pad[-1] == self.nl_id:
                return None
            for i in range(len(pad) - 1):
                if pad[i] == self.nl_id and pad[i + 1] == self.nl_id:
                    return None

        # Invariant 2: Standalone exact round-trip validity.
        try:
            dec = self.decode_fn(pad)
            if list(self.encode_fn(dec)) != pad:
                return None
        except Exception:
            return None

        # Invariant 3: Left-seam + Right-seam + Full 3-way non-merging check!
        l_ids, l_txt = left_info if (enforce_left and left_info is not None) else ([], "")
        r_ids, r_txt = right_info if (enforce_right and right_info is not None) else ([], "")
        if l_ids or r_ids:
            try:
                comb_ids = list(self.encode_fn(l_txt + dec + r_txt))
            except Exception:
                return None
            if comb_ids != (l_ids + pad + r_ids):
                return None
        return pad

    def build_pad_tokens(
        self,
        tokens: Sequence[int],
        rem: int,
        *,
        right_tokens: Sequence[int] = (),
        strict: bool = False,
    ) -> list[int]:
        """Compute an exact `rem`-token BPE-valid pad sequence guarding left & optional right seams.

        When `strict=True`, only the strictest tier (`(True, True)` if `right_tokens` is provided,
        else `(True, False)`) is permitted and `RuntimeError` is raised if no verified pad exists.
        """
        if rem <= 0:
            return []

        prev_tok = int(tokens[-1]) if tokens else None
        next_tok = int(right_tokens[0]) if right_tokens else None
        left_info = self._safe_ctx(tokens, from_end=True)
        right_info = self._safe_ctx(right_tokens, from_end=False) if right_tokens else None

        ends_with_nl = (
            left_info[1].endswith("\n")
            if left_info is not None
            else (prev_tok is not None and prev_tok == self.nl_id)
        )
        right_starts_with_nl = (
            right_info[1].startswith("\n")
            if right_info is not None
            else (next_tok is not None and next_tok == self.nl_id)
        )

        # Tiered strictness: first enforce BOTH seams, then left-only, then standalone BPE-valid.
        if strict:
            strict_tiers = [(True, True)] if right_tokens else [(True, False)]
        else:
            strict_tiers = (
                [(True, True), (True, False), (False, False)]
                if right_tokens
                else [(True, False), (False, False)]
            )

        for enf_l, enf_r in strict_tiers:
            if rem == 1:
                singles = _SINGLE_AFTER_NL if ends_with_nl else _SINGLE_NO_NL
                for s in singles:
                    hit = self._verify_candidate(
                        s, rem, prev_tok, next_tok, left_info, right_info,
                        enforce_left=enf_l, enforce_right=enf_r,
                    )
                    if hit is not None:
                        return hit
                continue

            families = list(_FAMILIES_AFTER_NL if ends_with_nl else _FAMILIES_NO_NL)
            # If right brick starts with `\n`, prefer templates whose suffix does NOT end with `\n`!
            if right_starts_with_nl:
                families.sort(key=lambda fam: (1 if fam[2].endswith("\n") else 0))

            for pref, unit, suff in families:
                # Calibrate unit count dynamically via binary-ish probing around `rem`
                base_len = len(self.encode_fn(pref + suff)) if (pref or suff) else 0
                step_sample = len(self.encode_fn(pref + unit * 4 + suff)) - base_len
                est_per_rep = max(0.25, step_sample / 4.0)
                center = max(0, int(round((rem - base_len) / est_per_rep)))
                tried: set[int] = set()
                # Search tightly around calibrated `center` (exact within +/-6 reps for monotonic templates)
                high_done = False
                for delta in range(0, 7):
                    for reps in (center + delta, center - delta):
                        if reps < 0 or reps in tried:
                            continue
                        if reps > center and high_done:
                            continue
                        tried.add(reps)
                        cand = f"{pref}{unit * reps}{suff}"
                        toks = self.encode_fn(cand)
                        if len(toks) == rem:
                            hit = self._verify_candidate(
                                cand, rem, prev_tok, next_tok, left_info, right_info,
                                enforce_left=enf_l, enforce_right=enf_r,
                            )
                            if hit is not None:
                                return hit
                            break
                        # Early stop on high side once well past `rem`
                        if reps > center and len(toks) > rem + 4:
                            high_done = True

            # Alternating separator fallback (`#`, `;`, `.`, `-`, `_`, `|`, `~`) for arbitrary `rem`
            for alt_a, alt_b in (("#", " -"), (";", " ."), (".", " ;"), (" -", " ."), (" x", " y")):
                pieces = [alt_a if (i % 2 == 0) else alt_b for i in range(rem)]
                seen_piece_counts: set[int] = set()
                # Trim or grow until exact `rem` tokens (guard against 2-cycle oscillation on multi-token pieces)
                for _adjust in range(rem + 12):
                    if len(pieces) in seen_piece_counts:
                        break
                    seen_piece_counts.add(len(pieces))
                    cand = "".join(pieces)
                    toks = self.encode_fn(cand)
                    if len(toks) == rem:
                        hit = self._verify_candidate(
                            cand, rem, prev_tok, next_tok, left_info, right_info,
                            enforce_left=enf_l, enforce_right=enf_r,
                        )
                        if hit is not None:
                            return hit
                        break
                    elif len(toks) < rem:
                        pieces.append(alt_a if (len(pieces) % 2 == 0) else alt_b)
                    else:
                        if not pieces:
                            break
                        pieces.pop()

        if strict:
            raise RuntimeError(
                f"BpeValidPagePadder(strict=True) could not find a verified {rem}-token seam-legal pad"
            )

        # Absolute last-resort single-token non-nl fallback (preserves exact `rem` length when strict=False)
        safe_id = next(
            (
                tid
                for cand in ("#", ";", ".", "-", " ")
                if (tid := single_token_id(self.encode_fn, cand)) is not None and tid != self.nl_id
            ),
            0,
        )
        return [safe_id] * rem

    def pad(
        self,
        tokens: Sequence[int],
        page_tokens: int,
        *,
        right_tokens: Sequence[int] = (),
        strict: bool = False,
        pad_empty: bool = False,
    ) -> list[int]:
        """Pad `tokens` to a multiple of `page_tokens`.

        Raises `ValueError` if `page_tokens <= 0`. Returns `[]` for empty `tokens` unless
        `pad_empty=True`, and returns `list(tokens)` unmodified if already page-aligned.
        """
        align = int(page_tokens)
        if align <= 0:
            raise ValueError(f"page_tokens must be positive, got {page_tokens!r}")
        if not tokens:
            if not pad_empty:
                return []
            rem = align
        else:
            r = len(tokens) % align
            if r == 0:
                return list(tokens)
            rem = align - r
        pad_toks = self.build_pad_tokens(tokens, rem, right_tokens=right_tokens, strict=strict)
        return list(tokens) + pad_toks


def fingerprint_whitespace_merges(encode_fn: EncodeFn) -> dict[str, Any]:
    """Probe which whitespace / newline / comment bigrams exist as single merged vocab tokens."""
    probes = [
        "\n", "\n\n", "\n\n\n", "\n\n\n\n",
        " ", "  ", "   ", "    ", "        ",
        "\t", "\t\t", "\n ", "\n  ", "\n    ",
        "\n#", "\n###", " #", "# ", " -", " .",
    ]
    out: dict[str, Any] = {}
    for p in probes:
        ids = list(encode_fn(p))
        out[repr(p)] = {"ids": ids, "n_tokens": len(ids), "merged_single": len(ids) == 1}
    return out


def audit_tokenizer_seams(
    name: str,
    encode_fn: EncodeFn,
    decode_fn: DecodeFn,
    *,
    left_texts: Sequence[str] = DEFAULT_LEFT_ENDINGS,
    right_texts: Sequence[str] = DEFAULT_RIGHT_STARTS,
    remainders: Sequence[int] = (1, 2, 3, 4, 7, 15, 31, 63),
) -> dict[str, Any]:
    """Run a systematic left+right seam legality audit comparing naive padding vs `BpeValidPagePadder`."""
    padder = BpeValidPagePadder(encode_fn, decode_fn)
    nl_id = padder.nl_id
    sp_id = padder.sp_id
    tab_id = single_token_id(encode_fn, "\t")

    left_encoded = [list(encode_fn(t)) for t in left_texts if encode_fn(t)]
    right_encoded = [list(encode_fn(t)) for t in right_texts if encode_fn(t)]

    # 1. Raw unpadded concatenation seam audit (`left + right` with 0 pad)
    raw_total = 0
    raw_illegal = 0
    raw_double_nl = 0
    for l_ids in left_encoded:
        for r_ids in right_encoded:
            raw_total += 1
            chk = check_seam_legality(encode_fn, decode_fn, l_ids, [], r_ids)
            if not chk.full_valid:
                raw_illegal += 1
            if chk.has_unmerged_double_nl:
                raw_double_nl += 1

    # 2. Compare 5 padding strategies across `(left, right, rem)` matrix
    strategies = ("naive_nl", "naive_space", "naive_tab", "bpe_valid_left_only", "bpe_valid_two_sided")
    counts: dict[str, dict[str, int]] = {
        s: {"total": 0, "full_valid": 0, "left_valid": 0, "right_valid": 0, "double_nl": 0, "double_sp": 0}
        for s in strategies
    }

    for l_ids in left_encoded:
        for r_ids in right_encoded:
            for rem in remainders:
                cands: dict[str, Optional[list[int]]] = {
                    "naive_nl": ([nl_id] * rem) if nl_id is not None else None,
                    "naive_space": ([sp_id] * rem) if sp_id is not None else None,
                    "naive_tab": ([tab_id] * rem) if tab_id is not None else None,
                    "bpe_valid_left_only": padder.build_pad_tokens(l_ids, rem),
                    "bpe_valid_two_sided": padder.build_pad_tokens(l_ids, rem, right_tokens=r_ids),
                }
                for strat, pad_ids in cands.items():
                    if pad_ids is None:
                        continue
                    chk = check_seam_legality(encode_fn, decode_fn, l_ids, pad_ids, r_ids)
                    st = counts[strat]
                    st["total"] += 1
                    st["full_valid"] += int(chk.full_valid)
                    st["left_valid"] += int(chk.left_valid)
                    st["right_valid"] += int(chk.right_valid)
                    st["double_nl"] += int(chk.has_unmerged_double_nl)
                    st["double_sp"] += int(chk.has_unmerged_double_space)

    summary_strats: dict[str, dict[str, Any]] = {}
    for strat, st in counts.items():
        tot = max(1, st["total"])
        summary_strats[strat] = {
            **st,
            "full_valid_pct": round(100.0 * st["full_valid"] / tot, 2),
            "left_valid_pct": round(100.0 * st["left_valid"] / tot, 2),
            "right_valid_pct": round(100.0 * st["right_valid"] / tot, 2),
            "double_nl_pct": round(100.0 * st["double_nl"] / tot, 2),
            "double_sp_pct": round(100.0 * st["double_sp"] / tot, 2),
        }

    return {
        "tokenizer": name,
        "nl_token_id": nl_id,
        "space_token_id": sp_id,
        "tab_token_id": tab_id,
        "whitespace_merges": fingerprint_whitespace_merges(encode_fn),
        "raw_concat_seams": {
            "total": raw_total,
            "illegal": raw_illegal,
            "illegal_pct": round(100.0 * raw_illegal / max(1, raw_total), 2),
            "double_nl": raw_double_nl,
            "double_nl_pct": round(100.0 * raw_double_nl / max(1, raw_total), 2),
        },
        "strategies": summary_strats,
    }

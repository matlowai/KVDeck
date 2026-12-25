"""Whether a file is loaded whole or in part, when only some of it was asked for. One rule for all who ask.

Whole costs the time of storing it, once. In part costs a step of the model each time it comes back for another part. Both come from KVDeck's
own clock on this server, so a slow computer takes long files in part where a fast one loads them. No number of tokens is set by hand, only
what stands in until three times of each kind were measured: the length from which the search takes a file in parts.
"""
from __future__ import annotations

import statistics
from typing import Any, NamedTuple, Optional

from kvlink.studio.mem_search import LONG

OPENED = 2.4  # times that the same file was opened for lines on one day of 26 questions, on average (258 reads of 107 files, Dec 25, 2026)
MEASURED = 3


class Clock(NamedTuple):
    tokens_a_ms: float  # that this server stores
    saved_ms: float  # that the model would take to come back for other parts


def clock(kernel: Any) -> Optional[Clock]:
    stored = [s for s in kernel.perf.stored_lately() if s["tok_per_sec"]]
    steps = list(kernel.step_ms)
    if min(len(stored), len(steps)) < MEASURED:
        return None
    return Clock(sum(s["n_tokens"] for s in stored) / sum(s["elapsed_ms"] for s in stored), OPENED * statistics.median(steps))


def worth_whole(kernel: Any) -> int:
    """Up to how many tokens a file is loaded whole."""
    c = clock(kernel)
    return LONG if c is None else int(c.tokens_a_ms * c.saved_ms)


def because(kernel: Any, tokens: int, whole: bool) -> str:
    """The same in one short line for the person."""
    c = clock(kernel)
    if c is None:
        return f"whole, it is not long ({tokens:,} tokens)" if whole else f"only in part, the whole file has {tokens:,} tokens"
    store, back = (f"{max(1, round(ms / 1000))} s" for ms in (tokens / c.tokens_a_ms, c.saved_ms))
    if whole:
        return f"whole, storing it takes about {store}"
    return f"only in part, storing all {tokens:,} tokens takes about {store}, coming back for more about {back}"

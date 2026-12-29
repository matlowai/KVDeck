"""After an answer of the coding agent the model server reads the beginning of the next question.

Behind the stored files every question brings the agent's rules, its tools and the table of files: about 1,900 tokens, and an AGENTS.md on
top. They are the same for the next question, but a file that the answer has read or changed stands in front of them, so they were read
anew: 0.08 seconds of waiting, 0.25 with a long AGENTS.md (Qwen4-35B-A3B, December 29, 2026). Now that happens while nobody waits.

What is sent is the next question without its question. Nothing of the reply is used, and the connection is closed at its first word: then
the server has read it and keeps the place (`kept_start`). A question gets the same text as without this; if the guess was wrong, the
server reads as much as before. Once for an answer, so a card without questions comes to rest.

A server that runs for some hours is full of kept places. For each new one it lets go of the one that is worth least, and one that nobody
has used yet is worth a quarter: after a single request of somebody else the place was gone (20 of 20). So a second request with another
end follows at once. It reads a few words and makes the place a used one; then it was there also after four others (24 of 24).
"""
from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from kvlink.studio.adapters import HeliosAdapter, takes_kept_at
from kvlink.studio.card_pages import state_pages
from kvlink.studio.second_reader import SecondReader

if TYPE_CHECKING:
    from kvlink.studio.agent_policy import CodingAgentRunner
    from kvlink.studio.kernel import StudioKernel

ENDS = ("### ACTIVE USER REQUEST\n", "### PRIOR CONTEXT\n")  # as the text may go on. They have to differ: the same request twice finds its own end, not the place
STATES = 4  # the server keeps one at the end of the files, one at the place and one at each end of what is sent


class ReadAhead:
    def __init__(self, kernel: StudioKernel) -> None:
        self._k = kernel
        self._lock = threading.Lock()
        self._next: Optional[Callable[[], CodingAgentRunner]] = None
        self._reads: Optional[SecondReader] = None
        self._questions = 0

    def answered(self, next_run: Callable[[], CodingAgentRunner]) -> None:
        """A run is over. `next_run`: makes the one that the next question of this conversation would have."""
        with self._lock:
            self._next = next_run

    def stop(self) -> None:
        """A question comes, or this ends. The connection is cut at once, and the server lets go of it."""
        with self._lock:
            self._next, reads, self._reads = None, self._reads, None
            self._questions += 1
        if reads is not None:
            reads.end()

    def go(self) -> None:
        """The files of the last answer are stored, and it is quiet."""
        with self._lock:
            next_run, self._next, questions = self._next, None, self._questions
        adapter = self._k.adapter
        if next_run is None or not isinstance(adapter, HeliosAdapter) or not adapter.supports_brick_ids or not takes_kept_at(adapter):
            return
        begins = next_run().next_question()
        if begins is None:
            return
        tokens, send = begins
        said = self._k._get_engine_metrics()
        if not adapter.has_room_for(tokens + STATES * state_pages(said) * int(said.get("flare_kv_page_tokens") or 64)):
            return  # the card is full, or somebody waits for a place

        def to_the_first_word(line: SecondReader) -> Iterator[dict[str, Any]]:
            for end in ENDS:
                with contextlib.closing(send(line, end)) as events:  # type: ignore[type-var]
                    for event in events:
                        if event.get("type") in ("ttft", "done"):
                            break
                        yield event

        with self._lock, self._k._lock:
            if questions == self._questions and not self._k.in_the_way():  # else a question has come meanwhile
                self._reads = SecondReader(to_the_first_word)

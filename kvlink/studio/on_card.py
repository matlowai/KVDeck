"""Which bricks this Studio has on the model server, by name, so that a killed Studio leaves nothing on the card.

An ordinary end takes them off. After a kill the next Studio uses those of the open conversation again (`look_for_old_bricks`).
The rest, such as the old text of a file that has changed meanwhile, nobody would ever ask for: it leaves the card as soon as
the deck is joined. If this project is not opened again, another KVDeck of the same person clears up (`kept.Neighbours`). Written down are names of bricks and the server's address, never texts.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

from kvlink.studio.adapters import HeliosAdapter

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

KEY = "on_card"


class OnCard:
    def __init__(self, kernel: StudioKernel) -> None:
        self.kernel = kernel
        self._said: Optional[str] = None
        self._server = ""
        self._first = True
        self._left: set[str] = set()  # of a Studio that has ended without taking them off
        self._alone = kernel.auto_persist and kernel.undo_kept.alone  # else the other Studio may still be using them
        if self._alone:
            try:
                said = json.loads(kernel.time_machine.get_meta(KEY) or "null")
                self._server, self._left = str(said["server"]), {h for h in said["bricks"] if isinstance(h, str)}
            except (ValueError, TypeError, KeyError, RecursionError):
                pass  # there is none, or it is damaged

    def note(self) -> None:
        adapter = self.kernel.adapter
        if not self._alone or not isinstance(adapter, HeliosAdapter):
            return
        with adapter._reader_lock:
            here = adapter._managed | (self._left if self._server == adapter.base_url else set())
        said = json.dumps({"server": adapter.base_url, "bricks": sorted(here)})
        if said != self._said:
            try:
                self.kernel.time_machine.set_meta(KEY, said)
                self._said = said
            except Exception:
                pass  # a full disk is no reason to refuse a question; the next one tries again

    def joined(self) -> None:
        """The deck is joined: what an earlier Studio left there and nobody uses leaves the card."""
        adapter = self.kernel.adapter
        if self._first and isinstance(adapter, HeliosAdapter):
            self._first = False
            self.kernel.kept.neighbours.after_the_dead(adapter)
        if self._left and isinstance(adapter, HeliosAdapter) and self._server == adapter.base_url:
            there = adapter.brick_rows()
            gone: list[str] = []
            with adapter._reader_lock:
                if there is not None and not adapter._plans and not adapter._active_extractions:  # else after the next question
                    gone = sorted((self._left & set(there)) - adapter._managed - adapter._pinned())
                    self._left = set()
            if gone and (gone := sorted(set(gone) - self.kernel.kept.neighbours.loaded(adapter.base_url))):
                adapter._evict_handles(gone)
        self.note()

"""The graphics card's numbers for the page: no question waits for `nvidia-smi` while a recent answer is there."""
from __future__ import annotations

import threading
import time

import pytest

from kvlink.studio import adapters
from kvlink.studio.adapters import GpuReading


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> dict:
    state: dict = {"calls": 0, "answer": {"provenance": "measured", "used_mib": 1}, "gate": threading.Event()}
    state["gate"].set()

    def ask() -> dict:
        state["calls"] += 1
        state["gate"].wait(5)
        return dict(state["answer"])

    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", ask)
    return state


def aged(reading: GpuReading, seconds: float) -> None:
    assert reading._seen
    reading._seen = (reading._seen[0] - seconds, reading._seen[1])


def test_a_recent_answer_is_used_and_an_older_one_is_renewed_in_the_background(card: dict) -> None:
    r = GpuReading()
    assert r.get() == {"provenance": "measured", "used_mib": 1, "age_s": 0.0} and r.get()["used_mib"] == 1 and card["calls"] == 1
    aged(r, 5)
    card["answer"]["used_mib"] = 2
    card["gate"].clear()
    t = time.monotonic()
    old = [r.get() for _ in range(5)]  # nobody waits, and only one new call starts
    assert time.monotonic() - t < 1 and {o["used_mib"] for o in old} == {1} and old[0]["age_s"] >= 5
    card["gate"].set()
    end = time.monotonic() + 5
    while r.get()["used_mib"] != 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert r.get()["used_mib"] == 2 and card["calls"] == 2


def test_a_very_old_answer_and_a_failed_one_are_not_used(card: dict) -> None:
    r = GpuReading()
    r.get()
    aged(r, 60)
    card["answer"]["used_mib"] = 3
    assert r.get()["used_mib"] == 3
    card["answer"] = {"provenance": "unavailable", "used_mib": None}
    aged(r, 60)
    assert r.get()["used_mib"] is None
    card["answer"] = {"provenance": "measured", "used_mib": 4}
    assert r.get()["used_mib"] == 4


def test_two_connections_do_not_share_an_answer(card: dict) -> None:
    GpuReading().get()
    card["answer"]["used_mib"] = 9
    assert GpuReading().get()["used_mib"] == 9

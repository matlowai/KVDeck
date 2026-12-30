"""`keep_thinking` on "what_matters": longer thinking is summed up beside the work, and nobody waits for it.

CPU only. The real kernel, the real coding run and the real chat, with a pretended model.
"""
from __future__ import annotations

import copy
import json
import threading
import time
from typing import Any, Callable, Optional

import pytest

from kvlink.studio import kept_texts, thought_sums, thoughts

from test_cut_while_an_answer_is_made import LINE, MARK, Says, call, cut, hide, studio, works  # noqa: F401
from test_thinking_stays import Thinks, ThinksWithBricks, chat, choose, thought

SHORT = "Decided: the option goes first, because the person said so."
LONG = lambda n: f"Thought {n}. " + " ".join(f"w{n}x{i}" for i in range(900))  # noqa: E731


class SumsUp(Thinks):
    """`has_room` like Flare. `at` is called when it is asked for a sum-up."""

    def __init__(self, *steps: Any) -> None:
        super().__init__(*steps)
        self.small: list[Any] = []
        self.room, self.said_small, self.at = True, SHORT, lambda: None
        self.asked = threading.Event()

    def has_room_for(self, tokens: int) -> bool:
        return self.room

    def stream_completion(self, *, messages: Any, quick: bool = False, **kw: Any) -> Any:
        if not quick:
            yield from super().stream_completion(messages=messages, **kw)
            return
        self.small.append(copy.deepcopy(messages))
        self.asked.set()
        self.at()
        yield {"type": "content", "delta": self.said_small}
        yield {"type": "done", "finish_reason": "stop", "completion_tokens": 9}


class KeepsOthers(SumsUp):
    """A server that does not say whether it has a second place, but keeps other conversations."""

    keeps_other_prompts, has_room_for = True, None


class KeepsOne(KeepsOthers):
    keeps_other_prompts = False


def quiet(k: Any) -> None:
    for _ in range(500):
        t = k.thought_sums._thread
        if t is None or not t.is_alive():
            return
        t.join(0.02)
    raise AssertionError("the worker does not come to an end")


def test_the_sum_up_takes_the_place_when_that_costs_nothing(studio: Any) -> None:  # noqa: F811
    much = " ".join(f"o{i}" for i in range(400))
    first = " ".join(map(LONG, (1, 11, 12)))
    k = studio((first, ["One.", call("list_files")]), ("Hm.", [call("list_files")]), (LONG(2), [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    works(k, "kv_os", {n: lambda: quiet(k) for n in (1, 2, 3)})
    a = k.adapter
    assert first in a.said(2) and SHORT not in a.said(2)  # the newest: the model is just carrying it out
    assert len(a.small) == 2 and "Thought 1." in json.dumps(a.small[0]) and much not in json.dumps(a.small[0])
    now = thought(a.sent[-1])[0]
    assert now.startswith("[Sum-up by KVDeck of what you thought in step 1. The whole text is left out.]\n") and SHORT in now and LONG(1) not in a.said()
    assert thought(a.sent[-1])[1:] == ["Hm.", LONG(2)]


def test_until_it_is_there_the_whole_stands_in_and_the_beginning_stays_the_same(studio: Any) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    go = threading.Event()
    k.adapter.at = lambda: go.wait(10)
    began = time.monotonic()
    works(k, "kv_os", {})  # nobody waits for the sum-up
    assert time.monotonic() - began < 8 and k.adapter.asked.is_set()
    assert [thought(s) for s in k.adapter.sent[1:]] == [[LONG(1)]] * 2 and k.adapter.sent[2][: len(k.adapter.sent[1])] == k.adapter.sent[1]
    go.set()
    quiet(k)
    receipt = k.threads[k.active_thread_id]["turns"][-1]["receipt"]
    assert [s["first"] for s in receipt["thought"]["sums"]] == [1]  # it came after the answer, and is kept with it
    assert k.time_machine.get_turn_frame(k.threads[k.active_thread_id]["turns"][-1]["id"])["receipt"]["thought"]["sums"]
    k.adapter.steps = [("", "Yes.")]
    works(k, "kv_os", {}, "Go on.")
    assert SHORT in k.adapter.said() and LONG(1) not in k.adapter.said()
    choose(k, "full")
    works(k, "kv_os", {}, "Go on.")
    assert LONG(1) in k.adapter.said() and SHORT not in k.adapter.said()


def test_it_is_exchanged_only_where_as_much_leaves_as_is_read_again(studio: Any) -> None:  # noqa: F811
    big = call("read_file", path="big.md")
    k = studio((LONG(1), [big]), (LONG(2), [call("list_files")]), ("", "Done."), kind=SumsUp)
    (k.workspace_root / "big.md").write_text("".join(f"line {i} of the big file, which is long\n" for i in range(2_000)))
    choose(k, "what_matters")
    works(k, "kv_os", {1: lambda: quiet(k), 2: lambda: quiet(k)})
    assert len(k.adapter.small) == 2 and thought(k.adapter.sent[-1]) == [LONG(1), LONG(2)]
    k.adapter.steps = [("", "Yes.")]
    works(k, "kv_os", {}, "Go on.")  # here all is written anew in any case
    assert SHORT in k.adapter.said() and LONG(1) not in k.adapter.said()


def test_short_thinking_is_no_request_and_short_steps_go_together(studio: Any) -> None:  # noqa: F811
    some = " ".join(f"s{i}" for i in range(250))
    k = studio(*[(f"{n} {some}", [call("list_files")]) for n in range(3)], ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    works(k, "kv_os", {n: lambda: quiet(k) for n in (1, 2, 3)})
    assert len(k.adapter.small) <= 1
    k = studio(("Hm.", [call("list_files")]), ("Hm.", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    works(k, "kv_os", {})
    quiet(k)
    assert k.adapter.small == [] and thought_sums.groups([(1, "short")]) == []
    [one] = thought_sums.groups([(1, LONG(1)[:2_000]), (2, LONG(2)), (3, "rest")])
    assert (one.first, one.last) == (1, 2)


@pytest.mark.parametrize("said", ["", "Found: " + "x " * 9_000, "## The change\n\nHere is how to do it.", None])
def test_if_it_fails_the_whole_goes_along(studio: Any, said: Optional[str]) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), ("", "Yes."), kind=SumsUp)
    choose(k, "what_matters")

    def breaks() -> None:
        raise OSError("gone")

    k.adapter.said_small, k.adapter.at = said or "", breaks if said is None else lambda: None
    works(k, "kv_os", {1: lambda: quiet(k)})
    quiet(k)
    works(k, "kv_os", {}, "Go on.")
    assert len(k.adapter.small) == 1 and LONG(1) in k.adapter.said()


def test_without_a_free_place_it_waits(studio: Any) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), ("", "Yes."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.room = False
    works(k, "kv_os", {1: lambda: quiet(k)})
    quiet(k)
    assert k.adapter.small == [] and LONG(1) in k.adapter.said()
    k.adapter.room = True
    works(k, "kv_os", {}, "Go on.")
    quiet(k)
    assert len(k.adapter.small) == 1


def test_one_that_waits_is_tried_again_with_the_next_step(studio: Any) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.room = False
    asked = []

    def room() -> None:
        quiet(k)
        asked.append(len(k.adapter.small))
        k.adapter.room = True

    works(k, "kv_os", {1: room, 2: lambda: (quiet(k), asked.append(len(k.adapter.small)))})
    assert asked == [0, 1]


def test_a_server_that_does_not_say_its_places(studio: Any) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), ("", "Yes."), kind=KeepsOthers)
    choose(k, "what_matters")
    works(k, "kv_os", {1: lambda: (quiet(k), k.adapter.small.append("during the run") if k.adapter.small else None)})
    quiet(k)
    assert len(k.adapter.small) == 1  # after the answer
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), ("", "Yes."), kind=KeepsOne)
    choose(k, "what_matters")
    works(k, "kv_os", {})
    quiet(k)
    works(k, "kv_os", {}, "Go on.")
    assert k.adapter.small == [] and LONG(1) in k.adapter.said()


def test_a_question_cuts_it_off_there(studio: Any) -> None:  # noqa: F811
    from kvlink.studio import stopping

    k = studio((LONG(1), "Done."), ("", "Yes."), kind=KeepsOthers)
    choose(k, "what_matters")
    ended = []

    def until_stopped() -> None:
        ended.append(stopping.current().wait(threading.Event(), 10) if not ended else None)
        stopping.check()

    k.adapter.at = until_stopped
    chat(k, "kv_os")
    assert k.adapter.asked.wait(5)
    began = time.monotonic()
    chat(k, "kv_os")
    assert time.monotonic() - began < 5 and LONG(1) in k.adapter.said()
    quiet(k)
    assert len(k.adapter.small) >= 2  # asked again, after that answer


@pytest.mark.parametrize("how", ["cut", "hide"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_the_doors_hold_for_the_request_and_for_what_came_of_it(studio: Any, how: str, when: str) -> None:  # noqa: F811
    quotes = f"The note says {LINE} and {MARK}. {LONG(2)}"
    k = studio(("", [call("read_file", path="memo.md")]), (quotes, [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.room, k.adapter.said_small = when == "after", f"Found: the note says {LINE}."
    works(k, "kv_os", {})
    quiet(k)
    if when == "after":
        works(k, "kv_os", {}, "Go on.")
        assert LINE in k.adapter.said() and quotes not in k.adapter.said()  # so there is something to lose
    (cut if how == "cut" else hide)(k)
    k.adapter.room = True
    k.adapter.sent.clear()
    k.adapter.small.clear()
    works(k, "kv_os", {}, "Go on.")
    quiet(k)
    chat(k, "legacy")
    assert k.adapter.small == [] and all("the note says" not in k.adapter.said(i).lower() and MARK not in k.adapter.said(i) for i in range(len(k.adapter.sent)))


@pytest.mark.parametrize("other", ["model", "server"])
def test_thinking_that_waits_goes_to_no_other_model_and_no_other_server(studio: Any, other: str) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.room = False
    works(k, "kv_os", {})
    quiet(k)
    if other == "model":
        k.adapter.model_id = "another-one"
    else:
        k.adapter = SumsUp()
    k.adapter.room = True
    k.thought_sums.answered()
    quiet(k)
    assert k.adapter.small == [] and not k.thought_sums._jobs


def test_after_stop_nothing_more_is_asked(studio: Any) -> None:  # noqa: F811
    k = studio((LONG(1), [call("list_files")]), ("", "Done."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.room = False
    for name, _ in k.run_coding_agent_turn("Look.", auto_approve_writes=True, auto_approve_commands=True):
        if name == "tool_result":
            k.abort_coding_agent()
    k.adapter.room = True
    k.thought_sums.answered()
    quiet(k)
    assert k.adapter.small == []


def test_it_says_that_it_is_a_sum_up_and_rests_on_the_same_files() -> None:
    texts = tuple(thoughts.kept(LONG(n), {f"{n}.py"}, set(), 5.0 + n, n) for n in (1, 2))
    said = thought_sums.headed(thought_sums.Group(1, 2, texts), SHORT)
    assert said.startswith(thoughts.SUM_UP) and "steps 1 to 2" in said and isinstance(said, kept_texts.Kept) and said.kind == "thought"
    assert {f for s in said.sources for f in s.files} == {"1.py", "2.py"} and float(said.what[0]) == 6.0

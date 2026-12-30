"""What the model thought in earlier steps and answers goes back to it, as the person has chosen, and never through a door that is closed for the rest.

CPU only. The real kernel, the real coding run and the real chat, with a pretended model that thinks and keeps what it was sent.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.model_settings import leaves_out_earlier_thinking
from kvlink.studio import thoughts
from kvlink.studio.adapters import AnthropicAdapter, HeliosAdapter, HybridOracleAdapter, OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel

from test_cut_while_an_answer_is_made import LINE, MARK, MEMO, MODES, Says, WithBricks, call, cut, hide, lines, studio, works  # noqa: F401

PLAN = "The option goes before the variable, because the person said so."


class Thinks(Says):
    """Each step is (what it thinks, what it says or calls[, how it ends])."""

    context = 262_144

    def takes_thinking(self, model: str) -> bool:
        return True

    def health(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return {**Says.health(self), "model_id": self.model_id, **({"max_model_len": self.context} if self.context else {})}

    def stream_completion(self, *, messages: Any, **kw: Any) -> Any:
        self.sent.append(copy.deepcopy(messages))
        thinks, step, *how = self.steps.pop(0) if self.steps else ("", "Done.")
        for i in range(0, len(thinks), 1_000):
            yield {"type": "think", "delta": thinks[i : i + 1_000], "tokens": i + 1}
        if "repeated" in how:
            yield {"type": "repeated", "text": "The model repeated itself."}
        yield {"type": "content", "delta": step if isinstance(step, str) else "".join(c if isinstance(c, str) else f"<tool_call>{json.dumps(c)}</tool_call>" for c in step)}
        cut_off = "length" in how
        yield {"type": "done", "finish_reason": "length" if cut_off else "stop", "closed_think": not cut_off, "cutoff": cut_off, "completion_tokens": 9, "think_tokens": len(thinks) // 4}


class ThinksWithBricks(WithBricks):
    takes_thinking, context, health = Thinks.takes_thinking, 262_144, Thinks.health

    def stream_completion(self, *, messages: Any, brick_ids: Any = None, **kw: Any) -> Any:
        joined = [t for h in brick_ids or self.joined for t in self.made.get(h, ())]
        yield from Thinks.stream_completion(self, messages=[*messages, {"role": "joined", "content": "\n".join(joined)}], **kw)


KINDS = pytest.mark.parametrize("mode, kind", [("legacy", Thinks), ("kv_os", ThinksWithBricks)])


def choose(k: StudioKernel, how: str) -> None:
    k.update_studio_config({"keep_thinking": how})


def chat(k: StudioKernel, mode: str, question: str = "What else?") -> list[tuple[str, dict[str, Any]]]:
    events = list(k.stream_chat(question, context_mode=mode))
    assert events[-1][0] == "done", events[-1]
    return events


def thought(messages: Any) -> list[str]:
    return [m["reasoning_content"] for m in messages if m.get("reasoning_content")]


# --- the coding agent


@KINDS
def test_each_step_of_the_agent_has_its_own_thinking_letter_for_letter(studio: Any, mode: str, kind: Any) -> None:  # noqa: F811
    first = f"\nFirst I read.\n\n{PLAN}\n" + "Word after word. " * 900
    k = studio((first, ["I look.", call("read_file", path="other.md")]), ("", [call("list_files")]), ("Now I know.", "Done."), kind=kind)
    works(k, mode, {})
    assert thought(k.adapter.sent[0]) == [] and thought(k.adapter.sent[1]) == [first] and thought(k.adapter.sent[2]) == [first]
    before = [m for m in k.adapter.sent[1] if m["role"] != "joined"]
    assert k.adapter.sent[2][: len(before)] == before  # only something behind it, so the server need not read again
    k.adapter.steps = [("", "It is done.")]
    works(k, mode, {}, "And now?")
    sent = k.adapter.said(-1)
    assert PLAN in sent and "Now I know." in sent  # what it thought for the earlier request, too


@KINDS
def test_off_is_letter_for_letter_as_before(studio: Any, mode: str, kind: Any) -> None:  # noqa: F811
    steps = [(PLAN, ["I look.", call("read_file", path="other.md")]), ("More.", "Done."), (PLAN, "Because."), ("Hm.", "Yes."), (PLAN, "Good.")]

    def talk(takes: bool, how: str) -> list[str]:
        k = studio(*copy.deepcopy(steps), kind=kind)
        k.adapter.takes_thinking = lambda model: takes
        k.create_thread()
        choose(k, how)
        works(k, mode, {}, "Look.")
        chat(k, mode, "Why?")
        works(k, mode, {}, "Sure?")
        chat(k, mode, "And?")
        return [k.adapter.said(i) for i in range(len(k.adapter.sent))]

    never, off, full = talk(False, "full"), talk(True, "off"), talk(True, "full")
    assert len(off) == 5 and off == never and PLAN not in "".join(off) and off != full and full[0] == off[0]


def test_an_unreadable_call_goes_and_the_words_and_thoughts_in_front_of_it_stay(studio: Any) -> None:  # noqa: F811
    broken = '<tool_call>{"name": "read_file", "argu'
    k = studio((PLAN, f"I read it now. {broken}"), ("Again.", [call("read_file", path="other.md")]), ("", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    again = [m for m in k.adapter.sent[1] if m["role"] == "assistant"]
    assert again[0]["content"] == "I read it now." and again[0]["reasoning_content"] == PLAN and "argu\"" not in k.adapter.said(1)
    k = studio((f"{PLAN}\n{broken}", ""), ("Again.", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    assert thought(k.adapter.sent[1]) == [f"{PLAN}\n"]


def test_thinking_that_went_round_in_circles_goes_back_up_to_there(studio: Any) -> None:  # noqa: F811
    round_and_round = "Wait, but perhaps the option goes behind it after all, so let me look at that once more. " * 300
    k = studio((f"{PLAN}\n{round_and_round}", [call("list_files")], "repeated"), ("", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    [back] = thought(k.adapter.sent[1])
    assert back.startswith(PLAN) and back.count("once more") == 1 and back.endswith(thoughts.BEFORE_IT_REPEATED)
    k = studio(("the " * 40_000, ""), ("", "Done."), kind=Thinks)
    k.adapter.steps[0] += ("length",)
    works(k, "kv_os", {})
    assert len("".join(thought(k.adapter.sent[1]))) < 200


def test_of_thinking_that_was_cut_off_its_last_part_goes_back(studio: Any) -> None:  # noqa: F811
    much = "".join(f"Case {i}: the value {i * 7919 % 10007} is taken from table {i * 31 % 977}.\n" for i in range(20_000))
    k = studio((much, "", "length"), ("", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    [back] = thought(k.adapter.sent[1])
    assert back.startswith(thoughts.LAST_PART + "Case ") and back.endswith(much[-200:]) and len(back) < len(much) // 10
    assert "OUTPUT CEILING REACHED" in k.adapter.said(1)


# --- the chat


@KINDS
def test_the_chat_knows_what_it_thought_for_an_earlier_answer(studio: Any, mode: str, kind: Any) -> None:  # noqa: F811
    k = studio((PLAN, "The option."), ("Hm.", "Yes."), ("", "So it is."), kind=kind)
    chat(k, mode, "Which goes first?")
    chat(k, mode, "Sure?")
    sent = k.adapter.said(1)
    assert sent.count(PLAN) == 1 and (thought(k.adapter.sent[1]) == [PLAN]) == (mode == "legacy")
    receipt = chat(k, mode, "And?")[-1][1]["receipt"]
    assert receipt["thinking_back"]["answers"] == 2 and receipt["thinking_back"]["tokens"] > 5


@KINDS
def test_the_chat_knows_what_it_thought_before_a_call(studio: Any, mode: str, kind: Any) -> None:  # noqa: F811
    k = studio((PLAN, [call("read_workspace_file", path="other.md")]), ("", "Done."), kind=kind)
    chat(k, mode)
    assert PLAN in k.adapter.said(1) and thoughts.BEFORE_A_CALL in k.adapter.said(1)


# --- after a restart, in a branch, with another model, after Undo


@pytest.mark.parametrize("mode", MODES)
def test_after_a_restart_and_in_a_branch(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio((PLAN, [call("list_files")]), ("Fine.", "Done."), kind=Thinks)
    works(k, mode, {})
    tid = k.active_thread_id
    k.close()
    k = studio(("", "Yes."), ("", "Yes."), ("", "Yes."), kind=Thinks)
    k.select_thread(tid)
    works(k, mode, {}, "Go on.")
    assert PLAN in k.adapter.said()
    branch = k.fork_thread(tid)
    works(k, mode, {}, "Go on.", thread_id=branch["id"])
    assert PLAN in k.adapter.said()
    choose(k, "off")
    works(k, mode, {}, "Go on.", thread_id=tid)
    assert PLAN not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_only_the_model_that_wrote_it_gets_it(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio((PLAN, "One."), ("Hm.", "Two."), ("", "Three."), kind=Thinks)
    chat(k, mode)
    k.adapter.model_id = "Another-30B"
    chat(k, mode)
    assert PLAN not in k.adapter.said() and "One." in k.adapter.said()
    k.adapter.model_id = Says.model_id
    chat(k, mode)
    assert PLAN in k.adapter.said() and "Hm." not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_undo_takes_the_thinking_along_with_the_answer(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio(("", "One."), (PLAN, "Two."), ("", "Three."), ("", "Four."), kind=Thinks)
    chat(k, mode)
    chat(k, mode)
    k.rewind_thread(k.active_thread_id, 1)
    chat(k, mode)
    assert PLAN not in k.adapter.said()
    k = studio((PLAN, "One."), ("", "Two."), kind=Thinks)
    k.create_thread()
    chat(k, mode)
    k.rewind_thread(k.active_thread_id, 0)
    k.undo_event()
    chat(k, mode)
    assert PLAN in k.adapter.said()


# --- what must not come back through it. Each promise is broken on purpose

QUOTES = f"The note says {LINE}, and its mark is {MARK}. So I list the files."


def closes(k: StudioKernel, how: str) -> None:
    if how == "cut":
        cut(k)
    elif how == "hide":
        hide(k)
    else:
        time.sleep(0.01)
        for b in [b for b in k.active_bricks if b.get("file") == "memo.md"]:
            k.forget_brick(b["id"])


@pytest.mark.parametrize("how", ["cut", "hide"])
@KINDS
def test_in_the_middle_of_a_run(studio: Any, mode: str, kind: Any, how: str) -> None:  # noqa: F811
    k = studio(("", [call("read_file", path="memo.md")]), (QUOTES, [call("list_files")]), ("I go on.", [call("read_file", path="other.md")]), ("", "Done."), kind=kind)
    works(k, mode, {2: lambda: closes(k, how)})
    for at in (2, 3):
        assert LINE not in k.adapter.said(at) and MARK not in k.adapter.said(at), at
    assert "I go on." in k.adapter.said(3) if how == "cut" else True


@pytest.mark.parametrize("how", ["cut", "hide", "forget"])
@pytest.mark.parametrize("restart", [False, True])
@KINDS
def test_in_the_next_question_and_after_a_restart(studio: Any, mode: str, kind: Any, how: str, restart: bool) -> None:  # noqa: F811
    k = studio((QUOTES, "I have read it."), kind=kind)
    k.mount_file("memo.md")
    if mode == "legacy":  # there a loaded file does not go along
        k.adapter.steps.insert(0, ("", [call("read_file", path="memo.md")]))
    works(k, mode, {})
    tid = k.active_thread_id
    if restart:
        k.close()
        k = studio(kind=kind)
        k.select_thread(tid)
    works(k, mode, {}, "Go on.")
    assert MARK in k.adapter.said() and LINE in k.adapter.said()  # so there is something to lose
    closes(k, how)
    k.adapter.sent.clear()
    works(k, mode, {}, "Go on.")
    chat(k, mode)
    for at in range(len(k.adapter.sent)):
        assert QUOTES not in k.adapter.said(at) and MARK not in k.adapter.said(at)


@pytest.mark.parametrize("mode", MODES)
def test_it_repeats_what_was_cut_out_of_a_file_that_it_never_had(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio((f"I remember it: {MARK}.", "Fine."), ("", "Yes."), ("", "Yes."), kind=Thinks)
    chat(k, mode)
    chat(k, mode)
    assert MARK in k.adapter.said()
    ids = cut(k)
    chat(k, mode)
    assert MARK not in k.adapter.said()
    k.put_cut_back(ids)
    chat(k, mode)
    assert MARK in k.adapter.said()  # nothing on the disk was changed


def test_a_later_cut_that_nobody_can_compare_keeps_it_out(studio: Any) -> None:  # noqa: F811
    k = studio((f"I remember it: {MARK}.", "Fine."), kind=Thinks)
    chat(k, "kv_os")
    tid = k.active_thread_id
    cut(k)
    (k.workspace_root / "memo.md").write_text(MEMO.replace(MARK, "nothing"))
    k.close()
    k = studio(kind=Thinks)
    k.select_thread(tid)
    chat(k, "kv_os")
    assert MARK not in k.adapter.said()


def test_other_agents_get_none_of_it(studio: Any) -> None:  # noqa: F811
    k = studio((PLAN, "One."), kind=Thinks)
    chat(k, "kv_os")
    turn = k.threads[k.active_thread_id]["turns"][0]
    turn["receipt"]["thought"]["sums"] = [{"first": 1, "last": 1, "text": PLAN}]
    assert PLAN not in json.dumps(k.get_state(actor="agent"), default=str)


# --- room


def test_old_thinking_leaves_before_anything_else(studio: Any) -> None:  # noqa: F811
    long = lambda n: f"Thought {n}. " + " ".join(f"w{n}x{i}" for i in range(9_000))  # noqa: E731
    k = studio((long(0), "Zero."), kind=Thinks)
    k.adapter.context = 131_072
    works(k, "kv_os", {}, "First.")
    k.adapter.steps = [(long(n), [f"Step {n}.", call("read_file", path="other.md", start_line=1, end_line=1)]) for n in range(1, 6)] + [("", "Done.")]
    k.adapter.sent.clear()
    events = works(k, "kv_os", {}, "Second.")
    last = k.adapter.said()
    assert "Thought 5." in last and "Thought 0." not in last and "Thought 1." not in last
    assert all(f"Step {n}." in last for n in range(1, 6)) and "FOLDED" not in last  # the talk itself is whole
    told = [line for line in lines(events) if "no room for all that the model thought" in line]
    assert told and "steps" in " ".join(told)


def test_the_agent_says_it_once_and_again_only_if_more_leaves(studio: Any) -> None:  # noqa: F811
    long = lambda n: f"Thought {n}. " + " ".join(f"w{n}x{i}" for i in range(9_000))  # noqa: E731
    k = studio(*[(long(n), f"Answer {n}.") for n in range(3)], ("", "Three."), ("", "Four."), kind=Thinks)
    k.adapter.context = 131_072
    said = [[line for line in lines(works(k, "kv_os", {}, f"Request {n}.")) if "no room for all that the model thought" in line] for n in range(5)]
    flat = [line for one in said for line in one]
    assert flat and len(flat) == len(set(flat)) and all("Thought" not in line for line in flat)


def test_the_chat_keeps_the_newest_and_says_so_once(studio: Any) -> None:  # noqa: F811
    long = lambda n: f"Thought {n}. " + " ".join(f"w{n}x{i}" for i in range(9_000))  # noqa: E731
    k = studio(*[(long(n), f"Answer {n}.") for n in range(6)], kind=Thinks)
    k.adapter.context = 131_072
    events = [chat(k, "legacy", f"Question {n}") for n in range(6)]
    last = k.adapter.said()
    assert "Thought 4." in last and "Thought 0." not in last and all(f"Answer {n}." in last for n in range(5))
    assert any("no room for all that the model thought" in line for line in lines([e for one in events for e in one]))


def test_a_server_that_refuses_the_length_is_asked_again_without_it(studio: Any) -> None:  # noqa: F811
    from kvlink.studio.too_long import Said, TooLongError

    k = studio((PLAN, "One."), ("", "Two."), kind=Thinks)
    chat(k, "legacy")
    real = k.adapter.stream_completion

    def refuses(*, messages: Any, **kw: Any) -> Any:
        if PLAN in json.dumps(messages):
            raise TooLongError(Said(window=9, asked=9), 9, 9)
        yield from real(messages=messages, **kw)

    k.adapter.stream_completion = refuses
    assert chat(k, "legacy")[-1][1]["ok"] and PLAN not in k.adapter.said()


# --- who takes it


def test_which_servers_and_models() -> None:
    assert HeliosAdapter.takes_thinking(None, "x") and not AnthropicAdapter(api_key="k").takes_thinking("x")
    for owner, field in (("vllm", "reasoning_content"), ("sglang", "reasoning_content"), ("llamacpp", "reasoning_content"), ("library", "reasoning"), ("openai", ""), ("somebody", "")):
        a = OpenAIFallbackAdapter()
        a._note_sizes({"data": [{"id": "m", "owned_by": owner}]})
        assert a.takes_thinking("m") is bool(field)
        if field:
            [m] = a.build_completion_payload("m", [{"role": "assistant", "content": "a", "reasoning_content": "b"}])["messages"]
            assert m == {"role": "assistant", "content": "a", field: "b"}
    assert not HybridOracleAdapter(HeliosAdapter(), object()).takes_thinking("x")
    assert all(map(leaves_out_earlier_thinking, ("Qwen/Qwen3-32B", "Qwen3-8B", "qwen3:8b", "Qwen3.5-35B-A3B", "qwen3_5-9b")))
    assert not any(map(leaves_out_earlier_thinking, ("Qwen4-35B-A3B", "my-Qwen4-35B-A3B-copy", "Qwen3.8-27B", "qwen3_8-27b", "qwen-35b", "Muse-Glimmer", "", None)))


def test_the_setting_is_the_same_in_two_programs(tmp_path: Path) -> None:
    from kvlink.studio.config_registry import RuntimeConfigStore

    here, there = RuntimeConfigStore(tmp_path / "c.json"), RuntimeConfigStore(tmp_path / "c.json")
    assert here.get("keep_thinking") == "full"
    here.update({"keep_thinking": "off"})
    assert there.get("keep_thinking") == "off"
    there.update({"second_try": "on"})
    assert here.get("keep_thinking") == there.get("keep_thinking") == "off"
    with pytest.raises(ValueError):
        here.update({"keep_thinking": "some"})

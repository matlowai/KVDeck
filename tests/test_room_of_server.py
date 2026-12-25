"""What the coding agent reads, keeps and folds when its limits come from the connected server: one rule from 32,000 tokens to a million.

CPU only, the real kernel and agent loop, with a pretended server that says its context and keeps the books of its pages.
"""
from __future__ import annotations

import io
import json

import pytest

from kvlink.studio import adapters
from kvlink.studio import agent_policy as ap
from kvlink.studio.agent_room import TALK, Room, as_file, sure
from kvlink.studio.coding_tools import COMMAND_MAX_CHARS
from kvlink.studio.cut_note import cut_middle

from test_agent_room import Server, ask, k, load, loaded  # noqa: F401  k is the fixture


def big(k, name: str = "big.py", lines: int = 6_000) -> str:
    """A file that is not loaded, about 60 characters a line."""
    (k.workspace_root / name).write_text("".join(f"value_{i} = {i}  # the ash of row {i} grows by the river\n" for i in range(1, lines + 1)))
    return name


def answers(k) -> list[str]:
    return [m["content"] for m in k.adapter.sent[-1]["messages"] if m["role"] == "tool"]


def everything(k) -> str:
    return "\n".join(m["content"] for m in k.adapter.sent[-1]["messages"])


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("context", [32_000, 40_960, 65_536, 81_920, 100_000, 131_072, 200_000, 262_144, 327_680, 524_288, 1_000_000, 1_048_576])
def test_one_rule_from_32_000_to_a_million(context, thinking) -> None:
    room = Room.of(context, thinking=thinking)
    assert room.answer + room.prompt < context and 0 < room.files < room.prompt
    assert room.talk(room.files) >= min(TALK, room.prompt // 3)  # a full deck leaves this for the talk
    assert room.files > context // 20 and room.answer >= context // 4 - 1
    assert room.read_chars(0) >= 12_000 and 3 * room.after_fold(room.files) < 3 * room.prompt
    if thinking and context >= 81_920:
        assert room.answer >= 65_536
    smaller = Room.of(context - 4_096, thinking=thinking)
    assert smaller.answer <= room.answer or smaller.prompt <= room.prompt


def test_the_numbers_for_a_million() -> None:
    room = Room.of(1_048_576)
    assert (room.answer, room.prompt, room.files, room.talk(400_000)) == (262_144, 753_664, 573_440, 353_664)


def test_a_file_is_read_whole(k) -> None:
    name = big(k)
    ask(k, ("read_file", {"path": name}))
    said = answers(k)[0]
    assert "value_1 = 1 " in said and "value_3000 = 3000 " in said and "value_6000 = 6000 " in said and "Cut here" not in said and "omitted" not in said


def test_a_range_of_lines_is_read_whole(k) -> None:
    ask(k, ("read_file", {"path": big(k), "start_line": 1_000, "end_line": 1_600}))
    said = answers(k)[0]
    assert all(f"value_{i} = {i} " in said for i in range(1_000, 1_601)) and "value_999 " not in said and "Cut here" not in said


def test_the_old_numbers_hold_with_the_switch_off(k, monkeypatch) -> None:
    monkeypatch.setattr(ap, "ROOM_FROM_SERVER", False)
    ask(k, ("read_file", {"path": big(k)}), ("read_file", {"path": "big.py", "start_line": 1_000, "end_line": 1_600}))
    whole, part = answers(k)
    assert "chars omitted" in whole and len(whole) < 12_600 and len(part) < 8_600 and "Lines 1" in part


def test_what_does_not_fit_is_cut_at_a_line_and_says_how_to_go_on(k) -> None:
    k.adapter.context = 100_000  # 30,368 tokens for a request, so half of that for one thing read
    name = big(k)
    ask(k, ("read_file", {"path": name}))
    said = answers(k)[0]
    last = int(said.rpartition("start_line=")[2].split(".")[0]) - 1
    assert f"[READ_WINDOW big.py L1..{last}]" in said and f"value_{last} = {last} " in said and f"value_{last + 1} " not in said
    assert f"Lines {last + 1} to 6000 of the range you asked for are not shown. Read on with start_line={last + 1}. The file has 6000 lines.]" in said
    assert 12_000 < len(said) < 46_000
    ask(k, ("read_file", {"path": name, "start_line": last + 1}))
    assert f"value_{last + 1} = {last + 1} " in answers(k)[0]


def test_several_reads_in_one_answer_share_the_room(k) -> None:
    k.adapter.context = 200_000
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("look")
    name, text = big(k, lines=2_500), (k.workspace_root / "big.py").read_text()
    for i in range(6):
        read = {"ok": True, "path": f"{i}.py", "content": text + str(i), "raw_text": text, "window_text": text, "start_line": 1, "end_line": 2_500, "total_lines": 2_500}
        policy.record_tool_outcome({"name": "read_file", "arguments": {"path": f"{i}.py"}}, read, tool_call_id=f"c{i}")
    sizes = [len(m["content"]) for m in policy.session_tail]
    assert sizes[0] > 100_000 and sizes[-1] < 13_000 and sum(sure(s // 4) for s in sizes) < policy.room.prompt


def test_a_loaded_file_is_not_paid_a_second_time_unless_it_is_asked_for_again(k) -> None:
    names = load(k, 2, 20_000)
    ask(k, ("read_file", {"path": names[0]}), ("read_file", {"path": names[0]}), ("read_file", {"path": names[0], "start_line": 5, "end_line": 6}))
    first, second, lines = answers(k)
    assert first.startswith(f"[{ap.WHOLE_IN_FRONT}: f00.py") and len(first) < 300
    assert len(second) > 80_000 and "   5 | value_0" in lines and "   6 | value_0" in lines and "   7 | " not in lines


def test_a_small_loaded_file_is_shown_as_before(k) -> None:
    names = load(k, 2, 2_000)
    ask(k, ("read_file", {"path": names[0]}))
    assert "value_0 = 0" in answers(k)[0]


def test_a_file_that_stands_whole_in_the_talk_is_not_sent_again(k) -> None:
    name = big(k)
    ask(k, ("read_file", {"path": name}), ("read_file", {"path": name}), ("write_file", {"path": name, "content": "value_1 = 2\n" * 4_000}), ("read_file", {"path": name}))
    whole, again, _, after = answers(k)
    assert len(whole) > 300_000 and again.startswith("[YOU HAVE READ THIS FILE WHOLE ABOVE") and len(after) > 48_000


def test_files_that_were_read_and_are_loaded_when_the_talk_is_folded_are_there_once(k) -> None:
    k.adapter.context = 200_000  # 124,822 tokens for a request, 83,215 for files
    names = ["one.py", "two.py", "six.py"]
    for n in names:
        text = (k.workspace_root / big(k, n, 2_600)).read_text()
        (k.workspace_root / n).write_text(text.replace("value", n[:3]))
    k.adapter.steps, k.adapter.sent = [*(("read_file", {"path": n}) for n in names), ("list_files", {})], []
    events = list(k.run_coding_agent_turn("repair it", auto_approve_writes=True))
    folds = [p for e, p in events if e == "context_relief" and "trigger_prompt_tokens" in p]
    assert not [p for e, p in events if e == "error"] and [p["flushed_files"] for p in folds] == [sorted(names)]
    assert "two_2600 = 2600 " in "\n".join(m["content"] for m in k.adapter.sent[2]["messages"])  # first in the talk
    for sent in k.adapter.sent[3:]:  # then as stored files, as many as the context holds, and not in the talk as well
        said, stored = "\n".join(m["content"] for m in sent["messages"]), "\n".join(k.adapter.made[i][1] for i in sent["bricks"])
        assert [stored.count(f"{n}_2600 = 2600 ") for n in ("one", "two", "six")] == [0, 1, 1] and "2600 = 2600 " not in said
        assert "read one.py" in said and "one.py" in next(line for line in said.split("\n") if line.startswith("PUT ASIDE")) and f"[{ap.WHOLE_IN_FRONT}: six.py" in said


def test_a_file_that_the_task_names_comes_back_and_another_one_goes(k) -> None:
    k.adapter.context = 131_072  # 40,960 tokens for files
    names = load(k, 10, 6_000)
    ask(k)
    assert loaded(k) == names[4:]
    k.adapter.steps, k.adapter.sent = [], []
    assert not [p for e, p in k.run_coding_agent_turn("repair f01.py") if e == "error"]
    assert loaded(k) == ["f01.py", *names[5:]] and "f01.py" not in next(line for line in everything(k).split("\n") if line.startswith("PUT ASIDE"))


def test_the_last_steps_stay_word_for_word_when_the_talk_is_folded(k) -> None:
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("look")
    for i in range(60):  # each about 13,000 tokens as they are counted here
        ids = policy.record_assistant_turn("I look on. " * 200, [{"name": "grep_code", "arguments": {"pattern": f"p{i}"}}])
        policy._append_tail_tool_result(ids[0], "grep_code", f"step {i}\n" + "a line of the river\n" * 1_950)
    before = policy._estimate_session_tail_tokens()
    policy._compact_older_tail_turns()
    kept = [m["content"].split("\n")[0] for m in policy.session_tail if m["role"] == "tool"]
    assert 20 < len(kept) < 45 and kept[-1] == "step 59" and len(policy._folded_step_notes) == 60 - len(kept)
    assert sure(policy._estimate_session_tail_tokens()) <= policy.room.after_fold(0) * 1.05 < before
    assert "I look on. " * 199 in policy.session_tail[0]["content"]  # its own words are not cut


def test_the_output_of_a_command_keeps_its_ends_and_says_which_lines_are_missing(k) -> None:
    show = "python3 -c \"[print('row', i, 'of the ash by the river') for i in range(1, 30001)]\""
    k.adapter.steps, k.adapter.sent = [("run_command", {"command": show}), ("run_command", {"command": show.replace('30001', '801')})], []
    list(k.run_coding_agent_turn("run it", auto_approve_writes=True, auto_approve_commands=True))
    long, short = answers(k)
    note = next(line for line in long.split("\n") if line.startswith("[Cut here"))
    first, last = map(int, note.split("sed -n '")[1].split("p'")[0].split(","))
    assert f"\nrow {first - 1} of" in long and f"\nrow {first} of" not in long and f"\nrow {last} of" not in long and f"\nrow {last + 1} of" in long and "\nrow 30000 of" in long
    assert f"lines {first} to {last} of 30000" in note and COMMAND_MAX_CHARS * 8 < len(long) < 75_000
    assert "Cut here" not in short and "omitted" not in short and "\nrow 400 of" in short


def test_a_cut_in_the_middle_of_one_long_line_is_said_too() -> None:
    said = cut_middle("x" * 50_000, 5_000)
    assert len(said) <= 5_000 and "of 50000 characters of this output are not shown" in said
    assert cut_middle("short", 10) == "short"


def test_earlier_requests_of_a_conversation_stay_whole(k) -> None:
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("now", [{"user": f"request {i} " + "u" * 900, "assistant": "a" * 5_000 + f" end {i}"} for i in range(10)])
    said = policy.compose().messages[1]["content"]
    assert all(f"request {i} " in said and f" end {i}" in said for i in range(10)) and "Cut here" not in said


class Text(Server):
    """A server that takes text only, such as vLLM."""

    supports_kv_bricks = supports_brick_ids = False

    def metrics(self):
        return {}


def test_a_server_that_takes_only_text_gets_all_loaded_files_that_fit(k) -> None:
    k.adapter = Text()
    k.adapter.context = 131_072  # 61,440 tokens for a request, 40,960 for files
    names = load(k, 12, 3_000)
    ask(k, ("list_files", {}))
    assert loaded(k) == names
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("look")
    assert policy.compose().safe_tokens > 12 * 3_000  # the files in front count too
    more = load(k, 8, 3_000, start=12)
    ask(k)
    here, said = set(loaded(k)), everything(k)
    in_front = "\n".join(k.adapter.made[i][1] for i in k.adapter.joined)  # the adapter writes these in front of the request
    assert len(here) == 13 and all((f"value_{i} = {i} " in in_front) == (n in here) for i, n in enumerate(names + more))
    aside = next(line for line in said.split("\n") if line.startswith("PUT ASIDE"))
    assert all((n in aside) == (n not in here) for n in names + more)


def test_files_that_go_inside_the_message_are_whole_too(k, monkeypatch) -> None:
    k.adapter = Text()
    names = load(k, 12, 5_000)
    monkeypatch.setattr(k, "sync_kv", lambda **kw: {})  # nothing is put in front by the adapter
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("look")
    said = policy.compose().messages[1]["content"]
    assert all(f"#### MOUNTED BRICK: {n}\n" in said for n in names) and "Cut here" not in said and policy.left_out == []


@pytest.mark.parametrize("item, props, context", [
    ({"id": "m", "max_model_len": 40_960}, None, 40_960),  # vLLM, SGLang
    ({"id": "m", "owned_by": "llamacpp", "meta": {"n_ctx_train": 262_144}}, {"default_generation_settings": {"n_ctx": 32_768}}, 32_768),
    ({"id": "m", "owned_by": "llamacpp", "meta": {"n_ctx_train": 262_144}}, None, None),  # says nothing about how it was started
    ({"id": "gpt", "owned_by": "openai"}, None, None),
])
def test_what_other_servers_say(monkeypatch, item, props, context) -> None:
    server = adapters.OpenAIFallbackAdapter("http://127.0.0.1:9")

    def opened(req, timeout=0):
        body = {"data": [item]} if req.full_url.endswith("/v1/models") else props if req.full_url.endswith("/props") else None
        if body is None:
            raise OSError("404")
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(server, "_open", opened)
    assert ap.context_of_server(server) == context and server._resolve_max_model_len() == context


def test_a_smaller_server_is_not_asked_for_more_than_it_has(k) -> None:
    asked = []
    real = k.adapter.stream_completion
    k.adapter.stream_completion = lambda *a, **kw: (asked.append(kw["max_tokens"]), real(*a, **kw))[1]
    ask(k)
    k.adapter.context = 200_000
    ask(k)
    assert asked[0] == 262_144 and 65_536 <= asked[1] < 200_000


def test_the_estimates_are_on_the_safe_side() -> None:
    assert sure(300) == 400 and as_file(600) == 700

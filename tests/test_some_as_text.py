"""The setting `after_edit` on "some", the default: when the files behind an old line are too many to go along as text, those that still have a removed
line themselves go, if they alone are quick enough. The others go as they are stored. The rule is `after_edit.which`, for the studio and
for `kvdeck chat`; which files have such a line says `FrontStore.holding_lost_lines`. CPU only, with the pretended servers of the
neighbouring tests.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import after_edit
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel
from test_after_an_edit import NEW, OLD, Server, ask, events_of, run_of, server, text_of, told  # noqa: F401 (fixture)
from test_os_brick_fronts import runtime, serve, ws  # noqa: F401 (fixtures)
from test_renewal_order import DECK, body, chat_edit, chat_tokens, edit, k, names, rt, sizes, speed  # noqa: F401 (fixtures)

# ash is edited and loses the line OLD; "same" has it too; "lacks" shares a sentence with ash and waits; the others only stand behind ash
DUE = ["tiny", "large", "middle", "same"]


def sent(server: Server) -> tuple[list[str], list[str]]:  # noqa: F811
    """(files whose text stands in the question, files that are joined)"""
    pages = "".join("".join(own) for own, _ in server.asked_over[-1][1])
    return [n for n in DECK if f"### FILE: {n}.md" in server.said[-1]], [n for n in DECK if f"### FILE: {n}.md" in pages]


def some(k: StudioKernel) -> None:  # noqa: F811
    k.update_studio_config({"after_edit": "some"})


# ---------------------------------------------------------------- the rule


def test_the_rule() -> None:
    due, sizes_ = ["a", "b", "c"], {"a": 5, "b": 2, "c": 3}
    go = lambda how, most, hold: after_edit.which(how, due, lambda ids: sum(sizes_[i] for i in ids) <= most, lambda: hold)  # noqa: E731
    assert go("some", 10, {"b"}) == go("text", 10, {"b"}) == due, "all of them, as without it"
    assert go("some", 9, {"b"}) == ["b"] and go("some", 5, {"c", "b"}) == ["b", "c"]
    assert go("some", 4, {"c", "b"}) == [], "together or not at all"
    assert go("some", 9, set()) == [] == go("text", 9, {"b"}) == go("note", 9, {"b"})


def store(**versions: list[str]) -> bf.FrontStore:
    """A file e that has changed, and files behind a version of it. name -> [the text of e in its front, its own text]"""
    s, texts, recs = bf.FrontStore(None), {}, {}
    for name, (front, own) in versions.items():
        piece = bf.piece_of({"id": "e", "file": "e"}, front, texts)
        recs[name] = {**bf.make_front(bf.piece_of({"id": bf.MAP_ID, "kind": "anchor"}, "map", texts), [piece], own, texts)[1]}
        texts[bf.sha(own)] = own
    s.hold(recs, texts, {})
    return s


def holding(now: str, **versions: list[str]) -> set[str]:
    s = store(**versions)
    s._texts[bf.sha(now)] = now
    return s.holding_lost_lines(list(versions), {"e": bf.sha(now), **{n: bf.sha(own) for n, (_, own) in versions.items()}}, lambda i: versions[i][1])


def test_the_version_in_the_front_of_each_file_counts() -> None:
    """e went from "one" to "two" to "three". Who was stored behind "two" has never read "one"."""
    got = holding("three = 3\n", b=["one = 1\n", "one = 1\n"], c=["two = 2\n", "one = 1\n"], d=["one = 1\n", "two = 2\n"], f=["two = 2\n", "two = 2\n"])
    assert got == {"b", "f"}


def test_a_line_counts_as_a_whole_and_without_the_spaces_around_it() -> None:
    got = holding("new = 2\n", part=["old = 1\n", "very old = 1\n"], longer=["old = 1\n", "old = 1  # why\n"], moved_in=["old = 1\n", "if x:\n    old = 1\n"])
    assert got == {"moved_in"}


def test_lines_that_say_nothing_do_not_link_two_files() -> None:
    assert holding("a = 1\n", b=["a = 1\nelse:\n}\n", "x = 2\nelse:\n}\n"]) == set()
    assert holding("a = 1\n", b=["a = 1\nimport torch\n", "x = 2\nimport torch\n"]) == {"b"}, "a common line does, there is no list of them"


def test_a_text_that_changed_just_now_is_not_kept_under_the_old_name() -> None:
    """The deck has a newer text than the one that is joined: no lines of the one may ever count for the other."""
    s = store(b=["old = 1\n", "old = 1\n"])
    now, first = bf.sha("new = 2\n"), bf.sha("old = 1\n # b\n")
    s._texts[now] = "new = 2\n"
    assert s.holding_lost_lines(["b"], {"e": now, "b": first}, lambda i: "all of it is new\n") == set()
    assert s.lines(first) is None, "still unknown"
    assert s.holding_lost_lines(["b"], {"e": now, "b": first}, lambda i: "old = 1\n # b\n") == {"b"}


# ---------------------------------------------------------------- the studio


def test_only_those_with_the_removed_line_go_as_text(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    events = events_of(k)
    assert sent(server) == (["lacks", "same"], ["ash", "tiny", "large", "middle"]), "lacks goes in any case, it waits for shared wording"
    assert server.said[-1].count(after_edit.SOME_LINE) == 1
    assert server.said[-1].index("### S2 INLINE") < server.said[-1].index(after_edit.SOME_LINE) < server.said[-1].index("### FILE: ")
    step = told(events)["steps"][0]
    assert (step["how"], step["files"], step["as_text"], step["tokens"], step["changed"]) == ("some", 4, 1, sizes(k)["same"], ["ash.md"])
    assert "the one of them that still has a removed line went along as plain text" in told(events)["note"]


def test_nobody_has_chosen(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    assert k.config_store.get("after_edit") == "some"
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    assert told(events_of(k))["steps"][0]["how"] == "some"
    assert sent(server)[0] == ["lacks", "same"] and after_edit.SOME_LINE in server.said[-1]


@pytest.mark.parametrize("how, gone", [("text", ["lacks"]), ("off", ["lacks"])])
def test_what_a_person_has_chosen_stays(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, how: str, gone: list[str]) -> None:  # noqa: F811
    """Their settings file is older than the default. Another setting that they change later leaves it as it is."""
    path = k.config_store._path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"after_edit": how}))
    k.config_store = type(k.config_store)(path)
    k.update_studio_config({"compile_on_save": "off"})
    assert type(k.config_store)(path).get("after_edit") == how == k.config_store.on_disk("after_edit")
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    steps = (told(events_of(k)) or {}).get("steps") or []
    assert [s["how"] for s in steps] == ([] if how == "off" else ["stored"])
    assert sent(server)[0] == gone and after_edit.SOME_LINE not in server.said[-1]


def test_a_settings_file_that_does_not_name_it_gets_the_default(tmp_path: Path) -> None:
    from kvlink.studio.config_registry import RuntimeConfigStore

    path = tmp_path / "settings.json"
    for text in ('{"compile_on_save": "on"}', '{"after_edit": "something else"}', "not json"):
        path.write_text(text)
        assert RuntimeConfigStore(path).get("after_edit") == "some", text


def test_a_server_without_a_known_speed(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 0.0)
    edit(k)
    assert told(events_of(k))["steps"][0]["how"] == "stored" and sent(server)[0] == ["lacks"]


def test_several_questions_at_once(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    before, out = len(server.said), []
    go = lambda i: out.append(list(k.stream_chat("Which?", thread_id=f"t{i}", enable_tools=False, context_mode="kv_os", allow_native_bricks=True)))  # noqa: E731
    ts = [threading.Thread(target=go, args=(i,)) for i in range(4)]  # after more in a row KVDeck stores one of them again first
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert len(out) == 4 and not [e for events in out for e in events if e[0] == "error"]
    assert [told(events)["steps"][0]["how"] for events in out] == ["some"] * 4
    said = server.said[before:]
    assert len(said) == 4
    for text in said:
        assert [n for n in DECK if f"### FILE: {n}.md" in text] == ["lacks", "same"] and text.count(after_edit.SOME_LINE) == 1


def test_when_all_fit_the_request_is_that_of_text(k: StudioKernel, server: Server) -> None:  # noqa: F811
    edit(k)
    asked = []
    for how in ("text", "some"):
        k.update_studio_config({"after_edit": how})
        list(k.stream_chat("Which files hold the old line?", thread_id=f"asked with {how}", enable_tools=False, context_mode="kv_os", allow_native_bricks=True))
        asked.append((server.said[-1], server.asked_over[-1]))
    assert asked[0] == asked[1] and sent(server)[1] == ["ash"] and after_edit.SOME_LINE not in asked[1][0]


def test_above_the_second_they_go_as_stored(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    speed(monkeypatch, sizes(k)["same"] - 1)
    edit(k)
    assert told(events_of(k))["steps"][0]["how"] == "stored" and sent(server)[0] == ["lacks"] and after_edit.SOME_LINE not in server.said[-1]


@pytest.mark.parametrize("spare, how", [(0, "some"), (-1, "stored")])
def test_the_full_card_sees_the_files_that_go(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch, spare: int, how: str) -> None:  # noqa: F811
    some(k)
    edit(k)
    monkeypatch.setattr(k, "_room_for_text", lambda: sizes(k)["same"] + spare)
    assert told(events_of(k))["steps"][0]["how"] == how


def test_nobody_has_the_removed_line(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    speed(monkeypatch, sizes(k)["large"])
    k.write_file("ash.md", body("ash").replace("part 7.", "part seven."), actor="human")
    assert told(events_of(k))["steps"][0]["how"] == "stored" and "same" not in sent(server)[0]


def test_the_next_question_finds_it_as_it_was(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Neither the speed that is measured later nor the next question moves a file, and the server reads the text once."""
    some(k)
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    ask(k)
    first = server.tail_read[-1]
    for tokens in (1, 1e6):
        speed(monkeypatch, tokens)
        ask(k)
        assert sent(server)[0] == ["lacks", "same"] and server.tail_read[-1] < first / 2


def test_one_answer_pays_only_for_what_went(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    speed(monkeypatch, sizes(k)["same"] / 0.3)
    k.write_file("ash.md", text_of("ash", NEW), actor="human")
    asker, seen = after_edit.Asker(), []
    for step in range(6):
        k.write_file("ash.md", text_of("ash", f"from store.v{step} import read_all"), actor="human")
        res = k.sync_kv(for_question=True, skip_mount=True, asker=asker)
        seen.append("same" in names(k, res["as_text_ids"]))
        k.sync_kv(for_question=True, skip_mount=True, asker=asker)
    assert seen == [True] * 3 + [False] * 3 and asker.spent == pytest.approx(0.9) and not asker.some


def test_switched_off_between_two_steps_of_an_answer(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    asker = after_edit.Asker()
    k.sync_kv(for_question=True, skip_mount=True, asker=asker)
    assert asker.some
    k.update_studio_config({"after_edit": "off"})
    k.sync_kv(for_question=True, skip_mount=True, asker=asker)
    assert not asker.some, "the line would say something untrue"


def test_a_run_of_the_coding_agent_keeps_the_files_it_began_with(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    some(k)
    run_of(k, 1)  # its own copies are there before the edit
    speed(monkeypatch, sizes(k)["same"])
    edit(k)
    policy, steps = run_of(k, 4)
    opening = steps[0].messages[1]["content"]
    below = next(line for line in opening.split("\n") if line.startswith("TEXT_BELOW"))
    above = next(line for line in opening.split("\n") if line.startswith("VRAM_ACTIVE"))
    assert "same.md" in below and "lacks.md" in below and "large.md" not in below and all(f"{n}.md" in above for n in ("ash", "tiny", "large", "middle"))
    assert names(k, policy._asker.fixed) == ["same"], "and not the one that waits"
    assert {r.messages[1]["content"] for r in steps} == {opening} and {tuple(r.brick_ids) for r in steps} == {tuple(steps[0].brick_ids)}
    assert [i["how"] for i in policy.after_edit_told] == ["some"]


@pytest.mark.parametrize("room, how", [(1, "some"), (0, "stored")])
def test_an_agent_with_room_for_those_only(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, room: int, how: str) -> None:  # noqa: F811
    some(k)
    edit(k)
    size = next(len(str(b["content"])) for b in k.active_bricks if b.get("file") == "same.md")
    asker = after_edit.Asker(most_chars=size - 1 + room)
    k.sync_kv(for_question=True, skip_mount=True, asker=asker)
    assert asker.infos[0]["how"] == how


# ---------------------------------------------------------------- `kvdeck chat`


def question(rt: Any) -> tuple[list[str], str, str]:  # noqa: F811
    """(the files whose text stands in the question, the question, what the person is told)"""
    events = list(rt.run_turn("Which files hold the old line?"))
    text = "".join(str(m["content"]) for m in rt.engine.chats[-1]["messages"])
    return [n for n in DECK if f"FILE: {n}.md\n" in text], text, " ".join(e["text"] for e in events if e["type"] == "card_full")


def test_chat_only_those_with_the_removed_line(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    rt._workspace_config.update({"after_edit": "some"})
    speed(monkeypatch, chat_tokens(rt, "same", "lacks"))
    chat_edit(rt)
    files, text, said = question(rt)
    assert files == ["lacks", "same"], "there a file that shares a removed sentence is one of them"
    assert text.startswith(f"### LOADED FILES AS PLAIN TEXT\n{after_edit.SOME_LINE}\n\n") and "So only the 2 of them that still have a removed line" in said
    assert len(rt.engine.chats[-1]["kvlink_brick_ids"]) == 1 + 4


@pytest.mark.parametrize("how, tokens", [("some", 1), ("text", 0), ("note", 0)])
def test_chat_as_stored(rt: Any, monkeypatch: pytest.MonkeyPatch, how: str, tokens: int) -> None:  # noqa: F811
    rt._workspace_config.update({"after_edit": how})
    speed(monkeypatch, chat_tokens(rt, "same", "lacks") - tokens)
    chat_edit(rt)
    files, text, said = question(rt)
    assert not files and after_edit.SOME_LINE not in text and "went along as stored" in said


def test_chat_when_all_fit(rt: Any) -> None:  # noqa: F811
    rt._workspace_config.update({"after_edit": "some"})
    chat_edit(rt)
    files, text, said = question(rt)
    assert files == ["tiny", "lacks", "large", "middle", "same"] and after_edit.SOME_LINE not in text and "So they went along as plain text" in said


def test_chat_pays_only_for_what_went(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    rt._workspace_config.update({"after_edit": "some"})
    speed(monkeypatch, chat_tokens(rt, "same", "lacks") / 0.4)
    rt.conversation.new_question("work")
    seen = []
    for step in range(4):
        (rt.workspace_root / "ash.md").write_text(text_of("ash", f"from store.v{step} import read_all"))
        rt.disk.look()
        seen.append(len(rt._due_as_text()))
        assert len(rt._due_as_text()) == seen[-1], "a step without an edit costs nothing more"
    assert seen == [2, 2, 0, 0] and not rt.asker.some


def test_chat_after_the_quiet_time_nothing_is_said_any_more(rt: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    rt._workspace_config.update({"after_edit": "some"})
    speed(monkeypatch, chat_tokens(rt, "same", "lacks"))
    chat_edit(rt)
    assert after_edit.SOME_LINE in question(rt)[1]
    while rt.repairs.step(60.0):
        pass
    files, text, said = question(rt)
    assert not files and after_edit.SOME_LINE not in text and "stored before that" not in said

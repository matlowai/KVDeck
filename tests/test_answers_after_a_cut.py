"""An answer that the model gave before the person cut something out of a file, and that repeats it: those sentences do not go to a model again.

CPU only. The real kernel, the real coding run and the real chat, with a pretended model that keeps what it was sent.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio import cloud_chat, cut_answers, cut_words, fetched, second_look
from kvlink.studio.coding_ab import CodingABCoordinator
from kvlink.studio.kernel import StudioKernel

from test_cut_while_an_answer_is_made import MODES, Says, WithBricks, call, chat, cut, hide, lines, studio, works  # noqa: F401
from test_chat_studio_agent import ask as terminal, ws  # noqa: F401
from test_pilots import Model, world  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401

DOOR = "# House\nThe door code is 4711.\nWe sell the barn to Ash next spring.\nThe garden has a gate.\n" + "".join(f"Tree number {i} is an ash.\n" for i in range(20))
SAID = "The garden has a gate. Its door code is 4711, by the way. And we sell the barn to Ash next spring. Shall I go on?"
SECRETS = {"value": ("4711", "4711"), "sentence": ("We sell the barn to Ash next spring.", "barn to Ash next")}


def ask(k: Any, mode: str, question: str = "What else?") -> tuple[str, list[str]]:
    """The next question in the chat: all that was sent for it, and what the person was told."""
    k.adapter.sent.clear()
    events = [e for e in k.stream_chat(question, context_mode=mode)]
    return "".join(map(k.adapter.said, range(len(k.adapter.sent)))), lines(events)


@pytest.fixture()
def house(studio: Any):  # noqa: F811
    """A project with a file that has something in it, and a conversation in which the model has said it."""
    def make(mode: str = "legacy", *steps: Any, said: str = SAID) -> Any:
        first = [[call("read_workspace_file", path="house.md")]] * (mode == "legacy")  # there a loaded file does not go along
        k = studio(*first, said, *steps, kind=WithBricks if mode == "kv_os" else Says)
        (k.workspace_root / "house.md").write_text(DOOR)
        k.mount_file("house.md")
        assert ask(k, mode, "Tell me about the house.")[0]
        return k
    return make


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("what", SECRETS)
def test_the_chat(house: Any, mode: str, what: str) -> None:
    passage, words = SECRETS[what]
    k = house(mode)
    assert words in ask(k, mode)[0]
    cut(k, "house.md", passage)
    sent, told = ask(k, mode)
    assert words not in sent and "The garden has a gate." in sent and "Shall I go on?" in sent and "[Left out: the person cut this out of house.md.]" in sent
    assert told == ["1 sentence of earlier answers was left out for the model: it repeats something that you cut out of house.md."]
    assert ask(k, mode)[1] == []


WAYS = pytest.mark.parametrize("what", SECRETS)


@pytest.mark.parametrize("mode", MODES)
@WAYS
def test_the_coding_agent(house: Any, mode: str, what: str) -> None:
    passage, words = SECRETS[what]
    k = house(mode)
    k.adapter.sent.clear()
    works(k, mode, {}, "What else?")
    assert words in k.adapter.said(0)
    cut(k, "house.md", passage)
    k.adapter.sent.clear()
    told = lines(works(k, mode, {}, "And now?"))
    assert words not in k.adapter.said(0) and "The garden has a gate." in k.adapter.said(0) and "Shall I go on?" in k.adapter.said(0)
    assert told == ["1 sentence of earlier answers was left out for the model: it repeats something that you cut out of house.md."]
    assert not lines(works(k, mode, {}, "Go on."))


@WAYS
def test_another_model(house: Any, what: str) -> None:
    """Claude, OpenAI and the others get the conversation from here; so do other agents that read it."""
    passage, words = SECRETS[what]
    k = house()
    so_far = lambda: json.dumps(cloud_chat._so_far(k, k.active_thread_id, k.model_view())[0])  # noqa: E731
    assert words in so_far()
    cut(k, "house.md", passage)
    assert words not in so_far() and "Shall I go on?" in so_far()


@WAYS
def test_both_sides_of_a_comparison(studio: Any, what: str) -> None:  # noqa: F811
    passage, words = SECRETS[what]
    k = studio()
    (k.workspace_root / "house.md").write_text(DOOR)
    ab = CodingABCoordinator(k)
    for lane in ("left", "right"):
        k.adapter.steps = [[call("read_file", path="house.md")], SAID]
        assert list(ab.run_ab_turn("Look at the house.", target=lane, execution_mode="sequential"))[-1][0] == "ab_done"
    cut(k, "house.md", passage)
    for lane in ("left", "right"):
        k.adapter.sent.clear()
        events = list(ab.run_ab_turn("What else?", target=lane, execution_mode="sequential"))
        assert words not in k.adapter.said(0) and "Shall I go on?" in k.adapter.said(0)
        assert any("left out for the model" in str(d) for _, d in events)


@pytest.mark.parametrize("when", ["before", "while it answers"])
def test_a_comparison_that_is_opened_again_after_the_place_was_changed(studio: Any, when: str) -> None:  # noqa: F811
    """The right side works in a copy with a list of its own."""
    k = studio([call("read_file", path="house.md")], SAID, [call("read_file", path="house.md")], SAID)
    (k.workspace_root / "house.md").write_text(DOOR)
    ab = CodingABCoordinator(k)
    for name, data in ab.run_ab_turn("Look at the house.", target="both", execution_mode="sequential"):
        if when != "before" and name == "lane_event" and data["event"] == "tool_result" and k._cuts.empty():
            cut(k, "house.md", "4711")
    if when == "before":
        cut(k, "house.md", "4711")
    for folder in (k.workspace_root, Path(ab._session["dir_b"])):
        (folder / "house.md").write_text(DOOR.replace("4711", "8080"))
    k = studio()
    ab = CodingABCoordinator(k)
    for lane in ("left", "right"):
        k.adapter.sent.clear()
        list(ab.run_ab_turn("What else?", target=lane, execution_mode="sequential"))
        assert "4711" not in k.adapter.said(0) and "Shall I go on?" in k.adapter.said(0), lane


@pytest.mark.parametrize("mode", MODES)
@WAYS
def test_what_the_model_said_in_the_same_run(studio: Any, mode: str, what: str) -> None:  # noqa: F811
    passage, words = SECRETS[what]
    k = studio([f"I look. {SAID}", call("read_file", path="house.md")], [call("read_file", path="other.md")], "Done.")
    (k.workspace_root / "house.md").write_text(DOOR)
    k.mount_file("house.md")  # so it can know that before it reads. In the older layout it says it out of nothing here
    told = lines(works(k, mode, {1: lambda: cut(k, "house.md", passage)}))
    assert (words in k.adapter.said(0)) == (mode == "kv_os") and words not in k.adapter.said(1) + k.adapter.said(2)
    assert "I look." in k.adapter.said(1) and "birch hill" in k.adapter.said(2)
    assert told == ["You cut something out of house.md. The model goes on without what it had read there."]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("step", [
    call("grep_code", pattern="4711", path="other.md"),  # finds nothing, so it names no file
    call("run_command", command="echo 47''11"),  # a program prints it and does not say where it is from
])
def test_calls_that_name_no_file(studio: Any, mode: str, step: dict[str, Any]) -> None:  # noqa: F811
    k = studio([step], "Done.")
    (k.workspace_root / "house.md").write_text(DOOR)
    works(k, mode, {1: lambda: cut(k, "house.md", "4711")})
    assert "4711" not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_a_search_of_the_chat_that_finds_nothing(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio([call("grep_code", pattern="4711", path="other.md")], "Done.")
    (k.workspace_root / "house.md").write_text(DOOR)
    chat(k, {1: lambda: cut(k, "house.md", "4711")}, context_mode=mode)
    assert "4711" not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_an_earlier_answer_when_the_cut_comes_during_a_run(house: Any, mode: str) -> None:
    k = house(mode, [call("read_file", path="other.md")], "Done.")
    k.adapter.sent.clear()
    told = lines(works(k, mode, {1: lambda: cut(k, "house.md", "4711")}, "What else?"))
    assert "4711" in k.adapter.said(0) and "4711" not in k.adapter.said(1) and "Shall I go on?" in k.adapter.said(1)
    assert told == ["You cut something out of house.md. The model goes on without what it had read there."]


def test_an_earlier_answer_whose_file_is_not_loaded_any_more(house: Any) -> None:
    """Then nothing else in the first message of the run changes with the cut."""
    k = house("kv_os", [call("read_file", path="other.md")], "Done.")
    k.evict_brick("house.md", actor="human")
    k.adapter.sent.clear()
    works(k, "kv_os", {1: lambda: cut(k, "house.md", "4711")}, "What else?")
    before, after = (json.dumps(sent[:-1]) for sent in k.adapter.sent)  # the last is what the pretended server had joined before
    assert "4711" in before and "4711" not in after and "Shall I go on?" in after


# --- what was cut out is changed after that, or KVDeck was closed -------------------------------------


def edit(k: Any) -> None:
    (k.workspace_root / "house.md").write_text(DOOR.replace("4711", "8080").replace("barn to Ash next spring", "field to nobody"))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("again", [True, False])
@WAYS
def test_cut_then_edited_then_asked(house: Any, studio: Any, mode: str, again: bool, what: str) -> None:  # noqa: F811
    passage, words = SECRETS[what]
    k = house(mode)
    cut(k, "house.md", passage)
    edit(k)
    if again:
        tid = k.active_thread_id
        k = studio("Fine.", kind=WithBricks if mode == "kv_os" else Says)
        k.select_thread(tid)
    sent, told = ask(k, mode)
    assert words not in sent and "Shall I go on?" in sent and told


def test_an_answer_that_is_being_written_at_the_cut(studio: Any) -> None:  # noqa: F811
    """It is kept after the cut, and the passage may be gone when KVDeck is opened again."""
    k = studio([call("read_workspace_file", path="house.md")], SAID)
    (k.workspace_root / "house.md").write_text(DOOR)
    stream = k.stream_chat("Tell me about the house.", context_mode="legacy")
    for name, data in stream:
        if name == "content":
            cut(k, "house.md", "4711")
            edit(k)
            break
    list(stream)
    tid = k.active_thread_id
    assert "4711" in k.threads[tid]["turns"][-1]["assistant"]
    k = studio("Fine.")
    k.select_thread(tid)
    assert "4711" not in ask(k, "legacy")[0]


def test_a_cut_in_another_window(house: Any, studio: Any) -> None:  # noqa: F811
    k = house()
    other = studio()
    cut(other, "house.md", "4711")
    edit(k)
    sent, told = ask(k, "legacy")
    assert "4711" not in sent and told


def test_no_word_of_the_passage_is_kept(house: Any) -> None:
    """Only a mark of each sentence of an answer that repeats it."""
    k = house()
    cut(k, "house.md", "We sell the barn to Ash next spring.\n")
    folder = k._cuts._said_path.parent
    (said,), = [list(json.loads(f.read_text()).values()) for f in folder.glob("*.said")]
    ids = cut(k, "house.md", "The garden has a gate.\nTree number 0")
    texts = "".join(f.read_text(errors="replace").lower() for f in folder.iterdir() if f.suffix in (".json", ".said"))
    assert len(said) == 1 and "barn" not in texts and "tree" not in texts and "gate" not in texts
    assert (k._cuts._said_path.stat().st_mode & 0o077) == 0
    k.put_cut_back(ids)
    assert list(json.loads(k._cuts._said_path.read_text()).values()) == [said]  # it leaves with the cut


def as_an_older_kvdeck(k: Any) -> None:
    k._cuts._said_path.unlink()


@pytest.mark.parametrize("damaged", [True, False])
def test_a_cut_from_before_that_still_fits(house: Any, studio: Any, damaged: bool) -> None:  # noqa: F811
    """Nothing is known of it beside the list, or that is damaged: it is compared now, once for all that is kept."""
    k = house()
    cut(k, "house.md", "4711")
    k._cuts._said_path.write_text("{") if damaged else as_an_older_kvdeck(k)
    tid = k.active_thread_id
    k = studio("Fine.")
    k.select_thread(tid)
    sent, told = ask(k, "legacy")
    assert "4711" not in sent and "Shall I go on?" in sent and told
    edit(k)
    k = studio("Fine.")
    k.select_thread(tid)
    assert "4711" not in ask(k, "legacy")[0]


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_from_before_that_nobody_can_compare(house: Any, studio: Any, mode: str) -> None:  # noqa: F811
    k = house(mode)
    cut(k, "house.md", "4711")
    as_an_older_kvdeck(k)
    edit(k)
    tid = k.active_thread_id
    k = studio("The garden is large.", "Fine.", kind=WithBricks if mode == "kv_os" else Says)
    k.select_thread(tid)
    sent, told = ask(k, mode)
    assert "4711" not in sent and "The garden has a gate. Its" not in sent
    assert told == ["1 earlier answer is left out for the model: it was given before you cut something out of house.md, and KVDeck cannot tell any more whether it repeats that."]
    assert "The garden is large." in ask(k, mode)[0]  # that one is from after the cut


def test_the_cut_holds_if_the_answers_cannot_be_read(house: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = house()

    def broken() -> Any:
        raise OSError("the disk is gone")

    with monkeypatch.context() as m:
        m.setattr(k.time_machine, "said", broken)
        cut(k, "house.md", "4711")
        assert "4711" not in ask(k, "legacy")[0]
    assert "4711" not in ask(k, "legacy")[0] and k._cuts.repeated()


def test_a_damaged_list(house: Any) -> None:
    k = house()
    cut(k, "house.md", "4711")
    k._cuts._path.write_text("{")
    sent, told = ask(k, "legacy")
    assert "4711" not in sent and "Shall I go on?" not in sent
    assert told == ["1 earlier answer is left out for the model, because the list of what you cut out of files cannot be read."]


# --- what stays ----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_a_cut_that_has_nothing_to_do_with_it_changes_no_letter(house: Any, mode: str) -> None:
    k = house(mode)
    (k.workspace_root / "third.md").write_text("one\nThe parrot is called Quintus.\nthree\n" + "".join(f"line {i}\n" for i in range(9)))
    before = ask(k, mode, "What else?")
    k.rewind_thread(k.active_thread_id, 1, restore_context=False)
    cut(k, "third.md", "The parrot is called Quintus.")
    assert ask(k, mode, "What else?") == before


@pytest.mark.parametrize("mode", MODES)
def test_taken_back(house: Any, mode: str) -> None:
    k = house(mode)
    kept = json.dumps(k.threads[k.active_thread_id]["turns"])
    ids = cut(k, "house.md", "4711")
    assert "4711" not in ask(k, mode)[0]
    assert json.dumps(k.threads[k.active_thread_id]["turns"][:1]) == kept
    k.put_cut_back(ids)
    sent, told = ask(k, mode)
    assert "Its door code is 4711, by the way." in sent and "Left out" not in sent and not told
    cut(k, "house.md", "4711")
    assert len(ask(k, mode)[1]) == 1  # that is another change


def test_what_the_person_typed_and_what_stands_elsewhere(house: Any) -> None:
    k = house("legacy", "Yes, 4711 it is.")
    (k.workspace_root / "other.md").write_text("They say: we sell the barn to Ash next spring.\n")
    ask(k, "legacy", "Is it 4711?")
    cut(k, "house.md", "The door code is 4711.\nWe sell the barn to Ash next spring.")
    sent, told = ask(k, "legacy")
    assert "Yes, 4711 it is." in sent and "Its door code is 4711" not in sent  # that it is the code of the door the person has not said
    assert "barn to Ash next spring" in sent and len(told) == 1
    cut(k, "other.md", "we sell the barn to Ash next spring.")  # now it stands nowhere else
    assert "barn to Ash" not in ask(k, "legacy")[0]


def test_the_mark_of_another_cut_is_no_text(house: Any) -> None:
    """Where something was cut out, models read how many letters it had. That number stands there for no other reason."""
    k = house("legacy", said="The oak is 31 years old. The garden has a gate. Shall I go on with it?")
    (k.workspace_root / "house.md").write_text(DOOR + "It was 31 on Sunday.\nThe well is deep and dry in June.\n")
    cut(k, "house.md", "The well is deep and dry in June"[:31])
    cut(k, "house.md", "It was 31 on Sunday.")
    assert "31 years" not in ask(k, "legacy")[0]


def test_switched_off(house: Any) -> None:
    k = house()
    cut(k, "house.md", "4711")
    k.guardrails.switches.set("leave_out_repeats", False)
    sent, told = ask(k, "legacy")
    assert "4711" in sent and not told
    k.guardrails.switches.set("leave_out_repeats", None)
    assert "4711" not in ask(k, "legacy")[0]


def test_let_in_again(house: Any) -> None:
    """The person has the file loaded with this passage: then an answer about it goes along too."""
    k = house()
    ids = cut(k, "house.md", "4711")
    k._cuts.let_in("house.md", DOOR, ids[0])
    assert "4711" in ask(k, "legacy")[0]


def test_most_of_an_answer(house: Any) -> None:
    k = house("legacy", said="The door code is 4711. Fine?")
    cut(k, "house.md", "4711")
    sent, told = ask(k, "legacy")
    assert "Fine?" not in sent and "[This answer is left out here: it repeats what the person cut out of house.md.]" in sent
    assert told == ["1 earlier answer was left out for the model: it repeats something that you cut out of house.md."]


# --- other ways ------------------------------------------------------------------------------------


@WAYS
def test_look_at_it_again(house: Any, what: str) -> None:
    k = house("legacy", "NOTES", "BETTER")
    turn = k.threads[k.active_thread_id]["turns"][-1]["id"]
    cut(k, "house.md", SECRETS[what][0])
    k.adapter.sent.clear()
    with pytest.raises(ValueError, match="repeats something that you have cut out"):
        list(second_look.look_again(k, thread_id=k.active_thread_id, turn_id=turn, context_mode="legacy"))
    assert not k.adapter.sent


def test_a_cut_between_the_two_calls_of_a_second_look(house: Any) -> None:
    k = house("legacy", "NOTES", "BETTER")
    turn, seen = k.threads[k.active_thread_id]["turns"][-1]["id"], []
    k.adapter.sent.clear()
    with pytest.raises(ValueError):
        for name, data in second_look.look_again(k, thread_id=k.active_thread_id, turn_id=turn, context_mode="legacy"):
            seen.append(name)
            if len(k.adapter.sent) == 1 and k._cuts.empty():
                cut(k, "house.md", "4711")
    assert len(k.adapter.sent) == 1


def test_a_text_of_the_person_can_be_looked_at(house: Any) -> None:
    k = house("legacy", "NOTES", "BETTER")
    cut(k, "house.md", "4711")
    assert list(second_look.look_again(k, thread_id=k.active_thread_id, draft="My code is 4711.", context_mode="legacy"))[-1][1]["ok"]


@pytest.mark.parametrize("save", [True, False])
@WAYS
def test_an_answer_that_was_put_away(house: Any, save: bool, what: str) -> None:
    k = house()
    turn = k.threads[k.active_thread_id]["turns"][-1]["id"]
    brick = dict(k.vault_bricks[k.page_out_turn(k.active_thread_id, turn, save_episode=save)["episode_id"]], tier="T1")
    seen = lambda: bool(k.filter_bricks_for_view([brick], k.model_view()))  # noqa: E731
    entity = lambda: k.is_entity_visible_in_view(k.graph.get_entity(brick["id"]), k.model_view()) if save else seen()  # noqa: E731
    cut(k, "other.md", "maple")
    assert seen() and entity()
    ids = cut(k, "house.md", SECRETS[what][0])
    assert not seen() and not entity()
    k.put_cut_back(ids)
    assert seen() and entity()


def test_a_kept_result_that_is_loaded_again(studio: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """What a tool of the chat gave rests in the store after some questions. Put back by hand it still knows which cuts it was made with."""
    k = studio([call("read_workspace_file", path="house.md")], "Done.", kind=WithBricks)
    (k.workspace_root / "house.md").write_text(DOOR)
    monkeypatch.setattr(fetched, "load", lambda *a, **kw: None)  # there is no room to load it
    chat(k, {}, context_mode="kv_os")
    kept = next(b for b in k.active_bricks if b.get("tier") == "T3")
    ent = k.graph.get_entity(kept["id"])
    assert k.is_entity_visible_in_view(ent, k.model_view()) and ent["meta"]["known_cuts"] == []
    cut(k, "house.md", "Tree number 7 is an ash.")
    assert not k.is_entity_visible_in_view(ent, k.model_view())
    back = k.mount_entity(kept["id"])["brick"]
    assert back["known_cuts"] == [] and not k.filter_bricks_for_view([back], k.model_view())


@WAYS
def test_notes(house: Any, studio: Any, what: str) -> None:  # noqa: F811
    passage, words = SECRETS[what]
    k = house()
    note = {"value": "The code of the door is 4711", "sentence": "They sell the barn to Ash next spring"}[what]
    k.working_memory.apply_ops([{"op": "add", "text": note}, {"op": "add", "text": "The garden is large"}])
    k.working_memory.apply_ops([{"op": "add", "text": f"Mine: {note}"}], behind=(), own=True)
    k._sync_w0_brick()
    shown = lambda: k.working_memory.for_model(k.working_memory.snapshot())  # noqa: E731
    before = shown()["markdown"]
    ids = cut(k, "house.md", passage)
    edit(k)
    for told in (shown()["markdown"], json.dumps(shown()["sections"]), str(next(b for b in k.active_bricks if b["id"] == "w0_working_memory")["content"])):
        assert note in told and told.count(note) == 1 and f"Mine: {note}" in told and "The garden is large" in told
    assert len(k.working_memory.snapshot()["sections"]["verified_facts"]) == 3  # the person still sees it
    tid = k.active_thread_id
    k._persist_thread_context(tid)
    k = studio()
    k.select_thread(tid)
    assert shown()["markdown"].count(note) == 1 and len(k.working_memory.snapshot()["sections"]["verified_facts"]) == 3
    k.put_cut_back(ids)
    assert shown()["markdown"].count(note) == before.count(note) == 2


def test_what_an_agent_reads_of_the_conversations(house: Any) -> None:
    """The state of the page for an agent has the answers and how they were made."""
    k = house("legacy", [call("read_workspace_file", path="house.md")], "All read.")
    ask(k, "legacy", "Read it.")
    state = lambda: json.dumps(k.get_state(view=k.model_view())["threads"])  # noqa: E731
    assert state().count("4711") > 1
    cut(k, "house.md", "4711")
    assert "4711" not in state() and "All read." in state() and "Shall I go on?" in state()


# --- the terminal ------------------------------------------------------------------------------------


def on_the_page(ws: Path, server: Any, passage: str) -> None:  # noqa: F811
    """The person cuts it on the page, changes the place, and closes it again."""
    k = StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url=server.url), guardrails=GuardrailsEngine(ws))
    try:
        cut(k, "house.md", passage)
        edit(k)
    finally:
        k.close()


@pytest.mark.parametrize("agent", ["studio", "old"])
@WAYS
def test_kvdeck_chat_goes_on(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], agent: str, what: str) -> None:  # noqa: F811
    """`-c -p`: another program each time, and nothing of the passage is on the disk any more."""
    monkeypatch.setenv("KVDECK_CHAT_AGENT", agent)
    passage, words = SECRETS[what]
    (ws / "house.md").write_text(DOOR)
    texts.says = [SAID, "Fine.", "Fine."]
    assert terminal(ws, texts, "@house.md", "Tell me about the house.")[0] == 0 and terminal(ws, texts, "-c", "And?")[0] == 0
    assert words in json.dumps(texts.asked[1]) and "Shall I go on?" in json.dumps(texts.asked[1])
    on_the_page(ws, texts, passage)
    capsys.readouterr()
    assert terminal(ws, texts, "-c", "What else?")[0] == 0
    sent = json.dumps(texts.asked[2]["messages"])
    assert words not in sent and "Shall I go on?" in sent and "[Left out: the person cut this out of house.md.]" in sent
    assert "left out for the model: it repeats something that you cut out of house.md." in " ".join(capsys.readouterr().err.split())


def test_an_old_cut_in_the_older_agent(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    (ws / "house.md").write_text(DOOR)
    texts.says = [SAID, "Fine."]
    assert terminal(ws, texts, "@house.md", "Tell me about the house.")[0] == 0
    on_the_page(ws, texts, "4711")
    for f in Path.home().rglob("*.said"):
        f.unlink()
    assert terminal(ws, texts, "-c", "What else?")[0] == 0
    sent = json.dumps(texts.asked[1]["messages"])
    assert "4711" not in sent and "Shall I go on?" not in sent and "may have cut something" in sent


def test_notes_and_summaries_of_the_older_agent(ws: Path, texts: Texts) -> None:  # noqa: F811
    from kvlink.os_core import KVOSRuntime

    (ws / "house.md").write_text(DOOR)
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url=texts.url), offline=True, enable_time_machine=False)
    try:
        board = rt.compactor.board
        board.apply_ops([{"op": "add", "text": "The code of the door is 4711"}, {"op": "add", "text": "The garden is large"}], behind=["house.md"])
        board.apply_ops([{"op": "add", "text": "Mine: 4711"}], behind=(), own=True)
        cap = {"capsule_id": "C1", "summary": "Found the door code 4711", "behind": ["house.md"], "own": False}
        assert "is 4711" in rt.notes_to_tell() and not rt.cut_answers.goes(cut_answers.Note(cap["summary"], own=False, behind=frozenset({"house.md"})))
        k = StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url=texts.url), guardrails=GuardrailsEngine(ws))
        cut(k, "house.md", "4711")
        k.close()
        told = rt.notes_to_tell()
        assert "is 4711" not in told and "Mine: 4711" in told and "The garden is large" in told
        rt._w0_capsules = [cap, {**cap, "capsule_id": "C2", "summary": "Looked at the garden"}]
        board.reset()
        said = rt.build_live_memory_tail("What else?")
        assert "4711" not in said and "Looked at the garden" in said
    finally:
        rt.close()


# --- agents from outside ------------------------------------------------------------------------------


class Tells(Model):
    def stream_completion(self, *a: Any, **kw: Any) -> Any:
        self.asked.append(json.dumps(kw.get("messages"), ensure_ascii=False))
        yield {"type": "content", "delta": SAID}
        yield {"type": "done", "finish_reason": "stop"}


@WAYS
def test_an_answer_that_an_agent_fetches_again(world: Any, what: str) -> None:  # noqa: F811
    passage, words = SECRETS[what]
    (world.project / "house.md").write_text(DOOR)
    (world.project / "long.md").unlink()  # it has a line 4711
    srv = world.studio(Tells())
    srv.kernel.mount_file("house.md")
    c = world.client()
    first = c.tool("ask", question="Tell me about the house.")[2]
    fetch = lambda: json.dumps([c.tool("result", id=first["id"]), c.tool("result", id=first.get("turn") or first["id"]), c.tool("read_conversation")])  # noqa: E731
    assert fetch().count(words) >= 2
    cut(srv.kernel, "house.md", passage)
    assert words not in fetch().replace(first["id"], ""), fetch()
    assert fetch().count("Shall I go on?") >= 2


def test_the_report_of_a_helper(world: Any) -> None:  # noqa: F811
    (world.project / "house.md").write_text(DOOR)
    (world.project / "long.md").unlink()
    srv = world.studio(Tells())
    c = world.client()
    helper = c.tool("start_helper", task="Tell me about the house.")[2]
    fetch = lambda: json.dumps(c.tool("result", id=helper["id"]))  # noqa: E731
    assert fetch().count("4711") == 2
    cut(srv.kernel, "house.md", "4711")
    assert "4711" not in fetch() and fetch().count("Shall I go on?") == 2 and fetch().count("Report of helper") == 1


# --- the rule ----------------------------------------------------------------------------------------


def left(passage: str, answer: str, elsewhere: str = "", prose: bool = True) -> str:
    units = cut_words.units(passage, prose)
    return cut_words.without(answer, cut_words.repeats(answer, units.without(cut_words.those_in(units, elsewhere))), "x") or ""


@pytest.mark.parametrize("passage, answer", [
    ("The door code is 4711.", "It is 47 11."), ("The door code is 4711.", "It is 4-7-1-1."), ("4711", "The code is 4711."),
    ("It costs 4,200,000 euros.", "| house | 4.200.000 |"), ("It costs 4200000 euros.", "About 4,200,000 euros."), ("Due on 2027-03-14.", "On 2027/03/14? No, 2027-03-14."),
    ("The margin is 7 %.", "So the margin is 7 % then."), ("Ash leaves on May 3.", "Ash leaves\non May 3."), ("We fire Al in Q3.", "Al goes."),
    ("The password is swordfish.", "It is swordfish."), ("swordfish", "Try swordfish."), ("password: 'swordfish'", "It is swordfish."),
    ("Das Passwort lautet Schwertfisch.", "Es ist Schwertfisch."), ("\u6697\u8a3c\u756a\u53f7\u306f\u685c\u3002", "\u305d\u308c\u306f\u6697\u8a3c\u756a\u53f7\u3067\u3059\u3002"),
])
def test_what_repeats_a_passage(passage: str, answer: str) -> None:
    assert left(passage, answer) == ""


@pytest.mark.parametrize("passage, answer, elsewhere", [
    ("The price is 4,200,000 euros.", "It has 200 rooms.", ""),
    ("The garden is large and the house was painted by a friend of the family in the summer.", "In the summer I like a large house.", "large house summer"),
    ("The code is 4711.", "The code is 4711.", "code: 4711, the code is 4711"),  # it stands there too
    ("flag: true\nThe old mill burned down in a night.", "Is that true?", ""),
    ("Der alte Garten liegt hinter dem Haus am Fluss und die Mauer ist aus Stein, wie das Tor und der Turm.", "Das Haus ist rot.", "Das ist der Weg, und die Bank ist aus Holz wie dem"),  # in German every noun has a capital
])
def test_what_does_not(passage: str, answer: str, elsewhere: str) -> None:
    assert left(passage, answer, elsewhere) == answer


def test_a_name_in_a_program_is_a_word() -> None:
    code = "class Shelf:\n    def put(self, Item, into):\n        return Basket(Item, into)"
    assert left(code, "A Basket holds it. Good.", prose=False) == "A Basket holds it. Good."
    two = "It gives back a Basket for the Item. That is all that there is to say of it here."
    assert left(code, two, prose=False) == "[x] That is all that there is to say of it here."


def test_only_the_sentence_goes_and_code_loses_a_line() -> None:
    assert left("4711", "One. It is 4711! Two (e.g. three).\n\nFour.") == "One. [x] Two (e.g. three).\n\nFour."
    assert left("4711", "Look:\n```\na = 1\nb = 4711\nc = 3\n```\nThat is it.") == "Look:\n```\na = 1\n[x]\nc = 3\n```\nThat is it."
    assert left("4711 and 4712", "It is 4711. It was 4712. The rest of it stands here as it was before, whole.") == "[x] The rest of it stands here as it was before, whole."
    text = "\u0130stanbul, the \u00dfharp one. It is 4711. And more of it here."
    assert left("4711", text) == text.replace("It is 4711.", "[x]")


# --- found by the reader of December 28, 2026 ----------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_a_second_cut_in_the_moment_before_the_first_comparison(house: Any, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The look for a request knows the cuts from before it. The answers are compared a moment later, and then there can be one more."""
    k = house(mode, [call("read_file", path="other.md")], [call("read_file", path="other.md")], "Done.")
    cut(k, "other.md", "maple")
    look, to_do = k.cut_answers.look, []

    def later() -> Any:
        while to_do:
            to_do.pop()()
        return look()

    monkeypatch.setattr(k.cut_answers, "look", later)
    works(k, mode, {1: lambda: to_do.append(lambda: cut(k, "house.md", "4711"))}, "What else?")
    assert "4711" not in k.adapter.said()


def test_what_stood_elsewhere_too_and_is_hidden_there_later(house: Any) -> None:
    k = house()
    (k.workspace_root / "third.md").write_text("The door code is 4711.\n")
    cut(k, "house.md", "4711")
    assert "4711" in ask(k, "legacy")[0]
    hide(k, "third.md")
    assert "4711" not in ask(k, "legacy")[0]


def test_one_word_of_the_passage_alone_reads_no_files(house: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """It is not enough for a sentence to go, so nobody has to know whether it stands elsewhere."""
    k = house("legacy", "The barn is red.", "Fine.")
    cut(k, "house.md", "We sell the barn to Ash next spring.")
    ask(k, "legacy")
    read: list[str] = []
    monkeypatch.setattr(k.cut_answers, "_read", lambda name: read.append(name) or "")
    assert "The barn is red." in ask(k, "legacy")[0] and not read


def test_a_table_that_was_cut_out() -> None:
    """It has thousands of numbers. They are found as single ones are, and a text is gone through once for all of them."""
    table = "\n".join(f"| {i} | {7919 * i} | {i}.{i % 90 + 10} |" for i in range(3000))
    wanted = cut_words.units(table)
    assert len(wanted.numbers) > 5000
    text = "It is 791,900 here. Then 79 19 there. Not 1791900, but 1.11 or 12. "
    alone = {n for n in wanted.numbers if cut_words.those_in(cut_words.Units(numbers=frozenset({n})), text)}
    assert {"791900", "7919", "111", "12"} <= alone == cut_words.those_in(wanted, text).numbers
    began = time.thread_time()
    cut_words.those_in(wanted, text + "And 12 more of it. " * 20000)
    assert time.thread_time() - began < 5  # one after the other it took more than twenty


@pytest.mark.parametrize("mode", MODES)
def test_an_answer_of_the_coding_agent_that_is_being_written_at_the_cut(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio([call("read_file", path="house.md")], SAID)
    (k.workspace_root / "house.md").write_text(DOOR)
    real, n = k.adapter.stream_completion, []

    def stream(**kw: Any) -> Any:
        n.append(1)
        for event in real(**kw):
            yield event
            if len(n) == 2 and event["type"] == "content":
                cut(k, "house.md", "4711")
                edit(k)

    k.adapter.stream_completion = stream
    done = works(k, mode, {}, "Look at the house.")[-1][1]
    tid = done.get("thread_id") or k.active_thread_id
    assert "4711" in k.threads[tid]["turns"][-1]["assistant"]
    k = studio("Fine.", kind=WithBricks if mode == "kv_os" else Says)
    k.select_thread(tid)
    assert "4711" not in ask(k, "legacy")[0]


def test_a_deleted_conversation_that_undo_brings_back(house: Any, studio: Any) -> None:  # noqa: F811
    k = house()
    tid = k.active_thread_id
    k.create_thread(title="Another")
    k.delete_thread(tid, aside=True)
    cut(k, "house.md", "4711")
    edit(k)
    k.undo_event(next(e["id"] for e in k.undo_stack if e["kind"] == "thread_delete"))
    k = studio("Fine.")
    k.select_thread(tid)
    assert "4711" not in ask(k, "legacy")[0]


@pytest.mark.parametrize("mode", MODES)
def test_a_word_at_the_start_of_a_line_of_a_command(studio: Any, mode: str) -> None:  # noqa: F811
    """In the JSON of a call the line end before it is written as two characters, and one of them is a letter."""
    k = studio([call("run_command", command="echo hi\nswordfish")], [call("list_files")], "Done.")
    (k.workspace_root / "house.md").write_text(DOOR + "The password is swordfish.\n")
    works(k, mode, {1: lambda: cut(k, "house.md", "The password is swordfish.")})
    assert "swordfish" not in k.adapter.said()


@pytest.mark.parametrize("mode", MODES)
def test_two_cuts_one_of_them_in_the_file_of_the_search(studio: Any, mode: str) -> None:  # noqa: F811
    k = studio([call("read_file", path="house.md")], [call("grep_code", pattern="4711", path="other.md")], [call("list_files")], "Done.")
    (k.workspace_root / "house.md").write_text(DOOR)
    works(k, mode, {2: lambda: (cut(k, "other.md", "maple"), cut(k, "house.md", "4711"))})
    assert "4711" not in k.adapter.said()

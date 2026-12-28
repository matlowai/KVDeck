"""An answer that rests on a file hidden since goes to no model any more: not to a service, not to the local one, also not by way of a later answer.

Pretended servers as in `test_model_choice`. No network, no key, no GPU.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from kvlink.studio import old_answers, second_look
from kvlink.studio.kernel import StudioKernel
from test_look_again import NOTES, SECOND, look
from test_model_choice import CHOICES, ask, everything, far, near, studio  # noqa: F401
from test_stop_answer import Model, Question, Studio, in_words, studios  # noqa: F401

CLAUDE, GEMINI = CHOICES["claude"][0], CHOICES["gemini"][0]


def hide(k: StudioKernel, *patterns: str) -> None:
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": p, "mode": "deny"} for p in patterns]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def says(m: Model, *texts: str) -> None:
    m.scripts = [[("text", t), ("end",)] for t in texts]


def put_away(s: Studio, name: str) -> None:
    s.kernel.evict_brick(name, actor="human")


def why(s: Any) -> str:
    """In few words, since GitHub shows 300 letters. Once, on December 28, 2026, the second and third answer rested on nothing there, and it could not be
    brought about anywhere else: was the first answer not sent along, was the file taken for hidden, or was it not noted what the answer rests on?"""
    k = s.kernel
    known = [sorted(v[0]) for v in k.__dict__.get("_files_behind_turns", {}).values()]
    hidden = old_answers.hidden_now(k, ["diary.md"], k._effective_chat_view(s.thread))
    ents = [(e.tags, e.also) for e in k.graph.entities.at("file://diary.md")]
    return f"known {known} hidden {sorted(hidden)} sent {s.sent} paged {[t.get('paged_out') for t in s.turns(s.thread)]} mode {k.guardrails.evaluate_path_mode('diary.md')[:2]} tags {ents}"


@pytest.fixture()
def talk(studio: Studio, near: Model, far: Model) -> Studio:  # noqa: F811
    """The first answer has the diary in front of it, the second one only the first answer, the third one only the second."""
    (studio.workspace / "diary.md").write_text("The code is MARZIPAN.\n")
    studio.kernel.mount_file("diary.md")
    says(near, "It is MARZIPAN.")
    ask(studio, "What is the code?").end()
    put_away(studio, "diary.md")
    says(far, "You said MARZIPAN.")
    ask(studio, "Which one was it?", CLAUDE).end()
    says(near, "Once more: MARZIPAN.")
    ask(studio, "And again?").end()
    studio.sent = ["MARZIPAN" in json.dumps(asked) for m in (near, far) for asked in m.asked]  # type: ignore[attr-defined]  # for `why`
    near.asked.clear()
    far.asked.clear()
    return studio


@pytest.mark.parametrize("next_one", ["", CLAUDE, GEMINI])
@pytest.mark.parametrize("how", ["hidden", "restart", "renamed", "renamed twice, restart"])
def test_a_chain_of_answers(talk: Studio, near: Model, far: Model, next_one: str, how: str) -> None:  # noqa: F811
    k, s = talk.kernel, talk
    assert [t["receipt"]["behind"] for t in s.turns(s.thread)] == [["diary.md"]] * 3, why(s)
    assert s.turns(s.thread)[1]["receipt"]["answered_by"]["files"] == []  # the page shows what was loaded for this answer
    if how.startswith("renamed"):
        (s.workspace / "attic").mkdir()
        (s.workspace / "diary.md").rename(s.workspace / "notes.md")
        k.list_files(actor="human")
        if "twice" in how:
            (s.workspace / "notes.md").rename(s.workspace / "attic/old.md")
            k.list_files(actor="human")
        hide(k, "attic/**", "notes.md")
    else:
        hide(k, "diary.md")
    if "restart" in how:
        again = StudioKernel(s.workspace, adapter=k.adapter, state_dir=s.workspace.parent / "state")
        s.http.kernel, s.kernel = again, again
        s.headers["X-Studio-Human-Token"] = again.guardrails.human_token
        assert [t["receipt"]["behind"] for t in again.threads[s.thread]["turns"]] == [["diary.md"]] * 3
    q = ask(s, "And now?", next_one)
    assert q.end()["ok"]
    got = everything(far if next_one else near)
    assert "MARZIPAN" not in got and got.count(old_answers.WITHHELD) == 3
    assert all(said in got for said in ("What is the code?", "Which one was it?", "And again?"))  # the person's own words
    assert [p["text"][:46] for n, p in q.events if n == "card_full"] == ["3 earlier answers are left out for the model: "]
    assert s.kernel.threads[s.thread]["turns"][-1]["receipt"]["behind"] == []  # it had none of them, so it stays
    says(near, "Fine.")
    near.asked.clear()
    q = ask(s, "Go on.")
    assert q.end()["ok"] and not [p for n, p in q.events if n == "card_full"]  # said once
    assert everything(near).count(old_answers.WITHHELD) == 3 and "whole" in everything(near)


def test_nothing_is_left_out_as_long_as_nothing_is_hidden(talk: Studio, near: Model) -> None:  # noqa: F811
    hide(talk.kernel, "another.md")
    (talk.workspace / "diary.md").unlink()
    ask(talk, "And now?").end()
    assert everything(near).count("MARZIPAN") == 3 and old_answers.WITHHELD not in everything(near)


def test_an_old_conversation_stays_usable_and_what_is_not_known_is_said_once(talk: Studio, near: Model, far: Model) -> None:  # noqa: F811
    for t in talk.kernel.threads[talk.thread]["turns"]:
        del t["receipt"]["behind"]
    talk.kernel.__dict__["_files_behind_turns"].clear()
    hide(talk.kernel, "diary.md")
    first, second = ask(talk, "And now?", CLAUDE), ask(talk, "And?")
    assert first.end()["ok"] and second.end()["ok"]
    assert everything(far).count(old_answers.WITHHELD) == 1 and "You said MARZIPAN." in everything(far)
    line, = [p["text"] for q in (first, second) for n, p in q.events if n == "card_full"]
    assert line.startswith("An earlier answer is left out") and line.endswith(old_answers.UNSURE)


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
def test_a_run_of_the_coding_agent(talk: Studio, near: Model, mode: str) -> None:  # noqa: F811
    def run(message: str) -> Any:
        return Question(talk, "/api/studio/agent/run", {"message": message, "thread_id": talk.thread, "context_mode": mode}).end()

    talk.kernel.threads[talk.thread]["mode"] = mode
    says(near, "I know MARZIPAN.")
    done = run("Use it.")
    assert talk.turns(done["thread_id"])[-1]["receipt"]["behind"] == ["diary.md"]
    hide(talk.kernel, "diary.md")
    near.asked.clear()
    run("Once more.")
    assert "MARZIPAN" not in everything(near) and old_answers.WITHHELD in everything(near)
    near.asked.clear()
    ask(talk, "And here?").end()
    assert "MARZIPAN" not in everything(near)


def test_what_a_run_has_read_stands_behind_it(studio: Studio, near: Model, far: Model) -> None:  # noqa: F811
    (studio.workspace / "diary.md").write_text("The code is MARZIPAN.\n")
    near.scripts = [[("call", "read_file", {"path": "diary.md"}), ("end",)], [("text", "It is MARZIPAN."), ("end",)]]
    Question(studio, "/api/studio/agent/run", {"message": "Look.", "thread_id": studio.thread, "context_mode": "legacy"}).end()
    hide(studio.kernel, "diary.md")
    ask(studio, "And?", CLAUDE).end()
    assert "MARZIPAN" not in everything(far) and old_answers.WITHHELD in everything(far)


@pytest.mark.parametrize("next_one", ["", CLAUDE])
def test_a_hidden_answer_is_not_read_again(talk: Studio, near: Model, far: Model, next_one: str) -> None:  # noqa: F811
    hide(talk.kernel, "diary.md")
    q = look(talk, {"turn_id": talk.turns(talk.thread)[1]["id"], **({"answer_with": next_one} if next_one else {})})
    q.end()
    assert ["hidden from models now" in p["error"] for n, p in q.events if n == "error"] == [True] and near.asked == far.asked == []
    q = look(talk, {"task": "Say it", "draft": "MARZIPAN", "behind": ["diary.md"]})  # an answer that is kept nowhere
    q.end()
    assert near.asked == []
    says(near, NOTES, SECOND)
    assert look(talk, {"draft": "My own MARZIPAN"}).end()["ok"]  # the person's own words


def test_a_second_version_rests_on_the_first_and_on_both_calls(studio: Studio, near: Model, far: Model, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    for name in ("one", "two"):
        (studio.workspace / f"{name}.md").write_text(f"{name}\n")
    studio.kernel.mount_file("words.py")
    says(near, "It rains.")
    ask(studio, "Write.").end()
    turn = studio.turns(studio.thread)[0]["id"]
    put_away(studio, "words.py")
    studio.kernel.mount_file("one.md")
    says(near, NOTES, SECOND)
    q = look(studio, {"turn_id": turn})
    real = second_look.stopping.stopped
    q.end()
    mine = studio.turns(studio.thread)[0]["receipt"]["second_look"]
    assert mine["files"] == ["one.md"] and mine["behind"] == ["one.md", "words.py"] and real() is False
    hide(studio.kernel, "one.md")
    ask(studio, "And?", CLAUDE).end()
    assert SECOND not in everything(far) and old_answers.WITHHELD in everything(far)
    far.asked.clear()
    studio.post("/api/studio/chat/look_again/choose", {"thread_id": studio.thread, "turn_id": turn, "shown": 0})
    ask(studio, "And?", CLAUDE).end()
    assert "It rains." in everything(far)  # the first version never had it


def test_the_files_of_the_first_call_count_too(studio: Studio, near: Model, far: Model) -> None:  # noqa: F811
    """A file is loaded for the first call and put away before the second."""
    (studio.workspace / "diary.md").write_text("MARZIPAN\n")
    studio.kernel.mount_file("diary.md")
    seen = []
    for name, payload in second_look.look_again(studio.kernel, thread_id=studio.thread, draft="A line.", context_mode="legacy", answerer=studio.http.cloud_manager.answerer(CLAUDE)):
        if name == "look" and payload["step"] == 2:
            put_away(studio, "diary.md")
        seen.append((name, payload))
    done = seen[-1][1]["look"]
    assert done["files"] == done["behind"] == ["diary.md"] and "MARZIPAN" in json.dumps(far.asked[0]) and "MARZIPAN" not in json.dumps(far.asked[1])


def test_an_agent_that_reads_the_state_is_not_told_the_names(talk: Studio) -> None:
    from kvlink.studio.kernel import CallerView

    said = json.dumps(talk.kernel.get_state(view=CallerView(principal="agent", view_id="agent"))["threads"])
    assert "behind" not in said and "What is the code?" in said

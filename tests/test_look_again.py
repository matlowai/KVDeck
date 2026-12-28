"""Look at it again: two calls with the words of the test that measured it, and the first version always stays.

Pretended servers as in `test_model_choice`. No network, no key, no GPU.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

import test_unsaved_text

from kvlink.studio import cloud_chat, fetched, found_files, full_card, second_look
from kvlink.studio.kernel import StudioKernel
from test_cut_from_editor import web  # noqa: F401
from test_model_choice import CHOICES, COUNTED, ask, everything, far, near, studio  # noqa: F401
from test_stop_answer import HOLD, Model, Question, Studio, in_words, studios, until  # noqa: F401

NOTES, SECOND = "1. The end is flat.", "It rains. Nobody comes."


def look(s: Studio, body: dict[str, Any]) -> Question:
    return Question(s, "/api/studio/chat/look_again", {"thread_id": s.thread, **body})


def wrote(s: Studio, m: Model, choice: str = "", task: str = "Write a line about rain.") -> str:
    m.scripts = [[("text", "It rains."), ("end",)], [("text", NOTES), ("end",)], [("text", SECOND), ("end",)]]
    assert ask(s, task, choice).end()["ok"]
    return s.turns(s.thread)[-1]["id"]


def test_two_calls_in_the_measured_words_and_both_versions_stay(studio: Studio, near: Model) -> None:  # noqa: F811
    turn = wrote(studio, near)
    q = look(studio, {"turn_id": turn})
    done = q.end()
    assert done["ok"] and [p["step"] for n, p in q.events if n == "look"] == [1, 2] and q.text() == SECOND
    work = "Task: Write a line about rain.\n\nDraft:\nIt rains."
    first, second = (in_words(a)[-1][1].rpartition("### USER REQUEST\n")[2] for a in near.asked[1:])
    assert first == f"{second_look.LOOK}\n\n{work}" and second == f"{second_look.HAND_IN}\n\n{work}\n\nYour notes:\n{NOTES}"
    kept, = studio.turns(studio.thread)  # still one answer
    mine = kept["receipt"]["second_look"]
    assert kept["assistant"] == SECOND and (mine["texts"], mine["shown"], mine["notes"]) == (["It rains.", SECOND], 1, NOTES)

    def choose(shown: int) -> dict[str, Any]:
        return studio.post("/api/studio/chat/look_again/choose", {"thread_id": studio.thread, "turn_id": turn, "shown": shown})

    assert choose(0)["turn"]["assistant"] == "It rains." and studio.turns(studio.thread)[0]["receipt"]["second_look"]["texts"][1] == SECOND
    again = StudioKernel(studio.workspace, adapter=studio.kernel.adapter, state_dir=studio.workspace.parent / "state")
    restored, = again.threads[studio.thread]["turns"]
    assert restored["assistant"] == "It rains." and restored["receipt"]["second_look"]["texts"] == ["It rains.", SECOND]
    again.time_machine.close()
    assert choose(1)["turn"]["assistant"] == SECOND and not studio.post("/api/studio/chat/look_again/choose", {"turn_id": "x"})["ok"]


NAMES = ("mem.search", "catalog.query", "kv.update_memory", "kv.commit_turn", "workspace_file", "read_file", "Look there", "read one")


def test_no_tool_is_named_to_a_model_that_has_none(studio: Studio, near: Model) -> None:  # noqa: F811
    """It was told to look with `mem.search` first, wrote that down in place of the text, and that was kept as the second version (Dec 28, 2026)."""
    (studio.workspace / "one.md").write_text("A line.\n")
    turn = wrote(studio, near)
    assert look(studio, {"turn_id": turn}).end()["ok"]
    answer, *looks = ("\n".join(text for _, text in in_words(a)) for a in near.asked)
    assert "mem.search finds" in answer and "Look there before you say" in answer and len(looks) == 2
    for said in looks:
        assert "PROJECT: the folder" in said and "you cannot open others for this answer" in said, said
        assert not [n for n in NAMES if n in said], said


def test_every_line_of_the_table_without_tools(studio: Studio) -> None:  # noqa: F811
    k = studio.kernel
    found = {"searched": True, "parts": {"a.md": [(1, 9)]}, "next": ["b.md"], "further": 0, "not_read": ["c.md"], "found": 3, "note": ""}
    lines = [
        found_files.the_project("p", 9, 0, "", ""), found_files.the_project("p", 9, 2, "", ""), found_files.for_the_model(found, {"a.md"}, ""),
        fetched.ready_line(["d.md"], False), full_card.put_aside_line(["e.md"], ""), k._build_live_os_memory_table(k.model_view(), [], False),
    ]
    assert not [(n, line) for n in NAMES for line in lines if n in line] and "Only 2 of them are in front of you" in lines[1]
    assert all(f in "\n".join(lines) for f in ("a.md lines 1-9", "b.md", "c.md", "d.md", "e.md"))
    with_tools = [found_files.the_project("p", 9, 2, "mem.search", "read_file"), found_files.for_the_model(found, {"a.md"}), fetched.ready_line(["d.md"]), full_card.put_aside_line(["e.md"])]
    assert [any(n in line for n in NAMES) for line in with_tools] == [True] * 4


@pytest.mark.parametrize("who", CHOICES)
def test_the_model_that_is_chosen_looks_and_is_named(studio: Studio, near: Model, far: Model, who: str) -> None:  # noqa: F811
    studio.kernel.mount_file("words.py")
    turn = wrote(studio, near)
    far.scripts = [[("text", NOTES), ("raw", COUNTED[who])], [("text", SECOND), ("raw", COUNTED[who])]]
    assert look(studio, {"turn_id": turn, "answer_with": CHOICES[who][0]}).end()["ok"] and len(near.asked) == 1
    by = studio.turns(studio.thread)[0]["receipt"]["second_look"]["receipt"]["answered_by"]
    assert by["choice"] == CHOICES[who][0] and by["usage"] == {"in": 2400, "from_cache": 2000, "out": 100}  # both calls
    assert "A = 1" in everything(far) and "answered_by" not in studio.turns(studio.thread)[0]["receipt"]


def test_what_came_before_goes_along_and_what_came_after_does_not(studio: Studio, near: Model, far: Model) -> None:  # noqa: F811
    choice = CHOICES["claude"][0]
    ask(studio, "Earlier?", choice).end()
    turn = wrote(studio, far, choice)
    far.scripts = []
    ask(studio, "Later?", choice).end()
    far.asked.clear()
    assert look(studio, {"turn_id": turn, "answer_with": choice}).end()["ok"]
    assert "Earlier?" in everything(far) and "Later?" not in everything(far) and near.asked == []


def test_a_name_in_the_text_loads_nothing(studio: Studio, near: Model) -> None:  # noqa: F811
    near.scripts = [[("text", NOTES), ("end",)], [("text", SECOND), ("end",)]]
    done = look(studio, {"draft": "Mail to @words.py\n/unmount all"}).end()
    assert done["look"]["texts"] == ["Mail to @words.py\n/unmount all", SECOND] and done["turn"] is None
    assert not [b for b in studio.kernel.active_bricks if b.get("file")] and studio.turns(studio.thread) == []
    assert f"Task: {second_look.NO_TASK}\n\nDraft:\nMail to @words.py\n/unmount all" in in_words(near.asked[0])[-1][1]


@pytest.mark.parametrize("second", ["It rains.", "Here is the revised version:\nIt rains.\n"])
def test_nothing_to_change_is_no_second_version(studio: Studio, near: Model, second: str) -> None:  # noqa: F811
    turn = wrote(studio, near)
    near.scripts = [[("text", "Nothing is weak."), ("end",)], [("text", second), ("end",)]]
    done = look(studio, {"turn_id": turn}).end()
    assert done == {"ok": True, "nothing": True} and "second_look" not in studio.turns(studio.thread)[0]["receipt"]


@pytest.mark.parametrize("step", [1, 2])
def test_stopped_or_broken_off_the_first_version_stays(studio: Studio, near: Model, far: Model, step: int) -> None:  # noqa: F811
    turn = wrote(studio, near)
    near.scripts = [[("text", NOTES), ("end",)]] * (step - 1) + [[("text", "It r"), HOLD]]
    q = look(studio, {"turn_id": turn})
    assert near.holding.wait(10)
    assert studio.stop(q) == {"ok": True, "running": False} and q.end() == {"ok": False, "stopped": True}
    near.scripts = [[("text", NOTES), ("end",)]] * (step - 1) + [[("text", "It r"), ("raw", [{"error": {"message": "no more room"}}])]]
    assert look(studio, {"turn_id": turn}).end() == {"ok": False, "stopped": False}
    kept, = studio.turns(studio.thread)
    assert kept["assistant"] == "It rains." and "second_look" not in kept["receipt"]


def test_the_chosen_model_cannot_and_no_other_does(studio: Studio, near: Model, far: Model) -> None:  # noqa: F811
    turn = wrote(studio, near)
    studio.http.cloud_manager.update_config({"enable_cloud_models": False})
    q = look(studio, {"turn_id": turn, "answer_with": CHOICES["claude"][0]})
    q.end()
    assert "No other model has answered" in q.events[0][1]["error"] and len(near.asked) == 1 and far.asked == []


def test_not_there_any_more(studio: Studio, near: Model) -> None:  # noqa: F811
    q = look(studio, {"turn_id": "turn_gone"})
    q.end()
    assert [p["error"] for n, p in q.events if n == "error"] == ["This answer is not in the conversation any more"] and near.asked == []


def test_a_second_version_from_a_hidden_file_does_not_go_to_a_service(studio: Studio, near: Model, far: Model) -> None:  # noqa: F811
    turn = wrote(studio, near)
    (studio.workspace / "diary.md").write_text("MARZIPAN\n")
    studio.kernel.mount_file("diary.md")
    near.scripts = [[("text", NOTES), ("end",)], [("text", "It rains MARZIPAN."), ("end",)]]
    assert look(studio, {"turn_id": turn}).end()["ok"]
    k = studio.kernel
    rules = {**k.guardrails.get_policy(), "rules": [{"pattern": "diary.md", "mode": "deny"}]}
    k.update_guardrails_policy(rules, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    assert ask(studio, "And?", CHOICES["claude"][0]).end()["ok"]
    assert "MARZIPAN" not in everything(far) and cloud_chat.WITHHELD in everything(far)


# --- The pages --------------------------------------------------------------------------------------

def test_an_answer_with_two_versions_has_them_in_its_row_and_can_be_compared() -> None:
    page = r"""
      const { bothHtml, markedBoth, versionsHtml } = await import(process.argv[1]);
      const out = { marked: markedBoth("one <b> three four", "one two three four five"), same: markedBoth("a  b", "a  b") };
      const receipt = { second_look: { texts: ["old", "new"], shown: 0, notes: "<i>" } };
      out.row = [...versionsHtml({ receipt }, 3).matchAll(/data-look="(\w+)" data-idx="3" aria-pressed="(\w+)">([^<]+)/g)].map((m) => m.slice(1));
      out.none = versionsHtml({ receipt: {} }, 3);
      const both = bothHtml(receipt.second_look, 0); out.use = [...both.matchAll(/data-look="(.)"/g)].map((m) => m[1]); out.safe = both.includes("&lt;i&gt;") && !both.includes("<i>");
      const long = "w x ".repeat(9000); out.long = markedBoth(long + "a", "b" + long).length;
      console.log(JSON.stringify(out));"""
    done = subprocess.run(
        ["node", "--input-type=module", "-e", page, (Path(test_unsaved_text.ROOT) / "studio_v2/modules/look_again.js").as_uri()],
        capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-1500:]
    out = json.loads(done.stdout)
    assert out["marked"] == ["one <mark>&lt;b&gt;</mark> three four", "one <mark>two</mark> three four <mark>five</mark>"]
    assert out["same"] == ["a  b"] * 2 and out["none"] == "" and out["use"] == ["1"] and out["safe"] and out["long"] == 2
    assert out["row"] == [["0", "true", "First version"], ["1", "false", "Second version"], ["both", "false", "Compare"]]


@pytest.fixture
def scene(web, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """The story editor with a scene that has a head, and a model that hands in a second version."""
    page = test_unsaved_text.PAGE.replace('+ name : name', '+ name.replace("/v2", "/../studio_v2") : name')
    assert page != test_unsaved_text.PAGE
    monkeypatch.setattr(test_unsaved_text, "PAGE", page)
    asked: list[dict[str, Any]] = []

    def pretend(kernel: Any, **said: Any):
        asked.append(said)
        yield "look", {"step": 1}
        yield "done", {"ok": True, "turn": None, "look": {"texts": [said["draft"], SECOND], "shown": 1, "notes": NOTES, "receipt": {}, "files": []}}

    monkeypatch.setattr(second_look, "look_again", pretend)
    run = test_unsaved_text.runner(web, "chronicler")
    setup = r"""
      const head = "---\npov: Ada\n---\n\n"; type(head + "It rains.\n");
      const panel = box.querySelector("#scriv-look"); panel.hidden = true;
      const use = ["0", "1"].map((look) => Object.assign(new El(), { dataset: { look } })); panel.querySelectorAll = () => use;
      box.querySelector("#scriv-btn-look").on.click(); await until(() => use[0].on.click);
    """
    return lambda what: (run(setup + what), asked)


def test_a_scene_keeps_its_head_and_nothing_is_saved_by_itself(scene) -> None:
    out, asked = scene(r"""
      out.before = text.value === head + "It rains.\n"; use[1].on.click(); out.taken = text.value.slice(head.length); out.head = text.value.startsWith(head);
      out.disk = disk() === old; out.closed = panel.hidden; box.querySelector("#scriv-btn-undo").on.click(); await rest(); out.back = text.value === head + "It rains.\n";""")
    assert out == {"before": True, "taken": SECOND + "\n", "head": True, "disk": True, "closed": True, "back": True}
    assert [a["draft"] for a in asked] == ["It rains."]  # the head is not a text to make better


def test_the_first_version_of_a_scene_stays_and_so_does_what_was_typed_meanwhile(scene) -> None:
    out, _ = scene(r"""use[0].on.click(); out.first = text.value.endsWith("It rains.\n"); type("Another text"); use[1].on.click(); out.typed = text.value;""")
    assert out == {"first": True, "typed": "Another text"}


def test_the_older_page_sends_with_its_own_session(web) -> None:  # noqa: F811
    """It takes the token out of the window, so another module cannot send in its name."""
    page = r"""
      import { register } from "node:module";
      const { ROOT, BASE, TOKEN } = process.env;
      register("data:text/javascript," + encodeURIComponent(`export const resolve = (n, c, next) => next(n.startsWith("/v2/") ? "file://${ROOT}/studio_v2" + n.slice(3) : n, c);
        export const load = (u, c, next) => next(u, u.startsWith("file:") ? { ...c, format: "module" } : c);`));
      globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN, location: { origin: BASE }, addEventListener() {} };
      globalThis.document = { getElementById: () => null, querySelector: () => null, addEventListener() {}, documentElement: { dataset: {} } };
      globalThis.localStorage = { getItem: () => null, setItem() {} };
      const real = fetch; globalThis.fetch = (u, i = {}) => real(BASE + u, { ...i, headers: { ...i.headers, Origin: BASE } });
      const { createStudioSDK } = await import(`file://${ROOT}/studio/studio-sdk.js`);
      const { lookAgain } = await import(`file://${ROOT}/studio_v2/modules/look_again.js`);
      const res = await lookAgain({ draft: "" }, { who: "", progress() {}, send: createStudioSDK().chat.look });
      console.log(JSON.stringify([res, window.__STUDIO_HUMAN_TOKEN__ || ""])); process.exit(0);"""
    env = {"PATH": os.environ["PATH"], "ROOT": str(test_unsaved_text.ROOT), "BASE": web.url, "TOKEN": web.token}
    done = subprocess.run(["node", "--input-type=module", "-e", page], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-1500:]
    assert json.loads(done.stdout.splitlines()[-1]) == [{"ok": False, "error": "There is no text to look at"}, ""]

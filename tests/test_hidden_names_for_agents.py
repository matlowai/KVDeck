"""What KVDeck tells an agent about earlier things names no file that the person has hidden since: steps, Undo, what a command changed, notes.

A real Studio, the real connector and the way in for the tools of the page. The model is pretended, no card.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from kvlink.studio.pilot_actions import Party
from test_pilot_rights import Page, choose, quick, press, waiting  # noqa: F401
from test_pilots import ROOT, hide, person, until, world  # noqa: F401


def load(srv, path: str) -> None:
    code, said = person(srv, "POST", "/api/studio/kv/mount", {"path": path})
    assert code == 200, said


def labels(srv) -> list[str]:
    return [e["label"] for e in srv.kernel.undo_stack]


@pytest.fixture(params=["mcp", "page"])
def new_agent(world, request):  # noqa: F811
    """An agent that comes after everything that has happened."""
    return lambda srv: world.client("pi") if request.param == "mcp" else Page(srv)


def test_loaded_and_then_hidden(world, new_agent, quick) -> None:  # noqa: F811
    srv = world.studio()
    k = srv.kernel
    one = world.client()
    assert one.tool("load", path="docs/b.md")[0] and one.tool("pin", path="docs/b.md")[0]
    load(srv, "a.md")
    person(srv, "POST", "/api/studio/kv/evict", {"path": "docs/b.md"})
    c = new_agent(srv)
    seen = c.tool("steps")[1]
    assert "Mounted docs/b.md" in seen and "Pinned docs/b.md" in seen and "Evicted b.md" in seen and "Mounted a.md" in seen, "what it may see it hears in full"
    hide(k, "docs/b.md")
    ok, seen, data = c.tool("steps")
    assert ok and "b.md" not in seen + json.dumps(data) and "Mounted a.md" in seen and seen.count("A step on a loaded file") == 3, seen
    assert any("Mounted docs/b.md" in x for x in labels(srv)), "the person sees the full words"
    choose(srv, "session", "Browser agent" if isinstance(c, Page) else "Pi")
    ok, said, _ = c.tool("undo", id=next(e["id"] for e in k.undo_stack if e["label"].startswith("Mounted docs/b.md")), wait=False)
    if waiting(srv):
        press(srv, waiting(srv)[0], True)
        ok, said, _ = c.tool("result")
    assert "b.md" not in said, said


def test_hidden_loaded_by_an_agent_and_after_a_restart(world) -> None:  # noqa: F811
    srv = world.studio()
    one = world.client()
    assert one.tool("load", path="docs/b.md")[0]
    assert "Mounted docs/b.md" in one.tool("steps")[1]
    hide(srv.kernel, "docs/b.md")
    assert "b.md" not in one.tool("steps")[1], "also not to the agent that had loaded it"
    world.stop(srv)
    srv = world.studio()
    two = world.client("codex-mcp-client")
    until(lambda: two.tool("steps")[0])
    assert any("docs/b.md" in x for x in labels(srv)) and "b.md" not in two.tool("steps")[1]


def test_renamed_and_then_hidden(world, new_agent) -> None:  # noqa: F811
    srv = world.studio()
    load(srv, "docs/b.md")
    (world.project / "docs" / "b.md").rename(world.project / "docs" / "salaries.md")
    hide(srv.kernel, "docs/salaries.md")
    seen = new_agent(srv).tool("steps")[1]
    assert "b.md" not in seen and "salaries" not in seen, seen


def test_a_group_with_one_hidden_file(world, new_agent) -> None:  # noqa: F811
    srv = world.studio()
    k = srv.kernel
    crate = {"id": "crate_1", "kind": "crate", "title": "a.md + docs/b.md", "members": ["a.md", "docs/b.md"], "content": "x", "tier": "T1", "tokens": 1, "pinned": False}
    k.active_bricks.append(crate)
    k.evict_brick("crate_1", actor="human", exact_only=True)
    c = new_agent(srv)
    assert "a.md + docs/b.md" in c.tool("steps")[1]
    hide(k, "docs/b.md")
    assert "b.md" not in c.tool("steps")[1] and "a.md" not in c.tool("steps")[1]


def test_a_step_that_does_not_say_its_file(world, new_agent) -> None:  # noqa: F811
    srv = world.studio()
    srv.kernel._push_undo("kv_evict", "Evicted docs/b.md", {"active_bricks": [], "vault_bricks": {}})  # as earlier versions have left them
    assert "b.md" not in new_agent(srv).tool("steps")[1]


def test_undo_says_no_hidden_name_beside_the_step(world, monkeypatch) -> None:  # noqa: F811
    srv = world.studio()
    load(srv, "a.md")
    hide(srv.kernel, "docs/b.md")
    c = world.client()
    choose(srv, "session")
    step = srv.kernel.undo_stack[-1]
    step["left"] = ["docs/b.md", "long.md"]
    ok, said, _ = c.tool("undo", id=step["id"])
    assert ok and "b.md" not in said and "Not taken back: long.md and 1 more" in said, said


def test_what_a_command_changed(world, quick) -> None:  # noqa: F811
    subprocess.run(["git", "init", "-q"], cwd=world.project, check=True)
    srv = world.studio()
    hide(srv.kernel, "docs/b.md")
    c = world.client()
    n = c.tool("run_command", command="for f in docs/*; do echo more >> $f; done; echo more >> a.md", wait=False)
    press(srv, waiting(srv)[0], True)
    ok, said, data = c.tool("result", id=n[2]["id"])
    assert ok and "a.md" in said.splitlines()[-1] and "b.md" not in said and data["changed"] == ["a.md"], (said, data)
    assert "b.md" in srv.kernel.agent_runs.what_changed(next(iter(srv.kernel.agent_runs._ended))), "the person hears all of it"


def test_the_yes_that_came_after_the_file_was_hidden(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    n = c.tool("run_command", command="cat docs/*.md", wait=False)
    asked = waiting(srv)[0]
    hide(srv.kernel, "docs/b.md")
    press(srv, asked, True)
    ok, said, _ = c.tool("result", id=n[2]["id"])
    assert not ok and "b.md" not in said and "hidden from models" in said, said
    assert "b.md" in srv.pilots.for_the_page()["not_done"][0]["text"], "the person hears which"


def test_the_question_names_every_hidden_file_that_a_yes_gives(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    names = [f"docs/c{i}.md" for i in range(4)]
    for name in names:
        (world.project / name).write_text("The pine is green.\n")
    hide(srv.kernel, "docs/c*.md")
    world.client().tool("run_command", command="cat docs/c*.md", wait=False)
    note = waiting(srv)[0]["asks"]["note"]
    assert all(name in note for name in names), note


def test_the_note_of_a_helper_s_question(world) -> None:  # noqa: F811
    srv = world.studio()
    hide(srv.kernel, "docs/b.md")
    c = world.client()
    until(lambda: srv.pilots.for_the_page()["here"])
    p = srv.pilots
    who = next(iter(p.known))
    from kvlink.studio.pilot_work import Helper, Wish

    agent = Party("Claude Code", "pilot", who)
    helper = Helper(agent, "helper 1", "look", "t")
    me = Party("helper 1", "helper", helper.id, frozenset(), above=agent, task="look")
    a = {"command": "cat docs/*.md"}
    fixed = p._fix(me, "run_command", a, "")[1]
    wish = Wish(me, "run_command", a, "", ("Helper 1 wants to run a command", "cat docs/*.md"), p._note_on("run_command", a, fixed, ""), fixed)
    wish.helper = helper
    helper.wishes.append(wish)
    p._questions[helper.id] = helper
    ok, said, _ = c.tool("result", id=helper.id)
    assert "docs/b.md" in wish.note and "b.md" not in said and "hidden from models" in said, said
    helper.over.set()

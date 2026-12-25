"""What a second independent review found in the rights of outside agents (December 24, 2026), one test for each finding.

Real Studio, real connector; the model is pretended. CPU only.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import pytest

from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.key_texts import KeyTexts

from test_pilot_repairs import said_to_person, talk, titles
from test_pilot_rights import Page, choose, here, press, quick, shown, waiting  # noqa: F401
from test_pilots import ROOT, SECRET, person, until, world  # noqa: F401


def helper_with(srv, c, calls, monkeypatch) -> tuple[str, list]:
    """A helper whose model is replaced by a list of tool calls, on KVDeck's real toolbox, gate and run."""
    k, out = srv.kernel, []

    def turn(task, thread_id=None, interactive_approvals=True, gate=None, **kw):
        box = CodingToolbox(k, mode="legacy", interactive_approvals=True, thread_id=thread_id)
        run = k.agent_runs.begin(thread_id)
        run.gate, box.run, box.keys, box.may_show = gate, run, k.pilots.keys, ()
        k._active_coding_runners[thread_id] = type("R", (), {"toolbox": box, "abort": box.stop})()
        try:
            with k.steps_of_an_agent(run):
                for name, a in calls:
                    out.append((name, a, box.execute(name, a)))
                    yield "tool_call", {"tool": name}
        finally:
            k.agent_runs.end(run)
        yield "done", {"final_text": "ready"}

    monkeypatch.setattr(k, "run_coding_agent_turn", turn)
    return c.tool("start_helper", task="do it")[2]["id"], out


@pytest.fixture()
def stand_ins(world, tmp_path) -> None:
    """`git` and `docker` in commands of KVDeck are small scripts here that only say so: nothing can be sent."""
    folder, home = tmp_path / "stand_ins", tmp_path / "home"
    folder.mkdir()
    home.mkdir(exist_ok=True)
    for name in ("git", "docker"):
        (folder / name).write_text(f"#!/bin/sh\necho pretended {name} $*\n")
        (folder / name).chmod(0o755)
    (home / ".bash_profile").write_text(f'export PATH="{folder}:$PATH"\n')
    assert subprocess.run(["bash", "-lc", "docker x"], env={**os.environ, "HOME": str(home)}, text=True, capture_output=True).stdout == "pretended docker x\n"


def ask_the_person(c, h) -> None:
    until(lambda: h.waiting())
    c.tool("answer_helper", id=h.waiting().id, say="ask the person")


# ---------------------------------------------------------------- "Yes for this run" on a helper's card


@pytest.mark.parametrize("trust", ["asks", "session"])
def test_yes_for_a_helpers_run_covers_what_it_covers_elsewhere(world, quick, stand_ins, monkeypatch, trust) -> None:
    srv = world.studio()
    c = world.client()
    c.tool("list")
    if trust == "session":
        choose(srv, trust)
    calls = [("run_command", {"command": x}) for x in ("echo 1 > one.txt", "echo 2 > two.txt", "cat notes.md", "git push origin main", "docker push me/x", "rm notes.md", "echo 3 > three.txt")]
    calls += [("write_file", {"path": p, "content": "x"}) for p in ("ok.md", "ok2.md", ".vscode/tasks.json", "ok3.md")]
    hid, out = helper_with(srv, c, calls, monkeypatch)
    h, asked = srv.pilots._questions[hid], []

    def step() -> bool:
        if h.waiting():
            c.tool("answer_helper", id=h.waiting().id, say="ask the person")
        for q in waiting(srv):
            note = q["asks"]["note"]
            asked.append((q["asks"]["body"] if "command" in q["asks"]["title"] else q["asks"]["title"].split()[-1], note))
            press(srv, q, not note, for_all=not note)  # plain things: "Yes for this run". What says why it asks: no
        return h.over.is_set()

    until(step, 30)
    assert [a for a, _ in asked] == ["echo 1 > one.txt", "cat notes.md", "git push origin main", "docker push me/x", "rm notes.md", "ok.md", ".vscode/tasks.json"]
    assert [a for a, note in asked if not note] == ["echo 1 > one.txt", "ok.md"]
    assert all("So your yes for this run does not cover it." in note for _, note in asked if note)
    assert (world.project / "notes.md").exists() and not (world.project / ".vscode").exists() and (world.project / "ok3.md").exists() and (world.project / "three.txt").exists()
    assert "door opens" not in json.dumps([r for _, _, r in out], default=str)


def test_yes_for_a_helpers_run_shows_no_hidden_text(world, quick, monkeypatch) -> None:
    """`grep -r` names no hidden file, but its question does. A yes for the run has not named it."""
    srv = world.studio()
    c = world.client()
    c.tool("list")
    grep = ("run_command", {"command": "grep -rh door ."})
    hid, out = helper_with(srv, c, [("run_command", {"command": "echo 1"}), grep, grep], monkeypatch)
    h = srv.pilots._questions[hid]
    ask_the_person(c, h)
    press(srv, waiting(srv)[0], True, for_all=True)
    until(lambda: len(out) == 2)  # no question
    assert "door opens" not in str(out[1])
    ask_the_person(c, h)  # it wants just that once more, so the person is asked, and the card says why
    q = waiting(srv)[0]
    assert "What it prints can hold text of notes.md, hidden from models." in q["asks"]["note"]
    press(srv, q, True)
    until(lambda: len(out) == 3)
    assert "door opens" in str(out[2])


def test_an_agent_cannot_show_its_helper_what_it_does_not_see(world, quick, monkeypatch) -> None:
    srv = world.studio()
    c = world.client()
    c.tool("list")
    choose(srv, "session")
    grep = ("run_command", {"command": "grep -rh door ."})
    hid, out = helper_with(srv, c, [grep, grep], monkeypatch)
    h = srv.pilots._questions[hid]
    until(lambda: h.waiting())
    assert "hears yes" in c.tool("answer_helper", id=h.waiting().id, say="yes")[1]
    until(lambda: len(out) == 1)
    assert "door opens" not in str(out[0])
    until(lambda: h.waiting())
    assert "needs the person's yes" in c.tool("answer_helper", id=h.waiting().id, say="yes")[1]
    c.tool("stop", id=hid)


def test_yes_for_a_helpers_run_is_shown_and_taken_back(world, quick, monkeypatch) -> None:
    srv = world.studio()
    c = world.client()
    c.tool("list")
    hid, out = helper_with(srv, c, [("run_command", {"command": f"echo {i}; sleep 1.2"}) for i in range(4)], monkeypatch)
    h = srv.pilots._questions[hid]
    ask_the_person(c, h)
    press(srv, waiting(srv)[0], True, for_all=True)
    until(lambda: len(out) == 1)
    standing = shown(srv)["pilots"]["yes_for_run"]
    assert standing == [{"id": hid, "name": "Helper 1, for Claude Code,", "what": ["run_command"]}] and not waiting(srv)
    assert person(srv, "POST", "/api/studio/agents", {"do": "ask_again", "agent": hid})[0] == 200
    assert not shown(srv)["pilots"]["yes_for_run"]
    until(lambda: h.waiting())  # the next one asks again
    assert len(out) < 4 and person(srv, "POST", "/api/studio/agents", {"do": "ask_again", "agent": "nobody"})[0] != 200
    c.tool("stop", id=hid)


# ---------------------------------------------------------------- what is a key

LEFT = """POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
AUTH_PROVIDER=github
AUTHOR=Ash Example
NEXTAUTH_URL=http://localhost:3000
MAX_TOKENS=262144
SECRET_KEY=changeme
KEYCLOAK_REALM=master
TOKENIZERS_PARALLELISM=false
CACHE_KEY_PREFIX=myproject
STORAGE_PATH=/home/me/project/data
DATABASE_URL=postgres://postgres:postgres@localhost:5432/app
"""
PRINTED = """CONTAINER   image postgres:16   0.0.0.0:5432->5432/tcp
ready - started server on http://localhost:3000
n_ctx = 262144
Author: Ash Example
remote: github.com/x/y
on branch master
/home/me/myproject/src/app.py:12: error
wrote /home/me/project/data/x.csv
password changeme is not allowed
"""
KEYS = {"OPENAI_API_KEY": "sk-real-abc123def456", "GH": "ghp_16C7e42F292c6912E7710c838347Ae178B4a", "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzzzzzzzKEY",
        "MAIL_PASSWORD": "abcd efgh ijkl mnop", "DB_PASSWORD": "Sommer2024!", "SHORT_SECRET": "hunter2"}


def test_everyday_words_and_numbers_are_no_keys(tmp_path) -> None:
    (tmp_path / ".env").write_text(LEFT)
    keys = KeyTexts(tmp_path)
    assert keys.hide_from_output(PRINTED) == PRINTED
    compose = "services:\n  db:\n    environment:\n      POSTGRES_PASSWORD=postgres\n"
    assert keys.hide_in(compose) == compose


def test_keys_are_hidden_as_before(tmp_path) -> None:
    (tmp_path / ".env").write_text("\n".join(f"{n}={v}" for n, v in KEYS.items()) + "\nDATABASE_URL=postgres://ash:river-9341@db/x\n")
    keys = KeyTexts(tmp_path)
    for name, key in {**KEYS, "DATABASE_URL": "river-9341"}.items():
        for text in (f"the key is {key}", f"{name}={key}", f"{key}\n"):
            assert key not in keys.hide_from_output(text), (name, text)


def test_hiding_keys_is_one_setting(world, quick) -> None:
    (world.project / ".env").write_text("API_KEY=sk-real-abc123def456\n")
    srv = world.studio()
    k, c = srv.kernel, world.client()
    c.tool("list")
    choose(srv, "me")
    seen = lambda: ["sk-real" in c.tool("run_command", command="cat .env; cp .env copy.txt")[1], "sk-real" in c.tool("read", path="copy.txt")[1]]  # noqa: E731
    assert seen() == [False, False] and shown(srv)["pilots"]["hides_keys"] and ".env" not in k.agent_runs.hidden_named("grep -r API .") and k.agent_runs.hidden_named("cat .env") == [".env"]  # the question names it, for its other lines
    k.guardrails.switches.set("hide_keys", False)
    assert seen() == [True, True] and not shown(srv)["pilots"]["hides_keys"]
    assert k.agent_runs.hidden_named("cat .env") == [".env"]  # still a hidden file: the question about a command names it
    choose(srv, "asks")
    c.tool("run_command", command="cat .env", wait=False)
    assert "hidden from models" in waiting(srv)[0]["asks"]["note"]
    k.guardrails.switches.set("hide_keys", None)
    choose(srv, "me")
    assert seen() == [False, False]


def test_files_with_passwords_and_keys_are_two_switches(world, quick) -> None:
    (world.project / ".env").write_text("API_KEY=sk-real-abc123def456\nCOLOUR=blue\n")
    srv = world.studio()
    turn, c = srv.kernel.guardrails.switches.set, world.client()
    c.tool("list")
    for trust in ("asks", "me"):
        choose(srv, trust)
        assert "blue" not in c.tool("read", path=".env")[1]
        turn("hide_secret_files", False)
        said = c.tool("read", path=".env")[1]
        assert "blue" in said and "sk-real" not in said
        turn("hide_keys", False)
        assert "sk-real" in c.tool("read", path=".env")[1]
        turn("hide_secret_files", None)
        turn("hide_keys", None)


def test_ordinary_output_with_an_ordinary_env(world, quick) -> None:
    (world.project / ".env").write_text("POSTGRES_PASSWORD=postgres\nNEXTAUTH_URL=http://localhost:3000\nMAX_TOKENS=262144\nAPI_KEY=sk-real-abc123def456\n")
    (world.project / "compose.yml").write_text("services:\n  db:\n    image: postgres:16\n")
    srv = world.studio()
    c = world.client()
    c.tool("list")
    for t in ("session", "me"):
        choose(srv, t)
        text = c.tool("run_command", command="cat compose.yml; echo 'ready on http://localhost:3000 n_ctx=262144'; echo sk-real-abc123def456")[1]
        assert "image: postgres:16" in text and "http://localhost:3000 n_ctx=262144" in text and text.count("[a key, not shown]") == 1


# ---------------------------------------------------------------- several yeses for one file


@pytest.mark.parametrize("pause", [0.0, 0.7])
def test_three_edits_and_three_yeses(world, quick, pause) -> None:
    srv = world.studio()
    c, f = world.client(), world.project / "p.md"
    f.write_text("one\ntwo\nthree\n")
    ids = [c.tool("edit", path="p.md", old=o, new=o.upper(), wait=False)[2]["id"] for o in ("one", "two", "three")]
    for q in waiting(srv):
        press(srv, q, True)
        time.sleep(pause)
    assert all(c.tool("result", id=i)[0] for i in ids) and f.read_text() == "ONE\nTWO\nTHREE\n" and not said_to_person(srv)


def test_an_edit_after_an_approved_command(world, quick) -> None:
    srv = world.studio()
    c, f = world.client(), world.project / "p.py"
    f.write_text("a=1\nb=2\n")
    ids = [c.tool("run_command", command="sed -i 's/a=/a = /' p.py", wait=False)[2]["id"], c.tool("edit", path="p.py", old="b=2", new="b = 2", wait=False)[2]["id"]]
    for q, i in zip(waiting(srv), ids):
        press(srv, q, True)
        assert c.tool("result", id=i)[0]
    assert f.read_text() == "a = 1\nb = 2\n"


def test_someone_elses_change_between_two_yeses(world, quick) -> None:
    srv = world.studio()
    c, f = world.client(), world.project / "p.md"
    f.write_text("one\ntwo\nthree\n")
    c.tool("read", path="p.md")
    ids = [c.tool("edit", path="p.md", old=o, new=o.upper(), wait=False)[2]["id"] for o in ("one", "two")]
    ids.append(c.tool("write", path="p.md", text="NEW", wait=False)[2]["id"])
    qs = waiting(srv)
    press(srv, qs[0], True)
    assert c.tool("result", id=ids[0])[0]
    press(srv, qs[2], True)  # the whole file: that would take the first change away again
    ok, text, _ = c.tool("result", id=ids[2])
    assert not ok and "p.md was changed by Claude Code itself" in text and "p.md was changed by Claude Code itself" in said_to_person(srv)
    f.write_text(f.read_text() + "mine\n")
    press(srv, qs[1], True)
    ok, text, _ = c.tool("result", id=ids[1])
    assert not ok and "p.md was changed, after the question" in text and f.read_text() == "ONE\ntwo\nthree\nmine\n"


# ---------------------------------------------------------------- "Ask again", and what the page shows


def test_ask_again_with_yes_for_this_session(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    c.tool("list")
    choose(srv, "session")
    c.start("tools/call", {"name": "run_command", "arguments": {"command": "sleep 5; touch late"}})
    until(lambda: k.agent_runs._now)
    run = next(iter(k.agent_runs._now))
    assert not shown(srv)["yesForRun"]  # its right has a line of its own with "Take back"; no card comes and goes with each command
    assert person(srv, "POST", "/api/studio/agent/ask_again", {"run_id": run})[0] == 200
    assert here(srv)["trust"] == "asks"
    assert "waits for" in c.tool("run_command", command="echo next", wait=False)[2]["state"] and waiting(srv)
    assert not (world.project / "late").exists()


def test_the_card_of_a_single_yes_says_that_it_runs_later(world, quick) -> None:
    srv = world.studio()
    c = world.client()
    c.tool("write", path=".vscode/tasks.json", text="{}", wait=False)
    c.tool("write", path="plain.md", text="x", wait=False)
    later, plain = waiting(srv)
    assert "It runs by itself later" in later["asks"]["note"] and not plain["asks"]["note"]


def test_a_browser_agent_with_a_right_stays_in_sight(world, quick) -> None:
    srv = world.studio()
    p = Page(srv)
    try:
        p.tool("read", path="a.md")
        choose(srv, "me", "Browser agent")
        who = here(srv, "Browser agent")["id"]
        srv.pilots.known[who]["at"] -= 4000
        srv.pilots._save()
        assert here(srv, "Browser agent")["trust"] == "me" and SECRET in p.tool("read", path="notes.md")[1]
        srv.pilots.known[who]["at"] -= 4000
        choose(srv, "asks", "Browser agent")
        assert not srv.pilots.for_the_page()["here"]
    finally:
        p.close()


def test_copying_between_two_folders_here_asks_nothing(world) -> None:
    asks = world.studio().kernel.agent_runs.asks_anyway
    for command in ("rclone copy a b", "rclone sync ./a ./backup", "rclone copy r:x ./b", "rclone copy r:x ./b -P", "rclone ls r:"):
        assert not asks(command), command
    for command in ("rclone copy a r:x", "rclone sync . r:x --transfers 8 -P", "rclone -v move a r:b", "rclone copy r:x s:y", "aws s3 cp a.md s3://b", "scp a.md host:"):
        assert "sends work to others" in asks(command), command


# ---------------------------------------------------------------- a conversation that an agent has deleted


@pytest.mark.parametrize("restart", [False, True])
def test_a_deleted_conversation_can_be_seen_and_removed(world, quick, restart) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    c.tool("list")
    choose(srv, "session")
    tids = []
    for title in ("Diary", "Plans"):
        tids.append(k.create_thread(title=title, select=True)["id"])
        for _ in k.stream_chat("My illness", tids[-1]):
            pass
        assert c.tool("delete_conversation", conversation=title)[0]
    for i in range(90):  # the steps leave the list of Undo
        k.write_file(f"w{i % 3}.md", str(i), actor="human", auto_mount_hot=False)
    assert not [e for e in k.undo_stack if e["kind"] == "thread_delete"]
    if restart:
        world.stop(srv)
        srv = world.studio()
        k = srv.kernel
    rows = shown(srv)["pilots"]["aside"]
    assert {(r["title"], r["by"]) for r in rows} == {("Diary", "Claude Code"), ("Plans", "Claude Code")} and all(r["at"] for r in rows)
    held = lambda t: k.time_machine._conn.execute("select count(*) from turn_frames where thread_id=?", (t,)).fetchone()[0]  # noqa: E731
    assert held(tids[0]) and person(srv, "POST", "/api/studio/agents", {"do": "delete_for_good", "agent": tids[0]})[0] == 200
    assert not held(tids[0]) and person(srv, "POST", "/api/studio/agents", {"do": "bring_back", "agent": tids[1]})[0] == 200
    assert not shown(srv)["pilots"]["aside"] and "Plans" in titles(k) and "Diary" not in titles(k) and len(k.threads[tids[1]]["turns"]) == 1
    assert person(srv, "POST", "/api/studio/agents", {"do": "bring_back", "agent": tids[0]})[0] != 200
    assert person(srv, "POST", "/api/studio/agents", {"do": "delete_for_good", "agent": tids[1]})[0] != 200 and "Plans" in titles(k)  # one that is there is not touched


def test_deleting_for_good_takes_the_step_along(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    c.tool("list")
    choose(srv, "session")
    tid = talk(k, "Diary", ("q", "a"))
    k.time_machine.save_thread(k.threads[tid])
    c.tool("delete_conversation", conversation="Diary")
    person(srv, "POST", "/api/studio/agents", {"do": "bring_back", "agent": tid})
    assert "Diary" in titles(k) and next(e for e in k.undo_stack if e["kind"] == "thread_delete")["reverted"]
    c.tool("delete_conversation", conversation="Diary")
    person(srv, "POST", "/api/studio/agents", {"do": "delete_for_good", "agent": tid})
    assert not [e for e in k.undo_stack if e["kind"] == "thread_delete" and not e["reverted"]]
    k.undo_event(None, actor="human")
    assert "Diary" not in titles(k)


def test_the_page_shows_both() -> None:
    script = """
      const { agentsLineHtml, agentsSettingsHtml } = await import(process.env.ROOT + "/studio_v2/modules/agents_line.js");
      const st = { pilots: { here: [], yes_for_run: [{ id: "h1", name: "Helper 1, for <b>,", what: ["run_command", "write"] }],
        aside: [{ id: "t1", title: "My <i>", by: "Claude Code", at: 1 }, { id: "t2", title: "Old" }] } };
      console.log(JSON.stringify([agentsLineHtml(st, 0), agentsSettingsHtml(st), agentsSettingsHtml({ pilots: { here: [] } })]));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60, env={**os.environ, "ROOT": str(ROOT)})
    line, box, empty = json.loads(out.stdout)
    assert "Helper 1, for &lt;b&gt;, has your yes for commands and files that it writes in this run." in line and 'data-agent-do="ask_again" data-agent="h1"' in line
    assert "My &lt;i&gt;\u201d, deleted by Claude Code on" in box and 'data-agent-do="bring_back" data-agent="t1"' in box and 'data-agent-do="delete_for_good" data-agent="t2"' in box
    assert "have deleted" not in empty

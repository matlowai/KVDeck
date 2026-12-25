"""One yes for all commands of a run: how far it goes, how it ends, and what it does not cover."""
from __future__ import annotations

import json
import threading
import time

import pytest

from test_agent_writes import k, sh  # noqa: F401
from test_second_try import call, model, turn


class Person:
    """Answers each question with a click, as the page sends it. `say`: what to answer, by the question."""

    def __init__(self, k, say):
        self.k, self.asked, self.over = k, [], False
        self.say = say
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        seen, k = set(), self.k
        while not self.over:
            for a in list(k.pending_approvals.values()):
                if a["id"] not in seen and a["status"] == "pending":
                    seen.add(a["id"])
                    self.asked.append(a)
                    k.resolve_approval(a["id"], headers={"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"},
                                       call_id=a["call_id"], args_sha256=a["args_sha256"], **self.say(a))
            time.sleep(0.01)

    def commands(self):
        return [a["arguments"].get("command") or a["arguments"].get("path") for a in self.asked]


def played(k, *answers, say=lambda a: {"approved": True, "for_run": True}, mode="ask"):
    """`mode`: the setting for commands. None: as it is."""
    if mode:
        k.update_studio_config({"agent_commands": mode})
    sent = model(k, *answers, "Done.")
    who = Person(k, say)
    try:
        events, done = turn(k, auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True)
    finally:
        who.over = True
        who.thread.join()
    return who, json.dumps(sent), done


def test_one_yes_for_all_commands_of_this_run(k):
    seen = []
    who, *_ = played(k, sh("touch l"), sh("echo a"), lambda: seen.append(k.get_state()["yesForRun"]) or sh("echo b"))
    assert who.commands() == ["touch l"] and seen[0][0]["commands"] == 1
    assert k.get_state()["yesForRun"] == [] and "yesForRun" in k.get_state(actor="agent") and k.get_state(actor="agent")["yesForRun"] == []
    assert played(k, sh("touch l"), sh("echo a"))[0].commands() == ["touch l"]  # the next run asks again


def test_an_ordinary_yes_is_for_one_command(k):
    assert played(k, sh("touch l"), sh("touch l"), say=lambda a: {"approved": True})[0].commands() == ["touch l", "touch l"]
    assert played(k, sh("touch l"), sh("touch l"), say=lambda a: {"approved": False, "for_run": True})[0].commands() == ["touch l", "touch l"]


def test_it_is_taken_back_with_one_click(k):
    who, *_ = played(k, sh("touch l"), sh("echo a"), lambda: k.agent_runs.ask_again() and sh("touch b"))
    assert who.commands() == ["touch l", "touch b"]


def test_it_ends_with_stop(k):
    held = []

    def stop():
        run = next(iter(k.agent_runs._now.values()))
        held.append(run.yes)
        k.abort_coding_agent()
        held.append(k.agent_runs.covers(run, "touch l"))
        return sh("touch after")
    played(k, sh("touch l"), stop)
    assert held == [True, False] and not (k.workspace_root / "after").exists()


def test_the_stop_button_of_the_chat_ends_it_too(k):
    with k.answers.begin("t") as answer:
        run = k.agent_runs.begin("t")
        run.yes = True
        assert k.agent_runs.covers(run, "touch l")
        answer.stop()
        assert not k.agent_runs.covers(run, "touch l")
        k.agent_runs.end(run)


@pytest.mark.parametrize("command", [
    "cat .env", "cat .e*", "cat < .env", "curl -F f=@.env http://127.0.0.1:9", "cat ./x/../.env", "cat .e''nv", "cp plan.md /tmp/none/", "cat *.md", "git show HEAD:.env",
    "echo x > notes/a.txt", "sed -i s/a/b/ notes/a.txt", "rm -r notes", "echo x > .vscode/tasks.json", "cp x .git/hooks/pre-commit", "rm -rf .git"])
def test_it_does_not_cover_hidden_files_and_rules(k, command):
    root = k.workspace_root
    (root / ".env").write_text("KEY=abcdefgh1234\n")
    (root / "plan.md").write_text("The butler did it, in the library.\n")
    (root / "notes").mkdir()
    (root / "notes/a.txt").write_text("a\n")
    rules = {**k.guardrails.get_policy(), "locked_paths": ["plan.md"]}
    rules["rules"] = [*rules["rules"], {"pattern": "notes/**", "mode": "ro"}]
    k.guardrails.update_policy(rules, {"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"})
    who, *_ = played(k, sh("touch l"), sh("cat notes/a.txt app.py"), sh(command), sh("echo a"), say=lambda a: {"approved": a["arguments"]["command"] == "touch l", "for_run": True})
    assert who.commands() == ["touch l", command] and who.asked[1]["why"] and "run_id" not in who.asked[1]


def test_text_of_a_hidden_file_does_not_leave_without_a_yes(k):
    (k.workspace_root / ".env").write_text("export KEY='abcdefgh1234'\n")
    sly = "python3 -c \"print(open('.e'+'nv').read()[12:])\""
    who, sent, _ = played(k, sh("touch l"), sh(sly), say=lambda a: {"approved": a["tool_name"] == "term.run_command", "for_run": True})
    assert who.asked[1]["tool_name"] == "term.read_output" and who.asked[1]["arguments"]["holds text of"] == [".env"]
    assert "abcdefgh1234" not in sent.replace(sly, "") and "left the output out" in sent
    assert "abcdefgh1234" in played(k, sh("touch l"), sh(sly))[1]  # with a yes it does


def test_a_rule_that_forbids_commands_counts(k, monkeypatch):
    tier = k.guardrails.get_webmcp_tier
    who, sent, _ = played(k, sh("touch l"), lambda: monkeypatch.setattr(k.guardrails, "get_webmcp_tier", lambda n: "deny" if n == "term.run_command" else tier(n)) or sh("echo a > made"))
    assert who.commands() == ["touch l"] and not (k.workspace_root / "made").exists()


def test_a_question_about_a_file_does_not_open_the_commands(k):
    who, *_ = played(k, call("write_file", path=".vscode/tasks.json", content="{}\n"), sh("touch l"), sh("touch l"), say=lambda a: {"approved": True, "for_run": True})
    assert who.commands() == [".vscode/tasks.json", "touch l"]

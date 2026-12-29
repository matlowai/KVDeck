"""What an agent throws away that was not its own work: a git command that takes a file back, and "tidying up" after `git diff`. A pretended model."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from test_chat_studio_agent import CODE, REPAIR, call, ws  # noqa: F401
from test_chat_studio_window import window
from test_terminal_conversation import Texts, texts  # noqa: F401

MINE = "# mine, not committed\n"
GIT_BACK = "git checkout -- calc.py"


@pytest.fixture(autouse=True)
def the_agent_of_studio(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "studio")


def committed(ws: Path) -> None:  # noqa: F811
    for words in (["init", "-q"], ["add", "calc.py"], ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "first"]):
        subprocess.run(["git", *words], cwd=ws, check=True, capture_output=True)


def after_the_change(ws: Path, texts: Texts, *says: str, line: str = MINE) -> str:  # noqa: F811
    """The person has written a line, the agent has changed the file, and takes its change back in the second answer."""
    committed(ws)
    (ws / "calc.py").write_text(line + CODE)
    texts.says = [REPAIR, "Repaired.", *says]
    return window(ws, texts, "Repair add", "Take it back")


def test_the_agent_hears_that_a_git_command_took_lines_that_were_not_its_own(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = after_the_change(ws, texts, call("run_command", command=GIT_BACK), call("edit_file", path="calc.py", old_text="def add", new_text=f"{MINE}def add"), "Taken back.")
    heard = json.dumps(texts.asked[3]["messages"])
    assert "changes that are not yours" in heard and "+# mine, not committed" in heard and "+    return a + b" not in heard.partition("not yours")[2]
    assert (ws / "calc.py").read_text() == MINE + CODE and "thrown away changes from before its work" not in said


def test_the_person_hears_of_it_if_nothing_was_put_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = after_the_change(ws, texts, call("run_command", command=GIT_BACK), "Taken back.")
    assert "(calc.py: a git command of the agent has also thrown away changes from before its work, which no commit has." in said and (ws / "calc.py").read_text() == CODE
    assert "Taken back: calc.py." in window(ws, texts, "/undo", more=("-c",)) and MINE in (ws / "calc.py").read_text()


@pytest.mark.parametrize("command, line", [(GIT_BACK, ""), ("git diff -- calc.py; git status", MINE), ("cp /dev/null other.txt", MINE)])
def test_nothing_is_said_when_nothing_of_others_is_gone(ws: Path, texts: Texts, command: str, line: str) -> None:  # noqa: F811
    said = after_the_change(ws, texts, call("run_command", command=command), "Taken back.", line=line)
    assert "not yours" not in json.dumps(texts.asked) and "thrown away" not in said


def test_a_new_file_of_the_person_that_git_clean_takes(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    (ws / "notes.txt").write_text("call Jo\n")
    texts.says = [call("run_command", command="git clean -fdq"), "Clean."]
    said = window(ws, texts, "Tidy up", "y")  # git clean is asked about
    assert "+call Jo" in json.dumps(texts.asked[1]["messages"]) and "notes.txt" in said and "no commit has" in said


@pytest.mark.parametrize("command", ["git checkout -- .", "git checkout -- calc.py pic.png", "git restore ."])
def test_a_picture_that_git_takes_back(ws: Path, texts: Texts, command: str) -> None:  # noqa: F811
    """It cannot be shown to the model as lines, so the person is told where it is."""
    (ws / "pic.png").write_bytes(b"\x89PNG\0first")
    git(ws, "init", "-q")
    git(ws, "add", "pic.png")  # the commit gets this one
    (ws / "pic.png").write_bytes(b"\x89PNG\0mine")
    said = after_the_change(ws, texts, call("run_command", command=command), "Done.")
    assert "pic.png: they cannot be shown here. Tell the person that Undo of this answer has them" in heard(texts)
    assert "pic.png" in said and "Undo of this answer brings them back" in said
    assert "Taken back:" in window(ws, texts, "/undo", more=("-c",)) and (ws / "pic.png").read_bytes().endswith(b"mine")


def test_a_picture_that_git_did_not_take_back_is_not_named(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "pic.png").write_bytes(b"\x89PNG\0first")
    git(ws, "init", "-q")
    git(ws, "add", "pic.png")
    (ws / "pic.png").write_bytes(b"\x89PNG\0mine")
    said = after_the_change(ws, texts, call("run_command", command="git checkout -- calc.py; printf 'a\\0b' > pic.png"), "Done.", line="")
    assert "pic.png: they cannot" not in heard(texts) and "thrown away" not in said


def test_the_model_hears_nothing_of_a_hidden_file_that_git_took_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    (ws / "diary.md").write_text("---\nprivate: true\n---\nold\n")
    subprocess.run(["git", "add", "diary.md"], cwd=ws, check=True)
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "second"], cwd=ws, check=True, capture_output=True)
    (ws / "diary.md").write_text("---\nprivate: true\n---\nDEAR-DIARY\n")
    texts.says = [call("run_command", command="git checkout -- ."), "Done."]
    window(ws, texts, "Go")
    assert (ws / "diary.md").read_text().endswith("old\n") and "DEAR-DIARY" not in json.dumps(texts.asked) and "diary" not in json.dumps(texts.asked[1]["messages"])


def test_behind_a_git_diff_the_agent_hears_what_was_there_before_it(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    (ws / "calc.py").write_text(f"{MINE}\n{CODE}")
    (ws / "more.txt").write_text("one\n")
    subprocess.run(["git", "add", "more.txt"], cwd=ws, check=True)
    look = call("run_command", command="git diff HEAD")
    texts.says = [look, call("edit_file", path="calc.py", old_text="a - b", new_text="a + b"), look, look, "Done."]
    window(ws, texts, "Go")
    heard = [m["content"].count("Not all of these changes are yours") for m in texts.asked[-1]["messages"] if m["role"] == "tool"]
    said = next(m["content"] for m in texts.asked[-1]["messages"] if "Not all of these" in str(m["content"]))
    assert heard == [0, 0, 1, 0]  # before its first change there is nothing to mix up, and once is enough
    told = said[said.index("Not all"):said.index("Leave them")]
    assert f"+{MINE}" in told and "a + b" not in told and "more.txt: all of it" in told


def test_behind_a_git_diff_nothing_is_told_of_a_hidden_file(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    for name, words in (("diary.md", "---\nprivate: true\n---\nDEAR-DIARY\n"), ("plan.txt", "one\n")):
        (ws / name).write_text(words)
        subprocess.run(["git", "add", name], cwd=ws, check=True)
    texts.says = [call("edit_file", path="calc.py", old_text="a - b", new_text="a + b"), call("run_command", command="git diff HEAD"), "Done."]
    window(ws, texts, "Go")
    sent = json.dumps(texts.asked[-1]["messages"])
    assert "plan.txt: all of it" in sent and "DEAR-DIARY" not in sent and "diary.md: " not in sent


# --- what is on another branch, in a commit or in a stash is not gone ---

ALARM = ("not yours", "thrown away")


def git(ws: Path, *words: str) -> None:  # noqa: F811
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *words], cwd=ws, check=True, capture_output=True)


def heard(texts: Texts) -> str:  # noqa: F811
    return "\n".join(str(m["content"]) for asked in texts.asked for m in asked["messages"] if m["role"] == "tool")


COMMIT = "git -c user.name=a -c user.email=a@b commit -qam"


@pytest.mark.parametrize("mine, commands", [
    ("", ["git checkout main"]), ("", ["git switch main"]),
    ("# mine\n", [f"git checkout -qb fix && {COMMIT} mine && git checkout main"]),
    ("# mine\n", ["git stash -q; git checkout main"]),
    ("# mine\n", [f"sed -i 's/a - b/a + b/' calc.py && {COMMIT} repaired", "echo x = 1 >> calc.py", GIT_BACK]),
])
def test_a_branch_a_commit_and_a_stash_lose_nothing(ws: Path, texts: Texts, mine: str, commands: list[str]) -> None:  # noqa: F811
    committed(ws)
    git(ws, "branch", "-M", "main")
    git(ws, "checkout", "-qb", "feature")
    (ws / "calc.py").write_text(CODE + "\ndef mul(a, b):\n    return a * b\n")
    git(ws, "commit", "-qam", "mul")
    (ws / "calc.py").write_text(mine + (ws / "calc.py").read_text())
    texts.says = [*(call("run_command", command=c) for c in commands), "Done."]
    said = window(ws, texts, "Do it")
    assert len(texts.asked) > len(commands) and "is not used here" not in heard(texts) and not [w for w in ALARM if w in heard(texts) or w in said]


def test_a_line_that_the_person_took_out_and_did_not_commit_is_a_change_too(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    (ws / "calc.py").write_text("# old remark\n" + CODE)
    git(ws, "commit", "-qam", "remark")
    git(ws, "commit", "-qm", "empty", "--allow-empty")
    subprocess.run("git reflog expire --expire=now --all", shell=True, cwd=ws, check=True)  # only the last commit is known
    (ws / "calc.py").write_text(CODE)
    texts.says = [REPAIR, "Repaired.", call("run_command", command=GIT_BACK), "Taken back."]
    window(ws, texts, "Repair add", "Take it back")
    assert "changes that are not yours" in heard(texts) and "-# old remark" in heard(texts)


def test_a_reset_to_an_older_commit_is_still_told(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    git(ws, "commit", "-qm", "empty", "--allow-empty")
    (ws / "calc.py").write_text(MINE + CODE)
    texts.says = [call("run_command", command="git reset -q --hard HEAD~1"), "Back."]
    said = window(ws, texts, "Go one commit back", "y")
    assert "+# mine, not committed" in heard(texts) and "thrown away changes from before its work" in said


def test_a_line_that_the_person_has_taken_out_since_is_not_asked_for(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    def keep(self: Any, _: str) -> str:
        (ws / "calc.py").write_text((ws / "calc.py").read_text().replace(MINE, ""))
        return "Kept."

    monkeypatch.setattr(StudioWindow, "_do_keep", keep)
    committed(ws)
    (ws / "calc.py").write_text(MINE + CODE)
    texts.says = [REPAIR, "Repaired.", call("run_command", command=GIT_BACK), "Taken back."]
    said = window(ws, texts, "Repair add", "/keep", "Take it back")
    assert not [w for w in ALARM if w in heard(texts) or w in said]


def test_many_files_stay_within_the_room_of_one(ws: Path, texts: Texts) -> None:  # noqa: F811
    from kvlink.studio.thrown_away import MOST

    committed(ws)
    for i in range(40):
        (ws / f"m{i}.py").write_text("x = 1\n")
    git(ws, "add", "-A", "m*.py")
    git(ws, "commit", "-qm", "many")
    for i in range(40):
        (ws / f"m{i}.py").write_text("x = 1\n" + "".join(f"def new_{i}_{j}():\n    return {j}\n" for j in range(20)))
    texts.says = [call("run_command", command="sed -i 's/^x = 1/x = 3/' m*.py"), call("run_command", command="git diff --stat | tail -1"), call("run_command", command="git checkout -- ."), "Done."]
    said = window(ws, texts, "Set x to 3")
    behind = [str(m["content"]) for m in texts.asked[-1]["messages"] if m["role"] == "tool"][1:]
    assert all("not" in b and "yours" in b and len(b) < MOST + 2000 for b in behind), [len(b) for b in behind]
    assert "more files that you have not changed" in behind[0] and "and 34 more: a git command" in said


def test_the_result_of_the_command_stays_when_git_does_not_answer(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.studio.thrown_away import ThrownAway

    def slow(*_: Any) -> str:
        raise subprocess.TimeoutExpired("git", 5)

    monkeypatch.setattr(ThrownAway, "_in_a_commit", slow)
    after_the_change(ws, texts, call("run_command", command=f"{GIT_BACK}; echo THE-RESULT"), "Taken back.")
    assert "THE-RESULT" in heard(texts) and "timed out" not in heard(texts)


def test_the_agents_own_work_is_not_called_the_persons_when_another_kvdeck_has_the_steps(ws: Path, texts: Texts) -> None:  # noqa: F811
    from test_chat_studio_agent import page

    committed(ws)
    k = page(ws, texts)
    try:
        texts.says = [REPAIR, "Repaired."]
        window(ws, texts, "Repair add")
        texts.says = [call("write_file", path="b.py", content="x = 2\n"), "Made.", call("run_command", command="git diff"), "Taken back."]
        window(ws, texts, "Make b.py", "Take all your changes back", more=("-c",))
    finally:
        k.close()
    assert "a + b" in heard(texts) and "calc.py: all of it" not in heard(texts)


def test_a_line_that_the_agents_own_edit_took_out_is_still_missed(ws: Path, texts: Texts) -> None:  # noqa: F811
    committed(ws)
    (ws / "calc.py").write_text(MINE + CODE)
    texts.says = [
        call("edit_file", path="calc.py", old_text=f"{MINE}def add(a, b):", new_text="def add(a, b):"), REPAIR, "Repaired.",
        call("run_command", command=GIT_BACK), "Taken back.",
    ]
    said = window(ws, texts, "Repair add", "Take it back")
    assert "+# mine, not committed" in heard(texts) and "thrown away changes from before its work" in said


@pytest.mark.parametrize("by_the_person", [False, True])
def test_behind_a_git_diff_the_agent_hears_which_lines_its_own_edit_took_out(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, by_the_person: bool) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    def keep(self: Any, _: str) -> str:
        (ws / "calc.py").write_text((ws / "calc.py").read_text().replace(MINE, ""))
        return "Kept."

    monkeypatch.setattr(StudioWindow, "_do_keep", keep)
    committed(ws)
    (ws / "calc.py").write_text(MINE + CODE)
    takes = call("edit_file", path="calc.py", old_text=f"{MINE}def add(a, b):", new_text="def add(a, b):")
    texts.says = [REPAIR, *([] if by_the_person else [takes]), "Repaired.", call("run_command", command="git diff"), call("run_command", command="git diff --stat"), "Taken back."]
    window(ws, texts, "Repair add", "/keep", "Take it back")
    told = str([m for m in texts.asked[-1]["messages"] if m["role"] == "tool"])
    assert told.count("they belong there again") == told.count("+# mine, not committed") == (0 if by_the_person else 1)

"""What agents changed, file by file: the person sees before and after, keeps one file and takes another back. CPU only."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from test_cut_from_editor import web  # noqa: F401
from test_undo_of_a_run import call, kernel, run, text  # noqa: F401


def edit(n, old, new):
    return [call("read_file", path=f"src/{n}.py"), call("edit_file", path=f"src/{n}.py", old_text=old, new_text=new)]


def files(k):
    return {f["path"]: f for f in k.agent_runs.waiting()["files"]}


def test_the_list_and_both_texts(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2\nX = 3"), call("read_file", path="src/c.py"), call("write_file", path="src/new.py", content="N = 1\n"))
    got = kernel.agent_runs.waiting()
    assert got["read"] == ["src/c.py"] and not got["works"]
    a, new = files(kernel)["src/a.py"], files(kernel)["src/new.py"]
    assert (a["added"], a["removed"], a["new"], a["held"]) == (2, 1, False, "") and new["new"] and new["added"] == 1
    assert kernel.agent_runs.before_and_now("src/a.py") == ("A = 1\n", "A = 2\nX = 3\n") and kernel.agent_runs.before_and_now("src/new.py") == (None, "N = 1\n")


def test_one_file_back_and_the_other_stays(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2"), *edit("b", "B = 1", "B = 2"))
    res = kernel.agent_runs.undo_files(["src/a.py"])
    assert res["ok"] and res["text"] == "Taken back: src/a.py." and text(kernel, "a") == "A = 1\n" and text(kernel, "b") == "B = 2\n" and set(files(kernel)) == {"src/b.py"}
    back = next(n for n in kernel.agent_runs.notices() if n["button"] == "Bring it back")
    undo = urllib.parse.unquote(back["call"].partition("run=")[2])
    assert kernel.agent_runs.again(undo)["ok"] and text(kernel, "a") == "A = 2\n" and set(files(kernel)) == {"src/a.py", "src/b.py"}
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and kernel.agent_runs.undo_files(["src/b.py"])["ok"]
    assert (text(kernel, "a"), text(kernel, "b")) == ("A = 1\n", "B = 1\n") and files(kernel) == {} and not kernel.agent_runs.undo_files(["src/a.py"])["ok"]


def test_two_runs_on_one_file_are_one_change(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2"))
    run(kernel, *edit("a", "A = 2", "A = 3"), *edit("b", "B = 1", "B = 2"))
    assert kernel.agent_runs.before_and_now("src/a.py") == ("A = 1\n", "A = 3\n")
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and text(kernel, "a") == "A = 1\n" and text(kernel, "b") == "B = 2\n"


def test_what_is_kept_is_not_asked_about_and_not_taken_back(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2"), *edit("b", "B = 1", "B = 2"))
    kernel.agent_runs.keep_files(["src/a.py"])
    assert set(files(kernel)) == {"src/b.py"}
    run(kernel, *edit("a", "A = 2", "A = 3"))
    assert kernel.agent_runs.before_and_now("src/a.py") == ("A = 2\n", "A = 3\n")
    assert kernel.agent_runs.undo_files(["src/a.py", "src/b.py"])["ok"] and (text(kernel, "a"), text(kernel, "b")) == ("A = 2\n", "B = 1\n")
    run(kernel, *edit("c", "C = 1", "C = 2"), *edit("b", "B = 1", "B = 9"))
    kernel.agent_runs.keep_files(["src/c.py"])
    line = next(n for n in kernel.agent_runs.notices() if n["button"] == "Undo all of it")
    assert kernel.agent_runs.undo(line["call"].partition("run=")[2])["ok"] and (text(kernel, "c"), text(kernel, "b")) == ("C = 2\n", "B = 1\n")


def test_kept_while_the_agent_is_still_at_work(kernel):  # noqa: F811
    """What the same run does later goes back to what was kept, not to what stood there before the run."""
    says, steps = kernel.adapter.stream_completion, []

    def keeps_after_the_first_edit(*a, **k):
        steps.append(text(kernel, "a"))
        if len(steps) == 3:
            kernel.agent_runs.keep_files(["src/a.py"])
        yield from says(*a, **k)

    kernel.adapter.stream_completion = keeps_after_the_first_edit
    run(kernel, *edit("a", "A = 1", "A = 2"), *edit("a", "A = 2", "A = 3"), *edit("b", "B = 1", "B = 2"))
    assert steps[2] == "A = 2\n" and kernel.agent_runs.before_and_now("src/a.py") == ("A = 2\n", "A = 3\n")
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and (text(kernel, "a"), text(kernel, "b")) == ("A = 2\n", "B = 2\n")
    line = next(n for n in kernel.agent_runs.notices() if n["button"] == "Bring it back")
    assert kernel.agent_runs.again(urllib.parse.unquote(line["call"].partition("run=")[2]))["ok"] and text(kernel, "a") == "A = 3\n"
    assert kernel.agent_runs.undo_files(["src/a.py", "src/b.py"])["ok"] and (text(kernel, "a"), text(kernel, "b")) == ("A = 2\n", "B = 1\n")
    while kernel.undo_event()["ok"]:
        pass
    assert text(kernel, "a") == "A = 1\n"  # step by step all goes back, also what was kept


def test_a_command_after_a_keep_waits_anew(kernel):  # noqa: F811
    says, steps = kernel.adapter.stream_completion, []

    def keeps_after_the_edit(*a, **k):
        steps.append(1)
        if len(steps) == 3:
            kernel.agent_runs.keep_files(["src/a.py"])
        yield from says(*a, **k)

    kernel.adapter.stream_completion = keeps_after_the_edit
    run(kernel, *edit("a", "A = 1", "A = 2"), call("run_command", command="echo X = 3 >> src/a.py"))
    assert kernel.agent_runs.before_and_now("src/a.py") == ("A = 2\n", "A = 2\nX = 3\n") and set(files(kernel)) == {"src/a.py"}
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and text(kernel, "a") == "A = 2\n"


def test_a_move_that_was_kept_is_no_move_any_more(kernel):  # noqa: F811
    says, steps = kernel.adapter.stream_completion, []

    def keeps_after_the_move(*a, **k):
        steps.append(1)
        if len(steps) == 2:
            kernel.agent_runs.keep_files(["src/d.py"])
        yield from says(*a, **k)

    kernel.adapter.stream_completion = keeps_after_the_move
    run(kernel, call("run_command", command="mv src/a.py src/d.py"), call("run_command", command="echo D = 2 >> src/d.py"))
    line = files(kernel)["src/d.py"]
    assert (line["was"], line["new"], line["added"]) == ("", False, 1) and kernel.agent_runs.before_and_now("src/d.py") == ("A = 1\n", "A = 1\nD = 2\n")


def test_all_kept_and_the_line_goes(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2"))
    assert kernel.agent_runs.notices()
    kernel.agent_runs.keep_files(["src/a.py"])
    assert not kernel.agent_runs.notices() and files(kernel) == {} and kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n"


def test_what_the_person_wrote_since_is_never_lost(kernel):  # noqa: F811
    run(kernel, *edit("a", "A = 1", "A = 2"), *edit("b", "B = 1", "B = 2"))
    (kernel.workspace_root / "src/a.py").write_text("MINE\n")
    assert "changed it since" in files(kernel)["src/a.py"]["held"]
    res = kernel.agent_runs.undo_files(["src/a.py", "src/b.py"])
    assert res["ok"] and "src/a.py changed since" in res["text"] and text(kernel, "a") == "MINE\n" and text(kernel, "b") == "B = 1\n"


def test_kept_is_known_after_a_restart(kernel, tmp_path):  # noqa: F811
    from kvlink.studio.kernel import StudioKernel
    from test_undo_of_a_run import Says

    run(kernel, *edit("a", "A = 1", "A = 2"), *edit("b", "B = 1", "B = 2"))
    kernel.agent_runs.keep_files(["src/a.py"])
    kernel.close()
    again = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=tmp_path / "state")
    try:
        assert set(files(again)) == {"src/b.py"} and again.agent_runs.undo_files(["src/b.py"])["ok"] and text(again, "b") == "B = 1\n"
    finally:
        again.close()


def ask(web, path, body=None, human=True):  # noqa: F811
    head = {"Content-Type": "application/json", "Origin": web.url, **({"X-Studio-Human-Token": web.token} if human else {})}
    req = urllib.request.Request(web.url + path, method="GET" if body is None else "PUT", headers=head, data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_only_the_person_sees_and_decides(web) -> None:  # noqa: F811
    at = "/api/studio/agent/changes"
    assert ask(web, at)[1] == {"ok": True, "files": [], "read": [], "works": False}
    assert ask(web, at + "/file?path=nothing")[1] == {"ok": True, "before": None, "now": None} and ask(web, at + "/file?path=../x")[1]["now"] is None
    assert ask(web, at, human=False)[0] == ask(web, at + "/file?path=a", human=False)[0] == ask(web, at + "/keep", {"files": []}, human=False)[0] == 403
    assert ask(web, at + "/undo", {"files": ["a"]})[1]["code"] == "NOTHING" and ask(web, at + "/undo", {"files": "a"})[0] == 400 and ask(web, at + "/keep", {"files": ["a"]})[0] == 200


def test_the_counts_are_of_the_project_only(web) -> None:  # noqa: F811
    import subprocess

    from kvlink.studio.coding_workspace_api import get_git_before, get_git_summary

    top = web.k.workspace_root / "repo"
    project = top / "game"
    (project / ".kvstudio").mkdir(parents=True)
    (project / "a.js").write_text("one\n")
    (top / "other.js").write_text("one\n")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=top, check=True, capture_output=True)  # noqa: E731
    git("init", "-q"), git("add", "."), git("commit", "-qm", "x")
    (project / "a.js").write_text("one\ntwo\n")
    (top / "other.js").write_text("two\n")
    (project / ".kvstudio/state.json").write_text("1\n" * 9000)
    got = get_git_summary(project)
    assert [(f["path"], f["added"], f["deleted"]) for f in got["files"]] == [("a.js", 1, 0)] and (got["files_changed"], got["insertions"]) == (1, 1)
    assert get_git_before(project, "a.js") == {"ok": True, "before": "one\n", "now": "one\ntwo\n"} and get_git_before(project, "new.js")["before"] is None
    assert ask(web, "/api/studio/git/before?path=../x")[0] == 400 and ask(web, "/api/studio/git/before?path=a", human=False)[0] == 403

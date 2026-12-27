"""What a command of the coding agent changes is loaded only if it was loaded before, was read in the run, or stands in the command. The person sees the rest and can load it.

CPU only, with a pretended model."""
from __future__ import annotations


import pytest

from test_agent_writes import call, go, k, sh  # noqa: F401
from test_stop_answer import Studio, model, studio, studios  # noqa: F401

BUILD = "import pathlib\nfor n in range(40):\n    p = pathlib.Path(f'out/page{n}.html'); p.parent.mkdir(exist_ok=True); p.write_text('<p>new</p>')\npathlib.Path('app.py').write_text('x = 9\\n')\npathlib.Path('out/pic.png').write_bytes(b'\\x89PNG\\0')\n"


def loaded(k) -> set[str]:  # noqa: F811
    with k._lock:
        return {f for b in k.active_bricks for f in (b.get("file"), *(b.get("members") or ())) if f}


def told(k) -> list[str]:  # noqa: F811
    events = k.threads[k.active_thread_id]["turns"][-1]["receipt"]["tool_events"]
    return [f for e in events for f in e.get("not_loaded") or ()]


def test_a_build_loads_nothing_that_nobody_asked_about(k) -> None:  # noqa: F811
    (k.workspace_root / "build.py").write_text(BUILD)
    k.mount_file("app.py")
    go(k, sh("python3 build.py"))
    assert not {f for f in loaded(k) if f.startswith("out/")}
    assert sorted(told(k)) == sorted(f"out/page{n}.html" for n in range(40))  # not the picture, and not app.py
    brick = next(b for b in k.active_bricks if "app.py" in (b.get("file"), *(b.get("members") or ())))
    assert "x = 9" in brick["content"]  # it was loaded, so it is read again


def test_what_the_command_names_is_loaded(k) -> None:  # noqa: F811
    (k.workspace_root / "a").mkdir()
    (k.workspace_root / "b").mkdir()
    go(k, sh("echo 'n = 1' > new.py && echo one > a/index.txt && echo two > b/index.txt && cp a/index.txt b/other.txt"))
    assert {"new.py", "a/index.txt", "b/index.txt", "b/other.txt"} <= loaded(k) and told(k) == []
    (k.workspace_root / "all.py").write_text("for d in 'ab':\n    open(d + '/same.txt', 'w').write(d)\n")
    go(k, sh("python3 all.py  # writes same.txt"))  # two files have this name: which one is meant nobody can say
    assert not {"a/same.txt", "b/same.txt"} & loaded(k) and told(k) == ["a/same.txt", "b/same.txt"]


def test_what_was_read_in_the_run_is_loaded(k) -> None:  # noqa: F811
    (k.workspace_root / "build.py").write_text("open('old.py', 'w').write('old = 2\\n')\n")
    go(k, call("read_file", path="old.py"), sh("python3 build.py"))
    assert "old.py" in loaded(k) and told(k) == []


def test_the_person_loads_them(studio: Studio) -> None:  # noqa: F811
    (studio.workspace / "one.txt").write_text("1\n")
    got = studio.post("/api/studio/kv/mount_files", {"files": ["one.txt", "words.py", "gone.txt"]})
    assert got["ok"] and got["loaded"] == ["one.txt", "words.py"] and list(got["not_loaded"]) == ["gone.txt"] and got["text"].startswith("Loaded: 2 of 3. gone.txt")
    assert {"one.txt", "words.py"} <= loaded(studio.kernel)
    studio.headers = {x: v for x, v in studio.headers.items() if "Token" not in x}
    assert "error" in studio.post("/api/studio/kv/mount_files", {"files": ["one.txt"]})


def test_the_line_under_the_answer() -> None:
    import shutil

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    from test_page_first_round import node

    many, one, none, left = node("""
      const { changedByCommand, withoutHtml } = await import("./studio_v2/modules/without_files.js");
      const html = (files) => withoutHtml(changedByCommand({ tool_events: [{}, { not_loaded: files }] }), "t1");
      console.log(JSON.stringify([html(["a", "b<"]), html(["a"]), html([]),
        changedByCommand({ tool_events: [{ not_loaded: ["a", "b", "c"] }] }, [{ file: "a" }, { members: ["b"] }]).files]));""")
    assert left == ["c"]  # what has been loaded since is not named any more
    assert "2 files changed by the command, not loaded" in many and "Load all 2</button>" in many and "b&lt;" in many and "data-fresh" in many and "graphics card" not in many
    assert "1 file changed by the command, not loaded" in one and none == ""


def test_files_left_out_because_the_question_was_too_long() -> None:
    """They are still loaded, so there is nothing to load again."""
    import shutil

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    from test_page_first_round import node

    many, one, card = node("""
      const { withoutHtml } = await import("./studio_v2/modules/without_files.js");
      const html = (files, why) => withoutHtml({ files, of: 24, text: `Without ${files.length} of 24 loaded files`, why }, "t2");
      console.log(JSON.stringify([html(["src/a.py", "src/b.py"], "length"), html(["src/a.py"], "length"), html(["src/a.py"])]));""")
    assert "too long for the model with them. They are still loaded. Name one in your question" in many and "src/b.py" in many
    assert "too long for the model with it. It is still loaded. Name it in your question" in one
    assert "<button" not in many + one and "graphics card" not in many + one and "<button" in card and "graphics card" in card

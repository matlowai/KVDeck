"""The first question of a conversation loads the files that the search finds, as far as the server has room (`found_files`)."""
import pytest

from kvlink.studio import agent_policy as ap
from kvlink.studio import found_files as ff
from kvlink.studio import full_card
from test_full_card import FILE, aside, ask, everything_sent, k, loaded  # noqa: F401  (k: kernel with eight loaded files and a pretended card)

WORD = "the marmalade press leaks"


def hit(path, size, named=False):
    return {"path": path, "est_tokens": size, "rrf_breakdown": {"named": 1.0} if named else {"fts5": 0.1}}


@pytest.fixture()
def project(k, monkeypatch):  # noqa: F811
    (k.workspace_root / "tests").mkdir()
    for i in range(12):
        (k.workspace_root / f"press{i:02}.py").write_text(f"# {WORD}\n" + f"part_{i} = 1  # marmalade\n" * 60)
        (k.workspace_root / f"tests/test_leak{i:02}.py").write_text(f"# {WORD} {WORD}\n" + "check = 1  # marmalade press leaks\n" * 60)
    for i in list(k.ids.values()):
        k.evict_brick(i, actor="human")
    real = k.adapter.health
    monkeypatch.setattr(k.adapter, "health", lambda *a, **kw: {**real(), "max_model_len": 1_048_576})
    k.new = lambda: k.create_thread("t")["id"]
    return k


def switch(k, how="all"):  # noqa: F811
    k.update_studio_config({"load_found_files": how})


def found(events):
    return [p for e, p in events if e == "files_found"]


def tight(k, files):  # noqa: F811
    """Others fill the card until there is room for so many more files beside what is loaded and the answer."""
    k.kept.drop(k.kept.handles())  # the files that `project` has taken out would give their room
    room = full_card.Room(k.server.metrics())
    k.server.others += room.free - room.for_answer(262_144) - room.for_bricks(k._files_on_card()) - files * (2 * 7 + room.state)


def test_nothing_happens_unless_it_is_switched_on(project):
    before = loaded(project)
    assert not found(ask(project, WORD, thread_id=project.new())) and loaded(project) == before


@pytest.mark.parametrize("how", ["100k", "200k", "all"])
def test_the_first_question_loads_what_it_needs_and_says_so(project, how):
    switch(project, how)
    tid = project.new()
    events = ask(project, WORD, thread_id=tid)
    (got,) = found(events)
    assert {f"press{i:02}.py" for i in range(12)} <= set(got["files"]) == set(loaded(project)) and f"{len(got['files'])} files loaded" in got["text"]
    assert next(p for e, p in events if e == "done")["turn"]["receipt"]["files_found"]["files"] == got["files"]
    assert sum("press" in b for b in project.server.said[-1]["bricks"]) + everything_sent(project).count("FILE: press") >= 12  # the answer stands on them
    assert not found(ask(project, WORD, thread_id=tid))  # they are loaded, and it is no first question


def test_one_undo_takes_all_of_it_back(project):
    before = loaded(project)
    switch(project)
    ask(project, WORD, thread_id=project.new())
    assert len(loaded(project)) > len(before)
    assert project.undo_event()["ok"]
    assert loaded(project) == before


def test_nothing_leaves_the_card_for_it_and_the_model_hears_what_has_no_room(project):
    mine = "tree00.py"
    project.mount_file(mine)
    ask(project, "hello", thread_id=project.new())
    tight(project, 5)
    switch(project)
    (got,) = found(ask(project, WORD, thread_id=project.new()))
    assert 0 < len(got["files"]) <= 5 and got["no_room"] >= 19 and mine in loaded(project) and not aside(project)
    sent = everything_sent(project)
    assert "FOUND, NOT LOADED" in sent and got["next"][0] in sent.split("FOUND, NOT LOADED")[1]


def test_a_hidden_file_is_neither_loaded_nor_named(project):
    rules = project.guardrails.get_policy()
    project.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": "press03.py", "mode": "deny"}]}, headers={"X-Studio-Human-Token": project.guardrails.human_token}, actor="human")
    switch(project)
    tight(project, 3)
    events = ask(project, WORD, thread_id=project.new())
    assert found(events) and "press03.py" not in str(found(events)) and "press03.py" not in everything_sent(project)


def test_a_file_hidden_later_is_not_named_any_more(project):
    switch(project)
    tight(project, 3)
    tid = project.new()
    (got,) = found(ask(project, WORD, thread_id=tid))
    gone = got["next"][0]
    rules = project.guardrails.get_policy()
    project.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": gone, "mode": "deny"}]}, headers={"X-Studio-Human-Token": project.guardrails.human_token}, actor="human")
    ask(project, "and now?", thread_id=tid)
    assert "FOUND, NOT LOADED" in everything_sent(project) and gone not in everything_sent(project)


@pytest.mark.parametrize("how", [dict(ephemeral=True), dict(as_it_is=True)])
def test_not_for_questions_that_leave_nothing_behind(project, how):
    switch(project)
    before = loaded(project)
    assert not found(ask(project, WORD, thread_id=project.new(), **how)) and loaded(project) == before


def test_a_server_that_does_not_say_its_room_gets_nothing(project):
    switch(project)
    project.server.tells = False
    before = loaded(project)
    (got,) = found(ask(project, WORD, thread_id=project.new()))
    assert not got["files"] and "does not say how much room" in got["text"] and loaded(project) == before


def outcome(k, question=WORD):  # noqa: F811
    """(what the person reads, what the model reads about the search)"""
    (got,) = found(ask(k, question, thread_id=k.new()))
    return got, ff.for_the_model(got, set())


def test_nothing_found_and_no_room_are_told_apart(project):
    switch(project)
    got, model = outcome(project, "zyzzyva quux?")
    assert (got["files"], got["found"], got["no_room"]) == ([], 0, 0) and "found no file" in got["text"] and "found no file" in model
    assert "found no file" in everything_sent(project)
    tight(project, 0)
    got, model = outcome(project)
    assert not got["files"] and got["no_room"] == got["found"] >= 24 and "no room" in got["text"] and "FOUND, NOT LOADED" in model
    assert "FOUND, NOT LOADED" in everything_sent(project)


def test_a_search_that_could_not_read_every_file_says_so(project, monkeypatch):
    switch(project)
    real = project.mem_search_query
    monkeypatch.setattr(project, "mem_search_query", lambda *a, **kw: {**real(*a, **kw), "note": project.SEARCH_INCOMPLETE})
    got, model = outcome(project)
    assert got["files"] and project.SEARCH_INCOMPLETE in got["text"] and project.SEARCH_INCOMPLETE in model
    assert project.SEARCH_INCOMPLETE in everything_sent(project)


def failing(k, monkeypatch, path, error):  # noqa: F811
    real = k.mount_file

    def mount(rel, *a, **kw):
        if rel == path:
            raise error
        return real(rel, *a, **kw)

    monkeypatch.setattr(k, "mount_file", mount)


def test_files_that_fail_are_not_counted_as_loaded(project, monkeypatch):
    switch(project)
    failing(project, monkeypatch, "press04.py", PermissionError("no"))
    got, model = outcome(project)
    size = {h["path"]: h["est_tokens"] for h in project.mem_search_query(WORD, top_k=99)["hits"]}
    assert "press04.py" not in got["files"] and got["tokens"] == sum(max(64, size[f]) for f in got["files"])
    assert got["not_read"] == ["press04.py"] and "could not be read: press04.py" in got["text"] and "COULD NOT BE READ: press04.py" in model


def test_a_file_hidden_between_the_search_and_the_loading_is_not_spoken_of(project, monkeypatch):
    switch(project)
    real = project.load_together

    def hide_first(files, *a):
        rules = project.guardrails.get_policy()
        project.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": "press04.py", "mode": "deny"}]}, headers={"X-Studio-Human-Token": project.guardrails.human_token}, actor="human")
        return real(files, *a)

    monkeypatch.setattr(project, "load_together", hide_first)
    got, model = outcome(project)
    assert got["files"] and "press04.py" not in str(got) + model + everything_sent(project)


def test_undo_takes_back_what_was_loaded_before_an_error(project, monkeypatch):
    before = loaded(project)
    failing(project, monkeypatch, "press02.py", RuntimeError("something nobody thought of"))
    with pytest.raises(RuntimeError):
        project.load_together(["press00.py", "press01.py", "press02.py", "press03.py"], project.model_view(), "four")
    assert {"press00.py", "press01.py"} <= set(loaded(project))
    assert project.undo_event()["ok"] and loaded(project) == before


def test_what_is_picked():
    hits = [hit("tests/test_a.py", 900), hit("notes.md", 200), hit("big.py", 9000), hit("a.py", 3000), hit("have.py", 100), hit("tests/test_b.py", 900), hit("b.rs", 3000)]
    paths = lambda q: [h["path"] for h in ff.in_order(hits, q)]
    assert paths("it leaks") == ["big.py", "a.py", "have.py", "b.rs", "tests/test_a.py", "notes.md", "tests/test_b.py"]
    assert paths("it leaks, see test_b.py")[3:5] == ["tests/test_b.py", "b.rs"]
    assert paths("The documentation is wrong\nsays a.py") == paths("tests fail") == [h["path"] for h in hits]  # these are asked about
    assert paths("it leaks\nsince the tests ran")[0] == "big.py"  # a word further down is not what the question is about
    chosen, used, no_room = ff.pick(ff.in_order(hits, "it leaks"), {"have.py"}, 8000, 10**6)
    assert ([w.what for w in chosen], used, no_room) == (["a.py", "b.rs", "tests/test_a.py", "notes.md", "tests/test_b.py"], 8000, ["big.py"])
    chosen, used, no_room = ff.pick([hit("a.py", 6400), hit("b.py", 640)], set(), 10**6, 150, 64, 92)
    assert ([w.what for w in chosen], used, no_room) == (["b.py"], 640, ["a.py"])
    assert ff.pick([], set(), 100, 100) == ([], 0, [])


@pytest.mark.parametrize("question", ["the marmalade tests fail", "the documentation of the marmalade press is wrong"])
def test_a_question_about_tests_or_documents_finds_them(project, question):
    (project.workspace_root / "guide.md").write_text("# Documentation of the marmalade press\n" + "how the marmalade press is cleaned\n" * 80)
    switch(project)
    tight(project, 6)
    (got,) = found(ask(project, question, thread_id=project.new()))
    assert any(f.startswith("tests/") for f in got["files"]) if "tests" in question else "guide.md" in got["files"]


@pytest.mark.parametrize("path,own", [("src/a.py", True), ("a.tsx", True), ("tests/a.py", False), ("pkg/a_test.go", False), ("vendor/x/a.go", False), ("README.md", False), ("package-lock.json", False), ("latest/a.py", True)])
def test_what_is_program(path, own):
    assert ff.is_program(path) is own


def test_a_slow_list_of_stored_files_is_asked_once_more(k, monkeypatch):  # noqa: F811
    """Seen with eight questions at once: the server needed more than 2.5 s for its list, and an answer of two minutes was thrown away."""
    real, waits = k.adapter.list_engine_bricks, []
    monkeypatch.setattr(k.adapter, "list_engine_bricks", lambda: {"supported": False, "status": 503, "error": "timed out"})

    def with_time(path, timeout=2.5):
        waits.append((path, timeout))
        return 200, real()["data"]

    monkeypatch.setattr(k.adapter, "_get_json", with_time)
    events = ask(k)
    assert not [p for e, p in events if e == "error"] and events[-1][1]["ok"]
    assert ("/v1/kv/bricks", 30) in waits
    monkeypatch.setattr(k.adapter, "_get_json", lambda *a, **kw: (503, {"error": "away"}))
    with pytest.raises(RuntimeError, match="brick registry"):  # a server that stays away is still an error
        ask(k)


def agent(k, text=WORD, **more):  # noqa: F811
    return list(k.run_coding_agent_turn(text, thread_id=k.new(), context_mode="kv_os", **more))


def first_request(k):  # noqa: F811
    return "\n".join(str(m["content"]) for m in k.server.said[-1]["messages"])


@pytest.mark.parametrize("asked", [ask, agent])
def test_the_model_hears_that_there_is_a_project(project, asked):
    for i in [b["id"] for b in project.active_bricks if b.get("file")]:
        project.evict_brick(i, actor="human")
    n = len(project.list_files(view=project.model_view(), include_hashes=False))
    asked(project, "is there a function that presses oranges?", **({"thread_id": project.new()} if asked is ask else {}))
    said = first_request(project)
    assert f"PROJECT: the folder ws with {n} files. None of them is in front of you yet" in said
    assert ("mem_search finds them and read_file" if asked is agent else "mem.search finds them and read_workspace_file") in said


def test_the_number_of_files_leaves_out_what_is_hidden(project):
    tid = project.new()
    ask(project, "hello", thread_id=tid)
    n = len(project.list_files(view=project.model_view(), include_hashes=False))
    assert f"with {n} files" in first_request(project)
    rules = project.guardrails.get_policy()
    project.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": "press*.py", "mode": "deny"}]}, headers={"X-Studio-Human-Token": project.guardrails.human_token}, actor="human")
    ask(project, "hello again", thread_id=tid)
    assert f"with {n - 12} files" in first_request(project)


def test_the_coding_agent_starts_with_the_found_files_too(project):
    before = loaded(project)
    assert not found(agent(project)) and loaded(project) == before  # off
    switch(project)
    tight(project, 6)
    events = agent(project)
    (got,) = found(events)
    assert got["files"] and set(got["files"]) <= {f for b in project.active_bricks for f in (b.get("file"), *(b.get("members") or ()))}
    assert "FOUND, NOT LOADED" in first_request(project) and "read_file shows one" in first_request(project)
    assert got["next"][0] in first_request(project).split("FOUND, NOT LOADED")[1]


@pytest.mark.parametrize("room", [True, False])
def test_the_coding_agent_still_has_the_found_files_at_its_first_request(project, monkeypatch, room):
    """It used to put up to four of them aside before the first request, the best hit first, because its own fixed limit was eight files."""
    for i in range(10):
        (project.workspace_root / f"marmalade_press{i}.py").write_text(f"# {WORD} {WORD}\n" + "\n".join(f"part_99_{n} = {n}  # {WORD}" for n in range(500)))
    monkeypatch.setattr(ap, "ROOM_FROM_SERVER", room)
    switch(project)
    (got,) = found(agent(project))
    gone = set(got["files"]) - {f for b in project.active_bricks for f in (b.get("file"), *(b.get("members") or ()))}  # small ones are in bundles
    assert "marmalade_press0.py" in got["files"] and len(got["files"]) > 12
    assert not gone if room else gone  # with the fixed limits some have left: the test sees the difference


def test_a_very_large_folder_is_not_counted_to_its_end(project, monkeypatch):
    for i in range(60):
        (project.workspace_root / f"m{i}.py").write_text("x = 1\n")
    monkeypatch.setattr(ff, "MANY", 20)
    looked, real = [], project.is_path_visible_in_view
    monkeypatch.setattr(project, "is_path_visible_in_view", lambda rel, *more, **named: looked.append(rel) or real(rel, *more, **named))
    [line], _ = project.about_the_project(project.model_view(), "t", ())
    assert "with more than 20 files. None of them is in front of you yet" in line and len(looked) < 60
    assert "All of them" not in ff.the_project("p", 21, 30, "s", "r") and "with 20 files. All of them" in ff.the_project("p", 20, 20, "s", "r")

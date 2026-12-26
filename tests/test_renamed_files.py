"""A file renamed or moved by another program stays itself: its notes, links, order and place on the deck go along. When it is
not sure which file it is, nothing moves. What was hidden or cut out stays so."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from kvlink.studio.graph import StudioGraph
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_hidden_from_models import TextOnly

SCENE = "---\nchapter: 1\ncharacters: [Ada]\n---\n\n# The pier\n\n" + "Rain fell on the pier all night.\n" * 5
CODE = "import json\n\n\ndef load(path):\n    return json.loads(path)\n\n\ndef save(path):\n    return path\n"


def make(ws: Path, state: Path) -> StudioKernel:
    return StudioKernel(ws, adapter=TextOnly(), state_dir=state, guardrails=GuardrailsEngine(ws, audit_path=state / "a.jsonl", floor_path=state / "none.json"))


@pytest.fixture
def k(tmp_path: Path):
    ws = tmp_path / "ws"
    for folder in ("scenes", "characters", "src"):
        (ws / folder).mkdir(parents=True)
    (ws / "scenes/one.md").write_text(SCENE)
    (ws / "scenes/two.md").write_text("---\ndepends_on: [one]\n---\n# After\n\nThe sun came out again over the bay.\n")
    (ws / "characters/ada.md").write_text("# Ada\n\nShe owns a small red boat and a big dog.\n")
    (ws / "src/store.py").write_text(CODE)
    (ws / "src/main.py").write_text("import store\n\nprint(store.load('x'), 'and nothing else happens here')\n")
    kernel = make(ws, tmp_path / "state")
    for p in sorted(ws.rglob("*.*")):
        rel = p.relative_to(ws).as_posix()
        if not rel.startswith(".kvstudio"):
            kernel.index_file(rel, p.read_text())
    yield kernel
    kernel.close()


def eid(k: StudioKernel, rel: str) -> str | None:
    return next((e.id for e in k.graph.entities.values() if e.uri == f"file://{rel}" and e.kind == "file"), None)


def links(k: StudioKernel) -> set[tuple[str, str, str]]:
    return {(e.from_id, e.rel, e.to_id) for e in k.graph.edges}


def move(k: StudioKernel, old: str, new: str) -> None:
    (k.workspace_root / new).parent.mkdir(parents=True, exist_ok=True)
    os.rename(k.workspace_root / old, k.workspace_root / new)


def files(k: StudioKernel) -> list[str]:
    return [f["path"] for f in k.list_files(actor="human")]


def asked(k: StudioKernel) -> str:
    return json.dumps(k.compose_chat_context("What happens?")["messages"], ensure_ascii=False)


def seen_long_ago(k: StudioKernel) -> None:
    """As if time had passed since Studio last looked. Two files made within one tick of the clock have the same time."""
    for e in k.graph.entities.values():
        if e.seen:
            e.seen["at"] -= 10**10


def has_the_number_of(k: StudioKernel, old: str, new: str) -> None:
    """The file system gave the number of the deleted file to this new one, as ext4 often does."""
    ent, st = k.graph.entities[eid(k, old)], (k.workspace_root / new).stat()
    ent.seen["entry"] = [st.st_dev, st.st_ino]
    k.graph.entities.touch(ent.id)


def test_a_scene_with_a_note_links_and_an_order(k: StudioKernel) -> None:
    one = eid(k, "scenes/one.md")
    k.graph.reorder_contains("book", [one, eid(k, "scenes/two.md")])
    k.add_comment("scenes/one.md", "Too much rain", quote="Rain fell", actor="human")
    before = links(k)
    assert len(before) == 5  # Ada, depends on, the import, and the order
    move(k, "scenes/one.md", "part 1/pier.md")
    files(k)
    assert eid(k, "part 1/pier.md") == one and eid(k, "scenes/one.md") is None
    assert links(k) == before
    assert [(c["path"], c["text"]) for c in k.list_comments("part 1/pier.md", actor="human")] == [("part 1/pier.md", "Too much rain")]
    assert [c["path"] for c in k.list_comments(actor="human")] == ["part 1/pier.md"]
    k.index_file("scenes/two.md", (k.workspace_root / "scenes/two.md").read_text())  # its text still names the old file
    assert links(k) == before
    again = StudioGraph(k.workspace_root, state_dir=k.state_dir)
    assert again.entities[one].uri == "file://part 1/pier.md" and again.entities[one].also == ["scenes/one.md"]


def test_a_note_that_is_undone_after_the_renaming(k: StudioKernel) -> None:
    note = k.add_comment("scenes/one.md", "Too much rain", actor="human")
    done = k.resolve_comment(note["id"], path="scenes/one.md")
    move(k, "scenes/one.md", "scenes/pier.md")
    files(k)
    assert k.undo_event(done["undo_event_id"])["ok"]
    assert [(c["path"], c["resolved"]) for c in k.list_comments(actor="human")] == [("scenes/pier.md", False)]


def test_a_loaded_code_file_keeps_its_place(k: StudioKernel) -> None:
    for rel in ("scenes/two.md", "src/store.py", "characters/ada.md"):
        k.mount_file(rel)
    order = [b["id"] for b in k.active_bricks]
    move(k, "src/store.py", "src/shelf.py")
    text = asked(k)  # nobody looked at the list of files
    assert [b["id"] for b in k.active_bricks] == order and "src/shelf.py" in text and "src/store.py" not in text and "json.loads(path)" in text
    assert k.away_files() == []
    # The code that names the old module is broken, so that link is not kept up.
    assert not any(rel == "imports" for _, rel, _ in links(k))
    (k.workspace_root / "src/main.py").write_text("import shelf\n")
    k.index_file("src/main.py", "import shelf\n")
    assert (eid(k, "src/main.py"), "imports", eid(k, "src/shelf.py")) in links(k)


def test_a_file_in_a_packed_group_and_one_that_was_taken_out(k: StudioKernel) -> None:
    k.mount_file("characters/ada.md")
    k.evict_brick(eid(k, "characters/ada.md"))
    with k._lock:
        texts = {m: (k.workspace_root / m).read_text() for m in ("src/main.py", "src/store.py")}
        body = "\n".join(f"### FILE: {m}\n{t.rstrip()}\n" for m, t in texts.items()) + "\n"
        k.active_bricks.append({
            "id": "crate_src", "kind": "crate", "crate_dir": "src", "title": "crate:src (2 files)", "tier": "T1", "members": list(texts),
            "member_contents": texts, "member_hashes": {}, "content": body, "tokens": 100, "rev": 1, "residency": "TEXT_ONLY",
        })
    move(k, "src/store.py", "src/shelf.py")
    move(k, "characters/ada.md", "characters/ada_long.md")
    files(k)
    crate = next(b for b in k.active_bricks if b["id"] == "crate_src")
    assert crate["members"] == ["src/main.py", "src/shelf.py"] and "### FILE: src/shelf.py" in crate["content"]
    assert [b["file"] for b in k.vault_bricks.values()] == ["characters/ada_long.md"]


def test_renamed_and_edited(k: StudioKernel) -> None:
    store = eid(k, "src/store.py")
    move(k, "src/store.py", "src/shelf.py")
    (k.workspace_root / "src/shelf.py").open("a").write("\n\ndef drop(path):\n    return None\n")
    files(k)
    assert eid(k, "src/shelf.py") == store


def test_the_number_of_a_deleted_file_is_no_proof(k: StudioKernel) -> None:
    k.add_comment("src/store.py", "Mine", actor="human")
    (k.workspace_root / "src/store.py").unlink()
    other = k.workspace_root / "src/other.py"
    other.write_text("def something_else():\n    return 1\n")
    has_the_number_of(k, "src/store.py", "src/other.py")
    files(k)
    assert eid(k, "src/other.py") is None and k.list_comments("src/other.py", actor="human") == []


@pytest.mark.parametrize("first_look", ["list", "save"])
@pytest.mark.parametrize("number", [None, "x", "y"])
def test_two_equal_copies_move_nothing(k: StudioKernel, number: str | None, first_look: str) -> None:
    k.add_comment("scenes/one.md", "Mine", actor="human")
    one = eid(k, "scenes/one.md")
    for name in ("x", "y"):
        (k.workspace_root / f"scenes/{name}.md").write_text(SCENE)
    has_the_number_of(k, "scenes/one.md", f"scenes/{number}.md" if number else "src/main.py")
    (k.workspace_root / "scenes/one.md").unlink()
    seen_long_ago(k)
    if first_look == "save":
        assert k.index_file("scenes/x.md", SCENE)["id"] != one
    files(k)
    assert eid(k, "scenes/one.md") == one and [c["path"] for c in k.list_comments(actor="human")] == ["scenes/one.md"]
    if first_look == "save":
        return
    (k.workspace_root / "scenes/y.md").unlink()
    files(k)
    assert [c["path"] for c in k.list_comments(actor="human")] == ["scenes/x.md"]


@pytest.mark.parametrize("older_by", [0, 1])
def test_a_copy_that_may_be_older_does_not_become_the_file(k: StudioKernel, older_by: int) -> None:
    (k.workspace_root / "scenes/copy.md").write_text(SCENE)
    has_the_number_of(k, "scenes/one.md", "src/main.py")
    (k.workspace_root / "scenes/one.md").unlink()
    k.graph.entities[eid(k, "scenes/one.md")].seen["at"] = (k.workspace_root / "scenes/copy.md").stat().st_ctime_ns + older_by
    files(k)
    assert eid(k, "scenes/copy.md") is None


def test_a_renamed_file_with_an_older_twin_moves(k: StudioKernel) -> None:
    (k.workspace_root / "scenes/twin.md").write_text(SCENE)
    one, twin = eid(k, "scenes/one.md"), k.index_file("scenes/twin.md", SCENE)["id"]
    k.graph.entities[twin].seen["at"] -= 10**10  # known for long
    move(k, "scenes/one.md", "scenes/pier.md")
    files(k)
    assert eid(k, "scenes/pier.md") == one and eid(k, "scenes/twin.md") == twin


def test_a_copy_beside_the_file_is_another_file(k: StudioKernel) -> None:
    (k.workspace_root / "scenes/copy.md").write_text(SCENE)
    files(k)
    k.index_file("scenes/copy.md", SCENE)
    assert eid(k, "scenes/copy.md") not in (None, eid(k, "scenes/one.md"))


def test_there_and_back_with_git(k: StudioKernel) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=k.workspace_root, check=True, capture_output=True)

    one = eid(k, "scenes/one.md")
    git("init", "-q", "-b", "main")
    git("add", "scenes")
    git("commit", "-qm", "a")
    git("checkout", "-qb", "other")
    git("mv", "scenes/one.md", "scenes/pier.md")
    git("commit", "-qm", "b")
    files(k)
    assert eid(k, "scenes/pier.md") == one
    seen_long_ago(k)
    git("checkout", "-q", "main")
    files(k)
    assert eid(k, "scenes/one.md") == one and k.graph.entities[one].also == ["scenes/pier.md"]


@pytest.mark.parametrize("both, same_number", [(False, True), (False, False), (True, False)])
def test_a_branch_where_the_file_has_another_name(k: StudioKernel, both: bool, same_number: bool) -> None:
    """On the other branch it is renamed and edited, and there is a new file; with `both`, the old name is there too. Whether git's
    new file gets the number of the old one is chance, so it is set here. On the way back it does not."""
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=k.workspace_root, check=True, capture_output=True)

    ws = k.workspace_root
    text = "# Notes\n\n## The harbour\n\n## The boat\n\n" + "The tide turns at noon.\n" * 6
    (ws / "notes.md").write_text(text)
    git("init", "-q", "-b", "a")
    git("add", "scenes", "characters", "src", "notes.md")
    git("commit", "-qm", "a")
    git("checkout", "-qb", "b")
    git("mv", "notes.md", "diary.md")
    (ws / "diary.md").write_text(text + "One more line.\n")
    (ws / "other.md").write_text("# Something else\n\nA list of tools for the workshop and nothing more.\n")
    if both:
        (ws / "notes.md").write_text("# Shopping\n\nBread, butter, and a new lamp for the hall.\n")
    git("add", "diary.md", "other.md", *(["notes.md"] if both else []))
    git("commit", "-qm", "b")
    git("checkout", "-q", "a")

    k.index_file("notes.md", text)
    notes, ada = eid(k, "notes.md"), eid(k, "characters/ada.md")
    k.graph.add_edge(notes, ada, "about", made_by="person")
    k.graph.reorder_contains("book", [eid(k, "scenes/two.md"), notes])
    k.add_comment("notes.md", "Is that so?", quote="The tide", actor="human")
    for rel in ("characters/ada.md", "notes.md", "scenes/two.md"):
        k.mount_file(rel)

    def everything() -> tuple:
        return (
            [(c["path"], c["text"]) for c in k.list_comments(actor="human")], links(k), k.graph.get_ordered_children("book"),
            [(b["id"], b["file"], b["content"]) for b in k.active_bricks], eid(k, "notes.md"),
        )

    before = everything()
    for _ in range(2):
        seen_long_ago(k)
        k.graph.entities[notes].seen["entry"] = [0, 0]
        k.graph.entities.touch(notes)
        git("checkout", "-q", "b")
        if same_number:
            has_the_number_of(k, "notes.md", "diary.md")
        files(k)
        asked(k)
        assert k.list_comments("other.md", actor="human") == [] and eid(k, "other.md") is None
        assert (notes, "about", ada) in links(k)
        where = [c["path"] for c in k.list_comments(actor="human")]
        assert where == (["diary.md"] if same_number else ["notes.md"])
        seen_long_ago(k)
        k.graph.entities[notes].seen["entry"] = [0, 0]
        k.graph.entities.touch(notes)
        git("checkout", "-q", "a")
        files(k)
        asked(k)
        assert everything() == before


def test_a_conversation_that_remembers_the_old_path(k: StudioKernel) -> None:
    move(k, "scenes/one.md", "scenes/pier.md")
    files(k)
    assert k.mount_file("scenes/one.md")["brick"]["file"] == "scenes/pier.md"


def lock(k: StudioKernel, **more: object) -> None:
    k.guardrails.policy_path.parent.mkdir(exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), **more}))


def test_a_locked_file_stays_locked_under_its_new_name(k: StudioKernel) -> None:
    lock(k, locked_paths=["scenes/one.md"])
    k.mount_file("scenes/one.md")
    move(k, "scenes/one.md", "scenes/pier.md")
    text = asked(k)
    assert not k.model_may_see("scenes/pier.md") and "Rain fell" not in text and "pier.md" not in text
    assert "scenes/pier.md" in files(k) and "scenes/pier.md" not in [f["path"] for f in k.list_files(actor="agent")]
    with pytest.raises(FileNotFoundError):
        k.mount_file("scenes/one.md", actor="agent")
    seen = json.dumps(k.get_visible_graph(actor="agent"))
    assert "pier" not in seen and "scenes/one" not in seen


def test_moved_out_of_a_hidden_folder_it_is_visible_but_its_old_name_is_not_told(k: StudioKernel) -> None:
    lock(k, rules=[{"pattern": "characters/**", "mode": "deny"}, {"pattern": "**", "mode": "rw"}])
    move(k, "characters/ada.md", "scenes/boat.md")
    files(k)
    assert k.model_may_see("scenes/boat.md")
    seen = k.get_visible_graph(actor="agent")
    ent = next(e for e in seen["entities"].values() if e["uri"].endswith("boat.md"))
    assert "also" not in ent and "seen" not in ent


def test_a_number_from_the_person_counts_under_the_new_name(k: StudioKernel) -> None:
    k.guardrails._policy["rank_overrides"] = {"scenes/one.md": 20}  # one written into the file by hand counts after a restart
    assert k.resolve_item_rank(rel_posix="scenes/one.md") == 20
    move(k, "scenes/one.md", "scenes/pier.md")
    files(k)
    assert k.resolve_item_rank(rel_posix="scenes/pier.md") == 20  # not the 1 of its head


@pytest.mark.parametrize("edited", [False, True])
def test_what_was_cut_out_stays_out(k: StudioKernel, edited: bool) -> None:
    text = "# Keys\n\n" + "".join(f"Line {i} is about the harbour.\n" for i in range(12)) + "The door code is 4711-ZEBRA.\nThe end of the page.\n"
    p = k.workspace_root / "scenes/keys.md"
    p.write_text(text)
    k.mount_file("scenes/keys.md")
    at = text.index("The door code")
    k.cut_from_editor("scenes/keys.md", at, at + 28, text[at : at + 28])
    assert "ZEBRA" not in asked(k) and "mark" not in (k.graph.entities[eid(k, "scenes/keys.md")].seen or {})
    move(k, "scenes/keys.md", "scenes/codes.md")
    if edited:  # so much that the cut itself cannot follow
        (k.workspace_root / "scenes/codes.md").write_text("# Keys\n\nAll new here. Remember that 4711-ZEBRA opens the door.\n")
    text = asked(k)
    assert "ZEBRA" not in text and ("about the harbour" in text) is not edited


def test_the_event_names_the_files(k: StudioKernel) -> None:
    move(k, "scenes/one.md", "scenes/pier.md")
    files(k)
    said = [e["payload"] for e in k.event_journal.replay_after(0, principal="human")["events"] if e["payload"].get("reason") == "files_renamed"]
    assert [s["renamed"] for s in said] == [[{"id": eid(k, "scenes/pier.md"), "from": "scenes/one.md", "to": "scenes/pier.md"}]]
    told = json.dumps(k.event_for_agents("state_sync", said[0]))
    assert "scenes/pier.md" in told and "scenes/one.md" not in told


def test_nothing_is_read_while_nothing_is_renamed(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    (k.workspace_root / "new.md").write_text("# Something new\n")
    monkeypatch.setattr(k.guardrails, "safe_read_text", lambda *a, **b: pytest.fail("read"))
    files(k)

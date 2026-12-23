"""A loaded file that is not on disk for a while, as when another Git branch is open, does not cost the person their deck."""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from kvlink.studio.kernel import CallerView, StudioKernel, _content_hash
from test_files_changed_elsewhere import asked, k, lines  # noqa: F401
from test_studio_v2_notices import ROOT


def deck(k: StudioKernel) -> list[str]:
    return [b["title"] for b in k.active_bricks if b.get("file") or b.get("kind") == "crate"]


def test_there_and_back_with_git(k: StudioKernel) -> None:
    ws = k.workspace_root
    git = lambda *a: subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *a], cwd=ws, check=True, capture_output=True)  # noqa: E731
    (ws / "always.md").write_text("The oak grows.\n")
    git("init", "-q", "-b", "main")
    git("add", "always.md")
    git("commit", "-qm", "1")
    git("branch", "other")
    git("add", "-A")
    git("commit", "-qm", "2")
    for f in ("a.md", "always.md", "b.md", "src/m0.py"):
        k.mount_file(f)
    before, texts = deck(k), {b["file"]: b["content"] for b in k.active_bricks if b.get("file")}
    git("checkout", "-q", "other")
    text = asked(k)
    assert deck(k) == ["always.md"] and "The oak" in text and "The birch" not in text and "The ash" not in text
    assert [f["file"] for f in k.get_state()["awayFiles"]] == ["a.md", "b.md", "src/m0.py"]
    asked(k)
    assert len(lines(k)) == 1
    git("checkout", "-q", "main")
    text = asked(k)
    assert deck(k) == before and {b["file"]: b["content"] for b in k.active_bricks if b.get("file")} == texts
    assert "The birch" in text and "The ash" in text and k.get_state()["awayFiles"] == [] and len(lines(k)) == 2


@pytest.mark.parametrize("order", [["m0", "m1"], ["m1", "m0"], ["m0", "m1", "m2"], ["m2", "m0", "m1"]])
def test_a_packed_group_gets_its_files_back_in_their_order(k: StudioKernel, order: list[str]) -> None:
    names = [f"src/m{i}.py" for i in range(3)]
    k.mount_file(names[0])
    texts = {n: (k.workspace_root / n).read_text() for n in names}
    body = "\n".join(f"### FILE: {n}\n{t.rstrip()}\n" for n, t in texts.items()) + "\n"
    own = next(b for b in k.active_bricks if b.get("file") == names[0])
    k.active_bricks = [{**own, "id": "crate_src", "entity_id": "crate_src", "kind": "crate", "file": None, "title": "crate:src (3 files)", "crate_dir": "src",
                        "members": names, "member_contents": texts, "member_hashes": {n: _content_hash(t) for n, t in texts.items()}, "content": body, "content_hash": _content_hash(body)}]
    for n in order:
        (k.workspace_root / f"src/{n}.py").unlink()
        k.read_changed_files()
    for n in reversed(order):
        (k.workspace_root / f"src/{n}.py").write_text(texts[f"src/{n}.py"])
        k.read_changed_files()
    (crate,) = [b for b in k.active_bricks if b.get("kind") == "crate"]
    assert crate["members"] == names and crate["content"] == body and crate["title"] == "crate:src (3 files)" and set(crate["member_contents"]) == set(names)


def test_it_comes_back_with_the_text_that_it_has_then(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.mount_subdoc("data.json", slice_key="tree")
    for f in ("a.md", "data.json"):
        (k.workspace_root / f).unlink()
    asked(k)
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    (k.workspace_root / "data.json").write_text(json.dumps({"tree": "elm", "bird": "wren"}))
    text = asked(k)
    assert "The rowan" in text and "elm" in text and "birch" not in text


def test_a_tag_that_came_meanwhile_holds(k: StudioKernel) -> None:
    k.mount_file("a.md")
    (k.workspace_root / "a.md").unlink()
    asked(k)
    (k.workspace_root / "a.md").write_text("---\ntags: [private]\n---\nThe rowan grows.\n")
    assert "rowan" not in asked(k)


def test_what_was_cut_out_stays_out(k: StudioKernel) -> None:
    f = k.workspace_root / "a.md"
    f.write_text("The birch grows.\nThe code is 4711.\n")
    k.mount_file("a.md")
    k.excise_brick_range(next(b["id"] for b in k.active_bricks if b.get("file") == "a.md"), 17, 34)
    f.unlink()
    asked(k)
    f.write_text("The birch grows.\nThe code is 4711.\n")
    text = asked(k)
    assert "The birch" in text and "4711" not in text


@pytest.mark.parametrize("how", ["taken off", "loaded by hand"])
def test_the_person_decides_meanwhile(k: StudioKernel, how: str) -> None:
    k.mount_file("a.md")
    (k.workspace_root / "a.md").unlink()
    asked(k)
    if how == "taken off":
        assert not k.evict_brick("a.md", actor="agent")["ok"] and k.evict_brick("a.md")["ok"]
    (k.workspace_root / "a.md").write_text("The rowan grows.\n")
    if how == "loaded by hand":
        k.mount_file("a.md")
    text = asked(k)
    assert ("The rowan" in text) is (how == "loaded by hand") and deck(k) == (["a.md"] if how == "loaded by hand" else [])
    assert k.get_state()["awayFiles"] == []


def test_only_the_person_sees_the_names(k: StudioKernel) -> None:
    k.mount_file("a.md")
    (k.workspace_root / "a.md").unlink()
    asked(k)
    assert k.get_state()["awayFiles"] == [{"file": "a.md", "place": k.away_files()[0]["place"]}]
    assert k.get_state(view=CallerView(principal="agent", view_id="a"))["awayFiles"] == []


def test_a_taken_out_brick_stays_among_those(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "a.md"))
    (k.workspace_root / "a.md").unlink()
    assert k.read_changed_files() == [] and [b["file"] for b in k.vault_bricks.values()] == ["a.md"]


def test_the_grey_lines_on_the_page() -> None:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    program = """
const made = {};
const el = () => ({ style: {}, kids: [], append(...k) { this.kids.push(...k); }, replaceChildren(...k) { this.kids = k; }, after(x) { made[x.id] = x; }, remove() { delete made[this.id]; } });
made["slot-brick-list"] = el();
const doc = { createElement: el, getElementById: (id) => made[id] || null };
const { showAwayFiles } = await import(process.env.MODULE);
const off = [];
showAwayFiles([{ file: "<b>.md", place: 2 }], (f) => off.push(f), doc);
const row = made["away-files"].kids[0];
row.kids[1].onclick();
const out = [row.kids[0].textContent, off];
showAwayFiles([], () => {}, doc);
console.log(JSON.stringify([...out, "away-files" in made]));
"""
    done = subprocess.run(["node", "--input-type=module", "-e", program], env={**os.environ, "MODULE": str(ROOT / "studio_v2/modules/away_files.js")}, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["<b>.md · not on disk now · comes back as number 2", ["<b>.md"], False]

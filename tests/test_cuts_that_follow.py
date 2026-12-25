"""A cut stays where it is while the file around it, or the cut lines themselves, are edited. What the person sees of it."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

import pytest

from kvlink.studio.cuts import CutList, CutUnclear
from kvlink.studio.kernel import CallerView, StudioKernel
from test_cuts import FILE, GAP, LOST, REST, SECRET, brick, cut, k, no_graphics_card, on_disk, readable  # noqa: F401
from test_studio_v2_notices import ROOT


def follows(k: StudioKernel) -> list[dict]:
    return k.get_state()["cuts"]["followed"]


def ask(k: StudioKernel) -> str:
    list(k.stream_chat("hello", enable_tools=False))
    return readable(k)


def test_an_edit_elsewhere_in_the_file_says_nothing(k: StudioKernel) -> None:
    cut(k)
    on_disk(k, FILE.replace("The ash number 40 grows", "The oak number 40 stands"))
    assert "oak number 40" in ask(k) and brick(k)["content"].count(GAP) == 1 and follows(k) == []


def test_there_is_a_way_back_on_the_page(k: StudioKernel) -> None:
    ids = cut(k)["cut_ids"] + cut(k, "The ash number 30 grows")["cut_ids"]
    (one,) = k.get_state()["cuts"]["kept"]
    assert one["text"] == "2 passages are cut out of a.md." and sorted(one["ids"]) == sorted(ids)
    assert k.put_cut_back(one["ids"])["ok"] and brick(k)["content"] == FILE and k.get_state()["cuts"]["kept"] == []


def test_changed_lines_stay_out_with_one_line_and_one_button(k: StudioKernel) -> None:
    ids = cut(k)["cut_ids"]
    now = FILE.replace(SECRET, "PASSWORD = moved to the vault\nVAULT_KEY = zebra-77")
    on_disk(k, now)
    text = ask(k)
    assert "vault" not in text and "zebra" not in text and "intro line" in text and "last line of the block" in text
    assert follows(k) == [{"file": "a.md", "ids": ids, "text": "The cut in a.md still holds. 2 changed lines are in it."}]
    assert k.get_state(view=CallerView(principal="agent", view_id="a"))["cuts"] == {}
    assert k.put_cut_back(ids)["ok"] and brick(k)["content"] == now and follows(k) == []


def test_a_deleted_passage_asks_nothing_and_stays_out_when_it_returns(k: StudioKernel) -> None:
    cut(k)
    without = FILE.replace(SECRET + "\n", "")
    on_disk(k, without)
    ask(k)
    assert brick(k)["content"] == without and follows(k) == [] and k.list_cuts()["waiting"] == [] and len(k.list_cuts()["cuts"]) == 1
    on_disk(k, FILE)
    assert SECRET not in ask(k) and brick(k)["content"] == FILE.replace(SECRET, GAP)


@pytest.mark.parametrize("where", ["end", "indented", "twice"])
def test_a_line_that_was_moved_stays_out(k: StudioKernel, where: str) -> None:
    cut(k)
    without = FILE.replace(SECRET + "\n", "")
    on_disk(k, {"end": without + SECRET + "\n", "indented": without + "if x:\n        " + SECRET + "\n", "twice": FILE + SECRET + "\n" + REST + SECRET}[where])
    assert SECRET not in ask(k) and "last line of the block" in brick(k)["content"]


def test_many_more_lines_are_named(k: StudioKernel) -> None:
    cut(k)
    on_disk(k, FILE.replace(SECRET, "".join(f"new line of settings {i}\n" for i in range(80))))
    ask(k)
    assert "81 changed lines are in it" in follows(k)[0]["text"] and "hides 80 lines more than you cut" in follows(k)[0]["text"]


def test_a_lost_place_waits_and_a_new_cut_answers(k: StudioKernel) -> None:
    cut(k)
    on_disk(k, LOST)
    assert "Row 3" not in ask(k) and not brick(k)
    (w,) = k.get_state()["cuts"]["waiting"]
    assert w["file"] == "a.md" and "cannot be found" in w["reason"] and "hunter" not in json.dumps(w)
    new = SECRET.replace("hunter2", "hunter3")
    at = LOST.index(new)
    assert k.cut_from_editor("a.md", at, at + len(new), new)["ok"]
    assert brick(k)["content"] == LOST.replace(new, GAP) and len(k.list_cuts()["cuts"]) == 1 and k.get_state()["cuts"]["waiting"] == []


def test_the_list_on_disk_has_no_text_and_loses_the_lines_with_the_cut(k: StudioKernel) -> None:
    ids = cut(k)["cut_ids"]
    (path,) = (k.state_dir / "cuts").glob("*.json")
    kept = path.read_text()
    assert '"lines"' in kept and "The ash" not in kept and "hunter" not in kept and path.stat().st_mode & 0o077 == 0
    k.put_cut_back(ids)
    assert '"lines"' not in path.read_text()


def test_a_big_file_is_quick() -> None:
    lines = [f"value_{i} = compute(step={i})" for i in range(6000)]
    text, c = "\n".join(lines), CutList(None)
    at = text.index("value_3000 ")
    c.add("f", text, at, at + 30)
    lines[2990:3010] = [f"other_{i} = 1" for i in range(25)]
    t = time.perf_counter()
    after = c.apply("f", "\n".join(lines))
    assert time.perf_counter() - t < 2 and "value_3000 " not in after.text and "value_2989 " in after.text and "value_3010 " in after.text


def test_a_place_without_any_sure_line_is_lost() -> None:
    c = CutList(None)
    text = "{\n}\n" * 5 + "the secret passage of it\n" + "{\n}\n" * 5
    at = text.index("the secret")
    c.add("f", text, at, at + 24)
    with pytest.raises(CutUnclear):
        c.apply("f", text.replace("the secret passage of it", "the other secret one"))


def test_the_notes_on_the_page() -> None:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    program = """
const made = {};
const el = () => ({ style: {}, kids: [], append(...k) { this.kids.push(...k); }, replaceChildren(...k) { this.kids = k; }, after(x) { made[x.id] = x; }, remove() { delete made[this.id]; } });
made["slot-brick-list"] = el();
const doc = { createElement: el, getElementById: (id) => made[id] || null };
const { showCutNotes } = await import(process.env.MODULE);
const sent = [];
const act = (what, body) => { sent.push([what, body]); return Promise.resolve(); };
showCutNotes({ followed: [{ text: "holds", ids: ["c1"] }], kept: [{ text: "1 passage", ids: ["c3"] }], waiting: [{ file: "a.md", reason: "lost", seen_hash: "h", found: [{ id: "c2" }], choices: { load_anyway: "x", not_needed: "y", cut_here: "z" } }] }, act, doc);
const rows = made["cut-notes"].kids.map((r) => r.kids.map((x) => x.textContent));
for (const r of made["cut-notes"].kids) for (const b of r.kids.slice(1)) b.onclick();
showCutNotes({}, act, doc);
console.log(JSON.stringify([rows, sent, "cut-notes" in made]));
"""
    done = subprocess.run(["node", "--input-type=module", "-e", program], env={**os.environ, "MODULE": str(ROOT / "studio_v2/modules/cut_notes.js")}, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    rows, sent, there = json.loads(done.stdout)
    assert rows[0] == ["holds", "Show the model these lines again"] and rows[1] == ["1 passage", "Put back"] and rows[2][1:] == ["Load it as it is", "This cut is no longer needed"]
    assert rows[2][0].startswith("a.md is not loaded: lost.") and "Hide from the model" in rows[2][0] and not there
    assert sent == [["put_back", {"cut_ids": ["c1"]}], ["put_back", {"cut_ids": ["c3"]}], ["decide", {"path": "a.md", "seen_hash": "h", "choice": "load_anyway", "cut": "c2"}],
                    ["decide", {"path": "a.md", "seen_hash": "h", "choice": "not_needed", "cut": "c2"}]]

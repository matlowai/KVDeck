"""The search finds the needed files in other languages than Python: pieces, links, long files in sections, and lists that never end without a word."""
from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path

import pytest

from kvlink.studio import found_files as ff
from kvlink.studio import found_lines, links, mem_search, pieces
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from test_found_files import ask, everything_sent, found, project, switch  # noqa: F401
from test_full_card import k  # noqa: F401

WORDS = "apple river stone window garden summer copper engine paper silver mountain letter basket candle forest bridge".split()


def names(path: str, text: str) -> list[str]:
    return [p.symbol for p in pieces.cut(path, text) if p.kind == "symbol"]


@pytest.mark.parametrize("path, text, want", [
    ("a.js", "import x from './x';\n\nexport const cost = (n) => {\n  return n;\n};\n\nexport const Tick = {\n  buy: function() {\n    return 1;\n  },\n  get price() {\n    return 2;\n  },\n  max(n) {\n    if (n) {\n      return 3;\n    }\n  }\n};\n",
     ["cost", "Tick", "buy", "price", "max"]),
    ("a.ts", "export interface Shop {\n  a: string;\n}\nexport default class Till extends Shop {\n  private async open(id: string): Promise<void> {\n  }\n}\n", ["Shop", "Till", "open"]),
    ("A.vue", "<script>\nexport default {\n  methods: {\n    update() {\n    }\n  }\n};\n</script>\n\n<template>\n  <div />\n</template>\n", ["methods", "update"]),
    ("a.rs", "impl<T> fmt::Debug for Clock<T> {\n    pub(crate) async fn tick(&self) {}\n}\nmod inner;\npub enum Kind {}\n", ["Clock", "tick", "Kind"]),
    ("a.go", "package a\n\nfunc (s *Store) Load(id int) error {\n}\n\ntype Store struct {\n}\n\nfunc New() *Store {\n}\n", ["Load", "Store", "New"]),
    ("a.cpp", "#include \"a.h\"\n\nvoid Grid::fill(int value)\n{\n  if (value) {\n  }\n}\n\nstatic int count(const Grid& g) {\n}\n", ["fill", "count"]),
    ("a.kt", "class Lamp {\n  suspend fun light() {\n  }\n}\n", ["Lamp", "light"]),
])
def test_where_something_begins(path: str, text: str, want: list[str]) -> None:
    assert names(path, text) == want
    assert "".join(text[p.start:p.end] for p in pieces.cut(path, text)) == text


def one_line(tokens: int) -> dict[str, str]:
    r = random.Random(1)
    rows = [{"id": i, "text": " ".join(r.choices(WORDS, k=12))} for i in range(tokens * 4 // 95)]
    rows[len(rows) // 2]["text"] = "the marmalade press leaks at the lower valve"
    script = "var a=0;" + "".join(f"function f{i}(b){{return b+{i}}};" for i in range(tokens * 4 // 30))
    return {"rows.json": json.dumps(rows), "app.min.js": script, "blob.txt": "x" * tokens * 4}


@pytest.mark.parametrize("name", ["rows.json", "app.min.js", "blob.txt"])
def test_a_file_of_one_line_is_cut_too(name: str) -> None:
    text = one_line(85_000)[name]
    assert "\n" not in text and len(text) > 320_000
    got = pieces.cut(name, text)
    assert "".join(text[p.start:p.end] for p in got) == text and max(p.end - p.start for p in got) <= pieces.MOST
    assert {p.line_start for p in got} == {p.line_end for p in got} == {1}
    if name != "blob.txt":  # it ends behind a bracket, a comma or a space
        assert all(text[p.end - 1] in "}]);, " for p in got[:-1])
    stretches = pieces.sections([(p.start, p.end) for p in got])
    assert [b for _, b in stretches[:-1]] == [a for a, _ in stretches[1:]] and len(stretches) >= 14


@pytest.mark.parametrize("files, src, want", [
    ({"src/core/a.js": 'import { b } from "@/core/b";\nconst c = require("./c.js");\nconst d = () => import("../ui/D.vue");\n', "src/core/b.js": "", "other/core/b.js": "", "src/core/c.js": "", "src/ui/D.vue": ""},
     "src/core/a.js", {"src/core/b.js", "src/core/c.js", "src/ui/D.vue"}),
    ({"src/A.vue": "<script>\nimport x from './x';\n</script>\n<template><PrimaryButton/><side-bar /></template>\n", "src/x.ts": "", "src/ui/PrimaryButton.vue": "", "src/ui/SideBar.vue": ""},
     "src/A.vue", {"src/x.ts", "src/ui/PrimaryButton.vue", "src/ui/SideBar.vue"}),
    ({"src/lib.rs": "mod store;\nuse crate::store::{disk::Disk, self};\n", "src/store/mod.rs": "", "src/store/disk.rs": ""}, "src/lib.rs", {"src/store/mod.rs", "src/store/disk.rs"}),
    ({"cmd/main.go": 'package main\n\nimport (\n\t"fmt"\n\t"example.org/shop/internal/till"\n)\n', "internal/till/till.go": "", "internal/till/till_test.go": ""}, "cmd/main.go", {"internal/till/till.go"}),
    ({"src/grid.cpp": '#include "grid.h"\n#include <vector>\n#include "util/log.h"\n', "src/grid.h": "", "include/util/log.h": ""}, "src/grid.cpp", {"src/grid.h", "include/util/log.h"}),
    ({"pkg/a.py": "from . import b\nfrom .c import thing\nfrom pkg.d import x\nimport os\n", "pkg/b.py": "", "pkg/c.py": "", "pkg/d.py": "", "pkg/__init__.py": ""}, "pkg/a.py", {"pkg/b.py", "pkg/c.py", "pkg/d.py"}),
])
def test_links_between_files(files: dict[str, str], src: str, want: set[str]) -> None:
    pairs = links.between({p: links.named(p, t) for p, t in files.items()}, files)
    assert want <= {b for a, b in pairs if a == src} | {a for a, b in pairs if b == src} <= want | {"pkg/__init__.py"}


@pytest.fixture
def make(tmp_path: Path):
    made = []

    def new(files: dict[str, str]) -> StudioKernel:
        ws = tmp_path / f"ws{len(made)}"
        for name, text in files.items():
            (ws / name).parent.mkdir(parents=True, exist_ok=True)
            (ws / name).write_text(text)
        made.append(StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:1"), state_dir=tmp_path / f"state{len(made)}"))
        return made[-1]

    yield new
    for k_ in made:
        k_.close()


def jokes() -> str:
    """A long file that holds every word of the project somewhere, never two of a question together."""
    r = random.Random(3)
    lines = [" ".join(r.choices(WORDS, k=9)) for _ in range(6000)]
    for i, w in enumerate("dimension boost sacrifice galaxy price need how many before can cost".split() * 20):
        lines[i * 27] += f" {w}"
    return "export const news = [\n" + "\n".join(f'  {{ id: "a{i}", text: "{t}" }},' for i, t in enumerate(lines)) + "\n];\n"


def test_a_long_file_that_holds_every_word_does_not_win(make) -> None:
    k_ = make({
        "src/news.js": jokes(), "src/sacrifice.js": 'import { boosts } from "./boosts";\nexport const Sacrifice = {\n  get canSacrifice() {\n    return boosts > 4; // dimension boosts\n  }\n};\n',
        "src/boosts.js": "export const boosts = 0;\n", **{f"src/other{i}.js": "export const x = 1;\n" * 9 for i in range(30)},
    })
    q = "How many dimension boosts do I need before I can sacrifice?"
    hits = k_.mem_search_query(q, top_k=99)["hits"]
    assert [h["path"] for h in hits[:2]] == ["src/sacrifice.js", "src/boosts.js"] and "sacrifice" in hits[0]["because"]
    chosen, used, _ = ff.pick(ff.in_order(ff.one_by_one(hits), q), (), 100_000, 10**9)
    assert chosen[0].path == "src/sacrifice.js" and all(w.end for w in chosen if w.path == "src/news.js")
    linked = next(h for h in hits if h["path"] == "src/boosts.js")
    assert "linked with src/sacrifice.js" in linked["because"] or "path" in linked["because"]


def test_words_by_their_stem_and_by_the_parts_of_a_name(make) -> None:
    k_ = make({"a.js": "export function buyGalaxy() {\n}\n", "b.js": "export const x = 1; // how do I do it before that\n", "hot_keys.js": "export const y = 1;\n"})
    first = lambda q: [h["path"] for h in k_.mem_search_query(q)["hits"]][:1]
    assert first("How do I get galaxies?") == ["a.js"] and first("Which key is it?") == ["hot_keys.js"]


def test_of_a_long_file_the_fitting_sections_are_loaded_and_the_model_hears_it(project) -> None:  # noqa: F811
    rows = one_line(85_000)["rows.json"]
    (project.workspace_root / "rows.json").write_text(rows)
    switch(project, "100k")
    (got,) = found(ask(project, "where is the lower valve of the marmalade press?", thread_id=project.new()))
    bricks = [b for b in project.active_bricks if b.get("file") == "rows.json"]
    assert got["parts"]["rows.json"] and "rows.json" in got["files"] and got["tokens"] <= 100_000 and "only the sections" in got["text"]
    assert any("lower valve" in b["content"] for b in bricks) and all(len(b["content"]) < pieces.SECTION + 200 for b in bricks)
    assert re.search(r"rows\.json, only chars:\d+\.\.\d+", everything_sent(project))  # nobody takes a part for the whole
    assert "LOADED IN PART" in everything_sent(project) and got["because"]["rows.json"]
    assert project.undo_event()["ok"] and not [b for b in project.active_bricks if b.get("file") == "rows.json"]


def test_the_sections_are_the_same_for_every_question(make) -> None:
    k_ = make({"long.js": jokes(), **{f"o{i}.md": "nothing here\n" for i in range(9)}})
    places = [{(s["start"], s["end"]) for h in k_.mem_search_query(q)["hits"] for s in h.get("sections") or ()} for q in ("the galaxy price", "copper engine", "sacrifice")]
    text = (k_.workspace_root / "long.js").read_text()
    every = pieces.sections([(p.start, p.end) for p in pieces.cut("long.js", text)])
    assert all(places) and len(set().union(*places)) <= len(every) and mem_search.LONG < len(text) // 4


def test_an_index_of_an_older_version_is_made_anew(tmp_path: Path) -> None:
    import sqlite3
    old = sqlite3.connect(tmp_path / "i.db")
    old.executescript("CREATE TABLE bricks (entity_id TEXT PRIMARY KEY, path TEXT); INSERT INTO bricks VALUES ('file:a', 'a'); CREATE TABLE chunks (chunk_id TEXT);")
    old.close()
    ix = mem_search.StudioMemSearchIndex(tmp_path / "i.db")
    ix.replace_file_brick(entity_id="file:b.py", rel_path="b.py", text="def lantern():\n    pass\n")
    assert [h["path"] for h in ix.search("lantern")["hits"]] == ["b.py"]
    ix.close()


# --- lists that never end without a word ---

def test_a_long_list_comes_as_folders_and_nothing_is_missing(make) -> None:
    files = {f"art/pic{i:03}.svg": "<svg/>" for i in range(260)} | {f"src/core/part{i:02}/f{j}.js": "x" for i in range(9) for j in range(9)} | {"README.md": "x", "src/main.js": "x"}
    box = CodingToolbox(make(files))
    got = box.execute("list_files", {})
    text = got["raw_text"]
    folded = sum(int(n.replace(",", "")) for n in re.findall(r"\(([\d,]+) files\)", text))
    assert folded + len(got["files"]) == len(files) and f"{len(files)} files match" in text and "art/  (260 files)" in text and "src/main.js" in got["files"] and "src/core/" in text
    assert len(box.execute("list_files", {"subdir": "art", "limit": 300})["files"]) == 260 and set(box.execute("list_files", {"subdir": "src"})["files"]) == {f for f in files if f.startswith("src")}


def test_the_text_search_shows_something_of_every_file_and_the_likeliest_first(make) -> None:
    files = {".github/ISSUE.md": "sacrifice\n" * 60, "public/style.css": ".sacrifice {}\n" * 60, "src/core/sacrifice.js": "// about it\n// sacrifice\nexport function sacrifice() {\n}\n", "src/ui/Row.vue": "sacrifice\n" * 3}
    box = CodingToolbox(make(files))
    got = box.execute("grep_code", {"pattern": "sacrifice"})
    lines = got["raw_text"].split("\n")
    assert lines[0].startswith("src/core/sacrifice.js:2") and set(got["files"]) == set(files) and got["match_count"] == 40
    assert "[Cut here: 40 of 125 matching lines in 4 files are shown" in lines[-1] and ".github/ISSUE.md" in lines[-1] and "max_matches" in lines[-1]
    few = box.execute("grep_code", {"pattern": "sacrifice", "max_matches": 1})["raw_text"]
    assert few.startswith("src/core/sacrifice.js:3: export function")  # the place where it begins
    assert "Not shown" not in box.execute("grep_code", {"pattern": "sacrifice", "max_matches": 500})["raw_text"]


@pytest.mark.parametrize("pattern", [r"^x$", r"a(?!b)", r"\bfoo\s+bar", r"end$", r"(?i)FOO", r"[^a]b", r"foo\Z", r"^\s*$"])
def test_the_quick_look_misses_no_line(pattern: str) -> None:
    texts = ["x\na\nb\n", "a\nb", "foo\nbar", "foo bar", "the end\nx", "Foo", "a\n\nb", "foo", "", "ab\nb"]
    rx, quick = re.compile(pattern), found_lines.for_whole_text(pattern)
    for t in texts:
        if any(rx.search(line) for line in t.splitlines()) and quick is not None:
            assert quick.search(t), (pattern, t)


def test_what_git_tracks_in_a_folder_called_build_is_source(make) -> None:
    k_ = make({"build/release.js": "const lanternStep = 1;\n", "build/out/app.js": "lanternStep;\n", "dist/app.js": "lanternStep;\n", "src/a.js": "x\n"})
    ws, box = k_.workspace_root, CodingToolbox(k_)
    seen = lambda: ([f["path"] for f in k_.list_files()], [h["path"] for h in k_.mem_search_query("lantern step", top_k=9)["hits"]], box.execute("list_files", {})["files"], box.execute("grep_code", {"pattern": "lanternStep"})["files"])
    assert not any(f.startswith(("build", "dist")) for files in seen() for f in files)
    git = lambda *a: subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *a], cwd=ws, check=True, capture_output=True)
    git("init", "-q"), git("add", "build/release.js", "src/a.js")
    for files in seen():
        assert "build/release.js" in files and "build/out/app.js" not in files and "dist/app.js" not in files
    git("add", "dist/app.js")
    assert all("dist/app.js" in files for files in seen())  # without a new start

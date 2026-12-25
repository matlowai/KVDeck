"""mem.search: what a question names (a path, Class.part, a definition, a user) stands before what only shares words with it."""
from __future__ import annotations

import pytest

from kvlink.studio import cuts
from test_hidden_from_models import HIDE, k  # noqa: F401  (k is the fixture)

FILES = {
    "app/core.py": "class Engine:\n    def start(self, speed=3):\n        return speed\n\n    def stop(self):\n        return None\n",
    "app/other.py": "class Motor:\n    def start(self):\n        return 'engine start start start engine'\n",
    "app/user.py": "from app.core import Engine\n\ndef run_all():\n    return Engine().start(speed=4)\n",
    "app/talk.py": "# engine start stop speed: which function, which file, start of the engine\n" * 20 + "x = 1\n",
    "app/tool.py": "def make_plan(parts):\n    return parts\n",
    "app/late.py": "import app.tool\n\ndef evening():\n    return app.tool.make_plan([])\n",
    "web/panel.ts": "export function openPanel(id: string) {\n  return id\n}\n",
}


@pytest.fixture
def p(k):
    for name, text in FILES.items():
        f = k.workspace_root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return k


def found(kernel, q: str) -> list[str]:
    return [h["path"] for h in kernel.mem_search_query(q, view=kernel.model_view())["hits"]]


@pytest.mark.parametrize("q, first", [
    ("What does `Engine.start` return?", "app/core.py"),
    ("default speed of Motor.start in the engine file", "app/other.py"),
    ("Which file defines the function `make_plan`?", "app/tool.py"),
    ("what is wrong in app/late.py with the engine start", "app/late.py"),
    ("openPanel", "web/panel.ts"),
])
def test_named_things_come_first(p, q: str, first: str) -> None:
    assert found(p, q)[0] == first


def test_users_come_right_after_the_definition(p) -> None:
    hits = p.mem_search_query("Which functions call `make_plan`?", view=p.model_view())["hits"]
    assert [h["path"] for h in hits[:2]] == ["app/tool.py", "app/late.py"] and "make_plan([])" in hits[1]["snippet"]


def test_plain_words_are_ranked_as_before(p) -> None:
    assert all("named" not in h["rrf_breakdown"] for h in p.mem_search_query("how does the engine start", view=p.model_view())["hits"])


@pytest.mark.parametrize("how", HIDE)
def test_a_hidden_file_is_not_found_by_its_names_and_not_counted(p, how: str) -> None:
    f = p.workspace_root / "src/x.md"
    f.write_text(f.read_text() + "\nuses make_plan and Engine.start\n")
    HIDE[how](p)
    f.write_text(f.read_text() + ("" if how != "tag" else "\nuses make_plan and Engine.start\n"))
    q = "`make_plan` in src/x.md, `Engine.start`"
    before = p.mem_search_query(q, view=p.model_view())["hits"]
    assert before and "src/x.md" not in [h["path"] for h in before]
    f.unlink()
    after = p.mem_search_query(q, view=p.model_view())["hits"]
    assert [(h["path"], h["rrf_breakdown"].get("named")) for h in before] == [(h["path"], h["rrf_breakdown"].get("named")) for h in after]


# --- a name that stands in a file is found, comes first, and its line is shown ---

LATE = "def first():\n    return 1\n\n\ndef launch(url: str) -> int:\n" + "    url = url.strip()\n" * 80 + '    return 0\n\n\nRELEASE_LABEL = "amber-owl-7"\n'
LONG = "a_very_long_name_that_goes_on_and_on_far_beyond_sixty_four_characters_in_all_of_it"


@pytest.fixture
def n(p):
    more = {
        "app/main.py": LATE,
        "ci.yml": "jobs:\n  build:\n    steps: []\n  install-classic:\n    runs-on: x\n",
        "docs/install.md": "# Install\n\nRun the classic install, then the build.\n\nSee `tool.prompt` and demo.py; MARKER too.\n",
        "app/long.py": f"{LONG} = 1\n",
        **{f"app/w{i}.py": f"# nothing {i}\nvalue_{i} = {i}\ncrypto = {i}\n" for i in range(7)},
        "docs/noise.md": "# build install classic tool prompt demo marker release label\n" * 30,
    }
    for name, text in more.items():
        f = p.workspace_root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return p


def hits(kernel, q: str) -> list[dict]:
    return kernel.mem_search_query(q, view=kernel.model_view(), top_k=30)["hits"]


def test_the_line_of_a_name_far_down_in_a_long_piece_is_shown(n) -> None:
    first = hits(n, "RELEASE_LABEL")[0]
    assert first["path"] == "app/main.py"
    assert 'L89: RELEASE_LABEL = "amber-owl-7"' in first["snippet"]
    text = n.tool_registry.dispatch_unified_tool("mem.search", {"query": "RELEASE_LABEL"}, actor="agent")["raw_text"]
    assert 'RELEASE_LABEL = "amber-owl-7"' in text.splitlines()[0]


@pytest.mark.parametrize("q, first", [
    ("install-classic", "ci.yml"),
    ("tool.prompt", "docs/install.md"),
    ("demo.py", "docs/install.md"),
    ("MARKER", "docs/install.md"),
    ("`MARKER`", "docs/install.md"),
    (LONG, "app/long.py"),
    (f"where is {LONG} set", "app/long.py"),
])
def test_a_name_of_any_shape_comes_first(n, q: str, first: str) -> None:
    hit = hits(n, q)[0]
    assert hit["path"] == first and q.strip("`").split()[-1 if " " not in q else 2] in hit["snippet"]


def test_a_name_alone_is_found_in_however_many_files_hold_it(n) -> None:
    assert {h["path"] for h in hits(n, "crypto")[:7]} == {f"app/w{i}.py" for i in range(7)}


@pytest.mark.parametrize("how", HIDE)
def test_a_name_in_a_hidden_file_does_not_show(n, how: str) -> None:
    f = n.workspace_root / "src/x.md"
    f.write_text(f.read_text() + "\nHIDDEN-ONLY-NAME\n")
    HIDE[how](n)
    if how == "tag":
        f.write_text(f.read_text() + "\nHIDDEN-ONLY-NAME\n")
    res = n.mem_search_query("HIDDEN-ONLY-NAME", view=n.model_view())
    assert all("HIDDEN" not in h["snippet"] and h["path"] != "src/x.md" for h in res["hits"]) and "note" not in res


def test_a_search_that_could_not_read_a_file_says_so(n, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "note" not in n.mem_search_query("crypto", view=n.model_view())
    real = n.as_model_reads

    def unclear(rel, text, *a, **kw):
        if rel == "app/long.py":
            raise cuts.CutUnclear(rel, "in doubt")
        return real(rel, text, *a, **kw)

    monkeypatch.setattr(n, "as_model_reads", unclear)
    (n.workspace_root / "app/long.py").write_text(f"{LONG} = 22\n")
    for _ in range(2):  # also the next search, which does not read the file again
        res = n.mem_search_query(LONG, view=n.model_view())
        assert "grep_code" in res["note"] and res["note"].count(".") == 1 and not any(c.isdigit() for c in res["note"])
    assert "grep_code" in n.tool_registry.dispatch_unified_tool("mem.search", {"query": LONG}, actor="agent")["raw_text"]


def test_a_search_that_gives_up_while_files_change_says_so(n, monkeypatch: pytest.MonkeyPatch) -> None:
    count = iter(range(100))
    monkeypatch.setattr(n, "texts_so_far", lambda: (next(count), 0))
    res = n.mem_search_query("crypto", view=n.model_view())
    assert res["hits"] == [] and "grep_code" in res["note"]

"""A link in the graph tells the truth: what a rule read from a text goes with the text, what a person made stays, and a name
that could mean somebody else links nobody."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.graph import StudioGraph
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

ROOT = Path(__file__).resolve().parents[1]


class Project:
    def __init__(self, root: Path, state: Optional[Path] = None) -> None:
        self.root, self.graph = root, StudioGraph(root, state_dir=state)

    def save(self, rel: str, text: str) -> str:
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.root / rel).write_text(text, encoding="utf-8")
        return self.graph.ensure_file_entity(rel, text)["id"]

    def scene(self, *names: str, rel: str = "scenes/one.md", more: str = "") -> str:
        return self.save(rel, f"---\ncharacters: [{', '.join(names)}]\n{more}---\n\n# One\nRain.\n")

    def links(self, rel: str = "appears_in") -> set[tuple[str, str]]:
        path = {i: e.uri.removeprefix("file://") for i, e in self.graph.entities.items()}
        return {(path[e.from_id], path[e.to_id]) for e in self.graph.edges if e.rel == rel}

    def who(self, rel: str = "scenes/one.md") -> set[str]:
        return {a for a, b in self.links() if b == rel}

    def again(self) -> None:
        self.graph = StudioGraph(self.root)


@pytest.fixture
def p(tmp_path: Path) -> Project:
    return Project(tmp_path)


def test_a_name_taken_out_of_a_scene_takes_its_link_along(p: Project) -> None:
    p.save("characters/ada.md", "# Ada\n")
    p.save("characters/bo.md", "# Bo\n")
    p.scene("Ada", "Bo")
    assert p.who() == {"characters/ada.md", "characters/bo.md"}
    p.again()
    p.scene("Bo")
    assert p.who() == {"characters/bo.md"}


def test_a_head_taken_out_leaves_nothing_behind(p: Project) -> None:
    p.save("characters/ada.md", "# Ada\n")
    eid = p.scene("Ada", more="pov: Ada\nchapter: 3\nlocation: Pier\n")
    p.save("scenes/one.md", "# One\nRain.\n")
    assert p.who() == set()
    assert not {"pov", "characters", "chapter", "location"} & set(p.graph.entities[eid].meta)


@pytest.mark.parametrize("rel", ["depends_on", "imports", "appears_in"])
def test_what_a_person_linked_stays(p: Project, rel: str) -> None:
    code = rel == "imports"
    a, b = (p.save(f"src/{n}.py", "x = 1\n") if code else p.save(f"lore/{n}.md", f"# {n}\n") for n in ("aa", "bb"))
    text = "import json\n" if code else "# S\nRain.\n"
    s = p.save("src/s.py" if code else "scenes/s.md", text)
    ends = (a, s) if rel == "appears_in" else (s, a)
    p.graph.add_edge(*ends, rel)
    before = p.links(rel)
    p.again()
    p.save("src/s.py" if code else "scenes/s.md", text + "more\n" if not code else text + "y = 2\n")
    assert len(before) == 1 and p.links(rel) == before
    assert p.graph.remove_edge(*ends, rel) == 1 and p.links(rel) == set()


def test_a_person_can_take_over_a_link_that_a_rule_made(p: Project) -> None:
    ada = p.save("characters/ada.md", "# Ada\n")
    s = p.scene("Ada")
    p.graph.add_edge(ada, s, "appears_in")
    p.again()
    p.scene()
    assert p.who() == {"characters/ada.md"}
    assert len(p.graph.edges) == 1


def test_imports_and_depends_on_go_as_before(p: Project) -> None:
    p.save("src/m.py", "x = 1\n")
    p.save("src/n.py", "import m\n")
    p.save("a.md", "# A\n")
    p.save("b.md", "---\ndepends_on: [a]\n---\n# B\n")
    assert p.links("imports") == {("src/n.py", "src/m.py")} and p.links("depends_on") == {("b.md", "a.md")}
    p.save("src/n.py", "y = 1\n")
    p.save("b.md", "# B\n")
    assert p.links("imports") == set() and p.links("depends_on") == set()


@pytest.mark.parametrize(
    "sheets, name, meant",
    [
        ({"elena": "# Elena Vance"}, "Elena Marsh", None),
        ({"elena": "# Elena Vance"}, "Elena Vance", "elena"),
        ({"elena": "# Elena Vance"}, "Elena", "elena"),
        ({"elena": "# Elena Vance, cartographer"}, "Elena Vance", "elena"),
        ({"elena": "# Elena: the cartographer"}, "Elena Vance", "elena"),
        ({"elena": "# Character: Elena Vance"}, "Elena Vance", "elena"),
        ({"elena": "Cartographer."}, "Elena Vance", "elena"),
        ({"elena": "Cartographer.", "elena_marsh": "Pilot."}, "Elena Vance", None),
        ({"elena": "Cartographer.", "elena_marsh": "Pilot."}, "Elena Marsh", "elena_marsh"),
        ({"elena": "Cartographer.", "elena_marsh": "Pilot."}, "elena", "elena"),
        ({"elena_marsh": "Pilot.", "elena_vance": "Cartographer."}, "Elena", None),
        ({"captain_hale": "# Captain Hale"}, "Captain Reyes", None),
        ({"e1": "# Elena Vance", "e2": "# Elena Marsh"}, "Elena Marsh", "e2"),
        ({"elena": "# Elena Vance"}, "Nobody", None),
        ({"zoe\u0308": "Pilot."}, "Zo\u00eb", "zoe\u0308"),  # a file name from a Mac
    ],
)
def test_whom_a_name_means(p: Project, sheets: dict[str, str], name: str, meant: str | None) -> None:
    for stem, text in sheets.items():
        p.save(f"characters/{stem}.md", text + "\n")
    p.scene(name)
    assert p.who() == ({f"characters/{meant}.md"} if meant else set())


def test_two_sheets_with_one_name_link_nobody_and_one_renamed_outside_counts_once(p: Project) -> None:
    p.save("characters/elena.md", "# Elena Vance\n")
    p.save("lore/elena.md", "# Elena Vance\n")
    p.scene("Elena Vance")
    assert p.who() == set()
    (p.root / "lore/elena.md").unlink()
    p.scene("Elena Vance")
    assert p.who() == {"characters/elena.md"}


def test_a_new_sheet_makes_an_old_guess_go(p: Project) -> None:
    p.save("characters/elena.md", "Cartographer.\n")
    p.scene("Elena Marsh")
    assert p.who() == {"characters/elena.md"}
    p.save("characters/elena_marsh.md", "# Elena Marsh\n")
    assert p.who() == {"characters/elena_marsh.md"}  # the scene itself was not saved again


def old_file(p: Project, *without: str) -> None:
    """The graph file as it was written before links knew who made them."""
    data = json.loads(p.graph.graph_path.read_text(encoding="utf-8"))
    for e in data["edges"]:
        e.pop("made_by", None)
    p.graph.graph_path.write_text(json.dumps(data), encoding="utf-8")
    p.again()


def test_links_from_before(p: Project) -> None:
    ada = p.save("characters/ada.md", "# Ada\n")
    elena = p.save("characters/elena.md", "# Elena Vance\n")
    one, two = p.scene("Ada"), p.scene("Elena Marsh", rel="scenes/two.md")
    pier = p.save("notes/pier.md", "# Pier\n")
    p.graph.add_edge(elena, two, "appears_in")  # as the first word linked them
    p.graph.add_edge(pier, two, "appears_in")  # no rule ever made a link from this folder
    p.graph.add_edge(one, two, "contains", order=4)
    old_file(p)
    before = p.links()
    p.scene("Ada")  # another file is saved: nothing is lost
    assert p.links() == before
    p.scene("Elena Marsh", rel="scenes/two.md")
    assert p.links() == before - {("characters/elena.md", "scenes/two.md")}
    assert [e.order for e in p.graph.edges if e.rel == "contains"] == [4]
    assert {(e.from_id, e.to_id): e.made_by for e in p.graph.edges} == {(ada, one): "rule", (pier, two): "", (one, two): ""}


def test_an_agent_does_not_hear_of_a_hidden_sheet(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    p = Project(ws, tmp_path / "state")
    p.save("characters/ada.md", "# Ada\n")
    p.save("characters/bo.md", "---\ntags: [secret]\n---\n# Bo Finch\n")
    p.scene("Ada", "Bo Finch")
    k = StudioKernel(
        ws, adapter=OpenAIFallbackAdapter(), guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl"), state_dir=tmp_path / "state"
    )
    try:
        assert len(k.graph.edges) == 2
        seen = k.get_visible_graph(actor="agent")
        assert [(e["rel"], e["made_by"]) for e in seen["edges"]] == [("appears_in", "rule")] and "bo" not in json.dumps(seen["edges"])
    finally:
        k.close()


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_strip_in_chronicler_does_not_guess_by_the_first_word() -> None:
    source = (ROOT / "studio/skins/chronicler/skin.js").read_text(encoding="utf-8")
    start = source.index("  function findMatchingLoreDocsForScene(")
    function = source[start : source.index("\n  }\n", start) + 5]
    program = (
        "const manuscriptDocs = [{path: 'characters/elena.md', name: 'elena.md', title: 'Elena Vance', folder: 'characters'}];\n"
        "const findEntityForPath = () => ({ id: 's' });\n" + function + "\n"
        "const st = (edges) => ({ edges, entities: { e: { uri: 'file://characters/elena.md', title: 'elena.md' } } });\n"
        "const who = (name, edges = []) => findMatchingLoreDocsForScene('s.md', { characters: [name] }, st(edges)).map((m) => m.path);\n"
        "console.log(JSON.stringify([who('Elena Marsh'), who('Elena Vance'), who('Elena'), who('E. V.', [{ from: 'e', to: 's', rel: 'appears_in' }])]));"
    )
    out = subprocess.run(["node", "-e", program], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [[], ["characters/elena.md"], ["characters/elena.md"], ["characters/elena.md"]]

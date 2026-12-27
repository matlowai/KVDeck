"""What stands in the front row of the sidebar, and what a page says that nothing is connected to. CPU only."""
from __future__ import annotations

from pathlib import Path

from test_page_first_round import needs_node, node

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["nav-desk", "nav-memory", "nav-compare", "nav-mission-control"]


@needs_node
def test_only_what_a_conversation_needs_stands_in_front() -> None:
    """In "Engineering" everything as before. In "Knowledge" the rest is in "More", but what waits for the person stays in sight."""
    got = node(r"""
      import fs from "node:fs";
      const { placeTools } = await import("./studio_v2/modules/layout_modes.js");
      class El {
        constructor(id) { this.id = id; this.kids = []; this.up = null; this.hidden = true; this.classList = { contains: (c) => c === "is-hidden" && this.hidden }; }
        leave() { if (this.up) this.up.kids.splice(this.up.kids.indexOf(this), 1); }
        append(k) { k.leave(); k.up = this; this.kids.push(k); }
        beside(k, more) { k.leave(); k.up = this.up; this.up.kids.splice(this.up.kids.indexOf(this) + more, 0, k); }
        before(k) { this.beside(k, 0); } after(k) { this.beside(k, 1); }
      }
      const html = fs.readFileSync("./studio_v2/index.html", "utf8"), all = {}, nav = new El("nav");
      for (const n of ["nav-desk", "nav-memory", "nav-compare", "nav-mission-control", "pages-in-more"]) { if (!html.includes(`id="${n}"`)) throw new Error(n); nav.append(all[n] = new El(n)); }
      for (const n of ["desk-badge", "mission-control-inbox-badge"]) all[n] = new El(n);
      const doc = { getElementById: (n) => all[n], createComment: (n) => new El("#" + n) };
      const seen = (mode) => { placeTools(mode, doc); return [nav.kids.map((k) => k.id).filter((n) => n.startsWith("nav-")), all["pages-in-more"].kids.map((k) => k.id)]; };
      const out = [seen("engineering"), seen("knowledge"), seen("knowledge")];
      all["desk-badge"].hidden = false; out.push(seen("knowledge"));
      all["desk-badge"].hidden = true; all["mission-control-inbox-badge"].hidden = false; out.push(seen("knowledge"), seen("engineering"));
      console.log(JSON.stringify(out));""")
    assert got == [
        [PAGES, []], [[], PAGES], [[], PAGES],
        [["nav-desk"], PAGES[1:]], [["nav-mission-control"], PAGES[:3]], [PAGES, []],
    ]


@needs_node
def test_mission_control_without_a_source_says_so_and_shows_nothing_else() -> None:
    from kvlink.studio.mission_control_plugin import build_default_mission_control_registry
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        shot = build_default_mission_control_registry(td).snapshot()
    got = node(f"""
      const s = {json.dumps(shot)};
      const m = await import("./studio_v2/modules/cockpit_console.js"), c = await import("./studio_v2/modules/cockpit_context.js");
      const busy = {{ ...s, provider: {{ ...s.provider, status: "live" }} }}, waits = {{ ...s, waiting_human: [{{ decision_id: "d", resolved: false }}] }};
      const told = {{ focus: {{ mode: "ship_focus", p0_ram_shield: true }}, residents: {{}} }};
      console.log(JSON.stringify([m.nothingConnected(s), m.nothingConnected(busy), m.nothingConnected(waits), m.emptyPage(s), m.fleet(s), c.dispatchContext(told)]));""")
    assert got[:3] == [True, False, False]
    assert "Nothing is connected here" in got[3] and "Work list in .lab_ops" in got[3]
    for word in ("autonomous", "HITL", "Eager LLM", "P0 RAM", "Focus mode", "GPU residents"):
        assert word not in got[3] + got[4], word
    assert "Ship focus" in got[5] and "P0 RAM shield <b>On" in got[5]  # what a source does report is shown as before


def test_no_words_of_one_lab_in_the_page_or_the_server() -> None:
    for folder in ("studio_v2", "kvlink/studio"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".js", ".html", ".py"):
                text = path.read_text(encoding="utf-8")
                assert not [w for w in ("autonomous-lab-ops", "HITL bus", "lab-ops export-studio", "Space heater") if w in text], path

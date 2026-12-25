"""Every function of the page can be reached in "Knowledge" and in "Engineering". A layout only decides what is seen at once."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "studio_v2"
# Hidden as a button in "Knowledge", and there instead: the entry of the menu ⋯ of the talk.
IN_THE_MENU = {"#btn-chat-overview": "overview", "#btn-chat-toggle-split": "split"}


def test_what_the_styles_hide_in_a_layout_stands_in_a_menu() -> None:
    hidden = set()
    for sheet in (V2 / "styles").glob("*.css"):
        for selectors, rules in re.findall(r"([^{}]*\[data-layout[^{}]*)\{([^}]*)\}", sheet.read_text()):
            if re.search(r"display:\s*none|visibility:\s*hidden", rules):
                hidden |= {s.split("]")[-1].strip() for s in re.sub(r"/\*.*?\*/", "", selectors, flags=re.S).split(",")}
    assert hidden == set(IN_THE_MENU)
    menu = (V2 / "modules/thread_menu.js").read_text()
    for entry in IN_THE_MENU.values():
        assert f'id: "{entry}"' in menu and f'actionId === "{entry}"' in menu


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_tools_move_and_none_is_lost() -> None:
    out = subprocess.run(["node", "--input-type=module", "-e", r"""
      import fs from "node:fs";
      const { placeTools } = await import("./studio_v2/modules/layout_modes.js");
      class El {
        constructor(id) { this.id = id; this.kids = []; this.up = null; }
        leave() { if (this.up) this.up.kids.splice(this.up.kids.indexOf(this), 1); }
        append(k) { k.leave(); k.up = this; this.kids.push(k); }
        beside(k, more) { k.leave(); k.up = this.up; this.up.kids.splice(this.up.kids.indexOf(this) + more, 0, k); }
        before(k) { this.beside(k, 0); }
        after(k) { this.beside(k, 1); }
      }
      const html = fs.readFileSync("./studio_v2/index.html", "utf8"), all = {}, page = new El("page");
      const names = ["rail-quick-links", "links-in-more", "tools-in-plus", "composer-hairline-strip"];
      for (const n of names) { if (!html.includes(`id="${n}"`)) throw new Error(n); page.append(all[n] = new El(n)); }
      const doc = { getElementById: (n) => all[n], createComment: (n) => new El("#" + n) };
      const seen = (mode) => { placeTools(mode, doc); return { page: page.kids.map((k) => k.id).filter((n) => n[0] !== "#"), plus: all["tools-in-plus"].kids.map((k) => k.id), more: all["links-in-more"].kids.map((k) => k.id) }; };
      console.log(JSON.stringify(["knowledge", "knowledge", "engineering", "engineering", "knowledge"].map(seen)));"""],
        capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr[-1500:]
    knowledge = {"page": ["links-in-more", "tools-in-plus"], "plus": ["composer-hairline-strip"], "more": ["rail-quick-links"]}
    engineering = {"page": ["rail-quick-links", "links-in-more", "tools-in-plus", "composer-hairline-strip"], "plus": [], "more": []}
    assert json.loads(out.stdout) == [knowledge, knowledge, engineering, engineering, knowledge]


def test_by_the_keyboard_too() -> None:
    palette, page = (V2 / "modules/command_palette.js").read_text(), (V2 / "index.html").read_text()
    for button in re.findall(r'id="(btn-(?:hairline|rail)-[\w-]+)"', page):
        assert f'"{button}"' in palette or button == "btn-rail-plugins", button  # Plugins is the page "Tools", which has its own line

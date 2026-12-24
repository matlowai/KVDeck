"""The page on a phone: one rule for what a phone is, and tool rows that fold into a sheet and come back unharmed."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RULE = "(max-width: 768px), (max-height: 480px) and (pointer: coarse)"
PAGES = [p for folder in ("studio_v2", "studio/skins", "tools/spatial_lens") for p in (ROOT / folder).rglob("*")
         if p.suffix in (".css", ".js", ".html") and "vendor" not in p.parts]

PROGRAM = r"""
const { foldBar } = await import(process.env.MODULE);
// Just enough of a page: nodes with a parent, moved the way a browser moves them.
class Node {
  constructor(name) { Object.assign(this, { name, kids: [], parent: null, dataset: {}, on: {}, isOpen: false }); }
  setAttribute() {}
  addEventListener(what, run) { this.on[what] = run; }
  remove() { if (this.parent) this.parent.kids.splice(this.parent.kids.indexOf(this), 1); this.parent = null; }
  append(...more) { for (const n of more) { n.remove(); n.parent = this; this.kids.push(n); } }
  replaceWith(n) { n.remove(); this.parent.kids[this.parent.kids.indexOf(this)] = n; n.parent = this.parent; this.parent = null; }
  querySelectorAll() { return this.kids.flatMap((k) => [...("fold" in k.dataset ? [k] : []), ...k.querySelectorAll()]); }
  closest(what) { return this.name === what ? this : this.parent?.closest(what) ?? null; }
  showModal() { this.isOpen = true; }
  close() { this.isOpen = false; }
  focus() {}
}
const doc = { createElement: (n) => new Node(n), createComment: () => new Node("#comment") };
const bar = new Node("bar"), left = new Node("left");
bar.dataset.foldBar = "Scene tools";
bar.append(left);
for (const n of ["binder", "mode*", "title", "split*", "save"]) {
  const b = new Node("button");
  b.id = n;
  if (n.endsWith("*")) b.dataset.fold = "";
  left.append(b);
}
const ids = (n) => n.kids.map((k) => k.id ?? k.name), seen = [];
const look = (f) => seen.push({ row: ids(left).filter((x) => x !== "#comment"), sheet: ids(f.body), bar: ids(bar) });
const f = foldBar(bar, true, doc);
look(f);
foldBar(bar, true, doc);
look(f);
f.button.on.click();
const opened = f.sheet.isOpen;
f.sheet.on.click({ target: f.body.kids[1] });
const after = f.sheet.isOpen;
f.button.on.click();
f.sheet.on.click({ target: f.sheet });
const beside = f.sheet.isOpen;
f.button.on.click();
foldBar(bar, false, doc);
look(f);
console.log(JSON.stringify({ seen, opened, after, beside, end: f.sheet.isOpen, order: ids(left) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_tools_go_into_the_sheet_and_back() -> None:
    got = subprocess.run([shutil.which("node"), "--input-type=module", "-e", PROGRAM], capture_output=True, text=True, timeout=30,
                         env={"PATH": "/usr/bin:/bin", "MODULE": (ROOT / "studio_v2/modules/phone.js").as_uri()})
    assert got.returncode == 0, got.stderr
    r = json.loads(got.stdout)
    folded = {"row": ["binder", "title", "save"], "sheet": ["mode*", "split*"], "bar": ["left", "button", "dialog"]}
    assert r["seen"][0] == folded and r["seen"][1] == folded  # a second call changes nothing
    assert r["opened"] and not r["after"] and not r["beside"] and not r["end"]
    assert r["order"] == ["binder", "mode*", "title", "split*", "save"] and r["seen"][2]["bar"] == ["left"]


def test_one_rule_says_what_a_phone_is() -> None:
    """A page that is a phone for the script and not for the styles would hide what the script never shows."""
    assert f'"{RULE}"' in (ROOT / "studio_v2/modules/phone.js").read_text()
    for page in PAGES:
        text = page.read_text(errors="replace")
        assert "innerWidth <= 768" not in text, page
        for found in re.findall(r"\(max-width: ?768px\), ?\(max-height[^{\"]*?coarse\)", text):
            assert found == RULE, (page, found)


def test_the_page_is_ready_for_a_phone() -> None:
    assert "interactive-widget=resizes-content" in (ROOT / "studio_v2/index.html").read_text()  # the keyboard makes the page smaller
    styles = re.findall(r'@import url\("([^"]+)"', (ROOT / "studio_v2/styles.css").read_text())
    assert styles[-1] == "./styles/phone.css"  # last, so it wins
    assert "startPhone();" in (ROOT / "studio_v2/app.js").read_text()


def test_saving_is_never_folded_away() -> None:
    for skin in ("chronicler", "code_ide"):
        for button in re.findall(r'<button[^>]*id="[^"]*(?:save|toggle-binder)[^"]*"[^>]*>', (ROOT / f"studio/skins/{skin}/skin.js").read_text()):
            assert "data-fold" not in button, button

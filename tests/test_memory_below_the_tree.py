"""The list of what the model has in its memory, and the pane beside the talk without an editor and a terminal of its own. CPU only."""
from __future__ import annotations

import re
from pathlib import Path

from test_file_tree import node

V2 = Path(__file__).resolve().parents[1] / "studio_v2"


def test_the_list_says_file_size_and_room() -> None:
    got = node("""
      const { memoryRows, memoryHtml } = await import("./studio_v2/modules/memory_list.js");
      const rows = memoryRows([
        { id: "map", tier: "T0", file: null, tokens: 768, pinned: true, evictable: false, title: "game Map (T0 Anchor)" },
        { id: "a", tier: "T1", file: "src/a.js", tokens: 12608, pinned: true, evictable: true }, { id: "b", tier: "T2", file: "src/<b>.js", tokens: 60, kind: "subdoc", evictable: true }]);
      out.rows = rows.map((r) => [r.name, r.tokens, r.stays, r.part]); out.html = memoryHtml(rows, 1048576); out.none = memoryHtml([], 0);""")
    assert got["rows"] == [["a.js", 12608, True, ""], ["Map of the project", 768, True, ""], ["<b>.js", 60, False, "a part"]]
    assert "13,436 of 1,048,576 tokens" in got["html"] and "13.4k of 1049k" in got["html"] and "<b>.js" not in got["html"] and got["html"].count("data-memory-out") == 2  # the map stays
    assert 'data-memory-keep="a" aria-pressed="true"' in got["html"] and "Nothing yet" in got["none"] and " of " not in got["none"].split("</summary>")[0]


def test_the_pane_beside_the_talk_calls_only_what_there_is() -> None:
    """Split and Ctrl+Shift+M with no tab open show the changes."""
    got = node("""
      globalThis.document = { getElementById: () => null, body: { classList: { add() {}, remove() {} } } };
      const { createRightSplitStageController } = await import("./studio_v2/modules/right_split_stage.js"); let n = 0;
      const pane = createRightSplitStageController({ state: {}, onReview: () => { n += 1; } }); pane.togglePane(); pane.toggleMaximize(); out.n = n; out.api = Object.keys(pane);""")
    assert got["n"] == 2 and "openFileTab" not in got["api"]
    app = (V2 / "app.js").read_text(encoding="utf-8")
    assert not set(re.findall(r"rightSplit\??\.(\w+)", app)) - set(got["api"])

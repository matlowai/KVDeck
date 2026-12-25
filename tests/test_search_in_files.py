"""The person's search in all files, and Ctrl+P. CPU only."""
from __future__ import annotations

import socket
import subprocess
import threading
import time
import urllib.parse

from kvlink.studio import text_search
from test_cut_from_editor import web  # noqa: F401
from test_file_tree import get, node

FILES = {
    "src/a.js": b"const fooBar = 1;\r\n  foobar(fooBar);\r\n", "src/b.vue": "<p>\U0001f600 foobar</p>\n".encode(), "notes.sfd": b"foobar\n", "pic.png": b"\0foobar",
    "node_modules/x.js": b"foobar\n", "long.js": b"x" * 5000 + b"foobar" + b"y" * 5000 + b"\n",
}


def put(web):  # noqa: F811
    root = web.k.workspace_root
    for name, raw in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(raw)


def ask(web, human: bool = True, **what):  # noqa: F811
    code, got = get(web, "/api/studio/files/search?" + urllib.parse.urlencode({"in": "src, *.sfd, long.js", **what}), human)
    return code, {f["path"]: f["hits"] for f in got.get("files", [])}, got


def test_what_is_found_and_where(web) -> None:  # noqa: F811
    put(web)
    code, found, got = ask(web, q="foobar")
    assert code == 200 and set(found) == {"src/a.js", "src/b.vue", "notes.sfd", "long.js"} and got["more"] is False
    assert found["src/a.js"] == [[1, 7, 6, "const fooBar = 1;", 6], [2, 3, 6, "foobar(fooBar);", 0], [2, 10, 6, "foobar(fooBar);", 7]]
    assert found["src/b.vue"][0][:3] == [1, 7, 6]  # the smiley counts two, as in the page
    line, column, length, piece, at = found["long.js"][0]
    assert (line, column, length, piece[at:at + 6], len(piece)) == (1, 5001, 6, "foobar", 200)
    assert len(ask(web, q="foobar", case=1)[1]["src/a.js"]) == 1 and ask(web, q="foo", word=1)[1] == {}
    assert list(ask(web, q=r"^const \w+", regex=1)[1]) == ["src/a.js"] and "src/a.js" not in ask(web, q="foobar", **{"in": "!*.js"})[1]
    assert ask(web, q="(", regex=1)[0] == 400 and ask(web, q="")[1] == {} and ask(web, human=False, q="foobar")[0] == 403


def test_folders_and_patterns() -> None:
    c = text_search.chosen
    assert c("src/ui/a.vue", "") and c("src/ui/a.vue", "ui") and c("src/ui/a.vue", "src/ui") and c("src/ui/a.vue", "src/**/*.vue") and c("src/a.vue", "src/**/*.vue")
    assert not c("src/ui/a.vue", "*.js") and not c("src/ui/a.vue", "*.vue, !ui") and not c("srcs/a.vue", "src") and c("a.js", "!ui")


def test_nobody_waits_any_more(web) -> None:  # noqa: F811
    """A pattern that never ends stops with the page that asked, and KVDeck answers meanwhile."""
    put(web)
    (web.k.workspace_root / "src/slow.js").write_text("a" * 60 + "!\n")
    here, there = socket.socketpair()
    said = []
    t = threading.Thread(target=lambda: said.append(text_search.search(web.k, web.k.resolve_view(None, actor="human"), query="(a+)+$", regex=True, waits_at=here)))
    t.start()
    time.sleep(1)
    assert t.is_alive() and get(web, "/api/studio/files")[0] == 200
    there.close()
    t.join(5)
    assert not t.is_alive() and said == [None]
    assert "text_search.py" not in subprocess.run(["pgrep", "-af", str(web.k.workspace_root)], capture_output=True, text=True).stdout


def test_more_places_than_a_page_can_hold(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("e" * 50)
    got = text_search.look(str(tmp_path), ["a.txt"], "e", False, False, False, most=20)
    assert got["more"] and len(got["files"][0]["hits"]) == 20


def test_a_file_by_some_letters() -> None:
    out = node("""
      const { findFiles, splitQuery } = await import("./studio_v2/modules/quick_open.js");
      const paths = ["src/core/game.js", "src/core/new-game.js", "src/game.js", "src/modals/CloudSaveConflictModal.vue", "src/modals/Cosmetic.vue", "game/readme.md"];
      out.game = findFiles(paths, ["game"]).slice(0, 3); out.humps = findFiles(paths, ["cscm"])[0]; out.two = findFiles(paths, ["core", "game"]); out.none = findFiles(paths, ["xyz"]);
      out.lately = findFiles(paths, [], ["src/game.js", "gone.js"]).slice(0, 2); out.split = [splitQuery("Game.js:42"), splitQuery("a b:3:7"), splitQuery("a:")];
      const many = Array.from({ length: 5000 }, (_, i) => `packages/part${i % 60}/src/components/SomeLongComponentName${i}.vue`); const t = performance.now(); findFiles(many, ["slcn49"]); out.ms = performance.now() - t;""")
    assert out["game"] == ["src/game.js", "src/core/game.js", "src/core/new-game.js"] and out["humps"].endswith("ConflictModal.vue")
    assert out["two"] == ["src/core/game.js", "src/core/new-game.js"] and out["none"] == [] and out["lately"] == ["src/game.js", "src/core/game.js"]
    assert out["split"] == [{"words": ["game.js"], "line": 42, "column": 1}, {"words": ["a", "b"], "line": 3, "column": 7}, {"words": ["a"], "line": 0, "column": 1}]
    assert out["ms"] < 1000


def test_the_pane_for_the_search() -> None:
    out = node("""
      const { createSearchPane } = await import("./studio_v2/modules/search_pane.js"); const opened = [];
      answer = { files: [{ path: "src/<a>.js", hits: [[3, 5, 3, "a <b> foo", 6], [9, 1, 3, "foo", 0]] }, { path: "b.js", hits: [[1, 1, 3, "foo", 0]] }], more: false };
      const pane = createSearchPane({ onOpen: (p, how) => opened.push([p, how]) }); pane.wire(); el("search-query").value = "foo"; await pane.run(); const l = el("search-list");
      out.said = el("search-said").textContent; out.html = l.html; const press = (key) => l.on.keydown({ key, preventDefault() {} });
      press("ArrowDown"); press(" "); press("ArrowLeft"); press("ArrowLeft"); out.shut = (l.html.match(/role="treeitem"/g) || []).length; press("End"); press("Enter"); out.opened = opened;""")
    assert out["said"] == "3 places in 2 files" and "a &lt;b&gt; <mark>foo</mark>" in out["html"] and "src/<a>" not in out["html"] and out["shut"] == 3
    assert out["opened"] == [["src/<a>.js", {"line": 3, "column": 5, "length": 3, "stay": True}], ["b.js", {"line": 1, "column": 1, "length": 3, "stay": False}]]

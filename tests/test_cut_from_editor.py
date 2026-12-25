"""A passage that is marked in an editor and cut: the marked passage goes and nothing else, or the answer says why not.

An editor in a browser shows the file, a loaded brick has gaps where something was cut out. Their places differ after the
first cut, with line ends of Windows, and behind characters that a browser counts as two. CPU only.
"""
from __future__ import annotations

import itertools
import json
import random
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio import adapters
from kvlink.studio.kernel import _compute_line_page_spans, _content_hash
from kvlink.studio.line_ends import from_editor, plain
from kvlink.studio.server import create_server

from test_brick_fronts import FrontAdapter

ROOT = Path(__file__).resolve().parents[1]
WORDS = ("KEY-ONE-1234567", "KEY-TWO-7654", "KEY-THREE-99")


def text_with(ends: str, emoji: bool) -> str:
    lines = [f"line {i} {'😀 ' if emoji and i % 3 == 0 else ''}of the text" for i in range(60)]
    for i, w in zip((5, 25, 45), WORDS):
        lines[i] = f"the {w} is secret"
    return ends.join(lines) + ends


def marker(n: int) -> str:
    return f"\n[... EXCISED {n} chars from KV ...]\n"


@pytest.fixture()
def web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    (tmp_path / "ws").mkdir()
    srv = create_server(port=0, workspace=tmp_path / "ws", state_dir=tmp_path / "state", adapter_override=FrontAdapter(), catalog_path=tmp_path / "c.db")
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(body: dict, person: bool = True) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{call.url}/api/studio/kv/excise", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **({"X-Studio-Human-Token": call.token} if person else {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    call.url, call.token = f"http://127.0.0.1:{srv.server_address[1]}", srv.kernel.guardrails.human_token
    call.k = srv.kernel
    yield call
    srv.shutdown()
    srv.server_close()


def load(web, text: str, name: str = "a.md") -> dict:
    (web.k.workspace_root / name).write_bytes(text.encode())
    return web.k.mount_file(name)["brick"]


def loaded(web, kind: str = "file") -> str:
    return next(b["content"] for b in web.k.active_bricks if b.get("file") == "a.md" and b["kind"] == kind)


def units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def marked(shown: str, word: str, nth: int = 0, unit: str | None = "utf16") -> dict:
    """What the page sends when this word is marked in an editor that shows this text. Without a unit: characters."""
    shown = plain(shown)
    at = [m.start() for m in re.finditer(f"(?={re.escape(word)})", shown)][nth]
    count = units if unit else len
    return {
        "path": "a.md", "start_char": count(shown[:at]), "end_char": count(shown[: at + len(word)]), "text": word,
        **({"unit": unit} if unit else {}),
    }


def button(web, word: str) -> dict:
    """What the button for a page of a brick sends."""
    b = next(b for b in web.k.active_bricks if b.get("file") == "a.md")
    page = next(p for p in _compute_line_page_spans(b["content"], 0, 12) if word in b["content"][p["char_start"] : p["char_end"]])
    return {"brick_id": b["id"], "start_char": page["char_start"], "end_char": page["char_end"], "expected_revision": b["rev"], "seen_hash": page["text_hash"]}


@pytest.mark.parametrize("unit", ["utf16", None])
@pytest.mark.parametrize("emoji", [False, True])
@pytest.mark.parametrize("ends", ["\n", "\r\n"])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_three_cuts_in_any_order(web, order, ends: str, emoji: bool, unit: str | None) -> None:
    text = text_with(ends, emoji)
    load(web, text)
    want = text
    for i in order:
        status, res = web(marked(text, WORDS[i], unit=unit))
        want = want.replace(WORDS[i], marker(len(WORDS[i])))
        assert status == 200 and res["ok"] and loaded(web) == want


@pytest.mark.parametrize("ends", ["\n", "\r\n"])
@pytest.mark.parametrize("ways", list(itertools.product("eb", repeat=3)))
def test_editor_and_button_mixed(web, ways, ends: str) -> None:
    text = text_with(ends, True)
    load(web, text)
    todo = [WORDS[1], WORDS[0], WORDS[2]]
    for way in ways:
        word = todo.pop(0)
        if way == "b" and not any(word in p for p in pages(web)):
            way = "e"  # it stands on the border of two pages
        status, res = web(marked(text, word) if way == "e" else button(web, word))
        now = loaded(web)
        assert status == 200 and res["ok"] and word not in now and all(w in now for w in todo)
        gone = sum(int(m[1]) for m in re.finditer(r"EXCISED (\d+) chars", now))
        assert len(re.sub(r"\n\[\.\.\. EXCISED \d+ chars from KV \.\.\.\]\n", "", now)) + gone == len(text)


def pages(web) -> list[str]:
    now = loaded(web)
    return [now[p["char_start"] : p["char_end"]] for p in _compute_line_page_spans(now, 0, 12)]


@pytest.mark.parametrize("text, word, nth", [
    ("😀 above\nthe key is 4711 here\n", "4711", 0),
    ("the key is 47😀11 here\n", "47😀11", 0),
    ("the key is 4711😀 here\n", "4711", 0),
    ("😀😀 4444 and more\n", "44", 1),
    ("😀😀 4444 and more\n", "44", 2),
    ("4444 and 😀\n", "44", 1),
])
def test_characters_that_a_browser_counts_as_two(web, text: str, word: str, nth: int) -> None:
    text += "The birch grows on the hill.\n" * 20
    at = [m.start() for m in re.finditer(f"(?={word})", text)][nth]
    load(web, text)
    assert web(marked(text, word, nth))[1]["ok"]
    assert loaded(web) == text[:at] + marker(len(word)) + text[at + len(word) :]


def test_a_cut_over_an_older_cut(web) -> None:
    text = text_with("\n", False)
    load(web, text)
    web(marked(text, WORDS[0]))
    line = f"line 4 of the text\nthe {WORDS[0]} is secret\nline 6"
    assert web(marked(text, line))[0] == 200 and loaded(web) == text.replace(line, marker(len(line)))
    assert web(marked(text, WORDS[2]))[0] == 200 and WORDS[2] not in loaded(web)
    b = next(b for b in web.k.active_bricks if b.get("file") == "a.md")  # half of a mark, by the place in the brick
    at = b["content"].index("EXCISED")
    assert web({"brick_id": b["id"], "start_char": at, "end_char": at + 60, "text": b["content"][at : at + 60]})[0] == 200
    assert web(marked(text, WORDS[1]))[0] == 200 and not any(w in loaded(web) for w in WORDS)


@pytest.mark.parametrize("how", ["not saved", "changed on disk", "changed on disk and opened again", "saved in Studio"])
def test_the_file_was_edited_in_between(web, how: str) -> None:
    text = text_with("\n", False)
    load(web, text)
    web(marked(text, WORDS[1]))
    new, before = "a new first line\n" + text, loaded(web)
    if how == "saved in Studio":
        web.k.write_file("a.md", new, actor="human")
        assert web(marked(text, WORDS[0]))[0] == 409  # an editor that still has the old text
        assert web(marked(new, WORDS[0]))[0] == 200 and WORDS[0] not in loaded(web)
        return
    if how == "changed on disk and opened again":  # cut in the file, and the loaded brick is made from it again
        (web.k.workspace_root / "a.md").write_text(new, encoding="utf-8")
        assert web(marked(new, WORDS[0]))[0] == 200 and loaded(web) == new.replace(WORDS[0], marker(15)).replace(WORDS[1], marker(12))
        return
    if how != "not saved":
        (web.k.workspace_root / "a.md").write_text(new, encoding="utf-8")
    status, res = web(marked(text if how == "changed on disk" else new, WORDS[0]))
    assert status == 409 and res["code"] == "TEXT_CHANGED" and "Nothing was cut" in res["error"] and loaded(web) == before


def test_loaded_parts_of_the_file_lose_it_too(web) -> None:
    text = text_with("\r\n", True)
    load(web, text)
    at = text.index(WORDS[0])
    web.k.mount_subdoc("a.md", start_char=20, end_char=at + 4)  # has only the first characters of it
    web.k.mount_subdoc("a.md", slice_key=WORDS[1])
    for w in (WORDS[1], WORDS[0]):
        assert web(marked(text, w))[1]["ok"]
    parts = [b["content"].split("\n", 1)[1] for b in web.k.active_bricks if b["kind"] == "subdoc"]
    assert len(parts) == 2 and not any(w in p for w in WORDS[:2] for p in parts) and "the KEY-" not in parts[0]


def test_the_answer_says_where_the_same_text_still_stands(web) -> None:
    text = text_with("\n", False) + f"once more {WORDS[0]}\n"
    load(web, text)  # exact copies in the same file go too
    load(web, f"{WORDS[0]}\n" * 3, "b.md")
    res = web(marked(text, WORDS[0]))[1]
    assert res["ok"] and res["still_in"] == ["b.md"] and res["copies_cut"] == 1 and "still stands" in res["notice"]
    assert "still stands" not in web(marked(text, WORDS[2]))[1]["notice"]


def test_callers_from_before(web) -> None:
    text = text_with("\n", False)
    b = load(web, text)
    at = text.index(WORDS[1])
    old = {"brick_id": b["id"], "start_char": at, "end_char": at + len(WORDS[1])}
    assert web({**old, "expected_revision": b["rev"]})[0] == 200 and WORDS[1] not in loaded(web)
    now, rev = loaded(web), next(b["rev"] for b in web.k.active_bricks if b.get("file") == "a.md")
    at = text.index(WORDS[2])
    for more in ({}, {"expected_revision": rev}):
        status, res = web({**old, "start_char": at, "end_char": at + 9, **more})
        assert status == 409 and res["code"] == "SAY_WHAT_IS_MEANT" and "Read the brick again first" in res["error"] and loaded(web) == now
        assert res["actual"] == rev and res["text_there_now"] == now[at - 60 : at + 69]
    status, res = web({**old, "text": WORDS[1]})
    assert status == 409 and res["code"] == "TEXT_CHANGED" and loaded(web) == now
    at = now.index(WORDS[2])
    assert web({**old, "start_char": at, "end_char": at + len(WORDS[2]), "text": WORDS[2]})[0] == 200 and WORDS[2] not in loaded(web)


def test_the_tool_of_an_agent(web) -> None:
    text = text_with("\n", False)
    b = load(web, text)

    def tool(word: str, **more) -> dict:
        at = loaded(web).index(word)
        args = {"brick_id": b["id"], "start_char": at, "end_char": at + len(word), **more}
        return web.k._execute_core_tool("kv_excise_range", args, actor="agent", view=web.k.resolve_view(None, actor="agent"), call_id="c", tier=0)

    assert tool(WORDS[0], expected_revision=b["rev"])["ok"]
    res = tool(WORDS[2])["result"]
    assert res["code"] == "SAY_WHAT_IS_MEANT" and WORDS[2] in res["text_there_now"]
    assert tool(WORDS[2], text=WORDS[2])["ok"] and WORDS[2] not in loaded(web)


def test_wrong_paths_and_places(web) -> None:
    text = text_with("\n", True)
    (web.k.workspace_root / "a.md").write_text(text, encoding="utf-8")
    (web.k.workspace_root / "bin.md").write_bytes(b"\x00\x01\x02" * 50)
    (web.k.workspace_root / ".env").write_text("KEY=1\n", encoding="utf-8")
    ask = marked(text, "😀")
    load(web, text)
    for path, code in (("../../etc/passwd", 403), ("/etc/passwd", 403), ("no.md", 404), ("bin.md", 403), ("a\0b.md", (400, 403, 404)), ("x/" * 3000, (400, 403, 404))):
        for person in (True, False):
            status, _ = web({**ask, "path": path}, person)
            assert status in ((code,) if isinstance(code, int) else code) if person else status in (400, 401, 403, 404), path[:20]
    assert web({**ask, "path": ".env", "text": "KEY=1", "start_char": 0, "end_char": 5}, person=False)[0] in (401, 403, 404)
    for wrong in ({"end_char": ask["start_char"] + 1}, {"start_char": 10**9, "end_char": 10**9 + 1}, {"start_char": -5}, {"text": ""}):
        assert web({**ask, **wrong})[0] == 409
    assert web({**ask, "start_char": "here"})[0] == 400
    assert web(marked(text, " "))[1]["code"] == "NOTHING_MARKED"
    assert loaded(web) == text and web(ask)[0] == 200


def test_an_agent_is_checked_as_an_agent(web, monkeypatch: pytest.MonkeyPatch) -> None:
    text = text_with("\n", False)
    load(web, text)
    asked = []
    real = web.k.guardrails.check_file_access
    monkeypatch.setattr(web.k.guardrails, "check_file_access", lambda *a, **kw: asked.append(kw.get("actor")) or real(*a, **kw))
    web({**marked(text, WORDS[0]), "actor": "agent"})
    assert asked[0] == "agent" and [c["by"] for c in web.k.list_cuts()["cuts"]] == ["agent"]


def test_nobody_reads_the_new_revision_with_the_old_text(web, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whoever looks at a brick while it gets another text sees the old one or the new one, never half of it."""
    text = text_with("\n", False)
    load(web, text)
    part = web.k.mount_subdoc("a.md", start_char=0, end_char=400)["brick"]["id"]
    seen: dict[tuple, set] = {}

    def look() -> None:
        for b in list(web.k.active_bricks):
            now = dict(b)
            seen.setdefault((now["id"], now.get("rev")), set()).add((now["content"], _content_hash(now["content"]) == now.get("content_hash", _content_hash(now["content"]))))

    def slow(real):
        def wrapped(*a, **kw):
            look()  # as another thread would in the middle of the change
            out = real(*a, **kw)
            look()
            return out
        return wrapped

    from kvlink.studio import kernel as code

    for name in ("estimate_tokens", "_content_hash"):
        monkeypatch.setattr(code, name, slow(getattr(code, name)))
    look()
    web(marked(text, WORDS[0]))
    web(marked(text, WORDS[1]))
    new = text.replace("line 1 ", "row 1 ")
    web.k.write_file("a.md", new, actor="human")
    (web.k.workspace_root / "a.md").write_text(text, encoding="utf-8")
    web.k.mount_file("a.md")
    look()
    assert len([key for key in seen if key[0] == part]) >= 2 and len(seen) >= 6
    assert not [key for key, texts in seen.items() if len(texts) > 1 or not all(fits for _, fits in texts)]


def test_places_of_an_editor() -> None:
    rnd = random.Random(3)
    for _ in range(3000):
        text = "".join(rnd.choice(["a", "é", "😀", "\n", "\r\n", "\r", "\ufeff"]) for _ in range(rnd.randint(1, 30)))
        shown, n = plain(text), rnd.randint(0, 30)
        if n <= len(shown):
            for place in (from_editor(text, units(shown[:n]), "utf16"), from_editor(text, n)):
                assert plain(text[:place]) == shown[:n] and plain(text[place:]) == shown[n:]


# --- The page's own code, in node, with a stand-in for the editor ----------------------------------

NODE = """
import { readFileSync } from "node:fs";
const [root, url, token, jobs] = [process.argv[1], process.argv[2], process.argv[3], JSON.parse(process.argv[4])];
const real = globalThis.fetch;
const sent = [];
globalThis.fetch = (path, opts = {}) => {
  if (opts.body) sent.push(JSON.parse(opts.body));
  return real(String(path).startsWith("http") ? path : url + path, { ...opts, headers: { ...opts.headers, "X-Studio-Human-Token": token } });
};
globalThis.window ??= globalThis;
globalThis.location ??= { origin: url, href: url, search: "", hash: "" };
const store = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.localStorage ??= store; globalThis.sessionStorage ??= store;
const shim = (await import(root + "/studio_v2/modules/skin_sdk_shim.js")).createSkinSdkShim({ state: {} });
const sdks = {
  old_page: (await import(root + "/studio/studio-sdk.js")).createStudioSDK().kv,
  page: (shim.sdk ?? shim).kv,
};
const answers = [];
for (const { skin, page, shown, start, end } of jobs) {
  const source = readFileSync(`${root}/studio/skins/${skin}/skin.js`, "utf8");
  const said = [];
  const sdk = { kv: sdks[page], getState: () => ({}), refreshState: async () => {} };
  const textarea = { value: shown, selectionStart: start, selectionEnd: end };
  if (skin === "code_ide") {
    const f = source.match(/\\n  async function exciseSelection\\(\\) \\{\\n[\\s\\S]*?\\n  \\}\\n/)[0];
    const line = { set textContent(t) { said.push(t); } };
    const run = new Function("sdk", "textarea", "currentFile", "currentFileBrick", "statusLeft", "box", f + "return exciseSelection();");
    await run(sdk, textarea, { path: "a.md" }, () => ({ id: "x", rev: 1 }), line, page === "page" ? {} : null); // version 2 has the code box
  } else {
    const f = source.match(/#scriv-btn-excise"\\)\\?\\.addEventListener\\("click", (async \\(\\) => \\{\\n[\\s\\S]*?\\n  \\})\\);/)[1];
    const run = new Function("sdk", "textarea", "currentScene", "findBrickForPath", "setStatus", "return (" + f + ")();");
    await run(sdk, textarea, { path: "a.md", revision: 7 }, () => ({ id: "x" }), (t) => said.push(t));
  }
  answers.push(said.at(-1));
}
console.log("ANSWER" + JSON.stringify({ answers, sent }));
process.exit(0);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("page", ["page", "old_page"])
@pytest.mark.parametrize("skin", ["code_ide", "chronicler"])
def test_the_buttons_of_both_editors(web, skin: str, page: str) -> None:
    text = text_with("\r\n", True)
    load(web, text)
    shown = plain(text)
    jobs = [{"skin": skin, "page": page, "shown": shown, "start": m["start_char"], "end": m["end_char"]} for m in (marked(text, w) for w in WORDS)]
    jobs.append({**jobs[0], "shown": "typed, not saved\n" + shown})
    out = subprocess.run(["node", "--input-type=module", "-e", NODE, str(ROOT), web.url, web.token, json.dumps(jobs)],
                         capture_output=True, text=True, timeout=60)
    assert "ANSWER" in out.stdout, out.stderr[-1500:]
    got = json.loads(out.stdout.split("ANSWER", 1)[1])
    assert [s["text"] for s in got["sent"][:3]] == list(WORDS) and {s["unit"] for s in got["sent"]} == {"utf16"}
    want = text
    for w in WORDS:
        want = want.replace(w, marker(len(w)))
    done = "Models do not get this text" if (skin, page) == ("code_ide", "page") else "Excised"
    assert loaded(web) == want and all(done in a for a in got["answers"][:3]) and "Nothing was cut" in got["answers"][3]


def test_the_button_for_a_page_sends_the_text_it_means() -> None:
    source = (ROOT / "studio" / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")
    assert "btn.dataset.hash" in source and source.count("text_hash") == 2
    for f in ("studio/studio-sdk.js", "studio_v2/modules/skin_sdk_shim.js"):
        assert "seen_hash: seenHash" in (ROOT / f).read_text(encoding="utf-8")
    page = _compute_line_page_spans("one\ntwo\n", 0, 2)[1]
    assert page["text_hash"] == _content_hash("one\ntwo\n"[page["char_start"] : page["char_end"]])

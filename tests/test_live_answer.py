"""While an answer is written, the page draws its texts and nothing else, once for each picture of the screen."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_words_do_not_make_the_page_anew() -> None:
    page = r"""
      const { createLiveAnswer, fillRow } = await import(process.argv[1]);
      const row = (parts) => ({ querySelector: (what) => parts[what] ?? null });
      const pictures = [], drawn = [];
      const live = createLiveAnswer((t) => drawn.push(t.content), (f) => pictures.push(f));
      const turn = { think: "", content: "" };
      for (const word of ["One ", "two ", "three"]) { turn.content += word; live(turn); }
      const before = drawn.length; pictures.shift()(); live(turn); pictures.shift()();
      const pre = { textContent: "a", open: true }, body = { sets: 0, set innerHTML(v) { this.sets++; this.html = v; } };
      const mine = row({ ".msg-think pre": pre, ".msg-body": body }), html = (t) => `<p>${t.content}</p>`;
      const fits = [fillRow(mine, { think: "a b", content: "x" }, html), fillRow(mine, { think: "a b c", content: "x" }, html)];
      const others = [fillRow(row({ ".msg-body": body }), { think: "new", content: "" }, html), fillRow(undefined, turn, html), fillRow(row({}), turn, html)];
      console.log(JSON.stringify({ before, drawn, left: pictures.length, fits, others, think: pre.textContent, body: [body.html, body.sets] }));"""
    ran = subprocess.run(["node", "--input-type=module", "-e", page, (ROOT / "studio_v2/modules/live_answer.js").as_uri()], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert json.loads(ran.stdout) == {
        "before": 0, "drawn": ["One two three"] * 2, "left": 0, "fits": [True, True], "others": [False, False, False], "think": "a b c", "body": ["<p>x</p>", 1],
    }


def test_the_page_uses_it_for_every_word() -> None:
    app = (ROOT / "studio_v2/app.js").read_text()
    for part in ("think", "content"):
        at = app.index(f"assistantTurn.{part} += String(payload.delta);")
        assert "renderLiveAnswer(assistantTurn);" in app[at : at + 120]

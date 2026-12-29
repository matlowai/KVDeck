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
      const turn = { think: "", content: "", streaming: true };
      for (const word of ["One ", "two ", "three"]) { turn.content += word; live(turn); }
      const before = drawn.length; pictures.shift()(); live(turn); pictures.shift()();
      const title = {}, pre = { textContent: "a", scrollHeight: 900, scrollTop: 700, clientHeight: 200 }, box = { open: true, querySelector: () => title };
      const body = { sets: 0, set innerHTML(v) { this.sets++; this.html = v; } };
      const mine = row({ ".msg-think": box, ".msg-think pre": pre, ".msg-body": body }), html = (t) => `<p>${t.content}</p>`;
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
        at = app.index(f'addWords(assistantTurn, "{part}", payload.delta);')
        assert "renderLiveAnswer(assistantTurn);" in app[at : at + 200]


def _run(page: str) -> dict:
    ran = subprocess.run(["node", "--input-type=module", "-e", page, (ROOT / "studio_v2/modules/live_answer.js").as_uri()], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    return json.loads(ran.stdout)


def test_the_thinking_is_open_while_it_comes_and_folds_up_when_the_answer_begins() -> None:
    got = _run(r"""
      const { createLiveAnswer, nowDoes, thinkOpen, thinkTitle, waitLine } = await import(process.argv[1]);
      const t = { streaming: true, doing: "", think: "", askedAt: 1000 }, seen = [], look = (now) => seen.push([thinkOpen(t), thinkTitle(t, now), t.streaming ? waitLine(t, now) : null]);
      look(4000);
      nowDoes(t, "think", 5000); t.think = "Hm"; look(17000);
      nowDoes(t, "write", 20000); look(21000);
      nowDoes(t, "think", 30000); look(90000);           // it thinks once more, after a tool
      t.thinkByHand = false; look(91000);                // the person has closed it
      nowDoes(t, "write", 100000); t.thinkByHand = true; look(101000);
      nowDoes(t, "", 110000); t.streaming = false; look(120000);
      t.think = "Another version"; look(120000);
      const drawn = [], pictures = [], live = createLiveAnswer((x) => drawn.push(x), (f) => pictures.push(f));
      live(t); pictures.shift()();                       // it ended before the picture
      console.log(JSON.stringify({ seen, drawn: drawn.length }));""")
    assert got == {"drawn": 0, "seen": [
        [False, "Thinking", "Waiting for the first word · 3 s"],
        [True, "Thinking · 12 s", ""],
        [False, "Thought for 15 s", "It is writing…"],
        [True, "Thinking · 1 min 15 s", ""],
        [False, "Thinking · 1 min 16 s", ""],
        [True, "Thought for 1 min 25 s", "It is writing…"],
        [True, "Thought for 1 min 25 s", None],
        [True, "Thinking", None],
    ]}


def test_a_command_that_takes_long_is_not_called_writing() -> None:
    got = _run(r"""
      const { heard, waitLine } = await import(process.argv[1]); const t = { streaming: true, doing: "write", answerWith: "The coding agent" };
      heard(t, true, 1000); const runs = [waitLine(t, 9000), waitLine(t, 376000)]; heard(t, false, 377000); console.log(JSON.stringify([...runs, waitLine(t, 378000)]));""")
    assert got == ["This step is running · 8 s", "This step is running · 6 min 15 s", "The coding agent is writing…"]


def test_a_step_begins_a_paragraph_and_all_steps_can_be_read() -> None:
    got = _run(r"""
      const { addStep, addWords, stepsHtml, waitLine } = await import(process.argv[1]);
      const t = { streaming: true, doing: "write", think: "", content: "", answerWith: "The coding agent" }, esc = (s) => s.replaceAll("<", "&lt;");
      addWords(t, "content", "I look"); addWords(t, "content", " first."); addStep(t, "read_file · a.py"); addStep(t, "run_command · a < b");
      addWords(t, "content", "Written"); addWords(t, "content", ", now I check.");
      const cut = { content: "" }; addWords(cut, "content", "Empty"); addStep(cut, "list_files"); addWords(cut, "content", " folder"); addWords(cut, "content", "s");
      const live = stepsHtml(t, esc); t.streaming = false; t.stepsOpen = true;
      console.log(JSON.stringify([t.content, live, stepsHtml(t, esc), stepsHtml({}, esc), waitLine(t, 0), waitLine(t, 0, 1), cut.content]));""")
    assert got == [
        "I look first.\n\nWritten, now I check.",
        '<details class="msg-steps"><summary>Step 2: run_command · a &lt; b</summary><ol><li>read_file · a.py</li><li>run_command · a &lt; b</li></ol></details>',
        '<details class="msg-steps" open><summary>2 steps</summary><ol><li>read_file · a.py</li><li>run_command · a &lt; b</li></ol></details>',
        "", "The coding agent is writing…", "It waits for your answer to the question below.", "Empty folders",
    ]

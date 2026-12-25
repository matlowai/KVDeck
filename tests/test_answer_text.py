"""An answer looks like text, not like its marks, and nothing that a model writes becomes a part of the page."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

MODULE = (Path(__file__).resolve().parents[1] / "studio_v2/modules/answer_text.js").as_uri()


def html(*texts: str) -> list[str]:
    page = "const { answerHtml } = await import(process.argv[1]); let t = ''; for await (const c of process.stdin) t += c; console.log(JSON.stringify(JSON.parse(t).map(answerHtml)));"
    ran = subprocess.run(["node", "--input-type=module", "-e", page, MODULE], input=json.dumps(texts), capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    return json.loads(ran.stdout)


@pytest.mark.parametrize("text, shown", [
    ("**\u2248 2.8 blocks**, decided in `js/player.js`.", "<p><strong>\u2248 2.8 blocks</strong>, decided in <code>js/player.js</code>.</p>"),
    ("one\ntwo\n\nthree", "<p>one<br>two</p><p>three</p>"),
    ("- a\n- b\n  - c\n\n  more of b\n- d", "<ul><li>a</li><li>b<ul><li>c</li></ul><p>more of b</p></li><li>d</li></ul>"),
    ("3. a\n4. b", '<ol start="3"><li>a</li><li>b</li></ol>'),
    ("## Why\ntext", "<h4>Why</h4><p>text</p>"),
    ("| a | b |\n|---|--:|\n| `x` | 1 |", '<div class="ans-table"><table><thead><tr><th>a</th><th style="text-align:right">b</th></tr></thead>'
                                          '<tbody><tr><td><code>x</code></td><td style="text-align:right">1</td></tr></tbody></table></div>'),
    ("> said\n> twice", "<blockquote><p>said<br>twice</p></blockquote>"),
    ("say `` `a ${b}` `` and `c*d*e`, **bold `x*y` too**", "<p>say <code>`a ${b}`</code> and <code>c*d*e</code>, <strong>bold <code>x*y</code> too</strong></p>"),
    ("*She turns.* No.", "<p><em>She turns.</em> No.</p>"),
])
def test_marks_become_what_they_mean(text: str, shown: str) -> None:
    assert html(text) == [shown]


@pytest.mark.parametrize("text", ["my_long_name and __init__ and a_b_c", "2*3*4 and 2 * 3 * 4", "a | b", "#nohead", "**open", "`open", "5 > 3", "[x](notes/a.md)"])
def test_what_only_looks_like_a_mark_stays(text: str) -> None:
    assert html(text) == [f"<p>{text.replace('>', '&gt;')}</p>"]


def test_code_stands_as_it_was_written_also_while_it_comes() -> None:
    whole, half, inner = html("```js\nif (a < b) {\n\n\n  *x*\n}\n```\nthen", "```\n**x", "- a\n  ```py\n  if x:\n      y\n  ```\n- b")
    assert "<code>if (a &lt; b) {\n\n\n  *x*\n}</code></pre></div><p>then</p>" in whole and "<span>js</span>" in whole
    assert "<code>**x</code>" in half
    assert "<code>if x:\n    y</code>" in inner and inner.count("<li>") == 2


def test_nothing_of_a_model_becomes_a_part_of_the_page() -> None:
    bad = ["<img src=x onerror=alert(1)>", "[a](javascript:alert(1))", "![p](https://e.example/p.png?q=secret)", "[a](https://e.example/\"onmouseover=alert(1))", "```\"><script>\nx\n```",
           "# <b onclick=1>x</b>", "| <i>a</i> | b |\n|---|---|\n| <script> | c |", "https://e.example/<script>", "`<b>`", "**<b>x</b>**", "[<img src=x>](https://e.example)", "\ue0000\ue001 `<i>` \ue0005\ue001"]
    for text, out in zip(bad, html(*bad)):
        tags = {t.split()[0].strip("<>/") for t in __import__("re").findall(r"<[^>]*>", out)}
        assert tags <= {"p", "a", "strong", "code", "pre", "div", "span", "button", "h3", "table", "thead", "tbody", "tr", "th", "td"}, (text, out)
        assert "javascript:" not in out.split('href="')[-1] or "href" not in out, (text, out)
    assert "<img" not in "".join(html(*bad))


def test_a_long_or_strange_text_takes_no_time() -> None:
    page = """const { answerHtml } = await import(process.argv[1]); const slow = [];
      const para = "Some **words** in `code` and *more* of it, see https://e.example/a.\\n\\n- a point\\n  - and one below\\n\\n";
      for (const t of [para.repeat(1500), "*".repeat(20000), "`a".repeat(20000), "`a``b".repeat(9000), "**a ".repeat(10000), "[".repeat(20000), "> ".repeat(9000) + "x", "| a ".repeat(9000) + "\\n" + "|-".repeat(9000), "- ".repeat(9000),
                       "- a\\n".repeat(9000), "~~a ".repeat(9000), "<br".repeat(9000), "# " + " #".repeat(9000), "- - ".repeat(6000) + "x", " ".repeat(20000) + "x"]) {
        const at = performance.now(); answerHtml(t); const ms = performance.now() - at; if (ms > 400) slow.push([t.slice(0, 12), Math.round(ms)]);
      } console.log(JSON.stringify(slow));"""
    ran = subprocess.run(["node", "--input-type=module", "-e", page, MODULE], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert json.loads(ran.stdout) == []

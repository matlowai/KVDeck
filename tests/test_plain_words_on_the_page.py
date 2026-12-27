"""The words that a person reads in the page of version 2 say what a thing does, without names from inside. CPU only."""
from __future__ import annotations

import re
from pathlib import Path

from kvlink.studio.after_edit import words
from test_page_first_round import needs_node, node

V2 = Path(__file__).resolve().parents[1] / "studio_v2"
INNER = ("KV-OS", "Classic Flat", "Legacy Flat", "WebMCP", "Backbone", "SHY", "Context-as-RAM", "Mount ", "KV Bus", "Sync KV", "Soul", "Elo", "Slot Ribbon", "idle GPU")


def said(html: str) -> list[str]:
    """What stands on the page: the text between the tags, titles and names for the screen reader."""
    html = re.sub(r"<!--.*?-->|<(script|style)\b.*?</\1>", " ", html, flags=re.S)
    return re.findall(r'(?:title|aria-label|placeholder)="([^"]*)"', html) + [t.strip() for t in re.findall(r">([^<>]+)<", html) if t.strip()]


def part(name: str) -> str:
    html = (V2 / "index.html").read_text(encoding="utf-8")
    start = html.index(name)
    return html[start: html.index("</section>", start)]


def test_the_sidebar_the_box_and_the_memory() -> None:
    html = (V2 / "index.html").read_text(encoding="utf-8")
    side = html[html.index('class="sidebar-nav"'): html.index("</aside>", html.index('class="sidebar-nav"'))]
    chat = part('id="door-chat"')
    box = chat[chat.index('id="plus-popover"'): chat.index('id="backbone-popover"')] + chat[chat.index('id="composer-hairline-strip"'): chat.index('id="right-split-resizer"')]
    memory = part('id="door-memory"')
    for place in (side, box, memory[: memory.index("layer-tabs")]):
        found = [(w, t) for t in said(place) for w in INNER if w in t]
        assert not found, found


def test_what_is_said_after_a_click() -> None:
    app = (V2 / "app.js").read_text(encoding="utf-8")
    toasts = re.findall(r"showToast\(([^\n]*)", app)
    assert toasts and not [(w, t) for t in toasts for w in ("KV-OS", "Policy →", "KV Bus", "SHY", "Soul", "T1", "WebMCP", "mutation", "episodic", "Mounted") if w in t]


def test_the_rights_of_the_agent_are_on_the_first_page_of_settings() -> None:
    modal = (V2 / "modules" / "settings_modal.js").read_text(encoding="utf-8")
    general = modal[modal.index("Layout</span>"): modal.index("onBindGeneralAdditions(host);")]
    assert general.index('id="set-agent-commands-row"') < general.index('id="set-first-place-row"') and modal.count("set-agent-commands-row") == 2


def test_a_group_of_files_has_no_name() -> None:
    def told(*changed: str) -> str:
        return words({"files": 62, "changed": changed, "how": "stored", "seconds": None, "tokens": 9})

    assert told("a.py", "crate_tests_output_0").startswith("a.py and files in a group have changed, and 62 loaded files")
    assert told("crate_a_0", "crate_b_1").startswith("Files in 2 groups have changed")
    assert told("a", "b", "c", "d").startswith("a, b, c and 1 more have changed") and told("a.py").startswith("a.py has changed")


@needs_node
def test_a_question_and_its_buttons() -> None:
    html = node("""
      const { renderMessageActionBarHtml } = await import("./studio_v2/modules/message_actions.js");
      console.log(JSON.stringify([renderMessageActionBarHtml({ role: "user", content: "a" }, 0), renderMessageActionBarHtml({ role: "assistant", content: "a" }, 1)]));""")
    assert ">Edit</button>" in html[0] and ">Put away</button>" in html[0] and ">Put away</button>" in html[1]
    assert not [w for w in ("Rewind", "Page Out", "Episode", "episodic") if w in "".join(html)]


@needs_node
def test_the_list_of_loaded_files_counts_right() -> None:
    """62 files stood there with 528 tokens: the sum of the last change that the server had been told of, not of what is loaded."""
    line, stored, text, unknown = node("""
      const { loadedLine, whereItIs } = await import("./studio_v2/modules/door_memory.js");
      const slots = [{ tokens: 528 }, ...Array.from({ length: 60 }, () => ({ tokens: 190 })), { tokens: null }];
      console.log(JSON.stringify([loadedLine(slots), whereItIs("VRAM_ACTIVE"), whereItIs("TEXT_ONLY"), whereItIs("SOMETHING_NEW")]));""")
    assert line == "62 loaded · about 11,928 tokens"
    assert (stored, text, unknown) == ("stored on the model server", "goes along as text", "loaded")

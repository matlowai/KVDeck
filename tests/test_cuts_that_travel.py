"""A cut goes along when the file gets another name outside Studio, and a line of the cut stays out wherever it is moved to."""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import time

import pytest

from kvlink.studio.cuts import CutList, CutUnclear, matching
from kvlink.studio.kernel import StudioKernel
from test_cuts import FILE, GAP, SECRET, brick, cut, k, no_graphics_card, on_disk, readable  # noqa: F401


def apply(text: str, passages: list[tuple[int, int]], now: str) -> str:
    c = CutList(None)
    for a, b in passages:
        c.add("f", text, a, b)
    return c.apply("f", now).text


ROWS = [f"row {i} of the list is {i * 13}" for i in range(20)]


# --- Lines of a cut that are moved ----------------------------------------------------------------

@pytest.mark.parametrize("way", ["moved up", "moved down", "sorted", "copied"])
def test_a_short_line_stays_out_wherever_it_goes(way: str) -> None:
    lines = [*ROWS[:10], "pin: 4711", *ROWS[10:]]
    text, rest = "\n".join(lines), ROWS
    now = {"moved up": [*rest[:3], "pin: 4711", *rest[3:]], "moved down": [*rest, "pin: 4711"], "sorted": sorted(lines), "copied": [*lines, "pin: 4711"]}[way]
    at = text.index("4711")
    left = apply(text, [(at, at + 4)], "\n".join(now))
    assert "4711" not in left and all(r in left for r in rest)


def test_a_short_line_of_a_longer_block() -> None:
    block = "begin of the keys\npin: 4711\nend of the keys"
    text = "\n".join([*ROWS[:10], block, *ROWS[10:]])
    at = text.index(block)
    left = apply(text, [(at, at + len(block))], "\n".join(["pin: 4711", *ROWS[:10], "begin of the keys\nend of the keys", *ROWS[10:]]))
    assert "4711" not in left and "of the keys" not in left and all(r in left for r in ROWS)


def test_a_line_without_letters_or_digits_is_never_hidden_elsewhere() -> None:
    block = "secret_call(\n);\n}"
    text = "\n".join([*ROWS[:10], block, *ROWS[10:]])
    at = text.index(block)
    left = apply(text, [(at, at + len(block))], "\n".join([*ROWS[:5], ");", "}", "", *ROWS[5:]]))
    assert "\n);\n}\n\n" in left


def test_a_short_line_that_stood_elsewhere_too_stays_readable() -> None:
    text = "\n".join(["x = 1", *ROWS[:10], "x = 1\nsecret_of_the_house = 9", *ROWS[10:]])
    at = text.index("x = 1\nsecret")
    left = apply(text, [(at, at + len("x = 1\nsecret_of_the_house = 9"))], "\n".join(["x = 1", *ROWS, "secret_of_the_house = 9"]))
    assert left.startswith("x = 1\n") and "house" not in left


def test_a_block_that_stands_twice() -> None:
    block = "door code zebra one\ndoor code zebra two\ndoor code zebra three"
    text = "\n".join([*ROWS[:6], block, *ROWS[6:12], block, *ROWS[12:]])
    at = text.index(block)
    now = "\n".join(["door code zebra two", *ROWS[:6], "door code zebra one\ndoor code zebra three", *ROWS[6:12], block, *ROWS[12:]])
    left = apply(text, [(at, at + len(block))], now)
    assert "zebra" not in left and all(r in left for r in ROWS)


def test_two_cuts_with_a_line_in_common() -> None:
    one, two = "first key of all\nshared = 77\n", "shared = 77\nsecond key of all"
    text = "\n".join([*ROWS[:6], one + ROWS[6], *ROWS[7:12], two, *ROWS[12:]])
    a, b = text.index(one), text.index(two + "\n" + ROWS[12])
    now = "\n".join(["shared = 77", *ROWS])
    assert "shared" not in apply(text, [(a, a + len(one)), (b, b + len(two))], now)


# --- Time -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["mostly equal", "every third line changed", "eight lines", "shuffled"])
def test_a_big_file_never_takes_long(kind: str) -> None:
    rnd = random.Random(3)
    base = ["x = 1", "", "y = 2", "}", "    return x", "else:", "    pass"]
    lines = [f"value_{i} = {i}" if kind != "eight lines" and (kind != "mostly equal" or i % 3 == 0) else rnd.choice(base) for i in range(20000)]
    lines[10000] = "secret = zebra-7788"
    text, c = "\n".join(lines), CutList(None)
    c.add("f", text, text.index("secret ="), text.index("secret =") + 19)
    new = [x + "1" if i % 3 == 1 and i != 10000 else x for i, x in enumerate(lines)] if kind == "every third line changed" else lines[:]
    new[1], new[-2], new[10000] = "def one():", "def two():", "secret = horse-7788"
    if kind == "shuffled":
        rnd.shuffle(new)
    t = time.perf_counter()
    try:
        assert "secret" not in c.apply("f", "\n".join(new)).text or kind == "shuffled"
    except CutUnclear:
        pass
    assert time.perf_counter() - t < 2  # 0.1 s on the machine where it was written


def test_the_matching_is_right() -> None:
    rnd = random.Random(5)
    for n in range(300):
        old = [rnd.choice("abcdefgh") for _ in range(rnd.randrange(60))] if n % 2 else [str(i) for i in range(rnd.randrange(3000))]
        new = [x for x in old if rnd.random() > .1]
        for _ in range(rnd.randrange(5)):
            new.insert(rnd.randrange(len(new) + 1), rnd.choice("abcxyz"))
        i = j = 0
        for a, b, m in matching(old, new):
            assert a >= i and b >= j and old[a : a + m] == new[b : b + m]
            i, j = a + m, b + m


# --- Another name ---------------------------------------------------------------------------------

def loaded(k: StudioKernel, name: str) -> str:
    k.mount_file(name)
    return next((str(b["content"]) for b in k.active_bricks if b.get("file") == name), "")


@pytest.mark.parametrize("way", ["renamed", "moved", "copied", "renamed and edited", "the line edited, then renamed"])
def test_the_cut_goes_along(k: StudioKernel, way: str) -> None:
    cut(k)
    old, new = k.workspace_root / "a.md", k.workspace_root / ("deep/new.md" if way == "moved" else "new.md")
    new.parent.mkdir(exist_ok=True)
    if way.startswith("the line"):
        old.write_text(FILE.replace("hunter2", "hunter3"), encoding="utf-8")
        readable(k)
    (shutil.copy if way == "copied" else os.rename)(old, new)
    if way == "renamed and edited":
        new.write_text("A new first line.\n" + FILE, encoding="utf-8")
    name = new.relative_to(k.workspace_root).as_posix()
    text = loaded(k, name)
    assert "hunter" not in text and "EXCISED" in text and "last line of the block" in text and "hunter" not in readable(k)
    page = k.get_state()["cuts"]
    assert name in str([f["text"] for f in page["kept"] + page["followed"]]) and page["waiting"] == []
    assert "hunter" not in str(k.text_for_model(name)) + str(k._execute_core_tool("grep_code", {"pattern": "hunter"}))


def test_a_new_name_with_a_short_cut(k: StudioKernel) -> None:
    text = "\n".join([*ROWS[:10], "pin: 4711", *ROWS[10:]])
    on_disk(k, text)
    k.mount_file("a.md")
    at = text.index("4711")
    assert k.cut_from_editor("a.md", at, at + 4, "4711")["ok"]
    os.rename(k.workspace_root / "a.md", k.workspace_root / "b2.md")
    assert "4711" not in loaded(k, "b2.md") and "row 19" in brick_text(k, "b2.md")


def brick_text(k: StudioKernel, name: str) -> str:
    return next(str(b["content"]) for b in k.active_bricks if b.get("file") == name)


def test_put_back_in_the_new_file_holds(k: StudioKernel) -> None:
    cut(k)
    shutil.copy(k.workspace_root / "a.md", k.workspace_root / "new.md")
    assert SECRET not in loaded(k, "new.md")
    assert k.put_cut_back([c["id"] for c in k.list_cuts()["cuts"] if c["path"] == "new.md"])["ok"]
    assert SECRET in loaded(k, "new.md")
    (k.workspace_root / "new.md").write_text(FILE + "one more line\n", encoding="utf-8")
    k.read_changed_files()
    assert SECRET in brick_text(k, "new.md") and SECRET not in brick(k)["content"]


def test_the_time_of_the_cut_is_kept(k: StudioKernel) -> None:
    before = time.time()
    cut(k)
    assert before - .01 <= k._cuts._rows[0]["at"] <= time.time() and k.list_cuts()["cuts"][0]["at"] == k._cuts._rows[0]["at"]


def test_a_copy_from_before_the_cut_stays_as_it_is(k: StudioKernel) -> None:
    shutil.copy(k.workspace_root / "a.md", k.workspace_root / "older.md")
    time.sleep(.2)
    cut(k)
    assert SECRET in loaded(k, "older.md")
    shutil.copy(k.workspace_root / "older.md", k.workspace_root / "newer.md")
    assert SECRET not in loaded(k, "newer.md")


@pytest.mark.parametrize("gone", [False, True])
def test_harmless_files_get_no_holes(k: StudioKernel, gone: bool) -> None:
    """A new file that has nothing but this one line in common, also when the file with the cut is gone."""
    cut(k)
    if gone:
        (k.workspace_root / "a.md").unlink()
    (k.workspace_root / "other.md").write_text("Quite another thing.\n" * 9 + SECRET + "\nBehind it is nothing.\n" * 5, encoding="utf-8")
    assert SECRET in loaded(k, "other.md")


# --- Two ways that nobody had tried ---------------------------------------------------------------

def test_a_file_in_a_packed_group(k: StudioKernel) -> None:
    for i in range(24):
        (k.workspace_root / f"m{i}.md").write_text(f"The birch number {i} grows.\n" * 20, encoding="utf-8")
        k.mount_file(f"m{i}.md")
    cut(k)
    k.pack_active_bricks_into_crates() if hasattr(k, "pack_active_bricks_into_crates") else k._execute_core_tool("kv_pack_crates", {})
    assert SECRET not in readable(k)
    on_disk(k, FILE.replace(SECRET, SECRET.replace("hunter2", "hunter3")))
    k.read_changed_files()
    assert "hunter" not in readable(k) + str([b.get("member_contents") for b in k.active_bricks])


def test_a_real_switch_of_the_branch(k: StudioKernel) -> None:
    ws = k.workspace_root

    def git(*a: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *a], cwd=ws, check=True, capture_output=True)
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("commit", "-qm", "one")
    git("switch", "-qc", "other")
    git("mv", "a.md", "renamed.md")
    (ws / "renamed.md").write_text("One line more.\n" + FILE, encoding="utf-8")
    git("commit", "-qam", "two")
    git("switch", "-q", "main")
    k.mount_file("a.md")
    cut(k)
    git("switch", "-q", "other")
    k.read_changed_files()
    assert SECRET not in loaded(k, "renamed.md") + readable(k)
    git("switch", "-q", "main")
    k.read_changed_files()
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP) and SECRET not in readable(k)

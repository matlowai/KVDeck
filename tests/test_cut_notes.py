"""A text for a model that does not fit is cut at the end of a line, and the model is told what it has not seen.

CPU only. The real kernel, the tools of a coding run and the policy that takes their results, with a pretended model.
"""
from __future__ import annotations

import re

import pytest

from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.cut_note import cut_at_line
from kvlink.studio.kernel import StudioKernel

from test_cuts import cut, k, no_graphics_card, on_disk, studio  # noqa: F401

FILE = "".join(f"value_{n:04d} = 'the value on line {n:04d} of the file'\n" for n in range(1, 2001))


@pytest.fixture()
def box(k: StudioKernel) -> CodingToolbox:
    on_disk(k, FILE, "long.py")
    return CodingToolbox(k, mode="kv_os")


def tool_round(box: CodingToolbox, name: str, **args) -> tuple[str, dict]:
    """One tool call as a coding run makes it: the tool, then the policy. Gives what the model reads and the result."""
    policy = KVOSPolicy(box.kernel, box.tool_specs(include_kv_tools=True))
    policy.start_request("look")
    (call_id,) = policy.record_assistant_turn("", [{"name": name, "arguments": args}])
    result = box.execute(name, args)
    policy.record_tool_outcome({"name": name, "arguments": args}, result, tool_call_id=call_id)
    (message,) = [m for m in policy.compose().messages if m.get("role") == "tool"]
    return message["content"].split("\n\n### ")[0], result  # without the memory table that follows


def numbers(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"^ *(\d+) \| ", text, flags=re.M)]


def test_a_long_range_says_what_is_missing(box: CodingToolbox) -> None:
    got, _ = tool_round(box, "read_file", path="long.py", start_line=1000, end_line=1600)
    shown = numbers(got)
    last = shown[-1]
    assert shown == list(range(1000, last + 1)) and last < 1600
    assert got.startswith(f"[READ_WINDOW long.py L1000..{last}]\n### FILE: long.py (lines 1000..{last} of 2000, ")
    assert got.split("\n")[-2] == f"{last} | value_{last:04d} = 'the value on line {last:04d} of the file'"
    assert got.endswith(f"\n[Cut here: Lines {last + 1} to 1600 of the range you asked for are not shown. "
                        f"Read on with start_line={last + 1}. The file has 2000 lines.]")
    assert len(got.split("\n", 1)[1].rsplit("\n", 1)[0]) <= 8000
    after, _ = tool_round(box, "read_file", path="long.py", start_line=last + 1, end_line=1600)
    assert numbers(after)[0] == last + 1


def test_a_range_that_fits_is_as_it_was(box: CodingToolbox) -> None:
    got, result = tool_round(box, "read_file", path="long.py", start_line=5, end_line=9)
    assert got == f"[READ_WINDOW long.py L5..9]\n{result['raw_text']}"


@pytest.mark.parametrize("after", [0, 3])
def test_one_very_long_line(box: CodingToolbox, after: int) -> None:
    on_disk(box.kernel, "a = 1\nb = '" + "x" * 20000 + "'\n" + "c = 3\n" * after, "wide.py")
    got, _ = tool_round(box, "read_file", path="wide.py", start_line=2)
    assert got.startswith("[READ_WINDOW wide.py L2..2, only the beginning of line 2]\n") and "   2 | b = 'xxx" in got
    assert "Line 2 is too long to show whole: only its first " in got and " of 20013 characters are shown" in got
    assert ("Read on with start_line=3." in got) == bool(after)
    before, _ = tool_round(box, "read_file", path="wide.py", start_line=1)
    assert numbers(before) == [1] and "Read on with start_line=2." in before


def test_what_the_person_cut_out_stays_out(k: StudioKernel, box: CodingToolbox) -> None:
    k.mount_file("long.py")
    cut(k, "value_1001 = 'the value on line 1001 of the file'\n", "long.py")
    got, _ = tool_round(box, "read_file", path="long.py", start_line=1000, end_line=1600)
    assert "value_1001" not in got and "line 1001" not in got and "value_1002" in got
    assert "Read on with start_line=" in got


def test_command_output(box: CodingToolbox) -> None:
    box.auto_approve_commands = True
    got, result = tool_round(box, "run_command", command="seq -f 'out %g' 4000; seq -f 'err %g' 4000 >&2; exit 3")
    assert len(result["raw_text"]) > 4500 >= len(got)
    out, err = got.split("\n\nSTDERR:\n")
    assert "\nexit=3 elapsed=" in out and "STDOUT:\nout 1\n" in out and out.endswith("\nout 4000\n")
    assert err.startswith("err 1\n") and err.endswith("\nerr 4000\n") and got.count(" chars omitted; total=") == 2


def test_command_output_that_fits_is_as_it_was(box: CodingToolbox) -> None:
    box.auto_approve_commands = True
    got, result = tool_round(box, "run_command", command="seq -f 'out %g' 200; seq -f 'err %g' 100 >&2")
    assert got == result["raw_text"] and got.endswith("err 100\n")


def test_a_long_script_does_not_hide_its_exit_line(box: CodingToolbox) -> None:
    box.auto_approve_commands = True
    script = "cat > /dev/null <<'X'\n" + "a line of the script\n" * 400 + "X\nseq 9000; exit 3"
    got, _ = tool_round(box, "run_command", command=script)
    assert "\nexit=3 elapsed=" in got and got.endswith("\n9000\n") and len(got) <= 4500


def test_many_notices_do_not_push_out_the_errors(box: CodingToolbox) -> None:
    box.auto_approve_commands = True
    for n in range(30):
        on_disk(box.kernel, f"a = {n}\n", f"m{n}.py")
        box.execute("read_file", {"path": f"m{n}.py"})
    got, result = tool_round(box, "run_command", command="for f in m*.py; do echo 'def f(x): pass' >> $f; done; seq 9000; echo 'E  assert 1 == 2'")
    assert len(result["rescan"]["notices"]) == 30 and "\nE  assert 1 == 2\n" in got
    assert all(got.count(f"[file_changed m{n}.py rev ") == 1 for n in range(30)) and got.count("Your orthogonal work stands.") == 3  # three whole, of the others the name


def test_search_and_list(k: StudioKernel, box: CodingToolbox) -> None:
    got, _ = tool_round(box, "grep_code", pattern="value_", max_matches=200)
    assert re.search(r"\n\[Cut here: lines \d+ to 201 of this result are not shown\.", got) is None  # the older note stays
    assert re.search(r"\n\[Cut here: 200 of [\d,]+ matching lines in \d+ files are shown, the likeliest files first\. Not shown: .*max_matches\.\]$", got)
    assert "of this result are not shown." in got
    assert "[Cut here:" not in box.execute("grep_code", {"pattern": "value_000[1-3]", "max_matches": 3})["raw_text"]
    for n in range(3):
        on_disk(k, "x\n", f"f{n}.txt")
    assert "3 files match, too many for one list" in box.execute("list_files", {"pattern": "f*.txt", "limit": 2})["raw_text"]
    assert box.execute("list_files", {"pattern": "f*.txt", "limit": 3})["raw_text"] == "f0.txt\nf1.txt\nf2.txt"
    on_disk(k, "needle " + "y" * 300 + "\n", "w.txt")
    assert "[first 220 of 307 characters]" in box.execute("grep_code", {"pattern": "needle"})["raw_text"]


def test_a_file_put_into_the_request(k: StudioKernel, box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(k.adapter, "supports_kv_bricks", False, raising=False)  # a server that gets files as text
    k.mount_file("long.py")
    monkeypatch.setattr(k, "sync_kv", lambda **kw: {})  # no brick is put in front, so the agent puts the file in itself
    policy = KVOSPolicy(k, box.tool_specs(include_kv_tools=True))
    policy.start_request("look")
    text = policy.compose().messages[1]["content"]
    block = text.split("#### MOUNTED BRICK: long.py\n")[1]
    found = re.search(r"\n\[Cut here: lines (\d+) to 2000 of long.py are not shown\. "
                      r"Read on with read_file path=long.py start_line=(\d+)\.\]", block)
    assert found and found[1] == found[2] and block[: found.start()] == "\n".join(FILE.split("\n")[: int(found[1]) - 1])


def test_the_cut_itself() -> None:
    assert cut_at_line("ab\ncd", 5) == "ab\ncd"
    assert cut_at_line("ab\ncd\n", 5) == "ab\ncd"
    assert cut_at_line("ab\ncd\nef", 5) == "ab\ncd\n[Cut here: lines 3 to 3 of this text are not shown.]"
    assert cut_at_line("abcdefgh", 5) == "abcde\n[Cut here: only the first 5 of 8 characters of line 1 of this text are shown.]"
    assert cut_at_line("ab\n" + "c" * 9 + "\nd", 5).startswith("ab\ncc\n[Cut here: only the first 2 of 9 characters of line 2")
    once = cut_at_line("\n".join("abcdef" * 1 for _ in range(10)), 40)
    twice = cut_at_line(once, 20)
    assert twice.count("[Cut here:") == 2 and twice.endswith(once.split("\n")[-1])
    assert cut_at_line(once, len(once) - 5) == once

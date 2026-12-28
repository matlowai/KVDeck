"""With `compile_on_save` on "all" a save outside KVDeck also renews the files that were stored behind the old lines, before anybody asks.

CPU only. The real kernel, the real `kvdeck chat`, real files, real other processes that write them, against a pretended server.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVOSRuntime
from kvlink.studio import brick_fronts as bf
from kvlink.studio import on_save
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path

import test_on_save as t
from test_on_save import ask, limits, text, told, until
from test_os_brick_fronts import A, B, C, NAMES, Engine, serve, source, ws  # noqa: F401

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="file notifications here are Linux only")
METRICS = "flare_total_kv_pages 100000\nflare_free_kv_pages 90000\nflare_kv_page_tokens 64\nflare_active_requests 0\nflare_pending_requests 0\nflare_free_request_slots 8\n"


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(on_save.OnSave, "REST_S", 0.05)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.1)
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 0.3)


class Server(t.Server):
    def __init__(self, meminfo: Path) -> None:
        self.made: list[tuple[str, str]] = []  # (front, text) of every compile
        super().__init__(meminfo)

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract":
            self.made.append((body.get("primer_text") or "", body["body_text"]))
        return super().post(path, body, timeout)


def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str = "all", server: type = Server) -> Any:
    monkeypatch.setattr(t, "Server", server)
    k: Any = t.make(tmp_path, monkeypatch, on=False)
    k.update_studio_config({"compile_on_save": how})
    settle(k)
    return k


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    kernel = studio(tmp_path, monkeypatch)
    yield kernel
    kernel.server.gate.set()
    kernel.close()


def settle(k: Any, seconds: float = 0.7) -> None:
    """Until nothing was compiled for so long."""
    n, since = -1, time.monotonic()
    while time.monotonic() - since < seconds:
        if len(k.server.made) != n:
            n, since = len(k.server.made), time.monotonic()
        time.sleep(0.01)
    k.server.made.clear()
    k.server.bodies.clear()


def other_process(k: Any, script: str) -> None:
    """Another program changes files of the project."""
    subprocess.run([sys.executable, "-c", script], cwd=k.workspace_root, check=True)


def set_limit(name: str, n: int) -> str:
    return f"import os; s = open('{name}.py').read(); i = s.index('= ') + 2; open('{name}.tmp', 'w').write(s[:i] + '{n}' + s[s.index(chr(10)):]); os.replace('{name}.tmp', '{name}.py')\n"


def compiled(k: Any) -> list[str]:
    return [next(n for n in ("ash", "birch", "cedar", "elm") if f"{n.upper()}_LIMIT" in body) for _, body in k.server.made if "_LIMIT" in body]


def behind_old_lines(k: Any) -> list[str]:
    return k._behind_old_lines()


def git(k: Any, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *args], cwd=k.workspace_root, check=True, capture_output=True)


# --- Studio ---


def test_what_stands_behind_a_saved_file_is_renewed_before_the_question(k: Any) -> None:
    other_process(k, set_limit("ash", 42))
    assert until(lambda: len(k.server.made) >= 3 and not behind_old_lines(k), 60)
    settled = list(k.server.made)
    assert compiled(k) == ["ash", "birch", "cedar"]
    assert all("ASH_LIMIT = 42" in front and "ASH_LIMIT = 10" not in front for front, _ in settled[1:])
    assert told(k) == []  # the person is not interrupted
    settle(k)
    ask(k)
    assert not k.server.made and told(k) == ["ash.py: changed on disk, read again"]


@pytest.mark.parametrize("how", ["off", "on"])
def test_the_other_choices_are_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    k = studio(tmp_path, monkeypatch, how)
    other_process(k, set_limit("ash", 42))
    time.sleep(1.2)
    assert compiled(k) == (["ash"] if how == "on" else [])
    ask(k)
    assert until(lambda: compiled(k) == ["ash", "birch", "cedar"])  # after the answer
    k.close()


def test_a_formatter_that_saves_every_file_twice_starts_one_renewal(k: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(on_save.OnSave, "REST_S", 0.4)  # also on a busy computer longer than the formatter takes from file to file
    other_process(k, "import time\nfor n in (41, 42):\n" + "".join(f"  exec({set_limit(f, 0)!r}.replace(\"'0'\", repr(str(n)))); time.sleep(0.02)\n" for f in ("ash", "birch", "cedar")))
    assert until(lambda: sum("CEDAR_LIMIT = 42" in b and "BIRCH_LIMIT = 42" in f for f, b in k.server.made) == 1)
    time.sleep(0.6)
    assert not behind_old_lines(k) and set(limits(k)) == {"42"}
    assert sorted(compiled(k)) == ["ash", "birch", "birch", "cedar", "cedar"]  # each new text once, and once more what stood behind an old one


def test_another_branch_with_200_other_files(k: Any) -> None:
    for i in range(200):
        (k.workspace_root / f"other_{i}.txt").write_text("one\n")
    git(k, "init", "-q")
    git(k, "add", ".")
    git(k, "commit", "-qm", "a")
    git(k, "switch", "-qc", "b")
    settle(k)
    first = dict(k._joined_bodies)
    assert len(first) == 3
    for i in range(200):
        (k.workspace_root / f"other_{i}.txt").write_text("two\n")
    for n in ("ash", "birch"):
        (k.workspace_root / f"{n}.py").write_text(text(n, 77))
    (k.workspace_root / "cedar.py").unlink()
    git(k, "add", "-A")
    git(k, "commit", "-qm", "b")
    assert until(lambda: "cedar.py" not in [b.get("file") for b in k.active_bricks], 60)
    # on a very busy computer the way back can be faster than the way there, and then there is nothing to store
    assert until(lambda: all(any(f"{n}_LIMIT = 77" in b for b in k.server.bodies) for n in ("ASH", "BIRCH")) and not behind_old_lines(k), 60), limits(k)
    settle(k)
    git(k, "switch", "-q", "-")  # all of it at once, and cedar is there again
    assert until(lambda: [b.get("file") for b in k.active_bricks if b.get("file")] == ["ash.py", "birch.py", "cedar.py"], 60)
    # all in place again with the first texts. Mostly they are stored anew; if the first pieces are still on the server, those are taken
    assert until(lambda: k._joined_bodies == first and not behind_old_lines(k), 60), (k._joined_bodies, first, behind_old_lines(k), compiled(k))
    time.sleep(0.6)
    # not one for each of 200 files. On a busy computer Git pauses longer than a saved file rests here (0.05 s), and then a file is stored once more
    assert set(limits(k)) <= {"10"} and len(compiled(k)) <= 9, compiled(k)
    settle(k)
    ask(k)
    assert not k.server.made
    assert told(k) == ["ash.py, birch.py: changed on disk, read again"]  # nobody was told that cedar had been away


def test_a_file_that_git_takes_away_leaves_before_the_question(k: Any) -> None:
    git(k, "init", "-q")
    git(k, "add", ".")
    git(k, "commit", "-qm", "a")
    settle(k)
    git(k, "rm", "-q", "ash.py")
    assert until(lambda: "ash.py" not in [b.get("file") for b in k.active_bricks]) and told(k) == []
    settle(k)
    ask(k)
    assert told(k) == ["ash.py: not on disk now. It comes back by itself when it is there again"]


def test_a_file_that_is_gone_without_git_is_left_to_the_question(k: Any) -> None:
    other_process(k, "import os; os.remove('ash.py')")
    time.sleep(0.6)
    assert "ash.py" in [b.get("file") for b in k.active_bricks] and not k.server.made


def test_half_a_file_is_never_stored(k: Any) -> None:
    other = subprocess.Popen(
        [sys.executable, "-c", "import sys\ns = sys.stdin.readline\nf = open('birch.py', 'w')\nf.write('BIRCH_LIMIT = 99\\n' + 'half = 1\\n' * 200); f.flush(); print('half', flush=True)\n"
         "s(); f.write('whole = 1\\n' * 200); f.close(); print('whole', flush=True); s()"],
        cwd=k.workspace_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert other.stdin and other.stdout and other.stdout.readline() == "half\n"
    time.sleep(0.6)  # many times longer than a file has to rest
    assert not k.server.made
    other.stdin.write("\n")
    other.stdin.flush()
    assert other.stdout.readline() == "whole\n"
    assert until(lambda: compiled(k) == ["birch", "cedar"])
    assert all("whole = 1" in front + body for front, body in k.server.made)
    other.communicate("\n", timeout=10)


def test_nothing_while_an_answer_runs_and_all_of_it_after(k: Any) -> None:
    stream = k.stream_chat("How high is the limit?", enable_tools=False, context_mode="kv_os")
    assert any(e == "mount" for e, _ in stream)
    other_process(k, set_limit("ash", 42))
    time.sleep(0.8)
    assert not k.server.made
    list(stream)
    assert until(lambda: compiled(k) == ["ash", "birch", "cedar"])
    time.sleep(0.5)
    assert len(k.server.made) == 3 and not behind_old_lines(k)


def test_the_next_save_comes_before_the_renewal(k: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(on_save.OnSave, "REST_S", 2.6)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 2.0)  # so long after the first save the renewal begins: the second one has to come before, on a slow computer too
    other = subprocess.Popen(  # runs already: on a busy computer its start alone can take longer than the quiet time
        [sys.executable, "-c", f"import sys\n{set_limit('ash', 42)}\nsys.stdin.readline()\n{set_limit('ash', 43)}\nprint('saved', flush=True)"],
        cwd=k.workspace_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert other.stdin and other.stdout and until(lambda: compiled(k) == ["ash"])
    other.stdin.write("\n")
    other.stdin.flush()
    assert other.stdout.readline() == "saved\n"  # rests now, and the quiet time of the first save ends meanwhile
    time.sleep(2.2)
    assert "birch" not in compiled(k)
    other.communicate(timeout=10)
    assert until(lambda: compiled(k) == ["ash", "ash", "birch", "cedar"], 15)
    assert all("ASH_LIMIT = 43" in front for front, _ in k.server.made[2:])


class Slow(Server):
    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract":
            time.sleep(0.05)
        return super().post(path, body, timeout)


def test_whoever_saves_all_the_time_gets_little_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    k = studio(tmp_path, monkeypatch, server=Slow)
    end, n = time.monotonic() + 4, 100
    while time.monotonic() < end:
        t.save(k, "ash", n := n + 1)
        time.sleep(0.3)  # a file rests 0.05 s, and one that was compiled for nothing at least 0.5 s
    assert n > 103 and compiled(k).count("ash") <= 3, compiled(k)
    assert until(lambda: f"ASH_LIMIT = {n}" in k.server.made[-1][0] and not behind_old_lines(k), 10)  # the last one all the same
    k.close()


def test_after_a_renewal_that_nobody_used_the_next_one_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    k = studio(tmp_path, monkeypatch, server=Slow)
    other_process(k, set_limit("ash", 42))
    assert until(lambda: compiled(k) == ["ash", "birch", "cedar"])  # at least 0.1 s of work
    time.sleep(0.2)
    other_process(k, set_limit("birch", 43))
    assert until(lambda: compiled(k)[3:] == ["birch"])  # this one was not stored for nothing yet
    at = time.monotonic()
    assert until(lambda: compiled(k)[4:] == ["cedar"], 60)
    unused = time.monotonic() - at
    assert unused > 0.9  # ten times as long
    ask(k)
    other_process(k, set_limit("birch", 44))
    assert until(lambda: compiled(k)[5:] == ["birch"])
    at = time.monotonic()
    assert until(lambda: compiled(k)[6:] == ["cedar"], 60) and time.monotonic() - at < unused  # a question starts the count again
    k.close()


def test_files_that_share_wording_are_not_used_up_by_saves(k: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that lost shared wording in its front is stored again four times in ten minutes at most, then it goes along as text.
    Saves without a question must not use that up."""
    shared = "# " + " ".join(f"word{i}" for i in range(60)) + "\n"
    for name in ("elm", "fir"):
        (k.workspace_root / f"{name}.py").write_text(text(name, 10) + shared)
        k.mount_file(f"{name}.py")
    ask(k)
    settle(k)
    waited: list[Any] = []
    old = k.repair_next_front
    monkeypatch.setattr(k, "repair_next_front", lambda: waited.append(list(k._front_waiting)) or old())
    other_process(k, "s = open('elm.py').read(); open('elm.py', 'w').write(s[:s.index('# word0')])")
    assert until(lambda: any("ELM_LIMIT" in front and "word0" not in front and "FIR_LIMIT" in body for front, body in k.server.made))
    settle(k)
    assert any(waited) and not k._front_waiting and not any(k._repairs.values())


def test_files_behind_old_lines_that_cannot_go_as_text_come_first(k: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Right after the save, without the longer quiet time that a question starts. The one that lacks wording goes as text until its turn."""
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 30.0)
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: 1.0)
    shared = "# " + " ".join(f"word{i}" for i in range(60)) + "\n"
    for name, more in (("elm", shared), ("fir", shared), ("gum", ""), ("yew", "")):
        (k.workspace_root / f"{name}.py").write_text(text(name, 10) + more)
        k.mount_file(f"{name}.py")
    ask(k)
    settle(k)
    made = lambda: [next(n for n in ("elm", "fir", "gum", "yew") if f"{n.upper()}_LIMIT" in body) for _, body in k.server.made if "_LIMIT" in body]  # noqa: E731
    other_process(k, "s = open('elm.py').read(); open('elm.py', 'w').write(s[:s.index('# word0')])")
    assert until(lambda: len(made()) >= 4), made()
    assert made() == ["elm", "gum", "yew", "fir"]


def test_not_while_others_are_served(k: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bf, "IDLE_SECONDS", 0.2)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.5)
    other_process(k, set_limit("ash", 42))
    assert until(lambda: compiled(k) == ["ash"])
    k.server.active = 4  # requests of other people
    time.sleep(1.2)
    assert compiled(k) == ["ash"]
    k.server.active = 3
    assert until(lambda: compiled(k) == ["ash", "birch", "cedar"])


def test_no_file_leaves_a_full_card(k: Any) -> None:
    k.server.free_pages = 3_000
    other_process(k, set_limit("ash", 42))
    time.sleep(0.8)
    assert not k.server.made and len([b for b in k.active_bricks if b.get("file")]) == 3 and not [b for b in k.vault_bricks.values() if b.get("aside")]


def test_a_hidden_file_and_what_stands_behind_it(k: Any) -> None:
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({"rules": [{"pattern": "ash.py", "mode": "deny"}]}))
    assert until(lambda: not k.model_may_see("ash.py"))
    other_process(k, set_limit("ash", 4242) + set_limit("birch", 43))
    assert until(lambda: "43" in limits(k))
    time.sleep(0.6)
    assert not any("4242" in front + body for front, body in k.server.made)


def test_a_hidden_file_that_gets_the_name_of_a_loaded_file(k: Any) -> None:
    (k.workspace_root / "secret.py").write_text("PASSWORD = 4242\n" + text("elm", 5))
    ask(k)
    k.list_files(actor="human", include_hashes=False)
    settle(k)
    k.guardrails.policy_path.parent.mkdir(parents=True, exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({"rules": [{"pattern": "secret.py", "mode": "deny"}]}))
    assert until(lambda: not k.model_may_see("secret.py"))
    os.replace(k.workspace_root / "secret.py", k.workspace_root / "birch.py")
    time.sleep(0.8)
    ask(k)
    assert not any("4242" in front + body for front, body in k.server.made)


def test_what_is_forgotten_stays_forgotten(k: Any) -> None:
    k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "ash.py"))
    settle(k)
    other_process(k, set_limit("ash", 4242) + set_limit("birch", 43))
    assert until(lambda: compiled(k)[:2] == ["birch", "cedar"])
    time.sleep(0.4)
    assert not any("ASH" in front + body for front, body in k.server.made)


def watches() -> int:
    """Of the whole process: other tests may have left some."""
    out = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == "anon_inode:inotify":
                out += Path(f"/proc/self/fdinfo/{fd}").read_text().count("inotify wd:")
        except OSError:
            pass
    return out


@pytest.fixture()
def others() -> int:
    return watches()


def test_what_is_watched(others: int, k: Any) -> None:
    for i in range(300):
        (k.workspace_root / f"dir_{i}").mkdir()
    (k.workspace_root / "dir_7" / "elm.py").write_text(text("elm", 1))
    git(k, "init", "-q")
    k.mount_file("dir_7/elm.py")
    # the project's folder, dir_7, .git, and where another KVDeck writes what it has forgotten
    assert until(lambda: watches() - others == 4), (watches(), others)


def test_without_file_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(on_save.sys, "platform", "darwin")
    k = studio(tmp_path, monkeypatch)
    other_process(k, set_limit("ash", 42))
    time.sleep(0.6)
    assert not k.server.made
    ask(k)
    assert until(lambda: compiled(k) == ["ash", "birch", "cedar"])
    k.close()


def test_both_pages_offer_the_choice(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    assert 'renderChoiceRow(host.querySelector("#set-compile-on-save-row"), "compile_on_save")' in (root / "studio_v2/modules/settings_modal.js").read_text()
    page = (root / "studio/config_reflection_ui.js").read_text()
    call = page[page.index("${renderKeystoneAndComposePanelHtml(draftValues") + 2:].split("\n")[0].removesuffix("}")
    (tmp_path / "snap.json").write_text(json.dumps(RuntimeConfigStore(tmp_path / "c.json").snapshot()))
    script = f"""
      import {{ readFileSync }} from "node:fs";
      const configSnapshot = JSON.parse(readFileSync(process.argv[2])), schema = configSnapshot.schema, draftValues = configSnapshot.values;
      const {{ renderKeystoneAndComposePanelHtml }} = await import(process.argv[1]);
      console.log({call});
    """
    node = [shutil.which("node") or "node", "--input-type=module", "-e", script, (root / "studio/config_reflection_ui.js").as_uri()]
    out = subprocess.run([*node, str(tmp_path / "snap.json")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and 'id="cfg-field-compile_on_save"' in out.stdout and "Get saved files ready at once" in out.stdout, out.stderr


# --- kvdeck chat ---


@pytest.fixture
def told_rooms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HeliosAdapter, "metrics", lambda self: {n: int(v) for n, v in (line.split() for line in METRICS.splitlines())})


@pytest.fixture
def chat(ws: Path, serve: Any, told_rooms: None, tmp_path: Path, monkeypatch: Any) -> Iterator[Any]:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (ws / "secret.py").write_text("PASSWORD = 4242\n" + source(B, 5))
    RuntimeConfigStore(workspace_config_path(ws)).update({"compile_on_save": "all"})
    engine, url = serve()
    rt: Any = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False)
    rt.engine = engine
    with rt.repairs.working():
        for name in NAMES:
            rt.tools.read(name)
        list(rt.run_turn("What is hidden_size?"))
    time.sleep(0.5)
    engine.extracts.clear()
    yield rt
    rt.close()


def stored(rt: Any) -> list[str]:
    return [e["body_text"].split("\n")[0].removeprefix("# FILE: ") for e in rt.engine.extracts]


def question(rt: Any) -> list[str]:
    with rt.repairs.working():
        return [ev["text"] for ev in rt.run_turn("What is hidden_size?") if ev["type"] == "card_full"]


def write(ws: Path, name: str, size: int) -> None:  # noqa: F811
    subprocess.run([sys.executable, "-c", f"open({name!r}, 'w').write({source(name, size)!r})"], cwd=ws, check=True)


def test_the_chat_does_it_too(chat: Any, ws: Path) -> None:  # noqa: F811
    write(ws, A, 99)
    assert until(lambda: stored(chat) == NAMES), stored(chat)
    assert all("hidden_size = 99" in e["primer_text"] for e in chat.engine.extracts[1:])
    chat.engine.extracts.clear()
    assert question(chat) == ["alpha.py: changed on disk, read again."] and not chat.engine.extracts
    assert question(chat) == []
    assert not chat.engine.refused


def test_the_chat_takes_the_ones_that_cannot_go_as_text_first(chat: Any, ws: Path, monkeypatch: Any) -> None:  # noqa: F811
    """The largest one alone brings the rest under the limit, so it comes first, as in Studio."""
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 30.0)
    from kvlink.join_table import estimate_tokens
    monkeypatch.setattr(HeliosAdapter, "reading_speed", lambda self: estimate_tokens(source(B, 1)) * 1.5)
    (ws / C).write_text(source(C, 5) + "".join(f"# {i} more of this file alone\n" for i in range(200)))
    question(chat)
    assert until(lambda: chat.repairs._timer is None or stored(chat)[-1:] == [C])
    chat.engine.extracts.clear()
    write(ws, A, 99)
    assert until(lambda: len(stored(chat)) == 3), stored(chat)
    assert stored(chat) == [A, C, B]


def test_the_chat_waits_for_a_line_that_is_being_answered(chat: Any, ws: Path) -> None:  # noqa: F811
    with chat.repairs.working():
        write(ws, A, 99)
        time.sleep(0.6)
        assert stored(chat) == []
        with pytest.raises(on_save.NotNow):  # the line came between the look and the file
            chat.saved.read_saved_files([A])
        assert stored(chat) == []
    assert until(lambda: stored(chat) == NAMES)


def test_a_file_that_is_hidden_by_now_is_not_read_by_the_chat(chat: Any, ws: Path) -> None:  # noqa: F811
    rules = ws / ".kvstudio" / "guardrails.json"
    rules.parent.mkdir(exist_ok=True)
    rules.write_text(json.dumps({"rules": [{"pattern": A, "mode": "deny"}]}))
    assert not chat.tools.may_refresh(A)
    write(ws, A, 4242)
    time.sleep(0.8)
    assert "4242" not in json.dumps(chat.engine.extracts) and A in chat._mounted  # the question takes it out and says why
    question(chat)
    assert "4242" not in json.dumps([chat.engine.extracts, chat.engine.chats]) and A not in chat._mounted


@pytest.mark.parametrize("why", ["others", "waiting", "full", "a cut"])
def test_the_chat_leaves_it_to_the_question(chat: Any, ws: Path, monkeypatch: Any, why: str) -> None:  # noqa: F811
    said = chat.adapter.metrics()
    more = {"others": {"flare_active_requests": 4}, "waiting": {"flare_pending_requests": 1}, "full": {"flare_free_kv_pages": 10}}
    monkeypatch.setattr(chat.adapter, "metrics", lambda: {**said, **more.get(why, {})})
    if why == "a cut":  # something was cut out since: the question loads again what was made before
        monkeypatch.setattr(chat, "_before_a_cut", lambda handle: True)
    write(ws, A, 99)
    time.sleep(0.6)
    assert stored(chat) == []


def test_a_hidden_file_that_gets_the_name_of_a_loaded_one(chat: Any, ws: Path) -> None:  # noqa: F811
    rules = ws / ".kvstudio" / "guardrails.json"
    rules.parent.mkdir(exist_ok=True)
    rules.write_text(json.dumps({"rules": [{"pattern": "secret.py", "mode": "deny"}]}))
    os.replace(ws / "secret.py", ws / B)
    time.sleep(0.8)
    question(chat)
    assert "4242" not in json.dumps([chat.engine.extracts, chat.engine.chats])


def test_a_loaded_part_of_a_file_is_left_to_the_question(chat: Any, ws: Path) -> None:  # noqa: F811
    with chat.repairs.working():
        chat.mount_file_text(f"{A}::Config", chat.ast_index.extract_surgical_slice(A, source(A, 7), "Config")["text"])
    assert f"{A}::Config" in chat._mounted
    time.sleep(0.5)
    chat.engine.extracts.clear()
    write(ws, A, 99)
    time.sleep(0.6)
    assert stored(chat) == [] and f"{A}::Config" in chat._mounted
    question(chat)
    assert "hidden_size = 99" in json.dumps(chat.engine.extracts)


def test_a_branch_without_a_file_and_back_in_the_chat(chat: Any, ws: Path) -> None:  # noqa: F811
    run = lambda *a: subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *a], cwd=ws, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("add", *NAMES)
    run("commit", "-qm", "a")
    question(chat)  # it knows of .git from here on
    run("switch", "-qc", "b")
    run("rm", "-q", A)
    run("commit", "-qm", "b")
    assert until(lambda: chat._mounted == [B, C])
    run("switch", "-q", "-")
    assert until(lambda: set(chat._mounted) == set(NAMES))
    time.sleep(0.6)
    chat.engine.extracts.clear()
    assert question(chat) == [] and "file_gone" not in str(chat.engine.chats[-1])
    assert set(chat.engine.fronts()) == set(NAMES)


def test_a_real_chat_in_a_real_terminal_process(ws: Path, tmp_path: Path) -> None:  # noqa: F811
    """Nothing is typed after the save."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    engine = Engine()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def say(self, code: int, raw: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/metrics":
                return self.say(200, METRICS.encode(), "text/plain")
            if self.path == "/v1/models":
                return self.say(200, json.dumps({"data": [{"id": "qwen4", "flare": {"core_parameters": {"steering_scale": 0.0}}}]}).encode())
            if self.path == "/v1/kv/bricks":
                return self.say(200, json.dumps({"bricks": [{"brick_id": h, "tier": "vram", "vram_bytes": 1, "n_tokens": 1, "n_pages": 1} for h in engine.held]}).encode())
            self.say(404, b"{}")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path != "/v1/chat/completions":
                code, obj = engine.post(self.path, body)
                return self.say(code, json.dumps(obj).encode())
            engine.chats.append(body)
            self.say(200, b'data: {"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n', "text/event-stream")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    RuntimeConfigStore(workspace_config_path(ws, tmp_path / "state")).update({"compile_on_save": "all"})
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    p = subprocess.Popen(
        [sys.executable, "-m", "kvlink.os_core", "chat", "--workspace", str(ws), "--backend", url, "--sidecar", url, "--no-canary", "--no-tui"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=Path(__file__).resolve().parents[1], env={**os.environ, "HOME": str(tmp_path / "home"), "KVLINK_STATE_DIR": str(tmp_path / "state")},
    )
    try:
        assert p.stdin
        p.stdin.write("".join(f"/mount {n}\n" for n in NAMES) + "What is hidden_size?\n")
        p.stdin.flush()
        assert until(lambda: engine.chats, 60)
        # it listens as soon as the answer is through; a save before that is left to the question
        assert until(lambda: any(re.search("^(inotify|fanotify)", f.read_text(), re.M) for f in Path(f"/proc/{p.pid}/fdinfo").iterdir() if f.exists()), 60)
        engine.extracts.clear()
        write(ws, A, 99)
        assert until(lambda: len(engine.extracts) == 3, 20), [e["body_text"][:40] for e in engine.extracts]
        assert all("hidden_size = 99" in e["primer_text"] for e in engine.extracts[1:])
        out, _ = p.communicate("What is hidden_size?\n/quit\n", timeout=60)
        assert "alpha.py: changed on disk, read again." in out and len(engine.extracts) == 3
    finally:
        p.kill()
        srv.shutdown()
        srv.server_close()

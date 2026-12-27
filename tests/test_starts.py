"""How KVDeck learns to start a model server: from the person's file, or by looking at one that runs. With small real programs."""
from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import servers, starts
from kvlink.studio.runs_later import runs_later
from kvlink.studio.starts import NoStart, from_words

pytestmark = pytest.mark.skipif(not starts.possible(), reason="needs /proc")


def _own_ports() -> Iterator[int]:
    """Ports that no other test run on this computer takes, and that the system gives to nobody by itself. A name of a socket is held until the run ends."""
    for part in range(300):
        claim = socket.socket(socket.AF_UNIX)
        try:
            claim.bind(f"\0kvdeck-tests-ports-{part}")
        except OSError:
            claim.close()
            continue
        _claims.append(claim)
        yield from range(12000 + part * 60, 12060 + part * 60)
    raise AssertionError("no ports left")


_claims: list[socket.socket] = []
_ports = _own_ports()


def free_port() -> int:
    return next(p for p in _ports if not starts.listened(f"http://127.0.0.1:{p}"))


def until(what: Callable[[], Any], seconds: float = 30.0) -> Any:
    end = time.monotonic() + seconds
    while not (got := what()):
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.02)
    return got


@pytest.fixture()
def program(tmp_path: Path) -> Path:
    """The small server, under the name of a real one."""
    folder = tmp_path / "engine"
    folder.mkdir()
    file = folder / "llama-server"
    file.write_text(f"#!{sys.executable}\n" + (Path(__file__).with_name("small_server.py")).read_text(encoding="utf-8"), encoding="utf-8")
    file.chmod(0o755)
    return file


@pytest.fixture()
def run() -> Iterator[Callable[..., subprocess.Popen[bytes]]]:
    """Starts a program as a person would, and ends it after the test."""
    all_of_them: list[subprocess.Popen[bytes]] = []

    def go(*words: Any, **more: Any) -> subprocess.Popen[bytes]:
        all_of_them.append(subprocess.Popen([str(w) for w in words], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, **more))
        return all_of_them[-1]

    yield go
    for p in all_of_them:
        p.kill()
        p.wait()


@pytest.fixture()
def known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], servers.Known]:
    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "kvdeck" / "servers.json")
    return servers.Known


def at(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def rows(k: servers.Known) -> dict[str, str]:
    return {r["model_id"]: servers.about(r) for r in k.rows()[0]}


# --- seen while it runs ---


def test_a_server_that_was_seen_can_be_loaded_when_it_is_off(program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    p = run("./llama-server", "--port", port, "--model", "one", cwd=program.parent, env={**os.environ, "CUDA_VISIBLE_DEVICES": "3", "HF_TOKEN": "hf_x"})
    until(lambda: k.ask(at(port)).names)
    assert rows(k) == {"one": "runs, files go along as text, takes 32,768 tokens"}
    p.kill()
    p.wait()
    later = known()  # another KVDeck, after a restart
    later.look()
    [row], _ = later.rows()
    assert servers.about(row) == "can be loaded" and "start" not in row  # the list goes to agents too
    start = later.start_of(row["id"])
    assert start.words[1:] == (str(program.parent / "llama-server"), "--port", str(port), "--model", "one") or start.words[1:] == ("./llama-server", "--port", str(port), "--model", "one")
    assert start.folder == str(program.parent) and ("CUDA_VISIBLE_DEVICES", "3") in start.env
    noted = (servers.settings_file().parent / "starts.json")
    assert "hf_x" not in noted.read_text() and stat.S_IMODE(noted.stat().st_mode) == 0o600
    assert not later.starts.confirmed(start)  # a note is no permission


def test_the_python_of_an_environment_is_noted_as_it_was_typed(tmp_path: Path, program: Path, run: Any, known: Any) -> None:
    (tmp_path / "v" / "bin").mkdir(parents=True)
    (tmp_path / "v" / "bin" / "python").symlink_to(os.path.realpath(sys.executable))
    port, k = free_port(), known()
    run("./v/bin/python", program, "--port", port, cwd=tmp_path)
    until(lambda: k.ask(at(port)).names)
    [(_, _, _, start)] = k.starts.seen()
    assert start.words[0] == str(tmp_path / "v" / "bin" / "python")


def test_signs_that_hide_something_are_written_out() -> None:
    start = starts.Start(("/x", "a\x1b[8m\u202eb\nc\u200b", "\udcff"), "/f")
    assert start.shown() == "cd /f\n/x 'a\\x1b[8m\\u202eb\\nc\\u200b' '\\udcff'" and start.shown().encode()


def test_what_stands_in_quotes_means_itself() -> None:
    assert from_words("/x --stop ';' --say '$5 & more' \"a|b\"").words[1:] == ("--stop", ";", "--say", "$5 & more", "a|b")


def test_a_file_that_comes_into_a_folder_of_path_later_is_another_command(program: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: Any) -> None:
    early = tmp_path / "project" / ".venv" / "bin"
    early.mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{early}{os.pathsep}{program.parent}{os.pathsep}{os.environ['PATH']}")
    k, before = known(), from_words("llama-server --port 9")
    k.starts.confirm(before)
    assert before.words[0] == str(program)
    shutil.copy(program, early / "llama-server")
    after = from_words("llama-server --port 9")
    assert before.program == str(program) and after.words[0] == str(early / "llama-server") and not k.starts.confirmed(after)


def test_a_module_is_not_looked_for_in_the_folder_of_the_project(tmp_path: Path, run: Any, known: Any) -> None:
    site, project, port, k = tmp_path / "site", tmp_path / "project", free_port(), known()
    site.mkdir()
    project.mkdir()
    shutil.copy(Path(__file__).with_name("small_server.py"), site / "vllm.py")
    (project / "vllm.py").symlink_to(site / "vllm.py")
    run(sys.executable, "-m", "vllm", "--port", port, cwd=project)
    until(lambda: k.ask(at(port)).names)
    [(_, _, _, start)] = k.starts.seen()
    assert start.place == str(Path.home())


def test_an_empty_last_word_stays(program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    run(program, "--port", port, "--says", "")
    until(lambda: k.ask(at(port)).names)
    assert k.starts.seen()[0][3].words[-2:] == ("--says", "")


@pytest.mark.parametrize("words, is_it", [("/x/flare run", True), ("/x/flare-head-AB run", True), ("/x/cloudflared tunnel", False), ("python3 test_flare_speed.py", False), ("python -u -m vllm.entrypoints.openai.api_server", True),
                                          ("/v/bin/python /v/bin/vllm serve", True), ("ssh -L 8010:x:8010 vllm", False), ("python -c vllm", False)])
def test_what_is_known_as_a_model_server(words: str, is_it: bool) -> None:
    assert starts._is_server(words.split()) is is_it


def test_wrong_values_in_the_note_break_nothing(known: Any) -> None:
    file = servers.settings_file().with_name("starts.json")
    file.parent.mkdir(parents=True)
    start = from_words("/x")
    good = {"address": at(9), "model": "m", "adapter": "openai", "words": ["/x"], "folder": "", "env": [], "files": []}
    for wrong in ({"address": "nonsense"}, {"env": [1]}, {"words": 3}, {"adapter": "x"}, {"words": []}):
        file.write_text(json.dumps({"seen": [{**good, **wrong}, 7, None], "commands": {start.key: {"confirmed": "yes", "seconds": "x", "cards": [1], "memory": None}}}))
        assert known().rows()[0] == [] and known().starts.last(start) == {"confirmed": "yes", "cards": {}}
        known().starts.confirm(start)


@pytest.mark.parametrize("more", [["--api-key", "abc"], ["--api-key=abc"], ["--dangerously-approve-key", "f0"], ["--dangerously-approve-key=f0"]])
def test_a_command_with_a_key_or_an_approval_is_not_noted(more: list[str], program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    run(program, "--port", port, *more)
    until(lambda: starts.server_at(at(port)))
    k.ask(at(port))
    assert k.starts.seen() == [] and starts.start_of(starts.server_at(at(port))) is None


def test_a_key_in_the_environment_of_the_server_is_not_noted(program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    run(program, "--port", port, env={**os.environ, "LLAMA_API_KEY": "abc"})
    until(lambda: k.ask(at(port)).names)
    assert k.starts.seen() == []


def test_who_only_passes_on_is_not_taken_for_the_server(tmp_path: Path, program: Path, run: Any, known: Any) -> None:
    """As with `ssh -L` or `socat`: loading the model later would only open a tunnel."""
    port, front, k = free_port(), free_port(), known()
    run(program, "--port", port)
    tunnel = tmp_path / "tunnel.py"
    tunnel.write_text("""import socket, sys, threading
s = socket.create_server(("127.0.0.1", int(sys.argv[1])))
def one(a, b):
    while d := a.recv(9999): b.sendall(d)
    b.close()
while True:
    a, _ = s.accept(); b = socket.create_connection(("127.0.0.1", int(sys.argv[2])))
    [threading.Thread(target=one, args=x, daemon=True).start() for x in ((a, b), (b, a))]
""")
    run(sys.executable, tunnel, front, port)
    until(lambda: k.ask(at(port)).names and k.ask(at(front)).names)
    assert [address for address, *_ in k.starts.seen()] == [at(port)] and starts.server_at(at(front)) is None


def test_a_program_that_calls_itself_something_else_is_not_noted(program: Path, run: Any, known: Any) -> None:
    """Else the program of that name would be started later."""
    port, k = free_port(), known()
    shutil.copy(program, program.with_name("flare"))
    run(program.with_name("flare"), program, "--port", port, executable=sys.executable)
    until(lambda: k.ask(at(port)).names)
    assert k.starts.seen() == []


def test_ollama_changes_its_models_itself(program: Path, run: Any, known: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copy(program, program.with_name("ollama"))
    port, k = free_port(), known()
    monkeypatch.setattr(starts, "cards_of", lambda pids: {"card": 5})  # its helper holds a card
    run(program.with_name("ollama"), "--port", port)
    until(lambda: k.ask(at(port)).names)
    assert k.starts.seen() == [] and starts.changes_itself(at(port))


def test_the_same_port_with_two_models(program: Path, run: Any, known: Any) -> None:
    """The README's way: one server ended, the next one started at the same port."""
    port, k = free_port(), known()
    for model in ("one", "two"):
        p = run(program, "--port", port, "--model", model)
        until(lambda: k.ask(at(port)).names == (model,))
        if model == "one":
            p.kill()
            p.wait()
    assert rows(k) == {"two": "runs, files go along as text, takes 32,768 tokens", "one": "can be loaded"}


def test_a_changed_command_has_to_be_confirmed_again(program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    for more in ([], ["--loads", "0.01"]):
        p = run(program, "--port", port, *more)
        until(lambda: k.ask(at(port)).names)
        [(_, _, _, start)] = k.starts.seen()
        assert not k.starts.confirmed(start)
        k.starts.confirm(start)
        assert known().starts.confirmed(start)
        p.kill()
        p.wait()


def test_a_note_that_cannot_be_read_is_begun_anew(known: Any) -> None:
    file = servers.settings_file().with_name("starts.json")
    file.parent.mkdir(parents=True)
    for broken in ("{", "[]", '{"seen": 3, "commands": {}}', '{"seen": [{"address": 1}], "commands": {}}'):
        file.write_text(broken)
        assert known().starts.seen() == []
        known().starts.confirm(from_words("x"))
        assert known().starts.confirmed(from_words("x"))


# --- the person's own file ---


def write(said: dict[str, Any]) -> None:
    servers.settings_file().parent.mkdir(parents=True, exist_ok=True)
    servers.settings_file().write_text(json.dumps(said))


def test_a_start_in_the_settings_file(program: Path, known: Any) -> None:
    write({"servers": [{"address": at(9), "model": "one", "start": f"CUDA_VISIBLE_DEVICES=1 '{program}' --port 9"}]})
    before = servers.settings_file().read_bytes()
    k = known()
    k.look()
    [row], trouble = k.rows()
    start = k.start_of(row["id"])
    assert not trouble and servers.about(row) == "can be loaded" and start.words == (str(program), "--port", "9") and start.env == (("CUDA_VISIBLE_DEVICES", "1"),)
    assert start.place == str(Path.home())  # not the project
    k.starts.confirm(start)
    assert servers.settings_file().read_bytes() == before


def test_another_model_at_the_same_address_does_not_hide_it(program: Path, run: Any, known: Any) -> None:
    port, k = free_port(), known()
    write({"servers": [{"address": at(port), "model": "mine", "start": f"{program} --port {port} --model mine"}]})
    run(program, "--port", port, "--model", "other")
    until(lambda: k.ask(at(port)).names)
    assert rows(k) == {"mine": "can be loaded", "other": "runs, files go along as text, takes 32,768 tokens"}


@pytest.mark.parametrize("line, says", [
    ("docker run vllm", "Start it yourself"), ("/usr/bin/sudo flare run x", "sudo"), ("flare run x --dangerously-accept-publisher=y", "once at the terminal"),
    ("flare run x && echo", "without a shell"), ("flare run x >log", "without a shell"), ("flare run x 2>/dev/null", "without a shell"), ("flare run x;", "without a shell"),
    ("flare run `id`", "without a shell"), ("flare run --m=$HOME/x", "without a shell"), ('flare run "$HOME/x"', "without a shell"), ("'' run", "no program"),
    ("A='--dangerously-approve-key f0' flare run x", "once at the terminal"), ("flare run $HOME/x", "without a shell"), ("A=1", "no program"), ("flare 'run", "cannot be read"), (7, "one line")])
def test_what_cannot_be_a_start(line: Any, says: str, known: Any) -> None:
    write({"servers": [{"address": at(9), "model": "one", "start": line}]})
    [row], trouble = known().rows()
    assert says in trouble and "can_load" not in row  # the server itself stays in the list


def test_no_start_for_another_computer(known: Any) -> None:
    write({"servers": [{"address": "http://192.168.1.20:8000", "model": "one", "start": "flare run x"}]})
    [row], trouble = known().rows()
    assert "only start servers on this computer" in trouble and "can_load" not in row


def test_what_is_not_there_any_more(tmp_path: Path, program: Path) -> None:
    model = tmp_path / "a.gguf"
    model.touch()
    start = from_words(["~/llama-server".replace("~", str(program.parent)), "-m", str(model), "--port", "9"])
    assert start.missing() == ""
    model.rename(tmp_path / "b.gguf")
    assert start.missing() == f"{model} is not there any more"
    assert from_words([str(program), f"--model={model}"]).missing() == f"{model} is not there any more"
    program.rename(program.with_name("moved"))
    assert start.missing() == f"{program} is not there any more, or may not be run"
    script = tmp_path / "start"
    script.write_text("flare run x\n")
    script.chmod(0o755)
    assert "without a first line that says what runs it" in from_words(str(script)).missing()


def test_keys_are_covered_and_do_not_go_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    words = ["/x", "--api-key", "a b' c", "--hf-token=d e", "HF_TOKEN=ghi", "-hft", "hf_1", "http://me:pw1@h/?token=t1&n=1", "--mtp-draft-tokens", "7", "--publisher-keys", "p.json", "/w/key=/v.py", "--eos-token", "x"]
    assert starts.Start(tuple(words), "/f", (("VLLM_API_KEY", "v1"),)).shown() == (
        "cd /f\nVLLM_API_KEY=••• /x --api-key ••• --hf-token=••• HF_TOKEN=••• -hft ••• http://me:•••@h/?token=•••&n=1 --mtp-draft-tokens 7 --publisher-keys p.json /w/key=/v.py --eos-token x")
    for line in ("{'api_key': ['K1']}", '{"api_key": "K1"}', "Authorization: Bearer K1", "API key: K1", "args: Namespace(api_key=['K0', 'K1'], port=1)", "using API key K1", '--x \'{"token": "K1"}\'', "--api-key K1 x", "HF_TOKEN=K1", "https://me:K1@h"):
        assert "K1" not in starts.covered(line) and "•••" in starts.covered(line), line
    assert starts.covered("token 5 of 7, publisher key requires review") == "token 5 of 7, publisher key requires review"
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "KVDECK_MASTER_KEY", "KVLINK_STATE_DIR", "HF_TOKEN", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "v")
    env = from_words("x").surroundings()
    assert not env.keys() & {"OPENAI_API_KEY", "GOOGLE_API_KEY", "KVDECK_MASTER_KEY", "KVLINK_STATE_DIR"} and env["HF_TOKEN"] == env["CUDA_VISIBLE_DEVICES"] == "v"
    assert "CUDA_VISIBLE_DEVICES" not in starts.Start(("x",), seen=True).surroundings()  # it ran without it


def test_an_agent_has_to_ask_before_it_writes_these_files() -> None:
    assert runs_later([".config/kvdeck/starts.json"]) and runs_later([".config/kvdeck/servers.json"]) and runs_later([".local/state/kvlink/local_servers/x.json"])

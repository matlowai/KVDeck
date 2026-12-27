"""What somebody meets on the first run: no server yet, an installed package, help texts, the version."""
from __future__ import annotations

import ast
import io
import re
import socket
import urllib.error
from pathlib import Path

import pytest

import kvlink
from kvlink.os_core import backend_discovery as discovery, cli
from kvlink.os_core.backend_discovery import backend_down_message, backend_error_message
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.hardware import LOCAL_BACKEND_PROBES

ROOT = Path(__file__).resolve().parents[1]


def nobody_there() -> str:
    """A loopback address where nothing listens."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_chat_without_a_server_says_what_was_tried_and_what_to_start(tmp_path: Path) -> None:
    url, out = nobody_there(), io.StringIO()
    rc = cli.main(["chat", "--workspace", str(tmp_path), "--backend", url], stdout=out, stdin=io.StringIO())
    assert rc == 2
    assert f"Tried {url} and no model server answered." in out.getvalue()
    assert "Start one first" in out.getvalue()


def test_pi_without_a_server_says_the_same(tmp_path: Path) -> None:
    url, out = nobody_there(), io.StringIO()
    rc = cli.run_pi_launcher(["--workspace", str(tmp_path), "--backend", url, "--port", url.rsplit(":", 1)[1]], stdout=out)
    assert rc == 2
    assert f"Tried {url}" in out.getvalue()


@pytest.mark.parametrize(
    "argv",
    [
        ["chat", "--allow-offline", "-p", "hello"],
        ["--adapter", "openai", "-p", "hello"],
        ["-p", "hello"],  # the default adapter
        ["--adapter", "openai", "--no-agent-loop", "-p", "hello"],
    ],
)
def test_one_shot_without_a_server_ends_in_two_sentences(tmp_path: Path, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    url, out = nobody_there(), io.StringIO()
    where = ["--workspace", str(tmp_path), "--backend", url]
    args = [argv[0], *where, *argv[1:]] if argv[0] == "chat" else [*where, *argv]
    rc = cli.main([*args], stdout=out, stdin=io.StringIO())
    said = capsys.readouterr().err
    assert rc == 2 and out.getvalue() == "", out.getvalue()  # a script would take it for the answer
    assert f"Tried {url} and no model server answered." in said and "Traceback" not in said


def test_interactive_chat_stays_open_when_the_server_is_missing(tmp_path: Path) -> None:
    url, out = nobody_there(), io.StringIO()
    rc = cli.main(
        ["--workspace", str(tmp_path), "--backend", url, "--adapter", "openai", "--no-tui"],
        stdout=out,
        stdin=io.StringIO("hello\nhello again\n/quit\n"),
    )
    assert rc == 0
    assert out.getvalue().count("no model server answered") == 2
    assert "Goodbye" in out.getvalue()


def test_a_server_that_refuses_is_not_called_missing() -> None:
    exc = urllib.error.HTTPError("http://x", 404, "Not Found", None, None)
    wrapped = RuntimeError("Helios /v1/kv/extract failed (404): {'error': 'nope'}")
    for refused in (exc, wrapped):
        message = backend_error_message("http://127.0.0.1:8080", refused)
        assert "answered HTTP 404" in message and "--adapter openai" in message
    for other in (RuntimeError("something else"), FileNotFoundError("notes.txt")):
        assert backend_error_message("http://127.0.0.1:8080", other) is None
    assert "11434" in backend_down_message("", auto=True)


def test_pi_extension_is_found_and_packaged() -> None:
    assert (cli._default_pi_extension_path() / "index.ts").is_file()
    toml = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"kvlink._pi_extension" = "pi_extension"' in toml


def test_no_help_text_has_a_bare_percent_sign() -> None:
    """argparse reads help texts as format strings; a bare % stops the program (on 3.14 before it even parses)."""
    bad = []
    for path in (ROOT / "kvlink").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.keyword) and node.arg == "help" and isinstance(node.value, ast.Constant):
                if "%" in re.sub(r"%%|%\(\w+\)[sdr]", "", str(node.value.value)):
                    bad.append(f"{path.name}:{node.value.lineno}")
    assert not bad


def test_missing_daemon_is_said_in_words(tmp_path: Path) -> None:
    from kvlink.client import KVLinkDaemonClient

    with pytest.raises(FileNotFoundError, match="build_daemon.sh"):
        KVLinkDaemonClient(daemon_bin=str(tmp_path / "kvlink-daemon"))


def test_the_package_states_one_version() -> None:
    """The package, its metadata and the citation file agree. The release named on the front pages is not checked."""
    for name, pattern in (("pyproject.toml", r'^version = "([\d.]+)"'), ("CITATION.cff", r'^version: "([\d.]+)"')):
        found = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"), re.M)
        assert found and found.group(1) == kvlink.__version__, (name, found and found.group(1))
    server = (ROOT / "kvlink" / "server.py").read_text(encoding="utf-8")
    assert '"version": __version__' in server


@pytest.mark.parametrize("command", [[], ["chat"]])
def test_both_commands_look_at_the_same_places(tmp_path: Path, command: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """`kvdeck` looked only at 8010, where the README starts our server, and `kvdeck chat` everywhere else."""
    looked: list[str] = []

    def nobody(url: str, **_: object) -> discovery.DiscoveredBackend:
        looked.append(url)
        return discovery.DiscoveredBackend(url=url, kind="unreachable", tier="text_api", reachable=False)

    monkeypatch.delenv("KVDECK_BACKEND_URL", raising=False)
    monkeypatch.setattr(discovery, "probe_backend", nobody)
    monkeypatch.setattr(OpenAIFallbackAdapter, "_open", lambda *_, **__: (_ for _ in ()).throw(urllib.error.URLError("refused")))
    assert cli.main([*command, "--workspace", str(tmp_path), "-p", "hello"], stdout=io.StringIO(), stdin=io.StringIO()) == 2
    ports = [port for port, _, _ in discovery.STANDARD_LOCAL_BACKEND_PROBES]
    assert looked[: len(ports)] == [f"http://127.0.0.1:{port}" for port in ports] and ports[0] == 8010
    assert "Tried http://127.0.0.1:8010" in capsys.readouterr().err


def test_the_page_and_the_terminal_know_the_same_ports() -> None:
    assert {p["port"] for p in LOCAL_BACKEND_PROBES} <= {port for port, _, _ in discovery.STANDARD_LOCAL_BACKEND_PROBES}


def test_the_parts_of_the_readme_that_are_named_are_there() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    named = re.findall(r'"([A-Z][^"]+)"', discovery.START_A_SERVER_HINT)
    assert len(named) == 2 and all(re.search(rf"^#+ {re.escape(name)}$", readme, re.M) for name in named)

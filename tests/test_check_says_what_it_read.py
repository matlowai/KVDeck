"""`/check` reads all that fits into the second reader, names the rest, and never says PASS after a part. Without a second reader it says that no model has read anything."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from kvlink.os_core.red_teamer import NO_MODEL, run_blind_red_team_check, what_fits
from test_os_cuts import daemon, start, ws  # noqa: F401


class Reader(BaseHTTPRequestHandler):
    room, asked, refuses = 0, [], ""  # type: ignore[var-annotated]

    def _say(self, what: Any, status: int = 200) -> None:
        raw = json.dumps(what).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self._say({"object": "list", "data": [{"id": "m", "object": "model", **({"max_model_len": self.room} if self.room else {})}]})

    def do_POST(self) -> None:
        self.asked.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
        if self.refuses:
            return self._say({"error": {"message": self.refuses}}, 400)
        self._say({"choices": [{"finish_reason": "stop", "message": {"content": '{"verdict": "PASS", "findings": []}'}}]})

    def log_message(self, *_: Any) -> None:
        pass


@pytest.fixture
def reader() -> Iterator[str]:
    Reader.asked, Reader.room, Reader.refuses = [], 0, ""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Reader)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


FILES = {f"f{i}.py": f"# begins {i}\n" + "x = 1\n" * 3000 + f"# ends {i}\n" for i in range(6)}  # 18,000 letters each


def test_all_goes_along_if_there_is_room(reader: str) -> None:
    for room in (0, 1_000_000):  # 0: it does not say
        Reader.room = room
        text, left = what_fits(FILES, reader)
        assert left == [] and all(f"# ends {i}" in text for i in range(6))
        assert run_blind_red_team_check("s", text, sidecar_url=reader).partly(left).verdict == "PASS"
        assert "# ends 5" in Reader.asked.pop()


def test_what_does_not_fit_is_named_and_it_is_no_pass(reader: str) -> None:
    Reader.room = 65_536 + 2_000 + 15_000  # 45,000 letters: two files
    text, left = what_fits({**FILES, "small.py": "y = 1\n"}, reader)
    assert left == ["f2.py", "f3.py", "f4.py", "f5.py"] and "# ends 1" in text and "# begins 2" not in text and "y = 1" in text
    rep = run_blind_red_team_check("s", text, sidecar_url=reader).partly(left)
    assert rep.ok and rep.verdict == "WARN" and "f2.py, f3.py, f4.py, f5.py" in rep.format_summary() and "Not read" in rep.format_summary()


def test_one_large_file_is_read_from_its_beginning(reader: str) -> None:
    Reader.room = 65_536 + 2_000 + 3_000
    text, left = what_fits({"f0.py": FILES["f0.py"]}, reader)
    assert left == ["f0.py"] and "# begins 0" in text and "# ends 0" not in text and len(text) < 9_400
    assert run_blind_red_team_check("s", text, sidecar_url=reader).partly(left).verdict == "WARN"


def test_letters_that_are_tokens_themselves_count_as_such(reader: str) -> None:
    """117,000 of them went to a server with room for 63,000, which refused all of it."""
    Reader.room = 131_072
    text, left = what_fits({"b.md": ("\u3042" * 99 + "\n") * 1170}, reader)
    assert left == ["b.md"] and text.count("\u3042") <= 131_072 - 65_536 - 2_000 and text.count("\u3042") > 60_000


def test_too_long_is_told_as_too_long(reader: str) -> None:
    Reader.refuses = "This model's maximum context length is 131072 tokens. However, you requested 700000 tokens."
    said = run_blind_red_team_check("s", "a = 1\n", sidecar_url=reader)
    assert said.verdict == "FAIL" and "longer than the second model takes" in said.findings[0].fix
    Reader.refuses = "response_format is not supported"
    assert "json_schema" in run_blind_red_team_check("s", "a = 1\n", sidecar_url=reader).findings[0].fix


def test_the_command_reads_more_than_four_files(ws: Any, start: Any, reader: str) -> None:  # noqa: F811
    for name, text in FILES.items():
        (ws / name).write_text(text)
    rt = start(ws)
    for name in FILES:
        assert rt.handle_slash_command(f"/mount {name}")["ok"]
    rt.offline, rt.sidecar_url = False, reader
    said = rt.handle_slash_command("/check")
    assert said["verdict"] == "PASS" and all(f"# ends {i}" in Reader.asked[0] for i in range(6))
    Reader.room = 65_536 + 2_000 + 15_000
    said = rt.handle_slash_command("/check")
    assert said["verdict"] == "WARN" and "f5.py" in said["output"] and "Not read" in said["output"]
    assert daemon(rt).handle_check({"target": "f0.py", "sidecar_url": reader})["verdict"] == "PASS"
    Reader.room = 65_536 + 2_000 + 3_000
    assert daemon(rt).handle_check({"target": "f0.py", "sidecar_url": reader})["verdict"] == "WARN"


def test_without_a_second_reader_it_says_so(ws: Any, start: Any) -> None:  # noqa: F811
    rt = start(ws)
    (ws / "a.py").write_text("a = 1\n")
    rt.sidecar_url = None
    assert NO_MODEL in rt.handle_slash_command("/check a.py")["output"]
    assert NO_MODEL in daemon(rt).handle_check({"target": "a.py", "sidecar_url": None})["summary"]

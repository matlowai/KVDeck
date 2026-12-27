"""What a newcomer reads first: the lines in the terminal when Studio is up, `kvdeck --help`, and the `/` menu of the page."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.os_core.cli import build_arg_parser
from kvlink.studio import cloud_models
from kvlink.studio.server import started_text

ROOT = Path(__file__).resolve().parents[1]
LAB_WORDS = re.compile(r"RetconShear|SHY|SIGKV|KV-as-RAM|\bT[0-4]\b|Vault|KQL|01_soul|episodic|Yellow-Orb|CrossCheck|Sensor|sandbagging|seam|Two-Plane")


def test_the_address_of_the_page_stands_there_and_no_names_of_ours() -> None:
    up = started_text("http://127.0.0.1:8770", "/a/project", "http://127.0.0.1:8010", {"live": True, "model_id": "Qwen4"}, "helios", "loopback_echo")
    assert "http://127.0.0.1:8770/v2/" in up and "Qwen4" in up and "/a/project" in up
    assert not re.search(r"None|chimera|tutorial_audio|adapter|loopback|helios", up)
    assert "does not answer yet" in started_text("http://127.0.0.1:8770", "/a", "http://127.0.0.1:8010", {"live": False})
    assert "llama_cpp" in started_text("http://127.0.0.1:8770", "/a", "x", {"live": True}, adapter="llama_cpp")


def test_the_help_names_every_subcommand() -> None:
    text = build_arg_parser().format_help()
    assert all(f"kvdeck {name} " in text for name in ("chat", "mcp", "pi", "canary", "pack")) and "kvlink-studio" in text
    assert not LAB_WORDS.search(text.split("Subcommands:")[1])


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_menu_is_in_words_for_people() -> None:
    js = 'import { SLASH_COMMANDS } from "./studio_v2/modules/slash_commands.js"; console.log(JSON.stringify(SLASH_COMMANDS));'
    menu = json.loads(subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert len(menu) >= 17 and not [c for c in menu if LAB_WORDS.search(c["desc"]) or not c["desc"]]


def test_every_cloud_service_can_say_that_it_has_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for service in cloud_models.OFFICIAL_ADDRESSES:
        assert "https://" in str(cloud_models.no_key(service))
        monkeypatch.delenv(cloud_models.ADDRESS_VARIABLES.get(service, "NOTHING"), raising=False)
        assert cloud_models.usual_address(service) == cloud_models.OFFICIAL_ADDRESSES[service]

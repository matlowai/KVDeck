"""A person who works as root can compare agents in their project, and the pi that their terminal starts can be chosen."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvlink.studio import coding_ab, pi_bridge


def test_a_project_in_the_home_of_root(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/root")))
    with pytest.raises(OSError) as e:  # there is none here, or this computer does not let us look; KVDeck itself no longer refuses
        coding_ab.validate_project_dir("/root/no_such_project")
    assert "is denied." not in str(e.value)
    for closed in ("/root", "/root/.ssh", "/root/.aws/x", "/etc", "/proc/1"):
        with pytest.raises(PermissionError):
            coding_ab.validate_project_dir(closed)


def test_for_everybody_else_it_stays_closed():
    with pytest.raises(PermissionError, match="is denied."):
        coding_ab.validate_project_dir("/root/no_such_project")


def _pi(folder: Path) -> Path:
    base = folder / "pi-coding-agent"
    (base / "dist").mkdir(parents=True)
    (base / "package.json").write_text(json.dumps({"name": "@mariozechner/pi-coding-agent", "version": "1.9.0", "bin": {"pi": "dist/cli.js"}}))
    cli = base / "dist" / "cli.js"
    cli.write_text("#!/bin/sh\necho 1.9.0\n")
    cli.chmod(0o755)
    return cli


def test_the_pi_of_the_terminal_wherever_it_was_installed(tmp_path, monkeypatch):
    cli = _pi(tmp_path / "volta")
    on_path = tmp_path / "bin"
    on_path.mkdir()
    (on_path / "pi").symlink_to(cli)
    monkeypatch.setenv("PATH", f"{on_path}{os.pathsep}/usr/bin")
    assert pi_bridge.installed_pi(str(on_path / "pi")) == {"available": True, "path": str(cli), "version": "1.9.0"}
    with pytest.raises(ValueError, match="KVLINK_PI_ROOTS"):  # one that lies in a downloaded project
        pi_bridge.installed_pi(str(_pi(tmp_path / "downloaded")))

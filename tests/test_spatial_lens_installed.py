"""An installed package has the 3D memory view too."""

import shutil
import tomllib
from pathlib import Path

from kvlink.studio import server

ROOT = Path(__file__).resolve().parents[1]


def test_the_3d_view_is_packaged_and_found_when_installed(tmp_path, monkeypatch):
    tools = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    for package, patterns in tools["package-data"].items():
        if package.startswith("kvlink._spatial_lens_assets"):
            assert package in tools["packages"]
            top, _, sub = package.removeprefix("kvlink.").partition(".")
            for pattern in patterns:
                for found in (ROOT / tools["package-dir"][f"kvlink.{top}"] / sub).glob(pattern):
                    (tmp_path / "kvlink" / top / sub).mkdir(parents=True, exist_ok=True)
                    shutil.copy(found, tmp_path / "kvlink" / top / sub / found.name)
    monkeypatch.setattr(server, "__file__", str(tmp_path / "kvlink/studio/server.py"))
    view = server._spatial_lens_dir()
    assert view.is_relative_to(tmp_path)
    for needed in ("index.html", "app.js", "styles.css", "vendor/three.module.min.js", "vendor/three.core.min.js"):
        assert (view / needed).is_file(), needed

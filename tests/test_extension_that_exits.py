"""An extension that calls sys.exit() is an error of that extension, not the end of the whole program."""
from pathlib import Path

from kvlink.os_core.extensions import ExtensionManager


def test_the_others_still_load(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("import sys\nsys.exit(3)\n")
    (tmp_path / "b.py").write_text("import sys\ndef register(api): sys.exit()\n")
    (tmp_path / "c.py").write_text("def register(api): api.register_command('good', 'x', print)\n")
    got = ExtensionManager([tmp_path]).reload()
    assert got["commands"] == ["good"] and [Path(e["file"]).name for e in got["errors"]] == ["a.py", "b.py"]

"""An agent's own pin goes when it lets go of the file, and a folder is called a folder. A real Studio and connector, no model."""
from __future__ import annotations

from test_pilots import files, hide, person, world  # noqa: F401


def test_the_pin_of_an_agent_goes_with_its_file(world) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    assert c.tool("load", path="a.md")[0] and c.tool("pin", path="a.md")[0]
    ok, said, _ = c.tool("unload", path="a.md")
    assert ok and "is not loaded any more" in said and files(srv) == []


def test_the_pin_of_the_person_stays(world) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    c.tool("load", path="a.md")
    c.tool("pin", path="a.md")
    brick = next(b["id"] for b in srv.kernel.active_bricks if b.get("file") == "a.md")
    for on in (False, True):
        assert person(srv, "POST", "/api/studio/kv/pin", {"brick_id": brick, "pinned": on})[0] == 200
    c.tool("pin", path="a.md")  # it is pinned already, and that is still the person's
    c.tool("unload", path="a.md")
    assert files(srv) == ["a.md"]


def test_a_folder_is_called_a_folder(world) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    for tool in ("load", "read"):
        ok, why, _ = c.tool(tool, path="docs")
        assert not ok and "docs is a folder" in why and "docs/" in why
    assert "docs/b.md" in c.tool("list", name="docs/")[1]
    hide(srv.kernel, "docs/b.md")  # nothing in it may be seen, so there is no such folder
    assert "no such file" in c.tool("load", path="docs")[1]

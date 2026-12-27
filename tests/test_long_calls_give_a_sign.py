"""A call that takes long gives signs of life, so that programs with a time limit wait for it. A real Studio and connector, no model."""
from __future__ import annotations

from kvlink.studio import pilots
from test_pilot_rights import choose
from test_pilots import world  # noqa: F401


def test_a_long_command_gives_signs_of_life(world, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(pilots, "ALIVE_S", 0.1, raising=False)
    srv = world.studio()
    c = world.client("pi")
    c.tool("list")
    choose(srv, "session", "Pi")
    said = c.get(c.start("tools/call", {"name": "run_command", "arguments": {"command": "sleep 1.5"}, "_meta": {"progressToken": "p"}}))
    signs = [m["params"] for m in c.others if m.get("method") == "notifications/progress"]
    assert not said["result"]["isError"] and len(signs) >= 2 and all(s["progressToken"] == "p" and s["message"] for s in signs)
    assert [s["progress"] for s in signs] == sorted({s["progress"] for s in signs}), "each number is higher than the one before"
    c.others.clear()
    assert not c.get(c.start("tools/call", {"name": "run_command", "arguments": {"command": "sleep 0.5"}}))["result"]["isError"]
    assert not c.others, "who has not asked for them gets none"

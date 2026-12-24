"""A file that is hidden after it was loaded: its name is gone from the numbers that agents may read."""
from __future__ import annotations

import json

import pytest

from kvlink.studio.kernel import StudioKernel

from test_forgotten_text import Server
from test_hidden_from_models import by_tag, k, rule  # noqa: F401


@pytest.mark.parametrize("others", [["ash.md"], ["ash.md", "elm.md"]], ids=len)
def test_ids_with_the_name_of_a_hidden_file(k: StudioKernel, others: list[str]) -> None:
    for name in (*others, "secret_plan.md"):
        (k.workspace_root / name).write_text("The ash grows by the river.\n" * 60)
    server = Server()
    k.adapter._post = server.post  # type: ignore[attr-defined]
    raw = k.adapter.vram_map
    k.adapter.vram_map = lambda: {**raw(), "session_alloc": {"total_pages": 20, "brick_ids": list(server.held)}}  # type: ignore[method-assign]
    for name in (*others, "secret_plan.md"):
        k.mount_file(name)
    k.sync_kv()
    agent = k.resolve_view(None, actor="agent")

    def answers(view: object) -> dict[str, str]:
        return {"map": json.dumps(k.get_vram_map_snapshot(view=view)), "perf": json.dumps(k.get_perf_snapshot(view=view)),
                "state": json.dumps(k.get_state(view=view))}

    assert "ent_ash_md" in answers(agent)["perf"]
    (k.workspace_root / ".kvstudio").mkdir(exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["secret_plan.md"]}))
    for what, text in answers(agent).items():
        assert "secret_plan" not in text, what
    assert "ent_ash_md" in answers(agent)["perf"] and '"total_pages": 20' in answers(agent)["map"]
    person = answers(k.resolve_view(None, actor="human"))
    assert "secret_plan" in person["map"] and "secret_plan" in person["perf"]

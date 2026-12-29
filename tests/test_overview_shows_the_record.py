"""The overview shows the last lines of the record and counts the skins. Both were empty: the names that it asked for exist nowhere."""
from __future__ import annotations

from pathlib import Path

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_workspace_api import build_overview_snapshot
from kvlink.studio.guardrails import CallerView
from kvlink.studio.kernel import StudioKernel


def test_the_person_sees_the_record_and_an_agent_does_not(tmp_path: Path) -> None:
    (tmp_path / "ws").mkdir()
    k = StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), state_dir=tmp_path / "state")
    k.guardrails.record_audit("file_read", "agent", "secret/plan.md", "deny", "hidden")
    snap = build_overview_snapshot(k)
    # the record is one for all projects of a person, so another program can have written into it since
    assert ("file_read", "secret/plan.md (deny, agent: hidden)") in [(e["kind"], e["message"]) for e in snap["terminal"]["recent_logs"]]
    assert snap["plugins"]["skins_count"] == len(k.discover_skins()) > 0
    assert build_overview_snapshot(k, view=CallerView(principal="agent", view_id="agent"))["terminal"]["recent_logs"] == []

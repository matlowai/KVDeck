"""How much the coding agent keeps loaded: the fixed limits, and behind a switch the room of the connected server.

CPU only, the real kernel and agent loop, with a pretended server that keeps the books of its pages.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvlink.studio import adapters, full_card
from kvlink.studio import agent_policy as ap
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter
from test_on_save import until


class Server(FrontAdapter):
    supports_brick_ids = True

    def __init__(self) -> None:
        super().__init__()
        self.context, self.pages, self.others = 1_048_576, 55_872, 0  # what it says; pages that others hold
        self.held: dict[str, int] = {}
        self.lets_go = False  # of what the last request did not join, as the real adapter does
        self.sent: list[dict] = []
        self.steps: list[tuple[str, dict]] = []

    def health(self, *a, **k):
        return {"live": True, "ok": True, "model_id": "m", "max_model_len": self.context}

    def metrics(self):
        if not self.pages:
            return {}
        return {
            "flare_free_kv_pages": self.pages - self.others - sum(self.held.values()), "flare_kv_page_tokens": 64,
            "flare_cached_kv_pages_idle": 0, "flare_snapshot_capacity": 494, "flare_free_snapshots": 494 - len(self.held),
            "flare_snapshot_backing_pages": 92 * len(self.held),
        }

    def extract_brick(self, brick_id, body_text, *a, **k):
        out = super().extract_brick(brick_id, body_text, *a, **k)
        self.held[out["helios_brick_id"]] = len(body_text) // 256 + 1 + 92
        return out

    def offload_bricks(self, brick_ids, target="ram", **k):
        for i in brick_ids:
            self.held.pop(i, None)
        return {"ok": True, "result": {}}

    def stream_completion(self, *a, **k):
        self.sent.append({"messages": k["messages"], "bricks": list(k.get("brick_ids") or [])})
        if self.lets_go:
            self.held = {i: self.held[i] for i in self.sent[-1]["bricks"]}
        if self.steps:
            name, args = self.steps.pop(0)
            yield {"type": "content", "delta": "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"}
        else:
            yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ap, "ROOM_FROM_SERVER", True)
    (tmp_path / "ws").mkdir()
    made = StudioKernel(tmp_path / "ws", adapter=Server(), state_dir=tmp_path / "state")
    yield made
    made.close()


def load(k: StudioKernel, count: int, tokens: int, start: int = 0) -> list[str]:
    names = [f"f{i:02d}.py" for i in range(start, start + count)]
    with k.defer_kv_sync():
        for i, name in enumerate(names, start):
            line = f"value_{i} = {i}  # the ash of row {i} grows by the river\n"
            (k.workspace_root / name).write_text(line * (tokens * 4 // len(line)))
            k.mount_file(name)
    k.sync_kv(skip_mount=True)
    k._metrics_cache_ts = 0.0  # asked again
    return names


def loaded(k: StudioKernel) -> list[str]:
    return sorted(f for b in k.active_bricks for f in ([b["file"]] if b.get("file") else b.get("members") or []))


def ask(k: StudioKernel, *steps, **more) -> list[str]:
    """One request with these tool calls. Returns what was put aside."""
    k.adapter.steps, k.adapter.sent = list(steps), []
    k._metrics_cache_ts = 0.0
    events = list(k.run_coding_agent_turn("repair it", auto_approve_writes=True, **more))
    assert not [p for e, p in events if e == "error"]
    return [p["path"] for e, p in events if e == "context_relief" and p.get("freed_tokens")]


def opening(k: StudioKernel) -> str:
    return next(m["content"] for m in k.adapter.sent[-1]["messages"] if m["role"] == "user")


def test_with_the_switch_off_the_fixed_limits_hold(k, monkeypatch) -> None:
    monkeypatch.undo()
    assert ap.ROOM_FROM_SERVER is True
    monkeypatch.setattr(ap, "ROOM_FROM_SERVER", False)
    assert ap.CodingAgentRunner(k).policy.room is None and ap.CodingAgentRunner(k).n_ctx == ap.KVOS_CONTEXT_WINDOW
    load(k, 6, 9_000)
    policy = ap.KVOSPolicy(k, [])
    assert [r["path"] for r in policy.make_room()] == ["f00.py", "f01.py"] and policy.put_aside == []


def test_a_project_of_400_000_tokens_stays_and_the_talk_is_not_folded(k) -> None:
    names = load(k, 20, 20_000)
    assert ask(k, ("read_file", {"path": names[0]}), ("read_file", {"path": names[1]})) == []
    assert loaded(k) == names
    assert [len(s["bricks"]) for s in k.adapter.sent] == [21, 21, 21]
    assert [len(s["messages"]) for s in k.adapter.sent] == [1, 3, 5] and k.adapter.sent[0]["messages"][0] == k.adapter.sent[2]["messages"][0]


@pytest.mark.parametrize("silent", ["context", "pages"])
def test_a_server_that_does_not_say_gets_the_fixed_limits(k, silent) -> None:
    setattr(k.adapter, silent, 0)
    load(k, 6, 9_000)
    assert ask(k) == ["f00.py", "f01.py"]


def test_only_as_many_leave_as_must_and_the_longest_unused_first(k) -> None:
    names = load(k, 12, 12_800)  # each 200 pages, 92 for its state, and 200 for the copy in line
    ask(k, ("read_file", {"path": "f00.py"}))
    assert until(lambda: not k._to_store and not k.in_the_way())  # what is stored after an answer takes pages too
    server = k.adapter
    server.others = server.pages - sum(server.held.values()) - (4_096 + full_card.SPARE_PAGES + 12 * 201 - 900)  # about 900 pages too few
    assert ask(k) == ["f01.py", "f02.py"]
    assert loaded(k) == [n for n in names if n not in ("f01.py", "f02.py")]
    assert "PUT ASIDE" in opening(k) and "f01.py; f02.py\n" in opening(k)


def test_what_was_just_asked_for_or_edited_never_leaves(k) -> None:
    load(k, 6, 12_800)
    k.adapter.others = 10 ** 6  # no room at all
    policy = ap.KVOSPolicy(k, [], room_ctx=1_048_576)
    policy._turn_borrows, policy._mut_borrows = {"f00.py"}, ["f01.py"]
    assert [r["path"] for r in policy.make_room()] == ["f02.py", "f03.py"]
    assert loaded(k) == ["f00.py", "f01.py", "f04.py", "f05.py"]  # the last two in line count as in use


def test_one_big_file_stays_beside_small_ones(k) -> None:
    names = [*load(k, 2, 2_000), *load(k, 1, 60_000, start=2)]
    assert ask(k) == [] and ask(k, ("read_file", {"path": "f02.py"})) == [] and loaded(k) == names


def test_the_only_file_stays_when_there_is_no_room(k) -> None:
    load(k, 1, 60_000)
    k.adapter.others = 10 ** 6
    assert ask(k) == [] and loaded(k) == ["f00.py"]


def short_by(k: StudioKernel, pages: int) -> None:
    """Others take so much of the server that this many pages are missing for the files as they are."""
    k.adapter.lets_go = True
    k._metrics_cache_ts = 0.0
    k.adapter.others += pages - ap.KVOSPolicy(k, [], room_ctx=1_048_576, output_floor=262_144)._too_much()[1]
    k._metrics_cache_ts = 0.0


def groups(k: StudioKernel) -> list[str]:
    return [b["id"] for b in k.active_bricks if b.get("kind") == "crate"]


def test_small_files_stay_as_they_were_built_while_there_is_room(k) -> None:
    names = [*load(k, 12, 1_000), *load(k, 2, 12_800, start=12)]
    ask(k)
    built = list(k.adapter.compiled)
    sent = [k.adapter.sent[0]]
    ask(k, ("read_file", {"path": "f03.py"}))
    sent += k.adapter.sent
    assert groups(k) == [] and loaded(k) == names and k.adapter.compiled == built, "the next task compiles nothing"
    for request in sent:
        assert len(request["bricks"]) == 15 and "LOADED FILES AS TEXT" not in request["messages"][0]["content"]


def test_a_server_that_is_short_of_room_still_groups_them(k) -> None:
    names = [*load(k, 12, 1_000), *load(k, 2, 12_800, start=12)]
    short_by(k, 100)
    assert ask(k) == [] and groups(k) and loaded(k) == names, "grouped, and then nobody has to leave"


@pytest.mark.parametrize("silent", ["context", "pages"])
def test_a_server_that_does_not_say_its_room_groups_as_before(k, silent) -> None:
    load(k, 12, 1_000)
    setattr(k.adapter, silent, 0)
    ask(k)
    assert groups(k)


def test_groups_stay_groups_when_room_comes_back(k) -> None:
    names = load(k, 12, 1_000)
    short_by(k, 100)
    ask(k)
    were = groups(k)
    k.adapter.others = 0
    ask(k, ("read_file", {"path": "f03.py"}))
    assert were and groups(k) == were and loaded(k) == names


def test_a_file_changed_after_loading_is_there_once_and_as_it_is_now(k) -> None:
    names = load(k, 12, 1_000)
    ask(k)
    old = (k.workspace_root / "f03.py").read_text().splitlines()[0]
    ask(k, ("write_file", {"path": "f03.py", "content": "value_3 = 'KIWI'\n" * 400}))
    ask(k)
    request = k.adapter.sent[-1]
    joined = "".join(k.adapter.made[i][1] for i in request["bricks"])
    everywhere = joined + "".join(str(m.get("content") or "") for m in request["messages"])
    assert loaded(k) == names and "KIWI" in everywhere and old not in everywhere
    for name in names:
        assert everywhere.count(f"FILE: {name}\n") == 1, name


def test_a_group_is_as_old_as_its_last_used_file(k) -> None:
    load(k, 8, 1_000)  # small ones share a brick where room is short
    load(k, 3, 12_800, start=8)
    short_by(k, 100)
    ask(k)
    policy = ap.KVOSPolicy(k, [], room_ctx=1_048_576)
    group = next(b for b in k.active_bricks if b.get("kind") == "crate")
    policy._touch_file_lru("f08.py")
    policy._touch_file_lru(group["members"][0])
    policy._touch_file_lru("f10.py")
    policy._touch_file_lru("f09.py")
    first = [policy.relieve()["path"] for _ in range(2)]
    assert "f08.py" in first and group["title"] not in first


def test_a_hidden_file_that_was_put_aside_is_not_named(k) -> None:
    load(k, 4, 12_800)
    policy = ap.KVOSPolicy(k, [], room_ctx=1_048_576)
    policy.start_request("x")
    policy.relieve(), policy.relieve()
    assert "f00.py; f01.py" in policy.compose().messages[1]["content"]
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "locked_paths": ["f00.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human",
    )
    said = policy.compose().messages[1]["content"]
    assert "f00.py" not in said and "f01.py" in said


def test_a_window_that_was_chosen_holds(k) -> None:
    assert ap.CodingAgentRunner(k).n_ctx == 1_048_576
    chosen = ap.CodingAgentRunner(k, n_ctx=600_000)
    assert chosen.n_ctx == 600_000 == chosen.policy.room.context
    k.adapter.context = 300_000  # what the server says holds, also when it is less than the fixed window
    assert ap.CodingAgentRunner(k).n_ctx == 300_000 and ap.CodingAgentRunner(k).policy._too_much()[0] < 0


def test_the_talk_is_folded_only_when_the_request_would_be_too_long(k) -> None:
    policy = ap.CodingAgentRunner(k).policy
    top = policy.room.prompt
    assert top == 1_048_576 - 262_144 - 32_768 == policy.compact_high_water
    assert not policy.checkpoint_due(top, 0, 400_000) and policy.checkpoint_due(top + 1, 0, 400_000)
    chosen = ap.CodingAgentRunner(k, compact_high_water=100_000).policy  # somebody chose a length for the talk: behind a big deck it is the same
    assert not chosen.checkpoint_due(400_000 + 100_000 - 36_000, 0, 400_000) and chosen.checkpoint_due(400_000 + 100_000 - 36_000 + 1, 0, 400_000)
    assert ap.KVOSPolicy(k, []).checkpoint_due(ap.CONTEXT_COMPACT_HIGH_WATER + 1, 0, 400_000)


def test_the_real_adapter_passes_on_what_the_server_says(monkeypatch) -> None:
    server = adapters.HeliosAdapter("http://127.0.0.1:9")
    monkeypatch.setattr(server, "_get_json", lambda path, **k: (200, {"data": [{"id": "m", "max_model_len": 1_048_576}]}) if path == "/v1/models" else (404, {}))
    assert ap.context_of_server(server) == 1_048_576
    assert ap.context_of_server(object()) is None

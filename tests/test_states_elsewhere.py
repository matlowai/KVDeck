"""A Flare server keeps the running states of the first piece and of the last four on the card and the others in the computer's memory.

KVDeck joins with `decay_blend` from 3 pieces on, unless somebody has chosen otherwise, and counts the room as it is with such a
server and with an older one.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

from kvlink.studio import found_files, kept
from kvlink.studio.adapters import KV_BYTES_PER_PAGE, HeliosAdapter, select_compose_mode_for_k
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.card_pages import STATES_LEAVE, STORED_STATES
from kvlink.studio.config_registry import CONFIG_PRESETS, RuntimeConfigStore
from kvlink.studio.found_files import pick
from kvlink.studio.full_card import Room
from kvlink.studio.memory_core import SOUL_PRESETS, GrowthPolicy, create_core
from kvlink.studio.portable_api import compute_effective_config

from test_full_card import aside, ask, k, loaded, short_of  # noqa: F401
from test_full_card_chat import rt, say  # noqa: F401

DECAY, ORTHO = "decay_blend", "jepa_gdn_ortho_sym_norm"
STATE = 100  # pages of one state here
SAID = """flare_total_kv_pages 10000
flare_free_kv_pages 3000
flare_kv_page_tokens 64
flare_snapshot_capacity 60
flare_free_snapshots 50
flare_snapshot_backing_pages 1000
flare_kvlink_ram_room_bytes %d
"""


def said_by(monkeypatch: pytest.MonkeyPatch, tiers: list[str | None], memory_for: int = 1000, new: bool = True) -> dict[str, Any]:
    """What KVDeck reads from a server with files h0, h1, ... whose states lie at `tiers`. `memory_for`: so many states still fit there."""
    rows: list[dict[str, Any]] = [{"brick_id": f"h{i}", "tier": "vram", "n_pages": 20, "state_stripped": t is None} for i, t in enumerate(tiers)]
    arena: dict[str, int] = {"room_pages": 3000}
    if new:
        for row, tier in zip(rows, tiers):
            row["state_tier"] = tier
        arena["states_in_host_memory"] = tiers.count("ram")
    said = (SAID % (memory_for * STATE * KV_BYTES_PER_PAGE)).encode()

    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def read(self): return said

    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Reply())
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"supported": True, "data": {"bricks": rows, "arena": arena}})
    said_now = ad.metrics()
    json.dumps(said_now)
    return said_now


def room(monkeypatch: pytest.MonkeyPatch, tiers: list[str | None], memory_for: int = 1000, new: bool = True, way: str = DECAY) -> Room:
    return Room(said_by(monkeypatch, tiers, memory_for, new), way)


def to_store(n: int) -> list[dict[str, Any]]:
    return [{"id": f"n{i}", "tokens": 20 * 64} for i in range(n)]


def test_room_for_new_files_is_asked_for_the_states_that_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    text = 2 * 20  # the file and a copy of it for the question
    for new, memory_for, states in ((True, 1000, 5), (True, 0, 30), (True, 10, 20), (False, 1000, 30)):
        r = room(monkeypatch, [], memory_for, new)
        assert int(r.for_bricks(to_store(30))) == 30 * text + states * STATE, (new, memory_for)
        assert int(r.for_bricks(to_store(4))) == 4 * (text + STATE)
    # 3,000 pages can be had: 30 files fit, and an older server or one without memory has no room for them.
    assert room(monkeypatch, []).short(room(monkeypatch, []).for_bricks(to_store(30))) <= 0
    assert room(monkeypatch, [], new=False).short(room(monkeypatch, [], new=False).for_bricks(to_store(30))) > 0


def test_the_agent_and_the_search_count_as_the_chat_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same files, the same room: for how many of them there is a place does not depend on who asks."""
    for new, way, fit in ((True, DECAY, 60), (False, DECAY, 21), (True, ORTHO, 21)):
        said = said_by(monkeypatch, ["ram"], new=new)  # somebody has one loaded whose state is not on the card
        r = Room(said, way)
        hits = [{"path": f"f{i}", "est_tokens": 20 * 64} for i in range(60)]
        assert len(pick(hits, (), 10**9, r.free, r.page, r.state, r.may_leave)[0]) == fit
        assert r.short(r.for_bricks(to_store(fit))) <= 0 and (fit == 60 or r.short(r.for_bricks(to_store(fit + 1))) > 0)
        for files in (to_store(10), to_store(30), to_store(60)):
            kernel = NS(adapter=NS(supports_kv_bricks=True), _get_engine_metrics=lambda: said, compose_setting=lambda: way)
            agent = NS(room=NS(files=10**9), kernel=kernel, output_floor=0, _replaced=[], _loaded_bricks=lambda: files)
            agent._way = lambda *a: KVOSPolicy._way(agent, *a)
            _, short, state, _ = KVOSPolicy._too_much(agent)
            assert short == r.short(r.for_bricks(files) + r.for_answer(0)), (new, way, len(files))
            assert state == (0 if new and way == DECAY else STATE)  # what a file that is put aside gives beside its text


def test_a_file_gives_back_only_what_it_has_on_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    leave = [{"id": str(i), "helios_brick_id": f"h{i}", "tokens": 20 * 64} for i in range(3)]
    new = room(monkeypatch, ["ram", "vram", None])
    assert int(new.freed_by(leave, {})) == 3 * 2 * 20 + 2 * STATE  # of the third it is not said that it is elsewhere
    assert int(new.freed_by(leave[:1], {})) == 2 * 20
    old = room(monkeypatch, ["ram", "vram", None], new=False)
    assert int(old.freed_by(leave, {})) == 3 * (2 * 20 + STATE)


def test_all_states_have_to_be_there_for_who_joins_with_ortho(monkeypatch: pytest.MonkeyPatch) -> None:
    """That way reads the states of all files, wherever the server has put them meanwhile."""
    r = room(monkeypatch, [], way=ORTHO)
    assert int(r.for_bricks(to_store(30))) == 30 * (2 * 20 + STATE) and r.short(r.for_bricks(to_store(30))) > 0
    here = [{"id": str(i), "helios_brick_id": f"h{i}", "tokens": 20 * 64} for i in range(30)]
    tiers: list[str | None] = ["vram"] * 5 + ["ram"] * 25
    r = room(monkeypatch, tiers, way=ORTHO)
    assert int(r.for_bricks(here)) == 30 * 20 + 25 * STATE
    assert int(r.freed_by(here[4:6], {})) == 2 * (2 * 20 + STATE)  # the second one's state does not have to come back
    assert int(r.given_back(here[5], 20)) == 20  # nobody has loaded it, so nobody would have fetched it
    assert int(r.again(said_by(monkeypatch, tiers)).for_bricks(here)) == 30 * 20 + 25 * STATE
    assert int(room(monkeypatch, tiers).for_bricks(here)) == 30 * 20
    assert int(room(monkeypatch, tiers, new=False, way=ORTHO).for_bricks(here)) == 30 * 20  # there they never left


def told_the_way(monkeypatch: pytest.MonkeyPatch, way: str) -> Any:
    """Does something and looks whether every count of loaded files knew how they are joined."""
    seen: list[bool] = []
    for name in ("for_bricks", "freed_by"):
        def count(self: Room, *a: Any, real: Any = getattr(Room, name)) -> Any:
            seen.append(self.reads_all)
            return real(self, *a)

        monkeypatch.setattr(Room, name, count)

    def does(what: Any) -> None:
        seen.clear()
        what()
        assert seen and set(seen) == {way == ORTHO}, seen

    return does


@pytest.mark.parametrize("way", [DECAY, ORTHO])
def test_studio_counts_for_the_way_that_is_used(k: Any, monkeypatch: pytest.MonkeyPatch, way: str) -> None:  # noqa: F811
    k.update_studio_config({"compose_mode": way, "keep_taken_out": "all"})
    short_of(k, 2)
    does = told_the_way(monkeypatch, way)
    does(lambda: ask(k))
    assert aside(k)
    does(lambda: k.make_room(refused=2))  # what is counted anew after others have let go
    does(lambda: k.room_for_one_more(5000))
    told: list[int] = []
    monkeypatch.setattr(found_files, "pick", lambda *a: told.append(a[-1]) or pick(*a))
    said = {**k.server.metrics(), STATES_LEAVE: 7}
    does(lambda: found_files.load_for(k, "where is the leaf?", k.resolve_view(None), {"max_model_len": 10**7, "gpu_metrics": said}, "all"))
    assert told == [0 if way == ORTHO else 7]
    k._asked.comes("another question", ["h"])
    does(lambda: k._worth_waiting("this one"))
    k._asked.ends("another question")
    does(KVOSPolicy(k, [], room_ctx=1_000_000)._too_much)
    k._front_waiting.append(k.ids[loaded(k)[0]])
    does(k._room_when_idle)
    k.server.others = 0
    k.evict_brick(k.ids[loaded(k)[0]], exact_only=True)
    does(k.kept.look)
    does(lambda: k.kept.before_compile("new"))
    changed = loaded(k)[-1]
    (k.workspace_root / changed).write_text((k.workspace_root / changed).read_text() + "more = 1\n")
    k.read_changed_files([changed])
    does(k.compile_ahead)


@pytest.mark.parametrize("way", [DECAY, ORTHO])
def test_the_chat_counts_for_the_way_that_is_used(rt: Any, monkeypatch: pytest.MonkeyPatch, way: str) -> None:  # noqa: F811
    assert rt.handle_slash_command(f"/bus join {way}")["ok"]
    say(rt, "hello")
    does = told_the_way(monkeypatch, way)
    does(rt.room.make_room)
    does(lambda: rt.room.make_room(refused=1))


def test_joining_is_decay_blend_unless_somebody_has_chosen(tmp_path: Path) -> None:
    assert [select_compose_mode_for_k(k) for k in (1, 2, 3, 8, 16, 33, 95)] == ["naive_last"] * 2 + [DECAY] * 5
    # A threshold that somebody has set holds, up to where the server needs seconds.
    assert [select_compose_mode_for_k(k, k_threshold=6) for k in (5, 6, 33, 34)] == [DECAY, ORTHO, ORTHO, DECAY]
    assert select_compose_mode_for_k(12, setting=ORTHO) == select_compose_mode_for_k(12, requested=ORTHO) == ORTHO
    said = HeliosAdapter(base_url="http://127.0.0.1:9").build_completion_payload("m", [{"role": "user", "content": "a"}], brick_ids=[f"b{i}" for i in range(16)])
    assert said["kvlink_compose_mode"] == DECAY


@pytest.mark.parametrize("kept, now", [(None, 0), (8, 0), (6, 6), (12, 12)])
def test_a_threshold_from_before_counts_only_if_it_was_a_choice(tmp_path: Path, kept: int | None, now: int) -> None:
    """The former default, 8, stands in every file with all other settings."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"swarm_max_workers": 3} | ({} if kept is None else {"compose_mode_k_threshold": kept})))
    store = RuntimeConfigStore(path)
    assert (store.get("compose_mode_k_threshold"), store.get("swarm_max_workers")) == (now, 3)
    store.update({"swarm_max_workers": 4})
    assert RuntimeConfigStore(path).get("compose_mode_k_threshold") == now
    store.update({"compose_mode_k_threshold": 8})  # chosen today
    assert RuntimeConfigStore(path).get("compose_mode_k_threshold") == 8
    # Typed into the file by hand, where the mark says that no former default is meant: every number counts.
    for typed in (8, 12, 0):
        path.write_text(json.dumps(json.loads(path.read_text()) | {"compose_mode_k_threshold": typed}))
        assert RuntimeConfigStore(path).get("compose_mode_k_threshold") == typed


def test_a_threshold_that_cannot_be_used_is_not_passed_over_in_silence(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"compose_mode_k_threshold": 77}))
    assert RuntimeConfigStore(path).get("compose_mode_k_threshold") == 0
    RuntimeConfigStore(path)
    assert capfd.readouterr().err.count("compose_mode_k_threshold must be <= 32 (got 77), so 0 is used.") == 1


def test_who_chooses_the_ortho_preset_gets_it_and_a_soul_does_not_touch_the_joining(k: Any) -> None:  # noqa: F811
    assert k._mode_for(9) == DECAY
    k.apply_studio_config_preset("flare-h7-jepa-ortho-cuda")
    assert k._mode_for(9) == k.auto_router.select_compose_mode(9) == ORTHO
    assert "states of all files stay on the card" in CONFIG_PRESETS["flare-h7-jepa-ortho-cuda"]["description"]
    # The plan names the way that is used, whichever soul is there. An older core brings a number of its own, and KVDeck says so.
    for soul in SOUL_PRESETS:
        said = k.attach_memory_core(create_core(f"c_{soul}", soul_preset=soul))
        assert "not_applied" not in said and k.auto_router.select_compose_mode(9) == k._mode_for(9) == ORTHO
    old = create_core("old", soul_preset="minimal_control")
    old.soul.growth_policy.router_overrides["compose_mode_k_threshold"] = 12
    said = k.attach_memory_core(old)
    assert "setting of the workspace" in said["not_applied"]["compose_mode_k_threshold"] and "compose_mode_k_threshold" not in said["applied_overrides"]
    assert k.auto_router.select_compose_mode(9) == ORTHO


def test_a_core_may_say_never() -> None:
    assert GrowthPolicy(router_overrides={"compose_mode_k_threshold": 0}).router_overrides["compose_mode_k_threshold"] == 0
    with pytest.raises(ValueError):
        GrowthPolicy(router_overrides={"compose_mode_k_threshold": 1})


def test_the_overview_shows_the_way_that_is_used(k: Any) -> None:  # noqa: F811
    assert len(k.active_bricks) >= 8
    shown = compute_effective_config(k)
    assert ORTHO not in json.dumps(shown) and DECAY in json.dumps(shown)


def test_only_states_that_lie_on_the_card_are_counted_there(monkeypatch: pytest.MonkeyPatch) -> None:
    tiers: list[str | None] = ["ram"] * 50 + ["vram"] * 5 + [None]
    assert said_by(monkeypatch, tiers)[STORED_STATES] == 5
    assert said_by(monkeypatch, tiers, new=False)[STORED_STATES] == 55
    # What is kept leaves for want of places for states only if they are really taken.
    for new, short in ((True, 5 - 50), (False, 55 - 50)):
        rows = {f"h{i}": {"tier": "vram", "state_stripped": t is None} | ({"state_tier": t} if new else {}) for i, t in enumerate(tiers)}
        books = NS(_k=NS(adapter=NS(brick_rows=lambda rows=rows: rows)))
        assert kept.Kept._states_short(books, NS(slots=60, free_slots=5)) == short  # type: ignore[arg-type]


@pytest.mark.parametrize("tier, leave", [("ram", 5), ("vram", 1)])
def test_as_many_kept_files_leave_as_really_make_room(monkeypatch: pytest.MonkeyPatch, tier: str, leave: int) -> None:
    before = said_by(monkeypatch, [tier] * 10)
    rows, gone = [f"h{i}" for i in range(10)], []
    made = {h: NS(brick={"tokens": 20 * 64}) for h in rows}
    books = NS(
        _k=NS(adapter=NS(metrics=lambda: {**before, "kvdeck_room": 9000})), made=made, handles=lambda: [h for h in rows if h not in gone],
        _states_short=lambda room: 0, drop=gone.extend,
    )
    kept.Kept.give(books, 3000 + 100, Room(before))  # type: ignore[arg-type]
    assert len(gone) == leave

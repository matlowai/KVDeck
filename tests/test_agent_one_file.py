"""What the coding agent's table calls loaded is in the request, as a brick or as text. Also when only one file is loaded.

CPU only, the real kernel and agent loop, with a pretended server that keeps the text of every brick.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from kvlink.studio import adapters
from kvlink.studio import agent_policy as ap
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter


class Server(FrontAdapter):
    supports_brick_ids = True

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[dict] = []
        self.steps: list[tuple[str, dict]] = []
        self.refuse: tuple[str, ...] = ()  # bricks that it will not compile
        self.stored: dict[str, dict] = {}  # stays, also when the brick is dropped

    def health(self, *a, **k):
        return {"live": True, "ok": True, "model_id": "m"}

    def extract_brick(self, brick_id, body_text, system_prompt, primer_text=None, model_id=""):
        if brick_id in self.refuse:
            raise RuntimeError("Helios /v1/kv/extract failed (400): no")
        out = super().extract_brick(brick_id, body_text, system_prompt, primer_text=primer_text, model_id=model_id)
        self.stored[out["helios_brick_id"]] = {"body_text": body_text, "system_prompt": system_prompt}
        return out

    def stream_completion(self, *a, **k):
        self.sent.append({"messages": json.loads(json.dumps(k["messages"])), "bricks": list(k.get("brick_ids") or (self.joined if k.get("checkpoint_id") else [])),
                          "checkpoint": k.get("checkpoint_id"), "tail_only": k.get("tail_only")})
        step = self.steps.pop(0) if self.steps else None
        if callable(step):
            step = step()
        if step:
            yield {"type": "content", "delta": "<tool_call>" + json.dumps({"name": step[0], "arguments": step[1]}) + "</tool_call>"}
        else:
            yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "ws").mkdir()
    made = StudioKernel(tmp_path / "ws", adapter=Server(), state_dir=tmp_path / "state")
    yield made
    made.close()


def body(name: str, tokens: int) -> str:
    line = f"value_of_{Path(name).stem} = 1  # MARK-{name} grows by the river\n"
    return line * max(1, tokens * 4 // len(line)) + f"# END-{name}\n"


def load(k: StudioKernel, **sizes: int) -> None:
    with k.defer_kv_sync():
        for stem, tokens in sizes.items():
            (k.workspace_root / f"{stem}.py").write_text(body(f"{stem}.py", tokens))
            k.mount_file(f"{stem}.py")


def ask(k: StudioKernel, *steps) -> list[dict]:
    k.adapter.steps, k.adapter.sent = list(steps), []
    events = list(k.run_coding_agent_turn("repair it", auto_approve_writes=True))
    assert not [p for e, p in events if e == "error"]
    check(k)
    return k.adapter.sent


def words(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


TABLE = {"VRAM_ACTIVE": "brick", "TEXT_BELOW": "text", "INLINE_MICRO_BRICKS": "text"}


def called_loaded(sent: dict) -> list[tuple[str, str, bool]]:
    """(file, brick or text, only the beginning) for every file that the table calls loaded."""
    found = []
    for line in sent["messages"][1]["content"].split("\n"):
        how = TABLE.get(line.split(" ")[0])
        for entry in line.split("): ", 1)[1].split("; ") if how and "): " in line else line.split(": ", 1)[1].split("; ") if how else ():
            group = re.search(r"\[(.*?)\]", entry)
            names = group[1].split(", ") if group else [entry.split(" (")[0]]
            found += [(n, how, "only the beginning" in entry) for n in names if n != "(none)"]
    return found


def check(k: StudioKernel) -> None:
    """The rule, for every request of the turn: what the table calls loaded is in it. Bricks never go without slot 0."""
    for sent in k.adapter.sent:
        bricks = [k.adapter.stored[i] for i in sent["bricks"]]
        assert not bricks or ("read_file" in bricks[0]["system_prompt"] and "WORKSPACE NAMES" in bricks[0]["body_text"])
        assert bool(sent["bricks"] or sent["checkpoint"]) == sent["tail_only"]
        if not bricks:
            assert sent["messages"][0]["role"] == "system"
        said = "\n".join(m["content"] for m in sent["messages"])
        for name, how, beginning in called_loaded(sent):
            there = "\n".join(b["body_text"] for b in bricks[1:]) if how == "brick" else said
            assert f"MARK-{name}" in there, f"the table says {name} is loaded as {how}"
            assert beginning or f"END-{name}" in there, f"the end of {name} is missing"


def names(sent: dict, how: str) -> list[str]:
    return [n for n, h, _ in called_loaded(sent) if h == how]


def test_one_file(k) -> None:
    load(k, a=1_000)
    first, second = ask(k, ("list_files", {}))
    assert len(first["bricks"]) == 2 and first["bricks"] == second["bricks"] and names(first, "brick") == ["a.py"]
    assert "MARK-a.py" not in str(first["messages"])  # once is enough
    k.adapter.compiled.clear()
    assert ask(k)[0]["bricks"] == first["bricks"] and k.adapter.compiled == []  # slot 0 is made once


def test_one_group_of_files(k) -> None:
    load(k, a=300, b=300, c=300, d=300, e=300, big=60_000)
    ask(k)
    (group,) = [b for b in k.active_bricks if b.get("kind") == "crate"]
    for b in [b for b in k.active_bricks if b.get("file")]:
        k.evict_brick(b["id"])
    (sent,) = ask(k)
    assert len(group["members"]) == 5 and len(sent["bricks"]) == 2 and names(sent, "brick") == group["members"]


def test_one_big_file(k) -> None:
    load(k, a=60_000)
    (sent,) = ask(k)
    assert len(sent["bricks"]) == 2 and names(sent, "brick") == ["a.py"]


def test_one_file_that_does_not_fit_is_put_aside(k) -> None:
    load(k, a=120_000)
    (sent,) = ask(k)
    assert sent["bricks"] == [] and called_loaded(sent) == []


def test_one_very_small_file_goes_as_text(k) -> None:
    load(k, a=20)
    (sent,) = ask(k)
    assert len(sent["bricks"]) == 1 and names(sent, "text") == ["a.py"] and "END-a.py" in sent["messages"][1]["content"]


def test_one_file_and_an_edit_of_it(k) -> None:
    load(k, a=1_000)
    sent = ask(k, ("read_file", {"path": "a.py"}), ("edit_file", {"path": "a.py", "old_text": "# END-a.py", "new_text": "changed = 2  # END-a.py"}))
    assert [len(s["bricks"]) for s in sent] == [2, 2, 2] and len({tuple(s["bricks"]) for s in sent}) == 1
    (after,) = ask(k)
    assert "changed = 2" in k.adapter.stored[after["bricks"][1]]["body_text"] and after["bricks"][0] == sent[0]["bricks"][0]


def test_one_hidden_file_is_neither_sent_nor_named(k) -> None:
    load(k, a=1_000)
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "locked_paths": ["a.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human",
    )
    (sent,) = ask(k)
    assert called_loaded(sent) == [] and "a.py" not in str(sent["messages"])
    assert not any("a.py" in k.adapter.stored[i]["body_text"] for i in sent["bricks"])


def test_one_file_beside_a_hidden_one(k) -> None:
    load(k, a=1_000, secret=1_000)
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "locked_paths": ["secret.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human",
    )
    (sent,) = ask(k)
    assert names(sent, "brick") == ["a.py"] and "secret" not in str(sent["messages"])
    assert not any("secret" in k.adapter.stored[i]["body_text"] for i in sent["bricks"])


@pytest.mark.parametrize("tokens", [1_000, 20_000])
def test_a_refused_root_page_makes_the_file_text(k, tokens) -> None:
    load(k, a=tokens)
    k.adapter.refuse = ("t0_repo_anchor",)
    for sent in ask(k, ("list_files", {})):
        assert sent["bricks"] == [] and names(sent, "text") == ["a.py"] and names(sent, "brick") == []
    k.adapter.refuse = ()
    assert names(ask(k)[0], "brick") == ["a.py"]


def test_text_that_does_not_fit_says_so(k, monkeypatch) -> None:
    load(k, a=40_000)
    k.adapter.refuse = ("t0_repo_anchor",)
    policy = ap.KVOSPolicy(k, ap.CodingAgentRunner(k).policy.tool_specs, n_ctx=196_608, output_floor=65_536)
    monkeypatch.setattr(policy, "compact_high_water", 121_072)  # room for 10,000 tokens
    policy._freeze_h_bus_mid_turn = True
    policy.start_request("look")
    text = policy.compose().messages[1]["content"]
    assert "a.py (T1, " in text and ", only the beginning)" in text and "END-a.py" not in text
    assert re.search(r"\[Cut here: lines (\d+) to \d+ of a\.py are not shown\. Read on with read_file path=a\.py start_line=\1\.\]", text)


def test_no_room_at_all_is_said(k, monkeypatch) -> None:
    load(k, a=11_900 // 4, b=1_000)
    policy = ap.KVOSPolicy(k, [], n_ctx=196_608, output_floor=65_536)
    monkeypatch.setattr(policy, "compact_high_water", 131_072)
    texts, there = policy._loaded_as_text(k.active_bricks, set())
    assert list(there.values()) == ["whole", "nothing"] and len(texts) == 1
    monkeypatch.setattr(k, "sync_kv", lambda **kw: {})  # nothing is joined
    policy.start_request("look")
    text = policy.compose().messages[1]["content"]
    assert "NOT_SHOWN (no room; you cannot see these, read_file returns the text): b.py" in text and "MARK-b.py" not in text


def test_a_root_page_lost_in_the_middle_corrects_the_table(k) -> None:
    load(k, a=1_000)

    def lose():  # the server has started again and refuses
        k.adapter.refuse = ("t0_repo_anchor",)
        k._last_sync_fast_key = None
        return ("list_files", {})

    before, after = ask(k, lose)
    assert names(before, "brick") == ["a.py"] and names(after, "text") == ["a.py"] and after["bricks"] == []


def test_a_server_that_joins_by_checkpoint(k, monkeypatch) -> None:
    monkeypatch.setattr(Server, "supports_brick_ids", False)
    load(k, a=1_000)
    (sent,) = ask(k)
    assert sent["checkpoint"] and sent["tail_only"] and names(sent, "brick") == ["a.py"]

    def broken(*a, **kw):
        raise RuntimeError("no")

    monkeypatch.setattr(k.adapter, "mount_bus", broken)
    k._last_sync_fast_key = None
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("look")
    req = policy.compose()
    assert not req.checkpoint_id and not req.tail_only and names({"messages": req.messages}, "text") == ["a.py"]
    assert "END-a.py" in req.messages[1]["content"]


def test_more_than_eight_very_small_files_are_all_there(k, monkeypatch) -> None:
    monkeypatch.setattr(ap.KVOSPolicy, "pack_immutable_crates", lambda self: {"action": "none"})
    monkeypatch.setattr(ap, "MAX_HOT_GPU_BRICKS", 20)
    load(k, **{f"s{i}": 20 for i in range(11)}, a=1_000)
    (sent,) = ask(k)
    assert len(names(sent, "text")) == 11 and names(sent, "brick") == ["a.py"]


def test_a_chat_that_never_met_the_agent_is_as_it_was(k) -> None:
    load(k, a=1_000)
    list(k.stream_chat("hello", enable_tools=False))
    (sent,) = k.adapter.sent
    assert k._map_from() == 2 and [b for b in k.active_bricks if b["tier"] == "T0"] == []
    assert len(sent["bricks"]) == 1 and "END-a.py" in k.adapter.stored[sent["bricks"][0]]["body_text"]

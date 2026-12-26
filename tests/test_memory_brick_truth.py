"""Bricks must tell the truth: where they live, which revision they are, and whose KV they hold.

CPU only, no model and no weights. These replay the real kernel, adapters and KVB3 files.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from kvlink.kvb_format import Kvb3SectionSpec, KvbSectionKind, write_kvb3
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import RevisionConflictError, StudioKernel
from kvlink.studio.primers import get_canonical_primer

ROOT = Path(__file__).resolve().parents[1]
DEAD_URL = "http://127.0.0.1:9"  # nothing listens here
PRIMER = get_canonical_primer("canon:code_py:v1")


class TextAdapter(OpenAIFallbackAdapter):
    def __init__(self) -> None:
        super().__init__(base_url=DEAD_URL)


class NativeAdapter(TextAdapter):
    """Same bookkeeping, but declares that it stores KV and accepts KVB3 files."""

    name = "fake_native"
    supports_kv_bricks = True
    model_id = "model-a"

    def capability(self):
        return None  # fall back to capabilities()

    def capabilities(self):
        return {**super().capabilities(), "tier": "kv_native", "native_kv_bricks": True}

    def health(self):
        return {"live": True, "adapter": self.name, "model_id": self.model_id, "capabilities": self.capabilities()}

    def register_kvb3(self, brick_id, kvb3_path, *, primer_hash_hex="", state_stripped=True):
        return {"ok": True, "status": 200, "supported": True}


def make_kernel(tmp_path: Path, adapter=None) -> StudioKernel:
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for n in "abc":
        (ws / "pkg" / f"{n}.py").write_text(f"def {n}(x):\n    return x + 1  # {n}\n" * 60, encoding="utf-8")
    st = tmp_path / "state"
    return StudioKernel(ws, adapter=adapter or TextAdapter(), guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)


def mount_all(k: StudioKernel) -> dict[str, str]:
    return {n: k.mount_file(f"pkg/{n}.py")["brick"]["id"] for n in "abc"}


def table_line(text: str, label: str) -> str:
    return next((ln for ln in text.splitlines() if ln.startswith(label)), "")


# --- Finding 3: residency -------------------------------------------------------------------------


def test_text_adapter_never_claims_vram(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    mount_all(k)
    k.sync_kv()  # a second sync used to count the text cache as recompute avoided
    st = k.get_state()
    assert {b["residency"] for b in st["activeBricks"]} == {"TEXT_ONLY"}
    assert {s["residency"] for s in st["busSlotRibbon"]["slots"]} == {"TEXT_ONLY"}
    assert k.get_shared_vram_stats()["tokens_recompute_avoided"] == 0
    assert k.query_catalog(kql="residency:vram_active")["rows"] == []


def test_prompt_table_matches_residency(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    mount_all(k)
    tail = k.compose_chat_context("hi", enable_tools=False)["user_tail"]
    assert table_line(tail, "IN FRONT OF YOU") == "IN FRONT OF YOU: (none)"
    assert "pkg/a.py" in table_line(tail, "LOADED, AS TEXT")


def test_coding_agent_table_matches_residency(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    mount_all(k)
    tb = CodingToolbox(k, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
    pol = KVOSPolicy(k, tb.tool_specs(include_kv_tools=True))
    pol.start_request("look at pkg/a.py")
    tail = pol.compose().messages[1]["content"]
    assert "pkg/a.py" not in table_line(tail, "VRAM_ACTIVE")
    assert "pkg/a.py" in table_line(tail, "TEXT_ONLY")


def test_native_adapter_still_reports_vram(tmp_path: Path) -> None:
    k = make_kernel(tmp_path, NativeAdapter())
    mount_all(k)
    assert {b["residency"] for b in k.get_state()["activeBricks"]} == {"VRAM_ACTIVE"}
    tail = k.compose_chat_context("hi", enable_tools=False)["user_tail"]
    assert "pkg/a.py" in table_line(tail, "IN FRONT OF YOU")


# --- Finding 4: revisions -------------------------------------------------------------------------


@pytest.mark.parametrize("evict_first", [False, True])
def test_remount_after_excise_is_a_new_revision(tmp_path: Path, evict_first: bool) -> None:
    k = make_kernel(tmp_path)
    bid = mount_all(k)["b"]
    done = k.excise_brick_range(bid, 0, 200)
    cut, gone = done["revision"], (k.workspace_root / "pkg/b.py").read_text(encoding="utf-8")[:200]
    if evict_first:
        k.evict_brick(bid)
    res = k.mount_file("pkg/b.py")  # what was cut out stays out until the person takes the cut back
    assert res["brick"]["rev"] == cut and gone not in res["brick"]["content"]
    assert res["cuts_kept"]["count"] >= 1 and res["restored_excised_chars"] == 0
    k.put_cut_back(done["cut_ids"])
    res = k.mount_file("pkg/b.py")
    assert res["brick"]["rev"] > cut and gone in res["brick"]["content"]
    assert res["brick"]["excised_ranges"] == []
    for stale in (1, cut):
        with pytest.raises(RevisionConflictError):
            k.excise_brick_range(bid, 0, 50, expected_revision=stale)


def test_revision_is_kept_when_text_is_unchanged(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    mount_all(k)
    res = k.mount_file("pkg/b.py", tier="T2")
    assert res["brick"]["rev"] == 1
    assert res["restored_excised_chars"] == 0


def test_undo_does_not_let_a_revision_mean_two_texts(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    bid = mount_all(k)["b"]
    first = k.excise_brick_range(bid, 0, 200)["revision"]
    k.undo_event(k.undo_stack[-1]["id"])
    assert next(b for b in k.active_bricks if b["id"] == bid)["rev"] == 1
    assert k.excise_brick_range(bid, 300, 400)["revision"] > first


def test_excise_updates_the_content_hash(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    bid = mount_all(k)["b"]
    before = next(b for b in k.active_bricks if b["id"] == bid)["content_hash"]
    k.excise_brick_range(bid, 0, 200)
    assert next(b for b in k.active_bricks if b["id"] == bid)["content_hash"] != before


# --- Finding 5: whose KV is in the file -----------------------------------------------------------


def write_brick(path: Path, *, arch: bytes = b"A" * 16, primer: bytes = PRIMER.primer_hash, fill: bytes = b"\x33") -> Path:
    write_kvb3(
        path,
        [
            Kvb3SectionSpec(KvbSectionKind.TOKENS, 0xFFFF, 1, 4, 1, 64, b"\x01\x00\x00\x00" * 64),
            Kvb3SectionSpec(KvbSectionKind.IDX_K, 3, 2, 64, 1, 64, b"\x11" * 4096),
            Kvb3SectionSpec(KvbSectionKind.ATTN_K, 3, 2, 64, 1, 64, fill * 4096),
        ],
        n_tokens=64, model_arch_id=arch, primer_hash=primer, params_hash=b"P" * 16, encoding_id=1,
    )
    return path


def pin(k: StudioKernel, path: Path) -> str:
    return k.pin_readonly_library(name="lib", paths=["pkg/a.py"], kvb3_path=str(path), confirm_one_time_write=True)["library"]["id"]


@pytest.mark.parametrize(
    "swap", [{"arch": b"B" * 16}, {"primer": b"Q" * 16}, {"fill": b"\x44"}], ids=["model", "primer", "content"]
)
def test_swapped_library_file_is_refused(tmp_path: Path, swap: dict) -> None:
    k = make_kernel(tmp_path, NativeAdapter())
    f = write_brick(tmp_path / "lib.kvb3")
    pid = pin(k, f)
    assert k.mount_pinned_library(pid)["ok"]
    write_brick(f, **swap)
    res = k.mount_pinned_library(pid)
    assert res["ok"] is False and res["unmounted"] is True
    assert res["reason_code"] == "INTEGRITY_MISMATCH"
    assert not [b for b in k.active_bricks if b.get("pinned_library_id") == pid]


def test_library_is_refused_after_the_model_changes(tmp_path: Path) -> None:
    ad = NativeAdapter()
    k = make_kernel(tmp_path, ad)
    pid = pin(k, write_brick(tmp_path / "lib.kvb3"))
    assert k.mount_pinned_library(pid)["ok"]
    ad.model_id = "model-b"
    res = k.mount_pinned_library(pid)
    assert res["ok"] is False and "model-b" in res["error"]
    ad.model_id = "model-a"  # the refusal must not stick once the right model is back
    assert k.mount_pinned_library(pid)["mount_mode"] == "kvb3_odirect_stripped"


def test_pin_refuses_a_file_built_with_another_primer(tmp_path: Path) -> None:
    k = make_kernel(tmp_path, NativeAdapter())
    with pytest.raises(ValueError, match="primer"):
        pin(k, write_brick(tmp_path / "lib.kvb3", primer=b"Q" * 16))


def test_auto_primer_follows_the_file_stamp(tmp_path: Path) -> None:
    k = make_kernel(tmp_path, NativeAdapter())
    docs = get_canonical_primer("canon:docs_md:v1")
    pid = pin(k, write_brick(tmp_path / "lib.kvb3", primer=docs.primer_hash))
    assert next(p for p in k.pinned_libraries if p["id"] == pid)["primer_id"] == docs.primer_id
    assert k.mount_pinned_library(pid)["ok"]


# --- Finding 7: file picker -----------------------------------------------------------------------


def test_picker_can_leave_out_git_ignored_files(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    ws = k.workspace_root
    (ws / ".reference" / "big").mkdir(parents=True)
    (ws / ".reference" / "big" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "note.md").write_text("ignored\n", encoding="utf-8")
    everything = {f["path"] for f in k.list_files(actor="human")}
    assert {".reference/big/x.py", "note.md", "pkg/a.py"} <= everything

    # Without Git there is nothing to go by, so nothing is hidden.
    assert {f["path"] for f in k.list_files(actor="human", include_ignored=False)} == everything

    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    (ws / ".git" / "info" / "exclude").write_text(".reference/\nnote.md\n", encoding="utf-8")
    shown = {f["path"] for f in k.list_files(actor="human", include_ignored=False)}
    assert "pkg/a.py" in shown and not shown & {".reference/big/x.py", "note.md"}
    assert {f["path"] for f in k.list_files(actor="human")} >= everything


def test_picker_still_works_when_the_workspace_itself_is_ignored(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".git" / "info" / "exclude").write_text("ws/\n", encoding="utf-8")
    assert "pkg/a.py" in {f["path"] for f in k.list_files(actor="human", include_ignored=False)}


# --- Finding 8: T0 anchor -------------------------------------------------------------------------


def test_t0_card_and_ruler_agree(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    mount_all(k)
    st = k.get_state()
    card = next(b for b in st["activeBricks"] if b["tier"] == "T0")
    slot = next(s for s in st["busSlotRibbon"]["slots"] if s["tier"] == "T0")
    ruler = st["virtualAddressZones"][0]["items"][0]
    assert (card["tokens"], card["pages"]) == (ruler["tokens"], ruler["pages"]) == (slot["tokens"], slot["pages"])


def test_only_the_automatic_t0_is_unevictable(tmp_path: Path) -> None:
    k = make_kernel(tmp_path)
    ids = mount_all(k)
    flags = {b["id"]: b["evictable"] for b in k.get_state()["activeBricks"]}
    assert flags["t0_repo_anchor"] is False and flags[ids["a"]] is True
    assert k.evict_brick("t0_repo_anchor")["ok"] is False

    # A file the user placed in T0 has an Evict button too, so it has to work for the user.
    k.mount_file("pkg/a.py", tier="T0")
    assert {b["id"]: b["evictable"] for b in k.get_state()["activeBricks"]}[ids["a"]] is True
    assert k.evict_brick(ids["a"], actor="agent")["ok"] is False
    assert k.evict_brick(ids["a"], actor="human")["ok"] is True


# --- UI: findings 7, 8 and 9 ----------------------------------------------------------------------


def run_node(script: str) -> dict:
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_picker_text_tells_loading_empty_and_failed_apart() -> None:
    out = run_node(
        "import { workspaceFileOptionsHtml as h } from './studio_v2/modules/workspace_files.js';"
        "console.log(JSON.stringify({loading: h([], 'loading'), error: h([], 'error'), empty: h([], 'ready'),"
        " some: h([{path: 'a<b.py'}], 'ready')}));"
    )
    assert "Loading" in out["loading"] and "No workspace files" not in out["loading"]
    assert "Could not load" in out["error"]
    assert "No workspace files" in out["empty"]
    assert "a&lt;b.py" in out["some"]


def test_brick_actions_hide_evict_when_it_cannot_work() -> None:
    out = run_node(
        "import { brickActionsHtml as h } from './studio_v2/modules/door_memory.js';"
        "console.log(JSON.stringify({t0: h({id: 't0_repo_anchor', pinned: true, evictable: false}), t1: h({id: 'x', evictable: true})}));"
    )
    assert "data-brick-evict" not in out["t0"] and "data-brick-pin" not in out["t0"]
    assert "data-brick-evict" in out["t1"] and "data-brick-pin" in out["t1"]


def test_ruler_shows_split_zones_and_address_order() -> None:
    zone = "{zone:%d,page_start:%d,page_end:%d,pages:%d,tokens:64,page_tokens:64,slab_capacity_tokens:64,items:[%s]}"
    item = "{id:'%s',title:'%s',page_start:%d,page_end:%d,pages:%d,tokens:64,slab_capacity_tokens:64}"
    z = [
        zone % (0, 0, 12, 12, item % ("t0", "t0", 0, 12, 12)),
        zone % (1, 12, 272, 223, ",".join([item % ("a", "a", 12, 126, 114), item % ("c", "c", 163, 272, 109)])),
        zone % (2, 126, 163, 37, item % ("b", "b", 126, 163, 37)),
        zone % (3, 272, 272, 0, ""),
    ]
    out = run_node(
        "import { renderVirtualAddressRuler as r } from './studio/viz_addr_ruler.js';"
        "const host = {innerHTML: '', querySelector: () => null, querySelectorAll: () => []};"
        f"r(host, {{virtualAddressZones: [{','.join(z)}]}});"
        "console.log(JSON.stringify({html: host.innerHTML}));"
    )
    html = out["html"]
    assert "[12..272)" not in html
    assert "[12..126) + [163..272)" in html
    track = html[html.index("addr-ruler-track"):html.index("addr-zone-grid")]
    assert re.findall(r'title="(\w+) \(', track) == ["t0", "a", "b", "c"]


def test_v2_styles_every_ruler_class_v1_does() -> None:
    used = set(re.findall(r"\.(addr-[a-z0-9-]+)", (ROOT / "studio/styles.css").read_text(encoding="utf-8")))
    assert "addr-ruler-track" in used
    css = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "studio_v2/styles").glob("*.css"))
    assert not {c for c in used if f".{c}" not in css}
    assert "page_ruler.css" in (ROOT / "studio_v2/styles.css").read_text(encoding="utf-8")

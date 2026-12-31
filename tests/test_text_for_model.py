"""Everything that puts a file in front of a model asks `text_for_model` or `as_model_reads`.

The first test reads the source: a new place that reads files fails until somebody says why it may. The others put a rule
into `as_model_reads` that takes one word out, and look for that word in what a model gets. CPU only.
"""
from __future__ import annotations

import ast
import collections
import json
from pathlib import Path

import pytest

import kvlink.studio
from kvlink.studio import adapters
from kvlink.studio.arena import ArenaEngine
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter

READS = {"on_disk", "safe_read_text", "read_text", "read_bytes", "open", "fdopen", "read_file", "safe_read_file"}

# Why each place may read files by itself. What stands under MODEL passes the text through `as_model_reads` first.
MODEL = """
kernel.py:StudioKernel._bring_back
kernel.py:StudioKernel._collect_static_anchor_pairs
kernel.py:StudioKernel.auto_route_document
kernel.py:StudioKernel.text_for_model
kernel.py:StudioKernel._text_for_search
kernel.py:StudioKernel.read_file
kernel.py:StudioKernel.list_files
coding_tools.py:CodingToolbox._sync_external_mutations
coding_tools.py:CodingToolbox._text_now
coding_tools.py:CodingToolbox.grep_code
coding_tools.py:CodingToolbox.read_file
"""
# Tools of an agent that get the text from one of those above, or refuse files with a cut, or change them beside it.
AGENT_TOOLS = """
coding_tools.py:CodingToolbox.edit_file
coding_tools.py:CodingToolbox.write_file
coding_tools.py:CodingToolbox._loses_a_key
coding_tools.py:CodingToolbox.edits_not_to_make.read
coding_tools.py:CodingToolbox._execute
kernel.py:StudioKernel._execute_core_tool
server.py:StudioRequestHandler.do_GET
source_views.py:resolve_python_view
"""
# The person at the page sees it, or it is written, counted, hashed, compared or only looked at for tags and names.
# `Pilots._read` and `Work._write` read so only for an agent that the person lets act as themselves.
# `_read` of `agent_shell` looks up what has to be left out of a terminal's text.
# `by_hand` and `replaced`: only the person may ask for these (`_by_hand` of the server), and the texts go into the file or the step for Undo.
# `_no_link_in` opens a file without the right to read it (O_PATH) and asks only for its name.
PERSON_OR_WRITING = """
agent_policy.py:KVOSPolicy.left_unloaded
text_search.py:look
text_search.py:replaced
by_hand.py:make
by_hand.py:_take
by_hand.py:_texts_as_they_are
guardrails.py:_no_link_in
git_source.py:_index_of
pilots.py:Pilots._read
pilot_work.py:Work._mark
pilot_work.py:Work._write_now
kernel.py:StudioKernel.read_changed_files
kernel.py:StudioKernel._follow_renamed.look
kernel.py:StudioKernel._know_again
kernel.py:StudioKernel.check_project
kernel.py:StudioKernel._agent_hid
kernel.py:StudioKernel._find_passages
arena.py:ArenaEngine.capture_index_snapshot
cockpit_actions.py:CockpitActions._apply
coding_workspace_api.py:_lines_in
coding_workspace_api.py:_scan_skill_dir
coding_workspace_api.py:get_git_file_diff
coding_workspace_api.py:scan_project_customizations
kernel.py:StudioKernel._expand_and_hash_library_paths
kernel.py:StudioKernel._read_frontmatter_head
kernel.py:StudioKernel._read_sidecar_comments_unlocked
kernel.py:StudioKernel._whole_text
kernel.py:StudioKernel.commit_files
kernel.py:StudioKernel.inspect_turn_frame._safe_reader
kernel.py:StudioKernel.resolve_comment
kernel.py:StudioKernel.split_file
kernel.py:StudioKernel.write_file
kernel.py:StudioKernel._undo_step
kernel.py:StudioKernel._moved_to.text_of
second_try.py:_bytes_of
undo_marks.py:mark_now
undo_marks.py:_bytes
undo_marks.py:_through
undo_shelf.py:Shelf.tidy
git_reading.py:git_may_change
kernel.py:StudioKernel.cut_from_editor
arena.py:ArenaEngine.stream_turn
portable_api.py:build_immutable_workspace_manifest
server.py:StudioRequestHandler.do_POST
time_machine.py:StudioTimeMachineDB.inspect_turn_frame_with_drift
hidden_marks.py:HiddenMarks._text
agent_runs.py:AgentRuns._on_disk
definitions.py:_bytes
definitions.py:_read
coding_workspace_api.py:get_git_before
agent_shell.py:_read
take_back.py:take_back thrown_away.py:ThrownAway._now
"""
# No file of the workspace that a person loads: Studio's own state and pages, settings, receipts, media, the machine.
OWN = """
going_on.py:Line.write
going_on.py:Lines._notes
going_on.py:Lines._take_in
talks.py:Open.others
going_on.py:_started
adapters.py:_inspect_helios_cgroup
adapters.py:_parse_cgroup_memory_file
adapters.py:_read_host_meminfo
hidden_output.py:HiddenOutput.note
hidden_output.py:files_shown
printed_lines.py:_text_of
hidden_output.py:in_last_commit
hidden_output.py:OpenFiles._find
server.py:StudioRequestHandler._handle_terminals
terminals.py:Session._name_of
terminals.py:CommandOver.left_at_once
ran_on.py:Programs.goes_on_without_us
ran_on.py:_as_git_has
ran_on.py:grew
agent_shell.py:_use
agent_runs.py:Texts.note
ordinary_harm.py:_ours
agent_gateway.py:AgentTelemetryLog._load_existing
terminals.py:somebody_else
agent_gateway.py:AgentTelemetryLog.record
arena.py:ArenaEngine.list_traces
arena.py:ArenaEngine.load_trace
brick_fronts.py:FrontStore.__init__
brick_fronts.py:FrontStore._claim
brick_fronts.py:FrontStore._write
brick_fronts.py:FrontStore.text
kept.py:Neighbours._claim
kept.py:Neighbours._others
catalog.py:StudioCatalog.refresh_receipts
cloud_lists.py:Lists._read
cloud_providers.py:CloudProviderManager._load_settings
cloud_providers.py:TieredSecretStore._get_or_create_master_key
cloud_providers.py:TieredSecretStore._read_file_vault
cloud_providers.py:_atomic_write_0600
cockpit_actions.py:verify_files
cockpit_media.py:CockpitMediaManager.create_session
cockpit_media.py:CockpitMediaManager.open_verified_media
cockpit_ops.py:_probe_local_artifact
cockpit_telemetry.py:load_sidecar_telemetry
cockpit_telemetry.py:read_allowlisted_retro_records
coding_ab.py:CodingABCoordinator._load_latest_session
config_registry.py:RuntimeConfigStore._load
config_registry.py:RuntimeConfigStore._read_compose_mode
cuts.py:CutList._change
cuts.py:CutList._read
cuts.py:CutList.meet
cuts.py:CutList.passages
cuts.py:on_disk
cuts.py:CutList._same_seal
cuts.py:list_for_chat.expected
coding_ab.py:CodingABCoordinator._copies_of_this_folder
cuts.py:CutList._write
cuts.py:CutList.repeated
cuts.py:CutList.note_repeated
cut_answers.py:_said_in
desk.py:Desk._write
desk.py:Desk.change
desk.py:Desk.listen
desk.py:Desk.listening
desk.py:Desk.read
desk.py:Desk.threads
docs_kb.py:CompanionKBIndex._read_kb_text
docs_kb.py:CompanionKBIndex.get_llms_txt
graph.py:StudioGraph._load
project_class.py:ProjectClass.now
guardrails.py:GuardrailsEngine._keep_damaged_file
guardrails.py:GuardrailsEngine._read_rules
file_tags.py:HeadReader.tags
guardrails.py:GuardrailsEngine.recent_audit
guardrails.py:GuardrailsEngine.record_audit
guardrails.py:GuardrailsEngine.safe_read_text
hardware.py:_probe_host_ram_gib
hardware.py:verify_and_install_artifact
harness_bridge.py:HarnessBridge._agy_history
mcp_connector.py:_notes
mcp_connector.py:Connector._keep_key
mcp_connector.py:Connector._own_key
mcp_connector.py:Connector._every_key
mcp_connector.py:stored_keys
server_keys.py:_of_list
key_texts.py:KeyTexts._text
started_by.py:_from_proc
started_by.py:_had
started_by.py:_marks
pilot_rights.py:Rights._change
pilot_rights.py:Rights._kept
pilot_rights.py:Rights._put
pilot_rights.py:Rights._seals
ordinary_harm.py:_ours
ordinary_harm.py:_stat
pilot_rights.py:Rights._set_aside_if_damaged
pilots.py:Pilots._renew
pilots.py:Pilots.close
harness_bridge.py:HarnessBridge._codex_head
harness_bridge.py:HarnessBridge._codex_titles
harness_bridge.py:HarnessBridge._json
harness_bridge.py:HarnessBridge._plan
harness_bridge.py:Tail._read
harness_bridge.py:_read_db
harness_bridge.py:processes
kernel.py:StudioKernel._load_persisted_pinned_libraries
named_sets.py:alone
named_sets.py:read
kernel.py:StudioKernel._load_persisted_vault
kernel.py:StudioKernel._load_runtime_params
kernel.py:StudioKernel._read_host_mem_available_gib
kernel.py:StudioKernel.discover_skins
mcp_client.py:StudioMCPClientManager._load
memory_core.py:MemoryCoreStore.list_checkpoints
memory_core.py:load_checkpoint
memory_core.py:save_checkpoint
mission_control_plugin.py:JsonSnapshotProvider.snapshot
mission_control_plugin.py:LabOpsFileProvider.snapshot
mission_control_plugin.py:MissionControlPluginRegistry.bridge_action
mission_control_plugin.py:MissionControlPluginRegistry.get_retro
mission_control_plugin.py:MissionControlPluginRegistry.queue_action
mission_control_plugin.py:MissionControlPluginRegistry.rate_media
mission_control_plugin.py:_queue_writer
mission_control_plugin.py:_read_decisions_jsonl
mission_control_plugin.py:append_owner_only_jsonl
perf.py:_parse_exp_f3_canon_primer_receipt
perf.py:_parse_phase0_kvb3_io_receipt
perf.py:_parse_phase4_receipt
perf.py:_parse_swebench_ttft_receipt
pi_bridge.py:installed_pi
pipeline_topology.py:ArenaEloLedger._load_unlocked
pipeline_topology.py:_read_safetensors_header
pipeline_topology.py:read_platoear_adapter_metadata
reflection_engine.py:SessionReflectionEngine.run_session_reflection
server.py:StudioRequestHandler._serve_static
starts.py:Start.missing
starts.py:Starts._changed
starts.py:Starts._load
starts.py:_read
starts.py:listened
starts.py:listens_at
starts.py:start_of
loading.py:Loader._begin
loading.py:Loader._take_turn
loading.py:Running.in_its_group
loading.py:_boot
loading.py:_changing
loading.py:_log_lines
loading.py:_mib
loading.py:in_a_terminal
loading.py:left_half
loading.py:not_approved
loading.py:running
kept.py:Neighbours.users
servers.py:named
servers.py:remembered
server.py:_page_build_stamp
second_reader.py:SecondReader.connect
second_try.py:Note.claim
undo_kept.py:UndoKept._own
second_try.py:Note.read
forget_words.py:clean_audit
forget_words.py:in_audit
stopping.py:urlopen
graph.py:_key_in
graph_place.py:GraphPlace._read_note
graph_place.py:GraphPlace.clear_up
graph_place.py:GraphPlace.new_in_project
guardrails.py:GuardrailsEngine._rules_on_disk
hidden_marks.py:HiddenMarks._load
hidden_marks.py:HiddenMarks.locked
record.py:Record._destroy_key
record.py:Record._key
record.py:commit_of
runs_later.py:hooks_folder
runs_later.py:_named_in
stashes.py:_list_of
stashes.py:_marks
"""
# Places that read more than once, with the number, so that one more is noticed too.
TWICE = {
    "going_on.py:Line.write": 2,
    "loading.py:Loader._begin": 3, "loading.py:Running.in_its_group": 2,
    "stashes.py:_list_of": 2,
    "record.py:Record._destroy_key": 2, "record.py:Record._key": 2, "record.py:commit_of": 3,
    "adapters.py:_inspect_helios_cgroup": 2, "brick_fronts.py:FrontStore._write": 2, "cockpit_telemetry.py:load_sidecar_telemetry": 5,
    "coding_ab.py:CodingABCoordinator._load_latest_session": 2, "coding_workspace_api.py:scan_project_customizations": 2,
    "cuts.py:CutList._read": 2, "cuts.py:CutList._write": 2,
    "kernel.py:StudioKernel.read_changed_files": 2, "desk.py:Desk._write": 2, "graph.py:StudioGraph._load": 2, "guardrails.py:GuardrailsEngine.safe_read_text": 2,
    "guardrails.py:GuardrailsEngine._keep_damaged_file": 3,
    "hardware.py:verify_and_install_artifact": 2, "harness_bridge.py:processes": 3, "kernel.py:StudioKernel.discover_skins": 2,
    "kernel.py:StudioKernel.text_for_model": 2, "kernel.py:StudioKernel.list_files": 2,
    "memory_core.py:save_checkpoint": 3, "memory_core.py:load_checkpoint": 2,
    "mission_control_plugin.py:MissionControlPluginRegistry.queue_action": 2, "pipeline_topology.py:read_platoear_adapter_metadata": 2,
    "reflection_engine.py:SessionReflectionEngine.run_session_reflection": 2, "server.py:StudioRequestHandler._serve_static": 6, "stopping.py:urlopen": 2,
    "graph.py:_key_in": 3, "runs_later.py:hooks_folder": 2, "pilots.py:Pilots._renew": 2, "pilot_work.py:Work._write_now": 2, "pilot_rights.py:Rights._put": 2, "started_by.py:_from_proc": 2, "mcp_connector.py:Connector._keep_key": 2, "mcp_connector.py:stored_keys": 2, "hidden_marks.py:HiddenMarks._load": 2,
}

# Who opens a connection by itself, and to whom. Hidden files and keys go only where one of these places sends them.
CONNECTS = {"urlopen", "open_here", "HTTPConnection", "HTTPSConnection", "create_connection", "_http_get_probe", "probe_backend", "discover_backend", "discover_sidecar"}
# To the model server that is in use, or one that the person has named or chosen.
TO_A_SERVER = """
adapters.py:HeliosAdapter._ask_behind_now
adapters.py:HeliosAdapter._get_json
adapters.py:HeliosAdapter._open_stream
adapters.py:HeliosAdapter._post_once
adapters.py:HeliosAdapter.metrics
adapters.py:OpenAIFallbackAdapter._open
adapters.py:_open_with_memory
llama_adapter.py:LlamaCppAdapter._get_json
llama_adapter.py:LlamaCppAdapter._post
llama_adapter.py:LlamaCppAdapter.stream_completion
mcp_client.py:_HttpMCPConnection.notify
mcp_client.py:_HttpMCPConnection._ask
pipeline_topology.py:_probe_ear_sidecar_health
pipeline_topology.py:forward_ear_sidecar_reload
pipeline_topology.py:probe_backend_endpoint
server.py:adapter_for.ask
sidecar_pipeline.py:SidecarOrchestrator._dispatch_request
sidecar_pipeline.py:SidecarOrchestrator._query_backend_model_limits
"""
# To a connected account, with its key. `cloud_lists.py:_pages` sends nothing but the key and asks for the list of models.
TO_A_SERVICE = """
adapters.py:AnthropicAdapter.health
adapters.py:CloudAdapter.input_limit
adapters.py:GeminiAdapter.health
cloud_lists.py:_pages
cloud_models.py:open_here
cloud_providers.py:CloudProviderManager.complete_openrouter_pkce
cloud_providers.py:CloudProviderManager.execute_cloud_chat
"""
# To 127.0.0.1 only, to see which model servers run here, or from `kvdeck mcp` to the Studio that left its note; and the function that all the others go through.
TO_THIS_COMPUTER = """
hardware.py:probe_local_port
loading.py:Loader._until_it_answers
mcp_connector.py:Connector._open
mcp_connector.py:_notes
stopping.py:urlopen
"""


def functions(root: Path):
    """(place, node) of every function, and of the module itself."""
    for p in sorted(root.rglob("*.py")):
        todo = [((), ast.parse(p.read_text(encoding="utf-8")))]
        while todo:
            where, node = todo.pop()
            own, inner = [], [node]
            while inner:
                for c in ast.iter_child_nodes(inner.pop()):
                    if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        todo.append(((*where, c.name), c))
                    else:
                        own.append(c)
                        inner.append(c)
            yield f"{p.relative_to(root).as_posix()}:{'.'.join(where)}", own


def called(nodes) -> collections.Counter:
    names = [getattr(n.func, "attr", None) or getattr(n.func, "id", None) for n in nodes if isinstance(n, ast.Call)]
    return collections.Counter(names)


def test_every_place_that_reads_files_is_known() -> None:
    root = Path(kvlink.studio.__file__).parent
    found, filtered = {}, set()
    for place, nodes in functions(root):
        calls = called(nodes)
        if n := sum(calls[name] for name in READS):
            found[place] = found.get(place, 0) + n
        if calls["as_model_reads"]:
            filtered.add(place)
    groups = [set(g.split()) for g in (MODEL, AGENT_TOOLS, PERSON_OR_WRITING, OWN)]
    known = set().union(*groups)
    assert sum(map(len, groups)) == len(known), "a place stands in two lists"
    new = sorted(set(found) - known)
    assert not new, f"reads files: does a model get this text? Then use kernel.text_for_model. If not, add it to a list here: {new}"
    assert not known - set(found), "these places are gone or have another name"
    assert {p: n for p, n in found.items() if n > 1} == TWICE
    assert groups[0] <= filtered


def test_every_place_that_opens_a_connection_is_known() -> None:
    found = {place for place, nodes in functions(Path(kvlink.studio.__file__).parent) if any(called(nodes)[name] for name in CONNECTS)}
    known = set(f"{TO_A_SERVER}{TO_A_SERVICE}{TO_THIS_COMPUTER}".split())
    assert not found - known, "opens a connection: to whom, when, and what goes along? Then add it to a list here"
    assert not known - found, "these places are gone or have another name"


# --- With a rule in place -------------------------------------------------------------------------

WORD = "HUNTER-TWO"
FILE = f"# notes\n\nThe door opens with {WORD} today.\n" + "The ash grows by the river.\n" * 60
CODE = "def ordinary(x):\n    return x\n\ndef login_HUNTER_TWO():\n    return 1\n" + "".join(f"def f{i}():\n    return {i}\n" for i in range(40))


class Model(FrontAdapter):
    """Keeps what every question carried, with the text of the joined bricks."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def health(self, *a, **kw):
        return {"live": True, "reachable": True, "online": True, "ok": True, "model_id": "m"}

    def stream_completion(self, *a, brick_ids=None, **kw):
        joined = [t for h in brick_ids or self.joined for t in self.made.get(h, ())]
        self.asked.append(json.dumps(kw.get("messages") or a, default=str) + "\n".join(joined))
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


class TextModel(Model):
    supports_kv_bricks = False


@pytest.fixture()
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    made = []

    def make(model=Model, rule: bool = True) -> StudioKernel:
        ws = tmp_path / f"ws{len(made)}"
        ws.mkdir()
        (ws / "a.md").write_text(FILE, encoding="utf-8")
        (ws / "b.md").write_text("The birch grows on the hill.\n" * 60, encoding="utf-8")
        (ws / "m.py").write_text(CODE, encoding="utf-8")
        (ws / "n.py").write_text(CODE.replace("HUNTER_TWO", "other"), encoding="utf-8")
        k = StudioKernel(ws, adapter=model(), state_dir=tmp_path / f"state{len(made)}")
        if rule:
            monkeypatch.setattr(k, "as_model_reads", lambda rel, text: text.replace(WORD, "[gap]").replace("HUNTER_TWO", "gap"))
        made.append(k)
        return k

    yield make
    for k in made:
        k.close()


def by_set(k: StudioKernel) -> None:
    k.mount_file("a.md")
    snap = k.save_snapshot("s")["snapshot"]["id"]
    k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "a.md"))
    k.vault_bricks.clear()
    assert k.restore_snapshot(snap)["ok"]


def by_lens(k: StudioKernel) -> None:
    k.mount_file("a.md")
    k.activate_lens(k.active_lens_id)


def by_conversation(k: StudioKernel) -> None:
    k.mount_file("a.md")
    home = k.active_thread_id
    k.create_thread()
    k.select_thread(home)


def by_swap(k: StudioKernel) -> None:
    k.swap_brick(k.mount_file("b.md")["brick"]["id"], path="a.md")


WAYS = {
    "by name": lambda k: k.mount_file("a.md"),
    "by the tool of an agent": lambda k: k._execute_core_tool("kv_mount_file", {"path": "a.md"}, "agent"),
    "a part": lambda k: k.mount_subdoc("a.md", start_char=0, end_char=400),
    "a part by a word": lambda k: k.mount_subdoc("a.md", slice_key="door"),
    "a set": by_set,
    "a lens": by_lens,
    "another conversation and back": by_conversation,
    "a swap": by_swap,
    "scout": lambda k: k.run_blindspot_scout(task="What opens the door?", scout_paths=["a.md"]),
    "helper agent": lambda k: k.run_transient_subagent(task="What opens the door?", paths=["a.md"]),
    "compare": lambda k: list(ArenaEngine(k).stream_turn("What opens the door?", mount_files=["a.md"])),
    "names in the map": lambda k: (k.mount_file("m.py"), k.mount_file("n.py")),
    "names of files beside it": lambda k: (k.mount_file("n.py"), k.mount_file("b.md")),
}


def what_a_model_gets(k: StudioKernel, way: str) -> str:
    WAYS[way](k)
    list(k.stream_chat("What opens the door?", enable_tools=False))
    return "\n".join([*k.adapter.asked, *(str(b["content"]) for b in k.active_bricks)])


@pytest.mark.parametrize("way", WAYS)
def test_a_rule_for_models_holds_on_every_way(start, way: str) -> None:
    text = what_a_model_gets(start(), way)
    assert "The ash grows" in text or "ordinary" in text or "n.py" in text
    assert WORD not in text and "HUNTER_TWO" not in text


def test_without_a_rule_the_text_is_there(start) -> None:
    """So the test above can fail."""
    k = start(rule=False)
    assert WORD in what_a_model_gets(k, "by name")
    assert k.text_for_model("a.md") == k.guardrails.safe_read_text("a.md")


@pytest.mark.parametrize("model", [Model, TextModel])
@pytest.mark.parametrize("rule", [True, False])
def test_the_opening_of_a_coding_run(start, model, rule: bool) -> None:
    k = start(model, rule)
    k.mount_file("a.md")
    list(k.run_coding_agent_turn("Say hello, use no tool.", max_rounds=1, context_mode="kv_os"))
    assert k.adapter.asked and (WORD in "".join(k.adapter.asked)) is not rule


@pytest.mark.parametrize("model", [Model, TextModel])
def test_a_file_with_a_cut_can_be_hidden_too(start, monkeypatch: pytest.MonkeyPatch, model) -> None:
    """Also when the cut is the tag itself: the file is hidden by what is in it, not by what a model would read."""
    k = start(model)
    k.mount_file("a.md")
    k.mount_file("b.md")  # the pretended server would use its last bricks if none were named
    assert WORD not in k.read_for_model("a.md")[0]
    (k.workspace_root / "a.md").write_text("---\ntags: [private]\n---\n" + FILE, encoding="utf-8")
    monkeypatch.setattr(k, "as_model_reads", lambda rel, text: text.replace("tags: [private]", "[gap]"))
    with pytest.raises(FileNotFoundError):
        k.read_for_model("a.md")
    list(k.stream_chat("What opens the door?", enable_tools=False))
    list(k.run_coding_agent_turn("Say hello, use no tool.", max_rounds=1))
    k.run_blindspot_scout(task="t", scout_paths=["a.md"])
    assert "birch" in k.adapter.asked[0] and "The door opens" not in "".join(k.adapter.asked)

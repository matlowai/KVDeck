"""The search gives as many hits as are asked for, and a short list is the beginning of a long one."""
from kvlink.studio import found_files
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel


def _project(tmp_path, files):
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, text in files.items():
        (ws / name).write_text(text)
    return StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:1"), state_dir=tmp_path / "state")


def test_more_than_thirty_hits(tmp_path):
    k = _project(tmp_path, {f"f{i:02}.py": f"def lantern_{i}():\n    return {i}\n" for i in range(45)})
    try:
        assert len(k.mem_search_query("lantern", top_k=200)["hits"]) == 45
        first, all_hits = k.mem_search_query("lantern", top_k=30)["hits"], k.mem_search_query("lantern", top_k=200)["hits"]
        assert len(first) == 30 and [h["path"] for h in first] == [h["path"] for h in all_hits][:30]
        assert len(k.mem_search_query("lantern")["hits"]) == 10 and len(k.mem_search_query("lantern", top_k=0)["hits"]) == 1
    finally:
        k.close()


def test_a_long_file_does_not_crowd_out_the_others(tmp_path):
    long = "\n\n".join(f"def part_{i}():\n    # lantern lantern lantern lantern\n    return {i}\n" + "    # filler\n" * 40 for i in range(700))
    k = _project(tmp_path, {"long.py": long, "short.py": "x = 1\n" * 30 + "# one lantern among many other words " + "that say nothing at all " * 20})
    try:
        assert {h["path"] for h in k.mem_search_query("lantern", top_k=100)["hits"]} == {"long.py", "short.py"}
    finally:
        k.close()


def test_hidden_files_take_nobodys_place(tmp_path):
    k = _project(tmp_path, {**{f"secret_{i:03}.py": "# lantern lantern lantern\n" for i in range(520)}, "open.py": "x = 1\n" * 30 + "# one lantern among many other words\n"})
    try:
        rules = k.guardrails.get_policy()
        k.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": "secret_*", "mode": "deny"}]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        assert [(h["path"], "fts5" in h["rrf_breakdown"]) for h in k.mem_search_query("which words stand beside the lantern")["hits"]] == [("open.py", True)]
    finally:
        k.close()


def test_the_model_hears_how_many_more_were_found(tmp_path):
    k = _project(tmp_path, {f"f{i:02}.py": f"def lantern_{i}():\n    return {i}\n" for i in range(45)})
    try:
        res = k.mem_search_query("lantern")
        assert res["found"] == 45 and found_files.how_many(res)["not_shown"].startswith("At least 35 more files match")
        assert found_files.how_many(k.mem_search_query("lantern", top_k=99)) == {}
        assert "37 more files match" in k.tool_registry.dispatch_unified_tool("mem.search", {"query": "lantern"})["raw_text"]
    finally:
        k.close()


def test_the_next_ones(tmp_path):
    k = _project(tmp_path, {f"f{i:02}.py": f"def lantern_{i}():\n    return {i}\n" for i in range(45)})
    try:
        every = [h["path"] for h in k.mem_search_query("lantern", top_k=99)["hits"]]
        pages = [k.tool_registry.dispatch_unified_tool("mem.search", {"query": "lantern", "top_k": 20, "skip": at}) for at in (0, 20, 40)]
        assert [h["path"] for p in pages for h in p["hits"]] == every and len(every) == 45
        assert "5 more files match" in pages[1]["raw_text"] and "skip=40" in pages[1]["raw_text"] and "more files" not in pages[2]["raw_text"]
    finally:
        k.close()


def test_a_name_with_other_capitals_stands_behind_the_exact_one_and_before_the_rest(tmp_path):
    noise = {f"n{i}.md": "# release label release label\n" * 9 for i in range(9)}
    k = _project(tmp_path, {**noise, "a.py": "x = 1\nRELEASE_LABEL = 'v2'\n", "b.py": "# mentions release_label\n", "c.py": "def Release_Label():\n    pass\n", "d.py": "class Marker:\n    pass\n", "e.py": "# a marker\n"})
    try:
        hits = k.mem_search_query("release_label", top_k=30)["hits"]
        assert [h["path"] for h in hits[:3]] == ["b.py", "c.py", "a.py"] and hits[2]["at"] == "L2: RELEASE_LABEL = 'v2'"
        assert [h["path"] for h in k.mem_search_query("RELEASE_LABEL")["hits"]][0] == "a.py"
        hits = k.mem_search_query("marker")["hits"]
        assert [h["path"] for h in hits[:2]] == ["e.py", "d.py"] and hits[1]["at"].startswith("L1: class Marker")
    finally:
        k.close()


def test_among_files_that_hold_a_plain_word_the_better_match_comes_first(tmp_path):
    k = _project(tmp_path, {"a.md": "word " * 300 + "config\n", "z.md": "config config config\n"})
    try:
        assert [h["path"] for h in k.mem_search_query("config")["hits"]] == ["z.md", "a.md"]
    finally:
        k.close()


def test_the_coding_agent_has_the_same_search(tmp_path):
    k = _project(tmp_path, {"lamp.py": "def lantern():\n    return 1\n", "secret.py": "# lantern lantern\n"})
    try:
        rules = k.guardrails.get_policy()
        k.update_guardrails_policy({**rules, "rules": [*rules["rules"], {"pattern": "secret.py", "mode": "deny"}]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
        box = CodingToolbox(k)
        assert "mem_search" in [s["name"] for s in box.tool_specs()]
        got = box.execute("mem_search", {"query": "the lantern is dark"})
        assert got["ok"] and [h["path"] for h in got["hits"]] == ["lamp.py"] and "secret" not in str(got)
    finally:
        k.close()

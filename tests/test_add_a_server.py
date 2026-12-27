""""Add a server…" in the menu with the models: KVDeck asks the address that the person names and keeps it in its own file, never in `servers.json`."""
from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import servers
from test_page_first_round import needs_node, node
from test_servers import Lists, file, here, menu, studio  # noqa: F401
from test_stop_answer import Studio, studios  # noqa: F401

ADD = "/api/studio/local_model"


def at(s: Any) -> str:
    return f"http://127.0.0.1:{s.server_address[1]}"


def rows(s: Studio, address: str) -> list[dict[str, Any]]:
    return [b for b in menu(s) if b["backend_url"] == address]


@pytest.fixture()
def many() -> Iterator[Any]:
    class Many(Lists):
        names = ["a:latest", "b", "nomic-embed-text"]

        def do_GET(self) -> None:
            body = json.dumps({"object": "list", "data": [{"id": n} for n in self.names]} if self.path == "/v1/models" else {}).encode()
            self.send_response(200 if self.path == "/v1/models" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s = ThreadingHTTPServer(("127.0.0.1", 0), Many)
    threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True).start()
    s.names = Many  # type: ignore[attr-defined]
    yield s
    s.shutdown()
    s.server_close()


def test_what_people_type() -> None:
    same = "http://192.168.1.20:8000"
    for typed in ("192.168.1.20:8000", " http://192.168.1.20:8000/ ", f"{same}/v1", f"{same}/v1/", f"{same}/v1/models", f"{same}/v1/chat/completions"):
        assert servers.address_of(typed) == same, typed
    assert servers.address_of("box:8000/llm/v1") == "http://box:8000/llm" and servers.address_of("https://127.0.0.1:1") == "https://127.0.0.1:1"
    for typed, says in {"": "not an address", "ftp://127.0.0.1:1": "not an address", "127.0.0.1:99999": "not an address", "llama-server -m x": "not an address",
                        "http://me:secret@127.0.0.1:1": "without a name, a password", "127.0.0.1:1/v1?key=secret": "without a name, a password",
                        "https://api.example.com/v1": "cloud account", "8.8.8.8:80": "cloud account"}.items():
        with pytest.raises(ValueError, match=says) as said:
            servers.address_of(typed)
        assert "secret" not in str(said.value)


def test_a_server_is_added_and_is_there_again_after_a_restart(studio: Studio, file: Path, here: Any) -> None:  # noqa: F811
    file.write_text(before := json.dumps({"servers": []}))
    assert not rows(studio, at(here)) and here.asked == []
    assert studio.post(ADD, {"add": at(here)[7:] + "/v1"})["added"] == ["org/found-here"]
    (row,) = rows(studio, at(here))
    assert row["state"] == "runs" and row["added"] and row["context_window"] == 4096
    assert file.read_text() == before  # the person's own file

    studio.kernel.servers = servers.Known()  # KVDeck starts anew: nobody is asked, the name is known all the same
    here.asked.clear()
    (row,) = rows(studio, at(here))
    assert (row["model_id"], row["state"]) == ("org/found-here", "not_asked") and here.asked == []
    chosen = studio.post("/api/studio/backend/select", {"backbone_id": row["id"]})
    assert chosen["ok"] and studio.kernel.adapter.base_url == at(here)


def test_a_server_on_another_computer_is_only_asked_when_the_person_says_so(studio: Studio, here: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core import backend_discovery

    asked, real = [], backend_discovery.model_at_home

    def elsewhere(url: str, *a: Any, **k: Any) -> Any:
        asked.append(url)
        return real(at(here) if "192.168" in url else url, *a, **k)

    monkeypatch.setattr(backend_discovery, "model_at_home", elsewhere)
    there = "http://192.168.1.20:8000"
    assert studio.post(ADD, {"add": there})["added"] and asked == [there]
    studio.kernel.servers = servers.Known()
    asked.clear()
    studio.post("/api/studio/backend/probe", {"here": True})  # the menu is opened
    assert there not in asked and rows(studio, there)[0]["state"] == "not_asked"
    studio.post("/api/studio/backend/probe", {})  # Look again
    assert there in asked and rows(studio, there)[0]["state"] == "runs"


def test_what_does_not_fit_is_not_kept(studio: Studio, many: Any) -> None:  # noqa: F811
    many.names.names = ["nomic-embed-text"]
    assert "names no model to chat with" in studio.post(ADD, {"add": at(many)})["error"]
    assert "No model server answers at http://127.0.0.1:9," in studio.post(ADD, {"add": "127.0.0.1:9"})["error"]
    assert "need their port" in studio.post(ADD, {"add": "http://127.0.0.1"})["error"]
    assert not studio.kernel.servers.starts.added() and not rows(studio, at(many)) and not [b for b in menu(studio) if b.get("added")]


def test_all_its_models_stand_there_and_go_together(studio: Studio, many: Any) -> None:  # noqa: F811
    assert studio.post(ADD, {"add": at(many)})["added"] == ["a:latest", "b"]
    assert studio.post(ADD, {"add": at(many).replace("127.0.0.1", "localhost")})["added"]  # the same one, written in another way
    assert [r["model_id"] for r in rows(studio, at(many))] == ["a:latest", "b"] and len(studio.kernel.servers.starts.added()) == 1
    many.names.names = ["a:latest", "c"]
    studio.kernel.look_for_servers()
    studio.kernel.servers = servers.Known()
    assert [r["model_id"] for r in rows(studio, at(many))] == ["a:latest", "c"]  # what it had when it was asked last
    studio.post(ADD, {"forget": rows(studio, at(many))[0]["id"]})
    assert not rows(studio, at(many)) and not studio.kernel.servers.starts.added()
    studio.kernel.look_for_servers(others=True)
    assert not rows(studio, at(many))


def test_the_persons_own_file_goes_first(studio: Studio, file: Path, here: Any) -> None:  # noqa: F811
    studio.post(ADD, {"add": at(here)})
    file.write_text(json.dumps({"servers": [{"name": "Mine", "address": at(here), "model": "org/found-here"}]}))
    (row,) = rows(studio, at(here))
    assert row["name"] == "Mine" and not row.get("added")
    studio.post(ADD, {"forget": row["id"]})
    assert rows(studio, at(here))


def test_two_kvdecks_and_a_file_of_an_older_one(studio: Studio, file: Path, here: Any, many: Any) -> None:  # noqa: F811
    kept = file.with_name("starts.json")
    kept.write_text(json.dumps({"seen": [], "commands": {"k": {"confirmed": True}}}))
    one, two = servers.Known(), servers.Known()
    one.add(at(here))
    two.add(at(many))
    assert {a for a, *_ in one.starts.added()} == {at(here), at(many)}
    assert json.loads(kept.read_text())["commands"] == {"k": {"confirmed": True}}
    kept.write_text(json.dumps({"seen": [], "commands": {}, "added": [{"address": "x"}, 3, {"address": at(here), "adapter": "openai", "models": "no"}]}))
    assert one.starts.added() == [] and one.rows()


@needs_node
def test_the_form_and_the_button_beside_a_server() -> None:
    list_ = [{"id": "a", "model_id": "One", "backend_url": "http://h:1", "state": "runs", "added": True}, {"id": "b", "model_id": "Two", "backend_url": "http://h:2", "state": "runs", "added": True},
             {"id": "c", "model_id": "Three", "backend_url": "http://h:2", "state": "runs", "added": True}, {"id": "d", "model_id": "Four", "backend_url": "http://h:3", "state": "runs"}]
    closed, opened = node(f"""
      const {{ whoSectionHtml }} = await import("./studio_v2/modules/who_answers.js");
      const say = (addServer) => whoSectionHtml({{ topology: {{ brain: {{ available_backbones: {json.dumps(list_)}, active: {{ id: "a" }} }} }}, addServer, studioState: {{ activeThreadId: "t", threads: [{{ id: "t" }}] }}, cloudProviders: {{}}, chatTurns: [] }}, "x");
      console.log(JSON.stringify([say(undefined), say({{ open: true, typed: '"><b>', wrong: "No <server>" }})]));""")
    assert "Add a server…" in closed and "<form" not in closed
    assert closed.count('data-add-server="off"') == 1 and 'data-add-server-row="b"' in closed and "Take h:2 off the list, with its 2 models" in closed and ">Remove all 2<" in closed  # not the one in use, not one that KVDeck has found itself
    assert "&quot;&gt;&lt;b&gt;" in opened and "No &lt;server&gt;" in opened and "<b>" not in opened


@needs_node
def test_from_the_address_to_the_list() -> None:
    got = node("""
      const { createAddServer, addedLine } = await import("./studio_v2/modules/add_server.js");
      const state = {}, sent = [], drawn = [];
      let answer, models = 0;
      const doc = { querySelector: () => null };
      const s = createAddServer({ state, doc, send: (b) => { sent.push(b); return answer(); }, models: async () => { models += 1; }, render: () => drawn.push({ ...state.addServer }) });
      const out = [];
      s.acts.open();
      state.addServer.typed = " h:1 ";
      answer = async () => { throw new Error("Nobody there"); };
      await s.add(); out.push({ ...state.addServer, models });
      answer = async () => ({ added: ["org/One"] });
      await s.add(); out.push({ ...state.addServer, models });
      s.acts.open(); state.addServer.typed = "h:2";
      let done; answer = () => new Promise((r) => { done = r; });
      const late = s.add();
      await s.add();                       // pressed twice
      s.acts.close(); done({ added: ["Two"] });
      await late; out.push({ ...state.addServer, models });
      console.log(JSON.stringify([out, sent, addedLine(["a", "b", "c", "d"])]));""")
    (wrong, good, cancelled), sent, line = got
    assert wrong == {"open": True, "done": "", "wrong": "Nobody there", "typed": "h:1", "asks": False, "models": 0}
    assert good["open"] is False and good["done"] == "Added: One." and good["typed"] == "" and good["models"] == 1
    assert cancelled["open"] is False and cancelled["done"] == "" and cancelled["models"] == 2  # it was added all the same, so the list shows it
    assert sent == [{"add": "h:1"}, {"add": "h:1"}, {"add": "h:2"}] and line == "Added, with 4 models."

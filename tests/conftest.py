"""For all tests: nobody asks the makers' services for their models. Where no model is named, KVDeck would do that at the start."""
from __future__ import annotations

import ipaddress
import os
import urllib.parse
import uuid
from typing import Any, Iterator

import pytest

from kvlink import host_memory, talk_place
from kvlink.studio import cloud_lists, graph


@pytest.fixture(autouse=True)
def no_limit_of_this_run(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """The pretended model servers run inside the tests. What the tests themselves may use is not their limit."""
    if not getattr(request.module, "LIMITS_ARE_TESTED", False):
        monkeypatch.setattr(host_memory, "limit_room", lambda pid: None)


@pytest.fixture(autouse=True)
def talks_of_the_tests(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Talks go neither into the home folder nor to another test, wherever the tests lie."""
    real, own = talk_place.state_root, tmp_path_factory.getbasetemp() / "talks" / uuid.uuid4().hex[:12]
    monkeypatch.setattr(talk_place, "state_root", lambda: real() if os.environ.get("KVLINK_STATE_DIR") else own)
    monkeypatch.setattr(talk_place, "ends_soon", lambda path: False)
    monkeypatch.delenv("KVDECK_TALKS", raising=False)


@pytest.fixture(autouse=True)
def graphs_of_the_tests(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The same for a graph that is made without a kernel."""
    own = tmp_path_factory.getbasetemp() / "graphs" / uuid.uuid4().hex[:12]
    monkeypatch.setattr(graph, "state_folder", lambda audit_path: own)


@pytest.fixture(autouse=True)
def no_model_server_of_this_computer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list of local models looks at the usual ports, and a real Ollama may stand there. A test that wants one names its port."""
    monkeypatch.setattr("kvlink.studio.servers.ports_here", lambda: [])


@pytest.fixture(autouse=True)
def no_list_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    real = cloud_lists._pages

    def pages(service: str, address: str, key: str) -> Iterator[Any]:
        host = urllib.parse.urlsplit(address).hostname or ""
        try:
            here = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            here = False
        if not here:
            raise OSError("no request to the outside in a test")
        yield from real(service, address, key)

    monkeypatch.setattr(cloud_lists, "_pages", pages)

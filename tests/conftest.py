"""For all tests: nobody asks the makers' services for their models. Where no model is named, KVDeck would do that at the start."""
from __future__ import annotations

import ipaddress
import urllib.parse
from typing import Any, Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import cloud_lists


@pytest.fixture(autouse=True)
def no_limit_of_this_run(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """The pretended model servers run inside the tests. What the tests themselves may use is not their limit."""
    if not getattr(request.module, "LIMITS_ARE_TESTED", False):
        monkeypatch.setattr(host_memory, "limit_room", lambda pid: None)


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

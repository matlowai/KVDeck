"""For all tests: nobody asks the makers' services for their models. Where no model is named, KVDeck would do that at the start."""
from __future__ import annotations

import ipaddress
import urllib.parse
from typing import Any, Iterator

import pytest

from kvlink.studio import cloud_lists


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

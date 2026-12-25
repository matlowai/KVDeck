"""A file that the server refuses to store, because it remembers the state one token behind it and not the one at its end. CPU only."""
from __future__ import annotations

import pytest

from test_cuts import no_graphics_card  # noqa: F401
from test_parked_files import k  # noqa: F401

SAYS = {"error": {"message": "kv/extract terminal checkpoint published only 576 of 1280 tokens"}}


@pytest.fixture()
def refuses(k, monkeypatch):  # noqa: F811
    """The server refuses the file elm at every try until its text was the front of another brick, like Flare."""
    real, k.asked, k.read = k.server.post, [], False
    k.heals = True

    def post(path: str, body: dict, timeout: float = 0):
        if path == "/v1/kv/extract":
            text, front = body["body_text"], body.get("primer_text") or ""
            k.asked.append(body["brick_id"])
            if "elm_59" in front and k.heals:
                k.read = True
            elif "elm_59" in text and not k.read or "elm_59" in front:
                return 500, SAYS
        return real(path, body, timeout)

    monkeypatch.setattr(k.adapter, "_post", post)
    return k


def test_the_file_is_read_as_a_front_and_then_stored(refuses) -> None:
    k = refuses
    k.mount_file("elm.py")
    events = list(k.stream_chat("hello", context_mode="kv_os"))
    assert not [p for e, p in events if e == "error"]
    first, helper, again = [h for h in k.asked if "elm" in h][:3]
    assert first == again and helper == f"{first}_again"
    assert [h for h in k.server.joined[-1] if "elm" in h] and not [h for h in k.server.held if h.endswith("_again")]


def test_a_server_that_goes_on_refusing_is_asked_twice_only(refuses) -> None:
    k = refuses
    k.heals = False
    with pytest.raises(RuntimeError, match="published only"):
        k.adapter.extract_brick("elm", (k.workspace_root / "elm.py").read_text(), "")
    assert len(k.asked) == 2 and not [h for h in k.server.held if h.endswith("_again")]

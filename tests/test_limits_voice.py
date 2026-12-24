"""A long spoken turn reaches the model from its first word. No model, no network, no GPU."""
from __future__ import annotations

import asyncio
from typing import Any

from kvlink.chimera.direct_audio_ws_server import DirectAudioSkydiveSession

SECOND = 50  # frames of 20 ms


def _hold(seconds: int) -> bytes:
    """What the session keeps of a push-to-talk turn whose every second has its own value."""
    got: list[bytes] = []

    async def run() -> None:
        async def brain(ctx: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "brain_mode": "live", "content": "<say>Yes.</say>", "token_ids": [1]}

        s = DirectAudioSkydiveSession(session_id="long", brain_turn_fn=brain)
        await s.start()
        try:
            await s.handle_control_message({"type": "ptt_start"})
            for i in range(seconds):
                for _ in range(SECOND):
                    await s.ingest_pcm_frame((1000 + i).to_bytes(2, "little", signed=True) * 320)
            got.append(bytes(s._utterance_pcm))
        finally:
            await s.close()

    asyncio.run(run())
    return got[0]


def test_a_minute_of_speech_keeps_its_beginning() -> None:
    pcm = _hold(60)
    assert int.from_bytes(pcm[:2], "little") == 1000, f"{len(pcm) / 32000:.0f} of 60 seconds are left"
    assert len(pcm) == 60 * 32_000

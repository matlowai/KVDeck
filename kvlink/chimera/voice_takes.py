"""Optional recordings of spoken replies: what was sent, and what the page really played.

Off unless KVLINK_RECORD_VOICE is 1. Each reply becomes files that share one name:
  <name>_sent.wav    the exact sound the server sent, joined
  <name>_sent.json   when each piece left, the voice seed and the words
  <name>_played.wav  the page's own output, gaps included
  <name>_played.json when each piece arrived and was scheduled, and how late the page ran
Only the reply is recorded, never the microphone. Files stay on this computer.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Optional, Sequence
import wave

MAX_PLAYED_BYTES = 40_000_000  # about seven minutes at 48 kHz


def recording_on() -> bool:
    return os.environ.get("KVLINK_RECORD_VOICE", "") == "1"


def takes_dir() -> Path:
    base = os.environ.get("KVLINK_VOICE_TAKES_DIR") or os.path.expanduser("~/.local/state/kvlink/voice_takes")
    return Path(base)


def take_name(session_id: Any, epoch: Any) -> str:
    sid = re.sub(r"[^A-Za-z0-9_-]", "", str(session_id))[:60]
    if not sid:
        raise ValueError("session_id is required")
    return f"{sid}_e{int(epoch):04d}"


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm)


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def save_sent(
    *, session_id: str, epoch: int, turn_id: int, pieces: Sequence[tuple[float, bytes]], rate: int, text: str, seed: Optional[int]
) -> Optional[str]:
    if not pieces:
        return None
    folder, name = takes_dir(), take_name(session_id, epoch)
    folder.mkdir(parents=True, exist_ok=True)
    _write_wav(folder / f"{name}_sent.wav", b"".join(p for _, p in pieces), rate)
    t0 = pieces[0][0]
    _write_json(
        folder / f"{name}_sent.json",
        {
            "name": name,
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "turn_id": turn_id,
            "text": text,
            "voice_seed": seed,
            "rate": rate,
            "pieces": [{"sent_ms": round(1000 * (t - t0), 1), "ms": round(500 * len(p) / rate, 1)} for t, p in pieces],
        },
    )
    return name


def save_played(body: Mapping[str, Any]) -> dict[str, Any]:
    name = take_name(body.get("session_id"), body.get("epoch", 0))
    rate = int(body.get("rate") or 0)
    if not 8_000 <= rate <= 192_000:
        raise ValueError("rate must be between 8000 and 192000")
    pcm = base64.b64decode(str(body.get("pcm16_b64") or ""), validate=True)
    if len(pcm) % 2 or len(pcm) > MAX_PLAYED_BYTES:
        raise ValueError("pcm16_b64 is not whole 16-bit samples, or is too long")
    folder = takes_dir()
    folder.mkdir(parents=True, exist_ok=True)
    _write_wav(folder / f"{name}_played.wav", pcm, rate)
    keep = ("rate", "first_block_s", "pieces", "ended", "late_ms", "lost_blocks", "browser")
    _write_json(folder / f"{name}_played.json", {"name": name, **{k: body.get(k) for k in keep}})
    return {"ok": True, "name": name}

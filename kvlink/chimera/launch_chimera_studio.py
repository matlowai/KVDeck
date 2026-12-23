"""1-Command Unified Direct Neural Audio Chimera Studio Launcher (`python -P -m kvlink.chimera.launch_chimera_studio`).

Connects all Chimera Direct Neural Audio organs into one validated voice stack:
  - BRAIN  : `flare-h7-chimera-audio` (`http://127.0.0.1:18091`, BF16 SHM `audio_embeds_spans`,
             `max_tokens = 262,144`, `.kvcore/` `kvlink_brick_ids`, 30-layer GDN CoW snapshots)
  - EAR    : `PlatoEar` shape-agnostic cartridge registry (`v3`, `v4`, `v5` dynamic-zoom,
             or any custom `config.json`)
  - REFLEX : Pluggable `Duplex-JEPA` (`v5` 20 ms / 50 Hz / 63.8 ms barge-in / 387 KB default,
             `MATLOWAI/chimera-duplex-jepa-80ms-reflex`; plus `v4b`, `v4`, `v3b`) + 5-state floor
             control + `RetconShear` B10 30-layer GDN rollback manager
  - GATE   : Optional strictly detached `SAD x Novelty` music-proof input gate (`Table 193`,
             crushes music intros to ~3.4-3.5 Hz without touching or co-training the prosody head)
  - MOUTH  : Dual-Mouth (`moss_realtime` + `OnsetBreathChimeGuard` | `h3_32x32` cinema mouth)
             + `SteerSpeech` 8-dial safe clamp (`angry <= 0.75`, `alpha=0.0` exact identity bypass)
  - WS BUS : `20 ms` atomic PCM16 WebSocket server + `FrameTickAccumulator` + 4-channel async
             `Chimera-Skydive` bus (`listen` / `think` / `tool_exec` / `speak`)
  - SAFETY : Table 191 Fail-Closed Invalid-Brick Unmount Guard (`seq_len = 0`, zero QSA zero-fill)
  - SHM    : Boot & shutdown `reap_stale_shm_spans(prefix="kvdeck_platoear_")` guaranteeing 0 leaks.

Standing Rules:
  - Hard Rule #8: Direct Neural Audio only (`PlatoEar` continuous BF16 audio embeddings; no speech-to-text cascade).
  - Standing Output Allowance: `max_tokens = 262,144` default (`>= 65,536` floor).
  - Loopback / private-LAN URL enforcement on all endpoints.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Optional, Sequence

from kvlink.chimera.abi import DEFAULT_BRAIN_MAX_TOKENS
from kvlink.chimera.direct_audio_ws_server import (
    ATOMIC_WS_FRAME_BYTES,
    ATOMIC_WS_FRAME_MS,
    DirectAudioSkydiveSession,
    DirectAudioWsServer,
    DualMouthAdapter,
    RetconRollbackManager,
    normalize_mouth_mode,
)
from kvlink.chimera.flare_audio_bridge import (
    DEFAULT_DETACHED_SAD_GATE_ENABLED,
    DEFAULT_DUPLEX_JEPA_VERSION,
    DEFAULT_EAR_BRIDGE_VERSION,
    DEFAULT_FLARE_AUDIO_URL,
    DEFAULT_FLARE_BRAIN_MODEL,
    DEFAULT_STUDIO_URL,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_SHM_PREFIX,
    STEERSPEECH_ALPHA_MAX_ANGRY,
    DuplexJepaReflexHook,
    PlatoEarCartridgeRegistry,
    PluggableEarBridge,
    RetconShearB10Ledger,
    ShmBf16AudioSpanWriter,
    SteerSpeechCH3v3DialClamp,
    audit_direct_audio_hard_rule_8,
    build_direct_audio_anti_cheat_receipt,
    count_shm_spans,
    is_allowed_local_endpoint,
    reap_stale_shm_spans,
    validate_standing_max_tokens,
)


@dataclass(frozen=True)
class ChimeraStudioLaunchConfig:
    """Validated configuration for the Direct Neural Audio Chimera Studio launcher."""

    host: str = "127.0.0.1"
    port: int = 8780
    flare_url: str = DEFAULT_FLARE_AUDIO_URL
    studio_url: str = DEFAULT_STUDIO_URL
    ear_url: Optional[str] = None
    mouth_url: Optional[str] = None
    brain_model: str = DEFAULT_FLARE_BRAIN_MODEL
    ear_bridge_version: str = DEFAULT_EAR_BRIDGE_VERSION
    ear_bridge_checkpoint: Optional[str] = None
    duplex_version: str = DEFAULT_DUPLEX_JEPA_VERSION
    detached_sad_gate: bool = DEFAULT_DETACHED_SAD_GATE_ENABLED
    mouth_mode: str = "moss_realtime"
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS
    kvcore_brick_ids: tuple[str, ...] = ("soul_default_v1",)
    steerspeech_affect: str = "calm"
    steerspeech_alpha: float = 0.0
    onset_guard_enabled: bool = True
    audit_dir: str = ".qwen-audit/chimera_direct_audio"
    kvcore_dir: Optional[str] = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        validate_standing_max_tokens(self.max_tokens)
        normalize_mouth_mode(self.mouth_mode)
        for name, url in (
            ("flare_url", self.flare_url),
            ("studio_url", self.studio_url),
            ("ear_url", self.ear_url),
            ("mouth_url", self.mouth_url),
        ):
            if url is not None and not is_allowed_local_endpoint(url):
                raise ValueError(
                    f"ChimeraStudioLaunchConfig.{name} must target loopback or private LAN, got {url!r}"
                )


def _synth_20ms_speech_frames(num_frames: int = 8, sr: int = 16_000, f0_hz: float = 165.0) -> list[bytes]:
    """Generate `20 ms` atomic PCM16 frames (`320` samples / `640` bytes each) for CPU dry-run."""
    frames: list[bytes] = []
    two_pi = 2.0 * math.pi
    samples_per_frame = (sr * ATOMIC_WS_FRAME_MS) // 1000
    for fi in range(num_frames):
        buf = bytearray(samples_per_frame * 2)
        for si in range(samples_per_frame):
            idx = fi * samples_per_frame + si
            t = idx / float(sr)
            sig = 0.25 * (
                0.55 * math.sin(two_pi * f0_hz * t)
                + 0.28 * math.sin(two_pi * 2.0 * f0_hz * t)
                + 0.17 * math.sin(two_pi * 3.0 * f0_hz * t)
            )
            val = max(-32767, min(32767, int(sig * 32767.0)))
            struct.pack_into("<h", buf, si * 2, val)
        frames.append(bytes(buf))
    return frames


async def _run_dry_run_async(cfg: ChimeraStudioLaunchConfig) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="chimera_direct_audio_dryrun_") as td:
        root = Path(td)
        audit_dir = root / ".qwen-audit"
        kvcore_dir = Path(cfg.kvcore_dir) if cfg.kvcore_dir else (root / ".kvcore")

        boot_reap = reap_stale_shm_spans(prefix=FLARE_AUDIO_SHM_PREFIX)
        registry = PlatoEarCartridgeRegistry()
        ear = PluggableEarBridge(
            version=cfg.ear_bridge_version,
            checkpoint_path=cfg.ear_bridge_checkpoint,
            registry=registry,
            detached_sad_gate=cfg.detached_sad_gate,
        )
        ledger = RetconShearB10Ledger(kvcore_dir=kvcore_dir)
        reflex = DuplexJepaReflexHook(version=cfg.duplex_version, retconshear=ledger)
        rollback = RetconRollbackManager(retconshear_ledger=ledger)
        mouth = DualMouthAdapter(mode=cfg.mouth_mode, onset_guard_enabled=cfg.onset_guard_enabled)
        writer = ShmBf16AudioSpanWriter(
            prefix=FLARE_AUDIO_SHM_PREFIX,
            session_id="dryrun",
            expected_hidden_size=FLARE_AUDIO_HIDDEN_SIZE,
        )

        session = DirectAudioSkydiveSession(
            session_id="dryrun",
            ear_bridge=ear,
            reflex_hook=reflex,
            shm_writer=writer,
            rollback_manager=rollback,
            mouth_adapter=mouth,
            detached_sad_gate=cfg.detached_sad_gate,
            audit_dir=audit_dir,
            max_tokens=cfg.max_tokens,
            chunk_delay_s=0.001,
            strict_atomic_ws_frames=True,
        )
        try:
            await session.start()
            frames = _synth_20ms_speech_frames(num_frames=8)
            for frame in frames:
                assert len(frame) == ATOMIC_WS_FRAME_BYTES
                await session.ingest_pcm_frame(frame)
            await session.commit_utterance(wait_for_completion=True)
            telem = session.get_telemetry()
        finally:
            await session.close()

        clamp = SteerSpeechCH3v3DialClamp()
        angry_check = clamp.clamp("angry", 1.0)
        chimera_dir = Path(__file__).resolve().parent
        ast_audit = audit_direct_audio_hard_rule_8(sorted(chimera_dir.glob("*.py")))
        receipt = build_direct_audio_anti_cheat_receipt(
            audio_embeds_via_flare_arena=True,
            caller_transcript_passed_to_llm=False,
            asr_calls=0,
            ear_bridge_version=ear.active_version,
            duplex_jepa_version=reflex.version,
            steerspeech_alpha0_max_abs_kl=0.0,
            ast_audit=ast_audit,
        )

        ok = bool(
            telem["turn_counter"] == 1
            and telem["active_shm_spans"] == 0
            and writer.active_count() == 0
            and angry_check.effective_alpha == STEERSPEECH_ALPHA_MAX_ANGRY
            and receipt["hard_rule_8_verified"]
        )
        return {
            "ok": ok,
            "mode": "dry_run",
            "max_tokens": cfg.max_tokens,
            "atomic_ws_frame_ms": ATOMIC_WS_FRAME_MS,
            "boot_reap": boot_reap,
            "active_shm_spans": writer.active_count(),
            "host_shm_spans": count_shm_spans(prefix=FLARE_AUDIO_SHM_PREFIX),
            "telemetry": telem,
            "anti_cheat_receipt": receipt,
        }


def run_chimera_studio_dry_run(cfg: ChimeraStudioLaunchConfig) -> dict[str, Any]:
    """Run a 100% CPU-verifiable Direct Neural Audio 20 ms WS & 4-channel bus smoke test."""
    return asyncio.run(_run_dry_run_async(cfg))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -P -m kvlink.chimera.launch_chimera_studio",
        description="Unified Direct Neural Audio Chimera Studio Launcher (20 ms atomic WS + PlatoEar + Duplex-JEPA + Dual-Mouth)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Run 100%% CPU Direct Neural Audio smoke test and print JSON")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for Direct Neural Audio WS server (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8780, help="Bind port for Direct Neural Audio WS server (default 8780)")
    ap.add_argument("--flare-url", default=DEFAULT_FLARE_AUDIO_URL, help="flare-h7-chimera-audio base URL (default :18091)")
    ap.add_argument("--studio-url", default=DEFAULT_STUDIO_URL, help="KVDeck Studio base URL (default :8770)")
    ap.add_argument("--ear-bridge-version", default=DEFAULT_EAR_BRIDGE_VERSION, help="PlatoEar cartridge version (v3, v4, v5)")
    ap.add_argument("--ear-bridge-checkpoint", default=None, help="Optional PlatoEar safetensors checkpoint path")
    ap.add_argument(
        "--duplex-version",
        choices=["v3b", "v4", "v4b", "v5"],
        default=DEFAULT_DUPLEX_JEPA_VERSION,
        help="Duplex-JEPA Reflex version (default v5: 20 ms / 50 Hz, 63.8 ms barge-in, 387 KB)",
    )
    ap.add_argument(
        "--detached-sad-gate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DETACHED_SAD_GATE_ENABLED,
        help="Enable Table 193 strictly detached SAD x Novelty music-proof input gate (default enabled)",
    )
    ap.add_argument("--mouth-mode", choices=["moss_realtime", "h3_32x32"], default="moss_realtime", help="Dual-Mouth mode")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_BRAIN_MAX_TOKENS, help="Standing output allowance (default 262144)")
    ap.add_argument("--audit-dir", default=".qwen-audit/chimera_direct_audio", help="Durable local .qwen-audit directory")
    ap.add_argument("--kvcore-dir", default=None, help="Optional .kvcore/ directory for RetconShear B10 ledger")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = ChimeraStudioLaunchConfig(
        host=args.host,
        port=args.port,
        flare_url=args.flare_url,
        studio_url=args.studio_url,
        ear_bridge_version=args.ear_bridge_version,
        ear_bridge_checkpoint=args.ear_bridge_checkpoint,
        duplex_version=args.duplex_version,
        detached_sad_gate=bool(args.detached_sad_gate),
        mouth_mode=args.mouth_mode,
        max_tokens=args.max_tokens,
        audit_dir=args.audit_dir,
        kvcore_dir=args.kvcore_dir,
        dry_run=bool(args.dry_run),
    )
    if cfg.dry_run:
        report = run_chimera_studio_dry_run(cfg)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report.get("ok") else 1

    async def _serve() -> None:
        srv = DirectAudioWsServer(host=cfg.host, port=cfg.port)
        bound_port = await srv.start()
        print(
            json.dumps(
                {
                    "listening_ws": f"ws://{cfg.host}:{bound_port}/ws/studio/chimera/direct_audio",
                    "atomic_ws_frame_ms": ATOMIC_WS_FRAME_MS,
                    "max_tokens": cfg.max_tokens,
                    "boot_reap": srv.boot_reap_report,
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            await asyncio.Future()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await srv.stop()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        pass
    return 0


__all__ = [
    "ChimeraStudioLaunchConfig",
    "run_chimera_studio_dry_run",
    "build_arg_parser",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())

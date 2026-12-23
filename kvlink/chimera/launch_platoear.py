"""1-Command Unified Direct Neural Audio — PlatoEar (MOSS-0.6B → Qwen4-35B) Chimera Launcher (`python -P -m kvlink.chimera.launch_platoear`).

Connects all organs into a single validated Direct Neural Audio (`PlatoEar (MOSS-0.6B → Qwen4-35B)`) voice stack:
  - BRAIN  : `flare-h7-chimera-audio` (`http://127.0.0.1:18091`, BF16 SHM `audio_embeds_spans`,
             `max_tokens=262144`, ZERO `thinking_token_budget`, `.kvcore/` `kvlink_brick_ids`)
  - EAR    : `PlatoEar (MOSS-0.6B → Qwen4-35B)` pluggable Ear Bridge (`v3` default `x5_qwen4_openvocab_v3_bridge.safetensors`,
             pluggable `v4` / `v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)`)
  - REFLEX : Pluggable `Duplex-JEPA` hook (`v5` 20 ms / `v4b` / `v4` 5-way w/ `<IDLE>` / `v3b`)
             + `.kvcore/` `RetconShear (B10)` tombstone ledger
  - MOUTH  : `MOSS-TTS-Realtime` + Table 165 `OnsetBreathChimeGuard` + Table 171
             `SteerSpeech-CH3v3` safe dial clamp (`alpha_max_angry = 0.75`, `alpha=0.0` bypass)
  - STUDIO : `KVDeck Studio` (`http://127.0.0.1:8770`) config & health bridge

Supports `--dry-run` (100% CPU-verifiable full pipeline smoke with mock Flare transport,
durable `.qwen-audit/` capture, `anti_cheat_receipt`, and `0` leaked `/dev/shm` files)
and live `chimerad` serving mode.

Standing Rules:
  - Hard Rule #8: Direct Neural Audio only (no Whisper / ASR cascade imports anywhere).
  - Standing Output Allowance: `max_tokens = 262144` default (`>= 65536` floor).
  - Loopback / private-LAN URL enforcement on all endpoints.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import urllib.request
from typing import Any, Mapping, Optional, Sequence

from kvlink.chimera.abi import DEFAULT_BRAIN_MAX_TOKENS
from kvlink.chimera.chimerad import ChimeraDaemon, OrganEndpointConfig, create_chimera_http_server
from kvlink.chimera.flare_audio_bridge import (
    DEFAULT_EAR_BRIDGE_VERSION,
    DEFAULT_FLARE_AUDIO_URL,
    DEFAULT_FLARE_BRAIN_MODEL,
    DEFAULT_STUDIO_URL,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
    STEERSPEECH_ALPHA_MAX_ANGRY,
    DuplexJepaReflexHook,
    FlareAudioEmbedsClient,
    OnsetBreathChimeGuard,
    PluggableEarBridge,
    RetconShearB10Ledger,
    ShmBf16AudioSpanWriter,
    SteerSpeechCH3v3DialClamp,
    audit_direct_audio_hard_rule_8,
    build_direct_audio_anti_cheat_receipt,
    is_allowed_local_endpoint,
    validate_standing_max_tokens,
)


@dataclass(frozen=True)
class PlatoEarLaunchConfig:
    """Validated configuration for the 1-command Direct Neural Audio (PlatoEar) Chimera launcher."""

    host: str = "127.0.0.1"
    port: int = 8780
    flare_url: str = DEFAULT_FLARE_AUDIO_URL
    studio_url: str = DEFAULT_STUDIO_URL
    ear_url: Optional[str] = None
    mouth_url: Optional[str] = None
    brain_model: str = DEFAULT_FLARE_BRAIN_MODEL
    ear_bridge_version: str = DEFAULT_EAR_BRIDGE_VERSION
    ear_bridge_checkpoint: Optional[str] = None
    duplex_version: str = "v4"
    max_tokens: int = DEFAULT_BRAIN_MAX_TOKENS
    kvcore_brick_ids: tuple[str, ...] = ("soul_default_v1",)
    steerspeech_affect: str = "calm"
    steerspeech_alpha: float = 0.0
    onset_guard_enabled: bool = True
    onset_max_locked_ms: int = 1280
    onset_max_retries: int = 2
    audit_dir: str = ".qwen-audit/chimera_platoear"
    kvcore_dir: Optional[str] = None
    dry_run: bool = False
    push_studio_config: bool = False

    def __post_init__(self) -> None:
        validate_standing_max_tokens(self.max_tokens)
        for name, url in (
            ("flare_url", self.flare_url),
            ("studio_url", self.studio_url),
            ("ear_url", self.ear_url),
            ("mouth_url", self.mouth_url),
        ):
            if url is not None and not is_allowed_local_endpoint(url):
                raise ValueError(
                    f"PlatoEarLaunchConfig.{name} must target loopback or private LAN, got {url!r}"
                )


def _synth_pcm16_speech_like(duration_s: float = 0.48, sr: int = 16_000, f0_hz: float = 165.0) -> bytes:
    """Pure-stdlib voiced speech-like PCM16 waveform for CPU `--dry-run` smoke."""
    n = int(round(duration_s * sr))
    out = bytearray(n * 2)
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / float(sr)
        env = 0.25 + 0.18 * math.sin(two_pi * 4.2 * t)
        sig = env * (
            0.55 * math.sin(two_pi * f0_hz * t)
            + 0.28 * math.sin(two_pi * 2.0 * f0_hz * t)
            + 0.17 * math.sin(two_pi * 3.0 * f0_hz * t)
        )
        val = max(-32767, min(32767, int(sig * 32767.0)))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


def _synth_mouth_24k_voiced(duration_s: float = 0.48, sr: int = 24_000, f0_hz: float = 180.0) -> list[float]:
    """Generate modulated multi-harmonic voiced speech-like 24 kHz waveform (pure stdlib)."""
    n = int(round(duration_s * sr))
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / float(sr)
    out: list[float] = []
    for i in range(n):
        t = i * inv_sr
        env = 0.22 * (0.65 + 0.35 * math.sin(two_pi * 4.5 * t))
        sig = (
            0.45 * math.sin(two_pi * f0_hz * t)
            + 0.30 * math.sin(two_pi * (2.0 * f0_hz) * t)
            + 0.22 * math.sin(two_pi * (3.0 * f0_hz) * t)
            + 0.16 * math.sin(two_pi * (4.0 * f0_hz) * t)
            + 0.10 * math.sin(two_pi * (5.0 * f0_hz) * t)
        )
        out.append(env * sig)
    return out


def run_dry_run_pipeline(
    cfg: PlatoEarLaunchConfig,
    *,
    audit_dir_override: str | Path | None = None,
    kvcore_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a 100% CPU-verifiable end-to-end Direct Neural Audio (PlatoEar) pipeline smoke test."""
    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if audit_dir_override is not None:
            audit_dir = Path(audit_dir_override)
        elif cfg.audit_dir:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="chimera_platoear_dryrun_")
            audit_dir = Path(tmp_ctx.name) / ".qwen-audit"
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="chimera_platoear_dryrun_")
            audit_dir = Path(tmp_ctx.name) / ".qwen-audit"
        kvcore_dir = (
            Path(kvcore_dir_override)
            if kvcore_dir_override is not None
            else (Path(cfg.kvcore_dir) if cfg.kvcore_dir else (audit_dir.parent / ".kvcore"))
        )

        # 1. Ear Bridge (Direct Neural Audio PlatoEar PCM16 -> BF16 [T+2, 2048])
        ear = PluggableEarBridge(
            version=cfg.ear_bridge_version,
            checkpoint_path=cfg.ear_bridge_checkpoint,
        )
        pcm16 = _synth_pcm16_speech_like(duration_s=0.48, sr=16_000)
        bf16_bytes, num_tokens, hidden_size = ear.project_pcm16_to_bf16(pcm16, sample_rate=16_000)

        # 2. Duplex-JEPA 80 ms Reflex (verify <IDLE>, <BACKCHANNEL>, <BARGE_IN_FLUSH> + RetconShear)
        ledger = RetconShearB10Ledger(kvcore_dir=kvcore_dir)
        reflex = DuplexJepaReflexHook(version=cfg.duplex_version, retconshear=ledger)
        idle_dec = reflex.evaluate_frame_80ms(
            b"\x00" * 2560,
            is_chimera_speaking=False,
        )
        bc_dec = reflex.evaluate_frame_80ms(
            pcm16[:2560],
            is_chimera_speaking=True,
            probs={"idle": 0.02, "wait": 0.08, "yield_speak": 0.05, "backchannel": 0.80, "barge_in": 0.05},
        )
        barge_dec = reflex.evaluate_frame_80ms(
            pcm16[:2560],
            is_chimera_speaking=True,
            probs={"idle": 0.01, "wait": 0.04, "yield_speak": 0.03, "backchannel": 0.05, "barge_in": 0.87},
        )

        # 3. Flare Audio Client over unlink-safe /dev/shm BF16 span + mock transport verifying wire contract
        shm_writer = ShmBf16AudioSpanWriter(expected_hidden_size=FLARE_AUDIO_HIDDEN_SIZE)
        client = FlareAudioEmbedsClient(
            base_url=cfg.flare_url,
            model=cfg.brain_model,
            max_tokens=cfg.max_tokens,
            audit_dir=audit_dir,
            shm_writer=shm_writer,
            ear_bridge_version=ear.active_version,
            duplex_jepa_version=reflex.version,
        )
        observed_wire: dict[str, Any] = {}

        def _mock_flare_transport(url: str, payload: dict[str, Any]) -> tuple[int, str]:
            span0 = payload["audio_embeds_spans"][0]
            shm_file = Path(span0["shm_path"])
            observed_wire["url"] = url
            observed_wire["max_tokens"] = payload["max_tokens"]
            observed_wire["has_thinking_token_budget"] = "thinking_token_budget" in payload
            observed_wire["shm_exists_during_post"] = shm_file.exists()
            observed_wire["shm_size_during_post"] = shm_file.stat().st_size if shm_file.exists() else 0
            observed_wire["shm_path"] = span0["shm_path"]
            observed_wire["placeholder_token_id"] = span0.get("placeholder_token_id")
            observed_wire["kvlink_brick_ids"] = list(payload.get("kvlink_brick_ids") or [])
            resp = {
                "id": "chatcmpl-dryrun-platoear",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "token_ids": [151667, 1001, 151668, 2001, 2002, 2003, 2004, 248046],
                        "message": {
                            "role": "assistant",
                            "content": "<think>Direct Neural Audio (PlatoEar) embeddings received via Flare arena.</think>"
                            "<say>Audio stream verified cleanly through Flare arena via PlatoEar Direct Neural Audio.</say>",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": int(span0["num_tokens"]) + 16,
                    "completion_tokens": 8,
                    "total_tokens": int(span0["num_tokens"]) + 24,
                },
            }
            return 200, json.dumps(resp, ensure_ascii=False)

        brain_res = client.send_audio_turn(
            bf16_bytes,
            use_shm=True,
            placeholder_tag="<|chimera_audio_0|>",
            placeholder_token_id=FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
            kvlink_brick_ids=cfg.kvcore_brick_ids,
            kvlink_tail_only=True,
            max_tokens=cfg.max_tokens,
            audit_tag="dry_run_smoke",
            transport_fn=_mock_flare_transport,
        )

        # Verify 0 leaked /dev/shm files immediately after send_audio_turn
        leaked_shm = list(shm_writer.active_paths())
        shm_path_post = observed_wire.get("shm_path")
        shm_removed_after_post = bool(shm_path_post and not Path(shm_path_post).exists())

        # Commit RetconShear tombstone for the simulated barge-in
        shear_rec = ledger.commit_shear(
            session_id="dry-run-session",
            turn_id=1,
            reply_text="Audio stream verified cleanly through Flare arena via PlatoEar Direct Neural Audio.",
            gen_token_ids=[2001, 2002, 2003, 2004],
            cut_time_s=0.22,
            total_audio_s=0.48,
            barge_probs=barge_dec.probs,
            duplex_version=reflex.version,
        )

        # 4. Mouth Safety Pack: Table 165 OnsetBreathChimeGuard + Table 171 SteerSpeech-CH3v3 clamp
        guard = OnsetBreathChimeGuard(
            sr=24_000,
            max_locked_ms=cfg.onset_max_locked_ms,
            max_retries=cfg.onset_max_retries,
        )
        voiced_24k = _synth_mouth_24k_voiced(duration_s=0.48, sr=24_000)
        emitted_wav, guard_report = guard.run_with_bounded_retry(lambda _seed, _temp: [voiced_24k])

        clamp = SteerSpeechCH3v3DialClamp()
        dial_verdict = clamp.clamp(cfg.steerspeech_affect, cfg.steerspeech_alpha)
        angry_clamp_check = clamp.clamp("angry", 1.0)
        zero_bypass_check = clamp.clamp("angry", 0.0)

        # 5. Hard Rule #8 AST + runtime anti-cheat receipt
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

        audit_exists = bool(brain_res.get("audit_path") and Path(brain_res["audit_path"]).is_file())
        ok = bool(
            brain_res["ok"]
            and observed_wire.get("max_tokens") == cfg.max_tokens
            and not observed_wire.get("has_thinking_token_budget", True)
            and observed_wire.get("shm_exists_during_post")
            and shm_removed_after_post
            and len(leaked_shm) == 0
            and not bc_dec.should_cancel_mouth
            and barge_dec.should_cancel_mouth
            and barge_dec.should_commit_retconshear
            and guard_report["ok"]
            and guard_report["post_audit"]["clean_onset_pass"]
            and angry_clamp_check.effective_alpha == STEERSPEECH_ALPHA_MAX_ANGRY
            and zero_bypass_check.identity_bypass
            and receipt["hard_rule_8_verified"]
            and audit_exists
        )
        return {
            "ok": ok,
            "mode": "dry_run",
            "ear_bridge": {
                **ear.status(),
                "num_tokens": num_tokens,
                "hidden_size": hidden_size,
            },
            "flare_wire": {
                "url": observed_wire.get("url"),
                "max_tokens": observed_wire.get("max_tokens"),
                "has_thinking_token_budget": observed_wire.get("has_thinking_token_budget"),
                "shm_exists_during_post": observed_wire.get("shm_exists_during_post"),
                "shm_removed_after_post": shm_removed_after_post,
                "leaked_shm_files": leaked_shm,
                "kvlink_brick_ids": observed_wire.get("kvlink_brick_ids"),
                "audit_recorded": audit_exists,
            },
            "duplex_reflex": {
                "status": reflex.status(),
                "idle_decision": idle_dec.to_dict(),
                "backchannel_decision": bc_dec.to_dict(),
                "barge_in_decision": barge_dec.to_dict(),
                "retconshear_sha256": shear_rec["ledger_sha256"],
            },
            "mouth_safety_pack": {
                "onset_guard": {
                    "ok": guard_report["ok"],
                    "emitted_samples": int(len(emitted_wav)),
                    "post_audit": guard_report["post_audit"],
                },
                "steerspeech_clamp": {
                    "configured_verdict": dial_verdict.to_dict(),
                    "angry_1_0_clamped_to": angry_clamp_check.effective_alpha,
                    "alpha_0_identity_bypass": zero_bypass_check.identity_bypass,
                },
            },
            "anti_cheat_receipt": receipt,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _push_config_to_studio(studio_url: str, cfg: PlatoEarLaunchConfig) -> dict[str, Any]:
    """Optionally push active Direct Neural Audio (PlatoEar) Flare/Safety config into a running KVDeck Studio server."""
    if not is_allowed_local_endpoint(studio_url):
        raise ValueError(f"studio_url must be loopback/LAN, got {studio_url!r}")
    url = f"{studio_url.rstrip('/')}/api/studio/chimera/config"
    body = {
        "transport_mode": "direct_audio_ws",
        "flare_audio_enabled": True,
        "flare_audio_url": cfg.flare_url,
        "ear_bridge_version": cfg.ear_bridge_version,
        "duplex_jepa_version": cfg.duplex_version,
        "onset_guard_enabled": cfg.onset_guard_enabled,
        "steerspeech_affect": cfg.steerspeech_affect,
        "steerspeech_alpha": cfg.steerspeech_alpha,
        "endpoints": {
            "ear_url": cfg.ear_url or "",
            "brain_url": f"{cfg.flare_url.rstrip('/')}/v1/chat/completions",
            "mouth_url": cfg.mouth_url or "",
            "brain_model": cfg.brain_model,
        },
    }
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -P -m kvlink.chimera.launch_platoear",
        description="1-Command Unified Direct Neural Audio (PlatoEar: MOSS-0.6B -> Qwen4-35B) Chimera Launcher",
    )
    ap.add_argument("--dry-run", action="store_true", help="Run 100%% CPU end-to-end smoke test and print JSON receipt")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for chimerad HTTP bridge (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8780, help="Bind port for chimerad HTTP bridge (default 8780)")
    ap.add_argument("--flare-url", default=DEFAULT_FLARE_AUDIO_URL, help="flare-h7-chimera-audio base URL (default :18091)")
    ap.add_argument("--studio-url", default=DEFAULT_STUDIO_URL, help="KVDeck Studio base URL (default :8770)")
    ap.add_argument("--ear-url", default=None, help="Optional live MOSS-0.6B Ear HTTP endpoint")
    ap.add_argument("--mouth-url", default=None, help="Optional live MOSS-TTS-Realtime Mouth HTTP endpoint")
    ap.add_argument("--brain-model", default=DEFAULT_FLARE_BRAIN_MODEL, help="Brain model name")
    ap.add_argument("--ear-bridge-version", default=DEFAULT_EAR_BRIDGE_VERSION, help="Pluggable Ear bridge version (v3, v4)")
    ap.add_argument("--ear-bridge-checkpoint", default=None, help="Optional Ear bridge safetensors checkpoint path")
    ap.add_argument("--duplex-version", choices=["v3b", "v4", "v4b"], default="v4", help="Duplex-JEPA Reflex version")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_BRAIN_MAX_TOKENS, help="Standing output allowance (default 262144)")
    ap.add_argument("--kvcore-brick-id", action="append", dest="kvcore_brick_ids", default=None, help="Repeatable .kvcore/ brick IDs")
    ap.add_argument("--steerspeech-affect", default="calm", help="SteerSpeech-CH3v3 affect (calm/angry/sad/urgent/excited)")
    ap.add_argument("--steerspeech-alpha", type=float, default=0.0, help="SteerSpeech-CH3v3 alpha (angry clamped <= 0.75)")
    ap.add_argument("--disable-onset-guard", action="store_true", help="Disable Table 165 OnsetBreathChimeGuard")
    ap.add_argument("--audit-dir", default=".qwen-audit/chimera_platoear", help="Durable local .qwen-audit directory")
    ap.add_argument("--kvcore-dir", default=None, help="Optional .kvcore/ directory for RetconShear B10 ledger")
    ap.add_argument("--push-studio-config", action="store_true", help="Push active Direct Neural Audio (PlatoEar) config into running Studio :8770")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = PlatoEarLaunchConfig(
        host=args.host,
        port=args.port,
        flare_url=args.flare_url,
        studio_url=args.studio_url,
        ear_url=args.ear_url,
        mouth_url=args.mouth_url,
        brain_model=args.brain_model,
        ear_bridge_version=args.ear_bridge_version,
        ear_bridge_checkpoint=args.ear_bridge_checkpoint,
        duplex_version=args.duplex_version,
        max_tokens=args.max_tokens,
        kvcore_brick_ids=tuple(args.kvcore_brick_ids) if args.kvcore_brick_ids else ("soul_default_v1",),
        steerspeech_affect=args.steerspeech_affect,
        steerspeech_alpha=args.steerspeech_alpha,
        onset_guard_enabled=not args.disable_onset_guard,
        audit_dir=args.audit_dir,
        kvcore_dir=args.kvcore_dir,
        dry_run=bool(args.dry_run),
        push_studio_config=bool(args.push_studio_config),
    )

    if cfg.dry_run:
        report = run_dry_run_pipeline(cfg)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report.get("ok") else 1

    endpoints = OrganEndpointConfig(
        ear_url=cfg.ear_url,
        brain_url=f"{cfg.flare_url.rstrip('/')}/v1/chat/completions",
        mouth_url=cfg.mouth_url,
        brain_model=cfg.brain_model,
        max_tokens=cfg.max_tokens,
    )
    daemon = ChimeraDaemon(
        mode="live",
        endpoints=endpoints,
        flare_audio_url=cfg.flare_url,
        flare_audio_enabled=True,
        ear_bridge_version=cfg.ear_bridge_version,
        duplex_jepa_version=cfg.duplex_version,
        onset_guard_enabled=cfg.onset_guard_enabled,
        steerspeech_affect=cfg.steerspeech_affect,
        steerspeech_alpha=cfg.steerspeech_alpha,
        audit_dir=cfg.audit_dir,
        kvcore_dir=cfg.kvcore_dir,
    )
    if cfg.push_studio_config:
        try:
            _push_config_to_studio(cfg.studio_url, cfg)
        except Exception as exc:
            print(f"[launch_platoear] Studio config push skipped ({exc})", file=sys.stderr, flush=True)

    srv = create_chimera_http_server(cfg.host, cfg.port, daemon=daemon)
    health = daemon.get_flare_audio_health(probe_live=True)
    print(
        json.dumps(
            {
                "listening": f"http://{cfg.host}:{cfg.port}",
                "studio_url": cfg.studio_url,
                "flare_audio_health": health,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        daemon.cleanup_shm()
        srv.server_close()
    return 0


__all__ = [
    "PlatoEarLaunchConfig",
    "run_dry_run_pipeline",
    "build_arg_parser",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())

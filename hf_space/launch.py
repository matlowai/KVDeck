#!/usr/bin/env python3
"""1-Env-Var Model Preset Launcher for KVDeck Studio Hugging Face Spaces.

Pure Python standard library (zero eager `torch` imports).
Resolves `KVLINK_PRESET` (or explicit `KVLINK_MODEL` / `KVLINK_ARCH` / `KVLINK_DEVICE` /
`KVLINK_DTYPE` overrides) into the exact `kvlink.studio.server` command supporting BOTH:
  - ZeroGPU / T4 / L4 GPU Spaces (`allenai/olmicro-2.7b-base`)
  - `$0` Free HF CPU Spaces (`allenai/olmicro-810m-base`, `allenai/olmicro-275m-base`,
    `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen2.5-0.5B-Instruct`)

All built-in presets use 100% Pure Apache-2.0 open weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Mapping, Optional


@dataclass(frozen=True)
class SpaceModelPreset:
    """Validated Hugging Face Space model preset."""

    preset_id: str
    model: str
    arch: str
    device: str
    dtype: str
    license: str
    approx_size: str
    tier: str
    description: str
    trust_remote_code: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "preset_id": self.preset_id,
            "model": self.model,
            "arch": self.arch,
            "device": self.device,
            "dtype": self.dtype,
            "license": self.license,
            "approx_size": self.approx_size,
            "tier": self.tier,
            "description": self.description,
            "trust_remote_code": self.trust_remote_code,
        }


SPACE_MODEL_PRESETS: dict[str, SpaceModelPreset] = {
    "olmicro-2.7b-gpu": SpaceModelPreset(
        preset_id="olmicro-2.7b-gpu",
        model="allenai/olmicro-2.7b-base",
        arch="olmicro_nope_gdn",
        device="auto",
        dtype="auto",
        license="Apache-2.0",
        approx_size="~5.4 GB BF16",
        tier="ZeroGPU / T4 / L4",
        description="Flagship NoPE + Gated DeltaNet playground (zero positional rotation, fits T4/L4/ZeroGPU).",
    ),
    "olmicro-810m-cpu": SpaceModelPreset(
        preset_id="olmicro-810m-cpu",
        model="allenai/olmicro-810m-base",
        arch="olmicro_nope_gdn",
        device="cpu",
        dtype="float32",
        license="Apache-2.0",
        approx_size="~1.6 GB",
        tier="$0 Free CPU Space",
        description="Balanced NoPE + Gated DeltaNet model for $0 Free HF CPU Spaces (zero positional rotation).",
    ),
    "olmicro-275m-cpu": SpaceModelPreset(
        preset_id="olmicro-275m-cpu",
        model="allenai/olmicro-275m-base",
        arch="olmicro_nope_gdn",
        device="cpu",
        dtype="float32",
        license="Apache-2.0",
        approx_size="~550 MB",
        tier="$0 Free CPU Space",
        description="Ultra-fast tiny NoPE + Gated DeltaNet model for instant cold starts on $0 Free CPU Spaces.",
    ),
    "qwen35-0.8b-cpu": SpaceModelPreset(
        preset_id="qwen35-0.8b-cpu",
        model="Qwen/Qwen3.5-0.8B",
        arch="qwen35_gdn_imrope",
        device="cpu",
        dtype="float32",
        license="Apache-2.0",
        approx_size="~1.6 GB",
        tier="$0 Free CPU Space",
        description="Hybrid Gated DeltaNet + QSA sparse-attention model (Qwen3.5 IMRoPE) for $0 Free CPU Spaces.",
    ),
    "qwen25-0.5b-cpu": SpaceModelPreset(
        preset_id="qwen25-0.5b-cpu",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        arch="rope_standard",
        device="cpu",
        dtype="float32",
        license="Apache-2.0",
        approx_size="~1.0 GB",
        tier="$0 Free CPU Space",
        description="Compact standard NeoX RoPE instruct model (exact RoPE K-shift demo) for $0 Free CPU Spaces.",
    ),
}

PRESET_ALIASES: dict[str, str] = {
    "olmicro-2.7b": "olmicro-2.7b-gpu",
    "olmicro-2.7b-base": "olmicro-2.7b-gpu",
    "zerogpu": "olmicro-2.7b-gpu",
    "t4": "olmicro-2.7b-gpu",
    "olmicro-810m": "olmicro-810m-cpu",
    "olmicro-810m-base": "olmicro-810m-cpu",
    "cpu": "olmicro-810m-cpu",
    "olmicro-275m": "olmicro-275m-cpu",
    "olmicro-275m-base": "olmicro-275m-cpu",
    "cpu-fast": "olmicro-275m-cpu",
    "qwen3.5-0.8b": "qwen35-0.8b-cpu",
    "qwen35-0.8b": "qwen35-0.8b-cpu",
    "qwen2.5-0.5b": "qwen25-0.5b-cpu",
    "qwen25-0.5b": "qwen25-0.5b-cpu",
}

DEFAULT_GPU_PRESET: str = "olmicro-2.7b-gpu"
DEFAULT_CPU_PRESET: str = "olmicro-810m-cpu"


def detect_gpu_available(env: Optional[Mapping[str, str]] = None) -> bool:
    """Zero-torch heuristic detecting whether an NVIDIA GPU is exposed in the container."""
    e = os.environ if env is None else env
    cvd = str(e.get("CUDA_VISIBLE_DEVICES", "")).strip().lower()
    if "CUDA_VISIBLE_DEVICES" in e and cvd in ("", "none", "-1"):
        return False
    if str(e.get("KVLINK_FORCE_CPU", "")).strip().lower() in ("1", "true", "yes"):
        return False
    if Path("/dev/nvidia0").exists():
        return True
    accel = str(e.get("SPACE_ACCELERATOR") or e.get("HF_SPACE_ACCELERATOR") or "").strip().lower()
    if any(tok in accel for tok in ("t4", "l4", "a10", "a100", "h100", "zerogpu", "gpu")):
        return True
    return False


def resolve_space_preset(
    preset_name: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> SpaceModelPreset:
    """Resolve a canonical preset name, alias, or `'auto'` into a `SpaceModelPreset`."""
    e = os.environ if env is None else env
    raw = (
        str(preset_name).strip().lower()
        if preset_name is not None
        else str(e.get("KVLINK_PRESET", "auto")).strip().lower()
    )
    if not raw or raw == "auto":
        key = DEFAULT_GPU_PRESET if detect_gpu_available(e) else DEFAULT_CPU_PRESET
        return SPACE_MODEL_PRESETS[key]
    canonical = PRESET_ALIASES.get(raw, raw)
    if canonical not in SPACE_MODEL_PRESETS:
        valid = sorted(SPACE_MODEL_PRESETS.keys())
        raise ValueError(
            f"Unknown KVLINK_PRESET={raw!r}; expected 'auto' or one of {valid}"
        )
    return SPACE_MODEL_PRESETS[canonical]


def build_server_argv(
    env: Optional[Mapping[str, str]] = None,
    *,
    python_executable: Optional[str] = None,
) -> list[str]:
    """Build the exact `kvlink.studio.server` argv from environment variables & presets."""
    e = os.environ if env is None else env
    preset = resolve_space_preset(env=e)

    model = str(e.get("KVLINK_MODEL", "")).strip() or preset.model
    arch = str(e.get("KVLINK_ARCH", "")).strip() or preset.arch
    device = str(e.get("KVLINK_DEVICE", "")).strip() or preset.device
    dtype = str(e.get("KVLINK_DTYPE", "")).strip() or preset.dtype
    host = str(e.get("KVLINK_HOST", "0.0.0.0")).strip() or "0.0.0.0"
    port = str(e.get("PORT", "7860")).strip() or "7860"
    workspace = str(e.get("KVLINK_WORKSPACE", "/app")).strip() or "/app"
    allow_host = str(e.get("KVLINK_ALLOW_HOST", ".hf.space")).strip() or ".hf.space"

    argv = [
        python_executable or sys.executable,
        "-m",
        "kvlink.studio.server",
        "--host",
        host,
        "--port",
        port,
        "--workspace",
        workspace,
        "--adapter",
        "transformers",
        "--model",
        model,
        "--arch",
        arch,
        "--device",
        device,
        "--dtype",
        dtype,
        "--allow-host",
        allow_host,
        "--allow-frame",  # the page of a Space shows the app in a frame
        "https://huggingface.co",
    ]
    if preset.trust_remote_code and str(e.get("KVLINK_TRUST_REMOTE_CODE", "1")).strip().lower() not in ("0", "false", "no"):
        argv.append("--trust-remote-code")
    return argv


def main() -> int:
    if "--list-presets" in sys.argv[1:]:
        for key, p in SPACE_MODEL_PRESETS.items():
            print(f"{key:18s} | {p.model:28s} | {p.arch:18s} | {p.approx_size:13s} | {p.tier} | {p.license}")
        return 0
    argv = build_server_argv()
    if "--print-cmd" in sys.argv[1:]:
        print(" ".join(argv))
        return 0
    preset = resolve_space_preset()
    print(
        f"[kvdeck-hf-space] preset={preset.preset_id} model={argv[argv.index('--model') + 1]} "
        f"arch={argv[argv.index('--arch') + 1]} device={argv[argv.index('--device') + 1]} "
        f"dtype={argv[argv.index('--dtype') + 1]} license={preset.license}",
        flush=True,
    )
    os.execv(argv[0], argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

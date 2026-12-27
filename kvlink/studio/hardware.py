"""Hardware Probe, Curated Local Tier Catalog & Verified HF Install Proposals.

Pure-stdlib, CPU-only module (`0 MiB` GPU VRAM allocated) for KVDeck Studio's
Hardware Quick-Setup Wizard:
  - Probes NVIDIA GPUs (`nvidia-smi`), Apple Silicon unified memory (`sysctl`),
    ROCm GPUs (`rocm-smi`), and Host RAM (`/proc/meminfo` / `sysctl`).
  - Probes strictly loopback (`127.0.0.1`) local inference ports (`:8010`, `:18095`,
    `:8095`, `:8080`, `:11434`, `:1234`) with tight timeouts so Studio can hot-swap
    onto any already-running local engine in one click.
  - Serves a curated Apache-2.0 / MIT model tier catalog calibrated to detected
    VRAM / Unified RAM — enforcing the hard `>= 65,536` (`64k`) output token floor
    on every thinking/reasoning model.
  - Generates strictly human-press-only install proposals (per `SNAP-R301` — NEVER
    auto-downloads weights and NEVER executes from agent/voice triggers) plus an
    atomic `.part` -> `sha256` -> `os.replace` verifier helper modeled on
    `ComfyUI-ModelCatalog/huggingface_installer.py`.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from kvlink.studio.adapters import DEFAULT_WEIGHTS_DIR, MIN_THINKING_MAX_TOKENS, enforce_thinking_max_tokens

# Loopback-only local inference server probes (never scans remote hosts!)
LOCAL_BACKEND_PROBES: tuple[dict[str, Any], ...] = (
    {
        "id": "helios_8010",
        "label": "Helios / Flare KVDeck Engine",
        "adapter": "helios",
        "port": 8010,
        "base_url": "http://127.0.0.1:8010",
        "health_paths": ("/health", "/v1/models"),
    },
    {
        "id": "llama_kvlink_18095",
        "label": "KVDeck llama.cpp Modular Server (18095)",
        "adapter": "llama_cpp",
        "port": 18095,
        "base_url": "http://127.0.0.1:18095",
        "health_paths": ("/health", "/v1/models"),
    },
    {
        "id": "llama_kvlink_8095",
        "label": "KVDeck llama.cpp Modular Server (8095)",
        "adapter": "llama_cpp",
        "port": 8095,
        "base_url": "http://127.0.0.1:8095",
        "health_paths": ("/health", "/v1/models"),
    },
    {
        "id": "llama_server_8080",
        "label": "Local llama-server (8080)",
        "adapter": "openai",
        "port": 8080,
        "base_url": "http://127.0.0.1:8080",
        "health_paths": ("/health", "/v1/models"),
    },
    {
        "id": "ollama_11434",
        "label": "Ollama Local Server (11434)",
        "adapter": "openai",
        "port": 11434,
        "base_url": "http://127.0.0.1:11434",
        "health_paths": ("/v1/models", "/api/tags"),
    },
    {
        "id": "lmstudio_1234",
        "label": "LM Studio Local Server (1234)",
        "adapter": "openai",
        "port": 1234,
        "base_url": "http://127.0.0.1:1234",
        "health_paths": ("/v1/models",),
    },
)

# Curated Apache-2.0 / MIT local model tier catalog (every thinking model enforces >= 65536 output floor)
MODEL_TIER_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "tier_id": "blackwell_96g",
        "title": "Workstation Flagship (≥ 80 GiB VRAM)",
        "min_vram_gib": 80.0,
        "min_unified_gib": 128.0,
        "license": "Apache-2.0",
        "recommended_adapter": "helios",
        "model_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "model_id": "Qwen4-35B-A3B",
        "quant_format": "FP8 (Flare SM120) or Q8_0 GGUF",
        "recommended_ctx": 196608,
        "min_output_tokens": MIN_THINKING_MAX_TOKENS,
        "filename": "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "notes": "Full-context modular KVBricks with zero-copy GPU RoPE shifting and 64k thinking headroom.",
    },
    {
        "tier_id": "workstation_48g",
        "title": "High-VRAM Workstation (40–79 GiB VRAM / 64+ GiB Unified)",
        "min_vram_gib": 40.0,
        "min_unified_gib": 64.0,
        "license": "Apache-2.0",
        "recommended_adapter": "llama_cpp",
        "model_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "model_id": "Qwen4-35B-A3B",
        "quant_format": "Q4_K_M / MXFP4 GGUF",
        "recommended_ctx": 131072,
        "min_output_tokens": MIN_THINKING_MAX_TOKENS,
        "filename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "notes": "Fits comfortably in 48 GiB VRAM or 64 GiB Apple Silicon unified memory with 64k output headroom.",
    },
    {
        "tier_id": "prosumer_24g",
        "title": "Prosumer 24 GiB GPU / 32 GiB Unified",
        "min_vram_gib": 20.0,
        "min_unified_gib": 32.0,
        "license": "Apache-2.0",
        "recommended_adapter": "llama_cpp",
        "model_repo": "Qwen/Qwen3-14B-GGUF",
        "model_id": "Qwen3-14B",
        "quant_format": "Q6_K GGUF",
        "recommended_ctx": 98304,
        "min_output_tokens": MIN_THINKING_MAX_TOKENS,
        "filename": "Qwen3-14B-Q6_K.gguf",
        "notes": "Strong local reasoning & coding with KVDeck modular brick caching on a single 24 GiB card.",
    },
    {
        "tier_id": "consumer_12g",
        "title": "Consumer 12–16 GiB GPU / 16 GiB Unified",
        "min_vram_gib": 10.0,
        "min_unified_gib": 16.0,
        "license": "Apache-2.0",
        "recommended_adapter": "llama_cpp",
        "model_repo": "Qwen/Qwen3-8B-GGUF",
        "model_id": "Qwen3-8B",
        "quant_format": "Q6_K GGUF",
        "recommended_ctx": 81920,
        "min_output_tokens": MIN_THINKING_MAX_TOKENS,
        "filename": "Qwen3-8B-Q6_K.gguf",
        "notes": "Responsive local KVDeck Studio experience for laptops and 12–16 GiB GPUs.",
    },
    {
        "tier_id": "cpu_compact",
        "title": "CPU / Compact Laptop (< 10 GiB VRAM)",
        "min_vram_gib": 0.0,
        "min_unified_gib": 0.0,
        "license": "Apache-2.0",
        "recommended_adapter": "llama_cpp",
        "model_repo": "Qwen/Qwen3-4B-GGUF",
        "model_id": "Qwen3-4B",
        "quant_format": "Q4_K_M GGUF",
        "recommended_ctx": 65536,
        "min_output_tokens": MIN_THINKING_MAX_TOKENS,
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "notes": "Zero-GPU CPU-only fallback that still honors the 64k thinking ceiling and local privacy.",
    },
)

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,180}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _run_cmd(cmd: list[str], timeout_s: float = 1.2) -> Optional[str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _probe_nvidia_gpus(runner: Callable[[list[str], float], Optional[str]] = _run_cmd) -> list[dict[str, Any]]:
    out = runner(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        1.5,
    )
    if not out:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            total_mib = float(parts[2])
            free_mib = float(parts[3])
        except ValueError:
            continue
        gpus.append(
            {
                "vendor": "nvidia",
                "index": idx,
                "name": parts[1],
                "vram_total_gib": round(total_mib / 1024.0, 2),
                "vram_free_gib": round(free_mib / 1024.0, 2),
                "driver_version": parts[4] if len(parts) > 4 else None,
            }
        )
    return gpus


def _probe_rocm_gpus(runner: Callable[[list[str], float], Optional[str]] = _run_cmd) -> list[dict[str, Any]]:
    out = runner(["rocm-smi", "--showmeminfo", "vram", "--json"], 1.5)
    if not out:
        return []
    try:
        parsed = json.loads(out)
    except json.JSONDecodeError:
        return []
    gpus: list[dict[str, Any]] = []
    if isinstance(parsed, dict):
        for idx, (card, info) in enumerate(sorted(parsed.items())):
            if not isinstance(info, dict):
                continue
            total_b = float(info.get("VRAM Total Memory (B)", 0) or 0)
            used_b = float(info.get("VRAM Total Used Memory (B)", 0) or 0)
            if total_b <= 0:
                continue
            gpus.append(
                {
                    "vendor": "amd_rocm",
                    "index": idx,
                    "name": str(card),
                    "vram_total_gib": round(total_b / (1024.0 ** 3), 2),
                    "vram_free_gib": round(max(0.0, total_b - used_b) / (1024.0 ** 3), 2),
                    "driver_version": None,
                }
            )
    return gpus


def _probe_host_ram_gib(
    sys_name: Optional[str] = None,
    runner: Callable[[list[str], float], Optional[str]] = _run_cmd,
) -> tuple[Optional[float], Optional[float], bool]:
    """Return `(ram_total_gib, ram_available_gib, is_apple_unified)`."""
    system = (sys_name or platform.system()).lower()
    if system == "darwin":
        mem_s = runner(["sysctl", "-n", "hw.memsize"], 0.8)
        brand = runner(["sysctl", "-n", "machdep.cpu.brand_string"], 0.8) or ""
        total_gib = round(int(mem_s) / (1024.0 ** 3), 2) if mem_s and mem_s.isdigit() else None
        is_unified = "apple" in brand.lower() or platform.machine().lower() in ("arm64", "aarch64")
        return total_gib, None, is_unified

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            total_kb = None
            avail_kb = None
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
            total_gib = round(total_kb / (1024.0 * 1024.0), 2) if total_kb is not None else None
            avail_gib = round(avail_kb / (1024.0 * 1024.0), 2) if avail_kb is not None else None
            return total_gib, avail_gib, False
        except OSError:
            pass
    return None, None, False


def probe_local_port(
    spec: Mapping[str, Any],
    timeout_s: float = 0.35,
) -> dict[str, Any]:
    """Probe one loopback-only local backend endpoint with a tight timeout."""
    base_url = str(spec["base_url"]).rstrip("/")
    parsed = urllib.parse.urlparse(base_url) if "urllib.parse" in globals() else None
    if parsed is None:
        import urllib.parse as _up

        parsed = _up.urlparse(base_url)
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing non-loopback probe URL: {base_url!r}")

    t0 = time.perf_counter()
    live = False
    model_ids: list[str] = []
    matched_path: Optional[str] = None
    for path in spec.get("health_paths", ("/health", "/v1/models")):
        url = f"{base_url}{path}"
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= resp.status < 300:
                    live = True
                    matched_path = str(path)
                    raw = resp.read(65536).decode("utf-8", errors="replace")
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        payload = None
                    if isinstance(payload, dict):
                        data = payload.get("data") or payload.get("models") or []
                        if isinstance(data, list):
                            for item in data[:8]:
                                if isinstance(item, dict):
                                    mid = item.get("id") or item.get("name")
                                    if mid:
                                        model_ids.append(str(mid))
                        elif payload.get("model_id"):
                            model_ids.append(str(payload["model_id"]))
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            continue

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "id": str(spec["id"]),
        "label": str(spec["label"]),
        "adapter": str(spec["adapter"]),
        "port": int(spec["port"]),
        "base_url": base_url,
        "live": live,
        "matched_path": matched_path,
        "models": model_ids,
        "latency_ms": latency_ms,
    }


def select_recommended_tier(
    *,
    max_single_gpu_vram_gib: float = 0.0,
    total_vram_gib: float = 0.0,
    unified_ram_gib: float = 0.0,
    is_apple_unified: bool = False,
) -> dict[str, Any]:
    """Select the highest-capability Apache-2.0 tier that fits detected hardware."""
    eff_vram = max(float(max_single_gpu_vram_gib or 0.0), float(total_vram_gib or 0.0) * 0.85)
    for tier in MODEL_TIER_CATALOG:
        if is_apple_unified and unified_ram_gib >= float(tier["min_unified_gib"]):
            return dict(tier)
        if eff_vram >= float(tier["min_vram_gib"]) and float(tier["min_vram_gib"]) > 0:
            return dict(tier)
    return dict(MODEL_TIER_CATALOG[-1])


def probe_hardware(
    *,
    timeout_s: float = 0.35,
    probe_ports: bool = True,
    runner: Callable[[list[str], float], Optional[str]] = _run_cmd,
    port_prober: Callable[[Mapping[str, Any], float], dict[str, Any]] = probe_local_port,
) -> dict[str, Any]:
    """Collect read-only hardware & loopback port telemetry for Quick-Setup Wizard."""
    gpus = _probe_nvidia_gpus(runner=runner)
    if not gpus:
        gpus = _probe_rocm_gpus(runner=runner)

    ram_total_gib, ram_avail_gib, is_apple_unified = _probe_host_ram_gib(runner=runner)
    total_vram_gib = round(sum(float(g.get("vram_total_gib") or 0.0) for g in gpus), 2)
    max_single_vram_gib = round(max((float(g.get("vram_total_gib") or 0.0) for g in gpus), default=0.0), 2)

    recommended = select_recommended_tier(
        max_single_gpu_vram_gib=max_single_vram_gib,
        total_vram_gib=total_vram_gib,
        unified_ram_gib=float(ram_total_gib or 0.0),
        is_apple_unified=is_apple_unified,
    )

    local_backends: list[dict[str, Any]] = []
    if probe_ports:
        for spec in LOCAL_BACKEND_PROBES:
            local_backends.append(port_prober(spec, timeout_s))

    return {
        "ok": True,
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count() or 1,
            "is_apple_unified": is_apple_unified,
        },
        "host_ram": {
            "total_gib": ram_total_gib,
            "available_gib": ram_avail_gib,
        },
        "gpus": gpus,
        "gpu_summary": {
            "count": len(gpus),
            "total_vram_gib": total_vram_gib,
            "max_single_vram_gib": max_single_vram_gib,
        },
        "local_backends": local_backends,
        "live_backend_count": sum(1 for b in local_backends if b.get("live")),
        "recommended_tier": recommended,
        "catalog": [dict(t) for t in MODEL_TIER_CATALOG],
        "standing_orders": {
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "human_press_only_install": True,
            "zero_auto_download": True,
        },
    }


def build_hf_install_proposal(
    *,
    tier_id: Optional[str] = None,
    repo_id: Optional[str] = None,
    filename: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    weights_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Build a strictly human-press-only Hugging Face verified install proposal (`SNAP-R301`).

    NEVER performs any network download or shell execution; returns a transparent,
    auditable download + `sha256` verification plan for explicit human confirmation.
    """
    tier = None
    if tier_id:
        for t in MODEL_TIER_CATALOG:
            if t["tier_id"] == tier_id:
                tier = t
                break
        if tier is None:
            raise ValueError(f"Unknown model tier_id: {tier_id!r}")

    eff_repo = str(repo_id or (tier["model_repo"] if tier else "")).strip()
    eff_file = str(filename or (tier["filename"] if tier else "")).strip()
    if not _HF_REPO_RE.match(eff_repo):
        raise ValueError(f"Invalid Hugging Face repo_id (expected 'org/model'): {eff_repo!r}")
    ours = tier is not None and eff_repo == tier["model_repo"] and eff_file == tier["filename"]  # only our own list may name a folder
    if not ours and (not _SAFE_FILENAME_RE.match(eff_file) or ".." in eff_file):
        raise ValueError(f"Invalid model filename: {eff_file!r}")
    if expected_sha256 is not None and str(expected_sha256).strip():
        sha = str(expected_sha256).strip().lower()
        if not _SHA256_RE.match(sha):
            raise ValueError("expected_sha256 must be a 64-character hex digest")
    else:
        sha = None

    dest_root = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
    folder = dest_root / eff_repo.replace("/", "__")
    dest_path = folder / eff_file
    # A large model is in parts, and all of them are needed. llama.cpp is given the first one.
    first = re.fullmatch(r"(.*-)00001-of-(\d{5})(\.gguf)", eff_file)
    parts = [f"{first[1]}{n:05d}-of-{first[2]}{first[3]}" for n in range(1, int(first[2]) + 1)] if first and int(first[2]) <= 100 else [eff_file]
    url = f"https://huggingface.co/{eff_repo}/resolve/main/{eff_file}"
    cli_cmd = (
        f"hf download {eff_repo} {' '.join(parts)} --local-dir {folder}"
    )

    return {
        "ok": True,
        "proposal_only": True,
        "executed": False,
        "requires_human_action": True,
        "authority_policy": "SNAP-R301: human-press-only install proposal; never auto-downloads or runs via agent/voice.",
        "tier_id": tier["tier_id"] if tier else None,
        "license": tier["license"] if tier else "verify-upstream-license",
        "repo_id": eff_repo,
        "filename": eff_file,
        "download_url": url,
        "target_path": str(dest_path),
        "expected_sha256": sha,
        "min_output_tokens": enforce_thinking_max_tokens(
            tier["min_output_tokens"] if tier else MIN_THINKING_MAX_TOKENS
        ),
        "recommended_cli": cli_cmd,
    }


def verify_and_install_artifact(
    source_path: str | Path,
    dest_path: str | Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    """Atomically stage, verify `sha256`, and `os.replace` a local downloaded weight file.

    Modeled on `ComfyUI-ModelCatalog/huggingface_installer.py`:
      - Writes to `<dest>.part` first, computes streaming SHA-256,
      - Deletes `<dest>.part` and raises `ValueError` on ANY digest mismatch,
      - Atomically moves into place via `os.replace()` only after exact SHA-256 match.
    """
    exp = str(expected_sha256 or "").strip().lower()
    if not _SHA256_RE.match(exp):
        raise ValueError("expected_sha256 must be a valid 64-char hex digest")

    src = Path(source_path).resolve()
    dst = Path(dest_path).resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source artifact not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    nbytes = 0
    try:
        with src.open("rb") as fin, part.open("wb") as fout:
            while True:
                chunk = fin.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                fout.write(chunk)
                nbytes += len(chunk)
            fout.flush()
            os.fsync(fout.fileno())
        actual = h.hexdigest().lower()
        if actual != exp:
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch: expected {exp}, got {actual}")
        os.replace(part, dst)
    except Exception:
        part.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "dest_path": str(dst),
        "sha256": actual,
        "bytes": nbytes,
        "atomic_replace": True,
    }


def validate_backend_url(base_url: str) -> str:
    """Validate backend base URL (`http://` or `https://` with valid hostname)."""
    import urllib.parse as _up

    raw = str(base_url or "").strip().rstrip("/")
    parsed = _up.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Backend URL must be a valid http:// or https:// URL (got {base_url!r})")
    return raw

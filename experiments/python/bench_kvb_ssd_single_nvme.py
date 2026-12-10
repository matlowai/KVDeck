#!/usr/bin/env python3
"""Phase 0 KVB3 Cold Storage Microbenchmark Wrapper (Zero GPU Required).

Compiles `backends/llama_cpp/drivers/kvb_io_bench.cpp` on demand and benchmarks cold
KVB3 O_DIRECT loads (CRC-verified & raw) against naive `std::ifstream` on your own
Linux NVMe / SSD partition, emitting a structured JSON receipt and cleaning up all
temporary test files afterward.

Example (5 seconds, no GPU required):
    python3 experiments/python/bench_kvb_ssd_single_nvme.py \
      --dir /var/tmp/kvb_io_test --out my_ssd_receipt.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_SRC = REPO_ROOT / "backends/llama_cpp/drivers/kvb_io_bench.cpp"


def ensure_binary(bin_path: Path) -> Path:
    if bin_path.is_file():
        return bin_path
    if not CPP_SRC.is_file():
        raise FileNotFoundError(f"Missing KVB3 I/O benchmark C++ source: {CPP_SRC}")
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["g++", "-O3", "-std=c++17", "-pthread", str(CPP_SRC), "-o", str(bin_path)]
    print(f"[kvb-io] Compiling benchmark binary: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return bin_path


def probe_device(path: Path, strict_single_nvme: bool) -> tuple[str, str, str]:
    df_out = subprocess.check_output(
        ["df", "--output=source,fstype,avail", str(path)],
        text=True,
    ).splitlines()
    if len(df_out) < 2:
        raise RuntimeError(f"Unexpected df output: {df_out}")
    parts = df_out[1].split()
    src, fstype, avail_kb = parts[0], parts[1], int(parts[2])
    if fstype in ("tmpfs", "overlay", "ramfs"):
        raise RuntimeError(f"Refusing to benchmark RAM-backed filesystem ({fstype}) at {path}")
    if strict_single_nvme:
        if not src.startswith("/dev/nvme") or "/dev/md" in src:
            raise RuntimeError(
                f"Path {path} is on {src} ({fstype}), not a single non-RAID NVMe partition "
                f"(pass --allow-any-disk to benchmark SATA/RAID/virtual disks)."
            )
    avail_gb = avail_kb / (1024 * 1024)
    if avail_gb < 6.0:
        raise RuntimeError(f"Insufficient free space on {src}: {avail_gb:.1f} GiB < 6 GiB")
    model = "unknown"
    try:
        base_dev = subprocess.check_output(["lsblk", "-no", "PKNAME", src], text=True).strip().splitlines()[0]
        if base_dev:
            model = subprocess.check_output(["lsblk", "-ndo", "MODEL", f"/dev/{base_dev}"], text=True).strip() or "unknown"
    except Exception:
        pass
    return src, fstype, model


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark KVB3 O_DIRECT vs naive ifstream on your own Linux SSD.")
    ap.add_argument("--dir", type=Path, default=Path("/var/tmp/kvb_single_nvme_bench"), help="Scratch directory on target disk")
    ap.add_argument("--bin", type=Path, default=Path("/tmp/kvb_io_bench"), help="Compiled kvb_io_bench path (auto-built if absent)")
    ap.add_argument("--out", type=Path, default=Path("phase0_kvb_io_bench_local_receipt.json"), help="Output JSON receipt path")
    ap.add_argument("--allow-any-disk", action="store_true", help="Allow benchmarking non-NVMe or RAID devices")
    args = ap.parse_args()

    bench_bin = ensure_binary(args.bin)
    args.dir.mkdir(parents=True, exist_ok=True)
    try:
        src, fstype, model = probe_device(args.dir, strict_single_nvme=not args.allow_any_disk)
        print(f"[kvb-io] Verified target: {args.dir} -> {src} ({fstype}, {model})", flush=True)
        proc = subprocess.run([str(bench_bin), str(args.dir)], capture_output=True, text=True, check=True)
        sys.stderr.write(proc.stderr)
        data = json.loads(proc.stdout)
        data["bench"] = "kvb_io_bench_phase0_local"
        data["date"] = time.strftime("%Y-%m-%d")
        data["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        data["storage"] = f"{src} ({model}, {fstype})"
        data["device_model"] = model
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"[kvb-io] Saved receipt -> {args.out}", flush=True)
    finally:
        shutil.rmtree(args.dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

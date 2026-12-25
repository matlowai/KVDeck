"""Bounded, thread-safe performance telemetry collector for KVLink Studio.

Records real wall-clock and engine-reported performance samples across 4 separate series:
  - `kvlink`: Warm GPU KV bus linking / context placement throughput (`M tok/s placed`,
              `compose_ms`, optional Phase 0/1 `bytes_moved`, `effective_gb_per_s`,
              `io_mode`, `brick_format`, KVB3 CRC/identity checks, and stacked waterfall
              timings: `read_ms -> verify_ms -> upload_ms -> rope_shift_ms -> query_tail_ms`).
  - `indexing`: Cold brick extraction & Hot T2 patch prefill (`tok/s`, excluding Python cache hits).
  - `decode`: Live & completed generation throughput (`tok/s`), TTFT, individual rolling avg,
              live concurrent aggregate throughput, and Studio/Engine in-flight counters.
  - `dma`: VRAM<->RAM and VRAM<->NVMe offload/reload transfer throughput (`MB/s` & `GB/s`).

Also parses committed benchmark receipt baselines (`experiments/results/*.json`) on demand
with explicit `"receipt_baseline"` provenance — NEVER fabricating synthetic numbers when
receipt files are absent.
"""
from __future__ import annotations

from collections import deque
import copy
import json
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

MAX_PERF_SAMPLES: int = 120
MAX_CONSERVATION_SAMPLES: int = 60
DECODE_AVG_WINDOW: int = 20
LIVE_SSE_THROTTLE_S: float = 0.25
DEFAULT_ESTIMATED_PREFILL_TOK_PER_SEC: float = 8000.0
SWARM_STRAGGLER_RATIO: float = 1.5

KNOWN_IO_MODES: frozenset[str] = frozenset({
    "vram-cow",
    "pcie-pinned",
    "pcie-pageable",
    "pcie-ram-cached",
    "io_uring",
    "pread",
    "pread-odirect",
    "buffered",
    "nvme-buffered",
    "cufile-p2p",
    "cufile-nvfs",
    "cufile-compat",
    "text-replay",
    "unknown",
})

KNOWN_BRICK_FORMATS: frozenset[str] = frozenset({
    "kvb1",
    "kvb1-q8_0",
    "kvb1-f16",
    "kvb2-fp8",
    "kvb3",
    "unknown",
})


def _opt_nonneg_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f < 0.0:
        return None
    return round(f, 3)


def _opt_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        i = int(val)
    except (TypeError, ValueError):
        return None
    return i if i >= 0 else None


def _opt_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "ok"):
            return True
        if s in ("false", "0", "no", "fail"):
            return False
    return None


def _norm_io_mode(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    return s if s in KNOWN_IO_MODES else s[:32]


def _norm_brick_format(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    return s if s in KNOWN_BRICK_FORMATS else s[:24]


def _opt_pct(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN guard
        return None
    return round(max(0.0, min(100.0, f)), 2)


def _norm_backend_mode(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    return s[:32]


def compute_gb_per_s(bytes_moved: Optional[int], elapsed_ms: Optional[float]) -> Optional[float]:
    """Compute exact decimal GB/s (`bytes / (elapsed_s * 1e9)` = `bytes / (elapsed_ms * 1e6)`)."""
    if bytes_moved is None or elapsed_ms is None:
        return None
    if bytes_moved <= 0 or elapsed_ms <= 0.0:
        return None
    return round(float(bytes_moved) / (float(elapsed_ms) * 1_000_000.0), 3)


def _parse_phase4_receipt(path: Path, rel_path: str, baseline_id: str, title: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    compose = data.get("compose_ram_stats")
    if not isinstance(compose, dict):
        return None

    total_tokens = _opt_nonneg_int(data.get("total_prefix_tokens"))
    total_bytes = _opt_nonneg_int(data.get("total_compact_disk_bytes"))
    compose_ms = _opt_nonneg_float(compose.get("total_ms"))
    upload_ms = _opt_nonneg_float(compose.get("kv_upload_ms"))
    rope_ms = _opt_nonneg_float(compose.get("rope_shift_ms"))
    deltanet_ms_raw = float(compose.get("deltanet_compose_ms") or 0.0) + float(compose.get("recr_upload_ms") or 0.0)
    deltanet_ms = round(max(0.0, deltanet_ms_raw), 3)
    nvme_read_ms = _opt_nonneg_float(data.get("total_nvme_load_ms"))
    gold_prefix_ms = _opt_nonneg_float(data.get("gold_prefix_ms"))

    if not total_tokens or not total_bytes or not compose_ms or compose_ms <= 0.0:
        return None

    overhead_ms = round(
        max(0.0, compose_ms - (upload_ms or 0.0) - (rope_ms or 0.0) - deltanet_ms),
        3,
    )
    kv_type = str(data.get("kv_type") or "unknown").strip().lower()
    mib_moved = round(total_bytes / (1024.0 * 1024.0), 2)
    upload_gb_s = compute_gb_per_s(total_bytes, upload_ms)
    compose_gb_s = compute_gb_per_s(total_bytes, compose_ms)
    nvme_read_gb_s = compute_gb_per_s(total_bytes, nvme_read_ms)
    placed_tps = round(total_tokens / (compose_ms / 1000.0), 1)
    speedup = round(gold_prefix_ms / compose_ms, 1) if gold_prefix_ms and gold_prefix_ms > 0.0 else None

    return {
        "id": baseline_id,
        "kind": "pcie_breakdown",
        "title": title,
        "subtitle": f"{total_tokens:,} tok · {int(data.get('n_files') or 0)} files · {kv_type.upper()}",
        "provenance": "receipt_baseline",
        "receipt_path": rel_path,
        "kv_type": kv_type,
        "brick_format": f"kvb1-{kv_type}" if kv_type in ("q8_0", "f16") else "kvb1",
        "io_mode": "pcie-ram-cached",
        "cold_io_mode": "nvme-buffered",
        "total_tokens": total_tokens,
        "n_files": int(data.get("n_files") or 0),
        "bytes_moved": total_bytes,
        "mib_moved": mib_moved,
        "kb_per_token": _opt_nonneg_float(data.get("kb_per_token")),
        "context_placed_per_s": placed_tps,
        "upload_gb_per_s": upload_gb_s,
        "effective_gb_per_s": upload_gb_s or compose_gb_s,
        "bw_basis": "upload_ms" if upload_gb_s is not None else "compose_ms",
        "nvme_read_gb_per_s": nvme_read_gb_s,
        "gold_prefix_ms": gold_prefix_ms,
        "speedup_vs_prefill": speedup,
        "waterfall": {
            "read_ms": nvme_read_ms,
            "verify_ms": None,
            "upload_ms": upload_ms,
            "rope_shift_ms": rope_ms,
            "deltanet_ms": deltanet_ms,
            "overhead_ms": overhead_ms,
            "query_tail_ms": None,
            "compose_ms": compose_ms,
            "ttft_ms": None,
            "cold_total_ms": round((nvme_read_ms or 0.0) + compose_ms, 3) if nvme_read_ms is not None else None,
        },
    }


def _parse_swebench_ttft_receipt(path: Path, rel_path: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    summ = data.get("summary")
    if not isinstance(summ, dict):
        return None
    base = summ.get("arm0_native_prefill")
    kvl = summ.get("arm4d_v2_k4_law7_decayS")
    if not isinstance(base, dict) or not isinstance(kvl, dict):
        return None

    kvl_asm = _opt_nonneg_float(kvl.get("asm_ms"))
    kvl_tail = _opt_nonneg_float(kvl.get("ttft_ms"))
    base_prefill = _opt_nonneg_float(base.get("asm_ms"))
    base_tail = _opt_nonneg_float(base.get("ttft_ms"))
    if kvl_asm is None or kvl_tail is None or base_prefill is None or base_tail is None:
        return None

    kvl_e2e = round(kvl_asm + kvl_tail, 2)
    base_e2e = round(base_prefill + base_tail, 2)
    speedup = round(base_e2e / kvl_e2e, 1) if kvl_e2e > 0.0 else None
    mean_tokens = int(round(float(kvl.get("mean_tokens") or 0)))

    return {
        "id": "swebench_v2_ttft",
        "kind": "ttft_comparison",
        "title": "SWE-bench Verified 12-Task TTFT (Open llama.cpp)",
        "subtitle": (
            f"{mean_tokens:,} mean tok · {int(kvl.get('passed') or 0)}/{int(kvl.get('n') or 0)} pass parity · "
            f"{int(kvl.get('cutoffs') or 0)} cutoffs"
        ),
        "provenance": "receipt_baseline",
        "receipt_path": rel_path,
        "io_mode": "pcie-ram-cached",
        "brick_format": "kvb1-q8_0",
        "total_tokens": mean_tokens,
        "passed": int(kvl.get("passed") or 0),
        "n_tasks": int(kvl.get("n") or 0),
        "baseline_passed": int(base.get("passed") or 0),
        "cutoffs": int(kvl.get("cutoffs") or 0),
        "mean_gen": round(float(kvl.get("mean_gen") or 0.0), 1),
        "max_gen": int(kvl.get("max_gen") or 0),
        "context_placed_per_s": round(float(kvl.get("asm_eff_tps") or 0.0), 1),
        "e2e_placed_per_s": round(float(kvl.get("e2e_eff_tps") or 0.0), 1),
        "ttft_speedup": speedup,
        "waterfall": {
            "compose_ms": round(kvl_asm, 2),
            "query_tail_ms": round(kvl_tail, 2),
            "ttft_ms": kvl_e2e,
            "baseline_prefill_ms": round(base_prefill, 2),
            "baseline_tail_ms": round(base_tail, 2),
            "baseline_ttft_ms": base_e2e,
        },
    }


def _parse_phase0_kvb3_io_receipt(path: Path, rel_path: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    rows = data.get("results")
    if not isinstance(rows, list):
        return None

    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        if isinstance(r, dict) and r.get("ok") is True:
            by_key[(str(r.get("size") or ""), str(r.get("arm") or ""), str(r.get("cache_state") or ""))] = r

    kvb1_cold = by_key.get(("2GiB", "kvb1_ifstream_resize", "cold_fadvise"))
    kvb1_warm = by_key.get(("2GiB", "kvb1_ifstream_resize", "warm_pagecache"))
    slab_warm = by_key.get(("2GiB", "kvb1_pread_reused_slab", "warm_pagecache"))
    odirect_crc = by_key.get(("2GiB", "kvb3_odirect_t8_crc", "cold_odirect"))
    odirect_raw = by_key.get(("2GiB", "kvb3_odirect_t4_nocrc", "cold_odirect"))
    if not (kvb1_cold and slab_warm and odirect_crc and odirect_raw):
        return None

    cold_base_ms = _opt_nonneg_float(kvb1_cold.get("total_ms"))
    warm_base_ms = _opt_nonneg_float(kvb1_warm.get("total_ms")) if kvb1_warm else None
    slab_ms = _opt_nonneg_float(slab_warm.get("total_ms"))
    crc_read_ms = _opt_nonneg_float(odirect_crc.get("read_ms"))
    crc_verify_ms = _opt_nonneg_float(odirect_crc.get("verify_ms"))
    crc_total_ms = _opt_nonneg_float(odirect_crc.get("total_ms"))
    raw_read_ms = _opt_nonneg_float(odirect_raw.get("read_ms"))
    raw_total_ms = _opt_nonneg_float(odirect_raw.get("total_ms"))
    n_bytes = _opt_nonneg_int(odirect_raw.get("bytes"))
    if not cold_base_ms or not slab_ms or not crc_total_ms or not raw_total_ms or not n_bytes:
        return None

    cold_gb_s = round(float(kvb1_cold.get("gb_per_s") or 0.0), 2)
    slab_gb_s = round(float(slab_warm.get("gb_per_s") or 0.0), 2)
    crc_gb_s = round(float(odirect_crc.get("gb_per_s") or 0.0), 2)
    raw_gb_s = round(float(odirect_raw.get("gb_per_s") or 0.0), 2)
    speedup_raw = round(cold_base_ms / raw_total_ms, 1)
    speedup_crc = round(cold_base_ms / crc_total_ms, 1)
    speedup_slab = round(warm_base_ms / slab_ms, 1) if warm_base_ms and warm_base_ms > 0.0 else None

    return {
        "id": "phase0_kvb3_io",
        "kind": "kvb3_io_comparison",
        "title": "Phase 0 KVB3 Direct NVMe Loader (2 GiB · 157.7k tok)",
        "subtitle": f"2 GiB RAID0 · {raw_gb_s:.2f} GB/s O_DIRECT ({speedup_raw}×) · {crc_gb_s:.2f} GB/s w/ CRC32C ({speedup_crc}×)",
        "provenance": "receipt_baseline",
        "receipt_path": rel_path,
        "io_mode": "pread-odirect",
        "brick_format": "kvb3",
        "bytes_moved": n_bytes,
        "mib_moved": round(n_bytes / (1024.0 * 1024.0), 1),
        "storage": str(data.get("storage") or ""),
        "cold_baseline_gb_per_s": cold_gb_s,
        "slab_warm_gb_per_s": slab_gb_s,
        "odirect_crc_gb_per_s": crc_gb_s,
        "odirect_raw_gb_per_s": raw_gb_s,
        "speedup_odirect_cold": speedup_raw,
        "speedup_crc_cold": speedup_crc,
        "speedup_slab_warm": speedup_slab,
        "waterfall": {
            "baseline_cold_ms": round(cold_base_ms, 1),
            "baseline_warm_ms": round(warm_base_ms, 1) if warm_base_ms is not None else None,
            "slab_warm_ms": round(slab_ms, 1),
            "odirect_crc_read_ms": round(crc_read_ms or 0.0, 1),
            "odirect_crc_verify_ms": round(crc_verify_ms or 0.0, 1),
            "odirect_crc_total_ms": round(crc_total_ms, 1),
            "odirect_raw_read_ms": round(raw_read_ms or 0.0, 1),
            "odirect_raw_total_ms": round(raw_total_ms, 1),
        },
    }


def _parse_exp_f3_canon_primer_receipt(path: Path, rel_path: str) -> Optional[dict[str, Any]]:
    """Parse real execution-graded `Exp F3` 5-arm Canonical Domain Primer gate receipt."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    summ = data.get("summary")
    if not isinstance(summ, dict):
        return None

    arm_specs = (
        ("arm0_native_present", "Arm 0 · Native Full-State (Control)"),
        ("arm1_native_stripped", "Arm 1 · Native + Stripped (0 slots)"),
        ("arm2_canon_stripped_postmap", "Arm 2 · Canon Primer + Stripped + V7"),
        ("arm3_all_canon_homogeneous", "Arm 3 · All-Canon Homogeneous"),
        ("arm4_neg_wrong_lib", "Arm 4 · Wrong-Library Negative Control"),
    )
    arms_out: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for aid, label in arm_specs:
        raw = summ.get(aid)
        if not isinstance(raw, dict):
            return None
        n = int(raw.get("n") or 0)
        passed = int(raw.get("passed") or 0)
        if n <= 0:
            return None
        rec = {
            "id": aid,
            "label": label,
            "n": n,
            "passed": passed,
            "pass_rate_pct": round((passed / n) * 100.0, 1),
            "applied": int(raw.get("applied") or 0),
            "cutoffs": int(raw.get("cutoffs") or 0),
            "mean_gen": round(float(raw.get("mean_gen") or 0.0), 1),
            "max_gen": int(raw.get("max_gen") or 0),
            "mean_kl": round(float(raw.get("mean_kl") or 0.0), 5),
            "ttft_ms": round(float(raw.get("ttft_ms") or 0.0), 1),
            "asm_ms": round(float(raw.get("asm_ms") or 0.0), 1),
        }
        arms_out.append(rec)
        by_id[aid] = rec

    arm0 = by_id["arm0_native_present"]
    arm1 = by_id["arm1_native_stripped"]
    arm2 = by_id["arm2_canon_stripped_postmap"]
    arm4 = by_id["arm4_neg_wrong_lib"]
    go_ok = bool(
        arm2["passed"] >= arm0["passed"]
        and arm2["cutoffs"] == 0
        and arm4["passed"] == 0
    )
    meangen_delta_pct = (
        round(((arm2["mean_gen"] - arm0["mean_gen"]) / arm0["mean_gen"]) * 100.0, 1)
        if arm0["mean_gen"] > 0.0
        else 0.0
    )
    verdict = "GO_CANONICAL_PRIMER" if go_ok else "NO_GO"

    return {
        "id": "exp_f3_canon_primer",
        "kind": "exp_f3_gate",
        "title": "Exp F3 Canonical Domain Primer & Stripped KVB3 Gate (SWE-bench 10)",
        "subtitle": (
            f"{verdict} · Arm 2 {arm2['passed']}/{arm2['n']} vs Control {arm0['passed']}/{arm0['n']} "
            f"· Wrong-Lib {arm4['passed']}/{arm4['n']} · MeanGen {meangen_delta_pct:+.1f}%"
        ),
        "provenance": "receipt_baseline",
        "receipt_path": rel_path,
        "io_mode": "vram-cow",
        "brick_format": "kvb3-stripped",
        "go": go_ok,
        "verdict": verdict,
        "n_tasks": arm2["n"],
        "control_passed": arm0["passed"],
        "stripped_passed": arm1["passed"],
        "canon_passed": arm2["passed"],
        "wrong_lib_passed": arm4["passed"],
        "canon_cutoffs": arm2["cutoffs"],
        "meangen_delta_pct": meangen_delta_pct,
        "arms": arms_out,
    }


def load_exp_f3_gate_summary(
    workspace: Optional[Path],
    extra_receipts_dirs: Optional[Sequence[Path | str]] = None,
) -> Optional[dict[str, Any]]:
    """Load verified `Exp F3` Canonical Primer gate receipt from workspace or extra receipts dir (None if absent)."""
    fname = "swebench_exp_f3_full5_s42_graded.json"
    if workspace is not None:
        ws_path = Path(workspace) / "experiments" / "results" / fname
        if ws_path.is_file():
            return _parse_exp_f3_canon_primer_receipt(ws_path, f"experiments/results/{fname}")
    for d in extra_receipts_dirs or ():
        dp = Path(d)
        cand = dp / fname
        if cand.is_file():
            return _parse_exp_f3_canon_primer_receipt(cand, f"ext://{dp.name}/{fname}")
    return None


def load_committed_waterfall_baselines(
    workspace: Optional[Path],
    extra_receipts_dirs: Optional[Sequence[Path | str]] = None,
) -> list[dict[str, Any]]:
    """Read real committed receipt baselines from `experiments/results/*.json`.

    Returns an empty list when receipts are absent (zero synthetic fallbacks).
    """
    if workspace is None:
        return []
    results_dir = Path(workspace) / "experiments" / "results"
    out: list[dict[str, Any]] = []

    if results_dir.is_dir():
        swe_path = results_dir / "swebench_v2_k4_law7_graded.json"
        if swe_path.is_file():
            parsed = _parse_swebench_ttft_receipt(swe_path, "experiments/results/swebench_v2_k4_law7_graded.json")
            if parsed is not None:
                out.append(parsed)

        q8_path = results_dir / "phase4_q8_results.json"
        if q8_path.is_file():
            parsed = _parse_phase4_receipt(
                q8_path,
                "experiments/results/phase4_q8_results.json",
                "phase4_q8",
                "Phase 4 Open-Daemon PCIe Link (Q8_0)",
            )
            if parsed is not None:
                out.append(parsed)

        f16_path = results_dir / "phase4_f16_results.json"
        if f16_path.is_file():
            parsed = _parse_phase4_receipt(
                f16_path,
                "experiments/results/phase4_f16_results.json",
                "phase4_f16",
                "Phase 4 Open-Daemon PCIe Link (FP16)",
            )
            if parsed is not None:
                out.append(parsed)

        kvb3_io_path = results_dir / "phase0_kvb_io_bench_receipt.json"
        if kvb3_io_path.is_file():
            parsed = _parse_phase0_kvb3_io_receipt(
                kvb3_io_path,
                "experiments/results/phase0_kvb_io_bench_receipt.json",
            )
            if parsed is not None:
                out.append(parsed)

    exp_f3 = load_exp_f3_gate_summary(workspace, extra_receipts_dirs=extra_receipts_dirs)
    if exp_f3 is not None:
        out.append(exp_f3)

    return out


class PerfMonitor:
    """Thread-safe bounded ring-buffer telemetry recorder."""

    def __init__(
        self,
        max_samples: int = MAX_PERF_SAMPLES,
        conservation_max_samples: int = MAX_CONSERVATION_SAMPLES,
        on_sample: Optional[Callable[[str, Optional[dict[str, Any]], dict[str, Any]], None]] = None,
        metrics_getter: Optional[Callable[[], Mapping[str, Any]]] = None,
    ) -> None:
        self.max_samples = max(1, int(max_samples))
        self.conservation_max_samples = max(1, int(conservation_max_samples))
        self._on_sample = on_sample
        self._metrics_getter = metrics_getter
        self._lock = threading.RLock()

        self._kvlink: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._indexing: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._decode: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._dma: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._recent: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._vram_conservation: deque[dict[str, Any]] = deque(maxlen=self.conservation_max_samples)

        # Active in-flight Studio streams: req_id -> state dict
        self.active_streams: dict[str, dict[str, Any]] = {}
        self._decode_peak_aggregate_tps: Optional[float] = None
        self._last_live_emit_t: float = 0.0
        # Latest active or completed Split Swarm parallel Gantt timeline
        self._last_swarm_gantt: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _emit_sample(self, category: str, sample: Optional[dict[str, Any]]) -> None:
        cb = self._on_sample
        if cb is None:
            return
        try:
            snap_summary = self.summary()
            cb(category, sample, snap_summary)
        except Exception:
            pass

    def _read_engine_inflight(
        self,
        engine_metrics: Optional[Mapping[str, Any]] = None,
    ) -> tuple[Optional[int], Optional[int]]:
        gm = engine_metrics
        if gm is None and self._metrics_getter is not None:
            try:
                gm = self._metrics_getter()
            except Exception:
                gm = None
        if not isinstance(gm, Mapping):
            return None, None
        raw_act = gm.get("flare_active_requests")
        raw_free = gm.get("flare_free_request_slots")
        inflight_engine = int(raw_act) if raw_act is not None else None
        free_slots = int(raw_free) if raw_free is not None else None
        return inflight_engine, free_slots

    def _current_live_aggregate_locked(self) -> float:
        if not self.active_streams:
            return 0.0
        return round(sum(float(s.get("live_tps") or 0.0) for s in self.active_streams.values()), 1)

    # ------------------------------------------------------------------
    # Recorders
    # ------------------------------------------------------------------

    def stored_lately(self) -> list[dict[str, Any]]:
        """The measured times of storing, without what was there already."""
        with self._lock:
            return [s for s in self._indexing if not s["cached"] and s["kind"] == "extract"]

    def record_indexing(
        self,
        *,
        kind: str = "extract",
        brick_id: str,
        label: str = "",
        n_tokens: int = 0,
        n_pages: int = 0,
        elapsed_ms: float = 0.0,
        cached: bool = False,
        provenance: str = "measured",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record a brick extraction or Hot T2 patch prefill measurement.

        Cache hits (`cached=True`) never compute a synthetic `tok_per_sec` spike and are
        excluded from `summary.last_indexing`.
        """
        eff_kind = "patch" if str(kind).lower() == "patch" else "extract"
        toks = max(0, int(n_tokens or 0))
        pages = max(0, int(n_pages or 0))
        ms = max(0.0, float(elapsed_ms or 0.0))
        is_cached = bool(cached)
        tps: Optional[float] = None
        if (not is_cached) and ms > 0.0 and toks > 0:
            tps = round(toks / (ms / 1000.0), 1)

        sample: dict[str, Any] = {
            "ts": round(float(ts) if ts is not None else time.time(), 3),
            "category": "indexing",
            "kind": eff_kind,
            "brick_id": str(brick_id),
            "label": str(label or brick_id),
            "n_tokens": toks,
            "n_pages": pages,
            "elapsed_ms": round(ms, 3),
            "tok_per_sec": tps,
            "cached": is_cached,
            "provenance": str(provenance or "measured"),
        }
        with self._lock:
            self._indexing.append(sample)
            self._recent.append(sample)
        self._emit_sample("indexing", sample)
        return sample

    def record_kvlink(
        self,
        *,
        rev: int,
        n_bricks: int,
        total_tokens: int,
        total_pages: int,
        compose_ms: float,
        bytes_moved: Optional[int] = None,
        read_ms: Optional[float] = None,
        verify_ms: Optional[float] = None,
        upload_ms: Optional[float] = None,
        rope_shift_ms: Optional[float] = None,
        deltanet_ms: Optional[float] = None,
        query_tail_ms: Optional[float] = None,
        ttft_ms: Optional[float] = None,
        io_mode: Optional[str] = None,
        brick_format: Optional[str] = None,
        crc_verified: Optional[bool] = None,
        identity_verified: Optional[bool] = None,
        receipt_ref: Optional[str] = None,
        edit_position_pct: Optional[float] = None,
        edit_tokens: Optional[int] = None,
        backend_mode: Optional[str] = None,
        provenance: str = "measured",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record a warm GPU KV bus compose/link measurement (`context placed/s` + bandwidth waterfall)."""
        toks = max(0, int(total_tokens or 0))
        pages = max(0, int(total_pages or 0))
        bricks = max(0, int(n_bricks or 0))
        ms = max(0.0, float(compose_ms or 0.0))
        link_tps = round(toks / (ms / 1000.0), 1) if (ms > 0.0 and toks > 0) else 0.0

        b_moved = _opt_nonneg_int(bytes_moved)
        mib_moved = round(b_moved / (1024.0 * 1024.0), 2) if (b_moved is not None and b_moved > 0) else None
        r_ms = _opt_nonneg_float(read_ms)
        v_ms = _opt_nonneg_float(verify_ms)
        u_ms = _opt_nonneg_float(upload_ms)
        rp_ms = _opt_nonneg_float(rope_shift_ms)
        dn_ms = _opt_nonneg_float(deltanet_ms)
        qt_ms = _opt_nonneg_float(query_tail_ms)
        eff_ttft = _opt_nonneg_float(ttft_ms)
        if eff_ttft is None and qt_ms is not None:
            eff_ttft = round(ms + qt_ms, 3)

        # Compute exact hardware-checkable GB/s (preferring PCIe upload_ms if present, else compose_ms)
        bw_basis: Optional[str] = None
        eff_gb_s: Optional[float] = None
        if b_moved is not None and b_moved > 0:
            if u_ms is not None and u_ms > 0.0:
                eff_gb_s = compute_gb_per_s(b_moved, u_ms)
                bw_basis = "upload_ms"
            elif ms > 0.0:
                eff_gb_s = compute_gb_per_s(b_moved, ms)
                bw_basis = "compose_ms"

        has_breakdown = any(v is not None for v in (r_ms, v_ms, u_ms, rp_ms, dn_ms, qt_ms))
        sub_sum = sum(v for v in (u_ms, rp_ms, dn_ms) if v is not None)
        overhead_ms = round(max(0.0, ms - sub_sum), 3) if any(v is not None for v in (u_ms, rp_ms, dn_ms)) else None

        waterfall = {
            "read_ms": r_ms,
            "verify_ms": v_ms,
            "upload_ms": u_ms,
            "rope_shift_ms": rp_ms,
            "deltanet_ms": dn_ms,
            "overhead_ms": overhead_ms,
            "query_tail_ms": qt_ms,
            "compose_ms": round(ms, 3),
            "ttft_ms": eff_ttft,
            "has_breakdown": has_breakdown,
        }

        edit_pos = _opt_pct(edit_position_pct)
        edit_toks = _opt_nonneg_int(edit_tokens)
        be_mode = _norm_backend_mode(backend_mode)

        sample: dict[str, Any] = {
            "ts": round(float(ts) if ts is not None else time.time(), 3),
            "category": "kvlink",
            "rev": int(rev),
            "n_bricks": bricks,
            "total_tokens": toks,
            "total_pages": pages,
            "compose_ms": round(ms, 3),
            "ttft_ms": eff_ttft,
            "link_tok_per_sec": link_tps,
            "bytes_moved": b_moved,
            "mib_moved": mib_moved,
            "effective_gb_per_s": eff_gb_s,
            "bw_basis": bw_basis,
            "io_mode": _norm_io_mode(io_mode),
            "brick_format": _norm_brick_format(brick_format),
            "crc_verified": _opt_bool(crc_verified),
            "identity_verified": _opt_bool(identity_verified),
            "receipt_ref": str(receipt_ref) if receipt_ref else None,
            "edit_position_pct": edit_pos,
            "edit_tokens": edit_toks,
            "backend_mode": be_mode,
            "waterfall": waterfall,
            "label": f"Bus rev {int(rev)} ({bricks}b)",
            "provenance": str(provenance or "measured"),
        }
        with self._lock:
            self._kvlink.append(sample)
            self._recent.append(sample)
        self._emit_sample("kvlink", sample)
        return sample

    def attach_kvlink_ttft(self, sample: Optional[dict[str, Any]], ttft_ms: Optional[float]) -> None:
        """Attach measured turn TTFT to a matching KVLink mount sample when not already populated."""
        eff_ttft = _opt_nonneg_float(ttft_ms)
        if sample is None or eff_ttft is None or eff_ttft <= 0.0:
            return
        with self._lock:
            if sample.get("ttft_ms") is None:
                sample["ttft_ms"] = eff_ttft
            wf = sample.get("waterfall")
            if isinstance(wf, dict) and wf.get("ttft_ms") is None:
                wf["ttft_ms"] = eff_ttft

    def record_dma(
        self,
        *,
        action: str,
        n_bricks: int,
        n_bytes: int,
        elapsed_ms: float,
        label: str = "",
        io_mode: Optional[str] = None,
        brick_format: Optional[str] = None,
        crc_verified: Optional[bool] = None,
        identity_verified: Optional[bool] = None,
        provenance: str = "measured",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record a VRAM<->RAM or VRAM<->NVMe DMA transfer measurement (`MB/s` & `GB/s`)."""
        act = str(action or "offload_ram").strip().lower()
        if act not in ("offload_ram", "offload_nvme", "reload"):
            act = "offload_ram"
        bricks = max(0, int(n_bricks or 0))
        b_cnt = max(0, int(n_bytes or 0))
        ms = max(0.0, float(elapsed_ms or 0.0))
        mb = b_cnt / (1024.0 * 1024.0) if b_cnt > 0 else 0.0
        mb_s = round(mb / (ms / 1000.0), 1) if (ms > 0.0 and b_cnt > 0) else 0.0
        gb_s = compute_gb_per_s(b_cnt, ms)

        sample: dict[str, Any] = {
            "ts": round(float(ts) if ts is not None else time.time(), 3),
            "category": "dma",
            "action": act,
            "label": str(label or act),
            "n_bricks": bricks,
            "bytes": b_cnt,
            "mb": round(mb, 2),
            "elapsed_ms": round(ms, 2),
            "mb_per_sec": mb_s,
            "gb_per_sec": gb_s,
            "io_mode": _norm_io_mode(io_mode),
            "brick_format": _norm_brick_format(brick_format),
            "crc_verified": _opt_bool(crc_verified),
            "identity_verified": _opt_bool(identity_verified),
            "provenance": str(provenance or "measured"),
        }
        with self._lock:
            self._dma.append(sample)
            self._recent.append(sample)
        self._emit_sample("dma", sample)
        return sample

    # ------------------------------------------------------------------
    # VRAM Conservation & Leak-Watch Time Series (Item #5)
    # ------------------------------------------------------------------

    def record_vram_conservation(
        self,
        *,
        free_kv_pages: Optional[int] = None,
        total_kv_pages: Optional[int] = None,
        free_snapshots: Optional[int] = None,
        total_snapshots: Optional[int] = None,
        pinned_bricks: int = 0,
        active_requests: Optional[int] = None,
        ts: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Append a bounded VRAM page & snapshot-slot conservation sample and run leak-drift detection.

        Returns `None` when neither `free_kv_pages` nor `free_snapshots` is available (no fabricated samples).
        """
        f_pages = _opt_nonneg_int(free_kv_pages)
        t_pages = _opt_nonneg_int(total_kv_pages)
        f_snaps = _opt_nonneg_int(free_snapshots)
        t_snaps = _opt_nonneg_int(total_snapshots)
        act_reqs = _opt_nonneg_int(active_requests)
        pinned_cnt = max(0, int(pinned_bricks or 0))

        if f_pages is None and f_snaps is None:
            return None

        with self._lock:
            is_idle = (act_reqs is None or act_reqs == 0) and (len(self.active_streams) == 0)
            drift_pages = 0
            mono_drops = 0
            leak_status = "ok"
            reasons: list[str] = []

            if is_idle and f_pages is not None:
                prior_idle = [
                    s
                    for s in self._vram_conservation
                    if (s.get("active_requests") is None or int(s.get("active_requests") or 0) == 0)
                    and s.get("free_kv_pages") is not None
                ]
                comparable_idle = [
                    s for s in prior_idle if int(s.get("pinned_bricks") or 0) >= pinned_cnt
                ]
                if comparable_idle:
                    baseline_free = max(int(s["free_kv_pages"]) for s in comparable_idle)
                    if f_pages < baseline_free:
                        drift_pages = baseline_free - f_pages

                # Count trailing strict drop levels across idle snapshots (flat plateaus at
                # a leaked level preserve the alert until free_kv_pages actually recovers).
                cur_f = f_pages
                cur_p = pinned_cnt
                for prev in reversed(prior_idle):
                    prev_f = int(prev["free_kv_pages"])
                    prev_p = int(prev.get("pinned_bricks") or 0)
                    if cur_p > prev_p:
                        break
                    if cur_f < prev_f:
                        mono_drops += 1
                        cur_f = prev_f
                        cur_p = prev_p
                    elif cur_f == prev_f:
                        cur_p = min(cur_p, prev_p)
                        continue
                    else:
                        break

                if mono_drops >= 3:
                    leak_status = "leak_alert"
                    reasons.append(
                        f"free_kv_pages dropped monotonically across {mono_drops + 1} idle snapshots (-{drift_pages}p)"
                    )
                elif drift_pages >= 64:
                    leak_status = "leak_alert"
                    reasons.append(f"idle free_kv_pages drifted -{drift_pages}p below baseline")
                elif mono_drops >= 2 or drift_pages >= 16:
                    leak_status = "watch"
                    reasons.append(f"idle free_kv_pages drift -{drift_pages}p (streak {mono_drops})")

            if f_pages is not None and t_pages is not None and t_pages > 0:
                free_ratio = f_pages / float(t_pages)
                if free_ratio < 0.05:
                    leak_status = "leak_alert"
                    reasons.append(f"free_kv_pages critical ({f_pages}/{t_pages})")
                elif free_ratio < 0.12 and leak_status == "ok":
                    leak_status = "watch"
                    reasons.append(f"free_kv_pages low ({f_pages}/{t_pages})")

            if f_snaps is not None:
                if t_snaps is not None and t_snaps > 0:
                    alert_floor = max(1, int(t_snaps * 0.10))
                    watch_floor = max(2, int(t_snaps * 0.25))
                    if f_snaps == 0 or f_snaps <= alert_floor:
                        leak_status = "leak_alert"
                        reasons.append(f"free_snapshots below low-water mark ({f_snaps}/{t_snaps})")
                    elif f_snaps <= watch_floor and leak_status == "ok":
                        leak_status = "watch"
                        reasons.append(f"free_snapshots approaching low-water ({f_snaps}/{t_snaps})")
                else:
                    if f_snaps <= 1:
                        leak_status = "leak_alert"
                        reasons.append(f"free_snapshots critical ({f_snaps})")
                    elif f_snaps <= 2 and leak_status == "ok":
                        leak_status = "watch"
                        reasons.append(f"free_snapshots low ({f_snaps})")

            sample: dict[str, Any] = {
                "ts": round(float(ts) if ts is not None else time.time(), 3),
                "free_kv_pages": f_pages,
                "total_kv_pages": t_pages,
                "free_snapshots": f_snaps,
                "total_snapshots": t_snaps,
                "pinned_bricks": pinned_cnt,
                "active_requests": act_reqs,
                "drift_pages": int(drift_pages),
                "monotonic_drop_streak": int(mono_drops),
                "leak_status": leak_status,
                "leak_reason": "; ".join(reasons) if reasons else None,
            }
            self._vram_conservation.append(sample)
            return dict(sample)

    def record_vram_conservation_from_vram_map(
        self,
        vram_map: Mapping[str, Any],
        *,
        pinned_bricks: int = 0,
        ts: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Extract `FreePages` / `SnapshotSlots` from an adapter `vram_map()` payload and record it."""
        if not isinstance(vram_map, Mapping):
            return None
        snap_slots = vram_map.get("snapshot_slots") if isinstance(vram_map.get("snapshot_slots"), Mapping) else {}
        f_snaps = vram_map.get("free_snapshots")
        if f_snaps is None:
            f_snaps = snap_slots.get("free")
        t_snaps = vram_map.get("snapshot_capacity")
        if t_snaps is None:
            t_snaps = snap_slots.get("capacity")
        return self.record_vram_conservation(
            free_kv_pages=vram_map.get("free_kv_pages"),
            total_kv_pages=vram_map.get("total_kv_pages"),
            free_snapshots=f_snaps,
            total_snapshots=t_snaps,
            pinned_bricks=pinned_bricks,
            active_requests=vram_map.get("active_requests"),
            ts=ts,
        )

    def record_vram_conservation_from_metrics(
        self,
        engine_metrics: Mapping[str, Any],
        *,
        pinned_bricks: int = 0,
        ts: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Extract `flare_*` conservation counters from engine `/metrics` and record them."""
        if not isinstance(engine_metrics, Mapping) or not engine_metrics:
            return None
        return self.record_vram_conservation(
            free_kv_pages=engine_metrics.get("flare_free_kv_pages"),
            total_kv_pages=engine_metrics.get("flare_total_kv_pages"),
            free_snapshots=engine_metrics.get("flare_free_snapshots"),
            total_snapshots=engine_metrics.get("flare_snapshot_capacity"),
            pinned_bricks=pinned_bricks,
            active_requests=engine_metrics.get("flare_active_requests"),
            ts=ts,
        )

    def get_vram_conservation_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self._vram_conservation]

    def get_vram_conservation_status(self) -> dict[str, Any]:
        with self._lock:
            if not self._vram_conservation:
                return {
                    "leak_status": "ok",
                    "drift_pages": 0,
                    "monotonic_drop_streak": 0,
                    "free_kv_pages": None,
                    "total_kv_pages": None,
                    "free_snapshots": None,
                    "total_snapshots": None,
                    "pinned_bricks": 0,
                    "sample_count": 0,
                    "leak_reason": None,
                }
            latest = self._vram_conservation[-1]
            return {
                "leak_status": latest["leak_status"],
                "drift_pages": latest["drift_pages"],
                "monotonic_drop_streak": latest["monotonic_drop_streak"],
                "free_kv_pages": latest["free_kv_pages"],
                "total_kv_pages": latest["total_kv_pages"],
                "free_snapshots": latest["free_snapshots"],
                "total_snapshots": latest["total_snapshots"],
                "pinned_bricks": latest["pinned_bricks"],
                "sample_count": len(self._vram_conservation),
                "leak_reason": latest.get("leak_reason"),
            }

    # ------------------------------------------------------------------
    # Live In-Flight Decode Tracking & Completion Recording
    # ------------------------------------------------------------------

    def start_stream(
        self,
        req_id: str,
        *,
        label: str = "",
        max_tokens: int = 262144,
        started_at: Optional[float] = None,
    ) -> int:
        """Register an active in-flight Studio generation stream."""
        now_mono = float(started_at) if started_at is not None else time.perf_counter()
        with self._lock:
            self.active_streams[req_id] = {
                "req_id": req_id,
                "label": str(label or req_id),
                "max_tokens": int(max_tokens),
                "started_at": now_mono,
                "first_token_at": None,
                "tokens": 0,
                "live_tps": 0.0,
                "inflight_peak": 1,
            }
            cur_n = len(self.active_streams)
            for s in self.active_streams.values():
                if cur_n > int(s.get("inflight_peak") or 1):
                    s["inflight_peak"] = cur_n
        self._emit_sample("decode_live", None)
        return cur_n

    def update_stream(
        self,
        req_id: str,
        *,
        tokens: Optional[int] = None,
        delta_tokens: int = 0,
        live_tps: Optional[float] = None,
        now_mono: Optional[float] = None,
    ) -> Optional[float]:
        """Update live token count & instantaneous decode throughput for an active stream."""
        t_now = float(now_mono) if now_mono is not None else time.perf_counter()
        should_emit = False
        eff_tps: Optional[float] = None
        with self._lock:
            st = self.active_streams.get(req_id)
            if st is None:
                return None
            if st["first_token_at"] is None:
                st["first_token_at"] = t_now
            if tokens is not None:
                st["tokens"] = max(0, int(tokens))
            elif delta_tokens:
                st["tokens"] = max(0, int(st["tokens"]) + int(delta_tokens))
            if live_tps is not None:
                eff_tps = round(max(0.0, float(live_tps)), 1)
            else:
                gen_s = max(0.05, t_now - float(st["first_token_at"]))
                eff_tps = round(st["tokens"] / gen_s, 1) if st["tokens"] > 0 else 0.0
            st["live_tps"] = eff_tps

            cur_agg = self._current_live_aggregate_locked()
            if cur_agg > 0.0 and (self._decode_peak_aggregate_tps is None or cur_agg > self._decode_peak_aggregate_tps):
                self._decode_peak_aggregate_tps = cur_agg

            if (t_now - self._last_live_emit_t) >= LIVE_SSE_THROTTLE_S:
                self._last_live_emit_t = t_now
                should_emit = True

        if should_emit:
            self._emit_sample("decode_live", None)
        return eff_tps

    def finish_stream(
        self,
        req_id: str,
        *,
        turn_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: float = 0.0,
        elapsed_ms: float = 0.0,
        decode_tps: float = 0.0,
        max_tokens: int = 262144,
        label: str = "",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Complete an active Studio stream and record its final decode telemetry sample."""
        with self._lock:
            cur_agg_before = self._current_live_aggregate_locked()
            st = self.active_streams.pop(req_id, None)
            inflight_peak = max(1, int((st or {}).get("inflight_peak") or 1))
            final_tps = round(max(0.0, float(decode_tps or 0.0)), 1)
            cand_peak = max(cur_agg_before, final_tps)
            if cand_peak > 0.0 and (
                self._decode_peak_aggregate_tps is None or cand_peak > self._decode_peak_aggregate_tps
            ):
                self._decode_peak_aggregate_tps = round(cand_peak, 1)

            sample: dict[str, Any] = {
                "ts": round(float(ts) if ts is not None else time.time(), 3),
                "category": "decode",
                "turn_id": str(turn_id),
                "label": str(label or (st or {}).get("label") or turn_id),
                "prompt_tokens": max(0, int(prompt_tokens or 0)),
                "completion_tokens": max(0, int(completion_tokens or 0)),
                "ttft_ms": round(max(0.0, float(ttft_ms or 0.0)), 2),
                "elapsed_ms": round(max(0.0, float(elapsed_ms or 0.0)), 2),
                "decode_tps": final_tps,
                "max_tokens": int(max_tokens),
                "inflight_peak": inflight_peak,
                "provenance": "measured",
            }
            self._decode.append(sample)
            self._recent.append(sample)

        self._emit_sample("decode", sample)
        return sample

    def abort_stream(self, req_id: str) -> None:
        """Remove an in-flight stream on error/cancellation without leaking inflight_studio."""
        removed = False
        with self._lock:
            if req_id in self.active_streams:
                self.active_streams.pop(req_id, None)
                removed = True
        if removed:
            self._emit_sample("decode_live", None)

    def clear(self) -> dict[str, Any]:
        """Clear recorded performance history (leaves active in-flight stream trackers intact)."""
        with self._lock:
            self._kvlink.clear()
            self._indexing.clear()
            self._decode.clear()
            self._dma.clear()
            self._recent.clear()
            self._vram_conservation.clear()
            self._decode_peak_aggregate_tps = None
        self._emit_sample("cleared", None)
        return {"ok": True, "summary": self.summary()}

    # ------------------------------------------------------------------
    # Split Swarm Live Parallel Gantt Timeline Tracking
    # ------------------------------------------------------------------

    @staticmethod
    def _recompute_swarm_gantt_stats_locked(gantt: dict[str, Any], now_ms: Optional[float] = None) -> None:
        lanes: list[dict[str, Any]] = gantt.get("lanes") or []
        max_seen_ms = float(now_ms) if now_ms is not None else float(gantt.get("elapsed_ms") or 0.0)
        for ln in lanes:
            for k in ("t_start_ms", "t_patch_end_ms", "t_mount_end_ms", "t_ttft_ms", "t_done_ms", "t_now_ms"):
                v = ln.get(k)
                if v is not None and float(v) > max_seen_ms:
                    max_seen_ms = float(v)

        active_durs: list[float] = []
        lane_durs: dict[str, float] = {}
        for ln in lanes:
            t_start = float(ln.get("t_start_ms") or 0.0)
            phase = str(ln.get("phase") or "queued")
            if ln.get("t_done_ms") is not None:
                dur = max(0.0, float(ln["t_done_ms"]) - t_start)
            elif phase == "queued":
                dur = 0.0
            else:
                ref_t = max(max_seen_ms, float(ln.get("t_now_ms") or t_start))
                dur = max(0.0, ref_t - t_start)
            dur_r = round(dur, 2)
            ln["duration_ms"] = dur_r
            lane_durs[str(ln["lane_id"])] = dur_r
            if phase != "queued" or ln.get("t_done_ms") is not None:
                active_durs.append(dur_r)

        med_dur = round(float(statistics.median(active_durs)), 2) if active_durs else 0.0
        straggler_count = 0
        for ln in lanes:
            dur_r = lane_durs.get(str(ln["lane_id"]), 0.0)
            phase = str(ln.get("phase") or "queued")
            is_strag = bool(
                len(active_durs) >= 2
                and med_dur > 0.0
                and phase != "queued"
                and dur_r > (SWARM_STRAGGLER_RATIO * med_dur)
            )
            ln["is_straggler"] = is_strag
            if is_strag:
                straggler_count += 1

        gantt["elapsed_ms"] = round(max(0.0, max_seen_ms), 2)
        gantt["median_duration_ms"] = med_dur
        gantt["straggler_count"] = straggler_count
        gantt["lane_count"] = len(lanes)
        gantt["total_tokens_reused"] = sum(int(ln.get("tokens_reused") or 0) for ln in lanes)
        gantt["total_tokens_recomputed"] = sum(int(ln.get("tokens_recomputed") or 0) for ln in lanes)
        gantt["total_tokens_generated"] = sum(int(ln.get("tokens_generated") or 0) for ln in lanes)

    def begin_swarm_gantt(
        self,
        *,
        run_id: str,
        preset: str,
        lanes: Sequence[Mapping[str, Any]],
        started_at: Optional[float] = None,
    ) -> dict[str, Any]:
        """Initialize a new Split Swarm parallel Gantt timeline snapshot."""
        ts_start = round(float(started_at) if started_at is not None else time.time(), 3)
        lane_rows: list[dict[str, Any]] = []
        for idx, spec in enumerate(lanes):
            lid = str(spec.get("id") or spec.get("lane_id") or f"lane_{idx}")
            lbl = str(spec.get("label") or lid)
            lane_rows.append({
                "lane_id": lid,
                "label": lbl,
                "phase": "queued",
                "t_start_ms": 0.0,
                "t_patch_end_ms": None,
                "t_mount_end_ms": None,
                "t_ttft_ms": None,
                "t_done_ms": None,
                "t_now_ms": 0.0,
                "duration_ms": 0.0,
                "tokens_generated": 0,
                "tokens_reused": 0,
                "tokens_recomputed": 0,
                "patch_ms": 0.0,
                "link_ms": 0.0,
                "ttft_ms": 0.0,
                "decode_tps": 0.0,
                "is_straggler": False,
                "error": None,
            })
        gantt: dict[str, Any] = {
            "run_id": str(run_id),
            "preset": str(preset or "custom"),
            "status": "running",
            "started_at": ts_start,
            "finished_at": None,
            "wall_ms": 0.0,
            "elapsed_ms": 0.0,
            "lane_count": len(lane_rows),
            "median_duration_ms": 0.0,
            "straggler_count": 0,
            "total_tokens_reused": 0,
            "total_tokens_recomputed": 0,
            "total_tokens_generated": 0,
            "lanes": lane_rows,
        }
        with self._lock:
            self._last_swarm_gantt = gantt
            return copy.deepcopy(gantt)

    def update_swarm_lane(
        self,
        run_id: str,
        lane_id: str,
        *,
        phase: str,
        t_now_ms: float,
        t_start_ms: Optional[float] = None,
        t_patch_end_ms: Optional[float] = None,
        t_mount_end_ms: Optional[float] = None,
        t_ttft_ms: Optional[float] = None,
        t_done_ms: Optional[float] = None,
        tokens_generated: Optional[int] = None,
        tokens_reused: Optional[int] = None,
        tokens_recomputed: Optional[int] = None,
        patch_ms: Optional[float] = None,
        link_ms: Optional[float] = None,
        ttft_ms: Optional[float] = None,
        decode_tps: Optional[float] = None,
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        """Update a single Split Swarm lane phase/timestamps and return a lightweight `swarm_lane_tick` payload."""
        now_r = round(max(0.0, float(t_now_ms)), 2)
        with self._lock:
            gantt = self._last_swarm_gantt
            if gantt is None or gantt.get("run_id") != run_id:
                return {
                    "run_id": str(run_id),
                    "lane_id": str(lane_id),
                    "label": str(lane_id),
                    "phase": str(phase),
                    "t_start_ms": round(float(t_start_ms or 0.0), 2),
                    "t_patch_end_ms": round(float(t_patch_end_ms), 2) if t_patch_end_ms is not None else None,
                    "t_mount_end_ms": round(float(t_mount_end_ms), 2) if t_mount_end_ms is not None else None,
                    "t_ttft_ms": round(float(t_ttft_ms), 2) if t_ttft_ms is not None else None,
                    "t_done_ms": round(float(t_done_ms), 2) if t_done_ms is not None else None,
                    "t_now_ms": now_r,
                    "tokens_generated": max(0, int(tokens_generated or 0)),
                    "tokens_reused": max(0, int(tokens_reused or 0)),
                    "tokens_recomputed": max(0, int(tokens_recomputed or 0)),
                    "patch_ms": round(max(0.0, float(patch_ms or 0.0)), 2),
                    "link_ms": round(max(0.0, float(link_ms or 0.0)), 2),
                    "is_straggler": False,
                    "median_duration_ms": 0.0,
                    "lane_count": 1,
                    "error": error,
                }

            target = next((ln for ln in gantt["lanes"] if ln["lane_id"] == lane_id), None)
            if target is None:
                target = {
                    "lane_id": str(lane_id),
                    "label": str(lane_id),
                    "phase": str(phase),
                    "t_start_ms": 0.0,
                    "t_patch_end_ms": None,
                    "t_mount_end_ms": None,
                    "t_ttft_ms": None,
                    "t_done_ms": None,
                    "t_now_ms": now_r,
                    "duration_ms": 0.0,
                    "tokens_generated": 0,
                    "tokens_reused": 0,
                    "tokens_recomputed": 0,
                    "patch_ms": 0.0,
                    "link_ms": 0.0,
                    "ttft_ms": 0.0,
                    "decode_tps": 0.0,
                    "is_straggler": False,
                    "error": None,
                }
                gantt["lanes"].append(target)

            target["phase"] = str(phase)
            target["t_now_ms"] = now_r
            if t_start_ms is not None:
                target["t_start_ms"] = round(max(0.0, float(t_start_ms)), 2)
            if t_patch_end_ms is not None:
                target["t_patch_end_ms"] = round(max(target["t_start_ms"], float(t_patch_end_ms)), 2)
            if t_mount_end_ms is not None:
                floor_m = target["t_patch_end_ms"] if target["t_patch_end_ms"] is not None else target["t_start_ms"]
                target["t_mount_end_ms"] = round(max(floor_m, float(t_mount_end_ms)), 2)
            if t_ttft_ms is not None:
                floor_t = target["t_mount_end_ms"] if target["t_mount_end_ms"] is not None else target["t_start_ms"]
                target["t_ttft_ms"] = round(max(floor_t, float(t_ttft_ms)), 2)
            if t_done_ms is not None:
                floor_d = (
                    target["t_ttft_ms"]
                    if target["t_ttft_ms"] is not None
                    else (target["t_mount_end_ms"] if target["t_mount_end_ms"] is not None else target["t_start_ms"])
                )
                target["t_done_ms"] = round(max(floor_d, float(t_done_ms)), 2)
            if tokens_generated is not None:
                target["tokens_generated"] = max(0, int(tokens_generated))
            if tokens_reused is not None:
                target["tokens_reused"] = max(0, int(tokens_reused))
            if tokens_recomputed is not None:
                target["tokens_recomputed"] = max(0, int(tokens_recomputed))
            if patch_ms is not None:
                target["patch_ms"] = round(max(0.0, float(patch_ms)), 2)
            if link_ms is not None:
                target["link_ms"] = round(max(0.0, float(link_ms)), 2)
            if ttft_ms is not None:
                target["ttft_ms"] = round(max(0.0, float(ttft_ms)), 2)
            if decode_tps is not None:
                target["decode_tps"] = round(max(0.0, float(decode_tps)), 1)
            if error is not None:
                target["error"] = str(error)

            self._recompute_swarm_gantt_stats_locked(gantt, now_ms=now_r)
            return {
                "run_id": gantt["run_id"],
                "preset": gantt["preset"],
                "lane_id": target["lane_id"],
                "label": target["label"],
                "phase": target["phase"],
                "t_start_ms": target["t_start_ms"],
                "t_patch_end_ms": target["t_patch_end_ms"],
                "t_mount_end_ms": target["t_mount_end_ms"],
                "t_ttft_ms": target["t_ttft_ms"],
                "t_done_ms": target["t_done_ms"],
                "t_now_ms": now_r,
                "duration_ms": target["duration_ms"],
                "tokens_generated": target["tokens_generated"],
                "tokens_reused": target["tokens_reused"],
                "tokens_recomputed": target["tokens_recomputed"],
                "patch_ms": target["patch_ms"],
                "link_ms": target["link_ms"],
                "ttft_ms": target["ttft_ms"],
                "decode_tps": target["decode_tps"],
                "is_straggler": target["is_straggler"],
                "median_duration_ms": gantt["median_duration_ms"],
                "lane_count": gantt["lane_count"],
                "straggler_count": gantt["straggler_count"],
                "error": target["error"],
            }

    def finish_swarm_gantt(self, run_id: str, *, wall_ms: float) -> Optional[dict[str, Any]]:
        """Finalize the Split Swarm Gantt timeline after all lanes settle."""
        wall_r = round(max(0.0, float(wall_ms)), 2)
        with self._lock:
            gantt = self._last_swarm_gantt
            if gantt is None or gantt.get("run_id") != run_id:
                return None
            gantt["status"] = "done"
            gantt["finished_at"] = round(time.time(), 3)
            gantt["wall_ms"] = wall_r
            self._recompute_swarm_gantt_stats_locked(gantt, now_ms=wall_r)
            if wall_r > float(gantt.get("elapsed_ms") or 0.0):
                gantt["elapsed_ms"] = wall_r
            return copy.deepcopy(gantt)

    def get_last_swarm_gantt(self) -> Optional[dict[str, Any]]:
        """Return a thread-safe copy of the latest active or completed Split Swarm Gantt timeline."""
        with self._lock:
            return copy.deepcopy(self._last_swarm_gantt) if self._last_swarm_gantt is not None else None

    def _compute_prefill_baseline_locked(self) -> dict[str, Any]:
        """Compute theoretical standard prefix-cache prefill slope (ms/tok) from measured indexing samples or explicit estimate."""
        non_cached = [
            s
            for s in self._indexing
            if (not s.get("cached"))
            and s.get("tok_per_sec") is not None
            and float(s["tok_per_sec"]) > 0.0
        ]
        if non_cached:
            tot_tok = sum(int(s.get("n_tokens") or 0) for s in non_cached)
            tot_ms = sum(float(s.get("elapsed_ms") or 0.0) for s in non_cached)
            if tot_tok > 0 and tot_ms > 0.0:
                prefill_tps = round(tot_tok / (tot_ms / 1000.0), 1)
            else:
                prefill_tps = round(sum(float(s["tok_per_sec"]) for s in non_cached) / len(non_cached), 1)
            slope_ms = round(1000.0 / max(prefill_tps, 1e-6), 6)
            return {
                "prefill_tok_per_sec": prefill_tps,
                "standard_prefill_slope_ms_per_tok": slope_ms,
                "baseline_source": "measured",
                "sample_count": len(non_cached),
            }
        est_tps = DEFAULT_ESTIMATED_PREFILL_TOK_PER_SEC
        return {
            "prefill_tok_per_sec": est_tps,
            "standard_prefill_slope_ms_per_tok": round(1000.0 / est_tps, 6),
            "baseline_source": "estimated",
            "sample_count": 0,
        }

    # ------------------------------------------------------------------
    # Aggregated Summary & Full Snapshot
    # ------------------------------------------------------------------

    def summary(self, engine_metrics: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Compute compact rolling telemetry summary for topbar pill & state snapshot."""
        inflight_engine, free_request_slots = self._read_engine_inflight(engine_metrics=engine_metrics)

        with self._lock:
            last_kv: Optional[dict[str, Any]] = None
            if self._kvlink:
                lk = self._kvlink[-1]
                last_kv = {
                    "link_tok_per_sec": lk["link_tok_per_sec"],
                    "compose_ms": lk["compose_ms"],
                    "ttft_ms": lk.get("ttft_ms"),
                    "total_tokens": lk["total_tokens"],
                    "n_bricks": lk["n_bricks"],
                    "rev": lk["rev"],
                    "bytes_moved": lk.get("bytes_moved"),
                    "mib_moved": lk.get("mib_moved"),
                    "effective_gb_per_s": lk.get("effective_gb_per_s"),
                    "bw_basis": lk.get("bw_basis"),
                    "io_mode": lk.get("io_mode"),
                    "brick_format": lk.get("brick_format"),
                    "crc_verified": lk.get("crc_verified"),
                    "identity_verified": lk.get("identity_verified"),
                    "edit_position_pct": lk.get("edit_position_pct"),
                    "edit_tokens": lk.get("edit_tokens"),
                    "backend_mode": lk.get("backend_mode"),
                    "waterfall": lk.get("waterfall"),
                    "provenance": lk.get("provenance", "measured"),
                }

            prefill_baseline = self._compute_prefill_baseline_locked()

            # Exclude pure cache hits from last_indexing!
            last_idx: Optional[dict[str, Any]] = None
            non_cached_idx = [s for s in self._indexing if not s.get("cached") and s.get("tok_per_sec") is not None]
            if non_cached_idx:
                li = non_cached_idx[-1]
                last_idx = {
                    "tok_per_sec": li["tok_per_sec"],
                    "elapsed_ms": li["elapsed_ms"],
                    "n_tokens": li["n_tokens"],
                    "label": li["label"],
                    "kind": li["kind"],
                    "provenance": li.get("provenance", "measured"),
                }

            decode_list = list(self._decode)
            decode_last_tps: Optional[float] = decode_list[-1]["decode_tps"] if decode_list else None
            recent_dec = decode_list[-DECODE_AVG_WINDOW:]
            decode_avg_ind: Optional[float] = (
                round(sum(float(d["decode_tps"]) for d in recent_dec) / len(recent_dec), 1)
                if recent_dec
                else None
            )

            inflight_studio = len(self.active_streams)
            if inflight_studio > 0:
                decode_agg_tps: Optional[float] = self._current_live_aggregate_locked()
                aggregate_live = True
            else:
                decode_agg_tps = decode_last_tps
                aggregate_live = False

            peak_agg = self._decode_peak_aggregate_tps
            if decode_agg_tps is not None and (peak_agg is None or decode_agg_tps > peak_agg):
                peak_agg = round(float(decode_agg_tps), 1)

            last_dma: Optional[dict[str, Any]] = None
            if self._dma:
                ld = self._dma[-1]
                last_dma = {
                    "action": ld["action"],
                    "mb_per_sec": ld["mb_per_sec"],
                    "elapsed_ms": ld["elapsed_ms"],
                    "bytes": ld["bytes"],
                    "n_bricks": ld["n_bricks"],
                }

            # Compact sparkline values for topbar pill (last 12 kvlink or decode values)
            if self._kvlink:
                spark_mode = "kvlink"
                spark_vals = [float(s["link_tok_per_sec"]) for s in list(self._kvlink)[-12:]]
            elif decode_list:
                spark_mode = "decode"
                spark_vals = [float(s["decode_tps"]) for s in decode_list[-12:]]
            else:
                spark_mode = "kvlink"
                spark_vals = []

            counts = {
                "kvlink": len(self._kvlink),
                "indexing": len(non_cached_idx),
                "indexing_total": len(self._indexing),
                "decode": len(decode_list),
                "dma": len(self._dma),
            }

        return {
            "last_kvlink": last_kv,
            "last_indexing": last_idx,
            "last_dma": last_dma,
            "decode_last_tps": decode_last_tps,
            "decode_avg_individual_tps": decode_avg_ind,
            "decode_aggregate_tps": decode_agg_tps,
            "aggregate_live": aggregate_live,
            "decode_peak_aggregate_tps": peak_agg,
            "inflight_studio": inflight_studio,
            "inflight_engine": inflight_engine,
            "free_request_slots": free_request_slots,
            "inflight": {
                "studio": inflight_studio,
                "engine": inflight_engine,
                "free_request_slots": free_request_slots,
            },
            "sparkline": {
                "mode": spark_mode,
                "values": spark_vals,
            },
            "vram_conservation": self.get_vram_conservation_status(),
            "counts": counts,
            "prefill_tok_per_sec": prefill_baseline["prefill_tok_per_sec"],
            "standard_prefill_slope_ms_per_tok": prefill_baseline["standard_prefill_slope_ms_per_tok"],
            "baseline_source": prefill_baseline["baseline_source"],
        }

    def snapshot(
        self,
        engine_metrics: Optional[Mapping[str, Any]] = None,
        *,
        baselines: Optional[list[dict[str, Any]]] = None,
        kvb3_contract: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Return full telemetry snapshot for `GET /api/studio/perf`."""
        summ = self.summary(engine_metrics=engine_metrics)
        with self._lock:
            series = {
                "kvlink": list(self._kvlink),
                "indexing": list(self._indexing),
                "decode": list(self._decode),
                "dma": list(self._dma),
            }
            recent = list(self._recent)[-30:]
            conservation_history = [dict(s) for s in self._vram_conservation]
            scaling_baseline = self._compute_prefill_baseline_locked()
        out: dict[str, Any] = {
            "summary": summ,
            "series": series,
            "recent": recent,
            "vram_conservation_history": conservation_history,
            "vram_conservation_status": summ.get("vram_conservation"),
            "baselines": list(baselines) if baselines is not None else [],
            "prefill_tok_per_sec": scaling_baseline["prefill_tok_per_sec"],
            "standard_prefill_slope_ms_per_tok": scaling_baseline["standard_prefill_slope_ms_per_tok"],
            "baseline_source": scaling_baseline["baseline_source"],
            "scaling_baseline": scaling_baseline,
        }
        if kvb3_contract is not None:
            out["kvb3_contract"] = kvb3_contract
        return out

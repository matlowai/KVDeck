"""Bounded, thread-safe performance telemetry collector for KVLink Studio.

Records real wall-clock and engine-reported performance samples across 4 separate series:
  - `kvlink`: Warm GPU KV bus linking / compose throughput (`M tok/s`, `compose_ms`).
  - `indexing`: Cold brick extraction & Hot T2 patch prefill (`tok/s`, excluding Python cache hits).
  - `decode`: Live & completed generation throughput (`tok/s`), TTFT, individual rolling avg,
              live concurrent aggregate throughput, and Studio/Engine in-flight counters.
  - `dma`: VRAM<->RAM and VRAM<->NVMe offload/reload transfer throughput (`MB/s`).
"""
from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Callable, Mapping, Optional

MAX_PERF_SAMPLES: int = 120
DECODE_AVG_WINDOW: int = 20
LIVE_SSE_THROTTLE_S: float = 0.25


class PerfMonitor:
    """Thread-safe bounded ring-buffer telemetry recorder."""

    def __init__(
        self,
        max_samples: int = MAX_PERF_SAMPLES,
        on_sample: Optional[Callable[[str, Optional[dict[str, Any]], dict[str, Any]], None]] = None,
        metrics_getter: Optional[Callable[[], Mapping[str, Any]]] = None,
    ) -> None:
        self.max_samples = max(1, int(max_samples))
        self._on_sample = on_sample
        self._metrics_getter = metrics_getter
        self._lock = threading.RLock()

        self._kvlink: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._indexing: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._decode: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._dma: deque[dict[str, Any]] = deque(maxlen=self.max_samples)
        self._recent: deque[dict[str, Any]] = deque(maxlen=self.max_samples)

        # Active in-flight Studio streams: req_id -> state dict
        self.active_streams: dict[str, dict[str, Any]] = {}
        self._decode_peak_aggregate_tps: Optional[float] = None
        self._last_live_emit_t: float = 0.0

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
        provenance: str = "measured",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record a warm GPU KV bus compose/link measurement (`M tok/s`)."""
        toks = max(0, int(total_tokens or 0))
        pages = max(0, int(total_pages or 0))
        bricks = max(0, int(n_bricks or 0))
        ms = max(0.0, float(compose_ms or 0.0))
        link_tps = round(toks / (ms / 1000.0), 1) if (ms > 0.0 and toks > 0) else 0.0

        sample: dict[str, Any] = {
            "ts": round(float(ts) if ts is not None else time.time(), 3),
            "category": "kvlink",
            "rev": int(rev),
            "n_bricks": bricks,
            "total_tokens": toks,
            "total_pages": pages,
            "compose_ms": round(ms, 3),
            "link_tok_per_sec": link_tps,
            "label": f"Bus rev {int(rev)} ({bricks}b)",
            "provenance": str(provenance or "measured"),
        }
        with self._lock:
            self._kvlink.append(sample)
            self._recent.append(sample)
        self._emit_sample("kvlink", sample)
        return sample

    def record_dma(
        self,
        *,
        action: str,
        n_bricks: int,
        n_bytes: int,
        elapsed_ms: float,
        label: str = "",
        provenance: str = "measured",
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Record a VRAM<->RAM or VRAM<->NVMe DMA transfer measurement (`MB/s`)."""
        act = str(action or "offload_ram").strip().lower()
        if act not in ("offload_ram", "offload_nvme", "reload"):
            act = "offload_ram"
        bricks = max(0, int(n_bricks or 0))
        b_cnt = max(0, int(n_bytes or 0))
        ms = max(0.0, float(elapsed_ms or 0.0))
        mb = b_cnt / (1024.0 * 1024.0) if b_cnt > 0 else 0.0
        mb_s = round(mb / (ms / 1000.0), 1) if (ms > 0.0 and b_cnt > 0) else 0.0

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
            "provenance": str(provenance or "measured"),
        }
        with self._lock:
            self._dma.append(sample)
            self._recent.append(sample)
        self._emit_sample("dma", sample)
        return sample

    # ------------------------------------------------------------------
    # Live In-Flight Decode Tracking & Completion Recording
    # ------------------------------------------------------------------

    def start_stream(
        self,
        req_id: str,
        *,
        label: str = "",
        max_tokens: int = 65536,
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
        max_tokens: int = 65536,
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
            self._decode_peak_aggregate_tps = None
        self._emit_sample("cleared", None)
        return {"ok": True, "summary": self.summary()}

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
                    "total_tokens": lk["total_tokens"],
                    "n_bricks": lk["n_bricks"],
                    "rev": lk["rev"],
                    "provenance": lk.get("provenance", "measured"),
                }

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
            "counts": counts,
        }

    def snapshot(self, engine_metrics: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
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
        return {
            "summary": summ,
            "series": series,
            "recent": recent,
        }

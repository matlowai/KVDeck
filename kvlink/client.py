"""Persistent JSON-lines client for kvlink-daemon (with streaming & Flare-parity ops)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from kvlink import host_memory

HARD_MIN_MAX_NEW = 65536
DEFAULT_DAEMON_BIN = os.environ.get(
    "KVLINK_DAEMON_BIN",
    str(Path(__file__).resolve().parents[1] / "build" / "kvlink-daemon"),
)
DEFAULT_MODEL_PATH = os.environ.get("KVLINK_MODEL_PATH", "")


class KVLinkDaemonError(RuntimeError):
    """Structured error raised when kvlink-daemon returns ok=false (carries http_status)."""

    def __init__(self, op: str, response: Dict[str, Any]) -> None:
        self.op = op
        self.response = response
        self.http_status = int(response.get("http_status", 500))
        super().__init__(f"kvlink-daemon error for {op}: {response}")


class KVLinkDaemonClient:
    def __init__(
        self,
        daemon_bin: Optional[str] = None,
        model_path: Optional[str] = None,
        n_ctx: int = 131072,
        writer_ctx: int = 65536,
        n_batch: int = 2048,
        gpu_id: Optional[int] = None,
        kv_type: str = "q8_0",
        nvme_offload_dir: str = "",
        max_write_gb_per_day: float = 20.0,
        ram_floor_gib: Optional[float] = None,  # None: this computer's floor
        micro_loop_weights: str = "",
        micro_loop_pack_dir: str = "",
    ) -> None:
        daemon_bin = daemon_bin or os.environ.get("KVLINK_DAEMON_BIN", DEFAULT_DAEMON_BIN)
        model_path = model_path or os.environ.get("KVLINK_MODEL_PATH", DEFAULT_MODEL_PATH)
        resolved_gpu = int(os.environ.get("KVLINK_GPU_ID", "1")) if gpu_id is None else int(gpu_id)
        omp_threads = str(os.environ.get("KVLINK_OMP_THREADS", "8"))

        if not Path(daemon_bin).is_file():
            raise FileNotFoundError(
                f"kvlink-daemon is not built: nothing at {daemon_bin}. It needs a patched llama.cpp "
                "(see backends/llama_cpp/README.md in a checkout), then ./scripts/build_daemon.sh; "
                "set KVLINK_DAEMON_BIN to the binary."
            )

        if ram_floor_gib is None:
            ram_floor_gib = host_memory.ram_floor_gib()

        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(resolved_gpu)
        env["OMP_NUM_THREADS"] = omp_threads
        env["OPENBLAS_NUM_THREADS"] = omp_threads
        env["MKL_NUM_THREADS"] = omp_threads

        cmd = [
            daemon_bin,
            "--model", model_path,
            "--n-ctx", str(n_ctx),
            "--writer-ctx", str(writer_ctx),
            "--n-batch", str(n_batch),
            "--kv-type", str(kv_type),
            "--max-write-gb-per-day", str(max_write_gb_per_day),
            "--ram-floor-gib", str(ram_floor_gib),
        ]
        if nvme_offload_dir:
            cmd.extend(["--nvme-offload-dir", str(nvme_offload_dir)])
        if micro_loop_weights:
            cmd.extend(["--micro-loop-weights", str(micro_loop_weights)])
        if micro_loop_pack_dir:
            cmd.extend(["--micro-loop-pack-dir", str(micro_loop_pack_dir)])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._read_reply()
        if not ready.get("ok") or ready.get("event") != "ready":
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"kvlink-daemon failed to start: {ready} | stderr={err[-800:]}")
        self.ready_info = ready

    def _read_reply(self) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"kvlink-daemon EOF | stderr={err[-800:]}")
        return json.loads(line)

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        resp = self._read_reply()
        if not resp.get("ok"):
            raise KVLinkDaemonError(str(payload.get("op", "unknown")), resp)
        return resp

    def call_stream(self, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        """Send a streaming step request and yield live `token` events until final `done`."""
        assert self.proc.stdin is not None
        req = dict(payload)
        req["stream_tokens"] = True
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            msg = self._read_reply()
            if msg.get("type") == "token":
                yield msg
                continue
            if not msg.get("ok"):
                raise KVLinkDaemonError(str(payload.get("op", "unknown")), msg)
            yield msg
            return

    def set_primer(self, text: str, keep_b0: bool = True, align_kpool4: bool = True, pad_mode: str = "bpe_valid") -> Dict[str, Any]:
        return self.call({"op": "set_primer", "text": text, "keep_b0": keep_b0, "align_kpool4": align_kpool4, "pad_mode": pad_mode})

    def compile_brick(
        self,
        brick_id: str,
        text: str,
        align_kpool4: bool = True,
        pad_mode: str = "bpe_valid",
        immutable: bool = True,
    ) -> Dict[str, Any]:
        return self.call({
            "op": "compile_brick",
            "id": brick_id,
            "text": text,
            "align_kpool4": align_kpool4,
            "pad_mode": pad_mode,
            "immutable": immutable,
        })

    def free_brick(self, brick_id: str) -> Dict[str, Any]:
        return self.call({"op": "free_brick", "id": brick_id})

    def list_bricks(self) -> Dict[str, Any]:
        return self.call({"op": "list_bricks"})

    def evict_bricks(
        self,
        brick_ids: Optional[List[str]] = None,
        prefix: str = "",
        all_bricks: bool = False,
        delete_files: bool = False,
    ) -> Dict[str, Any]:
        return self.call({
            "op": "evict_bricks",
            "brick_ids": list(brick_ids or []),
            "prefix": prefix,
            "all": all_bricks,
            "delete_files": delete_files,
        })

    def save_brick(
        self,
        brick_id: str,
        path: str,
        fmt: str = "kvb3",
        strip_state: bool = False,
        model_arch_id: str = "",
        primer_hash: str = "",
        params_hash: str = "",
        content_hash: str = "",
    ) -> Dict[str, Any]:
        return self.call({
            "op": "save_brick",
            "id": brick_id,
            "path": path,
            "format": fmt,
            "strip_state": strip_state,
            "model_arch_id": model_arch_id,
            "primer_hash": primer_hash,
            "params_hash": params_hash,
            "content_hash": content_hash,
        })

    def load_brick(self, brick_id: str, path: str, allow_o_direct: bool = True) -> Dict[str, Any]:
        return self.call({"op": "load_brick", "id": brick_id, "path": path, "allow_o_direct": allow_o_direct})

    def register_kvb3(
        self,
        brick_id: str,
        kvb3_path: str,
        *,
        allow_o_direct: bool = True,
        require_identity: bool = False,
        expected_encoding_id: int = 1,
        model_arch_id: str = "",
        primer_hash: str = "",
        params_hash: str = "",
        state_stripped: bool = False,
    ) -> Dict[str, Any]:
        return self.call({
            "op": "register_kvb3",
            "brick_id": brick_id,
            "kvb3_path": kvb3_path,
            "allow_o_direct": allow_o_direct,
            "require_identity": require_identity,
            "expected_encoding_id": expected_encoding_id,
            "model_arch_id": model_arch_id,
            "primer_hash": primer_hash,
            "params_hash": params_hash,
            "state_stripped": state_stripped,
        })

    def offload_bricks(
        self,
        brick_ids: List[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = True,
        drop_ram: Optional[bool] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "op": "offload_bricks",
            "brick_ids": list(brick_ids),
            "target": target,
            "immutable": immutable,
            "strip_state": strip_state,
        }
        if drop_ram is not None:
            payload["drop_ram"] = bool(drop_ram)
        return self.call(payload)

    def reload_bricks(self, brick_ids: List[str]) -> Dict[str, Any]:
        return self.call({"op": "reload_bricks", "brick_ids": list(brick_ids)})

    def overwrite_span(self, start_cell: int, brick_id: str) -> Dict[str, Any]:
        return self.call({"op": "overwrite_span", "start_cell": int(start_cell), "brick_id": brick_id})

    def preload_lora(self, lora_path: str) -> Dict[str, Any]:
        return self.call({"op": "preload_lora", "lora_path": lora_path})

    def writer_hash(self) -> str:
        return self.call({"op": "writer_hash"})["writer_hash"]

    def _build_link_payload(
        self,
        brick_ids: List[str],
        binder_text: str,
        prompt_text: str = "",
        *,
        prompt_messages: Optional[List[Dict[str, str]]] = None,
        include_b0: bool = True,
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
        gdn_decay_gamma: float = 0.65,
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        loop_breaker_profile: str = "",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
        allow_ctx_clamp: bool = False,
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        payload: Dict[str, Any] = {
            "op": "link_and_step",
            "include_b0": include_b0,
            "use_seq_cp_pool": use_seq_cp_pool,
            "gdn_compose_mode": gdn_compose_mode,
            "gdn_decay_gamma": float(gdn_decay_gamma),
            "brick_ids": brick_ids,
            "binder_text": binder_text,
            "prompt_text": prompt_text,
            "lora_path": lora_path,
            "lora_scale": float(lora_scale),
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
            "loop_breaker_mode": loop_breaker_mode,
            "micro_loop_mode": micro_loop_mode,
            "micro_loop_weights": micro_loop_weights,
            "include_loop_telemetry": include_loop_telemetry,
            "allow_ctx_clamp": allow_ctx_clamp,
        }
        if loop_breaker_profile:
            payload["loop_breaker_profile"] = loop_breaker_profile
        if prompt_messages is not None:
            payload["prompt_messages"] = prompt_messages
        if wait_governor is not None:
            payload["wait_governor"] = wait_governor
        return payload

    def link_and_step(
        self,
        brick_ids: List[str],
        binder_text: str,
        prompt_text: str = "",
        include_b0: bool = True,
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
        gdn_decay_gamma: float = 0.65,
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        loop_breaker_profile: str = "",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
        prompt_messages: Optional[List[Dict[str, str]]] = None,
        allow_ctx_clamp: bool = False,
    ) -> Dict[str, Any]:
        return self.call(self._build_link_payload(
            brick_ids=brick_ids, binder_text=binder_text, prompt_text=prompt_text,
            prompt_messages=prompt_messages, include_b0=include_b0, use_seq_cp_pool=use_seq_cp_pool,
            gdn_compose_mode=gdn_compose_mode, gdn_decay_gamma=gdn_decay_gamma,
            lora_path=lora_path, lora_scale=lora_scale, max_new=max_new, temp=temp,
            top_p=top_p, top_k=top_k, presence_penalty=presence_penalty, seed=seed,
            capture_raw_output=capture_raw_output, loop_breaker_mode=loop_breaker_mode,
            loop_breaker_profile=loop_breaker_profile,
            micro_loop_mode=micro_loop_mode, micro_loop_weights=micro_loop_weights,
            wait_governor=wait_governor, include_loop_telemetry=include_loop_telemetry,
            allow_ctx_clamp=allow_ctx_clamp,
        ))

    def iter_link_and_step(self, *args: Any, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        return self.call_stream(self._build_link_payload(*args, **kwargs))

    def native_step(
        self,
        full_text: str,
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        payload: Dict[str, Any] = {
            "op": "native_step",
            "full_text": full_text,
            "lora_path": lora_path,
            "lora_scale": float(lora_scale),
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
            "loop_breaker_mode": loop_breaker_mode,
            "micro_loop_mode": micro_loop_mode,
            "micro_loop_weights": micro_loop_weights,
            "include_loop_telemetry": include_loop_telemetry,
        }
        if wait_governor is not None:
            payload["wait_governor"] = wait_governor
        return self.call(payload)

    def resident_open(
        self,
        system_text: str,
        files: List[Dict[str, str]],
        slack_tokens: int = 256,
        pad_mode: str = "bpe_valid",
    ) -> Dict[str, Any]:
        return self.call({
            "op": "resident_open",
            "system_text": system_text,
            "files": files,
            "slack_tokens": slack_tokens,
            "pad_mode": pad_mode,
        })

    def resident_patch(
        self,
        patches: List[Dict[str, str]],
        pad_mode: str = "bpe_valid",
    ) -> Dict[str, Any]:
        return self.call({
            "op": "resident_patch",
            "patches": patches,
            "pad_mode": pad_mode,
        })

    def resident_evict(self, ids: List[str], pad_mode: str = "bpe_valid") -> Dict[str, Any]:
        return self.call({"op": "resident_evict", "ids": list(ids), "pad_mode": pad_mode})

    def _build_resident_step_payload(
        self,
        binder_text: str,
        prompt_text: str = "",
        *,
        prompt_messages: Optional[List[Dict[str, str]]] = None,
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        loop_breaker_profile: str = "",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
        allow_ctx_clamp: bool = False,
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        payload: Dict[str, Any] = {
            "op": "resident_step",
            "binder_text": binder_text,
            "prompt_text": prompt_text,
            "lora_path": lora_path,
            "lora_scale": float(lora_scale),
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
            "loop_breaker_mode": loop_breaker_mode,
            "micro_loop_mode": micro_loop_mode,
            "micro_loop_weights": micro_loop_weights,
            "include_loop_telemetry": include_loop_telemetry,
            "allow_ctx_clamp": allow_ctx_clamp,
        }
        if loop_breaker_profile:
            payload["loop_breaker_profile"] = loop_breaker_profile
        if prompt_messages is not None:
            payload["prompt_messages"] = prompt_messages
        if wait_governor is not None:
            payload["wait_governor"] = wait_governor
        return payload

    def resident_step(
        self,
        binder_text: str,
        prompt_text: str = "",
        lora_path: str = "",
        lora_scale: float = 1.0,
        max_new: int = HARD_MIN_MAX_NEW,
        temp: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 42,
        capture_raw_output: bool = True,
        loop_breaker_mode: str = "off",
        loop_breaker_profile: str = "",
        micro_loop_mode: str = "off",
        micro_loop_weights: str = "",
        wait_governor: Optional[Dict[str, Any]] = None,
        include_loop_telemetry: bool = False,
        prompt_messages: Optional[List[Dict[str, str]]] = None,
        allow_ctx_clamp: bool = False,
    ) -> Dict[str, Any]:
        return self.call(self._build_resident_step_payload(
            binder_text=binder_text, prompt_text=prompt_text, prompt_messages=prompt_messages,
            lora_path=lora_path, lora_scale=lora_scale, max_new=max_new, temp=temp,
            top_p=top_p, top_k=top_k, presence_penalty=presence_penalty, seed=seed,
            capture_raw_output=capture_raw_output, loop_breaker_mode=loop_breaker_mode,
            loop_breaker_profile=loop_breaker_profile,
            micro_loop_mode=micro_loop_mode, micro_loop_weights=micro_loop_weights,
            wait_governor=wait_governor, include_loop_telemetry=include_loop_telemetry,
            allow_ctx_clamp=allow_ctx_clamp,
        ))

    def iter_resident_step(self, *args: Any, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        return self.call_stream(self._build_resident_step_payload(*args, **kwargs))

    def close(self) -> None:
        try:
            self.call({"op": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

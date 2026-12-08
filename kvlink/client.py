"""Persistent JSON-lines client for kvlink-daemon."""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, List, Optional

HARD_MIN_MAX_NEW = 65536
DEFAULT_DAEMON_BIN = os.environ.get("KVLINK_DAEMON_BIN", "/mnt/weights/ai/kvlink/build/kvlink-daemon")
DEFAULT_MODEL_PATH = os.environ.get(
    "KVLINK_MODEL_PATH",
    "/mnt/weights/ai/unsloth/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
)


class KVLinkDaemonClient:
    def __init__(
        self,
        daemon_bin: Optional[str] = None,
        model_path: Optional[str] = None,
        n_ctx: int = 131072,
        writer_ctx: int = 65536,
        n_batch: int = 2048,
        gpu_id: Optional[int] = None,
    ) -> None:
        daemon_bin = daemon_bin or os.environ.get("KVLINK_DAEMON_BIN", DEFAULT_DAEMON_BIN)
        model_path = model_path or os.environ.get("KVLINK_MODEL_PATH", DEFAULT_MODEL_PATH)
        resolved_gpu = int(os.environ.get("KVLINK_GPU_ID", "1")) if gpu_id is None else int(gpu_id)
        omp_threads = str(os.environ.get("KVLINK_OMP_THREADS", "8"))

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
        ]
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
            raise RuntimeError(f"kvlink-daemon error for {payload.get('op')}: {resp}")
        return resp

    def set_primer(self, text: str, keep_b0: bool = True, align_kpool4: bool = True, pad_mode: str = "bpe_valid") -> Dict[str, Any]:
        return self.call({"op": "set_primer", "text": text, "keep_b0": keep_b0, "align_kpool4": align_kpool4, "pad_mode": pad_mode})

    def compile_brick(self, brick_id: str, text: str, align_kpool4: bool = True, pad_mode: str = "bpe_valid") -> Dict[str, Any]:
        return self.call({"op": "compile_brick", "id": brick_id, "text": text, "align_kpool4": align_kpool4, "pad_mode": pad_mode})

    def free_brick(self, brick_id: str) -> Dict[str, Any]:
        return self.call({"op": "free_brick", "id": brick_id})

    def save_brick(self, brick_id: str, path: str) -> Dict[str, Any]:
        return self.call({"op": "save_brick", "id": brick_id, "path": path})

    def load_brick(self, brick_id: str, path: str) -> Dict[str, Any]:
        return self.call({"op": "load_brick", "id": brick_id, "path": path})

    def preload_lora(self, lora_path: str) -> Dict[str, Any]:
        return self.call({"op": "preload_lora", "lora_path": lora_path})

    def writer_hash(self) -> str:
        return self.call({"op": "writer_hash"})["writer_hash"]

    def link_and_step(
        self,
        brick_ids: List[str],
        binder_text: str,
        prompt_text: str,
        include_b0: bool = True,
        use_seq_cp_pool: bool = False,
        gdn_compose_mode: str = "decay_blend",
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
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        return self.call({
            "op": "link_and_step",
            "include_b0": include_b0,
            "use_seq_cp_pool": use_seq_cp_pool,
            "gdn_compose_mode": gdn_compose_mode,
            "brick_ids": brick_ids,
            "binder_text": binder_text,
            "prompt_text": prompt_text,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
            "loop_breaker_mode": loop_breaker_mode,
        })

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
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        return self.call({
            "op": "native_step",
            "full_text": full_text,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
        })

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

    def resident_step(
        self,
        binder_text: str,
        prompt_text: str,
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
    ) -> Dict[str, Any]:
        if max_new < HARD_MIN_MAX_NEW:
            raise ValueError(f"max_new={max_new} violates 64k ({HARD_MIN_MAX_NEW}) standing order!")
        return self.call({
            "op": "resident_step",
            "binder_text": binder_text,
            "prompt_text": prompt_text,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "max_new": max_new,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "capture_raw_output": capture_raw_output,
            "loop_breaker_mode": loop_breaker_mode,
        })

    def close(self) -> None:
        try:
            self.call({"op": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

"""High-level interactive KVLink Playground (`KVPlayground`) for notebooks & demos.

Designed for 5-cell interactive Jupyter / Colab notebooks where users hit Shift+Enter to:
  1. `mount(...)`  — compile independent KV bricks behind an immutable T0 anchor (Law #10)
  2. `edit(...)`   — patch a single mid-bus brick in place (0 ms re-prefill on other bricks!)
  3. `yoink(...)`  — yank a mid-bus brick out of VRAM to CPU RAM ("Oh, it's gone!")
  4. `reload(...)` — DMA-reload the brick back from CPU RAM (0 prefill tokens!)
  5. `reorder(...)` / `ugly_twin_check(...)` — reorder bricks & compare RoPE vs No-RoPE KL
  6. `probe(...)`  — dump a crisp summary of the live KV bus + what the LLM actually knows!
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional, Sequence

from kvlink.backends.hf_transformers import TransformersKVAdapter


def _kl_divergence_from_logits(logits_p: Any, logits_q: Any) -> float:
    """Compute KL(softmax(p) || softmax(q)) in nats on `[1, vocab]` float32 logits."""
    import torch

    log_p = torch.log_softmax(logits_p.float(), dim=-1)
    log_q = torch.log_softmax(logits_q.float(), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    val = float(kl.mean().item())
    if not math.isfinite(val):
        return float("inf")
    return max(0.0, val)


class KVPlayground:
    """Ergonomic notebook-friendly facade over `TransformersKVAdapter`."""

    def __init__(
        self,
        adapter: TransformersKVAdapter,
        *,
        t0_anchor_text: str = "",
        system_prompt: str = (
            "You are a precise code inspector reading mounted workspace KV bricks. "
            "Answer strictly from the mounted files in memory. If a file or constant is NOT "
            "present in memory, explicitly say NOT MOUNTED."
        ),
    ) -> None:
        self.adapter = adapter
        self.system_prompt = system_prompt
        self.t0_anchor_text = t0_anchor_text
        self._handles: dict[str, str] = {}  # logical_id -> current engine brick_id
        self._order: list[str] = []  # ordered logical IDs currently mounted in VRAM
        self._ram_warm: set[str] = set()  # logical IDs currently offloaded to Host CPU RAM
        self._texts: dict[str, str] = {}
        self.history: list[dict[str, Any]] = []

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        arch_id: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
        t0_anchor_text: str = "",
        system_prompt: Optional[str] = None,
    ) -> "KVPlayground":
        adapter = TransformersKVAdapter(
            model_name_or_path=model_name_or_path,
            arch_id=arch_id,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        adapter.ensure_loaded()
        kwargs: dict[str, Any] = {"t0_anchor_text": t0_anchor_text}
        if system_prompt is not None:
            kwargs["system_prompt"] = system_prompt
        return cls(adapter, **kwargs)

    @property
    def active_engine_ids(self) -> list[str]:
        return [self._handles[lid] for lid in self._order if lid in self._handles]

    def _primer_for(self, logical_id: str) -> Optional[str]:
        if logical_id == "t0":
            return None
        return self.t0_anchor_text or None

    def set_anchor(self, t0_text: str) -> dict[str, Any]:
        """Compile and pin the immutable Slot-0 `T0` repo anchor (Engine Law #10)."""
        self.t0_anchor_text = t0_text
        info = self.adapter.extract_brick(
            "t0",
            t0_text,
            system_prompt=self.system_prompt,
            primer_text=None,
        )
        self._handles["t0"] = info["helios_brick_id"]
        self._texts["t0"] = t0_text
        self._ram_warm.discard("t0")
        if "t0" not in self._order:
            self._order.insert(0, "t0")
        return info

    def mount(self, logical_id: str, body_text: str, *, position: Optional[int] = None) -> dict[str, Any]:
        """Compile one independent KV brick and place it on the live VRAM bus."""
        info = self.adapter.extract_brick(
            logical_id,
            body_text,
            system_prompt=self.system_prompt,
            primer_text=self._primer_for(logical_id),
        )
        self._handles[logical_id] = info["helios_brick_id"]
        self._texts[logical_id] = body_text
        self._ram_warm.discard(logical_id)
        if logical_id in self._order:
            self._order.remove(logical_id)
        if position is None:
            self._order.append(logical_id)
        else:
            self._order.insert(max(0, int(position)), logical_id)
        mount_info = self.adapter.mount_bus(self.active_engine_ids)
        rec = {
            "action": "mount",
            "brick": logical_id,
            "extract_ms": info["extract_ms"],
            "tokens": info["tokens"],
            "compose_ms": mount_info["compose_ms"],
            "total_tokens": mount_info["total_tokens"],
            "rotated_bricks": mount_info["rotated_bricks"],
        }
        self.history.append(rec)
        return {**info, "mount": mount_info}

    def edit(self, logical_id: str, new_body_text: str) -> dict[str, Any]:
        """Mid-bus edit: re-encode ONLY `logical_id`, leaving all other bricks 0 ms untouched!"""
        if logical_id == "t0":
            raise ValueError("Engine Law #10: keep Slot-0 T0 anchor immutable across mid-bus edits!")
        untouched_tokens = sum(
            self.adapter._bricks[self._handles[lid]].n_tokens
            for lid in self._order
            if lid != logical_id and lid in self._handles and self._handles[lid] in self.adapter._bricks
        )
        info = self.adapter.patch_brick(
            logical_id,
            new_body_text,
            system_prompt=self.system_prompt,
            primer_text=self._primer_for(logical_id),
        )
        self._handles[logical_id] = info["helios_brick_id"]
        self._texts[logical_id] = new_body_text
        self._ram_warm.discard(logical_id)
        if logical_id not in self._order:
            self._order.append(logical_id)
        mount_info = self.adapter.mount_bus(self.active_engine_ids)
        rec = {
            "action": "edit",
            "brick": logical_id,
            "patch_extract_ms": info["extract_ms"],
            "patched_tokens": info["tokens"],
            "untouched_tokens_reused": untouched_tokens,
            "compose_ms": mount_info["compose_ms"],
            "total_tokens": mount_info["total_tokens"],
        }
        self.history.append(rec)
        return {**info, "untouched_tokens_reused": untouched_tokens, "mount": mount_info}

    def yoink(self, logical_id: str, *, keep_in_ram: bool = True) -> dict[str, Any]:
        """Yoink a brick straight out of the middle of the live KV cache!

        When `keep_in_ram=True` (default), offloads its KV tensors to Host CPU RAM so it can
        be DMA-reloaded later in milliseconds with 0 prefill. When `False`, destroys it.
        """
        if logical_id not in self._handles:
            raise KeyError(f"Unknown brick {logical_id!r}")
        hid = self._handles[logical_id]
        if logical_id in self._order:
            self._order.remove(logical_id)
        if keep_in_ram:
            tier_res = self.adapter.offload_bricks([hid], target="ram")
            self._ram_warm.add(logical_id)
            mode = "ram_offload"
        else:
            tier_res = self.adapter.evict_brick(logical_id)
            self._handles.pop(logical_id, None)
            self._ram_warm.discard(logical_id)
            mode = "hard_evict"
        mount_info = self.adapter.mount_bus(self.active_engine_ids) if self._order else {"compose_ms": 0.0, "total_tokens": 0}
        rec = {
            "action": "yoink",
            "brick": logical_id,
            "mode": mode,
            "compose_ms": mount_info.get("compose_ms", 0.0),
            "total_tokens": mount_info.get("total_tokens", 0),
        }
        self.history.append(rec)
        return {"ok": True, "brick": logical_id, "mode": mode, "tier_res": tier_res, "mount": mount_info}

    def reload(self, logical_id: str, *, position: Optional[int] = None) -> dict[str, Any]:
        """DMA-reload a yoinked brick from Host CPU RAM back into the live KV bus (0 prefill!)."""
        if logical_id not in self._handles:
            raise KeyError(f"Brick {logical_id!r} was hard-evicted or never mounted")
        hid = self._handles[logical_id]
        rel = self.adapter.reload_bricks([hid])
        self._ram_warm.discard(logical_id)
        if logical_id in self._order:
            self._order.remove(logical_id)
        if position is None:
            self._order.append(logical_id)
        else:
            self._order.insert(max(0, int(position)), logical_id)
        mount_info = self.adapter.mount_bus(self.active_engine_ids)
        rec = {
            "action": "reload",
            "brick": logical_id,
            "reload_ms": rel["elapsed_ms"],
            "compose_ms": mount_info["compose_ms"],
            "total_tokens": mount_info["total_tokens"],
            "prefill_tokens_recomputed": 0,
        }
        self.history.append(rec)
        return {
            **rel,
            "reload_ms": rel["elapsed_ms"],
            "prefill_tokens_recomputed": 0,
            "mount": mount_info,
        }

    def reorder(self, new_order: Sequence[str]) -> dict[str, Any]:
        """Reorder mounted bricks on the live KV bus without re-encoding a single token."""
        missing = [lid for lid in new_order if lid not in self._handles or lid in self._ram_warm]
        if missing:
            raise KeyError(f"Cannot reorder bricks not active in VRAM: {missing}")
        self._order = list(new_order)
        mount_info = self.adapter.mount_bus(self.active_engine_ids)
        rec = {
            "action": "reorder",
            "order": list(self._order),
            "compose_ms": mount_info["compose_ms"],
            "total_tokens": mount_info["total_tokens"],
            "rotated_bricks": mount_info["rotated_bricks"],
        }
        self.history.append(rec)
        return mount_info

    def bus_table(self) -> str:
        """Render a compact ASCII table showing live VRAM slots + RAM-Warm offloaded bricks."""
        ac = self.adapter.arch_capabilities
        lines = [
            f"KV BUS [{ac.arch_id} | pos={ac.positional_strategy.value} | k_rot={ac.needs_key_rotation} | state={ac.state_strategy.value}]",
            "  Slot | Brick          | Tier     | Tokens | OrigPos -> MountedRange | DeltaPos",
            "  -----+----------------+----------+--------+-------------------------+---------",
        ]
        cursor = 0
        for idx, lid in enumerate(self._order):
            hid = self._handles[lid]
            p = self.adapter._bricks[hid]
            delta = cursor - p.orig_pos_offset
            lines.append(
                f"  #{idx:<3d} | {lid:<14s} | VRAM     | {p.n_tokens:>6d} | "
                f"{p.orig_pos_offset:>7d} -> [{cursor:>5d},{cursor + p.n_tokens:>5d}) | {delta:+d}"
            )
            cursor += p.n_tokens
        for lid in sorted(self._ram_warm):
            hid = self._handles.get(lid, "")
            p = self.adapter._bricks.get(hid)
            toks = p.n_tokens if p else 0
            lines.append(
                f"  RAM  | {lid:<14s} | RAM_WARM | {toks:>6d} | (0 VRAM attention cost — instant reload)"
            )
        return "\n".join(lines)

    def probe(
        self,
        question: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        apply_positional_relocation: bool = True,
        label: str = "",
        print_dump: bool = True,
    ) -> dict[str, Any]:
        """Ask the LLM what it currently knows from the live KV bus and print a crisp dump."""
        live_table = (
            "\n\n[LIVE MEMORY TABLE]\n"
            f"MOUNTED_IN_VRAM: {', '.join(self._order) if self._order else '(none)'}\n"
            f"OFFLOADED_IN_RAM_NOT_MOUNTED: {', '.join(sorted(self._ram_warm)) if self._ram_warm else '(none)'}\n"
            f"\nQuestion: {question}"
        )
        # Use native chat-template assistant suffix when available (clean EOS stop on Instruct models),
        # or plain `\nAnswer:` on base models without a chat template.
        chat_frame = self.adapter._chat_frame_parts("")
        tail_prompt = f"{live_table}{chat_frame[1]}" if chat_frame is not None else f"{live_table}\nAnswer:"
        res = self.adapter.generate_text(
            tail_prompt,
            brick_ids=self.active_engine_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            apply_positional_relocation=apply_positional_relocation,
        )
        header = f"=== {label} ===" if label else "=== LIVE KV PROBE ==="
        if print_dump:
            print(header)
            print(self.bus_table())
            print(
                f"Telemetry: linked={res.get('linked_tokens', 0)}t | tail={res.get('tail_tokens', 0)}t | "
                f"compose={res.get('compose_ms', 0):.2f} ms | TTFT={res.get('ttft_ms', 0):.2f} ms | "
                f"gen={res.get('completion_tokens', 0)}t ({res.get('decode_tps', 0):.1f} tok/s)"
            )
            print("--- LLM KNOWLEDGE DUMP ---")
            print(res["text"].strip() or "(empty)")
            print()
        return {**res, "label": label, "mounted_order": list(self._order), "ram_warm": sorted(self._ram_warm)}

    def ugly_twin_check(self, probe_tail: str = "\nQuestion: Summarize all mounted values.\nAnswer:") -> dict[str, Any]:
        """Compare Gold (relocated KV) vs Ugly Twin (relocation disabled) logits & KL divergence."""
        t0 = time.perf_counter()
        good = self.adapter.get_tail_logits(
            probe_tail,
            brick_ids=self.active_engine_ids,
            apply_positional_relocation=True,
        )
        ugly = self.adapter.get_tail_logits(
            probe_tail,
            brick_ids=self.active_engine_ids,
            apply_positional_relocation=False,
        )
        kl = _kl_divergence_from_logits(good["logits"], ugly["logits"])
        max_diff = float((good["logits"] - ugly["logits"]).abs().max().item())
        ac = self.adapter.arch_capabilities
        return {
            "arch_id": ac.arch_id,
            "positional_strategy": ac.positional_strategy.value,
            "needs_key_rotation": ac.needs_key_rotation,
            "kl_good_vs_unshifted_nats": round(kl, 6),
            "max_logit_abs_diff": round(max_diff, 6),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

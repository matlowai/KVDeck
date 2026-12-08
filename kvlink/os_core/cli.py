"""Lightweight Pi-style terminal REPL for `kvlink.os_core` (`python3 -m kvlink.os_core`)."""
from __future__ import annotations

import argparse
from pathlib import Path

from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter

from .runtime import KVOSRuntime


def main() -> None:
    ap = argparse.ArgumentParser(description="KV-OS Core — Pi-inspired KV-Block-Native Coding Agent")
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--adapter", choices=["helios", "transformers", "openai"], default="helios")
    ap.add_argument("--backend", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default=None, help="HF model ID when --adapter transformers")
    ap.add_argument("--arch", default="auto", help="KVArchAdapter ID when --adapter transformers")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-tokens", type=int, default=65536)
    args = ap.parse_args()

    if args.adapter == "transformers":
        from kvlink.backends.hf_transformers import create_transformers_adapter

        adapter = create_transformers_adapter(
            args.model or args.backend,
            arch_id=args.arch,
            device=args.device,
            dtype=args.dtype,
        )
    elif args.adapter == "openai":
        adapter = OpenAIFallbackAdapter(base_url=args.backend)
    else:
        adapter = HeliosAdapter(base_url=args.backend)

    os_rt = KVOSRuntime(Path(args.workspace), adapter)
    print(
        f"KV-OS Core ready (workspace={os_rt.workspace_root}, adapter={adapter.name}, "
        f"head={os_rt.session_tree.head_id}). Commands: /mount /yoink /reload-brick /bus /tree /fork /switch /compact /reload /quit",
        flush=True,
    )
    while True:
        try:
            line = input("kv-os> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/"):
            res = os_rt.handle_slash_command(line)
            print(res.get("output") or res.get("error") or res)
            continue
        for ev in os_rt.run_turn(line, max_tokens=args.max_tokens):
            if ev.get("type") == "content":
                print(ev.get("delta", ""), end="", flush=True)
        print()


if __name__ == "__main__":
    main()

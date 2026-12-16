"""Lightweight Pi-style terminal REPL for `kvlink.os_core` (`python3 -m kvlink.os_core`)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.llama_adapter import LlamaCppAdapter

from .runtime import KVOSRuntime


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="KV-OS Core v2 — Pi-inspired KV-Block-Native Coding Agent")
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--adapter", choices=["helios", "llama_cpp", "transformers", "pytorch", "openai"], default="helios")
    ap.add_argument("--backend", default="http://127.0.0.1:8010")
    ap.add_argument("--model", default=None, help="HF model ID when --adapter transformers")
    ap.add_argument("--arch", default="auto", help="KVArchAdapter ID when --adapter transformers")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HF loaders")
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--watch-mode", choices=["off", "advisory", "enforce"], default="off")
    ap.add_argument("--vram-budget", type=int, default=None, help="Auto-compact VRAM token budget")
    ap.add_argument("--rules-dir", default=None, help="Directory of hot-reloaded .md rule packs")
    ap.add_argument("--agent-loop", action="store_true", help="Enable bounded multi-round AgentLoop tool execution")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.adapter in ("transformers", "pytorch"):
        from kvlink.backends.hf_transformers import create_transformers_adapter

        model_ref = args.model or args.backend
        if not args.model and str(model_ref).startswith(("http://", "https://")):
            raise ValueError(f"--adapter {args.adapter} requires --model <hf_model_id_or_local_path>")
        adapter = create_transformers_adapter(
            model_ref,
            arch_id=args.arch,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
    elif args.adapter == "llama_cpp":
        adapter = LlamaCppAdapter(base_url=args.backend)
    elif args.adapter == "openai":
        adapter = OpenAIFallbackAdapter(base_url=args.backend)
    else:
        adapter = HeliosAdapter(base_url=args.backend)

    os_rt = KVOSRuntime(
        Path(args.workspace),
        adapter,
        watch_mode=args.watch_mode,
        vram_token_budget=args.vram_budget,
        rules_dir=args.rules_dir,
    )
    try:
        print(
            f"KV-OS Core v2 ready (workspace={os_rt.workspace_root}, adapter={adapter.name}, "
            f"compose={os_rt.compose_mode}, watch={os_rt.watcher.mode}, head={os_rt.session_tree.head_id}).\n"
            "Commands: /mount /ast-mount /yoink /reload-brick /bus /tree /fork /switch "
            "/bookmark /diff-branch /gc /compact /compact-auto /watch /reload /quit",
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
            stream = (
                os_rt.run_agent_loop(line, max_tokens=args.max_tokens)
                if args.agent_loop
                else os_rt.run_turn(line, max_tokens=args.max_tokens)
            )
            for ev in stream:
                if ev.get("type") == "content":
                    print(ev.get("delta", ""), end="", flush=True)
                elif ev.get("type") == "watch_veto":
                    print(f"\n[WATCH VETO] {ev.get('tool')}: {ev.get('reasons')}", flush=True)
            print()
    finally:
        os_rt.close()


if __name__ == "__main__":
    main()

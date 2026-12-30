"""Minimalist Pi-class Unix / Headless / RPC terminal CLI for `kvlink.os_core` (`kvdeck`)."""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, TextIO

from kvlink import whose_code
from kvlink.shown_name import plain_text, shown_name
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    small_model_line,
    HOW_NAMES_ARE_READ,
    SERVICE_WORDS,
    CloudAdapter,
    HeliosAdapter,
    HybridOracleAdapter,
    OpenAIFallbackAdapter,
    body_of,
    create_adapter_from_spec,
    outside_service,
    split_model_spec,
)
from kvlink.studio.cloud_models import (
    ADDRESS_VARIABLES,
    CLAUDE,
    CLAUDE_DEFAULT_MODEL,
    GEMINI,
    KEY_VARIABLES,
    NAMES,
    OFFICIAL_ADDRESSES,
    OPENAI,
    is_official,
    shown_address,
    usual_address,
)
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.talk_place import TalkPlace
from kvlink.typed_text import as_typed

from . import studio_agent
from .backend_discovery import (
    DiscoveredBackend,
    backend_down_message,
    backend_error_message,
    classify_url_network_scope,
    compute_effective_max_tokens,
    discover_backend,
    is_loopback_or_private_lan,
    fitting,
    model_at_home,
    probe_backend,
    query_max_model_len,
    discover_sidecar,
)
from .boot_canary import run_boot_canary
from .runtime import KVOSRuntime
from .tools import FileNotLoaded, WorkspaceKVTools, WorkspaceSecurityError

_MAX_INLINE_ATTACH_CHARS = 32_768


_OPENAIS_OWN = re.compile(r"(?:ft:)?(?:gpt-\d|chatgpt|codex|o\d+(?![\w.]))", re.I)


class _NotNamed(str):
    """What KVDeck takes when the person names none: an address, or the language of a server."""


class _Typed(int):
    """An output allowance that the person typed."""


def _typed_number(text: str) -> _Typed:
    try:
        return _Typed(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a whole number is needed, not {text!r}") from None


_NO_BACKEND = _NotNamed("http://127.0.0.1:8010")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="KVDeck: a coding agent in the terminal that keeps the files of your project loaded",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Subcommands:\n"
            "  kvdeck chat     chat with the agent here, or one question with -p\n"
            "  kvdeck mcp      KVDeck's tools for Claude Code, Codex and other agents (MCP)\n"
            "  kvdeck pi       start the coding agent Pi with KVDeck behind it\n"
            "  kvdeck canary   a check of a few seconds whether the model server answers as it should\n"
            "  kvdeck pack     add-ons: list, enable, disable, doctor\n\n"
            "'kvdeck <subcommand> --help' shows the options of each. The page in the browser starts with 'kvlink-studio'."
        ),
    )
    ap.add_argument("--workspace", default=".")
    ap.add_argument(
        "--adapter",
        choices=["helios", "llama_cpp", "transformers", "pytorch", "openai", "anthropic", "gemini"],
        default=_NotNamed("helios"),
        help="How the server is spoken to. Without it KVDeck asks the server",
    )
    ap.add_argument("--tier", choices=["auto", "text_api", "kv_native", "hybrid"], default="auto")
    ap.add_argument("--backend", default=_NO_BACKEND, help=(
        "Address of the server. Without it KVDeck looks for one on this computer, at the usual ports, 8010 first, or for a model of "
        "OpenAI, Claude or Gemini the address in OPENAI_BASE_URL, ANTHROPIC_BASE_URL or GOOGLE_GEMINI_BASE_URL, or else the official one"
    ))
    ap.add_argument("--sidecar", default=None, help="Optional address of a second model server for loop-rescue & /check")
    ap.add_argument("--model", default=None, help=(
        f"Name of the model. A name alone never leads away from the server on this computer; a service in front "
        f"(e.g. anthropic/{CLAUDE_DEFAULT_MODEL}), --adapter or --backend does. During a talk: {HOW_NAMES_ARE_READ}"
    ))
    ap.add_argument("--arch", default="auto", help="KVArchAdapter ID when --adapter transformers")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HF loaders")
    ap.add_argument("--max-tokens", type=_typed_number, default=DEFAULT_THINKING_MAX_TOKENS)
    ap.add_argument("--watch-mode", choices=["off", "advisory", "enforce"], default="off")
    ap.add_argument("--vram-budget", type=int, default=None, help="Auto-compact VRAM token budget")
    ap.add_argument("--rules-dir", default=None, help="Directory of hot-reloaded .md rule packs")
    ap.add_argument("--soul", default="strict_systems_engineer", help="Initial .kvcore Soul preset")
    ap.add_argument("--core", default=None, help="Path to a .kvcore checkpoint or workspace bundle")
    ap.add_argument("--oracle-model", default=None, help=(
        f"Model for /ask, e.g. anthropic/{CLAUDE_DEFAULT_MODEL}. A name alone is asked at --oracle-backend"
    ))
    ap.add_argument("--oracle-backend", default=_NotNamed(OFFICIAL_ADDRESSES[OPENAI]), help=(
        "Address for /ask (default: the one in OPENAI_BASE_URL, or else and with --oracle-api-key %(default)s, or the usual one of Claude or Gemini for their models)"
    ))
    ap.add_argument("--oracle-api-key", default="", help="Cloud oracle API key (or env OPENAI_API_KEY)")
    ap.add_argument("--expose-kv-tools", action="store_true", help="Expose low-level KV tools in model foreground")
    ap.add_argument(
        "--agent-loop",
        dest="agent_loop",
        action="store_true",
        default=True,
        help="Enable multi-round AgentLoop tool execution (ON by default)",
    )
    ap.add_argument(
        "--no-agent-loop",
        dest="agent_loop",
        action="store_false",
        help="Disable multi-round AgentLoop and run single-turn completion",
    )
    # Pi-ergonomic Unix / headless / RPC flags
    ap.add_argument(
        "-p",
        "--print",
        dest="print_mode",
        action="store_true",
        help="Non-interactive one-shot print mode (also reads piped stdin when not a TTY)",
    )
    ap.add_argument(
        "--mode",
        choices=["text", "json", "rpc"],
        default="text",
        help="Output/protocol mode: human-readable text, NDJSON event stream, or async JSONL RPC",
    )
    ap.add_argument(
        "-c",
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Go on with the last conversation of this workspace. Without it a new one begins",
    )
    ap.add_argument("--session", default=None, help="Explicit SessionTree JSONL path")
    ap.add_argument("--no-session", action="store_true", help="Run with ephemeral in-memory session (do not write JSONL)")
    ap.add_argument("--tools", default=None, help="Only these tools, with commas between them: read (also lists and searches), write, edit, bash. No other one runs")
    ap.add_argument("--exclude-tools", default=None, help="All tools but these, e.g. bash,write,edit for a look that changes nothing")
    ap.add_argument("--no-tools", action="store_true", help="No tool at all: nothing is read, written or run")
    ap.add_argument(
        "--no-context-files",
        action="store_true",
        help="Disable upward AGENTS.md / CLAUDE.md discovery",
    )
    ap.add_argument("--offline", action="store_true", help="Never ask a model outside of this computer and its network")
    ap.add_argument("--show-think", action="store_true", help="Expand <think> blocks by default in interactive TUI")
    ap.add_argument("--no-tui", action="store_true", help="Disable ANSI TUI chrome in interactive mode")
    ap.add_argument(
        "prompt_args",
        nargs="*",
        help="Optional @file workspace attachments and prompt message text",
    )
    return ap


def parse_csv_list(raw: Optional[str]) -> Optional[list[str]]:
    if raw is None:
        return None
    items = [tok.strip() for tok in str(raw).split(",") if tok.strip()]
    return items


def resolve_session_path(
    workspace: str | Path,
    *,
    session: Optional[str | Path] = None,
    continue_session: bool = False,
    no_session: bool = False,
    place: Optional[TalkPlace] = None,
) -> Optional[Path]:
    """Resolve the session JSONL path honoring `--no-session`, `--session`, and `-c`/`--continue`."""
    if no_session:
        return None
    place = place or TalkPlace(workspace)
    if session:
        return place.named(Path(session))
    if continue_session and (talk := place.newest()):
        return place.go_on(talk)
    return place.folder / "session.jsonl"


def _file_and_words(typed: str, is_file: Callable[[str], bool]) -> tuple[str, str]:
    """`a.py Which port?`, all in one argument, as the file and the words after it. A file with blanks in its name is meant first."""
    ends = [len(typed), *reversed([m.start() for m in re.finditer(r"\s", typed)])]
    first = typed.split(maxsplit=1)[0]
    end = next((n for n in ends if is_file(typed[:n])), len(first) if "." in first or "/" in first else len(typed))
    return typed[:end], typed[end:].strip()


def parse_positional_prompt_args(prompt_args: Sequence[str], is_file: Callable[[str], bool] = lambda name: True) -> tuple[list[str], str]:
    """Split positional CLI arguments into `(at_file_refs, message_text)`.

    Files in front of the question are only attached. One inside a sentence (`Explain @a.py to me`) keeps its name there."""
    file_refs: list[str] = []
    msg_parts: list[str] = []
    for tok in prompt_args:
        s = str(tok)
        if s.startswith("@") and len(s) > 1:
            name, words = _file_and_words(s[1:], is_file)
            file_refs.append(name)
            if msg_parts:
                msg_parts.append(f'"{name}"' if " " in name else name)
            if words:
                msg_parts.append(words)
        else:
            msg_parts.append(s)
    return file_refs, " ".join(msg_parts).strip()


def prepare_prompt_with_attachments(
    os_rt: KVOSRuntime,
    file_refs: Sequence[str],
    message: str,
    *,
    piped_stdin: str = "",
) -> str:
    """Safely mount `@file` workspace attachments and compose the final turn prompt."""
    sections: list[str] = []
    kept: list[str] = []  # in the conversation a file stands by name: it may change or be hidden, and `read` has it as it is then
    for ref in file_refs:
        rel_str, full = os_rt.tools.resolve_safe_path(ref, person=True)
        try:
            read_res = os_rt.tools.read(rel_str, mount_to_kv=True, person=True)
            where, rest = "lines, mounted in KV", "full file mounted in KV"
        except FileNotLoaded as exc:
            print(exc, file=sys.stderr)
            read_res = os_rt.tools.read(rel_str, mount_to_kv=False, person=True)
            where, rest = "lines, not loaded", "they are not loaded"
        raw_text = os_rt.tools.text_of(rel_str, full)
        kept.append(f"[Attached file: {shown_name(rel_str)}]")
        if len(raw_text) <= _MAX_INLINE_ATTACH_CHARS:
            sections.append(f"# ATTACHED FILE: {shown_name(rel_str)} ({read_res['total_lines']} lines)\n{raw_text}")
        else:
            head = raw_text[: _MAX_INLINE_ATTACH_CHARS // 2]
            tail = raw_text[-(_MAX_INLINE_ATTACH_CHARS // 2) :]
            omitted = len(raw_text) - len(head) - len(tail)
            sections.append(
                f"# ATTACHED FILE: {shown_name(rel_str)} ({read_res['total_lines']} {where})\n"
                f"{head}\n... [{omitted} chars omitted; {rest}] ...\n{tail}"
            )

    clean_msg = as_typed(message)
    clean_stdin = str(piped_stdin or "").strip()
    if clean_msg:
        sections.append(clean_msg)
    if clean_stdin:
        sections.append(clean_stdin)
    prompt = "\n\n".join(sections).strip()
    if kept:
        os_rt.conversation.kept_as[prompt] = "\n\n".join([*kept, *filter(None, (clean_msg, clean_stdin))])
    return prompt


def _window_of(adapter: Any) -> int:
    """How many tokens the model takes, as its server says it. A cloud service is not asked."""
    url = str(getattr(adapter, "base_url", "") or "")
    known = getattr(adapter, "_max_model_len", None)
    if not known and url and not isinstance(adapter, CloudAdapter) and not is_official(OPENAI, url):
        known = query_max_model_len(url, model=getattr(adapter, "default_model", None))
    return int(known or 131_072)


def _its_name(model: Optional[str], disc: DiscoveredBackend) -> str:
    """The server's own name for the model that a person has typed a part of."""
    typed = str(model or "").strip()
    fits = fitting(disc.models, typed)
    return fits[0] if len(fits) == 1 else typed


def _server_here(model: Optional[str], workspace: Any) -> DiscoveredBackend:
    """The server when no address is named: the one that was chosen last in this project, else the first at the usual ports. If it does
    not have the model that is named, the one on this computer that has it."""
    if str(os.environ.get("KVDECK_BACKEND_URL") or "").strip().lower() not in ("", "auto"):
        return discover_backend("auto", timeout_s=1.2)  # an address that the person has named
    from kvlink.studio import servers

    def at(address: str, name: str) -> DiscoveredBackend:
        disc = probe_backend(address, timeout_s=1.2, source="auto_probe")
        return dataclasses.replace(disc, default_model=name, max_model_len=disc.model_max_lens.get(name, disc.max_model_len))

    typed = str(model or "").strip()
    kept, said = servers.remembered(Path(workspace))
    disc = at(kept["address"], kept["model"]) if kept else discover_backend("auto", timeout_s=1.2)
    if typed and not typed.isdigit() and disc.reachable and disc.models and not fitting(disc.models, typed):
        known = servers.Known()
        known.look()
        have = [r for r in servers.find(known.rows()[0], typed) if r["state"] == servers.RUNS and not r.get("missing") and servers.here(r["backend_url"])]
        if len(have) == 1:
            return at(have[0]["backend_url"], have[0]["model_id"])
    elif said and not typed:
        print(said, file=sys.stderr)
    return disc


def _types(options: Sequence[str], stdin: Any, stdout: Any) -> bool:
    """Whether the chat would open its window now, with a person in front of it: not with `-p`, a question among the words, or JSON."""
    try:
        chat = build_arg_parser().parse_known_args(list(options))[0]
    except SystemExit:  # it has said what is wrong
        return False
    if chat.print_mode or chat.mode != "text" or chat.prompt_args:
        return False
    from .load_in_chat import person_types

    return person_types(stdin, stdout)


def _read_from_person(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return "n"


def _others_only(model: str, adapter: Any) -> str:
    """For a person who has named a model that the server at home does not have. It would answer all the same, as another one."""
    body = body_of(adapter)
    at = str(getattr(body, "base_url", "") or "")
    if not at or isinstance(body, CloudAdapter) or not is_loopback_or_private_lan(at):
        return ""
    service, name = split_model_spec(str(model))
    there = model_at_home(at, name if service else model)
    if there.name or not there.names or model_at_home(at, model).name:  # `openai/NAME` may be its own name for it
        return ""
    return (f"The model server at {at} does not have {name if service else model}. It has: {', '.join(there.names)}. Nothing was asked. "
            "Leave --model out to ask that one, or name the address of the other with --backend.")


def _takes_only_text(url: str) -> Optional[DiscoveredBackend]:
    """The server there, if it lists its models and cannot store files, such as llama.cpp, vLLM or SGLang. Else None: also when nobody answers."""
    disc = discover_backend(url, timeout_s=1.2)
    return disc if disc.reachable and not disc.has_kvb and disc.details.get("models_status") == 200 else None


def _build_adapters_from_args(args: argparse.Namespace) -> tuple[Any, Optional[Any]]:
    # Support provider/model specs directly via `--model anthropic/...` when adapter left default
    model_str = str(args.model or "").strip()
    word = model_str.split("/", 1)[0].strip().lower() if "/" in model_str else ""
    named_address = None if isinstance(args.backend, _NotNamed) else args.backend
    if str(named_address).strip().lower() == "auto" and (args.adapter in (CLAUDE, GEMINI) or args.adapter == "helios" and word in SERVICE_WORDS):
        service, disc = _service_or_home(_typed_service(args.adapter, model_str), model_str, args.workspace)
        named_address, args.address_found, args.say_where = None if service else disc.url, disc.source != "env", bool(service)
        if not service:
            model_str = _asked_at_home(model_str, args.adapter, disc) or disc.default_model or ""

    def cloud_model(service: str) -> str:
        """The name to ask for: without the service's own word, but another word in front belongs to the name."""
        typed, name = split_model_spec(model_str) if model_str else ("", "")
        return name if typed == service else model_str

    if isinstance(args.backend, _NotNamed) and isinstance(args.adapter, _NotNamed) and word not in SERVICE_WORDS:
        if (disc := discover_backend("auto", timeout_s=1.2)).reachable:  # where `kvdeck chat` looks. If nobody is there yet: our server at its usual place
            args.backend, args.address_found = disc.url, disc.source != "env"

    if args.adapter in ("transformers", "pytorch"):
        from kvlink.backends.hf_transformers import create_transformers_adapter

        model_ref = args.model or args.backend
        if not args.model and str(model_ref).startswith(("http://", "https://")):
            raise ValueError(f"--adapter {args.adapter} requires --model <hf_model_id_or_local_path>")
        adapter: Any = create_transformers_adapter(
            model_ref,
            arch_id=args.arch,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
    elif args.adapter == "anthropic":
        adapter = create_adapter_from_spec(f"{CLAUDE}/{cloud_model(CLAUDE)}", base_url=named_address)
    elif args.adapter == "gemini":
        adapter = create_adapter_from_spec(f"{GEMINI}/{cloud_model(GEMINI)}", base_url=named_address)
    elif word in SERVICE_WORDS and args.adapter == "helios":
        adapter = create_adapter_from_spec(model_str, base_url=named_address)
    elif args.adapter == "llama_cpp":
        adapter = LlamaCppAdapter(base_url=args.backend)
    elif str(args.backend or "").strip().lower() == "auto":
        disc = _server_here(model_str, args.workspace)
        if disc.reachable and disc.has_kvb and args.tier != "text_api":
            adapter = HeliosAdapter(base_url=disc.url)
        else:
            adapter = OpenAIFallbackAdapter(
                base_url=disc.url,
                default_model=_its_name(args.model, disc) or disc.default_model or "qwen4-thinking",
                max_model_len=disc.max_model_len,
            )
    elif isinstance(args.adapter, _NotNamed) and args.tier != "text_api" and (disc := _takes_only_text(args.backend)):
        adapter = OpenAIFallbackAdapter(
            base_url=disc.url,
            default_model=args.model or disc.default_model or "qwen4-thinking",
            max_model_len=disc.max_model_len,
        )
    elif args.adapter == "openai" or args.tier == "text_api":
        adapter = OpenAIFallbackAdapter(
            base_url=args.backend,
            default_model=args.model or "qwen4-thinking",
        )
    else:
        adapter = HeliosAdapter(base_url=args.backend)

    if type(adapter) is OpenAIFallbackAdapter:
        adapter.address_found = getattr(args, "address_found", False) or named_address in (None, "auto") and not word
    if isinstance(adapter, CloudAdapter) and isinstance(args.max_tokens, _Typed):
        adapter.chosen_allowance = int(args.max_tokens)

    oracle_adapter: Optional[Any] = None
    if said := getattr(adapter, "preset_said", ""):
        print(f"{said} Another one: --model SERVICE/NAME", file=sys.stderr)
    if args.oracle_model:
        typed = str(args.oracle_model).strip()
        low, (service, name) = typed.lower(), split_model_spec(typed)
        named = None if isinstance(args.oracle_backend, _NotNamed) else args.oracle_backend
        elsewhere = None if named == OFFICIAL_ADDRESSES[OPENAI] else named
        # A key that is typed here does not belong to an address that another program's variable names.
        openai_at = named or (OFFICIAL_ADDRESSES[OPENAI] if args.oracle_api_key else None)
        if "claude" in low or service == CLAUDE:
            oracle_adapter = create_adapter_from_spec(
                f"{CLAUDE}/{typed.split('/', 1)[-1] if name else ''}", base_url=elsewhere, api_key=args.oracle_api_key or None)
        elif "gemini" in low or (service == GEMINI and not elsewhere):
            oracle_adapter = create_adapter_from_spec(
                f"{GEMINI}/{typed.split('/', 1)[-1] if name else ''}", base_url=elsewhere, api_key=args.oracle_api_key or None)
        elif service and not elsewhere:  # OpenAI by its word, or a server on this computer
            oracle_adapter = create_adapter_from_spec(typed, base_url=openai_at if service == OPENAI else None, api_key=args.oracle_api_key)
        else:  # a name alone: the oracle is OpenAI's unless --oracle-backend says otherwise
            oracle_adapter = create_adapter_from_spec(f"openai/{args.oracle_model}", base_url=openai_at, api_key=args.oracle_api_key)
        if said := getattr(oracle_adapter, "preset_said", ""):
            print(f"For /ask: {said} Another one: --oracle-model SERVICE/NAME", file=sys.stderr)
        if args.tier in ("auto", "hybrid") and args.adapter not in ("openai", "anthropic", "gemini"):
            adapter = HybridOracleAdapter(adapter, oracle_adapter)
    return adapter, oracle_adapter


def format_compact_diff_summary(
    tool: str,
    arguments: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    color: bool = False,
    show_diff: bool = False,
) -> str:
    """Format a compact summary (including `+add -del` line diffs for `edit`/`write`, optional ANSI color preview)."""
    if color or show_diff:
        from .tui import format_ansi_diff_preview

        return format_ansi_diff_preview(tool, arguments, result, color=color)

    tname = str(tool or "")
    ok = bool(result.get("ok", True))
    if result.get("vetoed"):
        return f"[vetoed] {tname}: {result.get('reasons')}"
    if result.get("aborted"):
        return f"[aborted] {tname}"
    if not ok:
        err_detail = result.get("error") or whose_code.shown(result)
        return f"[error] {tname}: {err_detail}"

    if tname == "edit":
        path = str(result.get("path") or arguments.get("path") or "")
        if result.get("note"):
            return f"[done] edit {path}: {result['note']}"
        old_lines = str(arguments.get("old_text") or "").splitlines()
        new_lines = str(arguments.get("new_text") or "").splitlines()
        return f"[done] edit {path} (+{len(new_lines)} -{len(old_lines)} lines)"
    if tname == "write":
        path = str(result.get("path") or arguments.get("path") or "")
        n_lines = len(str(arguments.get("content") or "").splitlines())
        n_bytes = int(result.get("bytes") or 0)
        return f"[done] write {path} (+{n_lines} lines, {n_bytes}B)"
    if tname == "read":
        path = str(result.get("path") or arguments.get("path") or "")
        return f"[done] read {path} ({result.get('total_lines', 0)} lines)"
    if tname in ("bash", "run_command"):
        return f"[done] {tname} {whose_code.shown(result)}"
    if tname == "mcp_discover":
        return f"[done] mcp_discover matched={result.get('matched', 0)} ({result.get('latency_ms', 0)}ms)"
    if tname == "mcp_call":
        qual = str(result.get("qualified_name") or f"{arguments.get('server', '')}.{arguments.get('tool', '')}")
        return f"[done] mcp_call {qual} ({result.get('latency_ms', 0)}ms)"
    if tname == "undo_last_answer":
        return f"[done] {tname}: {result.get('summary')}"
    return f"[done] {tname}"


def _render_text_event(
    ev: Mapping[str, Any],
    out: TextIO,
    *,
    last_tool_args: dict[str, Mapping[str, Any]],
) -> None:
    et = ev.get("type")
    if et == "content":
        out.write(str(ev.get("delta") or ""))
        out.flush()
    elif et == "tool_call":
        tname = str(ev.get("tool") or "")
        targs = ev.get("arguments") or {}
        last_tool_args[tname] = targs if isinstance(targs, Mapping) else {}
        preview = ""
        if tname in ("bash", "run_command"):
            preview = f": {plain_text(targs.get('command') or '')[:80]}"
        elif isinstance(targs, Mapping) and targs.get("path"):
            preview = f": {shown_name(targs['path'])}"
        out.write(f"\n[tool] {tname}{preview}\n")
        out.flush()
    elif et == "tool_output":
        delta = str(ev.get("delta") or "")
        if delta:
            out.write(delta)
            out.flush()
    elif et == "tool_result":
        tname = str(ev.get("tool") or "")
        res = ev.get("result") or {}
        summary = format_compact_diff_summary(
            tname,
            last_tool_args.get(tname, {}),
            res if isinstance(res, Mapping) else {},
        )
        out.write(f"\n{summary}\n")
        out.flush()
    elif et == "steer_applied":
        out.write(f"\n[steer] {ev.get('message', '')}\n")
        out.flush()
    elif et in ("card_full", "repeated", "last_step", "left_running", "what_happened") or et == "w0_commit" and ev.get("text"):
        out.write(f"\n{ev.get('short') or ev.get('text', '')}\n")
        out.flush()
    elif et == "follow_up_started":
        out.write(f"\n[follow-up] {ev.get('message', '')}\n")
        out.flush()
    elif et == "aborted":
        out.write(f"\n[aborted] round={ev.get('round')}\n")
        out.flush()
    elif et == "error":
        out.write(f"\n{ev.get('error')}\n")
        out.flush()
    elif et == "watch_veto":
        out.write(f"\n[WATCH VETO] {ev.get('tool')}: {ev.get('reasons')}\n")
        out.flush()
    elif et == "context_wrap_triggered":
        out.write(f"\n[75% WRAP] core_sha={ev.get('wrap', {}).get('core_sha256', '')[:12]}\n")
        out.flush()


def run_one_shot(
    os_rt: KVOSRuntime,
    prompt: str,
    *,
    mode: str = "text",
    agent_loop: bool = True,
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    """Execute one prompt non-interactively in `text` or `json` (NDJSON) mode.

    In `text` mode standard output gets the answer and nothing else, so that a script can use it: what the model says before a tool call,
    the calls, their output and any trouble go to standard error. In front of a person the answer comes word by word, in a pipe when it is whole."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    live = bool(getattr(out, "isatty", lambda: False)())
    ok = True  # whether the model has come to an answer
    so_far = ""  # of this round: only its end says whether it is the answer
    os_rt.reset_abort()
    stream = (
        os_rt.run_agent_loop(prompt, max_tokens=max_tokens)
        if agent_loop
        else os_rt.run_turn(prompt, max_tokens=max_tokens)
    )
    last_tool_args: dict[str, Mapping[str, Any]] = {}
    saw_content = False
    try:
        for ev in stream:
            ok = ok and (ev.get("type") != "loop_done" or ev.get("ok") is not False)
            if mode == "json":
                out.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
                out.flush()
            else:
                kind = ev.get("type")
                if kind == "content":
                    saw_content = True
                    if live:
                        _render_text_event(ev, out, last_tool_args=last_tool_args)
                    else:
                        so_far += str(ev.get("delta") or "")
                    continue
                if kind in ("round_start", "tool_call", "follow_up_started") and so_far:
                    err.write(so_far)
                    so_far = ""
                _render_text_event({**ev, "short": ""}, err, last_tool_args=last_tool_args)
    except KeyboardInterrupt:
        if line := os_rt.tools.left_running():
            told = {"type": "left_running", "text": line}
            out.write(json.dumps(told, ensure_ascii=False) + "\n") if mode == "json" else _render_text_event(told, err, last_tool_args=last_tool_args)
            out.flush()
        raise
    except (OSError, RuntimeError) as exc:
        message = backend_error_message(str(getattr(os_rt.adapter, "base_url", "") or ""), exc)
        if message is None:
            raise
        if mode == "json":
            out.write(json.dumps({"type": "error", "error": message}, ensure_ascii=False) + "\n")
        else:
            err.write(so_far + ("\n" if saw_content else "") + message + "\n")
            err.flush()
        out.flush()
        return 2
    if mode == "text" and saw_content:
        (out if ok or live else err).write("\n" if live else as_typed(so_far) + "\n")
        out.flush()
    return 0 if ok else 1


def run_rpc_loop(
    os_rt: KVOSRuntime,
    stdin_stream: Optional[TextIO] = None,
    stdout_stream: Optional[TextIO] = None,
    *,
    agent_loop: bool = True,
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
) -> int:
    """Async JSONL stdin/stdout RPC server running active prompt turns in a worker thread."""
    in_s = stdin_stream if stdin_stream is not None else sys.stdin
    out_s = stdout_stream if stdout_stream is not None else sys.stdout
    emit_lock = threading.Lock()
    worker_lock = threading.Lock()
    active_worker: dict[str, Optional[threading.Thread]] = {"thread": None}

    def emit(record: Mapping[str, Any]) -> None:
        line = json.dumps(dict(record), ensure_ascii=False, default=str) + "\n"
        with emit_lock:
            out_s.write(line)
            out_s.flush()

    def respond(
        cmd_type: str,
        *,
        req_id: Optional[str] = None,
        success: bool = True,
        data: Any = None,
        error: Optional[str] = None,
    ) -> None:
        rec: dict[str, Any] = {
            "type": "response",
            "command": cmd_type,
            "success": bool(success),
        }
        if req_id is not None:
            rec["id"] = req_id
        if success and data is not None:
            rec["data"] = data
        if not success and error is not None:
            rec["error"] = str(error)
        emit(rec)

    def _is_streaming() -> bool:
        with worker_lock:
            th = active_worker["thread"]
            return bool(th is not None and th.is_alive())

    def _start_turn(prompt_text: str, *, req_max_tokens: int) -> None:
        os_rt.reset_abort()

        def _worker() -> None:
            aborted = False
            err_msg: Optional[str] = None
            try:
                stream = (
                    os_rt.run_agent_loop(prompt_text, max_tokens=req_max_tokens)
                    if agent_loop
                    else os_rt.run_turn(prompt_text, max_tokens=req_max_tokens)
                )
                for ev in stream:
                    if ev.get("type") == "aborted":
                        aborted = True
                    emit(ev)
            except Exception as exc:
                err_msg = str(exc)
                emit({"type": "error", "error": err_msg})
            finally:
                with worker_lock:
                    active_worker["thread"] = None
                emit({
                    "type": "agent_settled",
                    "aborted": aborted or os_rt.is_aborted(),
                    "error": err_msg,
                })

        def _busy_worker() -> None:
            with os_rt.repairs.working():
                _worker()

        th = threading.Thread(target=_busy_worker, name="kvdeck-rpc-turn", daemon=True)
        with worker_lock:
            active_worker["thread"] = th
        th.start()

    def _lines() -> Iterator[str]:
        while raw_line := in_s.readline():
            with os_rt.repairs.working():  # until the next line is asked for
                yield raw_line

    for raw_line in _lines():
        line = raw_line.rstrip("\r\n").strip()
        if not line:
            continue
        try:
            cmd_obj = json.loads(line)
        except json.JSONDecodeError as exc:
            respond("parse", success=False, error=f"Failed to parse JSON command: {exc}")
            continue
        if not isinstance(cmd_obj, Mapping):
            respond("parse", success=False, error="RPC command must be a JSON object")
            continue

        req_id = str(cmd_obj["id"]) if cmd_obj.get("id") is not None else None
        ctype = str(cmd_obj.get("type") or "").strip().lower()

        if ctype == "prompt":
            msg = str(cmd_obj.get("message") or "").strip()
            if not msg:
                respond("prompt", req_id=req_id, success=False, error="prompt requires non-empty 'message'")
                continue
            if _is_streaming():
                behavior = str(cmd_obj.get("streamingBehavior") or "").strip().lower()
                if behavior == "steer":
                    res = os_rt.steer(msg)
                    respond("prompt", req_id=req_id, success=True, data={"disposition": "steered", **res})
                elif behavior in ("followup", "follow_up"):
                    res = os_rt.follow_up(msg)
                    respond("prompt", req_id=req_id, success=True, data={"disposition": "queued_follow_up", **res})
                else:
                    respond(
                        "prompt",
                        req_id=req_id,
                        success=False,
                        error="A turn is already active; send 'steer', 'follow_up', or 'abort'",
                    )
                continue
            req_mt = int(cmd_obj.get("max_tokens") or max_tokens)
            _start_turn(msg, req_max_tokens=req_mt)
            respond("prompt", req_id=req_id, success=True, data={"disposition": "started"})

        elif ctype == "steer":
            msg = str(cmd_obj.get("message") or "").strip()
            res = os_rt.steer(msg)
            respond("steer", req_id=req_id, success=bool(res.get("ok")), data=res, error=res.get("error"))

        elif ctype == "follow_up":
            msg = str(cmd_obj.get("message") or "").strip()
            res = os_rt.follow_up(msg)
            respond("follow_up", req_id=req_id, success=bool(res.get("ok")), data=res, error=res.get("error"))

        elif ctype == "abort":
            res = os_rt.abort()
            respond("abort", req_id=req_id, success=True, data=res)

        elif ctype == "new_session":
            if _is_streaming():
                respond("new_session", req_id=req_id, success=False, error="Cannot start new_session while streaming; abort first")
                continue
            res = os_rt.new_session(cmd_obj.get("session_path"))
            respond("new_session", req_id=req_id, success=True, data=res)

        elif ctype == "swap_soul":
            soul = str(cmd_obj.get("soul") or "").strip()
            if not soul:
                respond("swap_soul", req_id=req_id, success=False, error="swap_soul requires 'soul'")
                continue
            try:
                res = os_rt.swap_soul(soul)
                respond("swap_soul", req_id=req_id, success=True, data=res)
            except Exception as exc:
                respond("swap_soul", req_id=req_id, success=False, error=str(exc))

        elif ctype == "switch_model":
            spec = str(cmd_obj.get("model") or cmd_obj.get("spec") or "").strip()
            if not spec:
                respond("switch_model", req_id=req_id, success=False, error="switch_model requires 'model' or 'spec'")
                continue
            try:
                res = os_rt.choose_model(
                    spec,
                    base_url=cmd_obj.get("base_url"),
                    api_key=cmd_obj.get("api_key"),
                )
                respond("switch_model", req_id=req_id, success=True, data=res)
            except Exception as exc:
                respond("switch_model", req_id=req_id, success=False, error=str(exc))

        elif ctype in ("status", "get_state"):
            st = os_rt.status_summary()
            st["is_streaming"] = _is_streaming()
            respond(ctype, req_id=req_id, success=True, data=st)

        elif ctype == "slash":
            slash_cmd = str(cmd_obj.get("command") or "").strip()
            if not slash_cmd.startswith("/"):
                slash_cmd = f"/{slash_cmd}" if slash_cmd else ""
            words = slash_cmd.lower().lstrip("/ \t").split()
            if words[:1] == ["settings"] and (len(words) > 2 or words[1:] == ["anew"]):  # a program speaks here
                respond("slash", req_id=req_id, success=False, error="Only the person turns these settings, on the Settings page or in `kvdeck chat`.")
                continue
            if words[:1] == ["forget"]:  # it cannot be taken back
                respond("slash", req_id=req_id, success=False, error="Only the person makes KVDeck forget a file, in KVDeck Studio or in `kvdeck chat`.")
                continue
            if words[:1] == ["notes"]:  # they may rest on files that are hidden from programs
                respond("slash", req_id=req_id, success=False, error="Only the person sees all notes, in KVDeck Studio or in `kvdeck chat`.")
                continue
            os_rt.program_speaks = True
            res = os_rt.handle_slash_command(slash_cmd)
            respond("slash", req_id=req_id, success=bool(res.get("ok")), data=res, error=res.get("error"))

        else:
            respond(ctype or "unknown", req_id=req_id, success=False, error=f"Unknown RPC command: {ctype!r}")

    # Orderly shutdown: wait for any active worker thread to settle cleanly
    with worker_lock:
        th = active_worker["thread"]
    if th is not None and th.is_alive():
        th.join(timeout=10.0)
    return 0


def _probe_loopback_json(url: str, path: str, *, timeout_s: float = 0.8) -> Optional[dict[str, Any]]:
    parsed = urllib.parse.urlparse(url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=max(0.1, float(timeout_s)))
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if 200 <= resp.status < 300 and raw:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                return obj
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return None


def _why_not(canary: Optional[Mapping[str, Any]], url: str, *, auto: bool) -> str:
    """What the person can do when the check at the start failed, a line for each reason."""
    failed = list((canary or {}).get("failed_checks") or [])
    lines = []
    if "backend_url_policy" in failed:
        lines.append(f"{url} is neither on this computer nor in your own network, and KVDeck sends it your files. If you want that, add --allow-remote.")
    elif "backend_reachability" in failed:
        lines.append(backend_down_message(url, auto=auto))
    said = {"backend_url_policy", "backend_reachability"}
    lines += [str(c.get("detail")) for c in (canary or {}).get("checks") or [] if c.get("name") in failed and c.get("name") not in said]
    return "".join(f"{line}\n" for line in lines)


def _default_pi_extension_path() -> Path:
    """`pi_extension/` in a checkout, `kvlink/_pi_extension/` in an installed package."""
    here = Path(__file__).resolve()
    checkout = here.parents[2] / "pi_extension"
    return checkout if (checkout / "index.ts").is_file() else here.parents[1] / "_pi_extension"


def _find_pi_binary(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit
    found = shutil.which("pi")
    if found:
        return found
    local_pi = Path.home() / ".local" / "bin" / "pi"
    if local_pi.is_file():
        return str(local_pi)
    return None


def run_canary_cli(
    argv: Sequence[str],
    *,
    stdout: Optional[TextIO] = None,
) -> int:
    """Run Sensor #1 — 3-Second Anti-Sandbagging Boot Canary (`kvdeck canary`)."""
    out_s = stdout if stdout is not None else sys.stdout
    ap = argparse.ArgumentParser(
        prog="kvdeck canary",
        description="Sensor #1 — 3-Second Anti-Sandbagging Boot Canary",
    )
    ap.add_argument("--backend", "--backend-url", dest="backend", default="auto")
    ap.add_argument("--sidecar", "--sidecar-url", dest="sidecar", default=None)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_THINKING_MAX_TOKENS)
    ap.add_argument("--allow-remote", action="store_true", help="Permit non-loopback/non-private backend URLs")
    ap.add_argument("--allow-offline", action="store_true", help="Treat unreachable backend as WARN instead of FAIL")
    ap.add_argument("--timeout", type=float, default=3.0, help="Canary timeout budget in seconds (<= 3.0)")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON BootCanaryReport")
    args = ap.parse_args(list(argv))

    report = run_boot_canary(
        args.backend,
        sidecar_url=args.sidecar,
        max_tokens=args.max_tokens,
        allow_remote_url=bool(args.allow_remote),
        require_reachable=not bool(args.allow_offline),
        timeout_s=float(args.timeout),
    )
    if args.json:
        out_s.write(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        out_s.write(report.format_cli() + "\n")
    out_s.flush()
    return 0 if report.ok else 2


def run_pi_launcher(
    argv: Sequence[str],
    *,
    stdout: Optional[TextIO] = None,
) -> int:
    """1-command `kvdeck pi` launcher: auto-discover backend, ensure loopback `kvdeckd`, run canary, attach `pi`."""
    out_s = stdout if stdout is not None else sys.stdout
    ap = argparse.ArgumentParser(
        prog="kvdeck pi",
        description="1-Command KVDeck + pi Launcher (auto-discovers backend, spawns loopback kvdeckd, runs Boot Canary)",
        allow_abbrev=False,
    )
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--backend", "--backend-url", dest="backend", default="auto")
    ap.add_argument("--sidecar", "--sidecar-url", dest="sidecar", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18740)
    ap.add_argument("--model", default=None)
    ap.add_argument("--soul", default="strict_systems_engineer")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_THINKING_MAX_TOKENS)
    ap.add_argument("--pi-bin", default=None, help="Explicit path to pi binary")
    ap.add_argument("--extension", default=None, help="Explicit path to pi_extension directory")
    ap.add_argument("--no-canary", action="store_true", help="Skip Sensor #1 boot canary")
    ap.add_argument("--allow-remote", action="store_true", help="Allow remote backend URL in canary")
    ap.add_argument("--allow-offline", action="store_true", help="Allow dry-run/launch even if upstream backend is offline")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved launch plan & canary report without spawning pi")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary on --dry-run")
    args, extra_pi_args = ap.parse_known_args(list(argv))

    if str(args.host).strip() not in ("127.0.0.1", "localhost", "::1"):
        out_s.write(f"ERROR: kvdeckd must bind strictly to loopback, got {args.host!r}\n")
        out_s.flush()
        return 2

    ws = Path(args.workspace).resolve()
    ext_path = Path(args.extension).resolve() if args.extension else _default_pi_extension_path()
    pi_bin = _find_pi_binary(args.pi_bin) or "pi"
    daemon_url = f"http://{args.host}:{int(args.port)}"

    disc = discover_backend(args.backend, timeout_s=1.2)
    sc_disc = discover_sidecar(args.sidecar, probe_defaults=False, timeout_s=0.6) if args.sidecar else None
    eff_sidecar = sc_disc.url if sc_disc is not None else (args.sidecar or os.environ.get("KVDECK_SIDECAR_URL") or None)

    daemon_running = _probe_loopback_json(daemon_url, "/health", timeout_s=0.5) is not None
    spawned_proc: Optional[subprocess.Popen[Any]] = None

    daemon_cmd = [
        sys.executable,
        "-P",  # no modules from the folder we stand in
        "-m",
        "kvlink.os_core.kvdeckd",
        "--workspace",
        str(ws),
        "--host",
        str(args.host),
        "--port",
        str(int(args.port)),
        "--backend",
        disc.url if disc.reachable else str(args.backend),
        "--soul",
        str(args.soul),
    ]
    if args.model:
        daemon_cmd.extend(["--model", str(args.model)])
    elif disc.default_model:
        daemon_cmd.extend(["--model", disc.default_model])
    if eff_sidecar:
        daemon_cmd.extend(["--sidecar", str(eff_sidecar)])

    pi_cmd = [pi_bin, "-e", str(ext_path), *extra_pi_args]

    try:
        canary_dict: Optional[dict[str, Any]] = None
        canary_ok = True

        if not args.dry_run and not daemon_running:
            spawn_env = dict(os.environ)
            home = str(Path(__file__).resolve().parents[2])  # found also when it is not installed
            spawn_env["PYTHONPATH"] = os.pathsep.join([home, *filter(None, [spawn_env.get("PYTHONPATH")])])
            spawn_env.setdefault("OMP_NUM_THREADS", "8")
            spawn_env.setdefault("OPENBLAS_NUM_THREADS", "8")
            spawn_env.setdefault("MKL_NUM_THREADS", "8")
            spawned_proc = subprocess.Popen(
                daemon_cmd,
                env=spawn_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if _probe_loopback_json(daemon_url, "/health", timeout_s=0.35) is not None:
                    daemon_running = True
                    break
                if spawned_proc.poll() is not None:
                    break
                time.sleep(0.1)

        if not args.no_canary:
            if daemon_running and not args.dry_run:
                live_c = _probe_loopback_json(daemon_url, "/v1/kvdeck/canary", timeout_s=3.5)
                if live_c is not None:
                    canary_dict = live_c
                    canary_ok = bool(live_c.get("ok")) or (
                        bool(args.allow_offline)
                        and live_c.get("failed_checks") == ["backend_reachability"]
                    )
            if canary_dict is None:
                rep = run_boot_canary(
                    disc.url,
                    sidecar_url=eff_sidecar,
                    max_tokens=args.max_tokens,
                    allow_remote_url=bool(args.allow_remote),
                    require_reachable=not bool(args.allow_offline),
                    discovered_backend=disc,
                )
                canary_dict = rep.to_dict()
                canary_ok = rep.ok

        plan = {
            "ok": canary_ok,
            "mode": "pi",
            "dry_run": bool(args.dry_run),
            "workspace": str(ws),
            "daemon_url": daemon_url,
            "daemon_running": daemon_running,
            "will_spawn_daemon": not daemon_running,
            "daemon_cmd": daemon_cmd,
            "pi_cmd": pi_cmd,
            "extension_path": str(ext_path),
            "backend": disc.to_dict(),
            "sidecar_url": eff_sidecar,
            "max_tokens": int(args.max_tokens),
            "canary": canary_dict,
        }

        if args.dry_run:
            if args.json:
                out_s.write(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
            else:
                badge = (canary_dict or {}).get("badge") or "[CANARY SKIPPED]"
                out_s.write(
                    f"{badge}\n"
                    f"KVDeck pi launch plan (dry-run):\n"
                    f"  workspace : {ws}\n"
                    f"  backend   : {disc.url} ({disc.kind}, tier={disc.tier}, reachable={disc.reachable})\n"
                    f"  sidecar   : {eff_sidecar or '(none)'}\n"
                    f"  kvdeckd   : {daemon_url} (running={daemon_running})\n"
                    f"  pi cmd    : {' '.join(pi_cmd)}\n"
                )
            out_s.flush()
            return 0 if canary_ok else 2

        if not canary_ok:
            badge = (canary_dict or {}).get("badge") or "[CANARY FAIL]"
            why = _why_not(canary_dict, disc.url, auto=str(args.backend).strip().lower() == "auto")
            out_s.write(f"{badge}\n{why}Pi was not started.\n")
            out_s.flush()
            return 2

        if not daemon_running:
            out_s.write(f"ERROR: Failed to start loopback kvdeckd at {daemon_url}\n")
            out_s.flush()
            return 2

        nothing: Any = lambda *_: {}  # noqa: E731
        for line in (*WorkspaceKVTools(ws, on_mount_file=nothing, on_patch_file=nothing).damage(), *TalkPlace(ws).at_start()):  # nobody sees what the daemon prints
            print(line, file=sys.stderr)
        pi_env = dict(os.environ)
        pi_env["KVDECKD_URL"] = daemon_url
        if eff_sidecar:
            pi_env["KVDECK_SIDECAR_URL"] = str(eff_sidecar)
        completed = subprocess.run(pi_cmd, cwd=str(ws), env=pi_env, check=False)
        return int(completed.returncode)
    finally:
        if spawned_proc is not None and spawned_proc.poll() is None:
            try:
                spawned_proc.terminate()
                spawned_proc.wait(timeout=3.0)
            except Exception:
                try:
                    spawned_proc.kill()
                except Exception:
                    pass


def _typed_service(adapter: str, model: Optional[str]) -> str:
    """The outside service whose word a person has typed, in front of the model or as the adapter."""
    return adapter if adapter in (CLAUDE, GEMINI) else outside_service(model or "") if adapter == "helios" else ""


def _service_or_home(service: str, model: Optional[str], workspace: Any) -> tuple[str, DiscoveredBackend]:
    """The service and its address, or no service and the server at home.

    `anthropic/` and `gemini/` name a service, and nothing is searched. `openai/` in front of a name often means only "a server that
    speaks OpenAI's language", and an adapter alone names only a language: a server on this computer keeps these questions, also if its
    list does not have the model, for some servers take any name. If none is found, a private name must not lead out because a server
    happens to be off: only one of OpenAI's own names does, or an address in OPENAI_BASE_URL."""
    typed, of_openai = str(model or "").strip(), service == OPENAI
    if str(os.environ.get("KVDECK_BACKEND_URL") or "").strip().lower() not in ("", "auto"):
        return "", discover_backend("auto", timeout_s=1.2)  # an address that the person has named
    if service and not of_openai and typed and split_model_spec(typed)[0] == service:
        return service, _service_as_backend(service)
    disc = _server_here(typed, workspace)
    name = typed.partition("/")[2].strip() if of_openai else typed
    if service and not disc.reachable:
        if not name or of_openai and (_OPENAIS_OWN.match(name) or os.environ.get(ADDRESS_VARIABLES[OPENAI])):
            return service, _service_as_backend(service)
    if of_openai and not (disc.reachable and _listed(typed, disc)):
        where = f"The server at {disc.url} on this computer is asked; its list of models does not have {name}." if disc.reachable else "Nothing goes to OpenAI."
        print(f'{where} To ask OpenAI: kvdeck --model {typed}, without "chat" and without --backend.', file=sys.stderr)
    return "", disc


def _listed(model: str, disc: DiscoveredBackend) -> str:
    """The name under which a server has `openai/NAME`: the full one or NAME. Ollama leaves out `:latest`."""
    return next((name for name in (model, model.partition("/")[2].strip()) if name in disc.models or f"{name}:latest" in disc.models), "")


def _asked_at_home(model: str, adapter: str, disc: DiscoveredBackend) -> str:
    """`openai/openai/NAME` for a server that has the model under its full name: one word is taken off on the way."""
    full = adapter == "helios" and model.lower().startswith("openai/") and _listed(model, disc) == model
    return f"{OPENAI}/{model}" if full else model


def _preset_in_plan(service: str) -> str:
    """For `--dry-run`, which asks nobody: the model as the kept list has it, or how it will be found."""
    from kvlink.studio.cloud_lists import kept_first

    return kept_first(service, usual_address(service), os.environ.get(KEY_VARIABLES[service], "")) or f"the newest in the list of {NAMES[service]}, asked at the start"


def _service_as_backend(service: str) -> DiscoveredBackend:
    """For the plan of `--dry-run`. Nobody is asked."""
    at = shown_address(usual_address(service))
    return DiscoveredBackend(url=at, kind=service, tier="text_api", reachable=False, network_scope=classify_url_network_scope(at)[0], source="service", error="not asked")


def run_chat_launcher(
    argv: Sequence[str],
    *,
    adapter: Optional[Any] = None,
    oracle_adapter: Optional[Any] = None,
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    """1-command `kvdeck chat` launcher with universal `--backend auto` discovery and Boot Canary."""
    out_s = stdout if stdout is not None else sys.stdout
    ap = argparse.ArgumentParser(
        prog="kvdeck chat",
        description="1-Command KVDeck Interactive/One-Shot Chat Launcher with --backend auto",
        allow_abbrev=False,
    )
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--backend", "--backend-url", dest="backend", default="auto")
    ap.add_argument("--tier", choices=["auto", "text_api", "kv_native", "hybrid"], default="auto")
    ap.add_argument("--sidecar", "--sidecar-url", dest="sidecar", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--soul", default="strict_systems_engineer")
    ap.add_argument("--max-tokens", type=_typed_number, default=DEFAULT_THINKING_MAX_TOKENS)
    ap.add_argument("--no-canary", action="store_true")
    ap.add_argument(
        "--canary",
        action="store_true",
        help="Run Sensor #1 boot canary even on fast non-interactive -p/--print one-shots",
    )
    ap.add_argument("--allow-remote", action="store_true")
    ap.add_argument("--allow-offline", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    args, remainder = ap.parse_known_args(list(argv))

    more = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    more.add_argument("--adapter", default="helios")
    spoken = more.parse_known_args(remainder)[0].adapter
    named = str(args.backend or "").strip().lower() not in ("", "auto")
    service, disc = ("", discover_backend(args.backend, timeout_s=1.2)) if named else _service_or_home(_typed_service(spoken, args.model), args.model, args.workspace)
    typed_model = str(args.model or "")
    if args.model and not service:
        args.model = _asked_at_home(_its_name(args.model, disc), spoken, disc)
        word, _, name = args.model.partition("/")
        asked = name if spoken == "helios" and word.lower() == OPENAI else ""
    else:
        asked = ""
    eff_sidecar = args.sidecar or os.environ.get("KVDECK_SIDECAR_URL") or None
    is_print_one_shot = any(tok in ("-p", "--print") for tok in remainder)
    # The canary looks at a server on this computer.
    should_run_canary = not service and (not args.no_canary) and (bool(args.canary) or not is_print_one_shot)
    canary_dict: Optional[dict[str, Any]] = None
    canary_ok = True
    if should_run_canary:
        rep = run_boot_canary(
            disc.url,
            sidecar_url=eff_sidecar,
            max_tokens=args.max_tokens,
            allow_remote_url=bool(args.allow_remote),
            require_reachable=not bool(args.allow_offline),
            discovered_backend=disc,
        )
        canary_dict = rep.to_dict()
        canary_ok = rep.ok

    if args.dry_run:
        payload = {
            "ok": canary_ok,
            "mode": "chat",
            "dry_run": True,
            "workspace": str(Path(args.workspace).resolve()),
            "backend": disc.to_dict(),
            "sidecar_url": eff_sidecar,
            "model": asked or args.model or disc.default_model or (service and _preset_in_plan(service)) or "qwen4-35b-a3b",
            "soul": args.soul,
            "max_tokens": int(args.max_tokens),
            "canary": canary_dict,
        }
        if args.json:
            out_s.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        else:
            badge = (canary_dict or {}).get("badge") or "[CANARY SKIPPED]"
            out_s.write(
                f"{badge}\n"
                f"KVDeck chat launch plan (dry-run): backend={disc.url} ({disc.kind}, tier={disc.tier})\n"
            )
        out_s.flush()
        return 0 if canary_ok else 2

    if not canary_ok:
        if "backend_reachability" in ((canary_dict or {}).get("failed_checks") or []) and _types(remainder, sys.stdin if stdin is None else stdin, out_s):
            from . import load_in_chat

            if load_in_chat.at_the_start(Path(args.workspace).resolve(), named=disc.url if named else "", typed=typed_model, read=_read_from_person, write=lambda s: print(s, end="", flush=True)):
                return run_chat_launcher(argv, adapter=adapter, oracle_adapter=oracle_adapter, stdin=stdin, stdout=stdout)
        badge = str((canary_dict or {}).get("badge") or "")
        why = _why_not(canary_dict, disc.url, auto=str(args.backend).strip().lower() == "auto") or f"{badge}\n".lstrip("\n")  # the badge is in our own words
        out_s.write(f"{why}The chat was not started.\n")
        out_s.flush()
        return 2

    if small := small_model_line(disc.max_model_len):
        print(small, file=sys.stderr if is_print_one_shot or "json" in remainder or "--mode=json" in remainder else out_s)  # there standard output is for the answer

    eff_max_tokens = int(args.max_tokens)
    if disc.max_model_len:
        try:
            eff_max_tokens = compute_effective_max_tokens(
                eff_max_tokens,
                max_model_len=disc.max_model_len,
                strict_floor=False,
            )
        except Exception:
            pass
    eff_tier = args.tier if args.tier != "auto" else ("kv_native" if (disc.reachable and disc.has_kvb) else "text_api")
    forwarded: list[str] = ["--workspace", str(args.workspace), "--soul", str(args.soul)]
    if not service:
        forwarded += ["--backend", disc.url]
    if not service or args.tier != "auto":
        forwarded += ["--tier", eff_tier]
    if not service or isinstance(args.max_tokens, _Typed):  # each outside model has a limit of its own
        forwarded += ["--max-tokens", str(eff_max_tokens)]
    if args.model or disc.default_model:
        forwarded.extend(["--model", str(args.model or disc.default_model)])
    if eff_sidecar:
        forwarded.extend(["--sidecar", str(eff_sidecar)])
    forwarded.extend(remainder)
    return _main_legacy(
        forwarded,
        address_found=disc.source in ("auto_probe", "fallback"),
        say_where=bool(service),
        adapter=adapter,
        oracle_adapter=oracle_adapter,
        stdin=stdin,
        stdout=stdout,
    )


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    adapter: Optional[Any] = None,
    oracle_adapter: Optional[Any] = None,
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list:
        head = str(argv_list[0]).strip().lower()
        if head == "mcp":
            from kvlink.studio.mcp_connector import main as run_connector

            return run_connector(argv_list[1:])
        if head == "pi":
            return run_pi_launcher(argv_list[1:], stdout=stdout)
        if head == "chat":
            return run_chat_launcher(
                argv_list[1:],
                adapter=adapter,
                oracle_adapter=oracle_adapter,
                stdin=stdin,
                stdout=stdout,
            )
        if head == "canary":
            return run_canary_cli(argv_list[1:], stdout=stdout)
        if head == "pack":
            from .seam_packs import run_pack_cli

            return run_pack_cli(argv_list[1:])
    return _main_legacy(
        argv_list,
        adapter=adapter,
        oracle_adapter=oracle_adapter,
        stdin=stdin,
        stdout=stdout,
    )


def _main_legacy(
    argv: Optional[Sequence[str]] = None,
    *,
    address_found: bool = False,
    say_where: bool = False,
    adapter: Optional[Any] = None,
    oracle_adapter: Optional[Any] = None,
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    args.address_found = address_found  # `--backend` comes from a search by `kvdeck chat`, not from a person
    in_s = stdin if stdin is not None else sys.stdin
    out_s = stdout if stdout is not None else sys.stdout

    if adapter is None:
        eff_adapter, eff_oracle = _build_adapters_from_args(args)
        if args.model and (said := _others_only(args.model, eff_adapter)):
            print(said, file=sys.stderr)
            return 2
    else:
        eff_adapter = adapter
        eff_oracle = oracle_adapter

    if args.offline and (out := next((u for a in (eff_adapter, eff_oracle) if (u := str(getattr(a, "base_url", "") or "")) and not is_loopback_or_private_lan(u)), "")):
        print(f"--offline: {shown_address(out)} is outside of this computer and its network. Nothing was asked.", file=sys.stderr)
        return 2
    if studio_agent.wanted(args) and (rc := studio_agent.run(args, eff_adapter, in_s, out_s, say_where=say_where or getattr(args, "say_where", False))) is not None:
        return rc

    ws_path = Path(args.workspace).resolve()
    place = TalkPlace(ws_path)
    sess_path = resolve_session_path(
        ws_path,
        place=place,
        session=args.session,
        continue_session=args.continue_session,
        no_session=args.no_session,
    )

    os_rt = KVOSRuntime(
        ws_path,
        eff_adapter,
        session_path=sess_path,
        new_conversation=not (args.continue_session and place.taken or args.session),
        watch_mode=args.watch_mode,
        vram_token_budget=args.vram_budget,
        context_window_tokens=_window_of(eff_adapter),
        rules_dir=args.rules_dir,
        tier=None if args.tier == "auto" else args.tier,
        oracle_adapter=eff_oracle,
        core_path=args.core,
        soul_preset=args.soul,
        expose_kv_tools=args.expose_kv_tools,
        no_session=args.no_session,
        no_context_files=args.no_context_files,
        allowed_tools=parse_csv_list(args.tools),
        excluded_tools=parse_csv_list(args.exclude_tools),
        no_tools=args.no_tools,
        offline=args.offline,
        sidecar_url=args.sidecar,
        talk_place=place,
    )
    os_rt.why_older = lambda: studio_agent.why_the_older(args, eff_adapter, place)
    for line in (*os_rt.tools.damage(), *place.at_start(), *filter(None, [args.continue_session and not args.session and studio_agent.newer_one(args, eff_adapter, place)])):
        print(line, file=sys.stderr)
    try:
        if (args.continue_session and place.taken or args.session) and (line := os_rt.goes_on_from()):
            print(line, file=sys.stderr)
        if args.mode == "rpc":
            return run_rpc_loop(
                os_rt,
                stdin_stream=in_s,
                stdout_stream=out_s,
                agent_loop=args.agent_loop,
                max_tokens=args.max_tokens,
            )

        file_refs, msg_text = parse_positional_prompt_args(args.prompt_args, os_rt.tools.is_there)
        piped_stdin = ""
        is_tty = bool(getattr(in_s, "isatty", lambda: True)())
        if not is_tty and (args.print_mode or args.mode == "json" or file_refs or msg_text):
            try:
                piped_stdin = in_s.read()
            except OSError:
                piped_stdin = ""

        if args.print_mode or args.mode == "json" or file_refs or msg_text or piped_stdin.strip():
            try:
                prompt = prepare_prompt_with_attachments(
                    os_rt,
                    file_refs,
                    msg_text,
                    piped_stdin=piped_stdin,
                )
            except (WorkspaceSecurityError, FileNotFoundError, ValueError) as exc:  # hidden, not there, not a text
                print(exc, file=sys.stderr)
                return 2
            except (OSError, RuntimeError) as exc:
                if (said := backend_error_message(str(getattr(os_rt.adapter, "base_url", "") or ""), exc)) is None:
                    raise
                print(said, file=sys.stderr)
                return 2
            if not prompt:
                return 0
            if where := os_rt.where_text_goes(only_by_variable=not (say_where or getattr(args, "say_where", False))):
                print(where, file=sys.stderr)
            try:
                return run_one_shot(
                    os_rt,
                    prompt,
                    mode=args.mode,
                    agent_loop=args.agent_loop,
                    max_tokens=args.max_tokens,
                    stdout=out_s,
                )
            except KeyboardInterrupt:
                print("Stopped.", file=sys.stderr)
                return 130

        # Interactive lightweight TUI (`kvdeck chat` / interactive REPL)
        from .tui import KVDeckTUI

        tui = KVDeckTUI(
            os_rt,
            stdin=in_s,
            stdout=out_s,
            agent_loop=args.agent_loop,
            max_tokens=args.max_tokens,
            ansi=False if args.no_tui else None,
            show_think=bool(args.show_think),
        )
        return tui.run_repl()
    finally:
        if missing := os_rt.conversation.not_kept():
            print(missing, file=sys.stderr)
        os_rt.close()


if __name__ == "__main__":
    raise SystemExit(main())

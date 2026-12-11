"""Symmetrical Memory Policies (`LegacyLinearPolicy` vs `KVOSPolicy`), Shadow Ledger & Coding Agent Loop.

Architecture grounded in Mythos 5.2's 2026-12-10 review:
- `StudioKernel` remains the single state owner (no duplicate `KVOSRuntime` VRAM).
- Both policies share the EXACT same `CodingToolbox`, model, sampling, guardrails,
  and hard `>= 65,536` (`64k`) output ceiling on thinking models.
- `LegacyLinearPolicy` is a genuine, non-strawman append-only linear history with
  a byte-stable prefix so standard prefix caching works fairly.
- `KVOSPolicy` uses composable Studio KV bricks, `T0` anchor, AST slicing on large
  files (>8k tokens), `W0` working memory, LRU RAM-warm offload/reload on headroom
  pressure, and round-boundary Amend-in-Place mid-turn steering.
- `ShadowLedger` runs a silent `LegacyLinearPolicy` projection alongside `KVOSPolicy`
  (explicitly labeled `"projected, same trajectory"`).
"""
from __future__ import annotations

import inspect
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from kvlink.os_core.ast_mount import ASTSymbolIndex
from kvlink.os_core.coherency_kernel import (
    format_declarative_tool_notice,
    route_hotswap_regime,
)
from kvlink.os_core.rituals_and_semantic_ch3 import semantic_probe_key
from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS
from kvlink.studio.coding_tools import CodingToolbox

VALID_CONTEXT_MODES: tuple[str, ...] = ("kv_os", "legacy")
DEFAULT_CONTEXT_MODE: str = "kv_os"


def validate_context_mode(mode: Optional[str]) -> str:
    val = str(mode or DEFAULT_CONTEXT_MODE).strip().lower()
    if val in ("kvos", "kv-os", "kv_os", "agentic"):
        return "kv_os"
    if val in ("legacy", "turn_based", "linear", "append_only"):
        return "legacy"
    raise ValueError(f"context_mode must be one of {list(VALID_CONTEXT_MODES)} (got {mode!r})")


def estimate_tokens(text: str) -> int:
    s = str(text or "")
    return max(0, (len(s) + 3) // 4)


_QWEN_XML_FN_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.\-]+)\s*>(.*?)</function>", re.DOTALL)
_QWEN_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([A-Za-z0-9_.\-]+)\s*>(.*?)</parameter>", re.DOTALL)


def _parse_qwen_xml_tool_block(snippet: str) -> Optional[dict[str, Any]]:
    """Parse Qwen3.5/Qwen4 `<function=name><parameter=k>v</parameter></function>` syntax."""
    m = _QWEN_XML_FN_RE.search(snippet)
    if not m:
        return None
    fn_name = m.group(1).strip()
    body = m.group(2)
    args: dict[str, Any] = {}
    for pm in _QWEN_XML_PARAM_RE.finditer(body):
        key = pm.group(1).strip()
        raw_val = pm.group(2)
        if raw_val.startswith("\n"):
            raw_val = raw_val[1:]
        if raw_val.endswith("\n"):
            raw_val = raw_val[:-1]
        trimmed = raw_val.strip()
        if trimmed in ("true", "false", "null") or (
            trimmed and (trimmed[0] in "[{\"" or trimmed.lstrip("-").isdigit())
        ):
            try:
                args[key] = json.loads(trimmed)
                continue
            except json.JSONDecodeError:
                pass
        args[key] = raw_val
    return {"name": fn_name, "arguments": args}


def parse_coding_tool_calls(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """String-aware parser for `<tool_call>{...}</tool_call>` AND Qwen4 `<function=...>` tags.

    Never breaks when edited code itself contains the literal string `</tool_call>`
    (e.g. when self-dogfooding KVLink!). Returns `(valid_calls, parse_errors)` so
    malformed calls bounce back to the agent as observations instead of silently ending the turn.
    """
    raw = str(text or "")
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    decoder = json.JSONDecoder()
    open_tag = "<tool_call>"
    alt_open_tag = "[tool_call]"
    close_tag = "</tool_call>"
    alt_close_tag = "[/tool_call]"
    pos = 0

    while True:
        start_xml = raw.find(open_tag, pos)
        start_alt = raw.find(alt_open_tag, pos)
        # Only treat [tool_call] as a tool call when immediately followed by JSON `{` or `<function=`
        while start_alt != -1:
            probe = start_alt + len(alt_open_tag)
            while probe < len(raw) and raw[probe] in " \t\r\n":
                probe += 1
            if probe < len(raw) and (raw[probe] == "{" or raw.startswith("<function=", probe)):
                break
            start_alt = raw.find(alt_open_tag, start_alt + len(alt_open_tag))

        if start_xml == -1 and start_alt == -1:
            break
        if start_xml != -1 and (start_alt == -1 or start_xml <= start_alt):
            start = start_xml
            used_tag = open_tag
        else:
            start = start_alt
            used_tag = alt_open_tag
        body_start = start + len(used_tag)
        # Skip leading whitespace
        while body_start < len(raw) and raw[body_start] in " \t\r\n":
            body_start += 1
        if body_start >= len(raw):
            errors.append("Unclosed <tool_call> tag at end of response.")
            break
        # Support Qwen3.5/Qwen4 native XML <function=...><parameter=...> blocks inside <tool_call>
        if raw.startswith("<function=", body_start):
            fn_end = raw.find("</function>", body_start)
            if fn_end != -1:
                block_end = fn_end + len("</function>")
                parsed_xml = _parse_qwen_xml_tool_block(raw[body_start:block_end])
                next_close = raw.find(close_tag, block_end)
                pos = (next_close + len(close_tag)) if next_close != -1 else block_end
                if parsed_xml is not None:
                    calls.append(parsed_xml)
                    continue
        try:
            obj, end_idx = decoder.raw_decode(raw, body_start)
        except json.JSONDecodeError as exc:
            # Advance past next close tag or tag start so we can still report error cleanly
            next_close = raw.find(close_tag, body_start)
            snippet = raw[body_start : (next_close if next_close != -1 else body_start + 160)].strip()
            errors.append(f"Malformed JSON in <tool_call>: {exc.msg} (near: {snippet[:120]!r})")
            pos = (next_close + len(close_tag)) if next_close != -1 else (body_start + 1)
            continue

        # Advance past matching </tool_call> or [/tool_call] right after JSON value
        tail_pos = end_idx
        while tail_pos < len(raw) and raw[tail_pos] in " \t\r\n":
            tail_pos += 1
        if raw.startswith(close_tag, tail_pos):
            pos = tail_pos + len(close_tag)
        elif raw.startswith(alt_close_tag, tail_pos):
            pos = tail_pos + len(alt_close_tag)
        else:
            pos = end_idx

        if not isinstance(obj, dict) or not str(obj.get("name") or "").strip():
            errors.append("Each <tool_call> JSON object must contain a non-empty 'name' field.")
            continue
        tname = str(obj["name"]).strip()
        targs = obj.get("arguments")
        if targs is None:
            targs = obj.get("args")
        if targs is None:
            targs = {}
        if not isinstance(targs, dict):
            errors.append(f"Tool {tname!r} 'arguments' must be a JSON object.")
            continue
        calls.append({"name": tname, "arguments": targs})

    return calls, errors


def _format_tool_schema_block(specs: Sequence[Mapping[str, Any]], *, mode: str) -> str:
    lines = [
        f"You are an autonomous coding agent running inside KVLink Studio (memory_mode={mode}).",
        "Call tools using exact JSON inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.",
        "You may emit multiple <tool_call> blocks in one turn when independent. Never fabricate file contents or test results.",
    ]
    if mode == "kv_os":
        lines.extend([
            "### KV-OS MEMORY PROTOCOL (IMPORTANT — READ BEFORE CALLING TOOLS)",
            "- Files listed under `VRAM_ACTIVE` in the Live KV-OS Memory Table are ALREADY mounted verbatim in your KV attention prefix. Do NOT re-read full `VRAM_ACTIVE` files with `read_file` or shell `cat`/`grep` unless they were modified or you need exact line numbers via `read_file(path, start_line, end_line)`.",
            "- Files listed under `RAM_WARM` cost 0 attention tokens and reload in milliseconds via `kv.apply_ids(action='reload', ids=[...])` or `read_file(path)`.",
            "- Use `kv_w0_pin` / `kv.update_memory` to pin durable cross-file contracts & invariants into `W0` (and resolve dead hypotheses so W0 stays concise).",
            "- Use `kv_offload(path)` on large cold reference/lore files once you have extracted the facts you need into `W0`.",
            "- Before changing a shared function signature or contract, check unmounted callers with `kv.scout_blindspots` or `mem.search`.",
        ])
    lines.append("### AVAILABLE TOOLS")
    for sp in specs:
        name = str(sp.get("name") or "")
        desc = str(sp.get("description") or "")
        props = (sp.get("parameters") or {}).get("properties") or {}
        req = set((sp.get("parameters") or {}).get("required") or [])
        params = ", ".join(
            f"{k}{'*' if k in req else ''}: {v.get('type', 'any') if isinstance(v, dict) else 'any'}"
            for k, v in props.items()
        )
        lines.append(f"- `{name}({params})`: {desc}")
    return "\n".join(lines)


@dataclass
class ComposedRequest:
    mode: str
    messages: list[dict[str, str]]
    prompt_tokens: int
    brick_ids: list[str] = field(default_factory=list)
    checkpoint_id: Optional[str] = None
    tail_only: bool = False
    compose_mode: str = "naive_last"
    compose_ms: float = 0.0
    extract_ms: float = 0.0
    extract_tokens: int = 0
    tail_tokens: int = 0
    brick_tokens: int = 0
    tail_exceeds_bricks: bool = False
    mounted_files: list[str] = field(default_factory=list)


class LegacyLinearPolicy:
    """Genuine Pi-style append-only linear history with byte-stable prefix (honest control arm)."""

    mode = "legacy"

    def __init__(
        self,
        tool_specs: Sequence[Mapping[str, Any]],
        *,
        n_ctx: int = 196608,
        output_floor: int = MIN_THINKING_MAX_TOKENS,
    ) -> None:
        self.n_ctx = int(n_ctx)
        self.output_floor = int(output_floor)
        self._sys_prompt = _format_tool_schema_block(tool_specs, mode="legacy")
        self.messages: list[dict[str, str]] = [{"role": "system", "content": self._sys_prompt}]
        self.compactions: int = 0
        self.compaction_tokens_burned: int = 0
        self.cumulative_prompt_tokens: int = 0
        self.uncached_delta_tokens: int = 0
        self._last_prefix_hash: str = ""
        self._last_prompt_tokens: int = 0

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        """Seed byte-stable append-only messages from prior turns (verbatim, ignoring paged_out)."""
        self.messages = [{"role": "system", "content": self._sys_prompt}]
        for turn in prior_turns:
            u = str(turn.get("user") or "").strip()
            a = str(turn.get("assistant") or "").strip()
            if u:
                self.messages.append({"role": "user", "content": u})
            if a:
                self.messages.append({"role": "assistant", "content": a})
        self.messages.append({"role": "user", "content": user_prompt})

    def apply_amendment(self, new_request: str, note: str = "") -> str:
        """In Legacy append-only mode, mid-turn steering must append a new corrective user turn."""
        msg = f"[USER UPDATE / REQUIREMENT CHANGE]\n{new_request}"
        if note:
            msg += f"\nNote: {note}"
        self.messages.append({"role": "user", "content": msg})
        return msg

    def record_assistant_reply(self, reply: str) -> None:
        if reply:
            self.messages.append({"role": "assistant", "content": reply})

    def record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        tname = str(call.get("name") or "")
        body = str(result.get("raw_text") or json.dumps(result, ensure_ascii=False))
        self.messages.append({"role": "user", "content": f"[TOOL_RESULT {tname}]\n{body}"})

    def record_parse_errors(self, errors: Sequence[str]) -> None:
        if errors:
            self.messages.append({
                "role": "user",
                "content": "[TOOL_PARSE_ERROR]\n" + "\n".join(f"- {e}" for e in errors) + "\nPlease emit valid JSON inside <tool_call>...</tool_call>.",
            })

    def current_prompt_tokens(self) -> int:
        return sum(estimate_tokens(m.get("content", "")) + 6 for m in self.messages)

    def compose(self) -> ComposedRequest:
        ptok = self.current_prompt_tokens()
        # Honest prefix cache accounting: if previous messages prefix stayed byte-identical, only delta is uncached!
        prev_prefix_str = "\n".join(m["content"] for m in self.messages[:-1])
        cur_hash = str(hash(prev_prefix_str))
        if self._last_prompt_tokens > 0 and ptok >= self._last_prompt_tokens:
            delta_tok = max(0, ptok - self._last_prompt_tokens)
        else:
            delta_tok = ptok
        self.cumulative_prompt_tokens += ptok
        self.uncached_delta_tokens += delta_tok
        self._last_prefix_hash = cur_hash
        self._last_prompt_tokens = ptok
        return ComposedRequest(
            mode="legacy",
            messages=[dict(m) for m in self.messages],
            prompt_tokens=ptok,
            brick_ids=[],
            checkpoint_id=None,
            tail_only=False,
        )

    def relieve(self) -> dict[str, Any]:
        """Legacy overflow relief: lossy summarizing compaction of oldest middle turns (breaks prefix cache!)."""
        if len(self.messages) <= 4:
            return {"action": "none", "compacted_messages": 0}
        sys_msg = self.messages[0]
        keep_tail = self.messages[-3:]
        dropped = self.messages[1:-3]
        dropped_tok = sum(estimate_tokens(m.get("content", "")) for m in dropped)
        summary_lines = [f"- ({m['role']}) {m['content'].splitlines()[0][:140]}" for m in dropped if m.get("content")]
        summary_msg = {
            "role": "user",
            "content": f"[COMPACTED HISTORY · {len(dropped)} messages / ~{dropped_tok}t summarized]\n" + "\n".join(summary_lines[:20]),
        }
        self.messages = [sys_msg, summary_msg] + keep_tail
        self.compactions += 1
        self.compaction_tokens_burned += dropped_tok
        # Compaction invalidates the whole linear prefix cache!
        self._last_prompt_tokens = 0
        return {"action": "compact", "compacted_messages": len(dropped), "dropped_tokens": dropped_tok}


class KVOSPolicy:
    """Composable KV-OS memory policy backed directly by `StudioKernel` (single state owner)."""

    mode = "kv_os"

    def __init__(
        self,
        kernel: Any,
        tool_specs: Sequence[Mapping[str, Any]],
        *,
        n_ctx: int = 196608,
        output_floor: int = MIN_THINKING_MAX_TOKENS,
        slice_threshold_tokens: int = 8000,
    ) -> None:
        self.kernel = kernel
        self.n_ctx = int(n_ctx)
        self.output_floor = int(output_floor)
        self.slice_threshold_tokens = int(slice_threshold_tokens)
        self._sys_prompt = _format_tool_schema_block(tool_specs, mode="kv_os")
        reg = getattr(kernel, "tool_registry", None)
        if reg is not None:
            try:
                dir_info = reg.build_compact_directory()
                dir_txt = str(dir_info.get("directory_text") or "").strip()
                if dir_txt:
                    self._sys_prompt = f"{self._sys_prompt}\n\n{dir_txt}"
            except Exception:
                pass
        self._ast_index = ASTSymbolIndex(kernel.workspace_root)
        self.user_request: str = ""
        self.amendment_notices: list[str] = []
        self.mutation_notices: list[str] = []
        self.mutable_paths: set[str] = set()
        self.round_trace: list[str] = []
        self.mounted_files_lru: list[str] = []
        self.command_t3_outputs: dict[str, str] = {}
        self.offloads: int = 0
        self.extract_tokens_total: int = 0
        self.extract_ms_total: float = 0.0
        self.compose_ms_total: float = 0.0
        self.cumulative_prompt_tokens: int = 0

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        self.user_request = str(user_prompt or "")
        self.amendment_notices = []
        self.mutation_notices = []
        self.round_trace = []
        self.command_t3_outputs = {}
        # Keep only concise non-paged prior turn summaries (W0 carries persistent facts!)
        for turn in list(prior_turns)[-4:]:
            if turn.get("paged_out"):
                continue
            u = str(turn.get("user") or "").strip()[:240]
            a = str(turn.get("assistant") or "").strip()[:240]
            if u or a:
                self.round_trace.append(f"[Prior turn] User: {u} | Assistant: {a}")

    def render_safe_t0_manifest(
        self,
        files: Sequence[str],
        outlines: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Law #15 Addendum (`t0_anchor` hygiene): NEVER bake mutable-file v1 symbols into immutable `t0_anchor`.

        Static files may carry concise symbol outlines; mutable/edited files carry path-only handles so
        the immutable T0 anchor never contradicts a live hot-swapped v2 brick.
        """
        lines: list[str] = ["### WORKSPACE MANIFEST (T0 HYGIENE)"]
        for rel in files:
            p = str(rel or "").strip()
            if not p:
                continue
            if p in self.mutable_paths:
                lines.append(f"- {p} (mutable — read live brick for current signatures)")
            else:
                out = str((outlines or {}).get(p) or "").strip()
                lines.append(f"- {p}: {out}" if out else f"- {p}")
        return "\n".join(lines)

    def choose_hotswap_action(
        self,
        *,
        read_flag: bool,
        gen_tokens: int = 0,
        behavioral_digest_changed: bool = True,
        context_tokens: int = 49152,
        thinking_open: bool = True,
    ) -> dict[str, Any]:
        """Delegate hot-swap policy to the locked Wave 1-D 3-Regime Production Matrix."""
        return route_hotswap_regime(
            read_flag=read_flag,
            gen_tokens=gen_tokens,
            behavioral_digest_changed=behavioral_digest_changed,
            context_tokens=context_tokens,
            thinking_open=thinking_open,
        )

    def apply_amendment(self, new_request: str, note: str = "") -> str:
        """KV-OS Power #2: Amend the active request IN PLACE — superseded wording leaves the prompt!"""
        old_excerpt = self.user_request.strip()[:160]
        self.user_request = str(new_request or "").strip()
        notice = format_declarative_tool_notice(
            path="user_request",
            rev=len(self.amendment_notices) + 2,
            committer="operator",
            new_signature=f"amended in place ({note or 'updated requirement'})",
            preserved_work_note=f"Superseded wording removed (was: {old_excerpt!r}); keep unaffected work.",
        )
        self.amendment_notices = [notice]
        return notice

    def record_assistant_reply(self, reply: str) -> None:
        # Strip tool_call payloads without inserting a `[tool_call]` token lookalike
        # (echoing `[tool_call]` into prompt history can cause models to imitate `[tool_call]` instead of `<tool_call>`).
        cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", str(reply or ""), flags=re.S).strip()
        if cleaned:
            self.round_trace.append(f"Assistant: {cleaned[:600]}")

    def _touch_file_lru(self, rel_path: str) -> None:
        if rel_path in self.mounted_files_lru:
            self.mounted_files_lru.remove(rel_path)
        self.mounted_files_lru.append(rel_path)

    def record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        tname = str(call.get("name") or "")
        call_args = call.get("arguments") if isinstance(call.get("arguments"), Mapping) else {}
        if tname == "read_file" and result.get("ok"):
            rel = str(result.get("path") or "")
            content = str(result.get("content") or "")
            est_tok = int(result.get("est_tokens") or estimate_tokens(content))
            has_window = call_args.get("start_line") is not None or call_args.get("end_line") is not None
            window_txt = str(result.get("window_text") or result.get("raw_text") or "")

            # Check if file is already mounted unchanged on GPU VRAM (avoid redundant re-mount + guide model!)
            existing_b = next(
                (b for b in list(self.kernel.active_bricks) if b.get("file") == rel),
                None,
            )
            already_vram_unchanged = bool(
                existing_b is not None
                and existing_b.get("residency") == "VRAM_ACTIVE"
                and not existing_b.get("sliced")
                and str(existing_b.get("content") or "") == content
            )

            if rel and content and not already_vram_unchanged:
                # Mount as reusable KV brick (auto-slice files >slice_threshold_tokens via ASTSymbolIndex!)
                mount_text = content
                slice_meta = None
                if est_tok > self.slice_threshold_tokens and rel.endswith(".py"):
                    try:
                        self._ast_index.sync()
                        sl = self._ast_index.extract_surgical_slice(rel, content, self.user_request)
                        cand = str(sl.get("text") or "")
                        if cand.strip() and cand != content:
                            mount_text = cand
                            slice_meta = {
                                "mode": "ast_surgical",
                                "symbols": list(sl.get("symbols") or []),
                                "full_tokens": est_tok,
                                "sliced_tokens": estimate_tokens(mount_text),
                            }
                    except Exception:
                        mount_text = content
                        slice_meta = None
                try:
                    if slice_meta is not None:
                        self.kernel.mount_file(rel, tier="T1", content_override=mount_text, slice_meta=slice_meta)
                    else:
                        self.kernel.mount_file(rel, tier="T1")
                except Exception:
                    pass
                self._touch_file_lru(rel)
                self.extract_tokens_total += estimate_tokens(mount_text)
            elif rel:
                self._touch_file_lru(rel)

            if rel:
                self.mutation_notices = [n for n in self.mutation_notices if rel not in n]

            # If explicit line window was requested (e.g. for exact edit_file context or AST-sliced inspection),
            # preserve the numbered window lines in round_trace so the agent never drops into blind bash grep loops!
            if has_window and window_txt:
                self.round_trace.append(
                    f"[READ_WINDOW {rel} L{call_args.get('start_line', 1)}..{call_args.get('end_line', 'EOF')}]\n{window_txt[:4000]}"
                )
            elif already_vram_unchanged:
                rev = existing_b.get("rev", 1) if existing_b else 1
                self.round_trace.append(
                    f"[ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX: {rel} · rev {rev} ({est_tok}t) — inspect above; pass start_line/end_line if you need line numbers]"
                )
            elif rel and rel in self.mutable_paths:
                self.round_trace.append(f"[KV_BRICK MOUNTED: {rel}] live brick refreshed ({est_tok}t)")
            else:
                self.round_trace.append(f"[KV_BRICK MOUNTED: {rel}] {result.get('outline') or result.get('summary')}")
            return

        if tname in ("edit_file", "write_file") and result.get("ok"):
            rel = str(result.get("path") or "")
            if rel:
                self.mutable_paths.add(rel)
                self._touch_file_lru(rel)
                self.extract_tokens_total += estimate_tokens(str(result.get("updated_content") or ""))
            new_sig = str(result.get("new_signature") or "").strip()
            sig_note = f" [A3_SIG: {new_sig}]" if new_sig else ""
            self.round_trace.append(f"[{tname.upper()} OK] {result.get('summary')}{sig_note}")
            return

        if tname == "run_command":
            raw_cmd = re.sub(r"\s+", " ", str(call.get("arguments", {}).get("command") or "")).strip()
            runner, target = semantic_probe_key(raw_cmd)
            if (
                runner in ("pytest", "cargo_test", "cargo_build", "cargo_check", "go_test", "make", "cmake", "ctest", "gcc", "g++", "clang", "python")
                and target != "<inline>"
            ):
                cmd_key = f"{runner}:{target}"
            else:
                cmd_key = raw_cmd[:120]
            raw_txt = str(result.get("raw_text") or "")
            # Supersede earlier runs of the same semantic probe so stale pytest failures evaporate!
            self.command_t3_outputs[cmd_key] = raw_txt
            rescan = result.get("rescan") or {}
            for rel_m in list(result.get("mutated_paths") or []):
                if rel_m:
                    self.mutable_paths.add(str(rel_m))
            for ch in list(rescan.get("changed") or []):
                p = ch.get("path") if isinstance(ch, Mapping) else None
                if p:
                    self.mutable_paths.add(str(p))
            for notice in list(rescan.get("notices") or []):
                if notice and notice not in self.mutation_notices:
                    self.mutation_notices.append(str(notice))
            self.mutation_notices = self.mutation_notices[-4:]
            self.round_trace.append(f"[CMD_RESULT key={cmd_key!r}] {result.get('summary')}")
            return

        body = str(result.get("raw_text") or result.get("summary") or json.dumps(result, ensure_ascii=False))
        self.round_trace.append(f"[TOOL_RESULT {tname}] {body[:1600]}")

    def record_parse_errors(self, errors: Sequence[str]) -> None:
        if errors:
            self.round_trace.append("[TOOL_PARSE_ERROR] " + " ; ".join(errors))

    def compose(self) -> ComposedRequest:
        t0 = time.perf_counter()
        supports_kv = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        supports_bids = bool(getattr(self.kernel.adapter, "supports_brick_ids", False))
        sync_res: dict[str, Any] = {}
        try:
            sig_sync = inspect.signature(self.kernel.sync_kv).parameters
            if "skip_mount" in sig_sync:
                sync_res = self.kernel.sync_kv(skip_mount=supports_bids) or {}
            else:
                sync_res = self.kernel.sync_kv() or {}
        except Exception:
            sync_res = {}
        compose_ms = float(sync_res.get("compose_ms") or round((time.perf_counter() - t0) * 1000.0, 2))
        extract_ms = float(sync_res.get("extract_total_ms") or 0.0)
        self.compose_ms_total += compose_ms
        self.extract_ms_total += extract_ms

        mounted_bricks = list(self.kernel.active_bricks)
        gpu_meta = list(sync_res.get("brick_meta") or [])
        gpu_ids = {str(m["id"]) for m in gpu_meta if isinstance(m, Mapping) and m.get("id")}
        brick_ids = list(
            sync_res.get("helios_brick_ids")
            or [str(b["helios_brick_id"]) for b in mounted_bricks if b.get("helios_brick_id")]
        )
        if not gpu_ids and brick_ids:
            gpu_ids = {str(b["id"]) for b in mounted_bricks if b.get("helios_brick_id")}
        mounted_files = [str(b.get("file") or b.get("id")) for b in mounted_bricks]
        brick_tokens = sum(int(b.get("tokens") or 0) for b in mounted_bricks if b["id"] in gpu_ids or not supports_kv)

        # Build compact LIVE KV-OS MEMORY TABLE + writable-path summary so Qwen4 always sees
        # exact VRAM_ACTIVE vs RAM_WARM vs TEXT_ONLY residency & RW permissions!
        mem_table_lines: list[str] = ["### LIVE KV-OS MEMORY TABLE"]
        vram_entries: list[str] = []
        micro_entries: list[str] = []
        for b in mounted_bricks:
            if b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor":
                continue
            lbl = str(b.get("file") or b.get("title") or b["id"])
            toks_b = int(b.get("tokens") or 0)
            sl_tag = ", AST_SLICED" if b.get("sliced") else ""
            if b["id"] in gpu_ids:
                vram_entries.append(f"{lbl} ({b.get('tier', 'T1')}, {toks_b}t{sl_tag})")
            else:
                micro_entries.append(f"{lbl} ({b.get('tier', 'T1')}, {toks_b}t, inline)")
        mem_table_lines.append("VRAM_ACTIVE (in KV prefix — do NOT re-read): " + ("; ".join(vram_entries) if vram_entries else "(none)"))
        if micro_entries:
            mem_table_lines.append("INLINE_MICRO_BRICKS (<900B): " + "; ".join(micro_entries))
        ram_warm = [
            b for b in (getattr(self.kernel, "vault_bricks", {}) or {}).values()
            if str(b.get("residency") or "") in ("RAM_WARM", "NVME_COLD")
        ]
        if ram_warm:
            rw_list = [f"{b.get('file') or b['id']} ({int(b.get('tokens') or 0)}t, {b.get('residency')})" for b in ram_warm[:12]]
            mem_table_lines.append("RAM_WARM (0 attn tok, ~ms reload): " + "; ".join(rw_list))
        try:
            g_snap = self.kernel.guardrails.get_summary() if hasattr(self.kernel, "guardrails") else {}
            rw_pats = g_snap.get("rw_patterns") or []
            def_mode = g_snap.get("default_file_mode", "ro")
            if rw_pats:
                mem_table_lines.append("WRITABLE_PATHS (rw): " + ", ".join(str(p) for p in rw_pats[:10]) + f" (default: {def_mode})")
        except Exception:
            pass
        mem_table_block = "\n".join(mem_table_lines)

        # Law #3: Rich Join-Table across mounted file bricks (prevents cross-file symbol blindness!)
        join_table_block = ""
        try:
            from kvlink.studio.kernel import build_rich_join_table

            file_pairs = [
                (str(b.get("file") or b.get("title") or b["id"]), str(b.get("content") or ""))
                for b in mounted_bricks
                if b.get("file") and b.get("content") and b.get("tier") != "T0"
            ]
            if len(file_pairs) >= 2:
                join_table_block = build_rich_join_table(file_pairs, min_files=2).strip()
        except Exception:
            join_table_block = ""

        # Stable-first tail ordering (Mythos 5.2 fix: static tools -> stable request -> volatile W0/T3 last!)
        w0_snap = self.kernel.working_memory.snapshot()
        w0_items = w0_snap.get("pinned_items") or w0_snap.get("items") or []
        w0_on_gpu = "w0_working_memory" in gpu_ids
        w0_block = ""
        if w0_items and not w0_on_gpu:
            w0_lines = [f"- [{it.get('id')}] ({it.get('section') or it.get('kind', 'fact')}): {it.get('text')}" for it in w0_items[:20]]
            w0_block = f"### W0 WORKING MEMORY (PINNED · rev {w0_snap.get('revision', 0)})\n" + "\n".join(w0_lines)

        cmd_block = ""
        if self.command_t3_outputs:
            recent_cmds = list(self.command_t3_outputs.items())[-4:]
            cmd_block = "### LATEST COMMAND OUTPUTS (SUPERSEDING T3)\n" + "\n\n".join(out for _, out in recent_cmds)

        # Inline bricks cleanly WITHOUT double-prefilling GPU KV bricks!
        # - On real KV adapters (`supports_kv=True` + active GPU bricks): inline ONLY `<900`-char `TEXT_ONLY`
        #   micro-bricks skipped by `sync_kv()` so small files (`__init__.py`, short tests) never vanish!
        # - On fallback adapters (`supports_kv=False`): inline last 6 mounted workspace files cleanly.
        inline_bricks_block = ""
        will_tail_only = bool(brick_ids or sync_res.get("checkpoint_id"))
        if supports_kv and will_tail_only:
            micro_snippets: list[str] = []
            for b in mounted_bricks:
                if b.get("tier") == "T0" or b.get("id") in ("t0_repo_anchor", "w0_working_memory"):
                    continue
                if b["id"] in gpu_ids:
                    continue
                body_txt = str(b.get("content") or "").strip()
                if body_txt:
                    lbl = str(b.get("file") or b.get("title") or b["id"])
                    micro_snippets.append(f"#### INLINE MICRO-BRICK: {lbl}\n{body_txt[:4000]}")
            if micro_snippets:
                inline_bricks_block = "### ACTIVE MICRO-BRICKS (<900B)\n" + "\n\n".join(micro_snippets[:8])
        elif not supports_kv and mounted_files:
            snippets: list[str] = []
            for rel in self.mounted_files_lru[-6:]:
                fp = Path(self.kernel.workspace_root) / rel
                if fp.exists() and fp.is_file():
                    snippets.append(f"#### MOUNTED BRICK: {rel}\n{fp.read_text(encoding='utf-8', errors='replace')[:12000]}")
            if snippets:
                inline_bricks_block = "### ACTIVE WORKSPACE BRICKS\n" + "\n\n".join(snippets)

        # When Helios runs `kvlink_tail_only=True`, it mounts `[T0, ...]` bricks as the prefix and skips
        # `messages[0]` (`role="system"`). Keep the compact tool-calling protocol at the top of `tail_text`
        # so live Helios coding agents always see `<tool_call>` schemas & tool signatures!
        tool_proto_block = f"### CODING AGENT TOOL PROTOCOL\n{self._sys_prompt}" if will_tail_only else ""

        sections = [
            tool_proto_block,
            mem_table_block,
            join_table_block,
            f"### ACTIVE USER REQUEST\n{self.user_request}",
            *self.amendment_notices,
            *self.mutation_notices[-4:],
            inline_bricks_block,
            w0_block,
            cmd_block,
            "### RECENT STEPS\n" + "\n".join(self.round_trace[-10:]) if self.round_trace else "",
        ]
        tail_text = "\n\n".join(s for s in sections if s)
        messages = [
            {"role": "system", "content": self._sys_prompt},
            {"role": "user", "content": tail_text},
        ]
        # Avoid double-counting `_sys_prompt` in `tail_tokens` when `will_tail_only` is True (Helios strips `messages[0]`).
        tail_tokens = (
            estimate_tokens(tail_text) + 6
            if will_tail_only
            else sum(estimate_tokens(m["content"]) + 6 for m in messages)
        )
        total_prompt_tokens = brick_tokens + tail_tokens
        self.cumulative_prompt_tokens += total_prompt_tokens

        # #376 Bug #2 client-side guard: unstripped primer-conditioned [b0, f1] (len <= 2) already holds
        # exact GDN(b0 + f1) -> use naive_last; use decay_blend when >= 3 bricks OR a reloaded brick is STRIPPED.
        has_stripped = any(
            str(b.get("state_kind") or "").upper() == "STRIPPED"
            or str(b.get("last_mount_source") or "") in ("ram_reload", "nvme_reload")
            for b in mounted_bricks
        )
        eff_compose_mode = "decay_blend" if (has_stripped or len(brick_ids) >= 3) else "naive_last"
        # #376 Bug #1 visibility: flag when tail_tokens >= brick_tokens on tail_only calls.
        tail_exceeds_bricks = bool(brick_tokens > 0 and tail_tokens >= brick_tokens)

        return ComposedRequest(
            mode="kv_os",
            messages=messages,
            prompt_tokens=total_prompt_tokens,
            brick_ids=brick_ids,
            checkpoint_id=sync_res.get("checkpoint_id"),
            tail_only=will_tail_only,
            compose_mode=eff_compose_mode,
            compose_ms=compose_ms,
            extract_ms=extract_ms,
            extract_tokens=self.extract_tokens_total,
            tail_tokens=tail_tokens,
            brick_tokens=brick_tokens,
            tail_exceeds_bricks=tail_exceeds_bricks,
            mounted_files=mounted_files,
        )

    def relieve(self) -> dict[str, Any]:
        """KV-OS overflow relief: LRU offload oldest mounted brick to RAM Warm (or evict on fallback)."""
        if not self.mounted_files_lru:
            return {"action": "none", "offloaded": None}
        victim = self.mounted_files_lru.pop(0)
        supports_offload = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        ram_offloaded = False
        for b in list(self.kernel.active_bricks):
            if b.get("file") == victim or b.get("id") == victim:
                if supports_offload and hasattr(self.kernel, "apply_ids"):
                    try:
                        off_res = self.kernel.apply_ids(
                            action="offload",
                            ids=[b["id"]],
                            target="ram",
                            actor="agent",
                        )
                        ram_offloaded = bool(isinstance(off_res, dict) and off_res.get("ok"))
                    except Exception:
                        ram_offloaded = False
                if not ram_offloaded:
                    try:
                        self.kernel.evict_brick(b["id"], to_vault=True)
                    except Exception:
                        pass
                break
        self.offloads += 1
        return {
            "action": "offload_ram_warm" if ram_offloaded else "evict_and_reextract",
            "offloaded": victim,
            "ram_warm": ram_offloaded,
            "honest_label": (
                "RAM Warm offload (0 prefill reload)"
                if ram_offloaded
                else "evict and re-extract (fallback adapter)"
            ),
        }


class ShadowLedger:
    """Ship-Tonight Power #1: Silent `LegacyLinearPolicy` estimator alongside KV-OS (projected, same trajectory)."""

    def __init__(self, tool_specs: Sequence[Mapping[str, Any]], *, n_ctx: int = 196608) -> None:
        self._shadow = LegacyLinearPolicy(tool_specs, n_ctx=n_ctx)
        self.kvos_cumulative_tokens: int = 0
        self.kvos_active_tokens: int = 0

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        self._shadow.start_request(user_prompt, prior_turns=prior_turns)

    def record_amendment(self, new_request: str, note: str = "") -> None:
        self._shadow.apply_amendment(new_request, note=note)

    def record_assistant_reply(self, reply: str) -> None:
        self._shadow.record_assistant_reply(reply)

    def record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        self._shadow.record_tool_outcome(call, result)

    def record_round(self, kvos_prompt_tokens: int) -> dict[str, Any]:
        req = self._shadow.compose()
        self.kvos_active_tokens = int(kvos_prompt_tokens)
        self.kvos_cumulative_tokens += int(kvos_prompt_tokens)
        return self.snapshot(last_shadow_prompt=req.prompt_tokens)

    def snapshot(self, *, last_shadow_prompt: Optional[int] = None) -> dict[str, Any]:
        proj_active = int(last_shadow_prompt if last_shadow_prompt is not None else self._shadow.current_prompt_tokens())
        proj_cum = int(self._shadow.cumulative_prompt_tokens)
        saved_cum = max(0, proj_cum - self.kvos_cumulative_tokens)
        saved_active = max(0, proj_active - self.kvos_active_tokens)
        return {
            "label": "projected, same trajectory",
            "projected_legacy_active_tokens": proj_active,
            "projected_legacy_cumulative_tokens": proj_cum,
            "projected_legacy_uncached_tokens": int(self._shadow.uncached_delta_tokens),
            "kvos_active_tokens": self.kvos_active_tokens,
            "kvos_cumulative_tokens": self.kvos_cumulative_tokens,
            "projected_active_tokens_saved": saved_active,
            "projected_cumulative_tokens_saved": saved_cum,
        }


class CodingAgentRunner:
    """Multi-round coding agent driver executing `LegacyLinearPolicy` or `KVOSPolicy` on `StudioKernel`."""

    def __init__(
        self,
        kernel: Any,
        *,
        mode: str = "kv_os",
        max_rounds: int = 24,
        n_ctx: int = 196608,
        max_tokens: int = MIN_THINKING_MAX_TOKENS,
        auto_approve_writes: bool = False,
        auto_approve_commands: bool = False,
        interactive_approvals: bool = False,
        model_id: Optional[str] = None,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
    ) -> None:
        self.kernel = kernel
        self.mode = validate_context_mode(mode)
        self.max_rounds = max(1, int(max_rounds))
        self.n_ctx = max(MIN_THINKING_MAX_TOKENS + 4096, int(n_ctx))
        # Enforce Dylan's hard >= 65536 output floor on thinking models!
        self.max_tokens = max(MIN_THINKING_MAX_TOKENS, int(max_tokens))
        resolved_mid = model_id or getattr(kernel.adapter, "model_id", None) or getattr(kernel.adapter, "default_model", None)
        if not resolved_mid and hasattr(kernel.adapter, "health"):
            try:
                h = kernel.adapter.health()
                if isinstance(h, dict) and h.get("model_id"):
                    resolved_mid = str(h["model_id"])
            except Exception:
                pass
        self.model_id = str(resolved_mid or "default")
        self.dpo_scale = dpo_scale
        self.loop_detector_profile = loop_detector_profile
        self.loop_breaker_mode = loop_breaker_mode

        self._stream_chunks: list[tuple[str, str]] = []
        self.toolbox = CodingToolbox(
            kernel,
            mode=self.mode,
            auto_approve_writes=auto_approve_writes,
            auto_approve_commands=auto_approve_commands,
            interactive_approvals=interactive_approvals,
            on_command_chunk=lambda strm, ln: self._stream_chunks.append((strm, ln)),
        )
        legacy_specs = self.toolbox.tool_specs(include_kv_tools=False)
        kvos_specs = self.toolbox.tool_specs(include_kv_tools=True)
        if self.mode == "legacy":
            self.policy: LegacyLinearPolicy | KVOSPolicy = LegacyLinearPolicy(
                legacy_specs,
                n_ctx=self.n_ctx,
                output_floor=self.max_tokens,
            )
            self.shadow: Optional[ShadowLedger] = None
        else:
            self.policy = KVOSPolicy(
                kernel,
                kvos_specs,
                n_ctx=self.n_ctx,
                output_floor=self.max_tokens,
            )
            self.shadow = ShadowLedger(legacy_specs, n_ctx=self.n_ctx)

        self._pending_amendment: Optional[tuple[str, str]] = None
        self._follow_up_queue: list[str] = []
        self._aborted: bool = False

    def queue_amendment(self, new_request: str, note: str = "") -> None:
        """Queue a mid-turn request amendment applied cleanly at the next round boundary."""
        self._pending_amendment = (str(new_request or "").strip(), str(note or "").strip())

    def queue_follow_up(self, message: str) -> int:
        """Queue a Pi-style follow-up message executed cleanly after the current turn completes."""
        clean = str(message or "").strip()
        if clean:
            self._follow_up_queue.append(clean)
        return len(self._follow_up_queue)

    def abort(self) -> None:
        """Request clean cancellation of the active coding agent loop."""
        self._aborted = True

    def run(
        self,
        user_prompt: str,
        *,
        prior_turns: Sequence[Mapping[str, Any]] = (),
        on_amendment_check: Optional[Any] = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(event_name, payload)` SSE tuples across all coding rounds + final receipt."""
        t_wall0 = time.perf_counter()
        self.policy.start_request(user_prompt, prior_turns=prior_turns)
        if self.shadow is not None:
            self.shadow.start_request(user_prompt, prior_turns=prior_turns)

        round_gen_tokens: list[int] = []
        round_think_tokens: list[int] = []
        round_timings: list[dict[str, Any]] = []
        ttft_list_ms: list[float] = []
        cutoffs = 0
        min_headroom = self.n_ctx
        total_model_s = 0.0
        total_tool_s = 0.0
        total_ttft_ms = 0.0
        peak_p_loop = 0.0
        loop_triggers = 0
        tool_events: list[dict[str, Any]] = []
        thinking_parts: list[str] = []
        p_loop_series: list[float] = []
        h_top20_series: list[float] = []
        final_text = ""
        rounds_executed = 0

        def _rel_ms() -> float:
            return round(max(0.0, (time.perf_counter() - t_wall0) * 1000.0), 2)

        def _emit_tl(ev_name: str, payload: Mapping[str, Any]) -> None:
            try:
                if hasattr(self.kernel, "emit"):
                    self.kernel.emit(ev_name, dict(payload))
            except Exception:
                pass

        for round_idx in range(1, self.max_rounds + 1):
            if self._aborted:
                yield ("aborted", {"round": round_idx, "reason": "aborted_by_human"})
                break
            rounds_executed = round_idx

            # Round-boundary safepoint: apply any queued mid-turn amendment!
            if callable(on_amendment_check):
                hook_amend = on_amendment_check(round_idx, tool_events)
                if isinstance(hook_amend, tuple) and hook_amend[0]:
                    self.queue_amendment(hook_amend[0], hook_amend[1] if len(hook_amend) > 1 else "")
                elif isinstance(hook_amend, str) and hook_amend.strip():
                    self.queue_amendment(hook_amend)

            if self._pending_amendment is not None:
                new_req, note = self._pending_amendment
                self._pending_amendment = None
                notice = self.policy.apply_amendment(new_req, note=note)
                if self.shadow is not None:
                    self.shadow.record_amendment(new_req, note=note)
                yield ("agent_amendment", {
                    "round": round_idx,
                    "mode": self.mode,
                    "new_request": new_req,
                    "notice": notice,
                })

            req = self.policy.compose()
            headroom = self.n_ctx - req.prompt_tokens
            needs_proactive_relief = (
                self.mode == "kv_os"
                and req.brick_tokens > 48_000
                and len(getattr(self.policy, "mounted_files_lru", ())) > 6
            )
            if headroom < self.max_tokens or needs_proactive_relief:
                relief = self.policy.relieve()
                yield ("context_relief", {"round": round_idx, "mode": self.mode, **relief})
                try:
                    if getattr(self.kernel, "time_machine", None) is not None and getattr(self.kernel, "active_thread_id", None):
                        r_sp = self.kernel.time_machine.record_standalone_span(
                            thread_id=self.kernel.active_thread_id,
                            track="kv_bus",
                            kind="kv_relief",
                            label=f"KV Relief: {relief.get('action', 'offload')} ({relief.get('path') or relief.get('freed_tokens', '')})",
                            duration_ms=28.0,
                            status="warn",
                            agent_id="main",
                            lane_kind="agent",
                            signal_level="warn",
                            touched_files=[str(relief["path"])] if relief.get("path") else [],
                            attributes={"round": round_idx, **relief},
                        )
                        _emit_tl("timeline_span_end", {"thread_id": self.kernel.active_thread_id, "span": r_sp})
                except Exception:
                    pass
                req = self.policy.compose()
                headroom = self.n_ctx - req.prompt_tokens
            min_headroom = min(min_headroom, headroom)

            shadow_snap = self.shadow.record_round(req.prompt_tokens) if self.shadow is not None else None
            yield ("mount", {
                "round": round_idx,
                "context_mode": self.mode,
                "prompt_tokens": req.prompt_tokens,
                "headroom_tokens": headroom,
                "compose_mode": req.compose_mode,
                "compose_ms": req.compose_ms,
                "extract_total_ms": req.extract_ms,
                "tail_tokens": req.tail_tokens,
                "brick_tokens": req.brick_tokens,
                "tail_exceeds_bricks": req.tail_exceeds_bricks,
                "mounted_files": req.mounted_files,
                "shadow_ledger": shadow_snap,
            })

            # Stream completion from StudioKernel's active adapter
            t_m0 = time.perf_counter()
            stream_kwargs: dict[str, Any] = {
                "model_id": self.model_id,
                "messages": req.messages,
                "max_tokens": self.max_tokens,
                "checkpoint_id": req.checkpoint_id if self.mode == "kv_os" else None,
                "tail_only": req.tail_only if self.mode == "kv_os" else False,
            }
            if self.mode == "kv_os" and req.brick_ids and getattr(self.kernel.adapter, "supports_brick_ids", False):
                stream_kwargs["brick_ids"] = req.brick_ids
            # Forward overthinking controls & #376 compose_mode
            try:
                sig_params = inspect.signature(self.kernel.adapter.stream_completion).parameters
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            except Exception:
                sig_params = {}
                accepts_var_kw = False
            if self.mode == "kv_os" and (accepts_var_kw or "compose_mode" in sig_params):
                stream_kwargs["compose_mode"] = req.compose_mode
            if self.dpo_scale is not None and (accepts_var_kw or "dpo_scale" in sig_params):
                stream_kwargs["dpo_scale"] = self.dpo_scale
            if self.loop_detector_profile is not None and (accepts_var_kw or "loop_detector_profile" in sig_params):
                stream_kwargs["loop_detector_profile"] = self.loop_detector_profile
            if self.loop_breaker_mode is not None and (accepts_var_kw or "loop_breaker_mode" in sig_params):
                stream_kwargs["loop_breaker_mode"] = self.loop_breaker_mode

            content_parts: list[str] = []
            native_tool_calls: list[dict[str, Any]] = []
            last_stats: dict[str, Any] = {}
            round_think_chunks = 0
            round_peak_p: Optional[float] = None
            round_p_loop_series: list[float] = []
            round_last_h20: Optional[float] = None
            round_think_start_ms = _rel_ms()
            round_first_content_ms: Optional[float] = None
            live_th_sid = f"live_th_r{round_idx}_{int(time.time() * 1000) % 100000}"
            live_out_sid: Optional[str] = None
            _emit_tl("timeline_span_start", {
                "thread_id": getattr(self.kernel, "active_thread_id", None),
                "span_id": live_th_sid,
                "agent_id": "main",
                "lane_kind": "agent",
                "track": "think",
                "label": f"<think> R{round_idx} (streaming…)",
                "rel_start_ms": round_think_start_ms,
            })
            for ev in self.kernel.adapter.stream_completion(**stream_kwargs):
                if self._aborted:
                    yield ("aborted", {"round": round_idx, "reason": "aborted_by_human"})
                    break
                etype = ev.get("type")
                if etype == "content":
                    delta = str(ev.get("delta") or "")
                    if delta and round_first_content_ms is None:
                        round_first_content_ms = _rel_ms()
                        live_out_sid = f"live_out_r{round_idx}_{int(time.time() * 1000) % 100000}"
                        _emit_tl("timeline_span_end", {
                            "thread_id": getattr(self.kernel, "active_thread_id", None),
                            "span_id": live_th_sid,
                            "status": "ok",
                            "tokens": round_think_chunks,
                        })
                        _emit_tl("timeline_span_start", {
                            "thread_id": getattr(self.kernel, "active_thread_id", None),
                            "span_id": live_out_sid,
                            "agent_id": "main",
                            "lane_kind": "agent",
                            "track": "output",
                            "label": f"Reply R{round_idx} (streaming…)",
                            "rel_start_ms": round_first_content_ms,
                        })
                    content_parts.append(delta)
                    yield ("token", {"delta": delta, "round": round_idx})
                elif etype in ("think", "reasoning"):
                    delta = str(ev.get("delta") or "")
                    if delta:
                        thinking_parts.append(delta)
                    round_think_chunks += 1
                    yield ("reasoning", {"delta": delta, "round": round_idx, "tokens": int(ev.get("tokens") or round_think_chunks)})
                elif etype == "tool_calls":
                    for tc in ev.get("tool_calls") or []:
                        if isinstance(tc, dict) and tc.get("name"):
                            native_tool_calls.append({
                                "name": str(tc["name"]),
                                "arguments": tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {},
                            })
                elif etype == "loop_telemetry":
                    p_l = ev.get("p_loop")
                    if isinstance(p_l, (int, float)):
                        peak_p_loop = max(peak_p_loop, float(p_l))
                        round_peak_p = float(p_l) if round_peak_p is None else max(round_peak_p, float(p_l))
                        val_r = round(float(p_l), 4)
                        p_loop_series.append(val_r)
                        round_p_loop_series.append(val_r)
                    if ev.get("nudge_close_think") or ev.get("triggered"):
                        loop_triggers += 1
                    yield ("loop_telemetry", {**ev, "round": round_idx})
                elif etype == "entropy":
                    h_v = ev.get("h_top20") if ev.get("h_top20") is not None else ev.get("h20")
                    if isinstance(h_v, (int, float)):
                        round_last_h20 = round(float(h_v), 4)
                        h_top20_series.append(round_last_h20)
                    yield ("entropy", {**ev, "round": round_idx})
                elif etype == "done":
                    last_stats = dict(ev)
                elif etype == "error":
                    _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_th_sid, "status": "error"})
                    yield ("error", {"round": round_idx, "error": str(ev.get("error") or "adapter error")})
                    return

            if self._aborted:
                _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_th_sid, "status": "warn"})
                if live_out_sid:
                    _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_out_sid, "status": "warn"})
                break

            round_end_ms = _rel_ms()
            round_think_end_ms = (
                round_first_content_ms
                if (round_first_content_ms is not None and round_think_chunks > 0)
                else round_end_ms
            )
            total_model_s += time.perf_counter() - t_m0
            reply = "".join(content_parts)
            final_text = reply
            gen_tok = int(last_stats.get("completion_tokens") or estimate_tokens(reply))
            think_tok = int(last_stats.get("think_tokens") or round_think_chunks)
            round_gen_tokens.append(gen_tok)
            round_think_tokens.append(think_tok)
            rt_ttft = float(last_stats.get("ttft_ms") or 0.0)
            total_ttft_ms += rt_ttft
            ttft_list_ms.append(round(rt_ttft, 2))
            finish_reason = str(last_stats.get("finish_reason") or "stop")
            round_cut = finish_reason == "length" or last_stats.get("closed_think") is False
            if round_cut:
                cutoffs += 1
            round_timings.append({
                "round": round_idx,
                "compose_ms": round(float(req.compose_ms or 0.0), 2),
                "think_start_ms": round_think_start_ms,
                "think_end_ms": round_think_end_ms,
                "reply_start_ms": round_first_content_ms,
                "reply_end_ms": round_end_ms,
                "think_tokens": think_tok,
                "content_tokens": gen_tok,
                "p_loop": round(round_peak_p, 4) if round_peak_p is not None else None,
                "p_loop_series": round_p_loop_series[-32:] if round_p_loop_series else None,
                "h_top20": round_last_h20,
                "cutoff": round_cut,
            })
            _emit_tl("timeline_span_end", {
                "thread_id": getattr(self.kernel, "active_thread_id", None),
                "span_id": live_th_sid,
                "status": "error" if round_cut else "ok",
                "tokens": think_tok,
            })
            if live_out_sid:
                _emit_tl("timeline_span_end", {
                    "thread_id": getattr(self.kernel, "active_thread_id", None),
                    "span_id": live_out_sid,
                    "status": "error" if round_cut else "ok",
                    "tokens": gen_tok,
                })

            self.policy.record_assistant_reply(reply)
            if self.shadow is not None:
                self.shadow.record_assistant_reply(reply)

            calls, parse_errors = parse_coding_tool_calls(reply)
            if native_tool_calls:
                calls = native_tool_calls + calls
            if not calls and not parse_errors:
                if self._follow_up_queue:
                    next_fu = self._follow_up_queue.pop(0)
                    notice = self.policy.apply_amendment(next_fu, note="queued follow-up")
                    yield ("agent_followup", {"round": round_idx, "message": next_fu, "notice": notice})
                    continue
                break

            if parse_errors:
                self.policy.record_parse_errors(parse_errors)
                yield ("tool_parse_error", {"round": round_idx, "errors": parse_errors})

            t_t0 = time.perf_counter()
            for call in calls:
                if self._aborted:
                    break
                tc_rel_start = _rel_ms()
                live_tc_sid = f"live_tc_r{round_idx}_{len(tool_events)}_{int(time.time() * 1000) % 100000}"
                _emit_tl("timeline_span_start", {
                    "thread_id": getattr(self.kernel, "active_thread_id", None),
                    "span_id": live_tc_sid,
                    "agent_id": "main",
                    "lane_kind": "agent",
                    "track": "tools",
                    "label": f"{call['name']} (running…)",
                    "rel_start_ms": tc_rel_start,
                })
                yield ("tool_call", {"round": round_idx, "tool": call["name"], "arguments": call["arguments"]})
                self._stream_chunks.clear()
                tc_t0 = time.perf_counter()
                out = self.toolbox.execute(call["name"], call["arguments"])
                tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
                tc_rel_end = _rel_ms()
                for strm, ln in self._stream_chunks[:40]:
                    yield ("tool_stream", {"round": round_idx, "tool": call["name"], "stream": strm, "chunk": ln[:400]})
                self.policy.record_tool_outcome(call, out)
                if self.shadow is not None:
                    self.shadow.record_tool_outcome(call, out)
                rec_span_id = (out.get("span") or {}).get("span_id") if isinstance(out.get("span"), Mapping) else None
                tool_events.append({
                    "round": round_idx,
                    "tool": call["name"],
                    "arguments": call["arguments"],
                    "ok": bool(out.get("ok")),
                    "duration_ms": float(out.get("duration_ms") or tc_ms),
                    "rel_start_ms": tc_rel_start,
                    "rel_end_ms": tc_rel_end,
                    "recorded_span_id": rec_span_id,
                    "classification": out.get("classification"),
                    "path": out.get("path"),
                    "summary": out.get("summary") or out.get("error") or "",
                    "raw_text": str(out.get("raw_text") or out.get("error") or "")[:4000],
                    "mutated_paths": list(out.get("mutated_paths") or []),
                    "approval_required": bool(out.get("approval_required")),
                    "denied": bool(out.get("denied")),
                })
                _emit_tl("timeline_span_end", {
                    "thread_id": getattr(self.kernel, "active_thread_id", None),
                    "span_id": live_tc_sid,
                    "status": "ok" if out.get("ok") else "error",
                    "duration_ms": float(out.get("duration_ms") or tc_ms),
                })
                yield ("tool_result", {
                    "round": round_idx,
                    "tool": call["name"],
                    "ok": bool(out.get("ok")),
                    "duration_ms": float(out.get("duration_ms") or tc_ms),
                    "summary": out.get("summary") or out.get("error") or "",
                    "mutated_paths": list(out.get("mutated_paths") or []),
                    "approval_required": bool(out.get("approval_required")),
                })
            total_tool_s += time.perf_counter() - t_t0

        wall_s = round(time.perf_counter() - t_wall0, 3)
        mean_gen = round(sum(round_gen_tokens) / max(1, len(round_gen_tokens)), 1)
        max_gen = max(round_gen_tokens) if round_gen_tokens else 0
        receipt = {
            "ok": not self._aborted,
            "aborted": self._aborted,
            "context_mode": self.mode,
            "rounds": rounds_executed,
            "round_timings": round_timings,
            "max_rounds_reached": rounds_executed >= self.max_rounds,
            "max_tokens_floor": self.max_tokens,
            "mean_gen": mean_gen,
            "max_gen": max_gen,
            "total_gen": sum(round_gen_tokens),
            "think_tokens": sum(round_think_tokens),
            "cutoffs": cutoffs,
            "peak_p_loop": round(peak_p_loop, 4),
            "p_loop": round(peak_p_loop, 4) if p_loop_series else None,
            "h_top20": h_top20_series[-1] if h_top20_series else None,
            "p_loop_series": p_loop_series[-64:],
            "h_top20_series": h_top20_series[-64:],
            "loop_triggers": loop_triggers,
            "dpo_scale": self.dpo_scale,
            "loop_detector_profile": self.loop_detector_profile,
            "loop_breaker_mode": self.loop_breaker_mode,
            "min_headroom_tokens": min_headroom,
            "wall_s": wall_s,
            "model_s": round(total_model_s, 3),
            "tool_s": round(total_tool_s, 3),
            "total_ttft_ms": round(total_ttft_ms, 2),
            "ttft_list_ms": ttft_list_ms,
            "cumulative_prompt_tokens": int(self.policy.cumulative_prompt_tokens),
            "uncached_prompt_tokens": (
                int(self.policy.uncached_delta_tokens)
                if isinstance(self.policy, LegacyLinearPolicy)
                else int(self.policy.extract_tokens_total)
            ),
            "compactions": int(getattr(self.policy, "compactions", 0)),
            "offloads": int(getattr(self.policy, "offloads", 0)),
            "stale_edits": int(self.toolbox.stale_edit_count),
            "bash_refreshed_files": list(self.toolbox.bash_refreshed_files),
            "unverified_edits": sorted(self.toolbox.mutated_paths_since_last_test),
            "shadow_ledger": self.shadow.snapshot() if self.shadow is not None else None,
            "tool_events": tool_events,
            "thinking_text": "".join(thinking_parts),
            "final_text": final_text,
        }
        yield ("done", receipt)

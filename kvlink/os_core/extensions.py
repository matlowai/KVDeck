"""Hot-reloadable `/reload` Extension Manager with Veto-Capable Pre-Action Gates.

Mirrors `pi-coding-agent`'s self-modifying extension philosophy: drop a `.py` file into
`.kv_os/extensions/` defining `register(api)`, hit `/reload`, and immediately register:
  - Lifecycle hooks (`on_before_turn`, `on_after_turn`, `on_brick_mount`, `on_brick_edit`,
    `on_brick_evict`, `on_turn_commit`, `on_loop_detected`, `on_fork`, `on_compact`,
    `on_switch`, `on_watch_verdict`)
  - Veto-capable pre-action gates (`on_before_tool`, `on_before_edit`, `on_before_write`,
    `on_before_bash`) evaluated via `emit_gate(event, payload) -> GateDecision`
  - Custom agent tools (`api.register_tool(...)`)
  - Custom slash commands (`api.register_command(...)`)
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

VALID_EVENTS = frozenset({
    "on_before_turn",
    "on_after_turn",
    "on_brick_mount",
    "on_brick_edit",
    "on_brick_evict",
    "on_turn_commit",
    "on_loop_detected",
    "on_fork",
    "on_before_tool",
    "on_before_edit",
    "on_before_write",
    "on_before_bash",
    "on_watch_verdict",
    "on_compact",
    "on_switch",
})


@dataclass
class GateDecision:
    """Tighten-only decision aggregated across all hooks subscribed to a pre-action gate."""

    allowed: bool = True
    action: str = "allow"  # "allow" | "warn" | "veto"
    reasons: list[str] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegisteredTool:
    name: str
    description: str
    handler: Callable[..., Any]
    schema: dict[str, Any] = field(default_factory=dict)
    source: str = ""


@dataclass
class RegisteredCommand:
    name: str
    description: str
    handler: Callable[[str], Any]
    source: str = ""


class ExtensionAPI:
    """Registration handle passed into each extension's `register(api)` entrypoint."""

    def __init__(self, manager: "ExtensionManager", source: str) -> None:
        self._mgr = manager
        self._source = source

    def on(self, event: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        ev = str(event or "").strip()
        if ev not in VALID_EVENTS:
            raise ValueError(f"Unknown extension event {event!r}; valid: {sorted(VALID_EVENTS)}")
        self._mgr._hooks.setdefault(ev, []).append((self._source, handler))

    def register_tool(
        self,
        name: str,
        description: str,
        handler: Callable[..., Any],
        *,
        schema: Optional[dict[str, Any]] = None,
    ) -> None:
        key = str(name or "").strip()
        if not key:
            raise ValueError("Extension tool name must be non-empty")
        self._mgr.tools[key] = RegisteredTool(
            name=key,
            description=str(description or ""),
            handler=handler,
            schema=dict(schema or {}),
            source=self._source,
        )

    def register_command(
        self,
        name: str,
        description: str,
        handler: Callable[[str], Any],
    ) -> None:
        key = str(name or "").strip().lstrip("/")
        if not key:
            raise ValueError("Extension command name must be non-empty")
        self._mgr.commands[key] = RegisteredCommand(
            name=key,
            description=str(description or ""),
            handler=handler,
            source=self._source,
        )


class ExtensionManager:
    """Discovers, loads, invokes, gates, and hot-reloads Python extensions from disk."""

    def __init__(self, search_dirs: Sequence[str | Path] = ()) -> None:
        self.search_dirs: list[Path] = [Path(d) for d in search_dirs]
        self._hooks: dict[str, list[tuple[str, Callable[[dict[str, Any]], Any]]]] = {}
        self._persistent_hooks: dict[str, list[tuple[str, Callable[[dict[str, Any]], Any]]]] = {}
        self.tools: dict[str, RegisteredTool] = {}
        self.commands: dict[str, RegisteredCommand] = {}
        self.loaded_files: list[str] = []
        self.errors: list[dict[str, str]] = []
        self._mod_names: list[str] = []

    def add_persistent_hook(
        self,
        event: str,
        handler: Callable[[dict[str, Any]], Any],
        *,
        source: str = "builtin",
    ) -> None:
        """Register an in-process hook (e.g. ConstitutionalWatcher) that survives `/reload`."""
        ev = str(event or "").strip()
        if ev not in VALID_EVENTS:
            raise ValueError(f"Unknown extension event {event!r}; valid: {sorted(VALID_EVENTS)}")
        self._persistent_hooks.setdefault(ev, []).append((source, handler))

    def _iter_hooks(self, event: str) -> list[tuple[str, Callable[[dict[str, Any]], Any]]]:
        return list(self._persistent_hooks.get(event, [])) + list(self._hooks.get(event, []))

    def reload(self) -> dict[str, Any]:
        """Unload prior disk extensions and freshly execute all `.py` files in `search_dirs`."""
        for mname in self._mod_names:
            sys.modules.pop(mname, None)
        self._mod_names.clear()
        self._hooks.clear()
        self.tools.clear()
        self.commands.clear()
        self.loaded_files.clear()
        self.errors.clear()

        for d in self.search_dirs:
            if not d.exists() or not d.is_dir():
                continue
            for py_file in sorted(d.glob("*.py")):
                if py_file.name.startswith("_"):
                    continue
                mod_name = f"kvlink_os_ext_{py_file.stem}_{abs(hash(str(py_file))) % 1_000_000}"
                try:
                    spec = importlib.util.spec_from_file_location(mod_name, py_file)
                    if spec is None or spec.loader is None:
                        raise RuntimeError(f"Could not create module spec for {py_file}")
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = module
                    self._mod_names.append(mod_name)
                    spec.loader.exec_module(module)
                    reg = getattr(module, "register", None)
                    if not callable(reg):
                        raise AttributeError(f"{py_file.name} does not define a callable `register(api)`")
                    reg(ExtensionAPI(self, source=str(py_file)))
                    self.loaded_files.append(str(py_file))
                except (Exception, SystemExit) as exc:  # one that ends itself does not end us
                    self.errors.append({"file": str(py_file), "error": str(exc)})

        hook_counts: dict[str, int] = {}
        for ev in sorted(set(self._hooks.keys()) | set(self._persistent_hooks.keys())):
            hook_counts[ev] = len(self._persistent_hooks.get(ev, [])) + len(self._hooks.get(ev, []))

        return {
            "loaded": list(self.loaded_files),
            "errors": list(self.errors),
            "tools": sorted(self.tools.keys()),
            "commands": sorted(self.commands.keys()),
            "hook_counts": hook_counts,
        }

    def emit(self, event: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Dispatch a lifecycle event to all subscribed extension hooks (fault-isolated)."""
        results: list[dict[str, Any]] = []
        for source, handler in self._iter_hooks(event):
            try:
                res = handler(payload)
                results.append({"source": source, "ok": True, "result": res})
            except Exception as exc:
                results.append({"source": source, "ok": False, "error": str(exc)})
        return results

    def emit_gate(
        self,
        event: str,
        payload: dict[str, Any],
        *,
        fail_closed: bool = True,
    ) -> GateDecision:
        """Dispatch a pre-action gate event and aggregate a tighten-only `GateDecision`."""
        if event not in VALID_EVENTS:
            raise ValueError(f"Unknown gate event {event!r}; valid: {sorted(VALID_EVENTS)}")

        allowed = True
        action = "allow"
        reasons: list[str] = []
        findings: list[dict[str, Any]] = []

        def _escalate(new_action: str) -> None:
            nonlocal action, allowed
            act = str(new_action or "allow").strip().lower()
            if act in ("veto", "block", "deny", "reject"):
                allowed = False
                action = "veto"
            elif act == "warn" and action != "veto":
                action = "warn"

        for source, handler in self._iter_hooks(event):
            try:
                res = handler(payload)
            except Exception as exc:
                findings.append({"source": source, "ok": False, "error": str(exc)})
                if fail_closed:
                    _escalate("veto")
                    reasons.append(f"Gate hook error ({source}): {exc}")
                continue

            if res is None or res is True:
                continue
            if res is False:
                _escalate("veto")
                msg = f"Vetoed by {source}"
                reasons.append(msg)
                findings.append({"source": source, "action": "veto", "reason": msg})
                continue

            if isinstance(res, GateDecision):
                if not res.allowed:
                    _escalate("veto")
                else:
                    _escalate(res.action)
                reasons.extend(str(r) for r in res.reasons if str(r).strip())
                for f in res.findings:
                    item = dict(f) if isinstance(f, Mapping) else {"detail": f}
                    item.setdefault("source", source)
                    findings.append(item)
                continue

            if isinstance(res, Mapping):
                res_allowed = res.get("allowed")
                res_veto = res.get("veto")
                res_action = str(res.get("action") or "").strip().lower()
                if res_allowed is False or res_veto is True or res_action in ("veto", "block", "deny", "reject"):
                    _escalate("veto")
                elif res_action == "warn":
                    _escalate("warn")
                r_single = res.get("reason")
                if r_single and str(r_single).strip():
                    reasons.append(str(r_single).strip())
                r_many = res.get("reasons")
                if isinstance(r_many, (list, tuple)):
                    reasons.extend(str(r).strip() for r in r_many if str(r).strip())
                f_many = res.get("findings") or res.get("violations")
                if isinstance(f_many, (list, tuple)):
                    for f in f_many:
                        item = dict(f) if isinstance(f, Mapping) else {"detail": f}
                        item.setdefault("source", source)
                        findings.append(item)
                elif res_allowed is False or res_veto is True or res_action in ("veto", "block", "deny", "reject", "warn"):
                    findings.append({"source": source, "action": action, "reason": str(r_single or "")})

        if not allowed and not reasons:
            reasons.append(f"Action vetoed during {event}")

        return GateDecision(
            allowed=allowed,
            action=action,
            reasons=reasons,
            findings=findings,
        )

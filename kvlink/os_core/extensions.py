"""Hot-reloadable `/reload` Extension Manager for `kvlink.os_core`.

Mirrors `pi-coding-agent`'s self-modifying extension philosophy: drop a `.py` file into
`.kv_os/extensions/` defining `register(api)`, hit `/reload`, and immediately register:
  - Lifecycle hooks (`on_before_turn`, `on_after_turn`, `on_brick_mount`, `on_brick_edit`,
    `on_brick_evict`, `on_turn_commit`, `on_loop_detected`, `on_fork`)
  - Custom agent tools (`api.register_tool(...)`)
  - Custom slash commands (`api.register_command(...)`)
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

VALID_EVENTS = frozenset({
    "on_before_turn",
    "on_after_turn",
    "on_brick_mount",
    "on_brick_edit",
    "on_brick_evict",
    "on_turn_commit",
    "on_loop_detected",
    "on_fork",
})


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
    """Discovers, loads, invokes, and hot-reloads Python extensions from disk."""

    def __init__(self, search_dirs: Sequence[str | Path] = ()) -> None:
        self.search_dirs: list[Path] = [Path(d) for d in search_dirs]
        self._hooks: dict[str, list[tuple[str, Callable[[dict[str, Any]], Any]]]] = {}
        self.tools: dict[str, RegisteredTool] = {}
        self.commands: dict[str, RegisteredCommand] = {}
        self.loaded_files: list[str] = []
        self.errors: list[dict[str, str]] = []
        self._mod_names: list[str] = []

    def reload(self) -> dict[str, Any]:
        """Unload prior extensions and freshly execute all `.py` files in `search_dirs`."""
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
                except Exception as exc:
                    self.errors.append({"file": str(py_file), "error": str(exc)})

        return {
            "loaded": list(self.loaded_files),
            "errors": list(self.errors),
            "tools": sorted(self.tools.keys()),
            "commands": sorted(self.commands.keys()),
            "hook_counts": {k: len(v) for k, v in sorted(self._hooks.items())},
        }

    def emit(self, event: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Dispatch a lifecycle event to all subscribed extension hooks (fault-isolated)."""
        results: list[dict[str, Any]] = []
        for source, handler in self._hooks.get(event, []):
            try:
                res = handler(payload)
                results.append({"source": source, "ok": True, "result": res})
            except Exception as exc:
                results.append({"source": source, "ok": False, "error": str(exc)})
        return results

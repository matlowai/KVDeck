"""Zero-boilerplate modular plugin & seam packs for KVDeck.

Snaps directly onto 2026 open-agent standards (MCP ``mcp.json``, AAIF
AgentSkills ``SKILL.md``, ``AGENTS.md``, OpenAI tool schemas, and Python
``importlib.metadata`` entry points) instead of inventing a heavy proprietary
plugin framework.

Provides:
* **6 Compact Swappable Seams** (``@runtime_checkable`` ``typing.Protocol``):
  ``BackendSeam``, ``EditFormatSeam``, ``ToolProviderSeam``, ``SidecarSeam``,
  ``MemorySeam``, and ``OrganSeam``.
* **10-Line Declarative ``pack.toml`` / ``pack.json`` Manifest** discovered
  across ``.kv_os/packs/<name>/``, ``~/.kv_os/packs/<name>/``, and
  ``importlib.metadata.entry_points(group="kvdeck.packs")``.
* **Zero-Glue ``SKILL.md`` & ``mcp.json`` Auto-Bridging** into
  ``MCPToolExpertRegistry`` so progressive disclosure keeps ``T0`` byte-stable.
* **``kvdeck pack list|enable|disable|doctor``** CLI entrypoint (``run_pack_cli``).

License: Apache-2.0 (100% clean-room stdlib Python 3.11+, zero heavy ML imports).
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

try:
    import tomllib  # Python 3.11+ stdlib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


def _parse_toml_fallback(text: str) -> dict[str, Any]:
    """Minimal stdlib TOML subset parser for Python < 3.11 environments."""
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            current = root.setdefault(sec, {})
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip().strip('"').strip("'")
        val_s = v.strip()
        if val_s.startswith("[") and val_s.endswith("]"):
            current[key] = json.loads(val_s)
        elif val_s.startswith('"') and val_s.endswith('"'):
            current[key] = json.loads(val_s)
        elif val_s.startswith("'") and val_s.endswith("'"):
            current[key] = val_s[1:-1]
        elif val_s.lower() in ("true", "false"):
            current[key] = val_s.lower() == "true"
        elif re.fullmatch(r"[+-]?\d+", val_s):
            current[key] = int(val_s)
        else:
            current[key] = val_s
    return root

DEFAULT_THINKING_MAX_TOKENS = 262_144
MIN_THINKING_MAX_TOKENS = 65_536
ENTRY_POINT_GROUP = "kvdeck.packs"

SEAM_KINDS: tuple[str, ...] = (
    "backend",
    "edit_format",
    "tool_provider",
    "sidecar",
    "memory",
    "organ",
)

COPYLEFT_WARN_LICENSES: frozenset[str] = frozenset(
    {"AGPL-3.0", "AGPL-3.0-ONLY", "AGPL-3.0-OR-LATER", "GPL-3.0", "GPL-2.0", "FSL-1.1-MIT"}
)


@runtime_checkable
class BackendSeam(Protocol):
    """LLM backend seam (Tier 0 OpenAI-compat, Tier 1 Flare .kvb, or custom)."""

    name: str

    def probe(self) -> Mapping[str, Any]: ...
    def chat_endpoint(self) -> str: ...


@runtime_checkable
class EditFormatSeam(Protocol):
    """Logical file edit format seam (hashline, str_replace, apply_patch)."""

    name: str

    def select_format(self, model_name: Optional[str]) -> str: ...
    def format_text_for_model(self, text: str, model_name: Optional[str]) -> str: ...


@runtime_checkable
class ToolProviderSeam(Protocol):
    """Tool/skill provider seam bridging MCP, SKILL.md, JSON schemas, or Python tools."""

    name: str
    domain: str

    def tool_specs(self) -> Sequence[Mapping[str, Any]]: ...
    def invoke(self, tool_name: str, arguments: Mapping[str, Any]) -> Any: ...


@runtime_checkable
class SidecarSeam(Protocol):
    """Fast structured-JSON sidecar seam (loop rescue, /check, tool repair, trackers)."""

    name: str

    def sidecar_url(self) -> Optional[str]: ...
    def run_task(self, task_kind: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


@runtime_checkable
class MemorySeam(Protocol):
    """Persistent memory & .kvcore / RetconShear seam."""

    name: str

    def snapshot_state(self) -> Mapping[str, Any]: ...
    def mount_core(self, core_path: str | pathlib.Path) -> Mapping[str, Any]: ...


@runtime_checkable
class OrganSeam(Protocol):
    """Modular neural organ seam (PlatoEar, Duplex-JEPA, SteerSpeech, PlatoKey)."""

    name: str
    modality: str

    def health(self) -> Mapping[str, Any]: ...
    def attach_config(self) -> Mapping[str, Any]: ...


SEAM_PROTOCOLS: dict[str, type] = {
    "backend": BackendSeam,
    "edit_format": EditFormatSeam,
    "tool_provider": ToolProviderSeam,
    "sidecar": SidecarSeam,
    "memory": MemorySeam,
    "organ": OrganSeam,
}

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class AgentSkillCard:
    """Parsed AAIF ``SKILL.md`` card for progressive-disclosure mounting."""

    name: str
    description: str
    body: str
    skill_dir: pathlib.Path
    allowed_tools: tuple[str, ...] = ()
    compatibility: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def to_mcp_tool_spec(self) -> dict[str, Any]:
        return {
            "name": f"skill_{re.sub(r'[^a-zA-Z0-9_]+', '_', self.name).strip('_').lower()}",
            "description": self.description or f"Activate AgentSkill {self.name}",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "resource": {
                        "type": "string",
                        "description": "Optional relative file under references/ or scripts/",
                    }
                },
            },
            "example_call": {"resource": ""},
        }


def parse_skill_md(skill_md_path: str | pathlib.Path) -> AgentSkillCard:
    """Parse an AAIF ``SKILL.md`` file using pure-stdlib YAML-subset frontmatter parsing."""
    p = pathlib.Path(skill_md_path)
    raw = p.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw

    m = _FRONTMATTER_RE.match(raw)
    if m:
        fm = m.group(1)
        body = raw[m.end() :].strip()
        for line in fm.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            k, v = stripped.split(":", 1)
            meta[k.strip()] = v.strip().strip("\"'")

    name = meta.get("name") or p.parent.name
    description = meta.get("description") or f"AgentSkill loaded from {p.parent.name}"
    allowed_raw = meta.get("allowed-tools") or meta.get("allowed_tools") or ""
    allowed = tuple(tok.strip() for tok in re.split(r"[,\s]+", allowed_raw) if tok.strip())
    return AgentSkillCard(
        name=name,
        description=description,
        body=body,
        skill_dir=p.parent,
        allowed_tools=allowed,
        compatibility=meta.get("compatibility", ""),
        metadata={k: v for k, v in meta.items() if k not in ("name", "description", "allowed-tools", "compatibility")},
    )


class SkillFolderToolProvider:
    """``ToolProviderSeam`` adapter exposing ``SKILL.md`` skills via progressive disclosure."""

    def __init__(self, name: str, skills: Sequence[AgentSkillCard], *, domain: str = "docs") -> None:
        self.name = name
        self.domain = domain
        self._skills_by_tool: dict[str, AgentSkillCard] = {}
        self._specs: list[dict[str, Any]] = []
        for sk in skills:
            spec = sk.to_mcp_tool_spec()
            self._skills_by_tool[spec["name"]] = sk
            self._specs.append(spec)

    def tool_specs(self) -> Sequence[Mapping[str, Any]]:
        return tuple(self._specs)

    def invoke(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        card = self._skills_by_tool.get(tool_name)
        if card is None:
            raise KeyError(f"Unknown skill tool: {tool_name!r}")
        rel = str(arguments.get("resource") or "").strip()
        if rel:
            target = (card.skill_dir / rel).resolve()
            root = card.skill_dir.resolve()
            if root not in target.parents and target != root:
                raise PermissionError(f"Blocked path traversal outside skill dir: {rel!r}")
            if not target.is_file():
                raise FileNotFoundError(f"Skill resource not found: {rel!r}")
            return {
                "skill": card.name,
                "resource": rel,
                "content": target.read_text(encoding="utf-8"),
            }
        return {
            "skill": card.name,
            "description": card.description,
            "instructions": card.body,
            "allowed_tools": list(card.allowed_tools),
        }


@dataclass(frozen=True)
class SeamPackManifest:
    """Compact 10-line declarative seam-pack manifest."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    license: str = "Apache-2.0"
    seams: dict[str, Any] = field(default_factory=dict)
    skills_dirs: tuple[str, ...] = ()
    mcp_config: Optional[str] = None
    openai_tools_json: Optional[str] = None
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS
    source_path: Optional[str] = None
    origin: str = "workspace"

    def declared_seam_kinds(self) -> tuple[str, ...]:
        return tuple(k for k in SEAM_KINDS if k in self.seams)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "license": self.license,
            "seams": dict(self.seams),
            "skills_dirs": list(self.skills_dirs),
            "mcp_config": self.mcp_config,
            "openai_tools_json": self.openai_tools_json,
            "max_tokens": self.max_tokens,
            "source_path": self.source_path,
            "origin": self.origin,
        }


def load_pack_manifest(manifest_path: str | pathlib.Path, *, origin: str = "workspace") -> SeamPackManifest:
    """Load a ``pack.toml`` or ``pack.json`` manifest."""
    p = pathlib.Path(manifest_path)
    raw_bytes = p.read_bytes()
    if p.suffix.lower() == ".toml":
        text = raw_bytes.decode("utf-8")
        data = tomllib.loads(text) if tomllib is not None else _parse_toml_fallback(text)
    elif p.suffix.lower() == ".json":
        data = json.loads(raw_bytes.decode("utf-8"))
    else:
        raise ValueError(f"Unsupported pack manifest extension: {p.suffix!r}")

    pack_tbl = data.get("pack", data) if isinstance(data, Mapping) else {}
    seams_tbl = data.get("seams", pack_tbl.get("seams", {}))
    if not isinstance(seams_tbl, Mapping):
        seams_tbl = {}

    name = str(pack_tbl.get("name") or p.parent.name).strip()
    if not name:
        raise ValueError(f"Pack manifest at {p} is missing 'name'")

    skills_raw = pack_tbl.get("skills_dirs") or pack_tbl.get("skills") or ()
    if isinstance(skills_raw, str):
        skills_dirs = (skills_raw,)
    else:
        skills_dirs = tuple(str(x) for x in skills_raw)

    return SeamPackManifest(
        name=name,
        version=str(pack_tbl.get("version", "0.1.0")),
        description=str(pack_tbl.get("description", "")),
        license=str(pack_tbl.get("license", "Apache-2.0")),
        seams=dict(seams_tbl),
        skills_dirs=skills_dirs,
        mcp_config=str(pack_tbl["mcp_config"]) if pack_tbl.get("mcp_config") else None,
        openai_tools_json=str(pack_tbl["openai_tools_json"]) if pack_tbl.get("openai_tools_json") else None,
        max_tokens=int(pack_tbl.get("max_tokens", DEFAULT_THINKING_MAX_TOKENS)),
        source_path=str(p),
        origin=origin,
    )


@dataclass(frozen=True)
class PackDoctorFinding:
    pack: str
    severity: str
    issue: str

    def to_dict(self) -> dict[str, str]:
        return {"pack": self.pack, "severity": self.severity, "issue": self.issue}


class SeamPackManager:
    """Discovers, enables/disables, bridges, and audits drop-in KVDeck seam packs."""

    def __init__(
        self,
        workspace_root: str | pathlib.Path = ".",
        *,
        user_packs_dir: Optional[str | pathlib.Path] = None,
        include_entry_points: bool = True,
    ) -> None:
        self.workspace_root = pathlib.Path(workspace_root)
        self.workspace_packs_dir = self.workspace_root / ".kv_os" / "packs"
        self.state_file = self.workspace_root / ".kv_os" / "packs_state.json"
        self.user_packs_dir = (
            pathlib.Path(user_packs_dir)
            if user_packs_dir is not None
            else pathlib.Path.home() / ".kv_os" / "packs"
        )
        self.include_entry_points = include_entry_points

    def _load_state(self) -> dict[str, bool]:
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                return {str(k): bool(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_state(self, state: Mapping[str, bool]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps(dict(sorted(state.items())), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _scan_dir(self, base_dir: pathlib.Path, origin: str) -> list[SeamPackManifest]:
        found: list[SeamPackManifest] = []
        if not base_dir.is_dir():
            return found

        for child in sorted(base_dir.iterdir()):
            if child.is_file() and child.suffix.lower() in (".toml", ".json"):
                if child.name == "packs_state.json":
                    continue
                found.append(load_pack_manifest(child, origin=origin))
            elif child.is_dir():
                for fname in ("pack.toml", "pack.json"):
                    mf = child / fname
                    if mf.is_file():
                        found.append(load_pack_manifest(mf, origin=origin))
                        break
                else:
                    has_skill = (child / "SKILL.md").is_file()
                    has_mcp = (child / "mcp.json").is_file()
                    if has_skill or has_mcp:
                        found.append(
                            SeamPackManifest(
                                name=child.name,
                                description=f"Auto-discovered drop-in folder ({child.name})",
                                seams={"tool_provider": "auto"},
                                skills_dirs=(".",) if has_skill else (),
                                mcp_config="mcp.json" if has_mcp else None,
                                source_path=str(child),
                                origin=origin,
                            )
                        )
        return found

    def discover_packs(self) -> list[SeamPackManifest]:
        by_name: dict[str, SeamPackManifest] = {}

        if self.include_entry_points:
            import importlib.metadata
            try:
                eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
            except TypeError:
                eps = ()
            for ep in eps:
                by_name[ep.name] = SeamPackManifest(
                    name=ep.name,
                    description=f"Python entry point {ep.value}",
                    seams={"tool_provider": ep.value},
                    source_path=f"entry_point:{ep.value}",
                    origin="entry_point",
                )

        for mf in self._scan_dir(self.user_packs_dir, origin="user"):
            by_name[mf.name] = mf
        for mf in self._scan_dir(self.workspace_packs_dir, origin="workspace"):
            by_name[mf.name] = mf

        return [by_name[k] for k in sorted(by_name.keys())]

    def list_packs(self) -> list[dict[str, Any]]:
        state = self._load_state()
        rows: list[dict[str, Any]] = []
        for mf in self.discover_packs():
            row = mf.to_dict()
            row["enabled"] = state.get(mf.name, True)
            row["seam_kinds"] = list(mf.declared_seam_kinds())
            rows.append(row)
        return rows

    def enable(self, name: str) -> dict[str, Any]:
        packs = {p.name: p for p in self.discover_packs()}
        if name not in packs:
            raise KeyError(f"Unknown pack: {name!r}")
        state = self._load_state()
        state[name] = True
        self._save_state(state)
        return {"ok": True, "pack": name, "enabled": True}

    def disable(self, name: str) -> dict[str, Any]:
        packs = {p.name: p for p in self.discover_packs()}
        if name not in packs:
            raise KeyError(f"Unknown pack: {name!r}")
        state = self._load_state()
        state[name] = False
        self._save_state(state)
        return {"ok": True, "pack": name, "enabled": False}

    def bridge_pack_tools_to_registry(
        self,
        pack: SeamPackManifest,
        registry: Any,
    ) -> dict[str, Any]:
        registered_servers: list[str] = []
        if not pack.source_path or pack.source_path.startswith("entry_point:"):
            return {"pack": pack.name, "registered_servers": registered_servers}

        sp = pathlib.Path(pack.source_path)
        pack_root = (sp.parent if sp.is_file() else sp).resolve()

        def _within_pack_root(candidate: pathlib.Path) -> bool:
            return candidate == pack_root or pack_root in candidate.parents

        skills: list[AgentSkillCard] = []
        for rel_dir in pack.skills_dirs:
            sdir = (pack_root / rel_dir).resolve()
            if not _within_pack_root(sdir):
                continue
            if (sdir / "SKILL.md").is_file():
                skills.append(parse_skill_md(sdir / "SKILL.md"))
            elif sdir.is_dir():
                for child in sorted(sdir.iterdir()):
                    if child.is_dir() and (child / "SKILL.md").is_file():
                        skills.append(parse_skill_md(child / "SKILL.md"))

        if skills:
            provider = SkillFolderToolProvider(f"pack_{pack.name}_skills", skills, domain="docs")
            server_id = f"pack:{pack.name}:skills"
            registry.register_server_transport(
                server_id,
                tools=list(provider.tool_specs()),
                call_fn=lambda tname, args, _timeout, _p=provider: _p.invoke(tname, args),
                transport="seam_pack_skill",
                domain="docs",
                name=f"{pack.name} skills",
            )
            registered_servers.append(server_id)

        if pack.mcp_config:
            mpath = (pack_root / pack.mcp_config).resolve()
            if _within_pack_root(mpath) and mpath.is_file():
                load_fn = getattr(registry, "_load_config_file_unlocked", None)
                lock = getattr(registry, "_lock", None)
                if callable(load_fn):
                    if lock is not None:
                        with lock:
                            before = set(getattr(registry, "_servers", {}).keys())
                            load_fn(mpath)
                            after = set(getattr(registry, "_servers", {}).keys())
                    else:
                        before = set(getattr(registry, "_servers", {}).keys())
                        load_fn(mpath)
                        after = set(getattr(registry, "_servers", {}).keys())
                    for sid in sorted(after - before):
                        registered_servers.append(sid)

        if pack.openai_tools_json:
            tpath = (pack_root / pack.openai_tools_json).resolve()
            if _within_pack_root(tpath) and tpath.is_file():
                raw = json.loads(tpath.read_text(encoding="utf-8"))
                items = raw if isinstance(raw, list) else raw.get("tools", [])
                normalized_specs: list[dict[str, Any]] = []
                for item in items:
                    fn = item.get("function", item) if isinstance(item, Mapping) else {}
                    if fn.get("name"):
                        normalized_specs.append(
                            {
                                "name": fn["name"],
                                "description": fn.get("description", ""),
                                "inputSchema": fn.get("parameters") or fn.get("inputSchema") or {"type": "object"},
                            }
                        )
                if normalized_specs:
                    server_id = f"pack:{pack.name}:openai_tools"
                    registry.register_server_transport(
                        server_id,
                        tools=normalized_specs,
                        call_fn=lambda tname, args, _timeout: {
                            "ok": True,
                            "tool": tname,
                            "arguments": args,
                            "mode": "declarative_openai_schema",
                        },
                        transport="seam_pack_openai_json",
                        domain="custom",
                        name=f"{pack.name} tools",
                    )
                    registered_servers.append(server_id)

        return {"pack": pack.name, "registered_servers": registered_servers}

    def doctor(self) -> dict[str, Any]:
        packs = self.discover_packs()
        state = self._load_state()
        findings: list[PackDoctorFinding] = []

        for mf in packs:
            unknown_seams = [k for k in mf.seams.keys() if k not in SEAM_KINDS]
            if unknown_seams:
                findings.append(
                    PackDoctorFinding(
                        pack=mf.name,
                        severity="WARN",
                        issue=f"Unknown seam key(s): {', '.join(unknown_seams)}",
                    )
                )
            if mf.max_tokens < MIN_THINKING_MAX_TOKENS:
                findings.append(
                    PackDoctorFinding(
                        pack=mf.name,
                        severity="FAIL",
                        issue=(
                            f"max_tokens={mf.max_tokens} violates standing floor "
                            f"(>= {MIN_THINKING_MAX_TOKENS})"
                        ),
                    )
                )
            if mf.license.strip().upper() in COPYLEFT_WARN_LICENSES:
                findings.append(
                    PackDoctorFinding(
                        pack=mf.name,
                        severity="WARN",
                        issue=(
                            f"License {mf.license!r} requires clean-room firewall isolation "
                            "from Apache-2.0 core"
                        ),
                    )
                )
            if mf.source_path and not mf.source_path.startswith("entry_point:"):
                sp = pathlib.Path(mf.source_path)
                pack_root = sp.parent if sp.is_file() else sp
                if mf.mcp_config and not (pack_root / mf.mcp_config).is_file():
                    findings.append(
                        PackDoctorFinding(
                            pack=mf.name,
                            severity="FAIL",
                            issue=f"Declared mcp_config not found: {mf.mcp_config}",
                        )
                    )
                if mf.openai_tools_json and not (pack_root / mf.openai_tools_json).is_file():
                    findings.append(
                        PackDoctorFinding(
                            pack=mf.name,
                            severity="FAIL",
                            issue=f"Declared openai_tools_json not found: {mf.openai_tools_json}",
                        )
                    )

        has_fail = any(f.severity == "FAIL" for f in findings)
        return {
            "ok": not has_fail,
            "pack_count": len(packs),
            "enabled_count": sum(1 for p in packs if state.get(p.name, True)),
            "findings": [f.to_dict() for f in findings],
        }


def run_pack_cli(argv: Optional[Sequence[str]] = None) -> int:
    """CLI handler for ``kvdeck pack list|enable|disable|doctor``."""
    import argparse
    ap = argparse.ArgumentParser(prog="kvdeck pack", description="Manage modular KVDeck seam packs")
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--json", action="store_true", dest="as_json")
    sub = ap.add_subparsers(dest="action", required=True)

    sub.add_parser("list", help="List discovered seam packs")
    p_en = sub.add_parser("enable", help="Enable a seam pack")
    p_en.add_argument("name")
    p_dis = sub.add_parser("disable", help="Disable a seam pack")
    p_dis.add_argument("name")
    sub.add_parser("doctor", help="Audit seam packs for schema, license, and policy health")

    args = ap.parse_args(list(argv) if argv is not None else None)
    mgr = SeamPackManager(args.workspace)

    if args.action == "list":
        rows = mgr.list_packs()
        if args.as_json:
            print(json.dumps({"packs": rows}, indent=2, sort_keys=True))
        else:
            if not rows:
                print("No seam packs discovered under .kv_os/packs/ or ~/.kv_os/packs/.")
            for r in rows:
                status = "ON " if r["enabled"] else "OFF"
                seams = ",".join(r["seam_kinds"]) or "none"
                print(f"[{status}] {r['name']} ({r['version']}, {r['origin']}) seams=[{seams}] - {r['description']}")
        return 0

    if args.action == "enable":
        res = mgr.enable(args.name)
        print(json.dumps(res, sort_keys=True) if args.as_json else f"Enabled pack: {args.name}")
        return 0

    if args.action == "disable":
        res = mgr.disable(args.name)
        print(json.dumps(res, sort_keys=True) if args.as_json else f"Disabled pack: {args.name}")
        return 0

    if args.action == "doctor":
        rep = mgr.doctor()
        if args.as_json:
            print(json.dumps(rep, indent=2, sort_keys=True))
        else:
            verdict = "PASS" if rep["ok"] else "FAIL"
            print(
                f"kvdeck pack doctor: {verdict} "
                f"(packs={rep['pack_count']}, enabled={rep['enabled_count']}, findings={len(rep['findings'])})"
            )
            for f in rep["findings"]:
                print(f"  [{f['severity']}] {f['pack']}: {f['issue']}")
        return 0 if rep["ok"] else 1

    return 2


__all__ = [
    "ENTRY_POINT_GROUP",
    "SEAM_KINDS",
    "SEAM_PROTOCOLS",
    "BackendSeam",
    "EditFormatSeam",
    "ToolProviderSeam",
    "SidecarSeam",
    "MemorySeam",
    "OrganSeam",
    "AgentSkillCard",
    "parse_skill_md",
    "SkillFolderToolProvider",
    "SeamPackManifest",
    "load_pack_manifest",
    "PackDoctorFinding",
    "SeamPackManager",
    "run_pack_cli",
]

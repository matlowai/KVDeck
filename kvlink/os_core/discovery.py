"""Pure-stdlib upward context discovery (`AGENTS.md`/`CLAUDE.md`), progressive-disclosure
`SKILL.md` indexing, and reusable Markdown prompt templates for `kvlink.os_core`.

Design principles (Pi radical minimalism + KVDeck two-plane cache safety):
  - `discover_context_files()` walks upward from `workspace_root` to the git root
    (or home / filesystem root, capped) and returns `AGENTS.md` / `CLAUDE.md` files
    strictly in root-to-leaf order for inclusion in the immutable `t0` prefix.
  - `discover_skills()` finds `SKILL.md` files under `.kvdeck/skills/`, `.kv_os/skills/`,
    `.agents/skills/` (including ancestor `.agents/skills/` up to git root), and explicit
    paths. `render_skill_index()` emits ONLY a compact progressive-disclosure catalog
    (name + 1-line description + path) — NEVER dumps full skill bodies into `t0`!
  - `discover_prompt_templates()` loads `.md` templates from `.kvdeck/prompts/`,
    `.kv_os/prompts/`, and explicit paths, supporting `$1`, `$2`, `${1:-default}`,
    `$@`, `$ARGUMENTS`, `${@:-default}`, `${@:N}`, `${@:N:L}` substitutions.
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from kvlink.shown_name import shown_name

_CONTEXT_FILENAMES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
_SKILL_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    "target",
    "dist",
    "build",
})

CutText = Callable[[Path], Optional[str]]  # what is left of a file that the person cut something out of. None: nothing was cut


def _whole(_path: Path) -> Optional[str]:
    return None


_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_TEMPLATE_VAR_RE = re.compile(
    r"\$\{(?P<braced>(?:\d+|@)(?::-[^}]*|:\d+(?::\d+)?)?)\}"
    r"|\$(?P<pos>\d+)"
    r"|\$(?P<all>@|ARGUMENTS\b)"
)


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _find_git_root(start: Path, *, max_upward_levels: int = 12) -> Optional[Path]:
    cur = start.resolve()
    for _ in range(max(1, int(max_upward_levels)) + 1):
        if (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _upward_dirs(workspace_root: Path, *, max_upward_levels: int = 8) -> list[Path]:
    """Return directories from root/git-root down to `workspace_root` (root-to-leaf order)."""
    start = workspace_root.resolve()
    home = Path.home().resolve()
    chain: list[Path] = []
    cur = start
    limit = max(0, int(max_upward_levels))
    for depth in range(limit + 1):
        chain.append(cur)
        # Stop right AFTER including git root, home dir, or filesystem root
        if (cur / ".git").exists():
            break
        if cur == home and depth > 0:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    chain.reverse()
    return chain


def _read(path: Path, cut_text: CutText) -> str:
    left = cut_text(path)
    return path.read_text(encoding="utf-8", errors="replace") if left is None else left


@dataclass(frozen=True)
class ContextFile:
    """One discovered `AGENTS.md` or `CLAUDE.md` workspace instruction file."""

    path: Path
    rel_display: str
    filename: str
    content: str
    sha12: str


def discover_context_files(
    workspace_root: str | Path,
    *,
    max_upward_levels: int = 8,
    max_file_bytes: int = 65_536,
    hidden: Callable[[Path], bool] = lambda _path: False,
    cut_text: CutText = _whole,
) -> list[ContextFile]:
    """Walk upward from `workspace_root` to git root (or home/fs root), collecting `AGENTS.md` and `CLAUDE.md` root-to-leaf."""
    ws = Path(workspace_root).resolve()
    dirs = _upward_dirs(ws, max_upward_levels=max_upward_levels)
    found: list[ContextFile] = []
    seen_real: set[Path] = set()

    for d in dirs:
        for fname in _CONTEXT_FILENAMES:
            cand = d / fname
            if not cand.is_file() or hidden(cand):
                continue
            try:
                real = cand.resolve()
            except OSError:
                continue
            if real in seen_real:
                continue
            seen_real.add(real)
            try:
                raw = real.read_bytes()
                if (left := cut_text(real)) is not None:
                    raw = left.encode("utf-8")
            except OSError:
                continue
            if not raw or b"\x00" in raw[:4096]:
                continue
            truncated = False
            if len(raw) > max_file_bytes:
                raw = raw[:max_file_bytes]
                truncated = True
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            if truncated:
                text = text + "\n... [truncated]"
            try:
                rel_disp = real.relative_to(ws).as_posix()
            except ValueError:
                try:
                    rel_disp = os.path.relpath(str(real), str(ws)).replace("\\", "/")
                except ValueError:
                    rel_disp = str(real)
            found.append(
                ContextFile(
                    path=real,
                    rel_display=rel_disp,
                    filename=fname,
                    content=text,
                    sha12=_sha12(text),
                )
            )
    return found


def render_context_files_section(files: Sequence[ContextFile]) -> str:
    """Render discovered `AGENTS.md`/`CLAUDE.md` files for inclusion in immutable `t0`."""
    if not files:
        return ""
    blocks = ["### WORKSPACE CONTEXT FILES (ROOT-TO-LEAF)"]
    for cf in files:
        blocks.append(f"#### {cf.filename} ({shown_name(cf.rel_display)})\n{cf.content}")
    return "\n\n".join(blocks)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Pure-stdlib YAML-subset frontmatter parser returning `(metadata_dict, body_text)`."""
    raw = str(text or "")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    fm_block = m.group(1)
    body = raw[m.end() :]
    meta: dict[str, str] = {}
    current_key: Optional[str] = None
    for raw_line in fm_block.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw_line[:1] in (" ", "\t") and current_key is not None:
            # Simple indented continuation line
            prev = meta.get(current_key, "")
            meta[current_key] = f"{prev} {stripped}".strip() if prev else stripped
            continue
        if ":" not in raw_line:
            current_key = None
            continue
        k, v = raw_line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        elif val in ("|", ">", "|-", ">-"):
            val = ""
        if key:
            meta[key] = val
            current_key = key
    return meta, body


def _parse_bool(val: Optional[str]) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes", "on")


@dataclass(frozen=True)
class SkillEntry:
    """Progressive-disclosure metadata for one `SKILL.md` (body is NEVER baked into `t0`)."""

    name: str
    description: str
    path: Path
    rel_path: str
    disable_model_invocation: bool = False
    source: str = ""


def _scan_skill_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.name == "SKILL.md" else []
    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKILL_SKIP_DIRS)
        if "SKILL.md" in filenames:
            results.append(Path(dirpath) / "SKILL.md")
    return results


def discover_skills(
    workspace_root: str | Path,
    *,
    extra_paths: Sequence[str | Path] = (),
    cut_text: CutText = _whole,
    description_chars: int = 240,
) -> list[SkillEntry]:
    """Discover `SKILL.md` entries under `.kvdeck/skills/`, `.kv_os/skills/`, `.agents/skills/`, and `extra_paths`."""
    ws = Path(workspace_root).resolve()
    search_roots: list[tuple[Path, str]] = [
        (ws / ".kvdeck" / "skills", ".kvdeck/skills"),
        (ws / ".kv_os" / "skills", ".kv_os/skills"),
        (ws / ".agents" / "skills", ".agents/skills"),
    ]
    # Also scan ancestor `.agents/skills/` up to git root (matches Agent Skills spec)
    git_root = _find_git_root(ws)
    if git_root is not None and git_root != ws:
        cur = ws.parent
        while True:
            search_roots.append((cur / ".agents" / "skills", "ancestor:.agents/skills"))
            if cur == git_root or cur.parent == cur:
                break
            cur = cur.parent

    for ep in extra_paths:
        p = Path(ep)
        if not p.is_absolute():
            p = (ws / p).resolve()
        search_roots.append((p, "explicit"))

    entries: list[SkillEntry] = []
    seen_names: set[str] = set()
    seen_files: set[Path] = set()

    for root, src in search_roots:
        for skill_md in _scan_skill_files(root):
            try:
                real = skill_md.resolve()
            except OSError:
                continue
            if real in seen_files:
                continue
            seen_files.add(real)
            try:
                text = _read(real, cut_text)
            except OSError:
                continue
            meta, _body = parse_frontmatter(text)
            desc = " ".join(str(meta.get("description") or "").split()).strip()
            if not desc:
                continue
            name = str(meta.get("name") or real.parent.name).strip()
            if not name:
                continue
            key = name.lower()
            if key in seen_names:
                continue
            seen_names.add(key)
            try:
                rel_p = real.relative_to(ws).as_posix()
            except ValueError:
                rel_p = str(real)
            entries.append(
                SkillEntry(
                    name=name,
                    description=desc[:description_chars],
                    path=real,
                    rel_path=rel_p,
                    disable_model_invocation=_parse_bool(meta.get("disable-model-invocation")),
                    source=src,
                )
            )
    return entries


def render_skill_index(skills: Sequence[SkillEntry]) -> str:
    """Render a compact progressive-disclosure index (name + 1-line description + path ONLY; zero skill bodies)."""
    visible = [s for s in skills if not s.disable_model_invocation]
    if not visible:
        return ""
    lines = [
        "### AVAILABLE SKILLS (progressive disclosure — read SKILL.md only when relevant)",
    ]
    for s in visible:
        one_line = " ".join(s.description.splitlines()).strip()
        lines.append(f"- `{shown_name(s.name)}`: {one_line} (`{shown_name(s.rel_path)}`)")
    return "\n".join(lines)


def load_skill_body(skill: SkillEntry, *, cut_text: CutText = _whole) -> str:
    """Load the full Markdown body of a skill on demand (used by explicit `/skill:<name>` invocation)."""
    text = _read(skill.path, cut_text)
    _meta, body = parse_frontmatter(text)
    return body.strip()


@dataclass(frozen=True)
class PromptTemplate:
    """One reusable Markdown prompt template discovered under `.kvdeck/prompts/` or `.kv_os/prompts/`."""

    name: str
    description: str
    path: Path
    body: str
    argument_hint: str = ""
    source: str = ""


def discover_prompt_templates(
    workspace_root: str | Path,
    *,
    extra_paths: Sequence[str | Path] = (),
    cut_text: CutText = _whole,
) -> dict[str, PromptTemplate]:
    """Discover `.md` prompt templates under `.kvdeck/prompts/`, `.kv_os/prompts/`, and `extra_paths`."""
    ws = Path(workspace_root).resolve()
    search_roots: list[tuple[Path, str]] = [
        (ws / ".kvdeck" / "prompts", ".kvdeck/prompts"),
        (ws / ".kv_os" / "prompts", ".kv_os/prompts"),
    ]
    for ep in extra_paths:
        p = Path(ep)
        if not p.is_absolute():
            p = (ws / p).resolve()
        search_roots.append((p, "explicit"))

    templates: dict[str, PromptTemplate] = {}
    for root, src in search_roots:
        if not root.exists():
            continue
        candidates: list[Path]
        if root.is_file() and root.suffix.lower() == ".md":
            candidates = [root]
        elif root.is_dir():
            candidates = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".md")
        else:
            continue

        for md_file in candidates:
            name = md_file.stem.strip().lower()
            if not name or name in templates:
                continue
            try:
                raw = _read(md_file, cut_text)
            except OSError:
                continue
            meta, body = parse_frontmatter(raw)
            body_clean = body.strip()
            if not body_clean:
                continue
            desc = str(meta.get("description") or "").strip()
            if not desc:
                first_line = next((ln.strip() for ln in body_clean.splitlines() if ln.strip()), "")
                desc = first_line[:120]
            templates[name] = PromptTemplate(
                name=name,
                description=desc,
                path=md_file.resolve(),
                body=body_clean,
                argument_hint=str(meta.get("argument-hint") or "").strip(),
                source=src,
            )
    return templates


def _split_template_args(raw_args: str) -> list[str]:
    text = str(raw_args or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def expand_prompt_template(template: PromptTemplate, raw_args: str = "") -> str:
    """Expand `$1`, `$2`, `${1:-default}`, `$@`, `$ARGUMENTS`, `${@:N[:L]}` in a single pass."""
    args = _split_template_args(raw_args)
    all_joined = " ".join(args)

    def _replace(match: re.Match[str]) -> str:
        braced = match.group("braced")
        if braced is not None:
            if ":-" in braced:
                lhs, default = braced.split(":-", 1)
                if lhs == "@":
                    return all_joined if args else default
                idx = int(lhs)
                if 1 <= idx <= len(args) and args[idx - 1]:
                    return args[idx - 1]
                return default
            if braced.startswith("@:"):
                parts = braced.split(":")
                start = max(1, int(parts[1])) - 1
                if len(parts) >= 3:
                    length = max(0, int(parts[2]))
                    return " ".join(args[start : start + length])
                return " ".join(args[start:])
            if braced == "@":
                return all_joined
            idx = int(braced)
            return args[idx - 1] if 1 <= idx <= len(args) else ""

        pos = match.group("pos")
        if pos is not None:
            idx = int(pos)
            return args[idx - 1] if 1 <= idx <= len(args) else ""

        if match.group("all") is not None:
            return all_joined
        return match.group(0)

    return _TEMPLATE_VAR_RE.sub(_replace, template.body)


__all__ = [
    "ContextFile",
    "PromptTemplate",
    "SkillEntry",
    "discover_context_files",
    "discover_prompt_templates",
    "discover_skills",
    "expand_prompt_template",
    "load_skill_body",
    "parse_frontmatter",
    "render_context_files_section",
    "render_skill_index",
]

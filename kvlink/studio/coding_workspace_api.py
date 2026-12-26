"""KVDeck Studio v2 — Wave E.1 Agent-First Coding Workspace Read-Only APIs.

Provides strictly read-only, path-traversal-guarded helpers for:
  - GET /api/studio/git/summary
  - GET /api/studio/git/diff?path=<relpath>
  - GET /api/studio/overview
  - GET /api/studio/projects/customizations

Zero third-party dependencies, zero git mutations, zero rogue worktrees.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from kvlink import git_safe
from kvlink.shown_name import shown_name

MAX_DIFF_BYTES = 262_144
GIT_TIMEOUT_S = 5.0


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimate (~4 chars/token, floor 1 for non-empty)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def resolve_safe_workspace_path(workspace_root: Path, rel_path: str) -> tuple[str, Path]:
    """Validate a workspace-relative path and block any path traversal or symlink escape.

    Raises ValueError on invalid/escaping paths.
    """
    raw = str(rel_path or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("A non-empty workspace-relative path is required")
    if raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", raw):
        raise ValueError("Absolute paths are not permitted")

    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError("Path traversal ('..') is not permitted")

    root_resolved = Path(workspace_root).resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("Resolved path escapes workspace root") from exc

    rel_clean = "/".join(parts)
    return rel_clean, candidate


def _run_git(workspace_root: Path, args: list[str]) -> tuple[int, str, str]:
    try:
        proc = git_safe.run(workspace_root, *args, timeout=GIT_TIMEOUT_S)
        return proc.returncode, proc.stdout.decode("utf-8", errors="replace"), proc.stderr.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def _is_git_repo(workspace_root: Path) -> bool:
    rc, out, _ = _run_git(workspace_root, ["rev-parse", "--is-inside-work-tree"])
    return rc == 0 and out.strip().lower() == "true"


def _parse_numstat(text: str) -> dict[str, tuple[int, int]]:
    stats: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add_s, del_s = parts[0].strip(), parts[1].strip()
        path_str = parts[-1].strip()
        if not path_str:
            continue
        added = int(add_s) if add_s.isdigit() else 0
        deleted = int(del_s) if del_s.isdigit() else 0
        prev_a, prev_d = stats.get(path_str, (0, 0))
        stats[path_str] = (prev_a + added, prev_d + deleted)
    return stats


def _count_file_lines_safe(file_path: Path) -> int:
    """All lines of a text file, 0 for any other."""
    try:
        if not file_path.is_file():
            return 0
        st = file_path.stat()
        return _lines_in(str(file_path), st.st_size, st.st_mtime_ns)
    except OSError:
        return 0


@lru_cache(maxsize=1024)
def _lines_in(path: str, size: int, mtime_ns: int) -> int:
    """`size`, `mtime_ns`: the page asks again and again, and a file that has not changed is not read again."""
    lines, last = 0, b"\n"
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            if b"\x00" in block:
                return 0
            lines, last = lines + block.count(b"\n"), block[-1:]
    return lines + (last != b"\n")


def get_git_summary(workspace_root: Path) -> dict[str, Any]:
    """Read-only git status + numstat summary with graceful non-git fallback."""
    root = Path(workspace_root).resolve()
    if not root.exists() or not _is_git_repo(root):
        return {
            "ok": True,
            "is_git_repo": False,
            "branch": "",
            "files_changed": 0,
            "insertions": 0,
            "deletions": 0,
            "files": [],
        }

    _, inside, _ = _run_git(root, ["rev-parse", "--show-prefix"])  # Git names files from the top of its folder, and the project may lie below
    inside = inside.strip()
    _, branch_out, _ = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch_out.strip() or "HEAD"

    rc_st, st_out, _ = _run_git(root, ["status", "--porcelain=v1", "-uall"])
    if rc_st != 0:
        return {
            "ok": True,
            "is_git_repo": False,
            "branch": "",
            "files_changed": 0,
            "insertions": 0,
            "deletions": 0,
            "files": [],
        }

    _, diff_unstaged, _ = _run_git(root, ["diff", "--numstat"])
    _, diff_staged, _ = _run_git(root, ["diff", "--cached", "--numstat"])
    numstat = _parse_numstat(diff_unstaged)
    for fpath, (a, d) in _parse_numstat(diff_staged).items():
        pa, pd = numstat.get(fpath, (0, 0))
        numstat[fpath] = (pa + a, pd + d)

    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_line in st_out.splitlines():
        if len(raw_line) < 4:
            continue
        xy = raw_line[:2]
        path_part = raw_line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        if path_part.startswith('"') and path_part.endswith('"'):
            path_part = path_part[1:-1]
        if not path_part or path_part in seen:
            continue
        seen.add(path_part)
        added, deleted = numstat.get(path_part, (0, 0))
        if not path_part.startswith(inside) or path_part.startswith(f"{inside}.kvstudio/"):
            continue  # not of this project, or KVDeck's own
        path_part = path_part[len(inside):]

        status_code = "??" if xy == "??" else (xy.strip() or "M")
        if status_code == "??" and added == 0 and deleted == 0:
            try:
                _, safe_p = resolve_safe_workspace_path(root, path_part)
                added = _count_file_lines_safe(safe_p)
            except ValueError:
                added = 0

        files.append(
            {
                "path": path_part,
                "added": int(added),
                "deleted": int(deleted),
                "status": status_code,
            }
        )

    files.sort(key=lambda item: item["path"])
    total_ins = sum(int(f["added"]) for f in files)
    total_del = sum(int(f["deleted"]) for f in files)
    return {
        "ok": True,
        "is_git_repo": True,
        "branch": branch,
        "files_changed": len(files),
        "insertions": total_ins,
        "deletions": total_del,
        "files": files,
    }


def get_git_before(workspace_root: Path, rel_path: str) -> dict[str, Any]:
    """A file as it was committed last and as it is now, for the person. None: there is none, or it is no text."""
    root = Path(workspace_root).resolve()
    name, place = resolve_safe_workspace_path(root, rel_path)
    out: dict[str, Any] = {"ok": True, "before": None, "now": None}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        got = git_safe.run(root, "show", f"HEAD:./{name}", timeout=GIT_TIMEOUT_S)
        if got.returncode == 0 and b"\0" not in got.stdout[:4096]:
            out["before"] = got.stdout.decode("utf-8", errors="replace")
    with contextlib.suppress(OSError):
        raw = place.read_bytes()
        out["now"] = None if b"\0" in raw[:4096] else raw.decode("utf-8", errors="replace")
    return out


def get_git_file_diff(
    workspace_root: Path,
    rel_path: str,
    *,
    max_bytes: int = MAX_DIFF_BYTES,
) -> dict[str, Any]:
    """Read-only unified diff for a specific workspace-relative file."""
    root = Path(workspace_root).resolve()
    clean_rel, abs_path = resolve_safe_workspace_path(root, rel_path)

    if not _is_git_repo(root):
        return {
            "ok": True,
            "is_git_repo": False,
            "path": clean_rel,
            "status": "",
            "added": 0,
            "deleted": 0,
            "diff": "",
            "is_untracked": False,
            "truncated": False,
        }

    # Check if tracked or untracked
    rc_ls, ls_out, _ = _run_git(root, ["ls-files", "--", clean_rel])
    is_tracked = rc_ls == 0 and bool(ls_out.strip())

    diff_text = ""
    is_untracked = False
    status = "M"

    if is_tracked:
        rc_head, _, _ = _run_git(root, ["rev-parse", "--verify", "HEAD"])
        if rc_head == 0:
            rc_diff, diff_text, why = _run_git(root, ["diff", "HEAD", "--", clean_rel])
            if rc_diff and "lazy fetching disabled" in why:
                diff_text = "The last committed version of this file is not on this computer, because this is a partial clone. So there is nothing to compare with.\n"
        if not diff_text:
            _, diff_text, _ = _run_git(root, ["diff", "--", clean_rel])
        if not diff_text:
            _, diff_text, _ = _run_git(root, ["diff", "--cached", "--", clean_rel])
    elif abs_path.is_file():
        is_untracked = True
        status = "??"
        raw = abs_path.read_bytes()[:max_bytes]
        if b"\x00" in raw:
            diff_text = f"--- /dev/null\n+++ b/{clean_rel}\n@@ -0,0 +0,0 @@\n[Binary file: {len(raw)} bytes]\n"
        else:
            lines = raw.decode("utf-8", errors="replace").splitlines()
            header = f"--- /dev/null\n+++ b/{clean_rel}\n@@ -0,0 +1,{len(lines)} @@\n"
            diff_text = header + "\n".join(f"+{ln}" for ln in lines) + ("\n" if lines else "")
    else:
        status = "D"

    truncated = False
    raw_diff_bytes = diff_text.encode("utf-8")
    if len(raw_diff_bytes) > max_bytes:
        diff_text = raw_diff_bytes[:max_bytes].decode("utf-8", errors="ignore") + "\n... [diff truncated]\n"
        truncated = True

    added = 0
    deleted = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            continue
        if ln.startswith("+"):
            added += 1
        elif ln.startswith("-"):
            deleted += 1

    return {
        "ok": True,
        "is_git_repo": True,
        "path": clean_rel,
        "status": status,
        "added": added,
        "deleted": deleted,
        "diff": diff_text,
        "is_untracked": is_untracked,
        "truncated": truncated,
    }


_OVERVIEW_FILE_COUNT_CACHE: dict[tuple[str, str, str], tuple[float, int]] = {}
_OVERVIEW_FILE_COUNT_TTL_S = 10.0


def _count_workspace_files_fast(
    kernel: Any,
    ws_root: Path,
    *,
    actor: str = "human",
    view: Any = None,
) -> int:
    """Fast TTL-cached guardrail-aware file count without reading/hashing every file."""
    view_key = str(getattr(view, "view_id", "") or "")
    cache_key = (str(ws_root), str(actor), view_key)
    now = time.monotonic()
    cached = _OVERVIEW_FILE_COUNT_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _OVERVIEW_FILE_COUNT_TTL_S:
        return cached[1]
    count = 0
    try:
        try:
            files = kernel.list_files(prefix="", actor=actor, view=view, include_hashes=False)
        except TypeError:
            files = kernel.list_files(prefix="", actor=actor, view=view)
        count = len(files)
    except Exception:
        count = 0
    _OVERVIEW_FILE_COUNT_CACHE[cache_key] = (now, count)
    return count


def build_overview_snapshot(
    kernel: Any,
    *,
    server: Any = None,
    view: Any = None,
) -> dict[str, Any]:
    """Assemble live Overview HUD snapshot combining git, files, plugins, subagents & tasks."""
    ws_root = Path(kernel.workspace_root).resolve()
    git_summary = get_git_summary(ws_root)

    actor = getattr(view, "principal", "human") if view is not None else "human"
    file_count = _count_workspace_files_fast(kernel, ws_root, actor=actor, view=view)

    webmcp_tools = getattr(kernel, "webmcp_tools", {}) or {}
    mcp_servers: list[dict[str, Any]] = []
    if hasattr(kernel, "mcp_client"):
        try:
            mcp_servers = list(kernel.mcp_client.list_servers() or [])
        except Exception:
            mcp_servers = []
    skins_list = kernel.discover_skins()

    plugin_items: list[dict[str, Any]] = []
    for name in sorted(webmcp_tools.keys()):
        plugin_items.append({"name": str(name), "kind": "webmcp", "status": "ready"})
    for srv in mcp_servers:
        if isinstance(srv, dict):
            plugin_items.append(
                {
                    "name": str(srv.get("name") or srv.get("id") or "mcp"),
                    "kind": "mcp",
                    "status": str(srv.get("status") or "configured"),
                }
            )

    subagent_items: list[dict[str, Any]] = []
    bg_tasks: list[dict[str, Any]] = []

    sidecar = getattr(server, "sidecar_orchestrator", None) if server is not None else None
    if sidecar is not None and hasattr(sidecar, "get_status"):
        try:
            sc_status = sidecar.get_status() or {}
            for role, info in (sc_status.get("workers") or {}).items():
                if isinstance(info, dict):
                    subagent_items.append(
                        {
                            "id": str(role),
                            "name": str(info.get("name") or role),
                            "status": str(info.get("status") or "idle"),
                            "model": str(info.get("model") or ""),
                        }
                    )
            for job in sc_status.get("jobs") or []:
                if isinstance(job, dict):
                    bg_tasks.append(
                        {
                            "id": str(job.get("id") or ""),
                            "label": str(job.get("label") or job.get("kind") or "sidecar_job"),
                            "status": str(job.get("status") or "running"),
                        }
                    )
        except Exception:
            pass

    # Include any kernel-tracked background tasks / swarm lanes / coding agent state
    for attr_name in ("background_tasks", "active_jobs"):
        raw_jobs = getattr(kernel, attr_name, None)
        if isinstance(raw_jobs, dict):
            for jid, jinfo in raw_jobs.items():
                if isinstance(jinfo, dict):
                    bg_tasks.append(
                        {
                            "id": str(jid),
                            "label": str(jinfo.get("label") or jinfo.get("name") or jid),
                            "status": str(jinfo.get("status") or "running"),
                        }
                    )
        elif isinstance(raw_jobs, list):
            for jinfo in raw_jobs:
                if isinstance(jinfo, dict):
                    bg_tasks.append(
                        {
                            "id": str(jinfo.get("id") or ""),
                            "label": str(jinfo.get("label") or jinfo.get("name") or "task"),
                            "status": str(jinfo.get("status") or "running"),
                        }
                    )

    active_bricks = list(getattr(kernel, "active_bricks", None) or [])
    recent_logs: list[dict[str, Any]] = []
    if view is None or view.principal == "human":  # it names files that are hidden from models
        for row in kernel.guardrails.recent_audit(limit=24):
            why = f": {row['reason']}" if row.get("reason") else ""
            recent_logs.append({
                "ts": row.get("ts") or "", "kind": str(row.get("event") or "audit"),
                "message": f"{shown_name(row.get('target') or '')} ({row.get('decision')}, {row.get('actor')}{why})",
            })
    idle = work.line() if (work := getattr(kernel, "idle_work", None)) else ""
    if getattr(kernel, "_to_store", False) and (left := len(kernel._not_stored())):
        idle = "; ".join(filter(None, [f"{left} changed file{'s are' if left > 1 else ' is'} still to be stored on the model server", idle]))

    running_tasks = [t for t in bg_tasks if str(t.get("status", "")).lower() in ("running", "active", "pending")]
    active_subagents = [s for s in subagent_items if str(s.get("status", "")).lower() in ("running", "active", "busy")]

    return {
        "ok": True,
        "git": git_summary,
        "workspace": {
            "root": str(ws_root),
            "name": ws_root.name or "workspace",
            "file_count": file_count,
            "active_bricks": len(active_bricks),
            "idle_work": idle,
        },
        "plugins": {
            "count": len(plugin_items),
            "webmcp_count": len(webmcp_tools),
            "mcp_servers_count": len(mcp_servers),
            "skins_count": len(skins_list),
            "items": plugin_items[:40],
        },
        "subagents": {
            "count": len(subagent_items),
            "active_count": len(active_subagents),
            "items": subagent_items[:32],
        },
        "background_tasks": {
            "count": len(bg_tasks),
            "running_count": len(running_tasks),
            "items": bg_tasks[:32],
        },
        "terminal": {
            "recent_logs": recent_logs[-24:],
        },
    }


def _parse_skill_frontmatter(text: str, fallback_name: str) -> tuple[str, str]:
    name = fallback_name
    desc = ""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm = parts[1]
            m_name = re.search(r"^\s*name\s*:\s*(.+)$", fm, flags=re.MULTILINE)
            m_desc = re.search(r"^\s*description\s*:\s*(.+)$", fm, flags=re.MULTILINE)
            if m_name:
                name = m_name.group(1).strip().strip("'\"")
            if m_desc:
                desc = m_desc.group(1).strip().strip("'\"")
    if not desc:
        for ln in text.splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and not s.startswith("---"):
                desc = s[:180]
                break
    return name, desc


def _scan_skill_dir(base_dir: Path, scope: str, mounted_paths: set[str], seen_paths: set[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not base_dir.is_dir():
        return items
    try:
        children = sorted(base_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return items
    for child in children:
        skill_md = child / "SKILL.md" if child.is_dir() else (child if child.name == "SKILL.md" else None)
        if skill_md is None or not skill_md.is_file():
            continue
        try:
            resolved = str(skill_md.resolve())
        except OSError:
            continue
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        try:
            text = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        name, desc = _parse_skill_frontmatter(text, child.name if child.is_dir() else skill_md.parent.name)
        toks = estimate_tokens(text)
        items.append(
            {
                "id": f"{scope.lower()}:{name}",
                "name": name,
                "description": desc,
                "path": resolved,
                "scope": scope,
                "bytes": len(text.encode("utf-8")),
                "est_tokens": toks,
                "mounted": resolved in mounted_paths or name in mounted_paths,
            }
        )
    return items


def scan_project_customizations(
    workspace_root: Path,
    *,
    tool_registry: Any = None,
    extra_global_skill_dirs: Optional[list[Path]] = None,
    context_window: int = 262_144,
    active_bricks: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Scan project rules (AGENTS.md, .kvcore/) and SKILL.md / Seam Packs with token budgets."""
    root = Path(workspace_root).resolve()
    mounted_paths: set[str] = set()
    for b in active_bricks or []:
        if isinstance(b, dict):
            if b.get("file"):
                mounted_paths.add(str(b["file"]))
            if b.get("name"):
                mounted_paths.add(str(b["name"]))

    rules: list[dict[str, Any]] = []
    seen_rules: set[str] = set()

    # Always-checked workspace rule files
    for candidate_rel in ("AGENTS.md", "CLAUDE.md", ".cursorrules", ".kvdeck/rules.md"):
        p = root / candidate_rel
        if p.is_file():
            res = str(p.resolve())
            if res in seen_rules:
                continue
            seen_rules.add(res)
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rules.append(
                {
                    "name": candidate_rel,
                    "path": candidate_rel,
                    "scope": "Project",
                    "bytes": len(text.encode("utf-8")),
                    "est_tokens": estimate_tokens(text),
                    "mounted": True,
                }
            )

    # Scan .kvcore/ files if present in workspace
    kvcore_dir = root / ".kvcore"
    if kvcore_dir.is_dir():
        for p in sorted(kvcore_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".md", ".json", ".txt", ".yaml", ".yml"):
                continue
            res = str(p.resolve())
            if res in seen_rules:
                continue
            seen_rules.add(res)
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
                rel = str(p.relative_to(root)).replace("\\", "/")
            except (OSError, ValueError):
                continue
            rules.append(
                {
                    "name": rel,
                    "path": rel,
                    "scope": "Project",
                    "bytes": len(text.encode("utf-8")),
                    "est_tokens": estimate_tokens(text),
                    "mounted": True,
                }
            )

    skills: list[dict[str, Any]] = []
    seen_skills: set[str] = set()

    # Project-scoped SKILL.md / Seam Packs
    for proj_dir in (
        root / "skills",
        root / ".agents" / "skills",
        root / ".kvdeck" / "packs",
        root / ".kvdeck" / "skills",
    ):
        skills.extend(_scan_skill_dir(proj_dir, "Project", mounted_paths, seen_skills))

    # Global-scoped SKILL.md directories
    if extra_global_skill_dirs is not None:
        global_dirs = [Path(d) for d in extra_global_skill_dirs]
    else:
        home = Path.home()
        global_dirs = [
            home / ".gemini" / "config" / "skills",
            home / ".agents" / "skills",
        ]
    for gdir in global_dirs:
        skills.extend(_scan_skill_dir(gdir, "Global", mounted_paths, seen_skills))

    # Merge any tool_registry discovered skills/rules not already collected
    if tool_registry is not None and hasattr(tool_registry, "list_skills_and_rules"):
        try:
            tool_registry.refresh_skills_and_rules()
            reg = tool_registry.list_skills_and_rules() or {}
            for sk in reg.get("skills") or []:
                if not isinstance(sk, dict):
                    continue
                sp = str(sk.get("path") or "")
                try:
                    sp_res = str((root / sp).resolve()) if sp and not Path(sp).is_absolute() else str(Path(sp).resolve())
                except OSError:
                    sp_res = sp
                if sp_res in seen_skills:
                    continue
                seen_skills.add(sp_res)
                skills.append(
                    {
                        "id": f"project:{sk.get('name') or sp}",
                        "name": str(sk.get("name") or sp),
                        "description": str(sk.get("description") or ""),
                        "path": sp,
                        "scope": "Project",
                        "bytes": int(sk.get("bytes") or 0),
                        "est_tokens": int(sk.get("est_tokens") or 0),
                        "mounted": bool(sk.get("mounted")),
                    }
                )
        except Exception:
            pass

    skills.sort(key=lambda item: (0 if item["scope"] == "Project" else 1, item["name"].lower()))

    rules_tokens = sum(int(r["est_tokens"]) for r in rules)
    skills_total_tokens = sum(int(s["est_tokens"]) for s in skills)
    skills_loaded_tokens = sum(int(s["est_tokens"]) for s in skills if s.get("mounted"))
    # T0 Seam-Pack savings: tokens NOT injected eagerly into every prompt because packs stay lazy/on-demand
    t0_savings_tokens = max(0, skills_total_tokens - skills_loaded_tokens)
    denom = rules_tokens + skills_total_tokens
    t0_savings_pct = round((t0_savings_tokens / denom) * 100.0, 1) if denom > 0 else 0.0

    projects = [
        {
            "id": root.name or "workspace",
            "name": root.name or "workspace",
            "path": str(root),
            "rules_count": len(rules),
            "skills_count": sum(1 for s in skills if s["scope"] == "Project"),
            "active": True,
        }
    ]

    return {
        "ok": True,
        "workspace_name": root.name or "workspace",
        "workspace_root": str(root),
        "budget": {
            "rules_tokens": rules_tokens,
            "skills_total_tokens": skills_total_tokens,
            "skills_loaded_tokens": skills_loaded_tokens,
            "t0_savings_tokens": t0_savings_tokens,
            "t0_savings_pct": t0_savings_pct,
            "context_window": int(context_window or 262_144),
        },
        "rules": rules,
        "skills": skills,
        "projects": projects,
    }

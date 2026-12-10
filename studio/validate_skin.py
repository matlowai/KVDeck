#!/usr/bin/env python3
"""Validate a KVLink Studio Skin package (module OR sandboxed iframe microfrontend).

Usage:
  python3 studio/validate_skin.py studio/skins/code_ide
  python3 studio/validate_skin.py studio/skins/chronicler
  python3 studio/validate_skin.py studio/skins/graph_explorer
  python3 studio/validate_skin.py studio/skins/_template
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

RESERVED_NAMESPACES = {"studio", "fs", "kernel", "guardrails", "catalog"}
IFRAME_RESERVED_NAMESPACES = RESERVED_NAMESPACES | {"ui", "kv"}
TRUSTED_BUILTIN_KV_TOOLS = {"kv.highlight_pages"}
REQUIRED_BASE_KEYS = ("id", "name", "version")
_EXTERNAL_URL_RE = re.compile(r"https?://", re.I)


def validate_skin_dir(skin_dir: Path) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not skin_dir.exists() or not skin_dir.is_dir():
        return False, [f"Skin directory does not exist: {skin_dir}"], warnings

    manifest_path = skin_dir / "manifest.json"
    if not manifest_path.exists():
        errors.append("Missing required manifest.json")
        return False, errors, warnings

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as e:
        errors.append(f"Invalid manifest.json JSON: {e}")
        return False, errors, warnings

    if not isinstance(manifest, dict):
        errors.append("manifest.json must be a JSON object")
        return False, errors, warnings

    for key in REQUIRED_BASE_KEYS:
        if key not in manifest or not str(manifest.get(key) or "").strip():
            errors.append(f"manifest.json missing required field '{key}'")

    sid = str(manifest.get("id") or "")
    if not re.match(r"^[a-z0-9][a-z0-9_-]{1,39}$", sid):
        errors.append(f"Invalid skin id '{sid}' (must match ^[a-z0-9][a-z0-9_-]{{1,39}}$)")

    raw_runtime = manifest.get("runtime")
    raw_isolation = manifest.get("isolation")
    if raw_runtime is None and raw_isolation is None:
        errors.append("manifest.json must declare 'runtime' or 'isolation' ('module' or 'iframe')")
        mode = "module"
    else:
        if raw_runtime is not None and raw_runtime not in ("module", "iframe"):
            errors.append(f"manifest.runtime must be 'module' or 'iframe' (got {raw_runtime!r})")
        if raw_isolation is not None and raw_isolation not in ("module", "iframe"):
            errors.append(f"manifest.isolation must be 'module' or 'iframe' (got {raw_isolation!r})")
        if raw_runtime and raw_isolation and raw_runtime != raw_isolation:
            errors.append(f"manifest.runtime ({raw_runtime!r}) conflicts with manifest.isolation ({raw_isolation!r})")
        mode = raw_runtime or raw_isolation or "module"

    # Validate tabs (accepts `slots.workbench_tabs` OR top-level `tabs`)
    slots = manifest.get("slots") if isinstance(manifest.get("slots"), dict) else {}
    tabs = slots.get("workbench_tabs") if isinstance(slots.get("workbench_tabs"), list) else manifest.get("tabs")
    if not isinstance(tabs, list) or not tabs:
        errors.append("manifest must define a non-empty 'slots.workbench_tabs' or 'tabs' list")
    else:
        seen_tabs: set[str] = set()
        for t in tabs:
            if not isinstance(t, dict) or not t.get("id") or not t.get("label"):
                errors.append(f"Each workbench tab requires 'id' and 'label': {t!r}")
            elif t["id"] in seen_tabs:
                errors.append(f"Duplicate workbench tab id: {t['id']}")
            else:
                seen_tabs.add(t["id"])

    # Validate WebMCP namespace declaration
    raw_ns = manifest.get("webmcp_namespaces") or manifest.get("webmcp_namespace")
    namespaces: list[str] = []
    if isinstance(raw_ns, str) and raw_ns.strip():
        namespaces = [raw_ns.strip()]
    elif isinstance(raw_ns, list):
        namespaces = [str(x).strip() for x in raw_ns if str(x).strip()]
    if not namespaces:
        warnings.append("No webmcp_namespace declared (skin will not be able to register WebMCP tools)")

    for ns in namespaces:
        if mode == "iframe":
            if ns in IFRAME_RESERVED_NAMESPACES:
                errors.append(f"Iframe skin cannot claim reserved namespace '{ns}'")
        else:
            if ns in RESERVED_NAMESPACES:
                errors.append(f"Skin cannot claim reserved kernel namespace '{ns}'")

    # Check entry files by runtime mode
    if mode == "module":
        entry_name = str(manifest.get("entry") or "skin.js")
        styles_name = str(manifest.get("styles") or "styles.css")
        skin_js = skin_dir / entry_name
        styles_css = skin_dir / styles_name
        if not skin_js.exists():
            errors.append(f"Missing {entry_name} for module skin")
        else:
            js_src = skin_js.read_text(encoding="utf-8", errors="replace")
            if "export" not in js_src or "mount" not in js_src:
                errors.append(f"{entry_name} must export a `mount(sdk, container, ctx)` function")
            if "__STUDIO_HUMAN_TOKEN__" in js_src:
                errors.append(f"{entry_name} must NEVER reference __STUDIO_HUMAN_TOKEN__")
            if "window.prompt(" in js_src:
                errors.append(f"{entry_name} must use accessible modal dialogs instead of blocking window.prompt()")
            for m_if in re.finditer(r"<iframe\b([^>]*)>", js_src, re.I):
                if not re.search(r"\btitle\s*=", m_if.group(1), re.I):
                    errors.append(f"{entry_name} contains <iframe> missing accessible title='...' attribute (WCAG 4.1.2)")
            for m in re.finditer(r'registerTool\s*\(\s*\{[^}]*?name\s*:\s*["\']([^"\']+)["\']', js_src, re.S):
                tname = m.group(1)
                tns = tname.split(".", 1)[0] if "." in tname else ""
                if namespaces and tns not in namespaces:
                    errors.append(f"Tool '{tname}' in {entry_name} is outside declared webmcp_namespace {namespaces}")
                if tns == "kv" and tname not in TRUSTED_BUILTIN_KV_TOOLS:
                    errors.append(
                        f"Tool '{tname}' uses reserved 'kv.*' namespace "
                        f"(only {sorted(TRUSTED_BUILTIN_KV_TOOLS)} allowed for built-in module skins)"
                    )
            if shutil.which("node"):
                proc = subprocess.run(["node", "--check", str(skin_js)], capture_output=True, text=True)
                if proc.returncode != 0:
                    errors.append(f"node --check failed on {entry_name}: {proc.stderr.strip()}")
        if not styles_css.exists():
            warnings.append(f"Missing {styles_name}")
        else:
            css_src = styles_css.read_text(encoding="utf-8", errors="replace")
            if re.search(r"\boutline\s*:\s*none\b", css_src, re.I) and ":focus-visible" not in css_src:
                errors.append(f"{styles_name} uses 'outline: none' without :focus-visible recovery (WCAG 2.4.7)")
    else:
        raw_entry = str(manifest.get("iframe_entry") or "").strip()
        if not raw_entry:
            errors.append("Iframe skin manifest MUST declare non-empty 'iframe_entry' (e.g. 'index.html')")
        else:
            skin_root = skin_dir.resolve()
            entry = (skin_dir / raw_entry).resolve()
            if not entry.is_relative_to(skin_root):
                errors.append(f"iframe_entry escapes skin directory: {raw_entry}")
            elif not entry.exists() or not entry.is_file():
                errors.append(f"Missing iframe_entry file: {raw_entry}")
            else:
                html_src = entry.read_text(encoding="utf-8", errors="replace")
                if "__STUDIO_HUMAN_TOKEN__" in html_src:
                    errors.append(f"{raw_entry} must NEVER reference __STUDIO_HUMAN_TOKEN__")
                if _EXTERNAL_URL_RE.search(html_src):
                    errors.append(
                        f"{raw_entry} contains external http(s):// URL or CDN beacon "
                        "(sandboxed iframe skins run under connect-src 'none' and must be self-contained)"
                    )
                for m in re.finditer(r'webmcp\.registerTool["\']\s*,\s*\{[\s\S]*?name\s*:\s*["\']([^"\']+)["\']', html_src):
                    tname = m.group(1)
                    tns = tname.split(".", 1)[0] if "." in tname else ""
                    if tns in IFRAME_RESERVED_NAMESPACES:
                        errors.append(f"Iframe tool '{tname}' uses reserved namespace '{tns}'")
                    elif namespaces and tns not in namespaces:
                        errors.append(f"Iframe tool '{tname}' is outside declared webmcp_namespace {namespaces}")

    return len(errors) == 0, errors, warnings


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python3 studio/validate_skin.py <skin_dir> [<skin_dir> ...]")
        return 2
    all_ok = True
    for raw in argv[1:]:
        p = Path(raw)
        ok, errs, warns = validate_skin_dir(p)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {p}")
        for w in warns:
            print(f"  WARN: {w}")
        for e in errs:
            print(f"  ERROR: {e}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

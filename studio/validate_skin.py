#!/usr/bin/env python3
"""Validate a KVLink Studio Skin package (`manifest.json`, `skin.js`, `styles.css`, WebMCP namespaces).

Usage:
  python3 studio/validate_skin.py studio/skins/code_ide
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
TRUSTED_BUILTIN_KV_TOOLS = {"kv.highlight_pages"}
REQUIRED_MANIFEST_KEYS = ("id", "name", "version", "isolation", "description", "slots")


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

    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            errors.append(f"manifest.json missing required field '{key}'")

    sid = str(manifest.get("id") or "")
    if not re.match(r"^[a-z0-9][a-z0-9_-]{1,39}$", sid):
        errors.append(f"Invalid skin id '{sid}' (must match ^[a-z0-9][a-z0-9_-]{{1,39}}$)")

    isolation = manifest.get("isolation")
    if isolation not in ("module", "iframe"):
        errors.append(f"manifest.isolation must be 'module' or 'iframe' (got {isolation!r})")

    slots = manifest.get("slots") or {}
    tabs = slots.get("workbench_tabs")
    if not isinstance(tabs, list) or not tabs:
        errors.append("manifest.slots.workbench_tabs must be a non-empty list")
    else:
        seen_tabs: set[str] = set()
        for t in tabs:
            if not isinstance(t, dict) or not t.get("id") or not t.get("label"):
                errors.append(f"Each workbench_tab requires 'id' and 'label': {t!r}")
            elif t["id"] in seen_tabs:
                errors.append(f"Duplicate workbench_tab id: {t['id']}")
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
        if ns in RESERVED_NAMESPACES:
            errors.append(f"Skin cannot claim reserved kernel namespace '{ns}'")
        if ns == "kv" and isolation != "module":
            errors.append("External/iframe skins cannot claim reserved kernel namespace 'kv'")

    # Check entry files
    if isolation == "module":
        skin_js = skin_dir / "skin.js"
        styles_css = skin_dir / "styles.css"
        if not skin_js.exists():
            errors.append("Missing skin.js for module skin")
        else:
            js_src = skin_js.read_text(encoding="utf-8", errors="replace")
            if "export" not in js_src or "mount" not in js_src:
                errors.append("skin.js must export a `mount(sdk, container, ctx)` function")
            if "__STUDIO_HUMAN_TOKEN__" in js_src:
                errors.append("skin.js must NEVER reference __STUDIO_HUMAN_TOKEN__")
            # Check registered tool names stay within declared namespaces
            for m in re.finditer(r'registerTool\s*\(\s*\{[^}]*?name\s*:\s*["\']([^"\']+)["\']', js_src, re.S):
                tname = m.group(1)
                tns = tname.split(".", 1)[0] if "." in tname else ""
                if namespaces and tns not in namespaces:
                    errors.append(f"Tool '{tname}' in skin.js is outside declared webmcp_namespace {namespaces}")
                if tns == "kv" and tname not in TRUSTED_BUILTIN_KV_TOOLS:
                    errors.append(f"Tool '{tname}' uses reserved 'kv.*' namespace (only {sorted(TRUSTED_BUILTIN_KV_TOOLS)} allowed for built-in module skins)")
            if shutil.which("node"):
                proc = subprocess.run(["node", "--check", str(skin_js)], capture_output=True, text=True)
                if proc.returncode != 0:
                    errors.append(f"node --check failed on skin.js: {proc.stderr.strip()}")
        if not styles_css.exists():
            warnings.append("Missing styles.css")
    else:
        entry = skin_dir / str(manifest.get("iframe_entry") or "preview.html")
        if not entry.exists():
            errors.append(f"Missing iframe entry file: {entry.name}")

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

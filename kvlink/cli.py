"""KVDeck CLI (`python3 -m kvlink`) for Pinned Read-Only KVB3 Libraries & KVB Containers.

Provides 100% manifest parity with KVDeck Studio's Pinned Read-Only Library manifest manager
(`<state_dir>/pinned_libraries_<ws_sha>.json`, `index_state="manifest_pinned"`, live `source_sha256` drift
checks, Auto Active Spill = OFF, plus direct `/v1/kv/register_kvb3` binary registration on Helios & llama.cpp)
and fail-closed binary `.kvb3` inspection, CRC32C/identity verification, and `kvb1 -> kvb3` conversion.

Usage:
    python3 -m kvlink library list     [--workspace PATH] [--state-dir PATH] [--json]
    python3 -m kvlink library pin      --name NAME --paths P1 [P2 ...] --confirm-one-time-write [...]
    python3 -m kvlink library verify   [PACK_ID] [--kvb PATH] [--model-id ...] [--json]
    python3 -m kvlink library register --brick-id ID --kvb PATH [--backend URL] [...]
    python3 -m kvlink library unpin    PACK_ID [--workspace PATH] [--state-dir PATH] [--json]

    python3 -m kvlink kvb inspect    PATH [--json]
    python3 -m kvlink kvb verify     PATH [--model-id ...] [--primer-hash ...] [--params-hash ...] [--json]
    python3 -m kvlink kvb convert    SRC_KVB1 DST_KVB3 [--model-id ...] [--primer-hash ...] [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .kvb_format import (
    KvbFormatError,
    KvbIdentity,
    KvbIdentityError,
    KvbSectionKind,
    detect_kvb_format,
    find_contiguous_idx_k_range,
    hash_identity_tag,
    kvb1_to_kvb3,
    read_kvb1,
    read_kvb3,
)

# Exact match with kvlink.studio.kernel.ALLOWED_TEXT_EXTS
ALLOWED_TEXT_EXTS: frozenset[str] = frozenset({
    ".py", ".md", ".markdown", ".txt", ".json", ".toml", ".yaml", ".yml",
    ".js", ".mjs", ".ts", ".tsx", ".jsx", ".css", ".html", ".htm",
    ".rs", ".sh", ".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".sql", ".svg",
})
_IGNORED_DIR_NAMES: frozenset[str] = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})


def resolve_state_dir(state_dir: Optional[str | Path] = None) -> Path:
    if state_dir is not None:
        p = Path(state_dir).resolve(strict=False)
    elif os.environ.get("KVLINK_STATE_DIR"):
        p = Path(os.environ["KVLINK_STATE_DIR"]).resolve(strict=False)
    else:
        p = Path.home() / ".local" / "state" / "kvlink"
    try:
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "kvlink_studio_state"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def pinned_libraries_manifest_path(workspace: str | Path, state_dir: Optional[str | Path] = None) -> Path:
    ws_root = Path(workspace).resolve(strict=False)
    ws_sha = hashlib.sha256(str(ws_root).encode("utf-8")).hexdigest()[:12]
    return resolve_state_dir(state_dir) / f"pinned_libraries_{ws_sha}.json"


def expand_and_hash_library_paths(
    workspace: str | Path,
    raw_paths: Sequence[str],
    *,
    kv_type: str = "q8_0",
    max_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve & hash static workspace files/folders identically to `StudioKernel._expand_and_hash_library_paths`."""
    ws_root = Path(workspace).resolve(strict=False)
    if not raw_paths:
        raise ValueError("At least one workspace file or directory path is required")
    seen: set[str] = set()
    resolved_files: List[Tuple[str, Path]] = []

    for raw in raw_paths:
        s = str(raw or "").strip().strip("/")
        if not s:
            continue
        p_cand = (ws_root / s).resolve(strict=False)
        if not p_cand.is_relative_to(ws_root):
            raise ValueError(f"Path outside workspace rejected: {raw!r}")
        if not p_cand.exists():
            raise ValueError(f"Path not found in workspace: {raw!r}")
        if p_cand.is_file():
            rel = p_cand.relative_to(ws_root).as_posix()
            if rel not in seen:
                seen.add(rel)
                resolved_files.append((rel, p_cand))
        elif p_cand.is_dir():
            for child in sorted(p_cand.rglob("*")):
                if not child.is_file():
                    continue
                rel_parts = child.relative_to(ws_root).parts
                if any(part in _IGNORED_DIR_NAMES for part in rel_parts):
                    continue
                if child.suffix.lower() not in ALLOWED_TEXT_EXTS:
                    continue
                rel = child.relative_to(ws_root).as_posix()
                if rel not in seen:
                    seen.add(rel)
                    resolved_files.append((rel, child))
                    if max_files is not None and len(resolved_files) >= max_files:
                        break
        if max_files is not None and len(resolved_files) >= max_files:
            break

    if not resolved_files:
        raise ValueError("No indexable text/code files found in selected paths")

    resolved_files.sort(key=lambda x: x[0])
    h = hashlib.sha256()
    total_bytes = 0
    total_chars = 0
    for rel, fpath in resolved_files:
        data = fpath.read_bytes()
        total_bytes += len(data)
        total_chars += len(data.decode("utf-8", errors="ignore"))
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).digest())
        h.update(b"\n")

    eff_kv = "f16" if str(kv_type or "").strip().lower() == "f16" else "q8_0"
    est_tokens = max(1, total_chars // 4)
    bytes_per_tok = 25.82 * 1024.0 if eff_kv == "f16" else 13.6 * 1024.0
    est_kvb3_bytes = int(round(est_tokens * bytes_per_tok))
    est_kvb3_mib = round(est_kvb3_bytes / (1024.0 * 1024.0), 2)
    tbw_pct = round((est_kvb3_bytes / (20.0 * 1e9)) * 100.0, 3)

    return {
        "files": [rel for rel, _ in resolved_files],
        "file_count": len(resolved_files),
        "source_bytes": total_bytes,
        "est_tokens": est_tokens,
        "kv_type": eff_kv,
        "est_kvb3_bytes": est_kvb3_bytes,
        "est_kvb3_mib": est_kvb3_mib,
        "tbw_pct_of_24h_cap": tbw_pct,
        "source_sha256": h.hexdigest()[:16],
    }


def _load_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("libraries"), list):
        return []
    return [dict(item) for item in raw["libraries"] if isinstance(item, dict) and item.get("id") and item.get("name")]


def _save_manifest(path: Path, workspace: Path, libraries: List[Dict[str, Any]]) -> None:
    payload = {
        "version": 1,
        "workspace": str(workspace.resolve(strict=False)),
        "updated_at": round(time.time(), 3),
        "libraries": libraries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_optional_tag(val: Optional[str]) -> Optional[bytes]:
    if not val:
        return None
    s = val.strip()
    if len(s) == 32:
        try:
            return bytes.fromhex(s)
        except ValueError:
            pass
    return hash_identity_tag(s)


def _build_identity(args: argparse.Namespace) -> Optional[KvbIdentity]:
    m = _parse_optional_tag(getattr(args, "model_id", None))
    p = _parse_optional_tag(getattr(args, "primer_hash", None))
    pa = _parse_optional_tag(getattr(args, "params_hash", None))
    enc = getattr(args, "encoding_id", None)
    if m is None and p is None and pa is None and enc is None:
        return None
    return KvbIdentity(model_arch_id=m, primer_hash=p, params_hash=pa, encoding_id=enc)


def _emit(payload: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    for k, v in payload.items():
        if isinstance(v, (list, dict)):
            print(f"{k}: {json.dumps(v, ensure_ascii=False)}")
        else:
            print(f"{k}: {v}")


def _cmd_library_list(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve(strict=False)
    mpath = pinned_libraries_manifest_path(ws, args.state_dir)
    libs = _load_manifest(mpath)
    out_libs: List[Dict[str, Any]] = []
    total_mib = 0.0
    for lib in libs:
        files = [str(f) for f in lib.get("files") or []]
        drift = "sealed_readonly"
        try:
            cur = expand_and_hash_library_paths(ws, files, kv_type=str(lib.get("kv_type") or "q8_0"))
            if cur["source_sha256"] != lib.get("source_sha256"):
                drift = "stale_source_changed"
        except Exception:
            drift = "missing_source"
        item = {**lib, "drift_status": drift, "ongoing_read_wear_bytes": 0}
        out_libs.append(item)
        total_mib += float(item.get("est_kvb3_mib") or 0.0)

    payload = {
        "ok": True,
        "manifest_path": str(mpath),
        "policy": {
            "auto_active_spill": "OFF",
            "manual_readonly_libraries": "ENABLED",
            "ongoing_read_wear_bytes": 0,
            "tbw_24h_cap_gb": 20.0,
        },
        "libraries": out_libs,
        "total_pinned_packs": len(out_libs),
        "total_est_kvb3_mib": round(total_mib, 2),
    }
    _emit(payload, args.json)
    return 0


def _cmd_library_pin(args: argparse.Namespace) -> int:
    if not args.confirm_one_time_write:
        _emit(
            {
                "ok": False,
                "error": "Explicit --confirm-one-time-write is required to register a pinned read-only library manifest (Auto Active Spill remains OFF).",
            },
            args.json,
        )
        return 2
    ws = Path(args.workspace).resolve(strict=False)
    try:
        stats = expand_and_hash_library_paths(ws, args.paths, kv_type=args.kv_type)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    pack: Dict[str, Any] = {
        "id": f"lib_{uuid.uuid4().hex[:8]}",
        "name": str(args.name).strip()[:80],
        "note": str(args.note or "").strip()[:240],
        "input_paths": [str(p).strip() for p in args.paths if str(p).strip()],
        "files": stats["files"],
        "file_count": stats["file_count"],
        "source_bytes": stats["source_bytes"],
        "est_tokens": stats["est_tokens"],
        "format": "kvb3",
        "kv_type": stats["kv_type"],
        "est_kvb3_bytes": stats["est_kvb3_bytes"],
        "est_kvb3_mib": stats["est_kvb3_mib"],
        "est_provenance": "derived",
        "tbw_pct_of_24h_cap": stats["tbw_pct_of_24h_cap"],
        "source_sha256": stats["source_sha256"],
        "readonly": True,
        "immutable": True,
        "index_state": "manifest_pinned",
        "read_hits": 0,
        "ongoing_read_wear_bytes": 0,
        "created_at": round(time.time(), 3),
    }
    mpath = pinned_libraries_manifest_path(ws, args.state_dir)
    libs = _load_manifest(mpath)
    libs.append(pack)
    _save_manifest(mpath, ws, libs)
    _emit({"ok": True, "manifest_path": str(mpath), "library": pack}, args.json)
    return 0


def _cmd_library_unpin(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve(strict=False)
    mpath = pinned_libraries_manifest_path(ws, args.state_dir)
    libs = _load_manifest(mpath)
    pid = str(args.pack_id).strip()
    new_libs = [p for p in libs if p.get("id") != pid]
    if len(new_libs) == len(libs):
        _emit({"ok": False, "error": f"Pinned library pack not found: {pid}"}, args.json)
        return 2
    _save_manifest(mpath, ws, new_libs)
    _emit({"ok": True, "deleted_id": pid, "remaining": len(new_libs)}, args.json)
    return 0


def _cmd_library_verify(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve(strict=False)
    mpath = pinned_libraries_manifest_path(ws, args.state_dir)
    libs = _load_manifest(mpath)
    if args.pack_id:
        libs = [p for p in libs if p.get("id") == args.pack_id]
        if not libs:
            _emit({"ok": False, "error": f"Pinned library pack not found: {args.pack_id}"}, args.json)
            return 2

    checks: List[Dict[str, Any]] = []
    all_ok = True
    for lib in libs:
        files = [str(f) for f in lib.get("files") or []]
        drift = "sealed_readonly"
        cur_sha: Optional[str] = None
        try:
            cur = expand_and_hash_library_paths(ws, files, kv_type=str(lib.get("kv_type") or "q8_0"))
            cur_sha = cur["source_sha256"]
            if cur_sha != lib.get("source_sha256"):
                drift = "stale_source_changed"
                all_ok = False
        except Exception:
            drift = "missing_source"
            all_ok = False
        checks.append({
            "id": lib.get("id"),
            "name": lib.get("name"),
            "expected_source_sha256": lib.get("source_sha256"),
            "current_source_sha256": cur_sha,
            "drift_status": drift,
        })

    kvb_result: Optional[Dict[str, Any]] = None
    if args.kvb:
        try:
            br = read_kvb3(
                args.kvb,
                expected_identity=_build_identity(args),
                verify_sections=True,
                require_identity=bool(args.require_identity),
            )
            kvb_result = {
                "ok": True,
                "path": str(args.kvb),
                "n_tokens": br.superblock.n_tokens,
                "section_count": len(br.sections),
                "telemetry": br.telemetry,
            }
        except (KvbFormatError, KvbIdentityError, OSError) as exc:
            all_ok = False
            kvb_result = {"ok": False, "path": str(args.kvb), "error": str(exc)}

    _emit({"ok": all_ok, "manifest_checks": checks, "kvb_check": kvb_result}, args.json)
    return 0 if all_ok else 2


def _cmd_kvb_inspect(args: argparse.Namespace) -> int:
    p = Path(args.path)
    fmt = detect_kvb_format(p)
    if fmt == "kvb3":
        br = read_kvb3(p, verify_sections=not args.skip_sections)
        sb = br.superblock
        idx_rng = find_contiguous_idx_k_range(br)
        payload = {
            "ok": True,
            "format": "kvb3",
            "path": str(p),
            "version": f"{sb.version_major}.{sb.version_minor}",
            "file_bytes": sb.file_bytes,
            "n_tokens": sb.n_tokens,
            "align_tokens": sb.align_tokens,
            "orig_pos_offset": sb.orig_pos_offset,
            "encoding_id": sb.encoding_id,
            "header_crc32c": f"0x{sb.header_crc32c:08x}",
            "model_arch_id": sb.model_arch_id.hex(),
            "primer_hash": sb.primer_hash.hex(),
            "params_hash": sb.params_hash.hex(),
            "content_hash": sb.content_hash.hex(),
            "payload_hash": sb.payload_hash.hex(),
            "idx_k_contiguous_range": (
                {"offset": idx_rng[0], "bytes": idx_rng[1], "layers": idx_rng[2]} if idx_rng is not None else None
            ),
            "sections": [
                {
                    "kind": KvbSectionKind(s.kind).name if s.kind in [k.value for k in KvbSectionKind] else s.kind,
                    "layer": s.layer,
                    "dtype": s.dtype,
                    "rows": s.rows,
                    "row_bytes": s.row_bytes,
                    "offset": s.offset,
                    "bytes": len(s.payload),
                    "crc32c": f"0x{s.crc32c_val:08x}",
                }
                for s in br.sections
            ],
            "telemetry": br.telemetry,
        }
        _emit(payload, args.json)
        return 0
    if fmt == "kvb1":
        k1 = read_kvb1(p)
        payload = {
            "ok": True,
            "format": "kvb1",
            "path": str(p),
            "bytes": k1["bytes"],
            "n_tokens": k1["n_tokens"],
            "attn_layers": len(k1["attn_layer_ids"]),
            "idx_layers": len(k1["idx_layer_ids"]),
            "recr_layers": len(k1["recr_layer_ids"]),
            "has_affine_a": k1["has_affine_a"],
            "read_ms": k1["read_ms"],
        }
        _emit(payload, args.json)
        return 0
    _emit({"ok": False, "error": f"Unrecognized brick format for {p}"}, args.json)
    return 2


def _cmd_kvb_verify(args: argparse.Namespace) -> int:
    try:
        br = read_kvb3(
            args.path,
            expected_identity=_build_identity(args),
            verify_sections=not args.skip_sections,
            require_identity=bool(args.require_identity),
        )
        _emit(
            {
                "ok": True,
                "path": str(args.path),
                "n_tokens": br.superblock.n_tokens,
                "section_count": len(br.sections),
                "telemetry": br.telemetry,
            },
            args.json,
        )
        return 0
    except (KvbFormatError, KvbIdentityError, OSError) as exc:
        _emit({"ok": False, "path": str(args.path), "error": str(exc)}, args.json)
        return 2


def _cmd_kvb_convert(args: argparse.Namespace) -> int:
    try:
        res = kvb1_to_kvb3(
            args.src,
            args.dst,
            model_arch_id=_parse_optional_tag(args.model_id) or (b"\x00" * 16),
            primer_hash=_parse_optional_tag(args.primer_hash) or (b"\x00" * 16),
            params_hash=_parse_optional_tag(args.params_hash) or (b"\x00" * 16),
            content_hash=_parse_optional_tag(args.content_hash) or (b"\x00" * 16),
            orig_pos_offset=int(args.orig_pos_offset),
            align_tokens=int(args.align_tokens),
        )
        _emit({"ok": True, **res}, args.json)
        return 0
    except (KvbFormatError, OSError) as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2


def _cmd_library_register(args: argparse.Namespace) -> int:
    """Register a verified read-only `.kvb3` brick on a live Helios or llama.cpp KVDeck server."""
    kvb_path = Path(args.path).resolve(strict=False)
    if not kvb_path.is_file():
        _emit({"ok": False, "error": f"KVB3 file not found: {kvb_path}"}, args.json)
        return 2
    # Fail-closed local pre-check before contacting the backend
    try:
        br = read_kvb3(
            kvb_path,
            expected_identity=_build_identity(args),
            verify_sections=not args.skip_sections,
            require_identity=bool(args.require_identity),
        )
    except (KvbFormatError, KvbIdentityError, OSError) as exc:
        _emit({"ok": False, "path": str(kvb_path), "error": str(exc)}, args.json)
        return 2

    sb = br.superblock
    payload: Dict[str, Any] = {
        "brick_id": str(args.brick_id),
        "path": str(kvb_path),
        "kvb3_path": str(kvb_path),
        "state_stripped": not bool(args.keep_state),
        "require_identity": bool(args.require_identity),
        "expected_encoding_id": int(args.encoding_id if args.encoding_id is not None else sb.encoding_id),
        "primer_hash_hex": sb.primer_hash.hex() if (args.primer_hash or args.require_identity) else "",
        "expected_model_arch_id_hex": sb.model_arch_id.hex() if (args.model_id or args.require_identity) else "",
        "expected_params_hash_hex": sb.params_hash.hex() if (args.params_hash or args.require_identity) else "",
        "model_arch_id": sb.model_arch_id.hex() if (args.model_id or args.require_identity) else "",
        "params_hash": sb.params_hash.hex() if (args.params_hash or args.require_identity) else "",
    }
    url = f"{str(args.backend).rstrip('/')}/v1/kv/register_kvb3"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(args.timeout)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            _emit({"ok": True, "status": resp.status, "backend": args.backend, "response": body}, args.json)
            return 0
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        try:
            err_body = json.loads(raw)
        except Exception:
            err_body = {"error": raw}
        _emit({"ok": False, "status": he.code, "backend": args.backend, "response": err_body}, args.json)
        return 2
    except Exception as exc:
        _emit({"ok": False, "backend": args.backend, "error": str(exc)}, args.json)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m kvlink", description="KVDeck KVB3 & Pinned Library CLI")
    sub = parser.add_subparsers(dest="group", required=True)

    # --- library ---
    p_lib = sub.add_parser("library", help="Manage manual read-only pinned KVB3 libraries (Studio-compatible)")
    lib_sub = p_lib.add_subparsers(dest="cmd", required=True)

    p_ll = lib_sub.add_parser("list", help="List pinned read-only library manifests with live source_sha256 drift status")
    p_ll.add_argument("--workspace", default=".", help="Workspace root directory")
    p_ll.add_argument("--state-dir", default=None, help="External KVDeck state dir override")
    p_ll.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ll.set_defaults(func=_cmd_library_list)

    p_lp = lib_sub.add_parser("pin", help="Register a pinned read-only library manifest (Studio-compatible; register binary .kvb3 via `library register`)")
    p_lp.add_argument("--name", required=True, help="Human-readable library pack name")
    p_lp.add_argument("--paths", nargs="+", required=True, help="Relative workspace files or directories")
    p_lp.add_argument("--note", default="", help="Optional library description")
    p_lp.add_argument("--kv-type", choices=("q8_0", "f16"), default="q8_0", help="Target KV quantization geometry")
    p_lp.add_argument("--confirm-one-time-write", action="store_true", help="Required explicit opt-in acknowledging read-only manifest/future write-once policy")
    p_lp.add_argument("--workspace", default=".", help="Workspace root directory")
    p_lp.add_argument("--state-dir", default=None, help="External KVDeck state dir override")
    p_lp.add_argument("--json", action="store_true", help="Emit JSON output")
    p_lp.set_defaults(func=_cmd_library_pin)

    p_lu = lib_sub.add_parser("unpin", help="Remove a pinned library pack from the manifest")
    p_lu.add_argument("pack_id", help="Pinned library pack ID (e.g. lib_xxxxxxxx)")
    p_lu.add_argument("--workspace", default=".", help="Workspace root directory")
    p_lu.add_argument("--state-dir", default=None, help="External KVDeck state dir override")
    p_lu.add_argument("--json", action="store_true", help="Emit JSON output")
    p_lu.set_defaults(func=_cmd_library_unpin)

    p_lv = lib_sub.add_parser("verify", help="Verify pinned library source hashes and/or a .kvb3 artifact")
    p_lv.add_argument("pack_id", nargs="?", default=None, help="Optional single pack ID to verify")
    p_lv.add_argument("--kvb", default=None, help="Optional KVB3 artifact file to fail-closed verify")
    p_lv.add_argument("--model-id", default=None, help="Expected model_arch_id (32-char hex or raw string)")
    p_lv.add_argument("--primer-hash", default=None, help="Expected primer_hash (32-char hex or raw string)")
    p_lv.add_argument("--params-hash", default=None, help="Expected params_hash (32-char hex or raw string)")
    p_lv.add_argument("--encoding-id", type=int, default=None, help="Expected encoding_id (1=llama.cpp, 2=Flare)")
    p_lv.add_argument("--require-identity", action="store_true", help="Fail closed unless full 4-tuple identity is provided")
    p_lv.add_argument("--workspace", default=".", help="Workspace root directory")
    p_lv.add_argument("--state-dir", default=None, help="External KVDeck state dir override")
    p_lv.add_argument("--json", action="store_true", help="Emit JSON output")
    p_lv.set_defaults(func=_cmd_library_verify)

    p_lr = lib_sub.add_parser("register", help="Fail-closed register a verified .kvb3 library brick via POST /v1/kv/register_kvb3 (Helios or llama.cpp)")
    p_lr.add_argument("brick_id", help="Logical brick ID to register (e.g. lib:django:where)")
    p_lr.add_argument("path", help="Path to read-only .kvb3 artifact")
    p_lr.add_argument("--backend", default="http://127.0.0.1:8095", help="KVDeck server URL (Helios :8010 or llama.cpp :8095)")
    p_lr.add_argument("--model-id", default=None, help="Expected model_arch_id (32-char hex or raw string)")
    p_lr.add_argument("--primer-hash", default=None, help="Expected primer_hash (32-char hex or raw string, e.g. canon:code_py:v1)")
    p_lr.add_argument("--params-hash", default=None, help="Expected params_hash (32-char hex or raw string)")
    p_lr.add_argument("--encoding-id", type=int, default=None, help="Expected encoding_id (1=llama.cpp, 2=Flare)")
    p_lr.add_argument("--require-identity", action="store_true", help="Fail closed unless full 4-tuple identity matches")
    p_lr.add_argument("--keep-state", action="store_true", help="Preserve recurrent state instead of default state_stripped=True")
    p_lr.add_argument("--skip-sections", action="store_true", help="Skip local per-section CRC32C pre-check (backend still validates)")
    p_lr.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout seconds")
    p_lr.add_argument("--json", action="store_true", help="Emit JSON output")
    p_lr.set_defaults(func=_cmd_library_register)

    # --- kvb ---
    p_kvb = sub.add_parser("kvb", help="Inspect, fail-closed verify, or convert KVB1/KVB3 brick files")
    kvb_sub = p_kvb.add_subparsers(dest="cmd", required=True)

    p_ki = kvb_sub.add_parser("inspect", help="Inspect KVB1 or KVB3 container header & section table")
    p_ki.add_argument("path", help="Path to .kvb / .kvb3 file")
    p_ki.add_argument("--skip-sections", action="store_true", help="Skip per-section CRC32C checks")
    p_ki.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ki.set_defaults(func=_cmd_kvb_inspect)

    p_kv = kvb_sub.add_parser("verify", help="Fail-closed CRC32C + BLAKE2b-128 + identity check on a KVB3 file")
    p_kv.add_argument("path", help="Path to .kvb3 file")
    p_kv.add_argument("--model-id", default=None, help="Expected model_arch_id (32-char hex or raw string)")
    p_kv.add_argument("--primer-hash", default=None, help="Expected primer_hash (32-char hex or raw string)")
    p_kv.add_argument("--params-hash", default=None, help="Expected params_hash (32-char hex or raw string)")
    p_kv.add_argument("--encoding-id", type=int, default=None, help="Expected encoding_id (1=llama.cpp, 2=Flare)")
    p_kv.add_argument("--require-identity", action="store_true", help="Fail closed unless full 4-tuple identity is provided")
    p_kv.add_argument("--skip-sections", action="store_true", help="Check superblock & header CRC only")
    p_kv.add_argument("--json", action="store_true", help="Emit JSON output")
    p_kv.set_defaults(func=_cmd_kvb_verify)

    p_kc = kvb_sub.add_parser("convert", help="Convert a legacy KVB1 brick file into a 4 KiB-aligned KVB3 brick")
    p_kc.add_argument("src", help="Source KVB1 file path")
    p_kc.add_argument("dst", help="Destination KVB3 file path")
    p_kc.add_argument("--model-id", default=None, help="model_arch_id tag (32-char hex or raw string)")
    p_kc.add_argument("--primer-hash", default=None, help="primer_hash tag (32-char hex or raw string)")
    p_kc.add_argument("--params-hash", default=None, help="params_hash tag (32-char hex or raw string)")
    p_kc.add_argument("--content-hash", default=None, help="content_hash tag (32-char hex or raw string)")
    p_kc.add_argument("--orig-pos-offset", type=int, default=0, help="Original token position offset")
    p_kc.add_argument("--align-tokens", type=int, default=4, help="Token alignment unit (4 or 64)")
    p_kc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_kc.set_defaults(func=_cmd_kvb_convert)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

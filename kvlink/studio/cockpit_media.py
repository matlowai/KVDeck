"""Protected Cockpit Media Session & RFC 9110 Bounded Range Streaming."""

from __future__ import annotations

import hashlib
import http.cookies
import mimetypes
import os
import secrets
import stat
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink.studio.cockpit_contract import build_cockpit_error

MEDIA_COOKIE_NAME = "kvdeck_mc_media_session"
MEDIA_COOKIE_PATH = "/api/mission_control/media"
DEFAULT_MEDIA_SESSION_TTL_S = 300
MAX_MEDIA_SESSION_TTL_S = 900
STREAM_CHUNK_BYTES = 65536

ALLOWED_MEDIA_MIME_BY_EXT: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".vtt": "text/vtt; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}

_FORBIDDEN_PREFIXES: tuple[str, ...] = ("/etc", "/proc", "/sys", "/root", "/dev", "/" + "mnt/vault")


def _utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def guess_allowlisted_mime(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    if ext in ALLOWED_MEDIA_MIME_BY_EXT:
        return ALLOWED_MEDIA_MIME_BY_EXT[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed if guessed and guessed in ALLOWED_MEDIA_MIME_BY_EXT.values() else None


def validate_media_filepath(
    raw_path: str | Path,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> tuple[bool, Optional[Path], str]:
    """Fail-closed validation against traversal, symlink escapes, and forbidden paths."""
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return False, None, "Empty media path"
    if any(ch in cleaned for ch in ("\x00", "\n", "\r", "\\")):
        return False, None, "Forbidden control characters in media path"
    p = Path(cleaned)
    if ".." in p.parts or ".." in cleaned.split("/"):
        return False, None, "Path traversal rejected"
    try:
        lst = os.lstat(cleaned)
    except OSError:
        return False, None, "Media file unavailable"
    if stat.S_ISLNK(lst.st_mode):
        return False, None, "Symlink media target rejected"
    if not stat.S_ISREG(lst.st_mode):
        return False, None, "Non-regular media file rejected"

    real_str = os.path.realpath(cleaned)
    real_path = Path(real_str)
    for prefix in _FORBIDDEN_PREFIXES:
        if real_str == prefix or real_str.startswith(prefix + "/"):
            return False, None, "Access to restricted path forbidden"
    if ".audit_raw" in real_path.parts:
        return False, None, "Access to .audit_raw forbidden"

    if allowed_roots:
        ok_root = any(
            real_path.is_relative_to(Path(os.path.realpath(str(root))))
            for root in allowed_roots
        )
        if not ok_root:
            return False, None, "Media path outside allowed roots"

    if guess_allowlisted_mime(real_path) is None:
        return False, None, f"Disallowed media file type: {real_path.suffix or 'none'}"
    return True, real_path, "ok"


def compute_fd_sha256_and_size(fd: int) -> tuple[str, int]:
    """Compute SHA-256 and byte length directly from an already-opened fd."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError("Opened descriptor is not a regular file")
    h = hashlib.sha256()
    pos = 0
    while True:
        chunk = os.pread(fd, STREAM_CHUNK_BYTES, pos)
        if not chunk:
            break
        h.update(chunk)
        pos += len(chunk)
    return h.hexdigest(), pos


def parse_single_byte_range(range_header: str, total_size: int) -> tuple[str, Optional[tuple[int, int]]]:
    """Parse RFC 9110 single byte-range specifier (multipart ranges ignored -> full 200)."""
    hdr = str(range_header or "").strip()
    if not hdr or not hdr.lower().startswith("bytes="):
        return "none", None
    spec_all = hdr[len("bytes=") :].strip()
    if not spec_all:
        return "unsatisfiable", None
    if "," in spec_all:
        return "none", None
    if total_size <= 0:
        return "unsatisfiable", None
    start_s, sep, end_s = spec_all.partition("-")
    if not sep:
        return "unsatisfiable", None
    start_s, end_s = start_s.strip(), end_s.strip()
    try:
        if start_s == "" and end_s != "":
            suffix = int(end_s)
            if suffix <= 0:
                return "unsatisfiable", None
            return "range", (max(0, total_size - suffix), total_size - 1)
        if start_s != "":
            start = int(start_s)
            if start < 0 or start >= total_size:
                return "unsatisfiable", None
            end = total_size - 1 if end_s == "" else int(end_s)
            if end < start:
                return "unsatisfiable", None
            return "range", (start, min(end, total_size - 1))
    except ValueError:
        return "unsatisfiable", None
    return "unsatisfiable", None


def evaluate_if_range(if_range_header: str, strong_etag: str) -> bool:
    """Return True if RFC 9110 If-Range permits a 206 Partial Content response."""
    raw = str(if_range_header or "").strip()
    if not raw:
        return True
    if raw.startswith(("W/", "w/")):
        return False
    return raw == strong_etag


class CockpitMediaManager:
    """Short-lived HttpOnly media sessions and server-side allowlisted media streaming."""

    def __init__(self, *, default_ttl_s: int = DEFAULT_MEDIA_SESSION_TTL_S) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._default_ttl_s = max(30, min(MAX_MEDIA_SESSION_TTL_S, int(default_ttl_s)))

    def _prune_expired_locked(self, now: float) -> None:
        for sid in [k for k, v in self._sessions.items() if v["expires_at"] <= now]:
            self._sessions.pop(sid, None)

    def create_session(
        self,
        *,
        provider_id: str,
        allowlisted_artifacts: Mapping[str, Mapping[str, Any]],
        ttl_s: Optional[int] = None,
        secure_cookie: bool = False,
    ) -> dict[str, Any]:
        """Mint a short-lived HttpOnly; SameSite=Strict cookie scoped to approved artifacts."""
        now = time.time()
        eff_ttl = max(30, min(MAX_MEDIA_SESSION_TTL_S, int(ttl_s or self._default_ttl_s)))
        expires_at = now + eff_ttl
        session_id = f"mcs_{secrets.token_urlsafe(24)}"
        scoped: dict[tuple[str, str], dict[str, Any]] = {}
        selectors: list[dict[str, Any]] = []

        for aid, entry in allowlisted_artifacts.items():
            raw_path = str(entry.get("local_path") or "").strip()
            if not raw_path:
                continue
            ok_path, real_path, _ = validate_media_filepath(raw_path)
            if not ok_path or real_path is None:
                continue
            mime = guess_allowlisted_mime(real_path)
            if mime is None:
                continue
            sha = str(entry.get("sha256") or "").strip()
            size_bytes = int(entry.get("size_bytes") or 0)
            if len(sha) != 64:
                try:
                    fd = os.open(str(real_path), os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        sha, size_bytes = compute_fd_sha256_and_size(fd)
                    finally:
                        os.close(fd)
                except OSError:
                    continue
            version = str(entry.get("version") or sha[:16]).strip()
            display = str(entry.get("display_name") or real_path.name)
            scoped[(str(aid), version)] = {
                "artifact_id": str(aid),
                "version": version,
                "sha256": sha,
                "size_bytes": size_bytes,
                "media_type": mime,
                "display_name": display,
                "local_path": str(real_path),
                "raw_path": raw_path,
            }
            q = urllib.parse.urlencode({"artifact_id": str(aid), "version": version})
            selectors.append({
                "artifact_id": str(aid),
                "version": version,
                "sha256": sha,
                "media_type": mime,
                "size_bytes": size_bytes,
                "display_name": display,
                "url": f"{MEDIA_COOKIE_PATH}?{q}",
            })

        with self._lock:
            self._prune_expired_locked(now)
            self._sessions[session_id] = {
                "session_id": session_id,
                "provider_id": provider_id,
                "created_at": now,
                "expires_at": expires_at,
                "entries": scoped,
            }

        parts = [
            f"{MEDIA_COOKIE_NAME}={session_id}",
            "HttpOnly",
            "SameSite=Strict",
            f"Path={MEDIA_COOKIE_PATH}",
            f"Max-Age={eff_ttl}",
        ]
        if secure_cookie:
            parts.append("Secure")

        return {
            "ok": True,
            "provider_id": provider_id,
            "expires_utc": _utc_iso(expires_at),
            "ttl_s": eff_ttl,
            "cookie_name": MEDIA_COOKIE_NAME,
            "set_cookie": "; ".join(parts),
            "selector_count": len(selectors),
            "selectors": selectors,
        }

    def get_session_from_cookie_header(self, cookie_header: str) -> Optional[dict[str, Any]]:
        if not cookie_header:
            return None
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(cookie_header)
        except http.cookies.CookieError:
            return None
        morsel = jar.get(MEDIA_COOKIE_NAME)
        if morsel is None or not morsel.value:
            return None
        sid = morsel.value.strip()
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            sess = self._sessions.get(sid)
            return sess if sess is not None and sess["expires_at"] > now else None

    def open_verified_media(
        self,
        *,
        artifact_id: str,
        version: Optional[str],
        session: Optional[Mapping[str, Any]] = None,
        fallback_allowlist: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Resolve allowlisted artifact, validate path/symlink, open fd, and verify live sha256."""
        aid = str(artifact_id or "").strip()
        ver = str(version or "").strip()
        if not aid:
            return {"ok": False, "status_code": 400, "error_body": build_cockpit_error("MISSING_ARTIFACT_ID", "Query parameter 'artifact_id' is required.")}

        entry: Optional[Mapping[str, Any]] = None
        if session is not None:
            entries: Mapping[tuple[str, str], Mapping[str, Any]] = session.get("entries") or {}
            if ver:
                entry = entries.get((aid, ver))
            else:
                matches = [v for (k_aid, _), v in entries.items() if k_aid == aid]
                if len(matches) == 1:
                    entry = matches[0]
        elif fallback_allowlist is not None:
            cand = fallback_allowlist.get(aid)
            if cand is not None:
                cand_ver = str(cand.get("version") or str(cand.get("sha256") or "")[:16]).strip()
                if not ver or ver == cand_ver:
                    entry = cand

        if entry is None:
            return {"ok": False, "status_code": 404, "error_body": build_cockpit_error("ARTIFACT_NOT_ALLOWLISTED", f"Artifact '{aid}' is not in the approved media allowlist.", recovery_hint="Refresh snapshot and mint a new media session.")}

        raw_path = str(entry.get("raw_path") or entry.get("local_path") or "").strip()
        ok_path, real_path, reason = validate_media_filepath(raw_path)
        if not ok_path or real_path is None:
            return {"ok": False, "status_code": 403, "error_body": build_cockpit_error("FORBIDDEN_MEDIA_PATH", f"Media access blocked: {reason}.")}

        mime = guess_allowlisted_mime(real_path)
        if mime is None:
            return {"ok": False, "status_code": 403, "error_body": build_cockpit_error("UNSUPPORTED_MEDIA_TYPE", "Media file MIME type is not allowlisted.")}

        try:
            fd = os.open(raw_path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return {"ok": False, "status_code": 403, "error_body": build_cockpit_error("MEDIA_OPEN_DENIED", "Media file could not be opened safely without following symlinks.")}

        try:
            live_sha, live_size = compute_fd_sha256_and_size(fd)
        except Exception:
            os.close(fd)
            return {"ok": False, "status_code": 403, "error_body": build_cockpit_error("MEDIA_VERIFY_FAILED", "Media descriptor failed regular-file verification.")}

        pinned_sha = str(entry.get("sha256") or "").strip()
        if pinned_sha and live_sha != pinned_sha:
            os.close(fd)
            return {
                "ok": False,
                "status_code": 409,
                "error_body": build_cockpit_error(
                    "STALE_EVIDENCE",
                    f"Artifact '{aid}' changed on disk since version pin ({pinned_sha[:12]} != {live_sha[:12]}).",
                    recovery_hint="Refresh snapshot and mint a new media session.",
                ),
            }

        return {
            "ok": True,
            "fd": fd,
            "size_bytes": live_size,
            "sha256": live_sha,
            "etag": f'"{live_sha}"',
            "media_type": mime,
            "artifact_id": aid,
            "version": str(entry.get("version") or live_sha[:16]),
        }


def stream_verified_media_to_handler(handler: Any, media_info: Mapping[str, Any], *, head_only: bool = False) -> None:
    """Write RFC 9110 `200`/`206`/`416` headers and bounded 64 KiB chunks, then close `fd`."""
    fd = int(media_info["fd"])
    try:
        total_size = int(media_info["size_bytes"])
        etag = str(media_info["etag"])
        media_type = str(media_info["media_type"])
        range_hdr = str(handler.headers.get("Range") or "").strip()
        if_range_hdr = str(handler.headers.get("If-Range") or "").strip()
        mode, byte_span = ("none", None)
        if range_hdr and evaluate_if_range(if_range_hdr, etag):
            mode, byte_span = parse_single_byte_range(range_hdr, total_size)

        if mode == "unsatisfiable":
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{total_size}")
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("ETag", etag)
            handler.send_header("Cache-Control", "private, no-store")
            handler.send_header("X-Content-Type-Options", "nosniff")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return

        if mode == "range" and byte_span is not None:
            start, end = byte_span
            length = end - start + 1
            handler.send_response(206)
            handler.send_header("Content-Type", media_type)
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            handler.send_header("Content-Length", str(length))
            handler.send_header("ETag", etag)
            handler.send_header("Cache-Control", "private, no-store")
            handler.send_header("X-Content-Type-Options", "nosniff")
            handler.end_headers()
            if not head_only:
                _write_fd_span(handler.wfile, fd, start, length)
            return

        handler.send_response(200)
        handler.send_header("Content-Type", media_type)
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Length", str(total_size))
        handler.send_header("ETag", etag)
        handler.send_header("Cache-Control", "private, no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        if not head_only and total_size > 0:
            _write_fd_span(handler.wfile, fd, 0, total_size)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _write_fd_span(wfile: Any, fd: int, offset: int, length: int) -> None:
    remaining, pos = length, offset
    while remaining > 0:
        chunk = os.pread(fd, min(STREAM_CHUNK_BYTES, remaining), pos)
        if not chunk:
            break
        try:
            wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        pos += len(chunk)
        remaining -= len(chunk)

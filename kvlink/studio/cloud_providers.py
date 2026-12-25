"""KVDeck Studio v2 — Wave E.2 Opt-In Cloud Providers, OpenRouter OAuth PKCE & Tiered Local Secret Store.

Security invariants:
  - Opt-in ONLY: `enable_cloud_models` defaults to False. When False, ZERO outbound
    cloud requests are permitted (fail-closed HTTP 403).
  - Tiered Local Secret Store (zero third-party deps):
      Tier 3 (read-only env): OPENROUTER_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
      Tier 1 (OS keyring):    Linux `secret-tool` (secret passed strictly via stdin, NEVER argv)
                              or macOS `security`
      Tier 2 (headless):      Atomic 0700/0600 Encrypt-then-MAC envelope outside repo
                              (~/.config/kvdeck/cloud_credentials.json + .vault.key 0600)
                              using stdlib scrypt + SHA-256 CTR + HMAC-SHA256.
  - Raw API keys are NEVER stored in tracked git paths, NEVER in localStorage,
    and NEVER returned unmasked by any GET endpoint.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from kvlink.studio.cloud_lists import Lists, is_free, openrouters_limits, preset, successor, takes, undated
from kvlink.model_settings import claude_takes, sampling_for
from kvlink.studio.adapters import _claude_version
from kvlink.studio.cloud_models import (
    CLAUDE,
    DEFAULT_MODELS,
    GAVE_UP,
    GEMINI,
    NAMES,
    OFFICIAL_ADDRESSES,
    OLD_SAVED_CLAUDE_DEFAULT,
    OLD_SAVED_OPENAI_DEFAULT,
    OPENAI,
    OPENROUTER,
    SUCCESSORS,
    CloudRefusal,
    OutputLimits,
    body_for_openai,
    broke_off,
    declined,
    is_official,
    maximum_in,
    open_here,
    redact_secrets,
    usual_address,
    who_answers,
)

DEFAULT_MIN_THINKING_MAX_TOKENS = 65_536
DEFAULT_OUTPUT_ALLOWANCE = 262_144
PKCE_TTL_SECONDS = 600
ANSWER_TIMEOUT_S = 600  # the answer comes in one piece, and newer models always think first
SETTINGS_VERSION = 3  # a default that ends and that KVDeck had saved itself has been replaced: 2 for Claude, 3 for OpenAI

OPENROUTER_AUTH_BASE = "https://openrouter.ai/auth"
OPENROUTER_KEYS_EXCHANGE_URL = "https://openrouter.ai/api/v1/auth/keys"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"

VALID_PROVIDERS = ("openai_compat", "anthropic", "gemini", "openrouter")  # in this order in the menu
SERVICE_OF = {"anthropic": CLAUDE, "gemini": GEMINI, "openai_compat": OPENAI, "openrouter": OPENROUTER}  # those that can answer in Studio's chat
PROVIDER_ENV_VARS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai_compat": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
LAST_USED = 5  # as many as the menu shows at most
CLAUDE_PATH = "/v1/messages"  # behind the official address
OPENAI_PATH = "/v1/chat/completions"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}

def mask_api_key(secret: str) -> str:
    """Return a non-reversible display mask such as `sk-or-v1-••••`."""
    raw = str(secret or "").strip()
    if not raw:
        return ""
    if raw.startswith("sk-or-v1-"):
        return "sk-or-v1-••••"
    if raw.startswith("sk-ant-"):
        return "sk-ant-••••"
    if raw.startswith("sk-"):
        return "sk-••••"
    prefix = raw[:4] if len(raw) >= 8 else ""
    return f"{prefix}••••" if prefix else "••••"


def compute_pkce_s256_challenge(code_verifier: str) -> str:
    """RFC 7636 S256 PKCE code challenge: base64url(sha256(verifier)) without padding."""
    digest = hashlib.sha256(str(code_verifier).encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _atomic_write_0600(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    tmp = target.parent / f".{target.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        mv = memoryview(data)
        total = 0
        while total < len(mv):
            written = os.write(fd, mv[total:])
            if written <= 0:
                raise OSError("Short write while persisting credential file")
            total += written
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    os.close(fd)
    if os.name == "posix":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            try:
                os.unlink(str(tmp))
            except OSError:
                pass
            raise
    else:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    try:
        os.replace(str(tmp), str(target))
    except Exception:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    if os.name == "posix":
        os.chmod(target, 0o600)
    else:
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass


def _ctr_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    offset = 0
    counter = 0
    while offset < len(data):
        block = hashlib.sha256(key + nonce + struct.pack(">I", counter)).digest()
        chunk = data[offset : offset + len(block)]
        for i, b in enumerate(chunk):
            out[offset + i] = b ^ block[i]
        offset += len(chunk)
        counter += 1
    return bytes(out)


def _derive_vault_keys(master: bytes, salt: bytes) -> tuple[bytes, bytes]:
    dk = hashlib.scrypt(master, salt=salt, n=16384, r=8, p=1, dklen=64)
    return dk[:32], dk[32:]


def encrypt_vault_payload(plaintext_obj: dict[str, str], master_key: bytes) -> dict[str, Any]:
    """Encrypt JSON dict with scrypt + SHA-256 CTR + HMAC-SHA256 (Encrypt-then-MAC)."""
    salt = os.urandom(16)
    nonce = os.urandom(16)
    enc_key, mac_key = _derive_vault_keys(master_key, salt)
    pt = json.dumps(plaintext_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ct = _ctr_xor(enc_key, nonce, pt)
    mac = hmac.new(mac_key, b"kvdeck.vault.v1" + salt + nonce + ct, hashlib.sha256).digest()
    return {
        "schema": "kvdeck.cloud_credentials.enc.v1",
        "kdf": "scrypt",
        "salt": base64.urlsafe_b64encode(salt).decode("ascii"),
        "nonce": base64.urlsafe_b64encode(nonce).decode("ascii"),
        "ciphertext": base64.urlsafe_b64encode(ct).decode("ascii"),
        "mac": base64.urlsafe_b64encode(mac).decode("ascii"),
    }


def decrypt_vault_payload(envelope: dict[str, Any], master_key: bytes) -> dict[str, str]:
    """Verify HMAC-SHA256 via constant-time compare and decrypt vault payload."""
    if not isinstance(envelope, dict) or envelope.get("schema") != "kvdeck.cloud_credentials.enc.v1":
        raise ValueError("Invalid encrypted credential vault schema")
    try:
        salt = base64.urlsafe_b64decode(str(envelope["salt"]).encode("ascii"))
        nonce = base64.urlsafe_b64decode(str(envelope["nonce"]).encode("ascii"))
        ct = base64.urlsafe_b64decode(str(envelope["ciphertext"]).encode("ascii"))
        mac_given = base64.urlsafe_b64decode(str(envelope["mac"]).encode("ascii"))
    except Exception as exc:
        raise ValueError("Corrupted credential vault encoding") from exc

    enc_key, mac_key = _derive_vault_keys(master_key, salt)
    mac_expected = hmac.new(mac_key, b"kvdeck.vault.v1" + salt + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(mac_given, mac_expected):
        raise ValueError("Credential vault integrity check failed (HMAC mismatch)")

    pt = _ctr_xor(enc_key, nonce, ct)
    parsed = json.loads(pt.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Decrypted credential vault payload must be a mapping")
    return {str(k): str(v) for k, v in parsed.items() if isinstance(v, str) and v.strip()}


class TieredSecretStore:
    """Zero-dependency 3-tier local secret store (Env -> OS Keyring -> Encrypted 0600 File)."""

    def __init__(
        self,
        *,
        config_dir: Optional[Path] = None,
        store_mode: str = "auto",
        subprocess_runner: Any = None,
    ) -> None:
        self.config_dir = (
            Path(config_dir).expanduser().resolve()
            if config_dir is not None
            else (Path.home() / ".config" / "kvdeck").resolve()
        )
        self.cred_file = self.config_dir / "cloud_credentials.json"
        self.vault_key_file = self.config_dir / ".vault.key"
        self.store_mode = str(store_mode or "auto").strip().lower()
        self._runner = subprocess_runner or subprocess.run
        self._lock = threading.RLock()
        self._keyring_available_cache: Optional[bool] = None

    def _get_or_create_master_key(self) -> bytes:
        env_key = os.environ.get("KVDECK_MASTER_KEY", "").strip()
        if env_key:
            return env_key.encode("utf-8")
        if self.vault_key_file.is_file():
            raw = self.vault_key_file.read_bytes().strip()
            if raw:
                return raw
        key_bytes = base64.urlsafe_b64encode(os.urandom(32))
        _atomic_write_0600(self.vault_key_file, key_bytes + b"\n")
        return key_bytes

    def _has_os_keyring(self) -> bool:
        if self.store_mode == "file":
            return False
        if self.store_mode == "keyring":
            return True
        if self._keyring_available_cache is not None:
            return self._keyring_available_cache

        if sys.platform == "darwin":
            ok = bool(shutil.which("security"))
            self._keyring_available_cache = ok
            return ok

        secret_tool = shutil.which("secret-tool")
        if not secret_tool or not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            self._keyring_available_cache = False
            return False
        try:
            proc = self._runner(
                [secret_tool, "lookup", "service", "kvdeck-studio", "provider", "__probe__"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            # rc 0 (found) or 1 (not found) both mean Secret Service D-Bus is alive!
            ok = proc.returncode in (0, 1)
        except Exception:
            ok = False
        self._keyring_available_cache = ok
        return ok

    def _keyring_store(self, provider: str, secret: str) -> bool:
        if sys.platform == "darwin":
            cmd = [
                "security",
                "add-generic-password",
                "-U",
                "-s",
                "kvdeck-studio",
                "-a",
                provider,
                "-w",
                secret,
            ]
            proc = self._runner(cmd, capture_output=True, text=True, timeout=4.0, check=False)
            return proc.returncode == 0

        secret_tool = shutil.which("secret-tool") or "secret-tool"
        # Pass secret STRICTLY via stdin (`input=secret`), NEVER in argv!
        cmd = [
            secret_tool,
            "store",
            f"--label=KVDeck Studio Cloud Key ({provider})",
            "service",
            "kvdeck-studio",
            "provider",
            provider,
        ]
        proc = self._runner(cmd, input=secret, capture_output=True, text=True, timeout=4.0, check=False)
        return proc.returncode == 0

    def _keyring_lookup(self, provider: str) -> Optional[str]:
        if sys.platform == "darwin":
            cmd = ["security", "find-generic-password", "-s", "kvdeck-studio", "-a", provider, "-w"]
            proc = self._runner(cmd, capture_output=True, text=True, timeout=3.0, check=False)
            return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

        secret_tool = shutil.which("secret-tool") or "secret-tool"
        cmd = [secret_tool, "lookup", "service", "kvdeck-studio", "provider", provider]
        proc = self._runner(cmd, capture_output=True, text=True, timeout=3.0, check=False)
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

    def _keyring_clear(self, provider: str) -> None:
        if sys.platform == "darwin":
            cmd = ["security", "delete-generic-password", "-s", "kvdeck-studio", "-a", provider]
            self._runner(cmd, capture_output=True, text=True, timeout=3.0, check=False)
            return
        secret_tool = shutil.which("secret-tool") or "secret-tool"
        cmd = [secret_tool, "clear", "service", "kvdeck-studio", "provider", provider]
        self._runner(cmd, capture_output=True, text=True, timeout=3.0, check=False)

    def _read_file_vault(self) -> dict[str, str]:
        if not self.cred_file.is_file():
            return {}
        raw = json.loads(self.cred_file.read_text(encoding="utf-8"))
        master = self._get_or_create_master_key()
        return decrypt_vault_payload(raw, master)

    def _write_file_vault(self, mapping: dict[str, str]) -> None:
        master = self._get_or_create_master_key()
        env = encrypt_vault_payload(mapping, master)
        data = (json.dumps(env, indent=2) + "\n").encode("utf-8")
        _atomic_write_0600(self.cred_file, data)

    def set_secret(self, provider: str, secret: str) -> str:
        """Store secret in OS Keyring if available, else encrypted 0600 file. Returns backend name."""
        clean = str(secret or "").strip()
        if not clean:
            raise ValueError("Secret key must be non-empty")
        with self._lock:
            if self._has_os_keyring():
                try:
                    if self._keyring_store(provider, clean):
                        # Remove any stale fallback entry for this provider
                        self._delete_from_file_vault(provider)
                        return "os_keyring"
                except Exception:
                    pass
            mapping = {}
            try:
                mapping = self._read_file_vault()
            except Exception:
                mapping = {}
            mapping[provider] = clean
            self._write_file_vault(mapping)
            return "encrypted_file"

    def _delete_from_file_vault(self, provider: str) -> None:
        if not self.cred_file.is_file():
            return
        try:
            mapping = self._read_file_vault()
        except Exception:
            return
        if provider in mapping:
            mapping.pop(provider, None)
            self._write_file_vault(mapping)

    def get_secret(self, provider: str) -> tuple[Optional[str], Optional[str]]:
        """Retrieve (secret, storage_backend) checking Env -> OS Keyring -> Encrypted File."""
        env_var = PROVIDER_ENV_VARS.get(provider)
        if env_var:
            env_val = os.environ.get(env_var, "").strip() or (os.environ.get("GOOGLE_API_KEY", "").strip() if provider == GEMINI else "")
            if env_val:
                return env_val, "env"

        with self._lock:
            if self._has_os_keyring():
                try:
                    val = self._keyring_lookup(provider)
                    if val:
                        return val, "os_keyring"
                except Exception:
                    pass
            if self.cred_file.is_file():
                try:
                    mapping = self._read_file_vault()
                    val = mapping.get(provider)
                    if val:
                        return val, "encrypted_file"
                except Exception:
                    pass
        return None, None

    def delete_secret(self, provider: str) -> None:
        with self._lock:
            if self._has_os_keyring():
                try:
                    self._keyring_clear(provider)
                except Exception:
                    pass
            self._delete_from_file_vault(provider)


def _format_release_date(created_ts: Any) -> tuple[int, str]:
    try:
        ts = int(float(created_ts))
    except (TypeError, ValueError):
        return 0, ""
    if ts <= 0:
        return 0, ""
    dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    return ts, dt.strftime("%Y-%m-%d")


def filter_and_sort_openrouter_models(
    raw_models: list[dict[str, Any]],
    *,
    free_only: bool = False,
    sort: str = "newest",
    query: str = "",
) -> list[dict[str, Any]]:
    """Pure helper: normalize, filter (`free_only`, `query`), and sort OpenRouter models."""
    q = str(query or "").strip().lower()
    sort_key = str(sort or "newest").strip().lower()
    if sort_key not in ("newest", "oldest", "context", "name"):
        sort_key = "newest"

    normalized: list[dict[str, Any]] = []
    for item in raw_models or []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        name = str(item.get("name") or mid).strip()
        created_ts, release_date = _format_release_date(item.get("created"))
        ctx_len, max_comp = openrouters_limits(item)
        pricing_raw = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
        free = is_free(pricing_raw)

        if free_only and not free:
            continue
        if q and q not in mid.lower() and q not in name.lower():
            continue

        normalized.append(
            {
                "id": mid,
                "name": name,
                "created": created_ts,
                "release_date": release_date,
                "context_length": ctx_len,
                "max_completion_tokens": max_comp,
                "pricing": {
                    "prompt": str(pricing_raw.get("prompt", "")),
                    "completion": str(pricing_raw.get("completion", "")),
                },
                "is_free": free,
            }
        )

    if sort_key == "newest":
        normalized.sort(key=lambda m: (-int(m["created"]), m["id"].lower()))
    elif sort_key == "oldest":
        normalized.sort(key=lambda m: (int(m["created"]) if int(m["created"]) > 0 else 10**12, m["id"].lower()))
    elif sort_key == "context":
        normalized.sort(key=lambda m: (-int(m["context_length"]), -int(m["created"]), m["id"].lower()))
    elif sort_key == "name":
        normalized.sort(key=lambda m: (m["name"].lower(), m["id"].lower()))
    return normalized


def build_anthropic_messages_payload(
    messages: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int = DEFAULT_OUTPUT_ALLOWANCE,
    provider_max_tokens: Optional[int] = None,
    limits: Optional[OutputLimits] = None,
    own_address: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate OpenAI-style chat messages to Anthropic Messages API format.

    The allowance is never above what the model allows, nor above `provider_max_tokens` if that is given. At an address of
    the person's own `provider_max_tokens` may also be more than KVDeck's table says."""
    system_parts: list[str] = []
    conv: list[dict[str, Any]] = []
    for m in messages or []:
        role = str(m.get("role") or "user").strip().lower()
        content = str(m.get("content") or "")
        if role == "system":
            if content.strip():
                system_parts.append(content)
        elif content.strip():  # the API refuses empty text, also far back in the conversation
            mapped_role = "assistant" if role == "assistant" else "user"
            if not conv and mapped_role == "assistant":
                conv.append({"role": "user", "content": "Continue."})  # a conversation begins with the user
            conv.append({"role": mapped_role, "content": content})
    if not conv:
        conv.append({"role": "user", "content": ""})

    requested = max(DEFAULT_MIN_THINKING_MAX_TOKENS, int(max_tokens or DEFAULT_OUTPUT_ALLOWANCE))
    ceiling = (limits or OutputLimits(CLAUDE)).of(str(model), int(provider_max_tokens or 0) if own_address else 0)
    if provider_max_tokens:
        ceiling = max(1, min(ceiling, int(provider_max_tokens)))
    effective = min(requested, ceiling)
    clamped = effective < requested

    payload: dict[str, Any] = {
        "model": str(model),
        "max_tokens": effective,
        "messages": conv,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)

    receipt = {
        "requested_max_tokens": requested,
        "effective_max_tokens": effective,
        "provider_clamped": clamped,
        "provider_ceiling": ceiling,
    }
    return payload, receipt


def parse_anthropic_response(data: dict[str, Any]) -> dict[str, Any]:
    """Extract content, thinking blocks, and usage from an Anthropic Messages JSON response."""
    content_parts: list[str] = []
    think_parts: list[str] = []
    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype == "thinking":
            think_parts.append(str(block.get("thinking") or ""))
        elif btype == "text":
            content_parts.append(str(block.get("text") or ""))
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "content": "".join(content_parts),
        "think": "".join(think_parts),
        "usage": {
            "prompt_tokens": int(usage.get("input_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or 0),
        },
        "stop_reason": str(data.get("stop_reason") or "stop"),
    }


def claude_end_in_words(data: dict[str, Any], *, who: str, has_answer: bool, max_tokens: int) -> str:
    """What the person must know about how Claude's answer ended. Empty: it is whole."""
    reason = str(data.get("stop_reason") or "")
    if reason == "refusal":
        return declined(who, str((data.get("stop_details") or {}).get("category") or ""))
    if reason == "max_tokens":
        used = f"the {max_tokens:,} output tokens that it may use"
        return f"The answer stops here: Claude has used up {used}." if has_answer else f"Claude used up {used} while thinking and wrote no answer."
    if reason == "model_context_window_exceeded":
        said = "The answer stops here" if has_answer else "Claude wrote no answer"
        return f"{said}: this conversation has filled the model's context window. Start a new one."
    return "" if has_answer else f"Claude sent no answer (stop reason: {reason or 'none'})."


def build_openai_compat_payload(
    messages: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int = DEFAULT_OUTPUT_ALLOWANCE,
    provider_max_tokens: Optional[int] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build OpenAI / OpenRouter chat completions payload honoring >= 65536 floor when supported."""
    requested = max(DEFAULT_MIN_THINKING_MAX_TOKENS, int(max_tokens or DEFAULT_OUTPUT_ALLOWANCE))
    effective = requested
    clamped = False
    if provider_max_tokens is not None and int(provider_max_tokens) > 0 and requested > int(provider_max_tokens):
        effective = int(provider_max_tokens)
        clamped = True
    payload = {
        "model": str(model),
        "messages": list(messages or []),
        "max_tokens": effective,
        "stream": False,
    }
    receipt = {
        "requested_max_tokens": requested,
        "effective_max_tokens": effective,
        "provider_clamped": clamped,
        "provider_ceiling": int(provider_max_tokens) if provider_max_tokens else effective,
    }
    return payload, receipt


class CloudProviderManager:
    """Manages opt-in cloud model settings, PKCE state, OpenRouter catalog cache & chat dispatch."""

    def __init__(
        self,
        *,
        config_dir: Optional[Path] = None,
        store_mode: str = "auto",
        subprocess_runner: Any = None,
        openrouter_keys_url: str = OPENROUTER_KEYS_EXCHANGE_URL,
        openrouter_models_url: str = OPENROUTER_MODELS_URL,
        openrouter_chat_url: str = OPENROUTER_CHAT_URL,
        anthropic_messages_url: str = ANTHROPIC_MESSAGES_URL,
    ) -> None:
        self.config_dir = (
            Path(config_dir).expanduser().resolve()
            if config_dir is not None
            else (Path.home() / ".config" / "kvdeck").resolve()
        )
        self.settings_file = self.config_dir / "cloud_settings.json"
        self.secret_store = TieredSecretStore(
            config_dir=self.config_dir,
            store_mode=store_mode,
            subprocess_runner=subprocess_runner,
        )
        self.openrouter_keys_url = openrouter_keys_url
        self.openrouter_models_url = openrouter_models_url
        self.openrouter_chat_url = openrouter_chat_url
        self.anthropic_messages_url = anthropic_messages_url
        self._lock = threading.RLock()
        self._pkce_pending: dict[str, dict[str, Any]] = {}
        self._claude_limits: dict[str, OutputLimits] = {}  # by address
        self._openai_limits = OutputLimits(OPENAI)
        self._chat_adapters: dict[tuple[str, ...], Any] = {}
        self.lists = Lists(self.config_dir / "cloud_models.json")
        self._settings: dict[str, Any] = self._load_settings()

    def _default_settings(self) -> dict[str, Any]:
        return {
            "version": SETTINGS_VERSION,
            "enable_cloud_models": False,
            "orchestrator_model": "local:default",
            "executor_model": "local:default",
            "providers": {
                "openrouter": {
                    "base_url": OPENROUTER_CHAT_URL,
                    "default_model": "",  # the person chooses in the menu
                    "marked": [],  # models that always stand in the menu
                    "last_used": [],  # the latest first
                    "free_only": False,  # the switch over the list of models, as it was left
                    "session_request_cap": 0,
                    "session_spend_cap_usd": 0.0,
                    "requests_used": 0,
                },
                "openai_compat": {
                    "base_url": OFFICIAL_ADDRESSES[OPENAI] + OPENAI_PATH,
                    "default_model": "",  # the person chooses in the menu
                    "session_request_cap": 0,
                    "session_spend_cap_usd": 0.0,
                    "requests_used": 0,
                },
                "anthropic": {
                    "base_url": OFFICIAL_ADDRESSES[CLAUDE] + CLAUDE_PATH,
                    "default_model": "",  # the person chooses in the menu
                    "session_request_cap": 0,
                    "session_spend_cap_usd": 0.0,
                    "requests_used": 0,
                },
                "gemini": {
                    "base_url": OFFICIAL_ADDRESSES[GEMINI],
                    "default_model": "",  # the person chooses in the menu
                    "session_request_cap": 0,
                    "session_spend_cap_usd": 0.0,
                    "requests_used": 0,
                },
            },
        }

    def _load_settings(self) -> dict[str, Any]:
        base = self._default_settings()
        if not self.settings_file.is_file():
            return base
        try:
            raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return base
            base["enable_cloud_models"] = bool(raw.get("enable_cloud_models", False))
            if raw.get("orchestrator_model"):
                base["orchestrator_model"] = str(raw["orchestrator_model"])
            if raw.get("executor_model"):
                base["executor_model"] = str(raw["executor_model"])
            provs = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
            for pid in VALID_PROVIDERS:
                if isinstance(provs.get(pid), dict):
                    for k in ("base_url", "key_address", "default_model", "session_request_cap", "session_spend_cap_usd",):
                        if k in provs[pid]:
                            base["providers"][pid][k] = provs[pid][k]
            theirs = provs.get("openrouter") if isinstance(provs.get("openrouter"), dict) else {}
            base["providers"]["openrouter"]["free_only"] = bool(theirs.get("free_only"))
            for k in ("marked", "last_used"):
                base["providers"]["openrouter"][k] = [m for m in theirs.get(k) or () if isinstance(m, str)]
            # After its move, whatever stands there is the person's own choice. A server of their own may well have the old name.
            done = int(raw.get("version") or 0)
            claude_at = self._claude_address(base["providers"]["anthropic"], self._env_key(CLAUDE))
            if done < 2 and is_official(CLAUDE, claude_at, CLAUDE_PATH):
                self._replace_saved_preset(base, "anthropic", OLD_SAVED_CLAUDE_DEFAULT, DEFAULT_MODELS[CLAUDE])
            openai_at = str(base["providers"]["openai_compat"]["base_url"] or OFFICIAL_ADDRESSES[OPENAI] + OPENAI_PATH)
            if done < 3 and is_official(OPENAI, openai_at, OPENAI_PATH):
                self._replace_saved_preset(base, "openai_compat", OLD_SAVED_OPENAI_DEFAULT, DEFAULT_MODELS[OPENAI])
        except Exception:
            pass
        return base

    @staticmethod
    def _replace_saved_preset(settings: dict[str, Any], provider: str, old: str, new: str) -> None:
        if settings["providers"][provider]["default_model"] == old:
            settings["providers"][provider]["default_model"] = ""  # nobody has chosen it
        for role in ("orchestrator_model", "executor_model"):
            if settings[role] == f"{provider}:{old}":
                settings[role] = f"{provider}:{new}"

    def _claude_address(self, pconf: dict[str, Any], key_from: Optional[str]) -> str:
        """The address in the settings. KVDeck itself puts the official one there, so in its place ANTHROPIC_BASE_URL counts, but only
        for a key from the environment too. A key that was saved here goes where the page said when it was saved."""
        url = str(pconf.get("base_url") or self.anthropic_messages_url)
        if not is_official(CLAUDE, url, CLAUDE_PATH):
            return url
        return usual_address(CLAUDE) + CLAUDE_PATH if key_from == "env" else str(pconf.get("key_address") or url)

    @staticmethod
    def _env_key(provider: str) -> Optional[str]:
        return "env" if os.environ.get(PROVIDER_ENV_VARS[provider], "").strip() else None

    def _save_settings(self) -> None:
        # Never persist secrets in cloud_settings.json
        data = (json.dumps(self._settings, indent=2) + "\n").encode("utf-8")
        _atomic_write_0600(self.settings_file, data)

    @property
    def enable_cloud_models(self) -> bool:
        with self._lock:
            return bool(self._settings.get("enable_cloud_models", False))

    def _keys(self) -> dict[str, tuple[Optional[str], Optional[str]]]:
        """Every provider's key and where it stands. Reading one from the file takes a moment, so it is read once for all that needs it."""
        return {pid: self.secret_store.get_secret(pid) for pid in VALID_PROVIDERS}

    def get_public_state(self, keys: Optional[Mapping[str, tuple[Optional[str], Optional[str]]]] = None) -> dict[str, Any]:
        """Return sanitized provider state (masked keys ONLY, NEVER raw secrets)."""
        with self._lock:
            keys = keys or self._keys()
            providers_out: dict[str, Any] = {}
            for pid in VALID_PROVIDERS:
                pconf = dict(self._settings["providers"][pid])
                secret, backend = keys[pid]
                providers_out[pid] = {
                    "id": pid,
                    "connected": bool(secret),
                    "storage_backend": backend or "none",
                    "masked_key": mask_api_key(secret) if secret else "",
                    "base_url": self._claude_address(pconf, backend) if pid == CLAUDE else str(pconf.get("base_url") or ""),
                    "default_model": str(pconf.get("default_model") or ""),
                    "session_request_cap": int(pconf.get("session_request_cap") or 0),
                    "session_spend_cap_usd": float(pconf.get("session_spend_cap_usd") or 0.0),
                    "requests_used": int(pconf.get("requests_used") or 0),
                    **{k: pconf[k] for k in ("marked", "last_used", "free_only") if k in pconf},
                }
            return {
                "ok": True,
                "enable_cloud_models": bool(self._settings.get("enable_cloud_models", False)),
                "orchestrator_model": str(self._settings.get("orchestrator_model") or "local:default"),
                "executor_model": str(self._settings.get("executor_model") or "local:default"),
                "providers": providers_out,
                "answerers": self._answerers(providers_out, keys),
            }

    def _address(self, provider: str, key_from: Optional[str]) -> str:
        """Where the chat's questions to a service go, without the path, which the adapters add themselves."""
        pconf = self._settings["providers"][provider]
        if provider == CLAUDE:
            return self._claude_address(pconf, key_from).rstrip("/").removesuffix(CLAUDE_PATH)
        url = str(pconf.get("base_url") or "").rstrip("/")
        if provider == GEMINI:
            return usual_address(GEMINI) if key_from == "env" and is_official(GEMINI, url) else url
        return url.removesuffix(OPENAI_PATH)

    def _lists_at(self, provider: str, key_from: Optional[str]) -> str:
        """Where a service's list of models is asked for."""
        return self.openrouter_models_url.removesuffix("/v1/models") if provider == "openrouter" else self._address(provider, key_from)

    def _answerers(self, providers: Mapping[str, Mapping[str, Any]], keys: Mapping[str, tuple[Optional[str], Optional[str]]]) -> list[dict[str, Any]]:
        """The connected services, each with the models that a person can choose for a conversation. Nobody is asked here."""
        if not self._settings.get("enable_cloud_models"):
            return []
        out = []
        for pid, p in providers.items():
            if pid not in SERVICE_OF or not p["connected"]:
                continue
            key, key_from = keys[pid]
            address = self._address(pid, key_from)
            models = self._openrouters() if pid == "openrouter" else self._models(pid, address, key or "", p["default_model"])
            out.append({"choice": f"{pid}:{p['default_model']}", "model": p["default_model"], **self.named(pid, address), **models})
        return out

    def _models(self, pid: str, address: str, key: str, saved: str) -> dict[str, Any]:
        """`models`: as the service lists them. `asked_at` is 0 before its first answer; then they are the names that KVDeck knew before.
        `gone`: names that are not listed (any more), with the one that the maker's page names in their place."""
        service, kept = SERVICE_OF[pid], self.lists.kept(SERVICE_OF[pid], address, key)
        known = DEFAULT_MODELS[service] if service != OPENAI or is_official(service, address) else ""  # elsewhere KVDeck knows no names
        models = kept["models"] or [{"id": m, "first": True} for m in dict.fromkeys((saved, known)) if m]
        listed = {m["id"] for m in kept["models"]}
        return {
            "models": [
                {"choice": f"{pid}:{m['id']}", "model": m["id"], "name": m.get("name") or m["id"], "also": undated(m["id"]),
                 "first": bool(m.get("first")), "rank": int(m.get("rank") or 0), "ends": m.get("ends") or "", "ending": bool(m.get("ending"))} for m in models
            ],
            "asked_at": kept["at"], "left_out": kept["left_out"], "trouble": kept["trouble"],
            "gone": {old: new for old in SUCCESSORS[service] if old not in listed and (new := successor(service, old, listed))},
        }

    def _openrouters(self) -> dict[str, Any]:
        """OpenRouter's list as the menu needs it. What the list does not say about a model is not there."""
        kept, conf = self.lists.kept(OPENROUTER, self._lists_at("openrouter", None), ""), self._settings["providers"]["openrouter"]
        return {
            "models": [
                {"choice": f"openrouter:{m['id']}", "model": m["id"], "name": str(m.get("name") or m["id"]), "rank": rank, "free": is_free(m.get("pricing")),
                 "ends": day[0] if (day := re.match(r"\d{4}-\d\d-\d\d", str(m.get("expiration_date") or ""))) else "",
                 **({"price": [str(m["pricing"].get(k) or "") for k in ("prompt", "completion")]} if isinstance(m.get("pricing"), dict) else {}),
                 **({"window": window} if (window := openrouters_limits(m)[0]) else {}),
                 **({"tools": takes(m, "tools")} if "supported_parameters" in m else {})}
                for rank, m in enumerate(kept["models"])
            ],
            "asked_at": kept["at"], "trouble": kept["trouble"], "marked": conf["marked"], "last_used": conf["last_used"], "free_only": conf["free_only"],
        }

    def ask_for_models(self) -> dict[str, Any]:
        """The state with every connected service's own list of models. A list that is missing or old is asked for, side by side."""
        with self._lock:
            keys = self._keys()
            to_ask = [(SERVICE_OF[pid], self._lists_at(pid, keys[pid][1]), "" if pid == "openrouter" else keys[pid][0]) for pid in SERVICE_OF if self.enable_cloud_models and keys[pid][0]]
        asking = [threading.Thread(target=self.lists.now, args=a, daemon=True) for a in to_ask]
        for t in asking:
            t.start()
        for t in asking:
            t.join()
        return self.get_public_state(keys)

    @staticmethod
    def named(provider: str, address: str) -> dict[str, Any]:
        """`name` as the page shows it; `away`: what is sent there leaves this computer."""
        service, host = SERVICE_OF[provider], urllib.parse.urlsplit(address).netloc.rsplit("@", 1)[-1]
        return {
            "name": NAMES[service] if is_official(service, address) or service != OPENAI else host,
            "address": host, "away": (urllib.parse.urlsplit(address).hostname or "") not in LOOPBACK_HOSTS,
        }

    def answerer(self, choice: str, *, asks: bool = True) -> Any:
        """The adapter for `provider:model`, as a conversation keeps it. Raises in plain words if it cannot answer.

        `asks`: for a question, which counts towards the person's own limit."""
        pid, _, model = str(choice).partition(":")
        if pid not in SERVICE_OF or not model.strip():
            raise ValueError(f"KVDeck does not know the model {choice!r}. Nothing was sent.")
        what = f"{NAMES[SERVICE_OF[pid]]} is chosen for this conversation, but"
        if not self.enable_cloud_models:
            raise PermissionError(f"{what} cloud models are turned off (Settings, Models & Cloud). Nothing was sent.")
        key, key_from = self.secret_store.get_secret(pid)
        if not key:
            raise PermissionError(f"{what} it is not connected (Settings, Models & Cloud). Nothing was sent.")
        from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, OpenAIFallbackAdapter, OpenRouterAdapter

        listed: dict[str, Any] = {}
        if pid == "openrouter":  # its list says what this model takes; before the lock, because asking can take a moment
            look = self.lists.now if asks else self.lists.kept
            listed = next((m for m in look(OPENROUTER, self._lists_at(pid, key_from), "")["models"] if m["id"] == model), {})
        with self._lock:
            address = self._address(pid, key_from)
            conf = self._settings["providers"][pid]
            if pid in ("openai_compat", "openrouter") and not str(conf.get("base_url") or "").rstrip("/").endswith(OPENAI_PATH):
                raise ValueError(f"The address of {'OpenRouter' if pid == 'openrouter' else 'the OpenAI-compatible endpoint'} must end with {OPENAI_PATH} to answer here. Nothing was sent.")
            cap, used = int(conf.get("session_request_cap") or 0), int(conf.get("requests_used") or 0)
            if cap and used >= cap:
                raise PermissionError(f"{what} your own limit of {cap} questions is reached. Nothing was sent.")
            conf["requests_used"] = used + asks
            if asks and pid == "openrouter" and conf["last_used"][:1] != [model]:
                conf["last_used"] = [model, *(m for m in conf["last_used"] if m != model)][:LAST_USED]
                self._save_settings()
            this = (pid, address, model, hashlib.sha256(key.encode()).hexdigest())
            if this not in self._chat_adapters:  # kept, because it learns the limits of its service
                make = {CLAUDE: AnthropicAdapter, GEMINI: GeminiAdapter, OPENROUTER: OpenRouterAdapter}.get(pid, OpenAIFallbackAdapter)
                adapter = make(base_url=address, api_key=key, default_model=model)
                adapter.answers_as = {"choice": choice, "service": SERVICE_OF[pid], "model": model, **self.named(pid, address)}
                self._chat_adapters[this] = adapter
            if pid == "openrouter":
                self._chat_adapters[this].listed = listed
            return self._chat_adapters[this]

    def update_config(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "enable_cloud_models" in body:
                self._settings["enable_cloud_models"] = bool(body["enable_cloud_models"])
            if body.get("orchestrator_model"):
                self._settings["orchestrator_model"] = str(body["orchestrator_model"]).strip()
            if body.get("executor_model"):
                self._settings["executor_model"] = str(body["executor_model"]).strip()

            provider = str(body.get("provider") or "").strip().lower()
            if provider:
                if provider not in VALID_PROVIDERS:
                    raise ValueError(f"Unsupported cloud provider: {provider!r}")
                pconf = self._settings["providers"][provider]
                if body.get("base_url"):
                    url = str(body["base_url"]).strip()
                    parsed = urllib.parse.urlparse(url)
                    if parsed.scheme not in ("http", "https") or not parsed.netloc:
                        raise ValueError("base_url must be a valid http(s) URL")
                    pconf["base_url"] = url
                    pconf.pop("key_address", None)
                if body.get("default_model") or "default_model" in body and provider in SERVICE_OF:  # an empty one: from the service's list
                    pconf["default_model"] = str(body["default_model"] or "").strip()
                if "session_request_cap" in body:
                    pconf["session_request_cap"] = max(0, int(body["session_request_cap"] or 0))
                if "session_spend_cap_usd" in body:
                    pconf["session_spend_cap_usd"] = max(0.0, float(body["session_spend_cap_usd"] or 0.0))
                if provider == "openrouter" and "free_only" in body:
                    pconf["free_only"] = bool(body["free_only"])
                if provider == "openrouter" and (name := str(body.get("mark") or "").strip()):
                    pconf["marked"] = [m for m in pconf["marked"] if m != name] + ([name] if body.get("marked", True) else [])
                if body.get("api_key"):
                    if provider == CLAUDE:
                        pconf["key_address"] = self._claude_address(pconf, self._env_key(CLAUDE))  # what the page shows now
                    self.secret_store.set_secret(provider, str(body["api_key"]).strip())

            self._save_settings()
            return self.get_public_state()

    def disconnect_provider(self, provider: str) -> dict[str, Any]:
        pid = str(provider or "").strip().lower()
        if pid not in VALID_PROVIDERS:
            raise KeyError(f"Unknown cloud provider: {pid!r}")
        with self._lock:
            self.secret_store.delete_secret(pid)
            self._settings["providers"][pid]["requests_used"] = 0
            self._save_settings()
            return self.get_public_state()

    def _purge_expired_pkce(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._pkce_pending.items() if now - v["created_mono"] > PKCE_TTL_SECONDS]
        for k in expired:
            self._pkce_pending.pop(k, None)

    def start_openrouter_pkce(self, origin: str) -> dict[str, Any]:
        if not self.enable_cloud_models:
            raise PermissionError("Cloud models are disabled (enable_cloud_models=False)")
        parsed = urllib.parse.urlparse(str(origin or "").strip())
        host = (parsed.hostname or "").lower()
        if (
            parsed.scheme not in ("http", "https")
            or host not in LOOPBACK_HOSTS
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("OpenRouter OAuth PKCE callback origin must be localhost or 127.0.0.1")

        clean_origin = f"{parsed.scheme}://{parsed.netloc}"
        verifier = secrets.token_urlsafe(32)
        state_tok = secrets.token_urlsafe(24)
        challenge = compute_pkce_s256_challenge(verifier)
        callback_url = f"{clean_origin}/api/studio/auth/openrouter/callback?state={urllib.parse.quote(state_tok, safe='')}"
        auth_url = (
            f"{OPENROUTER_AUTH_BASE}"
            f"?callback_url={urllib.parse.quote(callback_url, safe='')}"
            f"&code_challenge={urllib.parse.quote(challenge, safe='')}"
            f"&code_challenge_method=S256"
        )
        with self._lock:
            self._purge_expired_pkce()
            self._pkce_pending[state_tok] = {
                "code_verifier": verifier,
                "code_challenge": challenge,
                "callback_url": callback_url,
                "created_mono": time.monotonic(),
            }
        return {
            "ok": True,
            "auth_url": auth_url,
            "callback_url": callback_url,
            "state": state_tok,
            "code_challenge_method": "S256",
            "ttl_seconds": PKCE_TTL_SECONDS,
        }

    def complete_openrouter_pkce(self, *, code: str, state: str) -> dict[str, Any]:
        if not self.enable_cloud_models:
            raise PermissionError("Cloud models are disabled (enable_cloud_models=False)")
        code_clean = str(code or "").strip()
        state_clean = str(state or "").strip()
        if not code_clean or not state_clean:
            raise ValueError("Missing OAuth authorization code or state")

        with self._lock:
            self._purge_expired_pkce()
            entry = self._pkce_pending.pop(state_clean, None)
        if entry is None:
            raise ValueError("Invalid or expired OpenRouter PKCE state")

        payload = json.dumps(
            {
                "code": code_clean,
                "code_verifier": entry["code_verifier"],
                "code_challenge_method": "S256",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.openrouter_keys_url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "KVDeck-Studio/2.0",
            },
        )
        try:
            with open_here(req, timeout=15) as resp:  # the code and its verifier are worth a key: they go to no other address
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            refusal = CloudRefusal(OPENROUTER, "", exc, exc.read(), address=self.openrouter_keys_url, key=entry["code_verifier"], path="/v1/auth/keys")
            raise RuntimeError(f"OpenRouter gave no key. {refusal}".replace(code_clean, "[REDACTED]")) from None
        except Exception as exc:
            raise RuntimeError(redact_secrets(f"OpenRouter PKCE key exchange failed: {exc}")) from exc

        api_key = str(resp_data.get("key") or "").strip()
        if not api_key:
            raise RuntimeError("OpenRouter key exchange did not return a valid API key")

        backend = self.secret_store.set_secret("openrouter", api_key)
        return {
            "ok": True,
            "provider": "openrouter",
            "connected": True,
            "masked_key": mask_api_key(api_key),
            "storage_backend": backend,
        }

    def get_openrouter_models(
        self,
        *,
        free_only: bool = False,
        sort: str = "newest",
        query: str = "",
        refresh: bool = False,
    ) -> dict[str, Any]:
        if not self.enable_cloud_models:
            raise PermissionError("Cloud models are disabled (enable_cloud_models=False)")

        address = self._lists_at("openrouter", None)
        before = self.lists.kept(OPENROUTER, address, "")["at"]
        found = self.lists.now(OPENROUTER, address, "", again=refresh)
        raw_models = found["models"]
        if found["trouble"] and (refresh or not raw_models):
            raise RuntimeError(found["trouble"])

        models = filter_and_sort_openrouter_models(
            raw_models,
            free_only=free_only,
            sort=sort,
            query=query,
        )
        return {
            "ok": True,
            "cached": found["at"] == before,
            "total_count": len(raw_models),
            "filtered_count": len(models),
            "free_only": bool(free_only),
            "sort": sort,
            "query": query,
            "trouble": found["trouble"],
            "models": models,
        }

    def execute_cloud_chat(
        self,
        *,
        provider: str,
        model: Optional[str],
        messages: list[dict[str, Any]],
        max_tokens: int = DEFAULT_OUTPUT_ALLOWANCE,
        provider_max_tokens: Optional[int] = None,
        own_sampling: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Dispatch a single opt-in cloud completion request (fail-closed if disabled or capped)."""
        if not self.enable_cloud_models:
            raise PermissionError("Cloud models are disabled (enable_cloud_models=False)")

        pid = str(provider or "").strip().lower()
        if pid not in VALID_PROVIDERS:
            raise ValueError(f"Unknown cloud provider: {pid!r}")
        if pid == GEMINI:
            raise ValueError("Gemini answers only as the chosen model of a conversation (`answer_with`), not on this way")

        secret, backend = self.secret_store.get_secret(pid)
        if not secret and pid == CLAUDE:
            raise PermissionError(
                "There is no key for Claude yet, so nothing was sent. Enter one under Settings, Models & Cloud, "
                f"Anthropic Messages API, or set {PROVIDER_ENV_VARS[pid]} before you start Studio."
            )
        if not secret:
            raise PermissionError(f"Cloud provider '{pid}' is not connected")

        with self._lock:
            pconf = dict(self._settings["providers"][pid])
            cap = int(pconf.get("session_request_cap") or 0)
            used = int(pconf.get("requests_used") or 0)
            if cap > 0 and used >= cap:
                raise PermissionError(f"Local session request cap ({cap}) reached for '{pid}'")
            self._settings["providers"][pid]["requests_used"] = used + 1

        chosen_model, preset_said = str(model or pconf.get("default_model") or "").strip(), ""
        if not chosen_model and pid == "openrouter":
            raise ValueError("No OpenRouter model is chosen, so nothing was sent. Choose one under Settings, Models & Cloud.")
        if not chosen_model and pid in SERVICE_OF:
            chosen_model, preset_said = preset(SERVICE_OF[pid], self._address(pid, backend), secret, self.lists)
        if not chosen_model:
            raise ValueError(f"No model specified for provider '{pid}'")

        t0 = time.monotonic()
        notice, withdrawn, broke = "", False, False
        if pid == "anthropic":
            url = self._claude_address(pconf, backend)
            headers = {
                "Content-Type": "application/json",
                "x-api-key": secret,
                "anthropic-version": "2023-06-01",
                "User-Agent": "KVDeck-Studio/2.0",
            }
            limits = self._claude_limits.setdefault(url, OutputLimits(CLAUDE))
            who = who_answers(CLAUDE, url, CLAUDE_PATH)
            named = 0
            while True:
                payload, ceiling_receipt = build_anthropic_messages_payload(
                    messages,
                    model=chosen_model,
                    max_tokens=max_tokens,
                    provider_max_tokens=provider_max_tokens,
                    limits=limits,
                    own_address=not is_official(CLAUDE, url, CLAUDE_PATH),
                )
                if own_sampling:
                    version = _claude_version(chosen_model) if "claude" in chosen_model.lower() else (0, 0)
                    mine = sampling_for(chosen_model, own=own_sampling)
                    payload.update(claude_takes(version, mine)[0] if version != (0, 0) else mine)
                if named:  # once more, with the maximum that the server has named
                    payload["max_tokens"] = named
                    ceiling_receipt.update(effective_max_tokens=named, provider_ceiling=named, provider_clamped=True)
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST", headers=headers)
                try:
                    with open_here(req, timeout=ANSWER_TIMEOUT_S) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    if named:
                        limits.keep(chosen_model, named)
                    break
                except urllib.error.HTTPError as exc:
                    said = exc.read()
                    if exc.code == 400 and not named and (maximum := maximum_in(said, payload["max_tokens"])):
                        named = maximum
                        continue
                    refusal = CloudRefusal(CLAUDE, chosen_model, exc, said, address=url, key=secret, path=CLAUDE_PATH)
                    where = " (Settings, Models & Cloud, Anthropic Messages API)" if refusal.instead else ""
                    if backend != "env" and is_official(CLAUDE, url, CLAUDE_PATH) and not is_official(CLAUDE, usual_address(CLAUDE)):
                        where += " The key saved in Studio goes only to this address; ANTHROPIC_BASE_URL counts for a key in ANTHROPIC_API_KEY."
                    raise RuntimeError(f"{refusal}{where}") from exc
                except Exception as exc:
                    raise RuntimeError(redact_secrets(f"{who} gave no answer: {exc}", secret)) from exc
            parsed = parse_anthropic_response(raw)
            has_answer = bool(parsed["content"].strip())
            notice = claude_end_in_words(raw, who=who, has_answer=has_answer, max_tokens=payload["max_tokens"])
            if notice and not has_answer:
                raise RuntimeError(notice)
            withdrawn = parsed["stop_reason"] == "refusal"  # Claude wants such a turn out of the history, or it goes on refusing
            if withdrawn:
                notice += " What it had begun is shown here but not kept in this conversation."
        else:
            url = str(pconf.get("base_url") or self.openrouter_chat_url)
            payload, ceiling_receipt = build_openai_compat_payload(
                messages,
                model=chosen_model,
                max_tokens=max_tokens,
                provider_max_tokens=provider_max_tokens,
            )
            mine = sampling_for(chosen_model, own=own_sampling)
            if pid == "openrouter":  # only what its list names for the model
                kept = self.lists.kept(OPENROUTER, self._lists_at("openrouter", None), "")["models"]
                listed = next((m for m in kept if m["id"] == chosen_model), {})
                mine = {k: v for k, v in mine.items() if takes(listed, k)}
            payload.update(mine)
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {secret}",
                "User-Agent": "KVDeck-Studio/2.0",
            }
            if pid == "openrouter":
                headers["HTTP-Referer"] = "http://127.0.0.1:8770"
                headers["X-Title"] = "KVDeck Studio v2"
            official = pid == "openai_compat" and is_official(OPENAI, url, OPENAI_PATH)
            named = 0
            while True:
                body = payload
                if official:
                    body = body_for_openai(payload, self._openai_limits, named)
                    sent = body["max_completion_tokens"]
                    if sent < payload["max_tokens"]:
                        ceiling_receipt.update(effective_max_tokens=sent, provider_ceiling=sent, provider_clamped=True)
                req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)
                try:
                    with open_here(req, timeout=ANSWER_TIMEOUT_S) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    if named:
                        self._openai_limits.keep(chosen_model, named)
                    break
                except urllib.error.HTTPError as exc:
                    if official:
                        said = exc.read()
                        if exc.code == 400 and not named and (maximum := maximum_in(said, sent)):
                            named = maximum
                            continue
                        refusal = CloudRefusal(OPENAI, chosen_model, exc, said, address=url, key=secret, path=OPENAI_PATH)
                        where = " (Settings, Models & Cloud, OpenAI-Compatible Endpoint)" if refusal.instead else ""
                        raise RuntimeError(f"{refusal}{where}") from exc
                    raise RuntimeError(redact_secrets(f"{pid} request failed: {exc}")) from exc
                except Exception as exc:
                    raise RuntimeError(redact_secrets(f"{pid} request failed: {exc}")) from exc

            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") if isinstance(choice, dict) else {}
            parsed = {
                "content": str((msg or {}).get("content") or ""),
                "think": str((msg or {}).get("reasoning") or (msg or {}).get("reasoning_content") or ""),
                "usage": raw.get("usage") if isinstance(raw.get("usage"), dict) else {},
                "stop_reason": str((choice or {}).get("finish_reason") or "stop"),
            }
            error = raw.get("error") or (choice or {}).get("error")
            if error or parsed["stop_reason"] in GAVE_UP:
                broke, has_answer = True, bool(parsed["content"].strip())
                who = "OpenRouter" if pid == "openrouter" else who_answers(OPENAI, url, OPENAI_PATH)
                notice = str(broke_off(who, error or "", secret, has_answer=has_answer))
                if not has_answer:
                    raise RuntimeError(notice)

        wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "provider": pid,
            "model": chosen_model,
            "storage_backend": backend,
            "content": parsed["content"],
            "think": parsed["think"],
            "usage": parsed["usage"],
            "stop_reason": parsed["stop_reason"],
            "notice": " ".join(filter(None, (preset_said, notice))),
            "withdrawn": withdrawn,
            "broke_off": broke,
            "receipt": {
                "context_mode": f"cloud:{pid}",
                "provider": pid,
                "model_id": chosen_model,
                "total_ms": wall_ms,
                "max_tokens": ceiling_receipt["effective_max_tokens"],
                "config_receipt": {
                    "effective": {
                        "default_max_tokens": ceiling_receipt["effective_max_tokens"],
                        "requested_max_tokens": ceiling_receipt["requested_max_tokens"],
                        "provider_clamped": ceiling_receipt["provider_clamped"],
                        "provider_ceiling": ceiling_receipt["provider_ceiling"],
                    }
                },
            },
        }

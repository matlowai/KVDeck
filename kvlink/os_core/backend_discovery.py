"""Universal `--backend auto` Discovery & Capability Probing for KVDeck (`kvlink.os_core`).

Pure Python stdlib (zero external deps, zero `torch` import). Probes explicit URLs,
environment overrides (`KVDECK_BACKEND_URL`, `KVDECK_SIDECAR_URL`), or standard local
ports in priority order:

  1. `18091` — Flare / Helios (`flare_kvb`, Tier-1 KV-native + `Lightning-5M`)
  2. `18820` — SGLang (`sglang`, OpenAI-compat + `reasoning_effort`)
  3. `8000`  — vLLM (`vllm`, OpenAI-compat)
  4. `8080`  — llama.cpp (`llama_cpp`, OpenAI-compat / `/props`)
  5. `11434` — Ollama (`ollama`, OpenAI-compat + `/api/tags`)

Any plain OpenAI-compatible server with zero `.kvb` endpoints resolves cleanly to
**Tier-0 Universal Mode** (`kind="openai_compat"`, `tier="text_api"`), preserving
Two-Plane Prefix-Lock, `.kvcore/` Souls, 3-hash AST-CoW, `PytestSubprocessMemoizer`,
`LCARSWatchdog`, `75%` `Δ_goodies` wrap, loop-rescue, and blind `/check` red-teaming,
and upgrades automatically to `.kvb` / `Lightning-5M` when Flare capabilities are detected.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.parse
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS, ServerBusyError
from kvlink.studio.cloud_models import CloudRefusal, CloudTrouble

BACKEND_KIND_FLARE_KVB: str = "flare_kvb"
BACKEND_KIND_SGLANG_IGOR: str = "sglang"
BACKEND_KIND_VLLM: str = "vllm"
BACKEND_KIND_LLAMA_CPP: str = "llama_cpp"
BACKEND_KIND_OLLAMA: str = "ollama"
BACKEND_KIND_OPENAI_COMPAT: str = "openai_compat"
BACKEND_KIND_UNREACHABLE: str = "unreachable"

VALID_BACKEND_KINDS: tuple[str, ...] = (
    BACKEND_KIND_FLARE_KVB,
    BACKEND_KIND_SGLANG_IGOR,
    BACKEND_KIND_VLLM,
    BACKEND_KIND_LLAMA_CPP,
    BACKEND_KIND_OLLAMA,
    BACKEND_KIND_OPENAI_COMPAT,
    BACKEND_KIND_UNREACHABLE,
)

# Where a model server on this computer is looked for, first come first: (port, label, hint_kind). The one list for `kvdeck` and `kvdeck chat`.
STANDARD_LOCAL_BACKEND_PROBES: tuple[tuple[int, str, str], ...] = (
    (8010, "Flare, as in the README", BACKEND_KIND_FLARE_KVB),
    (18091, "Flare", BACKEND_KIND_FLARE_KVB),
    (18820, "SGLang", BACKEND_KIND_SGLANG_IGOR),
    (8000, "vLLM", BACKEND_KIND_VLLM),
    (8080, "llama.cpp", BACKEND_KIND_LLAMA_CPP),
    (11434, "Ollama", BACKEND_KIND_OLLAMA),
    (18095, "llama.cpp with our patch", BACKEND_KIND_LLAMA_CPP),
    (8095, "llama.cpp with our patch", BACKEND_KIND_LLAMA_CPP),
    (1234, "LM Studio", BACKEND_KIND_OPENAI_COMPAT),
)

DEFAULT_FALLBACK_BACKEND_URL: str = "http://127.0.0.1:8010"
DEFAULT_SIDECAR_CANDIDATE_URLS: tuple[str, ...] = ("http://127.0.0.1:18820",)

START_A_SERVER_HINT: str = (
    "Start one first (for example `llama-server -hf <model> --port 8080`, or Ollama), or name the one you have with --backend ADDRESS. "
    "How: \"Start it\" and \"Without such a card\" at https://github.com/matlowai/KVDeck#start-it"
)

_HELIOS_FAILURE = re.compile(r"^Helios /v1/\S+ failed \((\d+)\): (.*)", re.S)


def backend_down_message(url: str, *, auto: bool = False) -> str:
    """Two sentences for a missing model server: what was tried, and what to start."""
    if auto:
        ports = ", ".join(str(port) for port, _, _ in STANDARD_LOCAL_BACKEND_PROBES)
        tried = f"Tried the usual local ports ({ports}) and no model server answered."
    else:
        tried = f"Tried {url or 'the backend'} and no model server answered."
    return f"{tried}\n{START_A_SERVER_HINT}"


NO_LIST = "Cannot validate the Helios brick registry"  # `HeliosAdapter.begin_plan`: the server is away, or too busy to say


def backend_error_message(url: str, exc: BaseException) -> Optional[str]:
    """The same for an error raised in the middle of a turn. None: it is not about the server."""
    if isinstance(exc, (ServerBusyError, CloudTrouble)):
        return str(exc)
    if isinstance(exc, CloudRefusal):
        how = f"\nHere: /model {exc.instead}, or --model {exc.instead} at the start." if exc.instead else ""
        return f"{exc}{how}"
    status: Optional[int] = None
    if isinstance(exc, OSError) and not isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError)):
        return None
    if isinstance(exc, urllib.error.HTTPError):
        status = exc.code
    elif isinstance(exc, RuntimeError):
        if str(exc) == NO_LIST:
            return f"The model server at {url or 'the backend'} did not answer when it was asked which files it has stored. Ask again when it answers."
        failure = _HELIOS_FAILURE.match(str(exc))
        if not failure:
            return None
        if "<urlopen error" not in failure.group(2):
            status = int(failure.group(1))
    if status is None:
        return backend_down_message(url)
    return (
        f"The model server at {url or 'the backend'} answered HTTP {status} to this request.\n"
        "Check that --backend and --adapter fit that server (--adapter openai for llama.cpp, Ollama or vLLM)."
    )


_LOOPBACK_HOSTNAMES: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def normalize_backend_url(raw_url: str) -> str:
    """Normalize an HTTP(S) backend URL by stripping trailing slashes and whitespace."""
    url = str(raw_url or "").strip()
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    return url.rstrip("/")


def classify_url_network_scope(url: str) -> tuple[str, Optional[str]]:
    """Classify a URL host into `loopback`, `private_lan`, `remote`, or `invalid`.

    Returns `(scope, error_message)`. Purely syntactic/IP-based (zero DNS side effects).
    """
    raw = str(url or "").strip()
    if not raw:
        return "invalid", "URL is empty"
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return "invalid", f"Unsupported URL scheme {scheme!r}; expected http or https"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "invalid", f"URL missing hostname: {raw!r}"
    if host in _LOOPBACK_HOSTNAMES or host.endswith(".localhost"):
        return "loopback", None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if host.endswith((".local", ".lan", ".internal")):
            return "private_lan", None
        return "remote", None
    if ip.is_loopback:
        return "loopback", None
    if ip.is_private or ip.is_link_local:
        return "private_lan", None
    return "remote", None


def is_loopback_or_private_lan(url: str) -> bool:
    """Return True iff `url` is a valid HTTP(S) URL targeting loopback or private LAN."""
    scope, err = classify_url_network_scope(url)
    return err is None and scope in ("loopback", "private_lan")


@dataclass(frozen=True)
class DiscoveredBackend:
    """Structured result of probing or auto-discovering an inference backend."""

    url: str
    kind: str
    tier: str  # "kv_native" | "text_api"
    reachable: bool
    models: tuple[str, ...] = ()
    default_model: Optional[str] = None
    has_kvb: bool = False
    supports_lightning_5m: bool = False
    supports_reasoning_effort: bool = False
    health_ok: bool = False
    latency_ms: float = 0.0
    max_model_len: Optional[int] = None
    model_max_lens: dict[str, int] = field(default_factory=dict)
    network_scope: str = "loopback"
    source: str = "explicit"  # "explicit" | "env" | "auto_probe" | "fallback"
    details: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def universal_tier0(self) -> bool:
        """True when running in Tier-0 Universal OpenAI-compatible mode (no `.kvb` endpoints)."""
        return not self.has_kvb

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "kind": self.kind,
            "tier": self.tier,
            "universal_tier0": self.universal_tier0,
            "reachable": self.reachable,
            "models": list(self.models),
            "default_model": self.default_model,
            "max_model_len": self.max_model_len,
            "model_max_lens": dict(self.model_max_lens),
            "has_kvb": self.has_kvb,
            "supports_lightning_5m": self.supports_lightning_5m,
            "supports_reasoning_effort": self.supports_reasoning_effort,
            "health_ok": self.health_ok,
            "latency_ms": round(self.latency_ms, 2),
            "network_scope": self.network_scope,
            "source": self.source,
            "details": dict(self.details),
            "error": self.error,
        }


def _http_get_probe(
    url: str,
    path: str,
    *,
    timeout_s: float = 0.75,
) -> tuple[Optional[int], dict[str, str], Optional[Any], Optional[str]]:
    """Lightweight stdlib GET probe returning `(status_code, headers_lower, parsed_json_or_text, error)`."""
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname
    if not host:
        return None, {}, None, "missing_host"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = (parsed.path or "").rstrip("/")
    req_path = path if path.startswith("/") else f"/{path}"
    if base_path:
        if base_path.endswith("/v1") and req_path.startswith("/v1/"):
            full_path = f"{base_path}{req_path[3:]}"
        else:
            full_path = f"{base_path}{req_path}"
    else:
        full_path = req_path

    conn: Optional[http.client.HTTPConnection] = None
    try:
        eff_timeout = max(0.05, float(timeout_s))
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=eff_timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=eff_timeout)
        conn.request("GET", full_path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read(262_144)
        headers = {k.lower(): v for k, v in resp.getheaders()}
        text = raw.decode("utf-8", errors="replace").strip()
        body: Any = text
        if text.startswith(("{", "[")):
            try:
                body = json.loads(text)
            except Exception:
                body = text
        return int(resp.status), headers, body, None
    except Exception as exc:
        return None, {}, None, str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _extract_models_from_v1_models(body: Any) -> tuple[list[str], list[str], dict[str, int]]:
    """Extract `(model_ids, owned_by_values, model_max_lens)` from an OpenAI `/v1/models` response."""
    model_ids: list[str] = []
    owners: list[str] = []
    max_lens: dict[str, int] = {}
    if isinstance(body, Mapping):
        data = body.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, Mapping):
                    mid = str(item.get("id") or "").strip()
                    if mid:
                        model_ids.append(mid)
                    owner = str(item.get("owned_by") or "").strip().lower()
                    if owner:
                        owners.append(owner)
                    for len_key in ("max_model_len", "context_window", "max_context_length", "n_ctx"):
                        raw_len = item.get(len_key)
                        if isinstance(raw_len, (int, float)) and int(raw_len) > 0:
                            if mid:
                                max_lens[mid] = int(raw_len)
                            break
        elif isinstance(body.get("models"), list):
            for item in body["models"]:
                if isinstance(item, Mapping):
                    mid = str(item.get("name") or item.get("model") or item.get("id") or "").strip()
                    if mid:
                        model_ids.append(mid)
                    for len_key in ("max_model_len", "context_window", "max_context_length", "n_ctx"):
                        raw_len = item.get(len_key)
                        if isinstance(raw_len, (int, float)) and int(raw_len) > 0:
                            if mid:
                                max_lens[mid] = int(raw_len)
                            break
    return model_ids, owners, max_lens


def compute_effective_max_tokens(
    requested_max_tokens: Optional[Any] = DEFAULT_THINKING_MAX_TOKENS,
    *,
    max_model_len: Optional[int] = None,
    prompt_est_tokens: int = 0,
    safety_margin_tokens: int = 1024,
    strict_floor: bool = True,
) -> int:
    """Compute context-fitted output ceiling `min(262_144, max_model_len - prompt_est - 1024)`.

    Standing-order invariants:
      - ALWAYS rejects artificial low caps (`requested_max_tokens < 65_536`) when `strict_floor=True`.
      - Enforces `>= 65,536` floor whenever `max_model_len - prompt_est - 1024 >= 65_536`.
      - Preserves `262,144` (`256k`) standing default whenever `max_model_len` is unknown or `>= 262k + prompt + margin`.
    """
    raw = DEFAULT_THINKING_MAX_TOKENS if requested_max_tokens is None else int(requested_max_tokens)
    if strict_floor and raw < MIN_THINKING_MAX_TOKENS:
        raise ValueError(
            f"Sandbagging cap rejected: requested max_tokens={raw} < hard floor {MIN_THINKING_MAX_TOKENS}"
        )
    req = max(MIN_THINKING_MAX_TOKENS, raw) if not strict_floor else raw
    if max_model_len is None or int(max_model_len) <= 0:
        return req
    avail = int(max_model_len) - max(0, int(prompt_est_tokens)) - max(0, int(safety_margin_tokens))
    if avail >= MIN_THINKING_MAX_TOKENS:
        return min(req, avail)
    if strict_floor:
        raise ValueError(
            f"Server max_model_len={int(max_model_len)} with prompt_est={int(prompt_est_tokens)} "
            f"leaves only {avail} tokens (< {MIN_THINKING_MAX_TOKENS} hard floor)"
        )
    return max(1, avail)


def query_max_model_len(
    url: str,
    *,
    model: Optional[str] = None,
    timeout_s: float = 1.0,
) -> Optional[int]:
    """Query `max_model_len` from `GET /v1/models` on an OpenAI-compatible backend (None if absent)."""
    norm = normalize_backend_url(url)
    if not norm:
        return None
    status, _, body, _ = _http_get_probe(norm, "/v1/models", timeout_s=timeout_s)
    if status != 200 or body is None:
        return None
    models, _, max_lens = _extract_models_from_v1_models(body)
    if not max_lens:
        return None
    if model and str(model).strip() in max_lens:
        return max_lens[str(model).strip()]
    for mid in models:
        if mid in max_lens:
            return max_lens[mid]
    return next(iter(max_lens.values()), None)


class AtHome(NamedTuple):
    """What a model server in this house says about its models."""

    answers: bool  # something is there, even if it only refuses
    names: tuple[str, ...] = ()  # empty: it does not say, or not without a key
    name: str = ""  # its own name for the model that was meant; without a wish its first one. Empty: it has none of that name
    stores: str = ""  # the adapter for a server that can store files: `helios` or `llama_cpp`
    windows: Mapping[str, int] = {}  # how many tokens each of them takes, where the server says it


def fitting(names: Sequence[str], meant: str) -> list[str]:
    """Which of these names a person means: the name itself, else the name without the maker or `:latest`, else every name in which
    a word begins like that, from two letters on."""
    low = str(meant or "").strip().lower()

    def forms(name: str) -> set[str]:
        whole = name.lower()
        return {f for w in (whole, whole.rsplit("/", 1)[-1]) for f in (w, w.removesuffix(":latest"))}

    ways = ([n for n in names if n.lower() == low], [n for n in names if low in forms(n)], [n for n in names if len(low) > 1 and re.search(rf"(?<![a-z0-9]){re.escape(low)}", n.lower())])
    return next((some for some in ways if some), []) if low else []


def model_at_home(url: str, meant: str = "", *, timeout_s: float = 2.5) -> AtHome:
    """Asks a server for its list. A name fits if it is the server's own, also without the maker or `:latest`, or a part of only one of them."""
    status, _, body, _ = _http_get_probe(normalize_backend_url(url), "/v1/models", timeout_s=timeout_s)
    if status is None:
        return AtHome(False)
    names, _, windows = _extract_models_from_v1_models(body if status == 200 else None)
    stores = ""
    if status == 200:
        found = probe_backend(url, timeout_s=timeout_s)
        llama = found.details.get("llama_cpp_model")
        stores = "" if not found.has_kvb else "llama_cpp" if llama else "helios"
        windows = {**windows, **found.model_max_lens}
        if llama:
            names, windows = [llama], {llama: found.max_model_len} if found.max_model_len else {}
    names = list(dict.fromkeys(names))
    fits = fitting(names, meant)
    name = (fits[0] if len(fits) == 1 else "") if str(meant or "").strip() else next(iter(names), "")
    return AtHome(True, tuple(names), name, stores, windows)


def _is_html_response(body: Any, headers: Mapping[str, str]) -> bool:
    """Return True when an HTTP response looks like an HTML web page / SPA fallback rather than an LLM API."""
    ctype = str(headers.get("content-type") or "").lower()
    if "text/html" in ctype or "application/xhtml" in ctype:
        return True
    if isinstance(body, str):
        head = body.lstrip()[:256].lower()
        if head.startswith(("<!doctype html", "<html", "<!--")) and "<" in head:
            return True
    return False


def _looks_like_flare_payload(body: Any, headers: Mapping[str, str]) -> tuple[bool, bool]:
    """Return `(is_flare_kvb, supports_lightning_5m)` from response payload + headers."""
    if _is_html_response(body, headers):
        return False, False
    server_hdr = str(headers.get("server") or "").lower()
    hdr_hit = any(tok in server_hdr for tok in ("flare", "helios", "kvlink", "kvdeck"))
    if isinstance(body, Mapping):
        keys_low = {str(k).lower() for k in body.keys()}
        text_low = json.dumps(body, default=str).lower()
        kv_markers = (
            "kv_native",
            "native_kv_bricks",
            "kvb",
            "brick_ids",
            "flare",
            "helios",
            "resident_kv_pages",
            "compose_modes",
            "kvlink_view_id",
        )
        has_kv = hdr_hit or any(m in keys_low or m in text_low for m in kv_markers)
        has_l5m = bool(
            body.get("supports_lightning_5m")
            or body.get("lightning_5m")
            or "lightning_5m" in text_low
            or "lightning-5m" in text_low
            or has_kv
        )
        return has_kv, has_l5m
    if isinstance(body, str):
        low = body.lower()
        has_kv = hdr_hit or ("flare" in low and "kv" in low) or ("helios" in low)
        return has_kv, has_kv
    return hdr_hit, hdr_hit


def probe_backend(
    url: str,
    *,
    timeout_s: float = 1.5,
    source: str = "explicit",
    hint_kind: Optional[str] = None,
) -> DiscoveredBackend:
    """Probe a single backend URL and classify its kind, tier, models, and capabilities."""
    norm_url = normalize_backend_url(url)
    scope, scope_err = classify_url_network_scope(norm_url)
    if scope_err is not None:
        return DiscoveredBackend(
            url=norm_url,
            kind=BACKEND_KIND_UNREACHABLE,
            tier="text_api",
            reachable=False,
            network_scope=scope,
            source=source,
            error=scope_err,
        )

    t0 = time.monotonic()
    deadline = t0 + max(0.2, float(timeout_s))

    def _rem(cap: float = 0.6) -> float:
        return max(0.08, min(cap, deadline - time.monotonic()))

    parsed = urllib.parse.urlparse(norm_url)
    port = parsed.port

    # 1. Primary OpenAI-compatible discovery via /v1/models
    m_status, m_hdrs, m_body, m_err = _http_get_probe(norm_url, "/v1/models", timeout_s=_rem(0.75))

    # 2. Health probe (always quick; confirms liveness even if /v1/models is missing or slow)
    h_status: Optional[int] = None
    h_hdrs: dict[str, str] = {}
    h_body: Any = None
    h_err: Optional[str] = None
    if time.monotonic() < deadline:
        h_status, h_hdrs, h_body, h_err = _http_get_probe(norm_url, "/health", timeout_s=_rem(0.45))

    # If neither /v1/models nor /health could even connect, check Ollama /api/tags once before failing
    ollama_status: Optional[int] = None
    ollama_body: Any = None
    if m_status is None and h_status is None:
        if port == 11434 and time.monotonic() < deadline:
            ollama_status, _, ollama_body, _ = _http_get_probe(norm_url, "/api/tags", timeout_s=_rem(0.35))
        if ollama_status is None:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return DiscoveredBackend(
                url=norm_url,
                kind=BACKEND_KIND_UNREACHABLE,
                tier="text_api",
                reachable=False,
                latency_ms=elapsed_ms,
                network_scope=scope,
                source=source,
                error=m_err or h_err or "connection_failed",
            )

    # Reject unrelated HTML/SPA web servers (e.g. Vite/React dev servers returning 200 text/html for all routes)
    m_is_html = m_status is not None and _is_html_response(m_body, m_hdrs)
    h_is_html = h_status is not None and _is_html_response(h_body, h_hdrs)
    if (m_is_html or m_status is None) and (h_is_html or h_status is None) and ollama_status is None and (m_is_html or h_is_html):
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return DiscoveredBackend(
            url=norm_url,
            kind=BACKEND_KIND_UNREACHABLE,
            tier="text_api",
            reachable=False,
            latency_ms=elapsed_ms,
            network_scope=scope,
            source=source,
            details={"models_status": m_status, "health_status": h_status, "rejected_html_service": True},
            error="non_llm_html_service",
        )

    reachable = bool(
        (m_status is not None and 200 <= m_status < 500 and not m_is_html)
        or (h_status is not None and 200 <= h_status < 500 and not h_is_html)
        or (ollama_status is not None and 200 <= ollama_status < 500)
    )
    health_ok = bool(
        (h_status is not None and 200 <= h_status < 300 and not h_is_html)
        or (m_status is not None and 200 <= m_status < 300 and not m_is_html)
        or (ollama_status is not None and 200 <= ollama_status < 300)
    )

    models, owners, model_max_lens = _extract_models_from_v1_models(m_body if m_status == 200 else None)
    all_hdrs = {**h_hdrs, **m_hdrs}
    server_hdr = str(all_hdrs.get("server") or "").lower()
    details: dict[str, Any] = {
        "models_status": m_status,
        "health_status": h_status,
        "server_header": all_hdrs.get("server"),
    }

    kind = BACKEND_KIND_OPENAI_COMPAT
    has_kvb = False
    supports_lightning_5m = False
    supports_reasoning_effort = False

    # Check Flare / Helios KVB capability markers in /health or /v1/models first
    flare_from_health, l5m_from_health = _looks_like_flare_payload(h_body, h_hdrs)
    flare_from_models, l5m_from_models = _looks_like_flare_payload(m_body, m_hdrs)
    if flare_from_health or flare_from_models or any(o in ("flare", "helios", "kvdeck-flare", "kvlink") for o in owners):
        has_kvb = True
        supports_lightning_5m = bool(l5m_from_health or l5m_from_models or True)
        kind = BACKEND_KIND_FLARE_KVB
        details["flare_detected_via"] = "health_or_models"
        if isinstance(h_body, Mapping) and h_body.get("backend") == "llama_cpp":  # our own llama.cpp server; its list calls every model the same
            details["llama_cpp_model"] = str(h_body.get("model") or "") or next(iter(models), "")

    # Explicit Flare KVB capability probe (/v1/kv/status) when not yet classified and budget permits
    if not has_kvb and time.monotonic() < deadline and (port == 18091 or hint_kind == BACKEND_KIND_FLARE_KVB or m_status == 200):
        kv_status, kv_hdrs, kv_body, _ = _http_get_probe(norm_url, "/v1/kv/status", timeout_s=_rem(0.35))
        if kv_status is not None and 200 <= kv_status < 300 and not _is_html_response(kv_body, kv_hdrs):
            is_kv_json = isinstance(kv_body, Mapping)
            is_kv_marker, l5m_kv = _looks_like_flare_payload(kv_body, kv_hdrs)
            if is_kv_json or is_kv_marker:
                has_kvb = True
                supports_lightning_5m = bool(l5m_kv or True)
                kind = BACKEND_KIND_FLARE_KVB
                details["flare_detected_via"] = "/v1/kv/status"
                if isinstance(kv_body, Mapping):
                    details["kv_status"] = dict(kv_body)

    # Check other backend signatures when not Flare KVB
    if kind == BACKEND_KIND_OPENAI_COMPAT:
        # 1) SGLang
        sglang_signal = (
            "sglang" in server_hdr
            or "igor" in server_hdr
            or any("sglang" in o or "igor" in o for o in owners)
            or (isinstance(h_body, Mapping) and ("sglang" in json.dumps(h_body, default=str).lower()))
        )
        if not sglang_signal and time.monotonic() < deadline and (port == 18820 or hint_kind == BACKEND_KIND_SGLANG_IGOR):
            sg_status, _, sg_body, _ = _http_get_probe(norm_url, "/get_model_info", timeout_s=_rem(0.35))
            if sg_status == 200 and isinstance(sg_body, Mapping) and ("model_path" in sg_body or "is_generation" in sg_body):
                sglang_signal = True
                details["sglang_model_info"] = {
                    k: sg_body[k] for k in ("model_path", "is_generation") if k in sg_body
                }
        if sglang_signal:
            kind = BACKEND_KIND_SGLANG_IGOR
            supports_reasoning_effort = True

    if kind == BACKEND_KIND_OPENAI_COMPAT:
        # 2) vLLM
        vllm_signal = (
            "vllm" in server_hdr
            or any("vllm" in o for o in owners)
            or (isinstance(h_body, Mapping) and "vllm" in json.dumps(h_body, default=str).lower())
        )
        if not vllm_signal and time.monotonic() < deadline and (port == 8000 or hint_kind == BACKEND_KIND_VLLM):
            v_status, _, v_body, _ = _http_get_probe(norm_url, "/version", timeout_s=_rem(0.3))
            if v_status == 200 and isinstance(v_body, Mapping) and "version" in v_body:
                vllm_signal = True
                details["vllm_version"] = str(v_body.get("version"))
        if vllm_signal:
            kind = BACKEND_KIND_VLLM
            supports_reasoning_effort = True

    if kind == BACKEND_KIND_OPENAI_COMPAT:
        # 3) llama.cpp
        llama_signal = (
            "llama.cpp" in server_hdr
            or "llama_cpp" in server_hdr
            or any("llamacpp" in o or "llama.cpp" in o for o in owners)
        )
        if not llama_signal and time.monotonic() < deadline and (port == 8080 or hint_kind == BACKEND_KIND_LLAMA_CPP):
            p_status, _, p_body, _ = _http_get_probe(norm_url, "/props", timeout_s=_rem(0.3))
            if p_status == 200 and isinstance(p_body, Mapping) and (
                "default_generation_settings" in p_body or "total_slots" in p_body
            ):
                llama_signal = True
                details["llama_cpp_slots"] = p_body.get("total_slots")
        if llama_signal:
            kind = BACKEND_KIND_LLAMA_CPP

    if kind == BACKEND_KIND_OPENAI_COMPAT:
        # 4) Ollama
        ollama_signal = (
            "ollama" in server_hdr
            or ollama_status == 200
            or any(o == "library" for o in owners)
        )
        if not ollama_signal and time.monotonic() < deadline and (port == 11434 or hint_kind == BACKEND_KIND_OLLAMA):
            ov_status, _, ov_body, _ = _http_get_probe(norm_url, "/api/version", timeout_s=_rem(0.3))
            if ov_status == 200 and isinstance(ov_body, Mapping) and "version" in ov_body:
                ollama_signal = True
                details["ollama_version"] = str(ov_body.get("version"))
            if not models and time.monotonic() < deadline:
                ot_status, _, ot_body, _ = _http_get_probe(norm_url, "/api/tags", timeout_s=_rem(0.3))
                if ot_status == 200:
                    ollama_signal = True
                    om, _, om_lens = _extract_models_from_v1_models(ot_body)
                    models.extend(om)
                    model_max_lens.update(om_lens)
        if ollama_signal:
            kind = BACKEND_KIND_OLLAMA
            if not models and ollama_body is not None:
                om, _, om_lens = _extract_models_from_v1_models(ollama_body)
                models.extend(om)
                model_max_lens.update(om_lens)

    # Deduplicate model list preserving order
    dedup_models: list[str] = []
    for mid in models:
        if mid and mid not in dedup_models:
            dedup_models.append(mid)

    default_model = dedup_models[0] if dedup_models else None
    eff_max_model_len: Optional[int] = None
    if default_model and default_model in model_max_lens:
        eff_max_model_len = model_max_lens[default_model]
    elif model_max_lens:
        eff_max_model_len = next(iter(model_max_lens.values()))

    tier = "kv_native" if has_kvb else "text_api"
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return DiscoveredBackend(
        url=norm_url,
        kind=kind,
        tier=tier,
        reachable=reachable,
        models=tuple(dedup_models),
        default_model=default_model,
        has_kvb=has_kvb,
        supports_lightning_5m=supports_lightning_5m,
        supports_reasoning_effort=supports_reasoning_effort or kind in (BACKEND_KIND_FLARE_KVB, BACKEND_KIND_SGLANG_IGOR),
        health_ok=health_ok,
        latency_ms=elapsed_ms,
        max_model_len=eff_max_model_len,
        model_max_lens=model_max_lens,
        network_scope=scope,
        source=source,
        details=details,
        error=None if reachable else (m_err or h_err or "unreachable"),
    )


def discover_backend(
    backend: Optional[str] = "auto",
    *,
    env: Optional[Mapping[str, str]] = None,
    timeout_s: float = 2.0,
    probe_ports: Sequence[tuple[int, str, str]] = STANDARD_LOCAL_BACKEND_PROBES,
    host: str = "127.0.0.1",
    fallback_url: str = DEFAULT_FALLBACK_BACKEND_URL,
) -> DiscoveredBackend:
    """Resolve `--backend <url|auto>` and detect backend capabilities.

    Resolution order:
      1. Explicit non-empty URL (anything other than `None`, `""`, or `"auto"`).
      2. `KVDECK_BACKEND_URL` environment variable (unless `"auto"`).
      3. The ports of `STANDARD_LOCAL_BACKEND_PROBES` on this computer, in that order.
      4. Graceful Tier-0 fallback (`reachable=False`, `kind="unreachable"`, `tier="text_api"`).
    """
    env_map = os.environ if env is None else env
    raw = str(backend or "").strip()

    if raw and raw.lower() != "auto":
        return probe_backend(raw, timeout_s=timeout_s, source="explicit")

    env_url = str(env_map.get("KVDECK_BACKEND_URL") or "").strip()
    if env_url and env_url.lower() != "auto":
        return probe_backend(env_url, timeout_s=timeout_s, source="env")

    # Auto-probe standard local ports within the shared timeout budget
    t0 = time.monotonic()
    deadline = t0 + max(0.3, float(timeout_s))
    n_ports = max(1, len(probe_ports))
    per_probe = max(0.15, min(0.5, float(timeout_s) / n_ports))
    tried: list[dict[str, Any]] = []

    for port, label, hint_kind in probe_ports:
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            break
        cand_url = f"http://{host}:{int(port)}"
        res = probe_backend(
            cand_url,
            timeout_s=min(per_probe, rem),
            source="auto_probe",
            hint_kind=hint_kind,
        )
        tried.append({"url": cand_url, "label": label, "reachable": res.reachable, "kind": res.kind})
        if res.reachable:
            merged_details = dict(res.details)
            merged_details["probed_candidates"] = tried
            return DiscoveredBackend(
                url=res.url,
                kind=res.kind,
                tier=res.tier,
                reachable=res.reachable,
                models=res.models,
                default_model=res.default_model,
                has_kvb=res.has_kvb,
                supports_lightning_5m=res.supports_lightning_5m,
                supports_reasoning_effort=res.supports_reasoning_effort,
                health_ok=res.health_ok,
                latency_ms=res.latency_ms,
                max_model_len=res.max_model_len,
                model_max_lens=res.model_max_lens,
                network_scope=res.network_scope,
                source="auto_probe",
                details=merged_details,
                error=None,
            )

    norm_fallback = normalize_backend_url(fallback_url)
    scope, _ = classify_url_network_scope(norm_fallback)
    return DiscoveredBackend(
        url=norm_fallback,
        kind=BACKEND_KIND_UNREACHABLE,
        tier="text_api",
        reachable=False,
        latency_ms=(time.monotonic() - t0) * 1000.0,
        network_scope=scope,
        source="fallback",
        details={"probed_candidates": tried},
        error="No reachable local backend found on standard ports (18091, 18820, 8000, 8080, 11434)",
    )


def discover_sidecar(
    sidecar: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    probe_defaults: bool = False,
    timeout_s: float = 1.0,
    candidate_urls: Sequence[str] = DEFAULT_SIDECAR_CANDIDATE_URLS,
) -> Optional[DiscoveredBackend]:
    """Resolve optional rescue / blind-red-team sidecar URL.

    Checks explicit `--sidecar`, then `KVDECK_SIDECAR_URL`. Only when `sidecar == "auto"` or `probe_defaults=True` it
    asks the sidecar of the person's settings file (`kvlink.studio.servers`) and the usual port on this computer.
    """
    env_map = os.environ if env is None else env
    raw = str(sidecar or "").strip()
    if raw.lower() in ("none", "off", "disabled"):
        return None
    if raw and raw.lower() != "auto":
        return probe_backend(raw, timeout_s=timeout_s, source="explicit", hint_kind=BACKEND_KIND_SGLANG_IGOR)

    env_url = str(env_map.get("KVDECK_SIDECAR_URL") or "").strip()
    if env_url and env_url.lower() not in ("auto", "none", "off", "disabled"):
        return probe_backend(env_url, timeout_s=timeout_s, source="env", hint_kind=BACKEND_KIND_SGLANG_IGOR)

    if not probe_defaults and raw.lower() != "auto" and env_url.lower() != "auto":
        return None

    from kvlink.studio.servers import named

    if said := named()["sidecar"]:
        candidate_urls = (re.sub(r"(/v1(/chat/completions)?)?/*$", "", said["address"]), *candidate_urls)
    per_probe = max(0.15, float(timeout_s) / max(1, len(candidate_urls)))
    for cand in candidate_urls:
        res = probe_backend(cand, timeout_s=per_probe, source="auto_probe", hint_kind=BACKEND_KIND_SGLANG_IGOR)
        if res.reachable:
            return res
    return None

"""Side-by-Side Dual-Directory Coding A/B Workbench (`KVDeck-OS` vs `Pi / Classic KV Chain`).

Lets a developer work on real coding tasks with Qwen4-35B (or any local/OpenAI backend)
side by side across two independent project directories:
- Left Pane (`dir_a`): KVDeck-OS Agentic Harness (`KVOSPolicy`, composable KV bricks,
  `W0` working memory, AST slicing, bash 3-hash `behavioral_digest` rescan, Glue DPO LoRA
  scale + 5.25 KiB Loop Detector/Breaker overthinking controls, Amend-in-Place).
- Right Pane (`dir_b`): Real `pi` CLI (`--mode rpc`, classic append-only KV prefix chain
  hitting the exact same local Qwen4 endpoint) OR built-in `LegacyLinearPolicy` fallback.
- Per-turn inspection (`git diff --stat` + metrics) and persistent structured Lab Notes
  (`winner`, diagnostic tags, `why_better`, `harness_idea`) exported cleanly to Markdown.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

from kvlink import git_safe
from kvlink.paths import owner_only
from kvlink.studio import old_answers
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.agent_policy import (
    CONTEXT_COMPACT_HIGH_WATER,
    DEFAULT_CODING_MAX_TOKENS,
    default_coding_max_tokens_for_ctx,
    KVOS_CONTEXT_WINDOW,
    CodingAgentRunner,
    default_compact_high_water,
    validate_compaction,
    validate_turn_timeout,
)
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path
from kvlink.studio.mailbox import TOO_LATE, as_told
from kvlink.studio.pi_bridge import PiRpcSession, detect_pi_binary, installed_pi
from kvlink.typed_text import as_typed

MATCHED_TIMEOUT_S = 900.0  # for each side of a comparison, where the person has set no limit: both must have the same

SENSITIVE_DIR_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
)

DIAGNOSTIC_TAGS: tuple[str, ...] = (
    "KV Reuse Win",
    "AST Slice Win",
    "W0 Memory Win",
    "Bash Stale Catch",
    "Overthinking / Loop",
    "DPO / Loop Breaker Win",
    "Lost in Middle",
    "Tool Format Issue",
    "Pi Prompt Cleaner",
    "Needs SIGKV",
    "Needs Better Eviction",
    "Needs Conflict Brick",
)

VALID_WINNERS: tuple[str, ...] = ("kv_os", "pi_classic", "tie", "both_failed", "")
VALID_RIGHT_ENGINES: tuple[str, ...] = ("pi_cli", "legacy_builtin")
VALID_EXECUTION_MODES: tuple[str, ...] = ("sequential", "parallel")

_CLONE_IGNORE_DIRS = frozenset({
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".kvlink_studio",
    ".kvstudio",
    ".kv_os",
    "target",
    "dist",
    "build",
})
_MAX_CLONE_FILE_BYTES = 25 * 1024 * 1024


def validate_project_dir(raw_path: str) -> Path:
    """Validate an interactive user-supplied project directory safely."""
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError("Project directory path cannot be empty.")
    p = Path(text).expanduser().resolve()
    p_str = str(p)
    extra_denied = [x.strip() for x in str(os.environ.get("KVLINK_DENY_DIRS") or "").split(os.pathsep) if x.strip()]
    home = Path.home().resolve()
    for blocked in (*SENSITIVE_DIR_PREFIXES, *extra_denied):
        if blocked == "/root" and home.is_relative_to("/root") and p != home:
            continue  # on rented computers and in containers people are root, and their projects are here
        if p_str == blocked or p_str.startswith(blocked + "/"):
            raise PermissionError(f"Access to protected path {blocked!r} is denied.")
    for hidden in (".ssh", ".gnupg", ".aws"):
        hp = str(home / hidden)
        if p_str == hp or p_str.startswith(hp + "/"):
            raise PermissionError(f"Access to sensitive directory {hidden!r} is denied.")
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {p}")
    return p


def safe_clone_project_dir(
    src_dir: Path, dst_root: Path, label: str = "pi_sandbox", *, keep: Callable[[str], bool], rules: Mapping[str, Any],
) -> Path:
    """Create a standalone plain copy of `src_dir` (ZERO `git worktree`, fast bounded copy).

    An agent works in the copy and may run commands there. So files that `keep` refuses are not copied, and the `rules` of
    the project go along: what they hide stays hidden from the file tools in the copy too.
    """
    src = validate_project_dir(str(src_dir))
    dst_root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{src.name}_{label}").strip("_")[:48] or "sandbox"
    dst = (dst_root / f"{slug}_{int(time.time())}_{uuid.uuid4().hex[:5]}").resolve()

    emptied: set[Path] = set()

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        dp = Path(dirpath)
        for name in names:
            if name in _CLONE_IGNORE_DIRS:
                ignored.add(name)
                continue
            full = dp / name
            try:
                if full.is_symlink():
                    ignored.add(name)
                elif full.is_file() and full.stat().st_size > _MAX_CLONE_FILE_BYTES:
                    ignored.add(name)
                elif not full.is_dir() and not keep(full.relative_to(src).as_posix()):
                    ignored.add(name)
                    emptied.add(dst / dp.relative_to(src))
            except OSError:
                ignored.add(name)
        return ignored

    shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=False)
    for folder in sorted({p for e in emptied for p in (e, *e.parents) if p.is_relative_to(dst)} - {dst}, reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()  # its name can say as much as its files
    (dst / ".kvstudio").mkdir(exist_ok=True)
    (dst / ".kvstudio" / "guardrails.json").write_text(json.dumps(dict(rules), indent=2) + "\n", encoding="utf-8")

    # Initialize a standalone baseline git repo in the scratch clone so live `git diff --stat` works!
    try:
        git_safe.new(dst, "baseline: cloned for Coding A/B", {
            "GIT_AUTHOR_NAME": "KVDeck Studio A/B",
            "GIT_AUTHOR_EMAIL": "ab@kvlink.local",
            "GIT_COMMITTER_NAME": "KVDeck Studio A/B",
            "GIT_COMMITTER_EMAIL": "ab@kvlink.local",
        })
    except Exception:
        pass
    return dst


def git_diff_snapshot(project_dir: Optional[Path]) -> dict[str, Any]:
    """Capture a concise, non-mutating git status + diff stat for a project directory."""
    if project_dir is None or not project_dir.exists():
        return {"available": False, "changed_files": [], "diff_stat": ""}
    try:
        st = git_safe.run(project_dir, "status", "--porcelain", timeout=8)
        if st.returncode != 0:
            return {"available": False, "changed_files": [], "diff_stat": ""}
        changed: list[str] = []
        for line in st.stdout.decode("utf-8", errors="replace").splitlines():
            if len(line) >= 4:
                changed.append(line[3:].strip())
        ds = git_safe.run(project_dir, "diff", "--stat", timeout=8)
        return {
            "available": True,
            "changed_files": changed[:40],
            "diff_stat": ds.stdout.decode("utf-8", errors="replace").strip()[:1800],
        }
    except Exception:
        return {"available": False, "changed_files": [], "diff_stat": ""}


def check_trial_opening(left, right) -> str:
    """Screen for unexpected prefix reuse. A pass does not prove a cold backend."""
    if not left or not right or not left.get("ok") or not right.get("ok"):
        return "incomplete"
    if right.get("engine") != "pi_cli" or right.get("pi_rpc_turn") != 1:
        return "unexpected pi session"
    reads = right.get("cache_reads_by_call") or []
    rounds = left.get("round_timings") or []
    if not reads or reads[0] is None or not rounds:
        return "missing usage"
    if reads[0] != 0:
        return "pi opening reused a prefix"
    first = rounds[0]
    cached = first.get("cached_tokens")
    mounted = first.get("mounted_tokens")
    prompt = first.get("server_prompt_tokens")
    if not all(type(n) is int and n >= 0 for n in (cached, mounted, prompt)) or prompt <= mounted:
        return "missing or inconsistent KV usage"
    if cached != mounted:
        return "KV opening differs from prepared prefix"
    return "pass"


class CodingABCoordinator:
    """Manages interactive dual-directory A/B coding sessions (`KVDeck-OS` vs `Pi / Classic`)."""

    def __init__(self, primary_kernel: Any) -> None:
        self.primary_kernel = primary_kernel
        self._turn_active = False
        self._lock = threading.RLock()
        self._told_left_out: dict[str, str] = {}  # side -> the last line about earlier answers that it does not get
        self._sessions_dir = Path(primary_kernel.state_dir) / "coding_ab_sessions"
        self._sandboxes_dir = Path(primary_kernel.state_dir) / "ab_sandboxes"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._sandboxes_dir.mkdir(parents=True, exist_ok=True)

        self._pi_info = detect_pi_binary()
        self._pi_session: Optional[PiRpcSession] = None
        self._pi_session_key: Optional[tuple[str, ...]] = None
        self._aux_kernels: dict[str, Any] = {}
        primary_kernel.on_other_server.append(self._release_aux_kernels)  # they ask the server from which they were begun
        self._active_left_runner: Optional[CodingAgentRunner] = None
        self._active_right_runner: Optional[CodingAgentRunner] = None

        self._session: dict[str, Any] = self._new_session_dict()
        self._load_latest_session()

    def _adapter_endpoint_info(self) -> dict[str, Any]:
        ad = self.primary_kernel.adapter
        base_url = str(getattr(ad, "base_url", "") or "").strip()
        model_id = (
            str(getattr(ad, "model_id", "") or "").strip()
            or str(getattr(ad, "default_model", "") or "").strip()
            or "default"
        )
        if hasattr(ad, "health"):
            try:
                h = ad.health()
                if isinstance(h, dict):
                    h_mid = str(h.get("model_id") or "").strip()
                    models = h.get("models") or []
                    if h_mid and (not model_id or model_id == "default"):
                        model_id = h_mid
                    elif models and (not model_id or model_id == "default"):
                        model_id = str(models[0])
            except Exception:
                pass
        api_key = str(getattr(ad, "api_key", "") or "kvlink-local")
        return {
            "adapter_name": getattr(ad, "name", "unknown"),
            "base_url": base_url,
            "model_id": model_id,
            "api_key": api_key,
            "live_http": bool(base_url.startswith(("http://", "https://"))),
        }

    def _new_session_dict(
        self,
        *,
        name: str = "Qwen4 Coding A/B",
        dir_a: Optional[str] = None,
        dir_b: Optional[str] = None,
        right_engine: Optional[str] = None,
        execution_mode: str = "sequential",
    ) -> dict[str, Any]:
        ep = self._adapter_endpoint_info()
        default_engine = "pi_cli" if (self._pi_info.get("available") and ep.get("live_http")) else "legacy_builtin"
        eff_engine = right_engine if right_engine in VALID_RIGHT_ENGINES else default_engine
        ws_a = str(Path(dir_a or self.primary_kernel.workspace_root).resolve())
        ws_b = str(Path(dir_b).resolve()) if dir_b else ""
        rp = dict(getattr(self.primary_kernel, "runtime_params", {}) or {})
        return {
            "session_id": f"ab_{int(time.time())}_{uuid.uuid4().hex[:6]}",
            "name": str(name or "Qwen4 Coding A/B")[:80],
            "created_at": time.time(),
            "updated_at": time.time(),
            "dir_a": ws_a,
            "dir_b": ws_b,
            "right_engine": eff_engine,
            "execution_mode": execution_mode if execution_mode in VALID_EXECUTION_MODES else "sequential",
            "left_controls": {
                "dpo_scale": rp.get("dpo_scale", 0.35),
                "loop_breaker_mode": rp.get("loop_breaker_mode", "monitor"),
                "loop_detector_profile": rp.get("loop_detector_profile", "auto"),
            },
            "turns": [],
        }

    def _session_path(self, session_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(session_id or "default"))
        return self._sessions_dir / f"{safe_id}.json"

    def _save_session(self) -> None:
        with self._lock:
            self._session["updated_at"] = time.time()
            target = self._session_path(self._session["session_id"])
            tmp = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
            owner_only(tmp)
            tmp.write_text(json.dumps(self._session, indent=2), encoding="utf-8")
            os.replace(tmp, target)
            idx_path = self._sessions_dir / "latest.txt"
            idx_path.write_text(self._session["session_id"], encoding="utf-8")

    def _load_latest_session(self) -> None:
        idx_path = self._sessions_dir / "latest.txt"
        if not idx_path.exists():
            return
        try:
            sid = idx_path.read_text(encoding="utf-8").strip()
            sp = self._session_path(sid)
            if sp.exists():
                loaded = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("session_id"):
                    self._session = loaded
        except Exception:
            pass

    def _release_aux_kernels(self, *, keep: Optional[set[str]] = None) -> None:
        """Release adapter reader pins for auxiliary kernels no longer owned by the active session."""
        keep_keys = keep or set()
        for key in [k for k in list(self._aux_kernels) if k not in keep_keys]:
            aux = self._aux_kernels.pop(key, None)
            if aux is None:
                continue
            adapter = getattr(aux, "adapter", None)
            if adapter is not None and hasattr(adapter, "release_reader"):
                try:
                    adapter.release_reader(aux)
                except Exception:
                    pass

    def _active_dir_keys(self) -> set[str]:
        keys: set[str] = set()
        for field in ("dir_a", "dir_b"):
            raw = str(self._session.get(field) or "").strip()
            if raw:
                try:
                    keys.add(str(Path(raw).resolve()))
                except Exception:
                    pass
        return keys

    @property
    def _copies_of_this_folder(self) -> set[str]:
        """What was cut out of a file of this folder stays out in its copies too. Not known: every copy counts."""
        try:
            return set(json.loads((self._sandboxes_dir / "copies.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return {str(p.resolve()) for p in self._sandboxes_dir.iterdir() if p.is_dir()}

    def _get_kernel_for_dir(self, dir_path: Path) -> Any:
        resolved = str(dir_path.resolve())
        primary_root = str(Path(self.primary_kernel.workspace_root).resolve())
        if resolved == primary_root:
            return self.primary_kernel
        with self._lock:
            existing = self._aux_kernels.get(resolved)
            if existing is not None:
                if resolved in self._copies_of_this_folder:
                    existing.take_over_cuts(self.primary_kernel)
                return existing
            from kvlink.studio.kernel import StudioKernel
            aux = StudioKernel(
                resolved,
                adapter=self.primary_kernel.adapter,
                state_dir=Path(self.primary_kernel.state_dir) / "ab_aux_states" / uuid.uuid4().hex[:8],
            )
            aux.record.stay_out()
            # Its settings are not kept in its own state folder: a copy follows this folder, another folder its own workspace.
            if resolved in self._copies_of_this_folder:
                aux.take_over_cuts(self.primary_kernel)
                aux.compose_setting = self.primary_kernel.compose_setting
                aux.own_sampling = self.primary_kernel.own_sampling
            else:
                its = RuntimeConfigStore(workspace_config_path(resolved, self.primary_kernel.state_dir))
                aux.compose_setting, aux.own_sampling = its.compose_setting, its.own_sampling
            self._aux_kernels[resolved] = aux
            return aux

    def _selected_pi(self) -> dict[str, Any]:
        path = self._session.get("pi_binary")
        if not path:
            return detect_pi_binary()
        try:
            return installed_pi(path)
        except ValueError as exc:
            return {"available": False, "path": path, "version": None, "error": str(exc)}

    def _ensure_pi_session(self, dir_b: Path) -> PiRpcSession:
        ep = self._adapter_endpoint_info()
        if not ep.get("live_http"):
            raise RuntimeError(
                "Real pi CLI requires an active HTTP local LLM backend (Helios / llama.cpp / OpenAI). "
                "Connect a backend in Quick-Setup Wizard or switch Right Engine to Built-in Pi-Linear."
            )
        info = self._selected_pi()
        if not info["available"]:
            raise ValueError(info.get("error") or "Choose an installed pi CLI or switch to Built-in Pi-Linear.")
        key = (str(dir_b.resolve()), ep["base_url"], ep["model_id"], info["path"], info["version"])
        with self._lock:
            if self._pi_session is not None and self._pi_session_key == key and self._pi_session.is_running():
                return self._pi_session
            if self._pi_session is not None:
                self._pi_session.close()
                self._pi_session = None
            pi_state = self._sessions_dir / f"pi_runtime_{self._session['session_id']}"
            options = {}
            if self._session.get("trial_id"):
                options["tools"] = "read,edit,write,ls" + (",bash" if self._session.get("allow_shell") else "")
            self._pi_session = PiRpcSession(
                workspace_dir=dir_b,
                pi_binary=self._session.get("pi_binary") or None,
                **options,
                state_dir=pi_state,
                base_url=ep["base_url"],
                model_id=ep["model_id"],
                api_key=ep["api_key"],
                max_tokens=DEFAULT_THINKING_MAX_TOKENS,
                context_window=196608,
            )
            self._pi_session_key = key
            return self._pi_session

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._pi_info = self._selected_pi()
            ep = self._adapter_endpoint_info()
            public_ep = {k: v for k, v in ep.items() if k != "api_key"}
            return {
                "ok": True,
                "pi": dict(self._pi_info),
                "backend": public_ep,
                "diagnostic_tags": list(DIAGNOSTIC_TAGS),
                "session": json.loads(json.dumps(self._session)),
            }

    def _matched_trial(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Create two private copies of a clean input. Never reuse prior lane histories."""
        shell = body.get("allow_shell", False)
        if type(shell) is not bool:
            raise ValueError("allow_shell must be a boolean")
        info = self._selected_pi()
        if not info["available"] or not self._adapter_endpoint_info()["live_http"]:
            raise ValueError("Choose a working pi installation and HTTP backend first.")
        src = validate_project_dir(body.get("dir_a") or self.primary_kernel.workspace_root)
        if self._sandboxes_dir.resolve().is_relative_to(src):
            raise ValueError("Choose a project outside the Studio state directory.")
        a = self._copy_for_agents(src, "trial_a")
        b = self._copy_for_agents(a, "trial_b")
        session = self._new_session_dict(dir_a=str(a), dir_b=str(b), right_engine="pi_cli")
        session.update(trial_id=uuid.uuid4().hex, trial_source=str(src), allow_shell=shell,
                       pi_binary=self._session.get("pi_binary", ""),
                       left_controls=dict(self._session.get("left_controls") or {}))
        if self._pi_session:
            self._pi_session.close()
            self._pi_session = None
        self._release_aux_kernels()
        self._session = session
        self._save_session()
        return self.get_status()

    def configure(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._turn_active:
                raise ValueError("Wait for the current turn before changing comparison settings.")
            reset = bool(body.get("reset") or body.get("new_session"))
            if body.get("matched_trial") is True:
                return self._matched_trial(body)
            if self._session.get("trial_id") and not reset:
                raise ValueError("Start a new session to change trial settings.")
            dir_a_raw = body.get("dir_a")
            dir_b_raw = body.get("dir_b")
            right_engine = body.get("right_engine")
            exec_mode = body.get("execution_mode")
            name = body.get("name")
            left_controls = body.get("left_controls")
            previous = self._session.get("pi_binary", "")
            selected = str(body.get("pi_binary", previous) or "").strip()
            if right_engine is not None:
                right_engine = str(right_engine).strip().lower()
                if right_engine not in VALID_RIGHT_ENGINES:
                    raise ValueError(f"right_engine must be one of {list(VALID_RIGHT_ENGINES)}")
            use_pi = (right_engine or self._session.get("right_engine")) == "pi_cli"
            if selected and (selected != previous or use_pi):
                selected = installed_pi(selected)["path"]
            if use_pi:
                if not selected and not detect_pi_binary()["available"]:
                    raise ValueError("Choose the path to an installed pi CLI first.")
                if not self._adapter_endpoint_info()["live_http"]:
                    raise ValueError("Real pi needs a live HTTP model backend.")

            if reset:
                if self._pi_session is not None:
                    self._pi_session.close()
                    self._pi_session = None
                self._release_aux_kernels()
                self._session = self._new_session_dict(
                    name=str(name or self._session.get("name") or "Qwen4 Coding A/B"),
                    dir_a=str(dir_a_raw) if dir_a_raw else self._session.get("dir_a"),
                    dir_b=str(dir_b_raw) if dir_b_raw is not None else self._session.get("dir_b"),
                    right_engine=str(right_engine) if right_engine else self._session.get("right_engine"),
                    execution_mode=str(exec_mode) if exec_mode else self._session.get("execution_mode", "sequential"),
                )

            if dir_a_raw is not None and str(dir_a_raw).strip():
                self._session["dir_a"] = str(validate_project_dir(str(dir_a_raw)))
            if dir_b_raw is not None:
                if str(dir_b_raw).strip():
                    new_b = str(validate_project_dir(str(dir_b_raw)))
                    if new_b != self._session.get("dir_b") and self._pi_session is not None:
                        self._pi_session.close()
                        self._pi_session = None
                    self._session["dir_b"] = new_b
                else:
                    self._session["dir_b"] = ""
            if right_engine is not None:
                self._session["right_engine"] = right_engine
            if exec_mode is not None:
                em_val = str(exec_mode).strip().lower()
                if em_val not in VALID_EXECUTION_MODES:
                    raise ValueError(f"execution_mode must be one of {list(VALID_EXECUTION_MODES)}")
                self._session["execution_mode"] = em_val
            if name is not None and str(name).strip():
                self._session["name"] = str(name).strip()[:80]
            if isinstance(left_controls, Mapping):
                lc = dict(self._session.get("left_controls") or {})
                if "dpo_scale" in left_controls:
                    lc["dpo_scale"] = max(0.0, min(1.0, float(left_controls["dpo_scale"])))
                if "loop_breaker_mode" in left_controls:
                    lc["loop_breaker_mode"] = str(left_controls["loop_breaker_mode"])
                if "loop_detector_profile" in left_controls:
                    lc["loop_detector_profile"] = str(left_controls["loop_detector_profile"])
                if any(k in left_controls for k in ("n_ctx", "compact_high_water", "compact_scope")):
                    window = left_controls.get("n_ctx", lc.get("n_ctx", KVOS_CONTEXT_WINDOW))
                    if type(window) is not int or window <= MIN_THINKING_MAX_TOKENS:
                        raise ValueError("n_ctx must be an integer larger than the output allowance")
                    scope = left_controls.get("compact_scope", lc.get("compact_scope", "prompt"))
                    if "compact_high_water" in left_controls:
                        limit = left_controls["compact_high_water"]
                    elif "compact_high_water" in lc:
                        limit = lc["compact_high_water"]
                    else:
                        limit = default_compact_high_water(window, default_coding_max_tokens_for_ctx(window))
                    lc["compact_high_water"] = validate_compaction(limit, scope, window, MIN_THINKING_MAX_TOKENS)
                    lc["compact_scope"] = scope
                    lc["n_ctx"] = window
                self._session["left_controls"] = lc

            if self._pi_session and (previous != selected or self._session["right_engine"] != "pi_cli"):
                self._pi_session.close()
                self._pi_session = None
            self._release_aux_kernels(keep=self._active_dir_keys())
            self._session["pi_binary"] = selected
            self._save_session()
            return self.get_status()

    def _hide_as_in_the_project(self, copy_dir: Path) -> None:
        """Locks, rules and tags that came after the copy was made. Not for a folder that the person chose for this lane."""
        if not copy_dir.resolve().is_relative_to(self._sandboxes_dir.resolve()):
            return
        project = self._get_kernel_for_dir(validate_project_dir(self._session.get("dir_a") or str(self.primary_kernel.workspace_root)))
        if damage := project.guardrails.damage():
            raise RuntimeError(damage)
        view, hidden = project.model_view(), []
        for folder, dirs, names in os.walk(copy_dir):
            dirs[:] = [d for d in dirs if d not in _CLONE_IGNORE_DIRS]
            for name in names:
                rel = (Path(folder) / name).relative_to(copy_dir).as_posix()
                if (project.workspace_root / rel).exists() and not project.model_may_see(rel, view):
                    hidden.append(rel)
        lane = self._get_kernel_for_dir(copy_dir)
        lane.guardrails.add_hiding({**project.guardrails.get_policy(), "locked_paths": [*project.guardrails.get_policy()["locked_paths"], *hidden]})

    def _copy_for_agents(self, src: Path, label: str) -> Path:
        k = self._get_kernel_for_dir(src)
        view = k.model_view()
        try:
            listed = git_safe.run(src, "ls-files", "-z", timeout=20)
            tracked = set(os.fsdecode(listed.stdout).split("\0")) if listed.returncode == 0 else set()
        except (OSError, subprocess.SubprocessError):
            tracked = set()
        # Without a test certificate or a folder named `secrets` the project's own tests fail. Git gives them to everybody anyway.
        copy = safe_clone_project_dir(
            src, self._sandboxes_dir, label, rules=k.guardrails.get_policy(),
            keep=lambda rel: k.model_may_see(rel, view) or rel in tracked and not k.hidden_by_the_person(rel, view),
        )
        known = self._copies_of_this_folder
        if str(src.resolve()) in known | {str(Path(self.primary_kernel.workspace_root).resolve())}:
            known.add(str(copy.resolve()))
        (self._sandboxes_dir / "copies.json").write_text(json.dumps(sorted(known)), encoding="utf-8")
        return copy

    def clone_dir_a_to_b(self, label: str = "pi_sandbox") -> dict[str, Any]:
        with self._lock:
            if self._session.get("trial_id"):
                raise ValueError("Matched trial directories are fixed.")
            src = validate_project_dir(self._session.get("dir_a") or str(self.primary_kernel.workspace_root))
            cloned = self._copy_for_agents(src, label)
            if self._pi_session is not None:
                self._pi_session.close()
                self._pi_session = None
            self._session["dir_b"] = str(cloned)
            self._release_aux_kernels(keep=self._active_dir_keys())
            self._save_session()
            return {
                "ok": True,
                "dir_a": str(src),
                "dir_b": str(cloned),
                "session": json.loads(json.dumps(self._session)),
            }

    def steer_lane(self, lane: str, message: str) -> dict[str, Any]:
        ln = str(lane or "").strip().lower()
        msg = as_typed(message)
        if not msg:
            raise ValueError("Steering message cannot be empty.")
        if ln == "left":
            runner = self._active_left_runner
            put = runner.mailbox.put(msg) if runner is not None else None
            if put is None:
                return {"ok": False, "error": "Left KVDeck-OS agent is not currently running a turn.", "state": TOO_LATE, "text": msg}
            return {"ok": True, "lane": "left", "mode": "kvos_amend_in_place", "message": put.shown()}
        if ln == "right":
            runner = self._active_right_runner
            if runner is not None and (put := runner.mailbox.put(msg)) is not None:
                return {"ok": True, "lane": "right", "mode": "legacy_builtin_append", "message": put.shown()}
            if self._pi_session is not None and self._pi_session.is_running():
                return {"lane": "right", **self._pi_session.steer(msg)}
            return {"ok": False, "error": "Right Pi/Classic agent is not currently running a turn.", "state": TOO_LATE, "text": msg}
        raise ValueError("lane must be 'left' or 'right'.")

    def save_turn_note(
        self,
        *,
        turn_idx: int,
        winner: str = "",
        tags: Optional[list[str]] = None,
        why_better: str = "",
        harness_idea: str = "",
    ) -> dict[str, Any]:
        w = str(winner or "").strip().lower()
        if w not in VALID_WINNERS:
            raise ValueError(f"winner must be one of {list(VALID_WINNERS)}")
        clean_tags = [str(t).strip()[:48] for t in (tags or []) if str(t).strip()][:16]
        with self._lock:
            turns = self._session.get("turns") or []
            match = None
            for t in turns:
                if int(t.get("turn_idx", -1)) == int(turn_idx):
                    match = t
                    break
            if match is None:
                raise KeyError(f"Turn #{turn_idx} not found in active A/B session.")
            match["note"] = {
                "winner": w,
                "tags": clean_tags,
                "why_better": str(why_better or "").strip()[:4000],
                "harness_idea": str(harness_idea or "").strip()[:4000],
                "updated_at": time.time(),
            }
            self._save_session()
            return {"ok": True, "turn_idx": int(turn_idx), "note": dict(match["note"])}

    def get_diffs(self) -> dict[str, Any]:
        with self._lock:
            dir_a = Path(self._session["dir_a"]) if self._session.get("dir_a") else None
            dir_b = Path(self._session["dir_b"]) if self._session.get("dir_b") else None
        return {
            "ok": True,
            "dir_a": str(dir_a) if dir_a else "",
            "dir_b": str(dir_b) if dir_b else "",
            "left_diff": git_diff_snapshot(dir_a),
            "right_diff": git_diff_snapshot(dir_b),
        }

    def _prior_turns_for_lane(self, lane_key: str, kernel: Any) -> tuple[list[Mapping[str, Any]], set[str], str]:
        """The earlier questions and answers of this side, without what no model may get of them now (`old_answers.without_hidden`), the files
        behind them, and a line about it for the person."""
        out: list[Mapping[str, Any]] = []
        for t in self._session.get("turns") or []:
            lane_rec = t.get(lane_key)
            if isinstance(lane_rec, dict) and lane_rec.get("ok"):
                turn = as_told({"user": str(t.get("prompt") or ""), "assistant": str(lane_rec.get("final_text") or ""), "receipt": lane_rec})
                files = lane_rec.get("behind")
                if files is None:  # from before this was noted: the files that its tools name
                    files = {str(e["path"]) for e in lane_rec.get("tool_events") or () if e.get("path")}
                out.append({"user": turn["user"], "assistant": turn["assistant"], "receipt": {"behind": sorted(files)}})
        prior, behind, line = old_answers.without_hidden(kernel, old_answers.with_files(kernel, out), kernel.model_view())
        news = line if line != self._told_left_out.get(lane_key) else ""  # once, until it is another one
        self._told_left_out[lane_key] = line
        return prior, behind, news

    def _run_left_lane(self, prompt: str, *, max_rounds: Optional[int], max_tokens: int, timeout_s: float = MATCHED_TIMEOUT_S) -> Iterator[tuple[str, dict[str, Any]]]:
        dir_a = validate_project_dir(self._session.get("dir_a") or str(self.primary_kernel.workspace_root))
        k_left = self._get_kernel_for_dir(dir_a)
        lc = dict(self._session.get("left_controls") or {})
        ep = self._adapter_endpoint_info()
        runner = CodingAgentRunner(
            k_left,
            mode="kv_os",
            trial_id=self._session.get("trial_id", ""),
            trial_shell=self._session.get("allow_shell", False),
            max_rounds=max_rounds,
            timeout_s=timeout_s,
            n_ctx=lc.get("n_ctx", KVOS_CONTEXT_WINDOW),
            compact_high_water=lc.get("compact_high_water"),
            compact_scope=lc.get("compact_scope", "prompt"),
            max_tokens=max(MIN_THINKING_MAX_TOKENS, int(max_tokens)),
            auto_approve_writes=True,
            auto_approve_commands=True,
            model_id=ep.get("model_id") or None,
            dpo_scale=lc.get("dpo_scale"),
            loop_detector_profile=lc.get("loop_detector_profile"),
            loop_breaker_mode=lc.get("loop_breaker_mode"),
        )
        self._active_left_runner = runner
        try:
            prior, runner.behind, line = self._prior_turns_for_lane("left", k_left)
            if line:
                yield ("context_relief", {"round": 0, "mode": runner.mode, "action": "left_out", "files": [], "honest_label": line})
            for ev_name, payload in runner.run(prompt, prior_turns=prior):
                if ev_name == "done":
                    payload = {**payload, "behind": sorted(runner.behind)}
                yield (ev_name, payload)
        finally:
            runner.mailbox.close()
            if self._active_left_runner is runner:
                self._active_left_runner = None

    def _run_right_lane(self, prompt: str, *, max_rounds: Optional[int], max_tokens: int, timeout_s: float = MATCHED_TIMEOUT_S) -> Iterator[tuple[str, dict[str, Any]]]:
        dir_b_str = str(self._session.get("dir_b") or "").strip()
        if not dir_b_str:
            cloned = self.clone_dir_a_to_b(label="pi_auto")
            dir_b_str = cloned["dir_b"]
        dir_b = validate_project_dir(dir_b_str)
        engine = str(self._session.get("right_engine") or "legacy_builtin")
        if engine == "pi_cli":
            pi_sess = self._ensure_pi_session(dir_b)
            for ev_name, payload in pi_sess.run_turn(prompt, timeout_s=timeout_s):
                if ev_name == "done":
                    payload = {**payload, "pi_binary": str(pi_sess.pi_binary)}
                yield (ev_name, payload)
            return

        self._hide_as_in_the_project(dir_b)
        # Built-in faithful Pi-Linear fallback (exact append-only KV chain, same toolbox, Dir B)
        k_right = self._get_kernel_for_dir(dir_b)
        runner = CodingAgentRunner(
            k_right,
            mode="legacy",
            max_rounds=max_rounds,
            timeout_s=timeout_s,
            max_tokens=max(MIN_THINKING_MAX_TOKENS, int(max_tokens)),
            auto_approve_writes=True,
            auto_approve_commands=True,
        )
        self._active_right_runner = runner
        try:
            prior, runner.behind, line = self._prior_turns_for_lane("right", k_right)
            if line:
                yield ("context_relief", {"round": 0, "mode": runner.mode, "action": "left_out", "files": [], "honest_label": line})
            for ev_name, payload in runner.run(prompt, prior_turns=prior):
                if ev_name == "done":
                    payload = {**payload, "engine": "legacy_builtin", "behind": sorted(runner.behind)}
                yield (ev_name, payload)
        finally:
            runner.mailbox.close()
            if self._active_right_runner is runner:
                self._active_right_runner = None

    def run_ab_turn(
        self,
        prompt: str,
        *,
        target: str = "both",
        execution_mode: Optional[str] = None,
        max_rounds: Optional[int] = None,
        timeout_s: Optional[float] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Keep both lanes on the same settings for the entire streamed turn. `timeout_s`: None is what the person has set for the coding agent, else 15 minutes."""
        if timeout_s is None:
            timeout_s = self.primary_kernel.agent_limit_s() or MATCHED_TIMEOUT_S
        _until_the_end = self.primary_kernel.local_work.begin("a comparison is running")
        with self._lock:
            if self._turn_active:
                raise ValueError("A comparison turn is already running.")
            self._turn_active = True
        try:
            yield from self._run_ab_turn(prompt, target=target, execution_mode=execution_mode,
                                         max_rounds=max_rounds, timeout_s=timeout_s, max_tokens=max_tokens)
        finally:
            with self._lock:
                self._turn_active = False

    def _run_ab_turn(self, prompt: str, *, target: str, execution_mode: Optional[str],
                     max_rounds: Optional[int], timeout_s: float, max_tokens: int
                     ) -> Iterator[tuple[str, dict[str, Any]]]:
        timeout_s = validate_turn_timeout(timeout_s)
        clean_prompt = as_typed(prompt)
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty.")
        tgt = str(target or "both").strip().lower()
        if tgt not in ("both", "left", "right"):
            raise ValueError("target must be 'both', 'left', or 'right'.")

        eff_exec = (
            str(execution_mode).strip().lower()
            if execution_mode in VALID_EXECUTION_MODES
            else str(self._session.get("execution_mode") or "sequential")
        )
        eff_max_tokens = max(MIN_THINKING_MAX_TOKENS, int(max_tokens))
        if tgt in ("both", "left"):
            lc = self._session.get("left_controls") or {}
            window = lc.get("n_ctx", KVOS_CONTEXT_WINDOW)
            scope = lc.get("compact_scope", "prompt")
            limit = lc.get("compact_high_water")
            if limit is None:
                limit = default_compact_high_water(window, eff_max_tokens)
            validate_compaction(limit, scope, window, eff_max_tokens)

        trial = self._session.get("trial_id")
        if trial:
            if tgt != "both" or eff_exec != "sequential":
                raise ValueError("Use Send to Both in sequential mode for matched trials.")
            if self._session["turns"] and (not self._pi_session or not self._pi_session.is_running()):
                raise ValueError("The pi process ended. Start a fresh matched trial to keep histories paired.")
            if self._session["turns"] and self._session["turns"][0].get("opening_check") != "pass":
                raise ValueError("Opening usage could not be verified. Start a fresh matched trial.")
        if tgt != "left" and self._session.get("right_engine") == "pi_cli":
            info = self._selected_pi()
            if not info["available"] or not self._adapter_endpoint_info()["live_http"]:
                raise ValueError(info.get("error") or "Real pi is unavailable. Check the CLI path and model backend.")

        # Auto-clone scratch Dir B if running right/both without a configured Dir B
        if tgt in ("both", "right") and not str(self._session.get("dir_b") or "").strip():
            self.clone_dir_a_to_b(label="pi_auto")

        with self._lock:
            turn_idx = len(self._session.get("turns") or []) + 1
            dir_a = str(self._session.get("dir_a") or "")
            dir_b = str(self._session.get("dir_b") or "")
            right_engine = str(self._session.get("right_engine") or "legacy_builtin")

        exec_order = "sequential_no_contention" if eff_exec == "sequential" else "concurrent_shared_resource"
        cache_isolation_meta = {
            "isolated": bool(dir_a and dir_b and str(dir_a) != str(dir_b)),
            "condition": "isolated_per_lane_directories" if (dir_a and dir_b and str(dir_a) != str(dir_b)) else "uncontrolled_cache",
            "namespaces": {
                "left": f"ab:{self._session['session_id']}:left:t{turn_idx}",
                "right": f"ab:{self._session['session_id']}:right:t{turn_idx}",
            },
        }
        yield ("ab_start", {
            "session_id": self._session["session_id"],
            "turn_idx": turn_idx,
            "target": tgt,
            "execution_mode": eff_exec,
            "execution_order": exec_order,
            "single_gpu_fairness": eff_exec == "sequential",
            "cache_isolation": cache_isolation_meta,
            "prompt": clean_prompt,
            "dir_a": dir_a,
            "dir_b": dir_b,
            "right_engine": right_engine,
            "max_tokens_floor": eff_max_tokens,
        })

        left_receipt: Optional[dict[str, Any]] = None
        right_receipt: Optional[dict[str, Any]] = None

        if tgt == "both" and eff_exec == "parallel":
            ev_q: "queue.Queue[tuple[str, str, dict[str, Any]]]" = queue.Queue()
            done_lanes = {"left": False, "right": False}

            def _worker(lane: str, gen_fn: Any) -> None:
                try:
                    for ev_name, payload in gen_fn():
                        ev_q.put((lane, ev_name, payload))
                except Exception as exc:
                    ev_q.put((lane, "error", {"error": str(exc)}))
                finally:
                    ev_q.put((lane, "_worker_finished", {}))

            t_l = threading.Thread(
                target=_worker,
                args=("left", lambda: self._run_left_lane(clean_prompt, max_rounds=max_rounds, max_tokens=eff_max_tokens, timeout_s=timeout_s)),
                daemon=True,
            )
            t_r = threading.Thread(
                target=_worker,
                args=("right", lambda: self._run_right_lane(clean_prompt, max_rounds=max_rounds, max_tokens=eff_max_tokens, timeout_s=timeout_s)),
                daemon=True,
            )
            t_l.start()
            t_r.start()

            while not (done_lanes["left"] and done_lanes["right"]):
                lane, ev_name, payload = ev_q.get()
                if ev_name == "_worker_finished":
                    done_lanes[lane] = True
                    continue
                if ev_name == "done":
                    if lane == "left":
                        left_receipt = dict(payload)
                    else:
                        right_receipt = dict(payload)
                    yield ("lane_done", {"turn_idx": turn_idx, "lane": lane, "receipt": payload})
                else:
                    yield ("lane_event", {"turn_idx": turn_idx, "lane": lane, "event": ev_name, "payload": payload})
        else:
            lanes_to_run: list[str] = ["left", "right"] if tgt == "both" else [tgt]
            for lane in lanes_to_run:
                gen = (
                    self._run_left_lane(clean_prompt, max_rounds=max_rounds, max_tokens=eff_max_tokens, timeout_s=timeout_s)
                    if lane == "left"
                    else self._run_right_lane(clean_prompt, max_rounds=max_rounds, max_tokens=eff_max_tokens, timeout_s=timeout_s)
                )
                try:
                    for ev_name, payload in gen:
                        if ev_name == "done":
                            if lane == "left":
                                left_receipt = dict(payload)
                            else:
                                right_receipt = dict(payload)
                            yield ("lane_done", {"turn_idx": turn_idx, "lane": lane, "receipt": payload})
                        else:
                            yield ("lane_event", {"turn_idx": turn_idx, "lane": lane, "event": ev_name, "payload": payload})
                except Exception as exc:
                    err_rec = {"ok": False, "error": str(exc)}
                    if lane == "left":
                        left_receipt = err_rec
                    else:
                        right_receipt = err_rec
                    yield ("lane_event", {"turn_idx": turn_idx, "lane": lane, "event": "error", "payload": err_rec})

        left_diff = git_diff_snapshot(Path(dir_a) if dir_a else None)
        right_diff = git_diff_snapshot(Path(dir_b) if dir_b else None)
        turn_record = {
            "turn_idx": turn_idx,
            "timestamp": time.time(),
            "target": tgt,
            "execution_mode": eff_exec,
            "execution_order": exec_order,
            "single_gpu_fairness": eff_exec == "sequential",
            "cache_isolation": cache_isolation_meta,
            "prompt": clean_prompt,
            "left": left_receipt,
            "right": right_receipt,
            "left_diff": left_diff,
            "right_diff": right_diff,
            "note": {
                "winner": "",
                "tags": [],
                "why_better": "",
                "harness_idea": "",
                "updated_at": None,
            },
        }
        if trial:
            turn_record["allow_shell"] = self._session.get("allow_shell", False)
            turn_record["tools"] = ["read", "edit", "write", "ls"]
            if turn_record["allow_shell"]:
                turn_record["tools"].append("bash")
            if turn_idx == 1:
                turn_record["opening_check"] = check_trial_opening(left_receipt, right_receipt)
        with self._lock:
            self._session.setdefault("turns", []).append(turn_record)
            self._save_session()
            typed = "\n".join(str(t.get("prompt") or "") for t in self._session["turns"])
        self.primary_kernel.cut_answers.compare([(str(r["final_text"]), typed) for r in (left_receipt, right_receipt) if r and r.get("final_text")])

        yield ("ab_done", {
            "session_id": self._session["session_id"],
            "turn": turn_record,
        })

    def export_markdown(self) -> str:
        """Render the full A/B coding session + Dylan's turn notes as clean Markdown."""
        with self._lock:
            sess = json.loads(json.dumps(self._session))
        ep = self._adapter_endpoint_info()
        lc = sess.get("left_controls") or {}
        lines = [
            f"# KVDeck Coding A/B Lab Journal — {sess.get('name', 'Session')}",
            "",
            f"- **Session ID:** `{sess.get('session_id')}`",
            f"- **Model / Backend:** `{ep.get('model_id')}` (`{ep.get('adapter_name')}` · `{ep.get('base_url') or 'offline'}`)",
            f"- **Left Pane (`KVDeck-OS`):** `{sess.get('dir_a')}` · `dpo_scale={lc.get('dpo_scale')}` · `loop_breaker={lc.get('loop_breaker_mode')}` · `profile={lc.get('loop_detector_profile')}`",
            f"- **Right Pane (`{sess.get('right_engine')}`):** `{sess.get('dir_b')}`",
            f"- **Execution Mode:** `{sess.get('execution_mode')}` · **Output Floor:** `>= 65,536` (`64k`)",
            "",
            "## Side-by-Side Turn Summary",
            "",
            "| Turn | Winner | KVDeck-OS (Σ TTFT / Gen / Cutoffs / Wall) | Pi Classic (Σ TTFT / Gen / Cutoffs / Wall) | Tags |",
            "| :---: | :---: | :--- | :--- | :--- |",
        ]
        for t in sess.get("turns") or []:
            lr = t.get("left") or {}
            rr = t.get("right") or {}
            note = t.get("note") or {}
            l_str = (
                f"{lr.get('total_ttft_ms', 0)} ms · {lr.get('total_gen', 0)}t (Mean {lr.get('mean_gen', 0)}t) · {lr.get('cutoffs', 0)} cut · {lr.get('wall_s', 0)}s"
                if lr.get("ok") else ("err" if lr else "—")
            )
            r_str = (
                f"{rr.get('total_ttft_ms', 0)} ms · {rr.get('total_gen', 0)}t (Mean {rr.get('mean_gen', 0)}t) · {rr.get('cutoffs', 0)} cut · {rr.get('wall_s', 0)}s"
                if rr.get("ok") else ("err" if rr else "—")
            )
            tags = ", ".join(note.get("tags") or []) or "—"
            lines.append(f"| #{t.get('turn_idx')} | `{note.get('winner') or 'unscored'}` | {l_str} | {r_str} | {tags} |")

        lines.append("")
        lines.append("## Per-Turn Notes & Harness Optimization Ideas")
        lines.append("")
        for t in sess.get("turns") or []:
            note = t.get("note") or {}
            lines.append(f"### Turn #{t.get('turn_idx')}: {str(t.get('prompt') or '')[:140]}")
            lines.append(f"- **Winner:** `{note.get('winner') or 'unscored'}`")
            if note.get("tags"):
                lines.append(f"- **Tags:** {', '.join(f'`{tg}`' for tg in note['tags'])}")
            if note.get("why_better"):
                lines.append(f"- **Why one did better:** {note['why_better']}")
            if note.get("harness_idea"):
                lines.append(f"- **Harness upgrade idea:** {note['harness_idea']}")
            if "tools" in t:
                lines.append(f"- **Trial tools:** {', '.join(t['tools'])}")
                if "opening_check" in t:
                    lines.append(f"- **Opening cache check:** {t['opening_check']}")
            right = t.get("right") or {}
            if right.get("engine") == "pi_cli":
                lines.append(f"- **pi RPC:** {right.get('pi_version')} at `{right.get('pi_binary', 'auto')}`")
            elif right.get("engine"):
                lines.append(f"- **Right engine:** {right['engine']}")
            for lane in ("left", "right"):
                diff = t.get(lane + "_diff") or {}
                files = diff.get("changed_files") or ["none"]
                label = ", ".join(files) if diff.get("available") else "Git unavailable"
                lines.append(f"- **{lane.title()} Git changes:** {label}")
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def close(self) -> None:
        with self._lock:
            if self._pi_session is not None:
                self._pi_session.close()
                self._pi_session = None
            self._release_aux_kernels()

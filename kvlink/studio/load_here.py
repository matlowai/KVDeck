"""What a Studio tells `loading.Loader` about itself, and what it does for it."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Mapping, Optional

from kvlink.studio import servers
from kvlink.studio.adapters import HeliosAdapter

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel


class OfStudio:
    def __init__(self, kernel: "StudioKernel") -> None:
        self.kernel = kernel
        self.who = f"Studio in project {kernel.workspace_root.name}"
        self.chimera: Any = None  # the voice, set by the server: it goes along with a change
        self.chimera_mode = "auto"

    def in_use(self) -> tuple[str, str]:
        adapter = self.kernel.adapter
        if getattr(adapter, "name", "").startswith("transformers"):  # a model inside KVDeck itself
            return "", ""
        return str(getattr(adapter, "base_url", "") or ""), str(getattr(adapter, "_last_model_id", "") or getattr(adapter, "default_model", "") or "")

    def files(self) -> int:
        return len(self.kernel._files_on_card())

    def others(self, address: str) -> Mapping[str, bool]:
        return self.kernel.kept.neighbours.users(address)

    def busy(self, address: str) -> Optional[bool]:
        """Only Flare says it. What this Studio asks itself is told by `working`."""
        if self.working():
            return False
        said = HeliosAdapter(base_url=address).metrics()
        active, waiting = said.get("flare_active_requests"), said.get("flare_pending_requests")
        return None if active is None else bool(active or waiting)

    def reads_in(self, address: str, model: str) -> Optional[float]:
        speeds = self.kernel._speeds.get((address, model))
        tokens = sum(int(b.get("tokens") or 0) for b in self.kernel._files_on_card())
        return tokens / max(speeds) if speeds and max(speeds) > 0 else None

    def working(self) -> str:
        return self.kernel.local_work.now()

    def hold(self, given_up: threading.Event) -> bool:
        return self.kernel.local_work.hold(given_up)

    def let_go(self) -> None:
        self.kernel.local_work.let_go()

    def change(self, address: str, adapter: str, model: str) -> None:
        rows = (r for r in self.kernel.known_servers()[0] if servers.place(r["backend_url"]) == servers.place(address) and r["model_id"] == model)
        self.kernel.select_backend({"backbone_id": next((r["id"] for r in rows), ""), "backend_url": address, "adapter": adapter, "model_id": model},
                                   chimera=self.chimera, chimera_mode=self.chimera_mode)

    def watched(self) -> bool:
        with self.kernel._sse_lock:
            return bool(self.kernel._sse_subscribers)

    def tell(self) -> None:
        self.kernel.local_work.look_again()
        self.kernel.emit("state_sync", {"reason": "loading"})

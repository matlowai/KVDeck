"""The RAM floor follows the computer's memory. Every case reads a pretended /proc/meminfo. CPU only."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kvlink import client, host_memory, server
from kvlink.chimera.chimerad import ChimeraDaemon
from kvlink.os_core.lcars_watchdog import LCARSWatchdog
from kvlink.studio.adapters import HeliosAdapter, _read_host_meminfo
from kvlink.studio.cockpit_telemetry import load_sidecar_telemetry
from kvlink.studio.kernel import StudioKernel

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB_KB = 1024 * 1024
# MemTotal in kB as such computers report it, and the floor expected there
COMPUTERS = [(16_374_000, 2.5), (32_780_000, 5.0), (96_154_000, 14.0), (None, 14.0)]


def pretend(monkeypatch, tmp_path: Path, total_kb, available_gib: float = 8.0) -> Path:
    """Put a pretended /proc/meminfo in place. `total_kb` None: there is none to read."""
    path = tmp_path / "meminfo"
    if total_kb is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(f"MemTotal: {total_kb} kB\nMemAvailable: {int(available_gib * GIB_KB)} kB\n", encoding="utf-8")
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(path))
    return path


@pytest.mark.parametrize("total_kb,floor", COMPUTERS)
def test_floor_and_watchdog_colours_follow_the_total(monkeypatch, tmp_path, total_kb, floor):
    pretend(monkeypatch, tmp_path, total_kb)
    assert host_memory.ram_floor_gib() == floor
    yellow, red = floor * 18 / 14, floor * 14.5 / 14
    for available, level in ((yellow + 0.05, "GREEN"), (yellow - 0.05, "YELLOW"), (red - 0.05, "RED")):
        snap = LCARSWatchdog(meminfo_reader=lambda value=available: value).evaluate()
        assert snap.alert_level == level, (total_kb, available)
        assert snap.metrics["ram_floor_gib"] == floor
    said = snap.alerts[0]
    assert f"standing floor {floor:.1f} GiB" in said.message
    assert f"stay above {floor:.1f} GiB floor" in said.recommendation


def test_a_bad_meminfo_counts_as_unknown(monkeypatch, tmp_path):
    for text in ("", "MemTotal:\n", "MemTotal: many kB\n", "MemTotal: 0 kB\n"):
        path = tmp_path / "bad"
        path.write_text(text, encoding="utf-8")
        assert host_memory.ram_floor_gib(str(path)) == 14.0, text


@pytest.mark.parametrize("total_kb,floor", COMPUTERS)
def test_staging_reports_and_refuses_at_this_computers_floor(monkeypatch, tmp_path, total_kb, floor):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.py").write_text("x = 1\n", encoding="utf-8")
    kernel = StudioKernel(tmp_path / "ws", state_dir=tmp_path / "state")
    pretend(monkeypatch, tmp_path, total_kb, available_gib=floor + 0.5)
    assert kernel.stage_to_headroom("a.py")["headroom"]["headroom_floor_gib"] == floor
    if total_kb is None:
        return  # nothing to read, so nothing is refused
    pretend(monkeypatch, tmp_path, total_kb, available_gib=floor - 0.5)
    assert kernel.list_headroom_staged()["headroom_ok"] is False
    with pytest.raises(RuntimeError, match=f"below {floor:.1f} GiB safety floor"):
        kernel.stage_to_headroom("a.py")


@pytest.mark.parametrize("total_kb,floor", COMPUTERS)
def test_memory_bar_shows_this_computers_floor(monkeypatch, tmp_path, total_kb, floor):
    pretend(monkeypatch, tmp_path, total_kb, available_gib=15.0)
    read = _read_host_meminfo()
    assert read["safety_floor_mib"] == round(floor * 1024, 1)
    host = HeliosAdapter(base_url="http://127.0.0.1:9").vram_map()["host_ram"]
    if total_kb is None:
        assert host["segments"] == []
        return
    assert read["available_for_offload_mib"] == round((15.0 - floor) * 1024, 1)
    segments = {s["id"]: s for s in host["segments"]}
    assert segments["safety_floor"]["label"] == f"{floor:g} GiB Safety Floor"
    assert f">= {floor:g} GiB" in segments["safety_floor"]["note"]
    assert f"- {floor:g} GiB" in segments["available_offload"]["note"]


@pytest.mark.parametrize("total_kb,floor", COMPUTERS)
def test_cockpit_and_voice_server_use_the_same_floor(monkeypatch, tmp_path, total_kb, floor):
    pretend(monkeypatch, tmp_path, total_kb, available_gib=floor * 16 / 14)  # between red and yellow
    (tmp_path / "heartbeat.json").write_text(
        json.dumps({"host_memory": {"available_gib": floor * 16 / 14}}), encoding="utf-8")
    ram = load_sidecar_telemetry(tmp_path)["fleet_health"]["host_ram"]
    assert (ram["floor_gib"], ram["state"]) == (floor, "tight")
    assert load_sidecar_telemetry(None)["fleet_health"]["host_ram"]["floor_gib"] == floor
    if total_kb is not None:
        lcars = ChimeraDaemon().get_live_telemetry()["lcars_watchdog"]
        assert (lcars["alert_level"], lcars["ram_floor_gib"]) == ("YELLOW", floor)


def test_the_pages_write_no_fixed_number():
    for page in ("studio/skins/code_ide/skin.js", "studio/skins/chronicler/skin.js"):
        text = (REPO_ROOT / page).read_text(encoding="utf-8")
        for fixed in ("14 GiB", "14336", "headroom_floor_gib: 14"):
            assert fixed not in text, (page, fixed)


def test_the_page_dot_warns_below_the_servers_floor():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = """
    import { computeWatchdogDotState as dot } from "./studio_v2/modules/a11y_voice.js";
    const at = (mem, floor) => dot({ defcon: "GREEN", metrics: { mem_available_gib: mem, ram_floor_gib: floor } });
    console.log(JSON.stringify([at(9.0, 2.5), at(2.0, 2.5), at(11.4)]));
    """
    done = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=30, check=True)
    fine, low, unreported = json.loads(done.stdout)
    assert fine["showAlert"] is False
    assert low["showAlert"] is True and "< 2.5 GiB floor" in low["title"]
    assert unreported["showAlert"] is True and "< 14 GiB floor" in unreported["title"]


@pytest.mark.parametrize("given,passed", [(None, "2.5"), (0.0, "0.0"), (2.5, "2.5"), (14.0, "14.0")])
def test_the_daemon_gets_this_computers_floor_or_what_was_said(monkeypatch, tmp_path, given, passed):
    pretend(monkeypatch, tmp_path, 16_374_000)
    started = []

    class Started(Exception):
        pass

    def popen(cmd, **_):
        started.extend(cmd)
        raise Started

    monkeypatch.setattr(client.subprocess, "Popen", popen)
    daemon = tmp_path / "daemon"
    daemon.write_text("", encoding="utf-8")
    with pytest.raises(Started):
        client.KVLinkDaemonClient(daemon_bin=str(daemon), ram_floor_gib=given)
    assert started[started.index("--ram-floor-gib") + 1] == passed


@pytest.mark.parametrize("said,given", [([], None), (["--ram-floor-gib", "0"], 0.0), (["--ram-floor-gib", "2.5"], 2.5)])
def test_the_server_passes_on_only_what_was_said(monkeypatch, said, given):
    seen = {}

    def no_daemon(**kwargs):
        seen.update(kwargs)
        raise FileNotFoundError("no daemon in a test")

    monkeypatch.setattr(server, "KVLinkDaemonClient", no_daemon)
    monkeypatch.setattr(sys, "argv", ["kvlink-server", *said])
    with pytest.raises(SystemExit):
        server.main()
    assert seen["ram_floor_gib"] == given

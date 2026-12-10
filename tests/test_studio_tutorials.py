"""Verification tests for KVLink Studio Interactive Tutorials, Recovery Hub, and Wheel Packaging."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from kvlink.studio.docs_kb import CompanionKBIndex

REPO = Path(__file__).resolve().parents[1]
STUDIO = REPO / "studio"


class TestStudioTutorialsAndPackaging(unittest.TestCase):
    def test_tutorials_assets_syntax_zero_hex_and_zero_host_leaks(self) -> None:
        js_path = STUDIO / "tutorials.js"
        css_path = STUDIO / "tutorials.css"
        html_path = STUDIO / "index.html"
        shell_path = STUDIO / "shell.js"
        for p in (js_path, css_path, html_path, shell_path):
            self.assertTrue(p.exists(), f"Missing {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/mnt/", txt, f"Host /mnt/ path leaked in {p.name}")
            self.assertNotIn("/home/", txt, f"Host /home/ path leaked in {p.name}")

        # Pure CSS custom properties (zero hardcoded hex) for full 7-theme + WCAG AAA parity
        css_txt = css_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"#[0-9a-fA-F]{3,8}\b", css_txt), "Found hardcoded hex in tutorials.css")
        self.assertIn("prefers-reduced-motion", css_txt)
        self.assertIn('data-a11y-motion="reduce"', css_txt)

        # Syntax check tutorials.js & shell.js when node is installed
        if shutil.which("node"):
            for jsf in (js_path, shell_path):
                res = subprocess.run(["node", "--check", str(jsf)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"node --check failed on {jsf.name}: {res.stderr}")

    def test_tutorials_html_shell_wiring_and_recovery_actions(self) -> None:
        html = (STUDIO / "index.html").read_text(encoding="utf-8")
        shell = (STUDIO / "shell.js").read_text(encoding="utf-8")
        js = (STUDIO / "tutorials.js").read_text(encoding="utf-8")

        for dom_id in (
            'href="/tutorials.css"',
            'id="btn-open-tutorials"',
            'id="btn-welcome-tutorials"',
            'id="tutorial-coach-dock"',
            'id="tutorial-hub-overlay"',
            'id="tutorial-complete-overlay"',
        ):
            self.assertIn(dom_id, html, f"Missing {dom_id} in studio/index.html")

        for sym in (
            'import { initTutorials } from "/tutorials.js"',
            '"#tutorial-hub-overlay"',
            '"#tutorial-complete-overlay"',
            '"act_open_tutorials"',
            "initTutorials({",
        ):
            self.assertIn(sym, shell, f"Missing {sym} in studio/shell.js")

        # All 5 interactive tutorial tracks + all 4 post-tutorial recovery hub choices
        for track_id in (
            "midbus_object_files",
            "multi_agent_blast_radius",
            "live_hotswap_sigkv_3regime",
            "coding_agent_ab_and_amend",
            "a11y_voice_and_kb",
        ):
            self.assertIn(track_id, js)
        for hub_action in ("restore_prior", "another_tutorial", "load_project", "fresh_session"):
            self.assertIn(hub_action, js)

    def test_wheel_packaging_includes_assets_and_companion_kb(self) -> None:
        pyproj = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"assets/*"', pyproj)
        self.assertIn('"kvlink._docs_assets"', pyproj)
        self.assertIn('"studio_help_kb.md"', pyproj)

        with tempfile.TemporaryDirectory() as tmp:
            kb = CompanionKBIndex(db_path=Path(tmp) / "kb.db")
            res = kb.search("Interactive Studio Tutorials", top_k=5)
            hits = res.get("hits") if isinstance(res, dict) else res
            self.assertTrue(hits, f"Expected Companion KB to index Interactive Studio Tutorials, got {res}")
            self.assertTrue(any("tutorial" in str(h.get("heading", "")).lower() for h in hits))


if __name__ == "__main__":
    unittest.main()

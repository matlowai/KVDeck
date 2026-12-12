"""Synthetic sources only. No server, model, shell tools or network required."""
from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path
import tempfile
import unittest

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.source_views import ViewConflict, resolve_python_view


def digest(data):
    return hashlib.sha256(data).hexdigest()


class SourceViewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.workspace = base / "files"
        self.workspace.mkdir()
        self.source = self.workspace / "store.py"
        self.guard = GuardrailsEngine(self.workspace, floor_path=base / "floor.json",
                                      audit_path=base / "audit.jsonl")
        self.data = b"class Store:\n    def locate(self, x):\n        return divmod(x, 16)\n"
        self.source.write_bytes(self.data)

    def read(self, data, name="Store.locate"):
        return resolve_python_view(self.guard, "store.py", name, expected_sha256=digest(data))

    def test_shift_puts_decoy_at_old_address(self):
        original = self.read(self.data)
        decoy = self.data.replace(b"Store", b"Other").replace(b"16", b"88")
        final = decoy + b"# distant declaration\n" * 600 + self.data.replace(b"16", b"24")
        self.source.write_bytes(final)
        with self.assertRaises(ViewConflict):
            self.read(self.data)
        current = self.read(final)
        self.assertIn(b"88", final[original.start_byte:original.end_byte])
        self.assertGreater(current.start_line, 600)
        self.assertEqual(current.body, original.body.replace(b"16", b"24"))
        self.assertEqual(current.body, final[current.start_byte:current.end_byte])
        self.assertEqual(current.source_sha256, digest(final))
        self.assertEqual(current.span_sha256, digest(current.body))
        self.assertEqual(self.source.read_bytes(), final)
        self.assertIn(b"16", original.body)
        with self.assertRaises(FrozenInstanceError):
            original.body = current.body

    def test_noop_then_change_outside_symbol(self):
        before = self.read(self.data)
        self.assertEqual(before, self.read(self.data))
        final = self.data + b"other = 42\n"
        self.source.write_bytes(final)
        after = self.read(final)
        self.assertEqual(before.span_sha256, after.span_sha256)
        self.assertNotEqual(before.source_sha256, after.source_sha256)

    def test_ambiguous_missing_or_invalid_source_never_returns_whole_file(self):
        for data in (self.data * 2, self.data.replace(b"locate", b"removed"),
                     b"class Store:\n    def locate(", b"# \xff\n" + self.data,
                     self.data + b"if flag:\n    class Store: pass\n"):
            with self.subTest(revision=digest(data)):
                self.source.write_bytes(data)
                with self.assertRaises(ViewConflict):
                    self.read(data)

    def test_rechecks_access_and_full_digest(self):
        self.read(self.data)
        with self.assertRaises(ViewConflict):
            resolve_python_view(self.guard, "store.py", "Store.locate",
                                expected_sha256=digest(self.data)[:16])
        denied = GuardrailsEngine(self.workspace, policy={"locked_paths": ["store.py"]},
                                  floor_path=self.guard.floor_path, audit_path=self.guard.audit_path)
        with self.assertRaises(PermissionError):
            resolve_python_view(denied, "store.py", "Store.locate", expected_sha256=digest(self.data))
        self.source.rename(self.workspace / "moved.py")
        with self.assertRaises(FileNotFoundError):
            self.read(self.data)

    def test_utf8_crlf_decorators_and_no_final_newline(self):
        prefix = "text = 'π\u2028λ'\r\nclass Store:\r\n".encode()
        expected = b"    @staticmethod\r\n    async def locate(x):\r\n        return x"
        data = prefix + expected
        self.source.write_bytes(data)
        view = self.read(data)
        self.assertEqual(view.body, expected)
        self.assertEqual((view.start_line, view.end_line), (3, 5))
        self.assertEqual((view.start_byte, view.end_byte), (len(prefix), len(data)))

    def test_multiline_decorator_starts_at_marker(self):
        body = b"    @(\n        first\n    )\n    @second\n    def locate(self): pass\n"
        data = b"class Store:\n    @other\n    def skip(self): pass\n" + body
        self.source.write_bytes(data)
        self.assertEqual(self.read(data).body, body)

    def test_two_pasts_one_current_view(self):
        views = []
        for width in (16, 32):
            old = self.data.replace(b"16", str(width).encode())
            self.source.write_bytes(old)
            pinned = self.read(old)
            final = old.replace(str(width).encode(), b"24")
            self.source.write_bytes(final)
            with self.assertRaises(ViewConflict):
                self.read(old)
            self.assertNotEqual(pinned.span_sha256, self.read(final).span_sha256)
            views.append(self.read(final))
        self.assertEqual(views[0], views[1])

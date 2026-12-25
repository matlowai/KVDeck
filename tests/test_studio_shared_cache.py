"""Exercise Studio's shared Helios adapter without running a model."""
import tempfile
import unittest
from pathlib import Path

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.kernel import StudioKernel, _format_brick_body
from kvlink.studio.agent_policy import KVOSPolicy


class Registry(HeliosAdapter):
    def __init__(self, root):
        super().__init__("offline://registry", weights_dir=root, nvme_root=root)
        self.rows = {}
        self.extractions = 0
        self.unavailable = False
        self.fail_extract = False

    def list_engine_bricks(self):
        if self.unavailable:
            return {"status": 503}
        return {"status": 200, "data": {"bricks": [{"brick_id": k} for k in self.rows]}}

    def metrics(self):
        return {}

    def vram_map(self):
        return {}

    def health(self):
        return {"ok": True, "live": True, "adapter": "helios", "model_id": "model"}

    def _post(self, path, payload, timeout=180):
        if path == "/v1/kv/extract":
            if self.fail_extract:
                return 503, {}
            self.extractions += 1
            self.rows[payload["brick_id"]] = self.extractions
            return 200, {"n_pages": 2, "n_tokens": 110}
        if path == "/v1/kv/evict":
            for key in payload["brick_ids"]:
                self.rows.pop(key, None)
            return 200, {"remaining": len(self.rows)}
        if path == "/tokenize":  # a server without a tokenizer
            return 404, {}
        raise AssertionError(path)


class SharedCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.adapter = Registry(root)
        self.workspace = root / "files"
        self.workspace.mkdir()
        self.path = self.workspace / "file.py"
        self.path.write_text("value = 1\n" * 160)
        self.readers = [
            StudioKernel(self.workspace, adapter=self.adapter, state_dir=root / name)
            for name in ("a", "b")
        ]

    def sync(self, reader):
        return reader.sync_kv(skip_mount=True, system_prompt="system")

    def mount(self):
        for reader in self.readers:
            with reader.defer_kv_sync():
                reader.mount_file("file.py")
            self.sync(reader)
        self.assertEqual(self.adapter.extractions, 2)  # slot 0 and the file
        self.slot0, handle = self.adapter.rows
        return handle

    def test_registry_restart_rebuilds_once_before_returning_cached_plan(self):
        handle = self.mount()
        self.adapter.rows.clear()
        for reader in self.readers:
            result = self.sync(reader)
            self.assertFalse(result.get("fast_path_hit"))
            self.assertEqual(result["helios_brick_ids"], [self.slot0, handle])
            self.assertIn(handle, self.adapter.rows)
        self.assertEqual(self.adapter.extractions, 4)
        self.assertTrue(self.sync(self.readers[0])["fast_path_hit"])
        self.adapter.unavailable = True
        with self.assertRaisesRegex(RuntimeError, "registry"):
            self.sync(self.readers[0])
        with self.assertRaisesRegex(RuntimeError, "registry"):
            KVOSPolicy(self.readers[0], []).compose()

    def test_publish_retain_retry_and_last_reader_release(self):
        old = self.mount()
        a, b = self.readers
        self.path.write_text("value = 2\n" * 160)
        with a.defer_kv_sync():
            a.mount_file("file.py")
        self.adapter.fail_extract = True
        with self.assertRaisesRegex(RuntimeError, "503"):
            self.sync(a)
        self.assertEqual(set(self.adapter.rows), {self.slot0, old})
        self.adapter.fail_extract = False
        _, new = self.sync(a)["helios_brick_ids"]
        self.assertNotEqual(new, old)
        self.assertEqual(self.sync(b)["helios_brick_ids"], [self.slot0, old])
        self.assertEqual(set(self.adapter.rows), {self.slot0, old, new})
        with b.defer_kv_sync():
            b.mount_file("file.py")
        self.assertEqual(self.sync(b)["helios_brick_ids"], [self.slot0, new])
        self.assertEqual(self.adapter.extractions, 3)
        self.assertEqual(set(self.adapter.rows), {self.slot0, new})
        self.adapter.release_reader(a)
        self.assertIn(new, self.adapter.rows)
        self.adapter.release_reader(b)
        self.assertFalse(self.adapter.rows)

    def test_a_file_that_changes_while_a_question_is_put_together(self):
        """A command of the coding agent did it in the middle of its work, and the whole run ended with "Studio bus changed"."""
        self.mount()
        reader, real = self.readers[0], self.adapter._post
        for times, answered in ((1, True), (3, True), (9, False)):
            left = [times]

            def meanwhile(path, payload, timeout=180):
                if path == "/v1/kv/extract" and left[0]:
                    left[0] -= 1
                    self.path.write_text(f"value = {times}{left[0]}\n" * 160)
                    with reader.defer_kv_sync():
                        reader.mount_file("file.py")
                return real(path, payload, timeout)

            self.path.write_text(f"begin = {times}\n" * 160)
            with reader.defer_kv_sync():
                reader.mount_file("file.py")
            self.adapter._post = meanwhile
            with self.subTest(times=times):
                if answered:
                    result = reader.sync_kv(skip_mount=True, system_prompt="system", for_question=True)
                    self.assertEqual(left, [0])
                    self.assertEqual(result["bus_revision"], reader.bus_revision)
                    self.assertIn(f"value = {times}0", reader.active_bricks[-1]["content"])
                    self.assertTrue(set(result["helios_brick_ids"]) <= set(self.adapter.rows))
                else:  # it does not go on for ever
                    with self.assertRaisesRegex(RuntimeError, "Studio bus changed"):
                        reader.sync_kv(skip_mount=True, system_prompt="system", for_question=True)
            self.adapter._post = real

    def test_pending_reader_protects_handle_during_release(self):
        handle = self.mount()
        plan = self.adapter.begin_plan()
        reader = self.readers[0]
        brick = reader.active_bricks[1]
        info = plan.extract(brick_id=brick["id"], body_text=_format_brick_body(brick),
                            system_prompt="system", primer_text=reader._stable_calibration_primer())
        self.assertEqual(info["helios_brick_id"], handle)
        for reader in self.readers:
            self.adapter.release_reader(reader)
        self.assertIn(handle, self.adapter.rows)
        self.adapter.finish_plan(plan, reader, None)
        self.assertFalse(self.adapter.rows)

    def test_plain_system_identity_and_exact_logical_eviction(self):
        def extract(label, system):
            return self.adapter.extract_brick(label, "body", system)["helios_brick_id"]
        a = extract("api", "system A")
        b = extract("api", "system B")
        other = extract("api_helpers", "system A")
        self.assertNotEqual(a, b)
        self.adapter.evict_brick("api")
        self.assertEqual(set(self.adapter.rows), {other})

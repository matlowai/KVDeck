import os
from pathlib import Path
import unittest

from coverage import Ref, Resolver, changed, replay, transport
import json


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.a = Ref("local", 2, "a", "new")
        self.b = Ref("local", 2, "b", "same")
        self.current = {"a": "new", "b": "same"}
        self.reader = Resolver("local", 2, self.current)

    def test_dirty_wins_and_old_request_fails(self):
        dirty = changed({"a": "old", "b": "same"}, self.current)
        reader = Resolver("local", 2, self.current, dirty)
        old = self.a._replace(revision="old")
        self.assertEqual(reader.resolve(self.a, old).source, "overlay")
        self.assertRaises(ValueError, reader.resolve, old, self.a)
        self.assertRaises(ValueError, reader.register, [self.b, self.a])
        reader.register([self.b])
        self.assertEqual(reader.resolve(self.b).source, "registered")

    def test_no_op(self):
        self.assertEqual(changed(self.current, dict(self.current, a="new")), set())
        self.reader.register([self.a, self.b])
        for ref in (self.b, self.a, self.b):
            self.assertEqual(self.reader.resolve(ref).promotion, 0)

    def test_scope_before_promotion(self):
        self.reader.register([self.a, self.b], 7)
        for bad in (self.a._replace(owner="other"), self.a._replace(generation=1),
                    self.a._replace(generation=2.0), self.a._replace(revision="old")):
            self.assertRaises(ValueError, self.reader.resolve, bad, self.a)
        self.assertEqual([self.reader.resolve(r).promotion
                          for r in (self.a, self.b, self.a)], [7, 0, 0])

    def test_stale_sibling_rejects_whole_pack(self):
        for bad in (self.b._replace(revision="old"), self.b._replace(owner="other"),
                    self.b._replace(generation=1)):
            self.assertRaises(ValueError, self.reader.register, [self.a, bad], 7)
            self.assertRaises(ValueError, self.reader.resolve, self.a)
        self.reader.register([self.a, self.b])
        self.assertRaises(ValueError, self.reader.register, [self.b])

    def test_missing_requires_exact_fallback(self):
        for name in ("mathx.js", "mesher.js"):
            ref = self.a._replace(path=name)
            reader = Resolver("local", 2, {name: "new"})
            for bad in (None, self.a, ref._replace(owner="other"),
                        ref._replace(generation=1), ref._replace(revision="old")):
                self.assertRaises(ValueError, reader.resolve, ref, bad)
            self.assertEqual(reader.resolve(ref, ref).source, "fallback")
            self.assertRaises(ValueError, reader.resolve, self.a, self.a)

    def test_optional_replay(self):
        path = Path(os.environ.get("REPLAY_LEDGER", "/evidence/ledger.json"))
        if "REPLAY_LEDGER" not in os.environ and not path.exists():
            self.skipTest("optional ledger absent")
        data = json.loads(path.read_text(), object_pairs_hook=transport._unique)
        self.assertEqual(replay(data)["paths"], 27)
        for row in data["kvdeck"]["requests"]:
            if row["phase"] == "publication" and "src/harbor.js" in row["revisions"]:
                row["revisions"]["src/harbor.js"] = "obsolete"
                break
        self.assertRaises(ValueError, replay, data)


if __name__ == "__main__":
    unittest.main()

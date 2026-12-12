import json
import unittest
from collections import Counter

import study19 as s


class Retirement(unittest.TestCase):
    def setUp(self):
        self.cost = Counter()
        self.state = s.initial()
        for parent, client in enumerate((0, 1, 0)):
            self.state, _ = s.submit(self.state, client, parent // 2 + 1,
                                     parent, "prefix", self.cost)

    def ack(self, client, seq):
        self.state = s.acknowledge(self.state, client, seq, "prefix", self.cost)

    def test_gap(self):
        self.ack(0, 2)
        self.ack(1, 1)
        self.assertEqual(json.loads(self.state[1])[:2], [[0, 1], [[2], []]])
        self.assertEqual(s.submit(self.state, 0, 1, 0, "prefix", self.cost),
                         (self.state, (1, 2)))
        self.ack(0, 1)
        self.assertEqual(json.loads(self.state[1]), [[2, 1], [[], []], []])

    def test_duplicate_ack(self):
        for seq in (2, 1):
            self.ack(0, seq)
            snapshot = self.state
            self.ack(0, seq)
            self.assertEqual(self.state, snapshot)

    def test_retired_fresh_parent(self):
        self.ack(1, 1)
        for parent in (1, 3):
            self.assertEqual(s.submit(self.state, 1, 1, parent, "prefix", self.cost),
                             (self.state, "retired"))

    def test_changed_parent_conflict(self):
        with self.assertRaises(s.prior["Conflict"]):
            s.submit(self.state, 0, 1, 3, "prefix", self.cost)

    def test_negative_controls(self):
        self.assertEqual(s.run("maximum", 2)["lost"], 1)
        self.assertEqual(s.run("newest", 2)["lost"], 4)

    def test_sweep(self):
        data = s.experiment()
        self.assertEqual([arms["prefix"]["peak"] for arms in data.values()],
                         [87, 256, 1207])
        for arm in data[32].values():
            self.assertEqual((arm["outstanding"], arm["rejected"]), (544, 2688))
        self.assertEqual(data[32]["prefix"]["final"], 20)

import unittest

import numpy as np

from castalign import Graph, TranslateParametric
from castalign.graph_model import PairStatus, pair_info


def _graph(edges, images=(), nodes=()):
    """Build a graph from (a, b) edges, each a shift; nodes in `images` get an image."""
    g = Graph("test")
    names = list(nodes) + [n for n in images if n not in nodes]
    for a, b in edges:
        names.extend(n for n in (a, b) if n not in names)
    for n in names:
        g.add_node(n, image=np.ones((1, 8, 8), dtype=np.uint8) if n in images else None)
    for i, (a, b) in enumerate(edges):
        g.add_edge(a, b, TranslateParametric(x=float(i + 1)))
    return g


class TestPairInfo(unittest.TestCase):
    def setUp(self):
        self.g = _graph([("a", "b"), ("b", "c")], images=["a", "b", "c", "d"], nodes=["d", "e"])

    def test_cannot_align(self):
        cases = [
            (None, "a", PairStatus.INCOMPLETE),
            ("a", None, PairStatus.INCOMPLETE),
            ("a", "a", PairStatus.SAME_NODE),
            ("a", "e", PairStatus.NO_IMAGE),
            ("e", "a", PairStatus.NO_IMAGE),
        ]
        for movable, fixed, status in cases:
            info = pair_info(self.g, movable, fixed)
            self.assertEqual(info.status, status, (movable, fixed))
            self.assertFalse(info.can_align)

    def test_can_align(self):
        cases = [
            ("b", "a", PairStatus.DIRECT_EDGE, ("b", "a")),
            ("a", "c", PairStatus.CONNECTED, ("a", "b", "c")),
            ("a", "d", PairStatus.NOT_CONNECTED, ()),
        ]
        for movable, fixed, status, route in cases:
            info = pair_info(self.g, movable, fixed)
            self.assertEqual((info.status, info.route), (status, route), (movable, fixed))
            self.assertTrue(info.can_align)

    def test_unknown_node_raises(self):
        for movable, fixed in [("a", "zz"), (None, "zz")]:
            with self.assertRaises(KeyError):
                pair_info(self.g, movable, fixed)

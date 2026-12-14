import unittest

import numpy as np

from castalign import Graph, TranslateParametric
from castalign.graph_model import EdgeHistory, PairStatus, pair_info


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


class TestEdgeHistory(unittest.TestCase):
    def setUp(self):
        self.g = _graph([("a", "b"), ("a", "c")], nodes=["d"])
        self.history = EdgeHistory(self.g)

    def test_undo_restores_edges_exactly(self):
        g, history = self.g, self.history
        before = repr(g.edges)
        with history.recording("a", "b"):
            g.remove_edge("a", "b")
        with history.recording("c", "d"):
            g.add_edge("c", "d", TranslateParametric(x=7.0))
        with history.recording("c", "a"):
            g.add_edge("c", "a", TranslateParametric(x=8.0), update=True)
        self.assertEqual(history.undo(), ("c", "a"))  # Replaced transform comes back
        self.assertEqual(history.undo(), ("c", "d"))  # Added edge goes
        self.assertEqual(history.undo(), ("a", "b"))  # Deleted edge comes back...
        self.assertEqual(repr(g.edges), before)  # ...in its place among a's neighbours
        self.assertFalse(history.can_undo)

    def test_nothing_recorded_if_edge_unchanged(self):
        with self.history.recording("a", "b"):
            pass
        self.assertFalse(self.history.can_undo)
        with self.assertRaises(KeyError):
            with self.history.recording("a", "zz"):
                pass
        with self.assertRaises(ValueError):
            with self.history.recording("a", "a"):
                pass

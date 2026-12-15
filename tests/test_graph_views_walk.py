import math
import unittest

import castalign as ca
from castalign import Graph, Identity
from castalign.graph_views import ViewOptions
from castalign.graph_views.ego import build_ego_display
from castalign.graph_views.walk import WalkHistory, start_node


def _graph(edges):
    """Build a graph from (a, b) edges (each a shift) or (a, b, transform) edges."""
    g = Graph("test")
    for edge in edges:
        for n in edge[:2]:
            if n not in g.nodes:
                g.add_node(n)
    for i, edge in enumerate(edges):
        g.add_edge(edge[0], edge[1], edge[2] if len(edge) == 3 else ca.TranslateParametric(x=float(i + 1)))
    return g


# A chain a - b - c - d - e, with c's segmentation c_seg in c's space and f off to the side of a
CHAIN = [("a", "b"), ("b", "c"), ("c", "c_seg", Identity()), ("c_seg", "d"), ("d", "e"), ("f", "a")]


class TestWalkHistory(unittest.TestCase):
    def test_back_forward_and_new_visit_drops_ahead(self):
        h = WalkHistory("a")
        for node in ["b", "c", "d"]:
            h.visit(node)
        self.assertEqual(h.back(), "c")
        self.assertEqual(h.back(), "b")
        self.assertEqual(h.forward(), "c")
        h.visit("x")
        self.assertEqual(h.entries, ["a", "b", "c", "x"])
        self.assertFalse(h.can_go_forward)

    def test_stepping_to_and_fro_moves_along_the_history(self):
        h = WalkHistory("a")
        h.visit("b")
        h.visit("a")  # The node just before: back
        self.assertEqual((h.entries, h.index), (["a", "b"], 0))
        h.visit("b")  # The node just after: forward
        self.assertEqual((h.entries, h.index), (["a", "b"], 1))

    def test_recent_includes_the_current_node(self):
        h = WalkHistory("n0")
        for i in range(1, 12):
            h.visit(f"n{i}")
        self.assertEqual(h.recent(5), range(7, 12))
        h.go(2)
        self.assertEqual(h.recent(5), range(0, 5))


class TestStartNode(unittest.TestCase):
    def test_selected_then_fixed_then_best_connected(self):
        g = _graph(CHAIN)
        self.assertEqual(start_node(g, ["d", "a"], "e"), "d")
        self.assertEqual(start_node(g, [], "e"), "e")
        self.assertEqual(start_node(g), "a")  # a, b and the c group each have two neighbours; a is first


class TestEgo(unittest.TestCase):
    def test_focus_at_centre_neighbours_around_context_outside(self):
        g = _graph(CHAIN)
        display = build_ego_display(g, ViewOptions(focus="b", depth=1, fade=True, collapse=True))
        self.assertEqual(set(display.members), {"f", "a", "b", "c", "d"})  # e is two edges out: not drawn
        self.assertEqual(display.faded, {"f", "d"})
        self.assertEqual(display.positions["b"], (0.0, 0.0))
        r = {n: math.dist(p, (0, 0)) for n, p in display.positions.items()}
        self.assertAlmostEqual(r["a"], r["c"])
        self.assertGreater(min(r["f"], r["d"]), max(r["a"], r["c"]))
        points = list(display.positions.values())
        gaps = [math.dist(p, q) for i, p in enumerate(points) for q in points[i + 1 :]]
        self.assertGreaterEqual(min(gaps), 1 - 1e-9)

    def test_without_fade_only_the_focus_and_kept_nodes(self):
        g = _graph(CHAIN)
        display = build_ego_display(g, ViewOptions(focus="b", depth=1), keep={"e"})
        self.assertEqual(set(display.members), {"a", "b", "c", "c_seg", "e"})
        self.assertEqual(display.faded, frozenset())
        # Group members side by side, one spacing apart
        self.assertAlmostEqual(math.dist(display.positions["c"], display.positions["c_seg"]), 1.0)

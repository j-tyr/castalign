import unittest

import castalign as ca
from castalign import Graph, Identity
from castalign.graph_layout import layout
from castalign.graph_views import ViewOptions, build_display
from castalign.graph_views.focus import nodes_within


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


class TestFocus(unittest.TestCase):
    def test_identity_edges_dont_count(self):
        g = _graph(CHAIN)
        self.assertEqual(nodes_within(g, "b", 1), {"a", "b", "c", "c_seg"})
        self.assertEqual(nodes_within(g, "c", 1), {"b", "c", "c_seg", "d"})
        self.assertEqual(nodes_within(g, "c", None), set(g.nodes))

    def test_hides_others_but_keeps_the_pair(self):
        g = _graph(CHAIN)
        options = ViewOptions(focus="c", depth=1)
        display = build_display(g, layout(g), options, keep={"f"})
        self.assertEqual(set(display.members), {"b", "c", "c_seg", "d", "f"})
        self.assertEqual({(a, b) for _, _, a, b in display.edges}, {("b", "c"), ("c", "c_seg"), ("c_seg", "d")})

    def test_fade_draws_everything(self):
        g = _graph(CHAIN)
        display = build_display(g, layout(g), ViewOptions(focus="e", depth=1, fade=True))
        self.assertEqual(set(display.members), set(g.nodes))
        self.assertEqual(display.faded, {"a", "b", "c", "c_seg", "f"})
        self.assertEqual(len(display.edges), 6)


class TestCollapse(unittest.TestCase):
    def test_group_drawn_as_one_node_at_its_centre(self):
        g = _graph(CHAIN)
        positions = layout(g).positions
        display = build_display(g, layout(g), ViewOptions(collapse=True))
        self.assertEqual(display.members["c"], ("c", "c_seg"))
        self.assertNotIn("c_seg", display.members)
        expected = tuple((p + q) / 2 for p, q in zip(positions["c"], positions["c_seg"]))
        self.assertEqual(display.positions["c"], expected)
        self.assertEqual(display.positions["a"], positions["a"])  # Other nodes don't move
        # The Identity edge is gone; d's edge (to c_seg) attaches to the group
        self.assertIn(("c", "d", "c_seg", "d"), display.edges)
        self.assertEqual(len(display.edges), 5)

    def test_group_shown_if_any_member_in_focus(self):
        g = _graph(CHAIN)
        display = build_display(g, layout(g), ViewOptions(focus="e", depth=1, collapse=True), keep={"c_seg"})
        self.assertEqual(set(display.members), {"c", "d", "e"})

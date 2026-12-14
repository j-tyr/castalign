import itertools
import math
import random
import unittest

import castalign as ca
from castalign import Graph, Identity
from castalign.graph_layout import edge_label, identity_groups, layout, transform_steps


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


def _random_tree(n, seed):
    rnd = random.Random(seed)
    names = [f"n{i}" for i in range(n)]
    return _graph([(names[i], names[rnd.randrange(i)]) for i in range(1, n)])


class TestLayout(unittest.TestCase):
    def test_identity_groups(self):
        g = _graph([("p0", "p0_seg", Identity()), ("p0", "z"), ("p1", "z"), ("p1_seg", "p1", Identity())])
        self.assertEqual(identity_groups(g), [("p0", "p0_seg"), ("z",), ("p1", "p1_seg")])

    def test_hub_is_centre_and_neighbours_share_a_ring(self):
        g = _graph([("hub", f"plane{i}") for i in range(7)] + [("plane0", "extra")])
        positions = layout(g).positions
        centre = positions["hub"]
        radii = {round(math.dist(centre, positions[f"plane{i}"]), 9) for i in range(7)}
        self.assertEqual(len(radii), 1)
        self.assertGreater(math.dist(centre, positions["extra"]), radii.pop())

    def test_root_is_most_central_not_most_connected(self):
        # "a" has the most neighbours, but "c" is nearer to everything (2 steps at most).
        g = _graph([("c", "a"), ("c", "b")] + [("a", f"a{i}") for i in range(4)] + [("b", f"b{i}") for i in range(3)])
        positions = layout(g).positions
        centre = positions["c"]
        self.assertAlmostEqual(math.dist(centre, positions["a"]), math.dist(centre, positions["b"]))
        for leaf in [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(3)]:
            self.assertGreater(math.dist(centre, positions[leaf]), math.dist(centre, positions["a"]))

    def test_inner_ring_not_sized_for_outer_leaves(self):
        # Two children with 20 leaves each: the children's ring needs only room for two nodes.
        g = _graph([("hub", "x"), ("hub", "y")] + [(p, f"{p}{i}") for p in "xy" for i in range(20)])
        positions = layout(g).positions
        self.assertLess(math.dist(positions["hub"], positions["x"]), 2.0)

    def test_identity_members_side_by_side(self):
        g = _graph([("hub", "p0"), ("p0", "p0_seg", Identity()), ("hub", "p1")])
        result = layout(g, node_spacing=2.0)
        (x0, y0), (x1, y1) = result.positions["p0"], result.positions["p0_seg"]
        self.assertAlmostEqual(y0, y1)
        self.assertAlmostEqual(x1 - x0, 2.0)
        self.assertEqual(result.groups, (("p0", "p0_seg"),))

    def test_nodes_never_too_close(self):
        for seed in range(4):
            g = _random_tree(40, seed)
            # Add Identity groups of different sizes and some unconnected nodes.
            for i, size in enumerate([2, 3]):
                anchor = g.nodes[i]
                for j in range(size - 1):
                    g.add_node(f"{anchor}_id{j}")
                    g.add_edge(anchor, f"{anchor}_id{j}", Identity())
            for j in range(5):
                g.add_node(f"lonely{j}")
            result = layout(g, node_spacing=1.5)
            self.assertEqual(set(result.positions), set(g.nodes))
            closest = min(math.dist(p, q) for p, q in itertools.combinations(result.positions.values(), 2))
            self.assertGreaterEqual(closest, 1.5 - 1e-9, f"seed {seed}")

    def test_independent_of_neighbour_order(self):
        """Deleting an edge and adding it back moves it in the neighbour dicts, but not in the drawing."""
        g = _random_tree(30, seed=9)
        before = layout(g)
        a = max(g.nodes, key=lambda n: len(g.edges[n]))
        b = next(iter(g.edges[a]))
        transform = g.edges[a][b]
        g.remove_edge(a, b)
        g.add_edge(a, b, transform)
        self.assertNotEqual(next(iter(g.edges[a])), b)  # The order did change
        self.assertEqual(layout(g), before)

    def test_empty_and_single_node(self):
        self.assertEqual(layout(Graph("empty")).positions, {})
        g = Graph("one")
        g.add_node("only")
        self.assertEqual(layout(g).positions, {"only": (0.0, 0.0)})


class TestEdgeLabel(unittest.TestCase):
    def test_single_step(self):
        t = ca.TranslateParametric(z=0.0, y=0.0, x=1.0)
        self.assertEqual(transform_steps(t), [t])
        self.assertEqual(edge_label(t), "Translate")
        self.assertEqual(edge_label(Identity()), "No transform")  # Identity.NAME

    def test_composed_steps_merged_and_shortened(self):
        translate, rescale = ca.TranslateParametric(x=1.0), ca.RescaleParametric(z=1.0, y=2.0, x=2.0)
        t = translate + ca.TranslateParametric(x=2.0) + rescale
        self.assertEqual(
            [type(s).__name__ for s in transform_steps(t)],
            ["TranslateParametric", "TranslateParametric", "RescaleParametric"],
        )
        self.assertEqual(edge_label(t), "Translate + Rescale")
        for step in [translate, rescale] * 2:
            t = t + step
        self.assertEqual(edge_label(t), "Translate + Rescale + 4 more")

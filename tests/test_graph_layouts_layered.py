import itertools
import math
import random
import unittest

import castalign as ca
from castalign import Graph, Identity
from castalign.graph_layouts import LayoutHints
from castalign.graph_layouts.layered import layout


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


class TestLayeredLayout(unittest.TestCase):
    def test_reference_on_top_and_layers_by_depth(self):
        # "b" is the most central node, but "atlas" sounds like the reference.
        g = _graph([("atlas", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "f")])
        y = {n: p[1] for n, p in layout(g, LayoutHints()).positions.items()}
        self.assertEqual(max(y, key=y.__getitem__), "atlas")
        self.assertGreater(y["atlas"], y["b"])
        self.assertGreater(y["b"], y["c"])
        self.assertEqual(y["c"], y["d"])
        self.assertEqual(y["e"], y["f"])
        self.assertLess(y["e"], y["c"])

    def test_root_follows_fixed(self):
        g = _graph([("a", "b"), ("b", "c"), ("c", "d")])
        positions = layout(g, LayoutHints(fixed="d")).positions
        self.assertEqual([n for n in g.nodes if positions[n][1] == max(p[1] for p in positions.values())], ["d"])
        self.assertLess(positions["a"][1], positions["b"][1])

    def test_identity_members_side_by_side(self):
        g = _graph([("p0_seg", "p0", Identity()), ("hub", "p0"), ("p0", "p1")])
        result = layout(g, LayoutHints(fixed="hub"), node_spacing=2.0)
        positions = result.positions
        self.assertEqual(positions["p0_seg"][1], positions["p0"][1])
        self.assertAlmostEqual(positions["p0"][0] - positions["p0_seg"][0], 2.0)
        self.assertEqual(result.groups, (("p0_seg", "p0"),))
        # The chain hub - p0 - p1 runs straight down through p0, not through the unit's middle.
        self.assertEqual(positions["hub"][0], positions["p0"][0])
        self.assertEqual(positions["p1"][0], positions["p0"][0])

    def test_nodes_never_too_close(self):
        for seed in range(4):
            g = _random_tree(40, seed)
            for i, size in enumerate([2, 3]):
                anchor = g.nodes[i]
                for j in range(size - 1):
                    g.add_node(f"{anchor}_id{j}")
                    g.add_edge(anchor, f"{anchor}_id{j}", Identity())
            for j in range(5):
                g.add_node(f"lonely{j}")
            result = layout(g, LayoutHints(), node_spacing=1.5)
            self.assertEqual(set(result.positions), set(g.nodes))
            closest = min(math.dist(p, q) for p, q in itertools.combinations(result.positions.values(), 2))
            self.assertGreaterEqual(closest, 1.5 - 1e-9, f"seed {seed}")

    def test_independent_of_neighbour_order(self):
        """Deleting an edge and adding it back moves it in the neighbour dicts, but not in the drawing."""
        g = _random_tree(30, seed=9)
        before = layout(g, LayoutHints())
        a = max(g.nodes, key=lambda n: len(g.edges[n]))
        b = next(iter(g.edges[a]))
        transform = g.edges[a][b]
        g.remove_edge(a, b)
        g.add_edge(a, b, transform)
        self.assertNotEqual(next(iter(g.edges[a])), b)  # The order did change
        self.assertEqual(layout(g, LayoutHints()), before)

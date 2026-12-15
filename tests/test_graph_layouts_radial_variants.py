import itertools
import math
import unittest

from castalign import Identity
from castalign.graph_layout import edges_once, layout
from castalign.graph_layouts import LayoutHints, balloon, force, radial_horizontal, radial_staggered

from .test_graph_layout import _graph, _random_tree


def _with_rows(g):
    """Add Identity rows of 2 and 3 members and an unconnected node to a graph."""
    for anchor, size in zip(g.nodes[1:5], [2, 3, 2, 3]):
        for j in range(size - 1):
            g.add_node(f"{anchor}_id{j}")
            g.add_edge(anchor, f"{anchor}_id{j}", Identity())
    g.add_node("lonely")
    return g


def _crowded_star():
    """Like large.db: a hub with 7 children, each with 3 or 4 rows of 2 or 3."""
    edges = []
    for i in range(7):
        edges.append(("hub", f"m{i}"))
        for j in range(3 + i % 2):
            edges.append((f"m{i}", f"m{i}_d{j}"))
            edges += [(f"m{i}_d{j}", f"m{i}_d{j}_c{k}", Identity()) for k in range(1 + (i + j) % 2)]
    return _graph(edges)


def _longest_edge(g, positions):
    lengths = [
        math.dist(positions[a], positions[b]) for a, b in edges_once(g) if not isinstance(g.edges[a][b], Identity)
    ]
    return max(lengths)


class TestRadialVariants(unittest.TestCase):
    def test_spacing_and_rows(self):
        for module in (radial_horizontal, radial_staggered, balloon, force):
            for seed in range(3):
                g = _with_rows(_random_tree(40, seed))
                positions = module.layout(g, LayoutHints()).positions
                self.assertEqual(set(positions), set(g.nodes))
                closest = min(math.dist(p, q) for p, q in itertools.combinations(positions.values(), 2))
                self.assertGreaterEqual(closest, 1.0 - 1e-9, f"{module.NAME}, seed {seed}")
                anchor = g.nodes[2]  # A row of three, one spacing apart in a straight line
                row = [positions[n] for n in (anchor, f"{anchor}_id0", f"{anchor}_id1")]
                gaps = sorted(math.dist(p, q) for p, q in itertools.combinations(row, 2))
                for gap, expected in zip(gaps, [1.0, 1.0, 2.0]):
                    self.assertAlmostEqual(gap, expected, msg=module.NAME)

    def test_horizontal_rows(self):
        g = _with_rows(_random_tree(20, seed=1))
        positions = radial_horizontal.layout(g, LayoutHints()).positions
        anchor = g.nodes[2]
        self.assertAlmostEqual(positions[anchor][1], positions[f"{anchor}_id1"][1])

    def test_staggered_balloon_and_force_shorten_crowded_edges(self):
        g = _crowded_star()
        plain = _longest_edge(g, layout(g).positions)
        for module in (radial_staggered, balloon, force):
            self.assertLess(_longest_edge(g, module.layout(g, LayoutHints()).positions), plain, module.NAME)

    def test_staggered_keeps_roomy_rings_plain(self):
        g = _graph([("hub", f"p{i}") for i in range(4)])
        self.assertEqual(radial_staggered.layout(g, LayoutHints()), layout(g))

    def test_staggered_levels_at_most_the_setting(self):
        g = _crowded_star()
        rows = [[n for n in g.nodes if n.startswith(f"m{i}_d{j}")] for i in range(7) for j in range(3 + i % 2)]
        for levels in (1, 2, 3):
            positions = radial_staggered.layout(g, LayoutHints(settings={"levels": levels})).positions
            hub = positions["hub"]
            radii = set()
            for row in rows:
                x, y = (sum(positions[n][k] for n in row) / len(row) for k in (0, 1))
                radii.add(round(math.dist(hub, (x, y)), 6))
            if levels == 1:
                self.assertEqual(positions, layout(g).positions)
            else:
                self.assertTrue(1 < len(radii) <= levels, f"{levels} levels: {len(radii)} radii")

    def test_force_is_deterministic(self):
        g = _with_rows(_random_tree(30, seed=5))
        self.assertEqual(force.layout(g, LayoutHints()), force.layout(g, LayoutHints()))

import itertools
import math
import random
import unittest

import castalign as ca
from castalign import Graph, Identity, graph_layout
from castalign.graph_layouts.stable import update


def _graph(edges, nodes=()):
    """Build a graph from (a, b) edges (each a shift) or (a, b, transform) edges, plus unconnected ``nodes``."""
    g = Graph("test")
    for n in [n for edge in edges for n in edge[:2]] + list(nodes):
        if n not in g.nodes:
            g.add_node(n)
    for i, edge in enumerate(edges):
        g.add_edge(edge[0], edge[1], edge[2] if len(edge) == 3 else ca.TranslateParametric(x=float(i + 1)))
    return g


def _edges(graph):
    return frozenset(frozenset(edge) for edge in graph_layout.edges_once(graph))


def _random_tree(names, seed):
    rnd = random.Random(seed)
    return [(names[i], names[rnd.randrange(i)]) for i in range(1, len(names))]


def _closest(positions):
    return min(math.dist(p, q) for p, q in itertools.combinations(positions.values(), 2))


class TestStableUpdate(unittest.TestCase):
    def test_empty_previous_lays_out_from_scratch(self):
        g = _graph(_random_tree([f"n{i}" for i in range(20)], seed=1))
        self.assertEqual(update(g, {}, frozenset()), graph_layout.layout(g))

    def test_deleting_an_edge_moves_nothing(self):
        g = _graph(_random_tree([f"n{i}" for i in range(30)], seed=2))
        before, edges = graph_layout.layout(g).positions, _edges(g)
        a = max(g.nodes, key=lambda n: len(g.edges[n]))
        g.remove_edge(a, next(iter(g.edges[a])))
        self.assertEqual(update(g, before, edges).positions, before)

    def test_joining_moves_only_the_smaller_part_and_undo_moves_nothing(self):
        g = _graph(_random_tree([f"a{i}" for i in range(20)], seed=3) + _random_tree([f"b{i}" for i in range(5)], 4))
        before, edges = graph_layout.layout(g).positions, _edges(g)
        g.add_edge("b2", "a7", ca.TranslateParametric(x=1.0))
        after = update(g, before, edges).positions
        self.assertEqual({f"a{i}": after[f"a{i}"] for i in range(20)}, {f"a{i}": before[f"a{i}"] for i in range(20)})
        shifts = {tuple(round(q - p, 9) for p, q in zip(before[f"b{i}"], after[f"b{i}"])) for i in range(5)}
        self.assertEqual(len(shifts), 1)  # Moved as a whole, without turning
        self.assertLess(math.dist(after["b2"], after["a7"]), 2)
        self.assertGreaterEqual(_closest(after), 1 - 1e-9)
        joined_edges = _edges(g)
        g.remove_edge("b2", "a7")
        self.assertEqual(update(g, after, joined_edges).positions, after)

    def test_new_node_in_a_free_spot(self):
        g = _graph(_random_tree([f"n{i}" for i in range(25)], seed=5))
        before, edges = graph_layout.layout(g).positions, _edges(g)
        g.add_node("new")
        g.add_edge("new", "n0", ca.TranslateParametric(x=1.0))
        after = update(g, before, edges).positions
        self.assertEqual({n: after[n] for n in before}, before)
        self.assertGreaterEqual(min(math.dist(after["new"], p) for p in before.values()), 1 - 1e-9)
        self.assertLess(math.dist(after["new"], after["n0"]), 2)

    def test_rotated_rows_stay_and_grow_along_their_direction(self):
        edges = _random_tree([f"n{i}" for i in range(12)], seed=6)
        edges += [(f"n{i}", f"n{i}_c{j}", Identity()) for i in range(1, 12) for j in (1, 2)]
        g = _graph(edges)
        before = graph_layout.layout(g)
        g.add_node("n3_c3")
        g.add_edge("n3", "n3_c3", Identity())
        after = update(g, before.positions, _edges(g) - {frozenset(("n3", "n3_c3"))})
        self.assertEqual({n: after.positions[n] for n in before.positions}, before.positions)
        self.assertIn(("n3", "n3_c1", "n3_c2", "n3_c3"), after.groups)
        row = [after.positions[n] for n in ("n3", "n3_c1", "n3_c2", "n3_c3")]
        (x0, y0), (x1, y1) = row[0], row[1]
        for x, y in row[2:]:  # The new member is on the row's line
            self.assertAlmostEqual((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0), 0, places=6)

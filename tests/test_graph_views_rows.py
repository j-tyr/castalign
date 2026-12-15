import unittest

import castalign as ca
from castalign import Graph, Identity
from castalign.graph_views import rows


def _graph(edges):
    """Build a graph from (a, b) Identity edges, or (a, b, transform) edges."""
    g = Graph("test")
    for edge in edges:
        for n in edge[:2]:
            if n not in g.nodes:
                g.add_node(n)
    for edge in edges:
        g.add_edge(edge[0], edge[1], edge[2] if len(edge) == 3 else Identity())
    return g


def _row(names):
    """Positions of a horizontal row, one spacing apart, in the order given."""
    return {n: (float(i), 0.0) for i, n in enumerate(names)}


class TestTidyRows(unittest.TestCase):
    def test_hub_of_three_moves_to_the_middle(self):
        # hub - a, hub - b, drawn hub, a, b: hub - b runs through a
        g = _graph([("hub", "a"), ("hub", "b")])
        before = _row(["hub", "a", "b"])
        self.assertEqual(rows.edges_through_nodes(g, before, 0.2), [("b", "hub", "a")])
        after = {n: (round(x, 9), round(y, 9)) for n, (x, y) in rows.tidy_rows(g, before).items()}
        self.assertEqual(after["hub"], (1.0, 0.0))
        self.assertEqual(sorted(after.values()), sorted(before.values()))  # Same places
        self.assertEqual(rows.edges_through_nodes(g, after, 0.2), [])

    def test_hub_of_four_lifts_the_member_passed_over(self):
        g = _graph([("hub", "a"), ("hub", "b"), ("hub", "c"), ("x", "a", ca.TranslateParametric(x=1.0))])
        positions = {**_row(["a", "b", "c", "hub"]), "x": (1.5, 3.0)}
        after = rows.tidy_rows(g, positions)
        self.assertEqual(rows.edges_through_nodes(g, after, 0.25), [])
        lifted = [n for n, (_, y) in after.items() if n != "x" and abs(y) > 1e-9]
        self.assertEqual(len(lifted), 1)
        self.assertLess(after[lifted[0]][1], 0)  # Away from x, where there's more room

    def test_tidy_rows_leave_alone(self):
        g = _graph([("a", "b"), ("b", "c")])
        for positions in (
            _row(["a", "b", "c"]),  # Already in order
            {"a": (0.0, 0.0), "b": (0.0, 0.0), "c": (0.0, 0.0)},  # Collapsed: one spot
            {"a": (0.0, 0.0), "b": (1.0, 1.0), "c": (1.0, 0.0)},  # Not a row
        ):
            self.assertEqual(rows.tidy_rows(g, positions), positions)


if __name__ == "__main__":
    unittest.main()

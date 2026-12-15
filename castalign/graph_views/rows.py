"""Rows: arrange each ``Identity`` group's row so that no edge in the group runs through another member.

Layouts draw an ``Identity`` group as a straight row of its members, in graph
order.  Groups are usually trees (e.g. a hub image with its channels), so an
edge from a member at one end of the row to one at the other end runs through
the members between, on top of their own edges, and can't be clicked.  This
runs after any layout: it reorders each row's members over the same places, so
that edges join neighbours (the hub in the middle), and where that can't be
done (a hub with three or more others) it lifts the members an edge would run
through a little off the row.  Rows that aren't straight, or whose members
share a spot (collapsed), are left alone.
"""

import itertools

import numpy as np

from ..graph import Graph
from ..graph_layout import Layout, identity_groups

#: How far a member is lifted off its row so that an edge passes clear of it, in node spacings.
LIFT = 0.3
#: Rows of more members than this keep their order (trying every order would take too long).
MAX_REORDER = 7


def tidy_layout(graph: Graph, layout: Layout, spacing: float = 1.0) -> Layout:
    """``layout`` with its rows tidied by :func:`tidy_rows`."""
    return Layout(tidy_rows(graph, layout.positions, spacing), layout.groups)


def tidy_rows(
    graph: Graph, positions: dict[str, tuple[float, float]], spacing: float = 1.0
) -> dict[str, tuple[float, float]]:
    """Rearrange the members of each straight ``Identity`` row so that edges within a group join neighbours.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph.
    positions : dict[str, tuple[float, float]]
        Node positions; may leave out whole groups.
    spacing : float, optional
        Distance between neighbours in a row.

    Returns
    -------
    dict[str, tuple[float, float]]
        New positions, for the same nodes.  Members only swap places, except
        those lifted :data:`LIFT` spacings off their row.
    """
    result = {n: np.asarray(p, dtype=float) for n, p in positions.items()}
    for members in identity_groups(graph):
        if len(members) < 2 or not all(m in result for m in members):
            continue
        points = np.array([result[m] for m in members])
        centre = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - centre)
        direction, normal = axes[0], axes[1]
        along, across = (points - centre) @ direction, (points - centre) @ normal
        slots = np.sort(along)
        if np.abs(across).max() > 1e-6 * spacing or np.diff(slots).min() < spacing / 2:
            continue  # Not a straight row, or collapsed
        inner = [
            (i, j) for i, j in itertools.combinations(range(len(members)), 2) if _joined(graph, members[i], members[j])
        ]
        now = list(np.argsort(np.argsort(along)))  # Each member's slot now
        order = _best_order(len(members), inner, now)
        for i, member in enumerate(members):
            result[member] = centre + slots[order[i]] * direction
        others = np.array([p for n, p in result.items() if n not in members]).reshape(-1, 2)
        for k in sorted({k for i, j in inner for k in range(len(members)) if _between(order, i, j, k)}):
            sides = [result[members[k]] + sign * LIFT * spacing * normal for sign in (1, -1)]
            room = [np.linalg.norm(others - s, axis=1).min() if len(others) else np.inf for s in sides]
            result[members[k]] = sides[int(room[1] > room[0])]  # The side with more room
    return {n: (float(x), float(y)) for n, (x, y) in result.items()}


def _joined(graph: Graph, a: str, b: str) -> bool:
    return b in graph.edges.get(a, {}) or a in graph.edges.get(b, {})


def _between(order: list[int], i: int, j: int, k: int) -> bool:
    """Whether member ``k``'s slot is strictly between members ``i`` and ``j``'s."""
    return min(order[i], order[j]) < order[k] < max(order[i], order[j])


def _best_order(size: int, inner: list[tuple[int, int]], now: list[int]) -> list[int]:
    """Slot for each member: fewest members passed over by edges, then fewest moved, then the first found."""
    if size > MAX_REORDER:
        return now

    def cost(order: tuple[int, ...]) -> tuple[int, int]:
        passed = sum(abs(order[i] - order[j]) - 1 for i, j in inner)
        return passed, sum(a != b for a, b in zip(order, now))

    return list(min((cost(order), order) for order in itertools.permutations(range(size)))[1])  # Ties: the first


def edges_through_nodes(
    graph: Graph, positions: dict[str, tuple[float, float]], clearance: float
) -> list[tuple[str, str, str]]:
    """Edges that pass within ``clearance`` of a node other than their ends, as ``(a, b, node)``.

    Only the nodes in ``positions`` count.  For checks: such an edge is hidden by the node.
    """
    names = list(positions)
    points = np.array([positions[n] for n in names]).reshape(-1, 2)
    found = []
    for a, b in {tuple(sorted((a, b))) for a, nb in graph.edges.items() for b in nb}:
        if a not in positions or b not in positions:
            continue
        start, end = np.asarray(positions[a]), np.asarray(positions[b])
        line = end - start
        t = np.clip((points - start) @ line / (line @ line), 0, 1)
        gaps = np.linalg.norm(points - (start + t[:, None] * line), axis=1)
        found += [(a, b, n) for n, gap in zip(names, gaps) if gap < clearance and n not in (a, b)]
    return sorted(found)

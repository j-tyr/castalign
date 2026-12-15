"""Update a drawing of a graph after an edit, keeping nodes where they were.

Used by the graph window's "Keep nodes in place while editing" option; not a
layout of its own.  It starts from the positions of any layout.  Nodes that
were drawn before stay exactly where they were, except that when a new edge
joins two parts that were drawn apart, the smaller part moves, as a whole and
without turning, next to the node it was joined to.  Deleting an edge moves
nothing.  New nodes go in the nearest free spot next to a neighbour, and new
members of an ``Identity`` group extend its row.
"""

import math

import networkx as nx
import numpy as np

from .. import graph_layout
from ..base import Identity
from ..graph import Graph


def update(
    graph: Graph,
    previous: dict[str, tuple[float, float]],
    previous_edges: frozenset[frozenset[str]],
    node_spacing: float = 1.0,
) -> graph_layout.Layout:
    """Update a drawing after the graph changed, keeping nodes where they were.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph as it is now.
    previous : dict[str, tuple[float, float]]
        Node positions in the previous drawing.  If empty, the graph is laid
        out from scratch with :func:`castalign.graph_layout.layout`.
    previous_edges : frozenset[frozenset[str]]
        The graph's edges when ``previous`` was drawn, each as the set of its
        two nodes.
    node_spacing : float, optional
        Minimum distance between node centres for nodes that are placed or moved.

    Returns
    -------
    castalign.graph_layout.Layout
        Node positions and ``Identity`` groups.
    """
    if not previous:
        return graph_layout.layout(graph, node_spacing)
    order = {node: i for i, node in enumerate(graph.nodes)}
    positions = {node: np.array(previous[node], dtype=float) for node in graph.nodes if node in previous}
    drawn = nx.Graph()  # Which nodes are drawn together
    drawn.add_nodes_from(positions)
    drawn.add_edges_from(tuple(edge) for edge in previous_edges if len(edge) == 2 and edge <= positions.keys())
    groups = graph_layout.identity_groups(graph)
    group_of = {node: members for members in groups for node in members}

    for a, b in graph_layout.edges_once(graph):
        if frozenset((a, b)) in previous_edges or a not in positions or b not in positions:
            continue
        sides = [sorted(nx.node_connected_component(drawn, end), key=order.__getitem__) for end in (a, b)]
        drawn.add_edge(a, b)
        if sides[0] == sides[1]:
            continue
        moving = min((0, 1), key=lambda i: (len(sides[i]), -order[sides[i][0]]))
        end, other_end = (a, b)[moving], (a, b)[1 - moving]
        away = positions[other_end] - np.mean([positions[n] for n in sides[1 - moving]], axis=0)
        if isinstance(graph.edges[a][b], Identity):  # Prefer to extend other_end's row
            row = tuple(n for n in group_of[other_end] if n in sides[1 - moving])
            direction = _row_direction(row, positions, order)
            centre = np.mean([positions[n] for n in row], axis=0)
            away = direction if (positions[other_end] - centre) @ direction >= 0 else -direction
        shape = np.array([positions[n] for n in sides[moving]]) - positions[end]
        moved = set(sides[moving])
        obstacles = np.array([p for n, p in positions.items() if n not in moved])
        shift = _free_spot(positions[other_end], away, shape, obstacles, node_spacing) - positions[end]
        for node in sides[moving]:
            positions[node] = positions[node] + shift

    pending = [members for members in groups if any(node not in positions for node in members)]
    while pending:
        if not any(_place_group(graph, members, positions, order, node_spacing) for members in pending):
            _place_group(graph, pending[0], positions, order, node_spacing, alone=True)
        pending = [members for members in pending if any(node not in positions for node in members)]

    return graph_layout.Layout(
        {node: (float(x), float(y)) for node, (x, y) in positions.items()},
        tuple(members for members in groups if len(members) > 1),
    )


def _row_direction(members: tuple[str, ...], positions: dict[str, np.ndarray], order: dict[str, int]) -> np.ndarray:
    """Unit vector along the row of the placed ``members`` (from first to last), else horizontal."""
    placed = sorted((n for n in members if n in positions), key=order.__getitem__)
    if len(placed) > 1:
        direction = positions[placed[-1]] - positions[placed[0]]
        if np.linalg.norm(direction) > 1e-9:
            return direction / np.linalg.norm(direction)
    return np.array([1.0, 0.0])


def _place_group(
    graph: Graph,
    members: tuple[str, ...],
    positions: dict[str, np.ndarray],
    order: dict[str, int],
    node_spacing: float,
    alone: bool = False,
) -> bool:
    """Place the unplaced ``members`` of an ``Identity`` group, if it has a placed member or neighbour.

    Placed members stay, and the others extend their row.  A group with no
    placed members goes, as a horizontal row, next to its first placed
    neighbour, or below everything if ``alone``.  Returns whether anything
    was placed.
    """
    placed = [n for n in members if n in positions]
    new = [n for n in members if n not in positions]
    if placed:
        direction = _row_direction(members, positions, order)
        ends = sorted(placed, key=lambda n: (float(positions[n] @ direction), order[n]))
        shape = np.outer(np.arange(len(new)), direction) * node_spacing
        around, away = positions[ends[-1]] + node_spacing * direction, direction
        first = [around, positions[ends[0]] - len(new) * node_spacing * direction]  # Either end of the row
    else:
        neighbours = sorted((n for m in members for n in graph.edges[m] if n in positions), key=order.__getitem__)
        if neighbours:
            around = positions[neighbours[0]]
            linked = [positions[n] for n in graph.edges[neighbours[0]] if n in positions]
            away = around - np.mean(linked, axis=0) if linked else np.zeros(2)
        elif alone:
            points = np.array(list(positions.values())) if positions else np.zeros((1, 2))
            around, away = np.array([points[:, 0].min(), points[:, 1].min() - node_spacing]), np.zeros(2)
        else:
            return False
        shape = np.column_stack([(np.arange(len(new)) - (len(new) - 1) / 2) * node_spacing, np.zeros(len(new))])
        first = []
    obstacles = np.array(list(positions.values())) if positions else np.zeros((0, 2))
    spot = _free_spot(around, away, shape, obstacles, node_spacing, first)
    for node, offset in zip(new, shape):
        positions[node] = spot + offset
    return True


def _free_spot(
    around: np.ndarray,
    direction: np.ndarray,
    shape: np.ndarray,
    obstacles: np.ndarray,
    node_spacing: float,
    first: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Nearest point to ``around`` where ``shape`` fits at least ``node_spacing`` from ``obstacles``.

    The points in ``first`` are tried first.  Then candidates are on rings
    around ``around``, from one spacing out, each ring tried from ``direction``
    outwards (downwards if ``direction`` is zero).  ``shape`` holds points
    relative to the returned point.
    """
    for spot in first or []:
        if _fits(spot + shape, obstacles, node_spacing):
            return spot
    angle0 = math.atan2(direction[1], direction[0]) if np.any(direction) else -math.pi / 2
    for k in range(400):
        radius = node_spacing * (1 + k / 4)
        for i in sorted(range(24), key=lambda i: (min(i, 24 - i), i)):  # 0, +1, -1, +2, ... steps
            angle = angle0 + 2 * math.pi * i / 24
            spot = around + radius * np.array([math.cos(angle), math.sin(angle)])
            if _fits(spot + shape, obstacles, node_spacing):
                return spot
    return around + np.array([0.0, -101 * node_spacing])  # Not reached for graphs of a few hundred nodes


def _fits(points: np.ndarray, obstacles: np.ndarray, node_spacing: float) -> bool:
    """Whether every point is at least ``node_spacing`` from every obstacle."""
    return len(obstacles) == 0 or bool(
        np.linalg.norm(points[:, None] - obstacles[None], axis=2).min() >= node_spacing - 1e-9
    )

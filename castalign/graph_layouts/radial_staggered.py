"""Radial tree with crowded rings staggered: a ring's units alternate between levels.

As :func:`castalign.graph_layout.layout`, except in how far out each ring
goes.  There, a ring's units all share one radius, so a ring with many units
is pushed out by its most crowded part and every edge to it is long.  Here,
going round a ring in order, units take turns at up to ``levels`` levels, each
one step further out, which leaves the inner ones more room, so the ring can
come in.  Each ring uses the number of levels and the step (up to 4 node
spacings) that give the smallest mean distance from the centre, but more
levels only when that saves at least ``MIN_SAVING``; a ring with room to spare
stays a plain ring.  The rings then no longer line units up by distance from
the root, which may suit graphs where that distance means little.
"""

import math

import networkx as nx
import numpy as np

from ..graph import Graph
from ..graph_layout import Layout, _arrange, _root, _row, _subtree_angles, _too_close, _units
from . import LayoutHints, Setting

NAME = "Radial tree (staggered rings)"

SETTINGS = (
    Setting(
        "levels",
        "Ring levels, at most",
        minimum=1,
        maximum=4,
        default=3,
        tooltip="How many levels a crowded ring may be split into. 1: plain rings. "
        "A ring is only split where that brings it closer in.",
    ),
)

#: Steps between levels tried, in node spacings.
STEPS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

#: Least decrease in a ring's mean radius, in node spacings, for which it gets another level.
MIN_SAVING = 0.5


def layout(graph: Graph, hints: LayoutHints, node_spacing: float = 1.0) -> Layout:
    """Radial tree per connected group, with crowded rings staggered."""
    levels = int(hints.settings.get("levels", SETTINGS[0].default))
    groups, units = _units(graph)
    placed = []
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
        else:
            root = _root(units, component)
            placed.append(_staggered_positions(nx.bfs_tree(units, root), root, groups, node_spacing, levels))
    return _arrange(graph, groups, placed, singletons, node_spacing)


def _staggered_positions(
    tree: nx.DiGraph, root: int, groups: list[tuple[str, ...]], node_spacing: float, levels: int
) -> dict[str, tuple[float, float]]:
    """Place a rooted tree on rings around the origin, each ring's units taking turns at up to ``levels`` levels.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{node: (x, y)}`` relative to the root's centre.
    """
    angles, rings = _subtree_angles(tree, root, groups)
    points_of = {root: _row(len(groups[root]), np.zeros(2), np.array([1.0, 0.0]), node_spacing)}
    placed = points_of[root]
    radius = 0.0  # Outermost radius so far
    for depth in range(1, len(rings)):
        ring = sorted(rings[depth], key=angles.__getitem__)  # In order round the ring
        directions = np.array([(math.cos(angles[u]), math.sin(angles[u])) for u in ring])
        tangents = np.column_stack([-directions[:, 1], directions[:, 0]])

        def place(level: np.ndarray, step: float) -> tuple[float, float, list[np.ndarray]]:
            """Smallest ring with units at ``level`` steps out: (mean radius, outermost radius, rows)."""
            extra = level * step * node_spacing
            r = radius + node_spacing
            while True:
                rows = [
                    _row(len(groups[u]), d * (r + e), t, node_spacing)
                    for u, d, t, e in zip(ring, directions, tangents, extra)
                ]
                if not _too_close(np.vstack(rows), placed, node_spacing):
                    return r + float(extra.mean()), r + float(extra.max()), rows
                r += node_spacing / 20

        best = place(np.zeros(len(ring)), 0.0)
        for k in range(2, min(levels, len(ring) - 1) + 1):  # Fewer levels unless more save enough
            level = np.arange(len(ring)) % k
            options = [place(level, step) for step in STEPS]
            option = min(options, key=lambda o: o[0])
            if option[0] <= best[0] - MIN_SAVING * node_spacing:
                best = option
        _, radius, rows = best
        points_of.update(zip(ring, rows))
        placed = np.vstack([placed, *rows])
    return {
        node: (float(x), float(y)) for unit, points in points_of.items() for node, (x, y) in zip(groups[unit], points)
    }

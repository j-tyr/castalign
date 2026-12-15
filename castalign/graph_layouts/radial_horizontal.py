"""Radial tree as first written: horizontal rows, angles by leaves.

The layout :func:`castalign.graph_layout.layout` replaced (2026-12-15), kept to
compare.  Two differences: each ``Identity`` row is horizontal wherever it is,
so an edge arriving from the left or right runs along the row, through its
members; and each subtree's angle is in proportion to its number of leaves,
not the room its rows need, so a ring of wide rows is pushed out by its most
crowded part (long spokes on large.db).
"""

import math

import networkx as nx
import numpy as np

from ..graph import Graph
from ..graph_layout import Layout, _arrange, _root, _row, _too_close, _units
from . import LayoutHints

NAME = "Radial tree (original: horizontal rows)"


def layout(graph: Graph, hints: LayoutHints, node_spacing: float = 1.0) -> Layout:
    """Radial tree per connected group, rows horizontal, angles by leaves."""
    groups, units = _units(graph)
    placed = []
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
        else:
            root = _root(units, component)
            placed.append(_radial_positions(nx.bfs_tree(units, root), root, groups, node_spacing))
    return _arrange(graph, groups, placed, singletons, node_spacing)


def _radial_positions(
    tree: nx.DiGraph, root: int, groups: list[tuple[str, ...]], node_spacing: float
) -> dict[str, tuple[float, float]]:
    """Rings around the root as in :mod:`castalign.graph_layout`, but angles by leaves and rows horizontal."""
    leaves: dict[int, int] = {}
    for node in reversed(list(nx.bfs_tree(tree, root))):  # Children before parents
        children = list(tree.successors(node))
        leaves[node] = sum(leaves[c] for c in children) if children else 1
    angles: dict[int, float] = {}
    rings: dict[int, list[int]] = {}
    stack = [(root, 0, math.pi / 2, 2 * math.pi)]  # (unit, depth, start angle, angle)
    while stack:
        node, depth, start, angle = stack.pop()
        angles[node] = start + angle / 2
        rings.setdefault(depth, []).append(node)
        for child in tree.successors(node):
            child_angle = angle * leaves[child] / leaves[node]
            stack.append((child, depth + 1, start, child_angle))
            start += child_angle

    across = np.array([1.0, 0.0])
    points_of = {root: _row(len(groups[root]), np.zeros(2), across, node_spacing)}
    placed = points_of[root]
    radius = 0.0
    for depth in range(1, len(rings)):
        ring = rings[depth]
        directions = [np.array([math.cos(angles[u]), math.sin(angles[u])]) for u in ring]
        r = radius + node_spacing
        while True:
            rows = [_row(len(groups[u]), d * r, across, node_spacing) for u, d in zip(ring, directions)]
            if not _too_close(np.vstack(rows), placed, node_spacing):
                break
            r += node_spacing / 20
        points_of.update(zip(ring, rows))
        placed = np.vstack([placed, *rows])
        radius = r
    return {
        node: (float(x), float(y)) for unit, points in points_of.items() for node, (x, y) in zip(groups[unit], points)
    }

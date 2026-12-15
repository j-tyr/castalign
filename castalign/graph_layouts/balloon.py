"""Balloon tree: each subtree laid out around its own parent, not on shared rings.

Built from the leaves up.  A unit's children (each with its own subtree
already laid out, a "balloon") sit on a circle around it, in a fan facing away
from its parent, as close in as they fit; the root's children go all the way
round.  So an edge is only as long as its own subtree needs, rather than set by
the most crowded part of a ring shared with unrelated units, and units at the
same distance from the root aren't lined up.  Rows lie across the edge from
their parent, as in :func:`castalign.graph_layout.layout`.
"""

import math

import networkx as nx
import numpy as np

from ..graph import Graph
from ..graph_layout import Layout, _arrange, _root, _row, _units
from . import LayoutHints

NAME = "Balloon tree"

#: Widest fan of children around a unit other than the root, in radians.
MAX_FAN = math.pi


def layout(graph: Graph, hints: LayoutHints, node_spacing: float = 1.0) -> Layout:
    """Balloon tree per connected group."""
    groups, units = _units(graph)
    placed = []
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
        else:
            root = _root(units, component)
            local = _balloon(nx.bfs_tree(units, root), root, groups, node_spacing, is_root=True)
            placed.append(
                {
                    node: (float(x), float(y))
                    for unit, points in local.items()
                    for node, (x, y) in zip(groups[unit], points)
                }
            )
    return _arrange(graph, groups, placed, singletons, node_spacing)


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def _balloon(
    tree: nx.DiGraph, unit: int, groups: list[tuple[str, ...]], node_spacing: float, is_root: bool = False
) -> dict[int, np.ndarray]:
    """Lay out ``unit``'s subtree around it, facing +x (away from its parent).

    The unit's row is centred on the origin, along y (across the edge from its
    parent; horizontal for the root).  Each child's balloon is turned to face
    away from the unit and placed on a circle around it, the children sharing
    the fan in proportion to their balloons' sizes (the angle each would need
    if it were round, up to ``MAX_FAN`` in all).  The circle is the smallest
    (in steps of ``node_spacing / 10``) at which every node is at least
    ``node_spacing`` from every other.

    Returns
    -------
    dict[int, numpy.ndarray]
        ``{unit: member positions}`` for the subtree.
    """
    own = _row(len(groups[unit]), np.zeros(2), np.array([1.0, 0.0] if is_root else [0.0, 1.0]), node_spacing)
    children = list(tree.successors(unit))
    if not children:
        return {unit: own}
    balloons = [_balloon(tree, c, groups, node_spacing) for c in children]
    sizes = [max(float(np.linalg.norm(p, axis=1).max()) for p in b.values()) + node_spacing / 2 for b in balloons]
    r = node_spacing
    while True:
        # Angle each balloon would need at this radius if it were round; they share the fan in proportion.
        needs = [2 * math.asin(min(1.0, size / r)) for size in sizes]
        fan = 2 * math.pi if is_root else min(sum(needs), MAX_FAN)
        start = math.pi / 2 if is_root else -fan / 2  # Others centred on +x
        result = {unit: own}
        for balloon, need in zip(balloons, needs):
            share = fan * need / sum(needs)
            angle = start + share / 2
            centre = r * np.array([math.cos(angle), math.sin(angle)])
            result.update({u: centre + _rotate(p, angle) for u, p in balloon.items()})
            start += share
        points = np.vstack(list(result.values()))
        gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        if gaps.min() >= node_spacing - 1e-9:
            return result
        r += node_spacing / 10

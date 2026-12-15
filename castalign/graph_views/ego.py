"""Ego layout: lay out the nodes in focus on their own, in rings around the focus node.

The rest of the graph is left out, except the nodes one edge outside the
focus (drawn faded, in an outer ring, when fading) and the nodes to keep
(e.g. the chosen pair and its route).
"""

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from ..base import Identity
from ..graph import Graph
from ..graph_layout import Layout, identity_groups
from . import Display, ViewOptions, build_display, focus, rows

#: Widest angle (radians) over which a node's children spread, except the centre node's.
MAX_SPREAD = 2 * math.pi / 3


def build_ego_display(
    graph: Graph, options: ViewOptions, keep: set[str] | frozenset[str] = frozenset(), spacing: float = 1.0
) -> Display:
    """Work out what to draw, with the focus laid out on its own.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph.
    options : ViewOptions
        What to show; ``options.focus`` must be a node of ``graph``.  With
        ``fade``, the nodes one edge outside the focus are drawn faded; other
        nodes are never drawn.
    keep : set of str
        Nodes to show even outside the focus, e.g. the chosen pair and the
        route between them.
    spacing : float, optional
        Smallest distance between drawn nodes.

    Returns
    -------
    Display
        The nodes and edges to draw, as from :func:`castalign.graph_views.build_display`.
    """
    centre = options.focus
    if centre is None or centre not in graph.nodes:
        raise KeyError(f"Node '{centre}' does not exist.")
    groups = identity_groups(graph)
    group_of = {node: i for i, members in enumerate(groups) for node in members}

    def whole(nodes: Iterable[str]) -> set[str]:
        return {m for n in nodes for m in groups[group_of[n]]}

    inner = focus.nodes_within(graph, centre, options.depth)
    outer = whole(keep & set(graph.nodes)) - inner
    if options.fade:
        outer |= whole({b for a in inner for b in graph.edges.get(a, {})}) - inner
    positions = ring_positions(graph, centre, inner, outer, options.collapse, spacing)
    if not options.collapse:
        positions = rows.tidy_rows(graph, positions, spacing)
    layout = Layout({n: positions.get(n, (0.0, 0.0)) for n in graph.nodes}, ())
    display = build_display(graph, layout, replace(options, fade=True), keep)
    members = {d: ms for d, ms in display.members.items() if ms[0] in positions}  # Groups are whole
    return replace(
        display,
        members=members,
        positions={d: p for d, p in display.positions.items() if d in members},
        edges=[e for e in display.edges if e[0] in members and e[1] in members],
        faded=display.faded & frozenset(members),
    )


def ring_positions(
    graph: Graph, centre: str, inner: set[str], outer: set[str], collapse: bool, spacing: float = 1.0
) -> dict[str, tuple[float, float]]:
    """Place ``inner`` on rings around ``centre`` by distance from it, and ``outer`` on rings outside.

    Nodes joined by ``Identity`` edges are placed together: on the same spot
    if ``collapse``, otherwise side by side along their ring.  Each node is
    placed in the direction of the node it is reached from, as in a radial
    tree (a node's children within :data:`MAX_SPREAD` of it), and each ring is made just large enough to keep nodes ``spacing``
    apart.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph.
    centre : str
        Node at the centre (with its ``Identity`` group).
    inner, outer : set of str
        Nodes to place, as whole ``Identity`` groups.
    collapse : bool
        Place each ``Identity`` group on one spot.
    spacing : float, optional
        Smallest distance between placed nodes (or groups, if ``collapse``).

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{node: (x, y)}``, with ``centre`` at the origin.
    """
    groups = identity_groups(graph)
    group_of = {node: i for i, members in enumerate(groups) for node in members}
    inner_units = {group_of[n] for n in inner}
    outer_units = {group_of[n] for n in outer} - inner_units
    order = {node: i for i, node in enumerate(graph.nodes)}

    def neighbours(unit: int) -> list[int]:
        found = {
            group_of[b] for a in groups[unit] for b, t in graph.edges.get(a, {}).items() if not isinstance(t, Identity)
        }
        return sorted(found - {unit}, key=lambda u: order[groups[u][0]])

    # Tree of units: breadth-first through the inner units, then on into the outer ones.  Outer
    # units not reached that way hang from the root.
    root = group_of[centre]
    parent: dict[int, int | None] = {root: None}
    depth = {root: 0}

    def search(queue: deque[int], allowed: set[int]) -> None:
        while queue:
            unit = queue.popleft()
            for other in neighbours(unit):
                if other in allowed and other not in parent:
                    parent[other] = unit
                    depth[other] = depth[unit] + 1
                    queue.append(other)

    search(deque([root]), inner_units)
    search(deque(sorted(set(parent), key=depth.__getitem__)), outer_units)
    for unit in sorted(outer_units - set(parent)):
        if unit not in parent:
            parent[unit], depth[unit] = root, 1
            search(deque([unit]), outer_units)
    # Inner units on rings by depth; outer units from the ring after, a chain of them going outwards
    ring_of = {u: depth[u] for u in parent if u in inner_units}
    inner_depth = max(ring_of.values())
    for unit in sorted(parent, key=depth.__getitem__):
        up = parent[unit]
        if unit not in ring_of:
            ring_of[unit] = (ring_of[up] if up is not None and up not in inner_units else inner_depth) + 1
    children: dict[int, list[int]] = {u: [] for u in parent}
    for unit, up in parent.items():
        if up is not None:
            children[up].append(unit)

    def width(unit: int) -> int:
        return 1 if collapse else len(groups[unit])

    weight: dict[int, float] = {}  # Room each subtree needs around the circle
    for unit in sorted(parent, key=depth.__getitem__, reverse=True):
        weight[unit] = max(float(width(unit)), sum(weight[c] for c in children[unit]))
    angles: dict[int, float] = {}
    stack = [(root, -math.pi / 2, 2 * math.pi)]  # (unit, sector start, sector width)
    while stack:
        unit, start, sector = stack.pop()
        angles[unit] = start + sector / 2
        if unit != root and sector > MAX_SPREAD:  # Keep children near their parent, off the far side
            start, sector = angles[unit] - MAX_SPREAD / 2, MAX_SPREAD
        for child in children[unit]:
            child_sector = sector * weight[child] / sum(weight[c] for c in children[unit])
            stack.append((child, start, child_sector))
            start += child_sector

    def members(unit: int, middle: np.ndarray, direction: np.ndarray) -> np.ndarray:
        k = len(groups[unit])
        offsets = np.zeros(k) if collapse else (np.arange(k) - (k - 1) / 2) * spacing
        return middle + np.outer(offsets, direction)

    points = {root: members(root, np.zeros(2), np.array([1.0, 0.0]))}
    placed = points[root]
    radius = 0.0
    for ring in range(1, max(ring_of.values()) + 1):
        units = [u for u in parent if ring_of[u] == ring]
        if not units:
            continue
        directions = np.array([(math.cos(angles[u]), math.sin(angles[u])) for u in units])
        tangents = np.column_stack([-directions[:, 1], directions[:, 0]])
        r = radius + spacing
        while True:  # Grow the ring until its nodes clear each other and those inside it
            ring_points = [members(u, d * r, t) for u, d, t in zip(units, directions, tangents)]
            new = np.vstack(ring_points)
            new_unit = np.repeat(np.arange(len(units)), [len(p) for p in ring_points])
            gaps = np.linalg.norm(new[:, None, :] - np.vstack([placed, new])[None, :, :], axis=2)
            if collapse:  # A collapsed group is one spot
                gaps[:, len(placed) :][new_unit[:, None] == new_unit[None, :]] = np.inf
            gaps[np.arange(len(new)), len(placed) + np.arange(len(new))] = np.inf
            if gaps.min() >= spacing - 1e-9 or r > radius + 100 * spacing:  # Never spin
                break
            r += spacing / 20
        points.update(zip(units, ring_points))
        placed = np.vstack([placed, new])
        radius = r
    return {n: (float(x), float(y)) for unit, ps in points.items() for n, (x, y) in zip(groups[unit], ps)}

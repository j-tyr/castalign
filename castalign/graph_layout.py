"""Layout for drawing a castalign graph in the interactive graph window.

Works out where the window's view draws each node: a radial tree per connected
component, with ``Identity``-linked nodes side by side.  It has no Qt imports,
so it can be tested without a display.  The result depends only on the nodes
and edges, not on the order of each node's neighbours.
"""

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .base import Identity, Transform
from .graph import Graph


def identity_groups(graph: Graph) -> list[tuple[str, ...]]:
    """Group nodes joined by ``Identity`` edges (nodes in the same coordinate space).

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to inspect.

    Returns
    -------
    list[tuple[str, ...]]
        One tuple per group, including single-node groups.  Members follow
        ``graph.nodes`` order, and groups are ordered by their first member.
    """
    linked = nx.Graph()
    linked.add_nodes_from(graph.nodes)
    for frm, neighbours in graph.edges.items():
        for to, tform in neighbours.items():
            if isinstance(tform, Identity):
                linked.add_edge(frm, to)
    position = {node: i for i, node in enumerate(graph.nodes)}
    groups = [tuple(sorted(c, key=position.__getitem__)) for c in nx.connected_components(linked)]
    return sorted(groups, key=lambda g: position[g[0]])


def edges_once(graph: Graph) -> list[tuple[str, str]]:
    """List each edge once, as ``(frm, to)``, ordered by ``graph.nodes``.

    ``graph.edges`` holds each edge in both directions; this gives one of them.
    The result doesn't depend on the order of each node's neighbours.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to inspect.

    Returns
    -------
    list[tuple[str, str]]
        One ``(frm, to)`` per edge.
    """
    position = {node: i for i, node in enumerate(graph.nodes)}
    seen = set()
    result = []
    for frm in graph.nodes:
        for to in sorted(graph.edges.get(frm, {}), key=position.__getitem__):
            key = frozenset((frm, to))
            if key not in seen:
                seen.add(key)
                result.append((frm, to))
    return result


@dataclass(frozen=True)
class Layout:
    """Positions for drawing a graph.

    Attributes
    ----------
    positions : dict[str, tuple[float, float]]
        Centre of each node.  Any two nodes are at least ``node_spacing``
        apart (see :func:`layout`).
    groups : tuple[tuple[str, ...], ...]
        Nodes joined by ``Identity`` edges, with two or more members.
    """

    positions: dict[str, tuple[float, float]]
    groups: tuple[tuple[str, ...], ...]


def layout(graph: Graph, node_spacing: float = 1.0) -> Layout:
    """Lay out a graph as radial trees, one per connected component.

    Nodes joined by ``Identity`` edges are treated as one unit and placed side
    by side.  In each component, the most central unit (the one whose farthest
    unit is nearest; ties go to the unit with the most neighbours) is the root,
    at the centre.  The others are placed on rings by their distance from it,
    each subtree getting an angle in proportion to its number of leaves, and
    each ring as close to the centre as spacing allows.  Components
    are placed in a row, largest first, with unconnected nodes in rows below.
    The result is deterministic.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to lay out.
    node_spacing : float, optional
        Minimum distance between any two node centres.

    Returns
    -------
    Layout
        Node positions and ``Identity`` groups.
    """
    groups = identity_groups(graph)
    group_of = {node: i for i, members in enumerate(groups) for node in members}
    half_widths = [(len(members) - 1) * node_spacing / 2 for members in groups]

    units = nx.Graph()
    units.add_nodes_from(range(len(groups)))
    edges = [(a, b) for a, b in edges_once(graph) if not isinstance(graph.edges[a][b], Identity)]
    for a, b in edges:
        if group_of[a] != group_of[b]:
            units.add_edge(group_of[a], group_of[b])

    unit_positions: dict[int, tuple[float, float]] = {}
    placed = []  # Unit positions relative to the root, for components with more than one unit
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
            continue
        eccentricity = nx.eccentricity(units.subgraph(component))
        root = min(sorted(component), key=lambda u: (eccentricity[u], -units.degree(u)))  # Then earliest
        tree = nx.bfs_tree(units, root)
        placed.append(_radial_positions(tree, root, groups, node_spacing))

    # Components in a row, largest first (ties keep graph order), two spacings apart.
    placed.sort(key=lambda local: (-len(local), min(local)))
    x = 0.0
    for local in placed:
        left = min(ux - half_widths[u] for u, (ux, _) in local.items())
        right = max(ux + half_widths[u] for u, (ux, _) in local.items())
        for unit, (ux, uy) in local.items():
            unit_positions[unit] = (x - left + ux, uy)
        x += right - left + 2 * node_spacing
    # Unconnected units in rows below the lowest placed unit.
    column = 2 * max(half_widths, default=0.0) + node_spacing
    per_row = max(1, math.ceil(math.sqrt(len(singletons))))
    top = min(y for _, y in unit_positions.values()) - 2 * node_spacing if placed else 0.0
    for i, unit in enumerate(sorted(singletons)):
        row, col = divmod(i, per_row)
        unit_positions[unit] = (col * column, top - row * node_spacing)

    positions = {}
    for unit, members in enumerate(groups):
        ux, uy = unit_positions[unit]
        for i, node in enumerate(members):
            positions[node] = (ux + (i - (len(members) - 1) / 2) * node_spacing, uy)
    return Layout(positions, tuple(g for g in groups if len(g) > 1))


def _radial_positions(
    tree: nx.DiGraph, root: int, groups: list[tuple[str, ...]], node_spacing: float
) -> dict[int, tuple[float, float]]:
    """Place a rooted tree of units on rings around the origin.

    Each subtree gets an angle in proportion to its leaves, and each unit sits
    in the middle of its angle.  Each ring gets the smallest radius (in steps
    of ``node_spacing / 20``, and at least ``node_spacing`` beyond the previous
    ring) at which every node on it, with ``groups[unit]``'s members side by
    side, is at least ``node_spacing`` from every node placed so far.

    Returns
    -------
    dict[int, tuple[float, float]]
        ``{unit: (x, y)}`` relative to the root.
    """
    leaves: dict[int, int] = {}
    for node in reversed(list(nx.bfs_tree(tree, root))):  # Children before parents
        children = list(tree.successors(node))
        leaves[node] = sum(leaves[c] for c in children) if children else 1

    angles: dict[int, float] = {}
    rings: dict[int, list[int]] = {}  # Units by depth
    stack = [(root, 0, math.pi / 2, 2 * math.pi)]  # (unit, depth, start angle, angle width)
    while stack:
        node, depth, start, width = stack.pop()
        angles[node] = start + width / 2
        rings.setdefault(depth, []).append(node)
        for child in tree.successors(node):
            child_width = width * leaves[child] / leaves[node]
            stack.append((child, depth + 1, start, child_width))
            start += child_width

    def offsets(unit: int) -> np.ndarray:
        """x offsets of a unit's members from its centre."""
        k = len(groups[unit])
        return (np.arange(k) - (k - 1) / 2) * node_spacing

    positions = {root: (0.0, 0.0)}
    placed = np.column_stack([offsets(root), np.zeros(len(groups[root]))])
    radius = 0.0
    for depth in range(1, len(rings)):
        ring = rings[depth]
        directions = np.array([(math.cos(angles[u]), math.sin(angles[u])) for u in ring])
        member_dx = [offsets(u) for u in ring]
        r = radius + node_spacing
        while True:
            centres = directions * r
            points = np.vstack(
                [np.column_stack([cx + dx, np.full(len(dx), cy)]) for (cx, cy), dx in zip(centres, member_dx)]
            )
            others = np.vstack([placed, points])
            gaps = np.linalg.norm(points[:, None, :] - others[None, :, :], axis=2)
            gaps[np.arange(len(points)), len(placed) + np.arange(len(points))] = np.inf  # Not to itself
            if gaps.min() >= node_spacing - 1e-9:
                break
            r += node_spacing / 20
        for u, (cx, cy) in zip(ring, centres):
            positions[u] = (float(cx), float(cy))
        placed = np.vstack([placed, points])
        radius = r
    return positions


def transform_steps(transform: Transform) -> list[Transform]:
    """Split a composed transform (``a + b + ...``) into its steps, first to last.

    A composed transform keeps its last step as ``.b`` and the earlier ones as
    ``pretransform()``.  Anything else is a single step.

    Parameters
    ----------
    transform : castalign.base.Transform
        Transform to split.

    Returns
    -------
    list[castalign.base.Transform]
        The steps.
    """
    steps = []
    while transform.NAME == "" and isinstance(last := getattr(transform, "b", None), Transform):
        steps.append(last)
        transform = transform.pretransform()
    steps.append(transform)
    return steps[::-1]


def edge_label(transform: Transform, max_steps: int = 3) -> str:
    """Short label for an edge: its transform's step names, with repeats merged.

    Consecutive steps of the same type count once (``Translate + Translate``
    is "Translate"), and long chains are shortened ("Translate + Rigid + 2
    more").  The transform itself is not changed.

    Parameters
    ----------
    transform : castalign.base.Transform
        The edge's transform.
    max_steps : int, optional
        Most step names to show.

    Returns
    -------
    str
        The label.
    """
    names: list[str] = []
    for step in transform_steps(transform):
        name = step.NAME or type(step).__name__
        if not names or names[-1] != name:
            names.append(name)
    if len(names) > max_steps:
        names = names[: max_steps - 1] + [f"{len(names) - max_steps + 1} more"]
    return " + ".join(names)

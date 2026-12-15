"""Layout for drawing a castalign graph in the interactive graph window.

Works out where the window's view draws each node: a radial tree per connected
component, with ``Identity``-linked nodes in a row.  It has no Qt imports,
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

    Nodes joined by ``Identity`` edges are treated as one unit, drawn as a row
    of nodes.  In each component, the most central unit (the one whose
    farthest unit is nearest; ties go to the unit with the most neighbours) is
    the root, at the centre, with its row horizontal.  The others are placed on
    rings by their distance from it, each row lying along its ring so that
    edges meet it side-on.  Each subtree gets an angle in proportion to the
    room its rows need side by side, and each ring is as close to the centre as
    spacing allows.  Components are placed in a row, largest first, with
    unconnected nodes in rows below.  The result is deterministic.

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
    groups, units = _units(graph)
    placed = []  # {node: (x, y)} relative to each component's root
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
        else:
            root = _root(units, component)
            placed.append(_radial_positions(nx.bfs_tree(units, root), root, groups, node_spacing))
    return _arrange(graph, groups, placed, singletons, node_spacing)


def _units(graph: Graph) -> tuple[list[tuple[str, ...]], nx.Graph]:
    """``Identity`` groups, and a graph of them (by index) joined where their nodes have other edges."""
    groups = identity_groups(graph)
    group_of = {node: i for i, members in enumerate(groups) for node in members}
    units = nx.Graph()
    units.add_nodes_from(range(len(groups)))
    for a, b in edges_once(graph):
        if not isinstance(graph.edges[a][b], Identity) and group_of[a] != group_of[b]:
            units.add_edge(group_of[a], group_of[b])
    return groups, units


def _root(units: nx.Graph, component: set[int]) -> int:
    """The most central unit of a component: its farthest unit is nearest, then most neighbours, then earliest."""
    eccentricity = nx.eccentricity(units.subgraph(component))
    return min(sorted(component), key=lambda u: (eccentricity[u], -units.degree(u)))


def _arrange(
    graph: Graph,
    groups: list[tuple[str, ...]],
    placed: list[dict[str, tuple[float, float]]],
    singletons: list[int],
    node_spacing: float,
) -> Layout:
    """Put laid-out components in a row, largest first, and unconnected units in rows below them."""
    order = {node: i for i, node in enumerate(graph.nodes)}
    positions: dict[str, tuple[float, float]] = {}
    placed = sorted(placed, key=lambda local: (-len(local), min(order[n] for n in local)))  # Ties keep graph order
    x = 0.0
    for local in placed:  # Two spacings apart
        left = min(px for px, _ in local.values())
        right = max(px for px, _ in local.values())
        for node, (px, py) in local.items():
            positions[node] = (x - left + px, py)
        x += right - left + 2 * node_spacing
    # Unconnected units below the lowest placed node, members side by side.
    column = max((len(groups[u]) for u in singletons), default=1) * node_spacing
    per_row = max(1, math.ceil(math.sqrt(len(singletons))))
    top = min(y for _, y in positions.values()) - 2 * node_spacing if positions else 0.0
    for i, unit in enumerate(sorted(singletons)):
        row, col = divmod(i, per_row)
        for j, node in enumerate(groups[unit]):
            positions[node] = (col * column + j * node_spacing, top - row * node_spacing)
    return Layout({node: positions[node] for node in graph.nodes}, tuple(g for g in groups if len(g) > 1))


def _subtree_angles(
    tree: nx.DiGraph, root: int, groups: list[tuple[str, ...]]
) -> tuple[dict[int, float], dict[int, list[int]]]:
    """Give each unit of a rooted tree a direction from the root, and group the units by depth.

    Each subtree gets an angle in proportion to its width (its row's members,
    or its children's widths added up if more), and each unit points to the
    middle of its angle.  The root's first child starts at the top.

    Returns
    -------
    tuple[dict[int, float], dict[int, list[int]]]
        ``{unit: angle}`` in radians, and ``{depth: units}``.
    """
    width: dict[int, int] = {}
    for node in reversed(list(nx.bfs_tree(tree, root))):  # Children before parents
        width[node] = max(len(groups[node]), sum(width[c] for c in tree.successors(node)))

    angles: dict[int, float] = {}
    rings: dict[int, list[int]] = {}
    stack = [(root, 0, math.pi / 2, 2 * math.pi)]  # (unit, depth, start angle, angle)
    while stack:
        node, depth, start, angle = stack.pop()
        angles[node] = start + angle / 2
        rings.setdefault(depth, []).append(node)
        children = list(tree.successors(node))
        for child in children:
            child_angle = angle * width[child] / sum(width[c] for c in children)
            stack.append((child, depth + 1, start, child_angle))
            start += child_angle
    return angles, rings


def _row(size: int, centre: np.ndarray, direction: np.ndarray, node_spacing: float) -> np.ndarray:
    """Positions of a row of ``size`` nodes, centred on ``centre`` and spaced along ``direction``."""
    return centre + np.outer((np.arange(size) - (size - 1) / 2) * node_spacing, direction)


def _too_close(points: np.ndarray, others: np.ndarray, node_spacing: float) -> bool:
    """Whether any two of ``points``, or any of them and ``others``, are under ``node_spacing`` apart."""
    everything = np.vstack([others, points])
    gaps = np.linalg.norm(points[:, None, :] - everything[None, :, :], axis=2)
    gaps[np.arange(len(points)), len(others) + np.arange(len(points))] = np.inf  # Not to itself
    return bool(gaps.min() < node_spacing - 1e-9)


def _radial_positions(
    tree: nx.DiGraph, root: int, groups: list[tuple[str, ...]], node_spacing: float
) -> dict[str, tuple[float, float]]:
    """Place a rooted tree of units on rings around the origin, each unit's row along its ring.

    Units point in the directions from :func:`_subtree_angles`.  Each ring gets
    the smallest radius (in steps of ``node_spacing / 20``, and at least
    ``node_spacing`` beyond the previous ring) at which its nodes are at least
    ``node_spacing`` from each other and from every node placed so far.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{node: (x, y)}`` relative to the root's centre.
    """
    angles, rings = _subtree_angles(tree, root, groups)
    points_of = {root: _row(len(groups[root]), np.zeros(2), np.array([1.0, 0.0]), node_spacing)}
    placed = points_of[root]
    radius = 0.0
    for depth in range(1, len(rings)):
        ring = rings[depth]
        directions = np.array([(math.cos(angles[u]), math.sin(angles[u])) for u in ring])
        tangents = np.column_stack([-directions[:, 1], directions[:, 0]])
        r = radius + node_spacing
        while True:
            rows = [_row(len(groups[u]), d * r, t, node_spacing) for u, d, t in zip(ring, directions, tangents)]
            if not _too_close(np.vstack(rows), placed, node_spacing):
                break
            r += node_spacing / 20
        points_of.update(zip(ring, rows))
        placed = np.vstack([placed, *rows])
        radius = r
    return {
        node: (float(x), float(y)) for unit, points in points_of.items() for node, (x, y) in zip(groups[unit], points)
    }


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

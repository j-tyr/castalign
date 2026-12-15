"""Hierarchy: a top-down tree per connected group, rooted at a reference."""

import math
import re

import networkx as nx

from ..base import Identity
from ..graph import Graph
from ..graph_layout import Layout, edges_once, identity_groups
from . import LayoutHints

NAME = "Hierarchy"

#: Names (or text metadata) that suggest a reference image, e.g. "atlas", "ref_brain" or "p0_ref".
_REFERENCE = re.compile(r"(?<![a-z])(atlas|ref)", re.IGNORECASE)

#: Distance between layers, in node spacings.  More than one keeps edges between wide layers
#: from running nearly level, along the ``Identity`` links.
LAYER_SPACING = 1.5


def layout(graph: Graph, hints: LayoutHints, node_spacing: float = 1.0) -> Layout:
    """Lay out a graph as top-down trees, one per connected group, each hanging from its root.

    Nodes joined by ``Identity`` edges are treated as one unit and placed side
    by side.  The root of each group is the chosen fixed node if it is in that
    group, else a node whose name suggests a reference (such as "atlas" or
    "ref"), else the most central node.  Each layer below holds the nodes one
    edge further from the root.  Children follow ``graph.nodes`` order, each
    parent is centred over its children, and neighbouring subtrees are pushed
    apart just far enough.  A unit's edge to its parent is drawn from the
    same member that its children hang from, so chains of units run straight
    down.  Groups are placed in a row, largest first, with unconnected nodes
    in rows below.  The result is deterministic.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to lay out.
    hints : castalign.graph_layouts.LayoutHints
        Only ``fixed`` is used.
    node_spacing : float, optional
        Minimum distance between any two node centres.

    Returns
    -------
    castalign.graph_layout.Layout
        Node positions and ``Identity`` groups.
    """
    groups = identity_groups(graph)
    group_of = {node: i for i, members in enumerate(groups) for node in members}

    units = nx.Graph()
    units.add_nodes_from(range(len(groups)))
    links: dict[tuple[int, int], tuple[str, str]] = {}  # First edge (graph order) between two units
    for a, b in edges_once(graph):
        ua, ub = group_of[a], group_of[b]
        if not isinstance(graph.edges[a][b], Identity) and ua != ub:
            units.add_edge(ua, ub)
            links.setdefault((ua, ub), (a, b))
            links.setdefault((ub, ua), (b, a))

    # Each unit is placed by its anchor: the member at the unit's x.  Members sit at anchor_x + offset.
    anchor = {u: members[0] for u, members in enumerate(groups)}
    trees = []  # {unit: (anchor x, y)} with the root at (0, 0), for components with more than one unit
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
            continue
        if hints.fixed is not None and group_of.get(hints.fixed) in component:
            root = group_of[hints.fixed]
            anchor[root] = hints.fixed
        else:
            eccentricity = nx.eccentricity(units.subgraph(component))
            candidates = [u for u in sorted(component) if any(_is_reference(graph, n) for n in groups[u])]
            root = min(candidates or sorted(component), key=lambda u: (eccentricity[u], -units.degree(u)))
            anchor[root] = next((n for n in groups[root] if _is_reference(graph, n)), groups[root][0])
        for parent, child in nx.bfs_edges(units, root):
            anchor[child] = links[(child, parent)][0]
        trees.append(_tidy_tree(units, root, groups, anchor, node_spacing))

    def extent(unit: int) -> tuple[float, float]:
        """Leftmost and rightmost member of a unit, relative to its anchor."""
        i = groups[unit].index(anchor[unit])
        return -i * node_spacing, (len(groups[unit]) - 1 - i) * node_spacing

    # Trees in a row, largest first (ties keep graph order), roots level, two spacings apart.
    unit_positions: dict[int, tuple[float, float]] = {}
    trees.sort(key=lambda local: (-len(local), min(local)))
    x = 0.0
    for local in trees:
        left = min(ux + extent(u)[0] for u, (ux, _) in local.items())
        right = max(ux + extent(u)[1] for u, (ux, _) in local.items())
        for unit, (ux, uy) in local.items():
            unit_positions[unit] = (x - left + ux, uy)
        x += right - left + 2 * node_spacing
    # Unconnected units in rows below the lowest layer.
    column = max((len(members) for members in groups), default=0) * node_spacing
    per_row = max(1, math.ceil(math.sqrt(len(singletons))))
    top = min(y for _, y in unit_positions.values()) - 2 * node_spacing if trees else 0.0
    for i, unit in enumerate(sorted(singletons)):
        row, col = divmod(i, per_row)
        unit_positions[unit] = (col * column, top - row * node_spacing)

    positions = {}
    for unit, members in enumerate(groups):
        ux, uy = unit_positions[unit]
        first = ux + extent(unit)[0]
        for i, node in enumerate(members):
            positions[node] = (first + i * node_spacing, uy)
    return Layout(positions, tuple(g for g in groups if len(g) > 1))


def _is_reference(graph: Graph, node: str) -> bool:
    """Whether a node's name, or its metadata if that is text, suggests a reference image."""
    metadata = graph.node_metadata.get(node)
    return bool(_REFERENCE.search(node) or (isinstance(metadata, str) and _REFERENCE.search(metadata)))


def _tidy_tree(
    units: nx.Graph, root: int, groups: list[tuple[str, ...]], anchor: dict[int, str], node_spacing: float
) -> dict[int, tuple[float, float]]:
    """Place the tree of units hanging from ``root``, one layer per depth.

    Each subtree is laid out on its own; its outline is its leftmost and
    rightmost node centre on each layer.  Children's subtrees are placed left to
    right (in unit order), each just far enough right that its outline is at
    least ``node_spacing`` from the ones before it on every layer, and the
    parent's anchor is centred over its first and last child's anchors.

    Returns
    -------
    dict[int, tuple[float, float]]
        ``{unit: (anchor x, y)}`` with the root at ``(0, 0)`` and depth ``d``
        at ``y = -d * LAYER_SPACING * node_spacing``.
    """
    Outline = list[tuple[float, float]]  # (left, right) per layer, relative to the subtree's anchor

    def place(unit: int, parent: int | None, depth: int) -> tuple[dict[int, tuple[float, float]], Outline]:
        i = groups[unit].index(anchor[unit])
        own = (-i * node_spacing, (len(groups[unit]) - 1 - i) * node_spacing)
        y = -depth * LAYER_SPACING * node_spacing
        positions: dict[int, tuple[float, float]] = {}
        outline: Outline = []
        child_xs = []
        for child in sorted(u for u in units[unit] if u != parent):
            child_positions, child_outline = place(child, unit, depth + 1)
            shared = range(min(len(outline), len(child_outline)))
            shift = max((outline[d][1] - child_outline[d][0] + node_spacing for d in shared), default=0.0)
            for u, (ux, uy) in child_positions.items():
                positions[u] = (ux + shift, uy)
            for d, (left, right) in enumerate(child_outline):
                if d < len(outline):
                    outline[d] = (min(outline[d][0], left + shift), max(outline[d][1], right + shift))
                else:
                    outline.append((left + shift, right + shift))
            child_xs.append(shift)
        centre = (child_xs[0] + child_xs[-1]) / 2 if child_xs else 0.0
        positions = {u: (ux - centre, uy) for u, (ux, uy) in positions.items()}
        positions[unit] = (0.0, y)
        return positions, [own] + [(left - centre, right - centre) for left, right in outline]

    return place(root, None, 0)[0]

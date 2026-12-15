"""Force-directed: units placed so that drawn distances follow distances in the graph.

The kind of drawing ``Graph.visualise`` gets from Graphviz's ``sfdp``, made
here with networkx's Kamada-Kawai layout (no Graphviz needed).  Each
``Identity`` group is one unit while laid out.  Kamada-Kawai places the units
of a connected group so that the distance between any two is as close as it
can be to the number of edges between them, which tends to give edges of
similar length and no rings or layers.  Each group's row then lies across the
edge from its parent (the unit one step nearer the most central unit), as in
:func:`castalign.graph_layout.layout`, and overlapping units are pushed apart
until every node is at least a node spacing from every other.  Deterministic.
"""

import math

import networkx as nx
import numpy as np

from ..graph import Graph
from ..graph_layout import Layout, _arrange, _root, _row, _units
from . import LayoutHints, Setting

NAME = "Force-directed"

SETTINGS = (
    Setting(
        "edge_length",
        "Edge length (tenths of a spacing)",
        minimum=10,
        maximum=40,
        default=20,
        tooltip="Length the layout aims for between joined groups, before overlapping nodes are pushed apart.",
    ),
)


def layout(graph: Graph, hints: LayoutHints, node_spacing: float = 1.0) -> Layout:
    """Force-directed layout per connected group."""
    edge_length = hints.settings.get("edge_length", SETTINGS[0].default) / 10 * node_spacing
    groups, units = _units(graph)
    placed = []
    singletons = []
    for component in nx.connected_components(units):
        if len(component) == 1:
            singletons.append(min(component))
        else:
            placed.append(_force_positions(units.subgraph(component), groups, node_spacing, edge_length))
    return _arrange(graph, groups, placed, singletons, node_spacing)


def _force_positions(
    units: nx.Graph, groups: list[tuple[str, ...]], node_spacing: float, edge_length: float
) -> dict[str, tuple[float, float]]:
    """Lay out one connected group of units: Kamada-Kawai, rows across their parent's edge, then overlaps removed.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{node: (x, y)}``.
    """
    order = sorted(units)  # Same start for the same graph, whatever order networkx keeps
    ordered = nx.Graph()
    ordered.add_nodes_from(order)
    ordered.add_edges_from(sorted(tuple(sorted(e)) for e in units.edges))
    start = {
        u: (math.cos(2 * math.pi * i / len(order)), math.sin(2 * math.pi * i / len(order))) for i, u in enumerate(order)
    }
    raw = nx.kamada_kawai_layout(ordered, pos=start)
    centres = {u: np.asarray(raw[u], dtype=float) for u in order}
    lengths = [np.linalg.norm(centres[a] - centres[b]) for a, b in ordered.edges]
    scale = edge_length / max(float(np.mean(lengths)), 1e-9)
    centres = {u: c * scale for u, c in centres.items()}

    # Rows across the edge from their parent; the most central unit's row horizontal.
    root = _root(units, set(units))
    parent = {child: p for p, child in nx.bfs_edges(ordered, root)}
    directions = {}
    for u in order:
        if u in parent:
            d = centres[u] - centres[parent[u]]
            norm = np.linalg.norm(d)
            directions[u] = np.array([-d[1], d[0]]) / norm if norm > 1e-9 else np.array([1.0, 0.0])
        else:
            directions[u] = np.array([1.0, 0.0])
    offsets = {u: _row(len(groups[u]), np.zeros(2), directions[u], node_spacing) for u in order}

    centres = _separate(order, centres, offsets, node_spacing)
    return {node: (float(x), float(y)) for u in order for node, (x, y) in zip(groups[u], centres[u] + offsets[u])}


def _separate(
    order: list[int],
    centres: dict[int, np.ndarray],
    offsets: dict[int, np.ndarray],
    node_spacing: float,
    rounds: int = 500,
) -> dict[int, np.ndarray]:
    """Push units apart (each moving as a whole) until all nodes are at least ``node_spacing`` apart.

    Each round, every pair of nodes of different units that is too close
    pushes its two units apart along the line between the nodes, each by half
    the shortfall (averaged over the unit's close pairs).  If that hasn't
    worked after ``rounds`` rounds, everything is spread out by 10% and it
    starts again.
    """
    owner = np.concatenate([np.full(len(offsets[u]), i) for i, u in enumerate(order)])
    rel = np.vstack([offsets[u] for u in order])
    pos = np.array([centres[u] for u in order])
    same = owner[:, None] == owner[None, :]
    while True:
        for _ in range(rounds):
            points = pos[owner] + rel
            diff = points[:, None, :] - points[None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            close = (dist < node_spacing - 1e-9) & ~same
            if not close.any():
                return {u: pos[i] for i, u in enumerate(order)}
            i, j = np.nonzero(close)
            d = dist[i, j]
            # Coincident nodes: push apart along a fixed direction that depends on the pair
            away = np.where(
                d[:, None] > 1e-9,
                diff[i, j] / np.maximum(d, 1e-9)[:, None],
                np.column_stack([np.cos(i + 2.0 * j), np.sin(i + 2.0 * j)]),
            )
            push = away * ((node_spacing - d) / 2 + node_spacing / 100)[:, None]
            moves = np.zeros_like(pos)
            counts = np.zeros(len(pos))
            np.add.at(moves, owner[i], push)
            np.add.at(counts, owner[i], 1)
            pos += moves / np.maximum(counts, 1)[:, None]
        pos = pos * 1.1

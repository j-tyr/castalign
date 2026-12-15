"""Focus: show only the nodes near one node."""

import math
from collections import deque

from ..base import Identity
from ..graph import Graph


def nodes_within(graph: Graph, centre: str, depth: int | None) -> set[str]:
    """Find the nodes at most ``depth`` edges from ``centre``.

    ``Identity`` edges join nodes in the same coordinate space, so they don't
    count towards the distance: a node's ``Identity`` group is always
    included whole.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to search.
    centre : str
        Node to start from.
    depth : int or None
        Most edges to follow (not counting ``Identity`` edges).  ``None``
        follows any number, giving all nodes connected to ``centre``.

    Returns
    -------
    set[str]
        The nodes found, including ``centre``.
    """
    if centre not in graph.nodes:
        raise KeyError(f"Node '{centre}' does not exist.")
    distance = {centre: 0}
    queue = deque([centre])
    while queue:  # Breadth-first, with Identity edges as zero-length steps
        node = queue.popleft()
        for neighbour, transform in graph.edges.get(node, {}).items():
            step = 0 if isinstance(transform, Identity) else 1
            d = distance[node] + step
            if (depth is not None and d > depth) or d >= distance.get(neighbour, math.inf):
                continue
            distance[neighbour] = d
            if step == 0:
                queue.appendleft(neighbour)
            else:
                queue.append(neighbour)
    return set(distance)

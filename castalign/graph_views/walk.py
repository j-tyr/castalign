"""Walk: step through a graph by moving the focus from node to node, with a history to go back."""

from collections.abc import Iterable

from ..base import Identity
from ..graph import Graph
from ..graph_layout import identity_groups


class WalkHistory:
    """The nodes visited on a walk, in order, and which one is current.

    Like a web browser's history: going back and forward moves along the
    visited nodes, and visiting a new node after going back drops the nodes
    ahead.

    Parameters
    ----------
    start : str
        The first node.
    """

    def __init__(self, start: str):
        #: The visited nodes, oldest first.
        self.entries: list[str] = [start]
        #: Position of the current node in :attr:`entries`.
        self.index = 0

    @property
    def current(self) -> str:
        """The current node."""
        return self.entries[self.index]

    @property
    def can_go_back(self) -> bool:
        """``True`` if there is a node before the current one."""
        return self.index > 0

    @property
    def can_go_forward(self) -> bool:
        """``True`` if there is a node after the current one."""
        return self.index < len(self.entries) - 1

    def visit(self, node: str) -> None:
        """Move to ``node``.

        Visiting the node just before or just after the current one moves back
        or forward to it, so stepping back and forth doesn't lengthen the history.
        Visiting the current node does nothing.
        """
        if node == self.current:
            return
        if self.can_go_forward and self.entries[self.index + 1] == node:
            self.index += 1
        elif self.can_go_back and self.entries[self.index - 1] == node:
            self.index -= 1
        else:
            del self.entries[self.index + 1 :]
            self.entries.append(node)
            self.index += 1

    def go(self, index: int) -> str:
        """Move to the node at ``index`` in :attr:`entries`, keeping the others; returns it."""
        if not 0 <= index < len(self.entries):
            raise IndexError(f"No visited node at {index}.")
        self.index = index
        return self.current

    def back(self) -> str:
        """Move to the previous node, if any; returns the current node."""
        return self.go(max(self.index - 1, 0))

    def forward(self) -> str:
        """Move to the next node, if any; returns the current node."""
        return self.go(min(self.index + 1, len(self.entries) - 1))

    def recent(self, limit: int = 7) -> range:
        """Positions in :attr:`entries` of at most ``limit`` nodes to list, including the current one.

        Those nearest the current node, favouring earlier ones.
        """
        start = max(0, min(self.index - (limit - 1) // 2, len(self.entries) - limit))
        return range(start, min(len(self.entries), start + limit))


def start_node(graph: Graph, selected: Iterable[str] = (), fixed: str | None = None) -> str | None:
    """Choose where to start a walk.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph.
    selected : iterable of str
        Selected nodes; the first one in the graph is chosen.
    fixed : str or None
        The fixed node, chosen if nothing is selected.

    Returns
    -------
    str or None
        The node to start from: else the node with the most neighbours
        (nodes joined by ``Identity`` edges count as one), or ``None`` for a
        graph without nodes.
    """
    for node in selected:
        if node in graph.nodes:
            return node
    if fixed in graph.nodes:
        return fixed
    group_of = {node: i for i, members in enumerate(identity_groups(graph)) for node in members}
    neighbours: dict[int, set[int]] = {}
    for node in graph.nodes:
        for other, transform in graph.edges.get(node, {}).items():
            if not isinstance(transform, Identity):
                neighbours.setdefault(group_of[node], set()).add(group_of[other])
    if not graph.nodes:
        return None
    return max(graph.nodes, key=lambda n: len(neighbours.get(group_of[n], ())))

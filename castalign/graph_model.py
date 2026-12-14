"""Graph logic for the interactive graph window.

Everything the graph window needs to know about a :class:`~castalign.graph.Graph`
that doesn't involve drawing (i.e., no Qt imports!). ``Graph`` remains the only
copy of the data.
"""

import contextlib
import enum
from collections.abc import Generator
from dataclasses import dataclass

from .base import Transform
from .graph import Graph


class PairStatus(enum.Enum):
    """How a movable node relates to a fixed node.

    The first three mean the pair can't be aligned yet.
    """

    INCOMPLETE = "incomplete"  #: Either node is not chosen yet.
    SAME_NODE = "same node"  #: Movable and fixed are the same node.
    NO_IMAGE = "no image"  #: Either node has no image.
    DIRECT_EDGE = "direct edge"  #: An edge joins the two nodes.
    CONNECTED = "connected via a path"  #: The nodes are joined only through other nodes.
    NOT_CONNECTED = "not connected"  #: No path joins the nodes.


@dataclass(frozen=True)
class PairInfo:
    """A pair's :class:`PairStatus`, with the route between the nodes."""

    #: How movable relates to fixed.
    status: PairStatus
    #: Nodes from movable to fixed (both included) along the route
    #: :meth:`Graph.get_transform` uses.  Empty unless the status is
    #: ``DIRECT_EDGE`` or ``CONNECTED``.
    route: tuple[str, ...] = ()

    @property
    def can_align(self) -> bool:
        """``True`` if the pair can be aligned."""
        return self.status not in (PairStatus.INCOMPLETE, PairStatus.SAME_NODE, PairStatus.NO_IMAGE)


def pair_info(graph: Graph, movable: str | None, fixed: str | None) -> PairInfo:
    """Return the :class:`PairInfo` for a movable and a fixed node.

    Use it, for example, to decide whether to offer alignment
    (:attr:`PairInfo.can_align`) and to highlight the route on the graph.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph containing the nodes.
    movable, fixed : str or None
        Node names; ``None`` if not chosen yet.

    Returns
    -------
    PairInfo
        The pair's status and route.  The statuses are checked in the order
        :class:`PairStatus` lists them, and the first that applies is used.

    Raises
    ------
    KeyError
        If either node is not in the graph.
    """
    for node in (movable, fixed):
        if node is not None and node not in graph.nodes:
            raise KeyError(f"Node '{node}' does not exist.")
    if movable is None or fixed is None:
        return PairInfo(PairStatus.INCOMPLETE)
    if movable == fixed:
        return PairInfo(PairStatus.SAME_NODE)
    if movable not in graph.node_images or fixed not in graph.node_images:
        return PairInfo(PairStatus.NO_IMAGE)
    if fixed in graph.edges[movable]:
        return PairInfo(PairStatus.DIRECT_EDGE, route=(movable, fixed))
    try:
        chain = graph.get_chain(movable, fixed)
    except RuntimeError:
        return PairInfo(PairStatus.NOT_CONNECTED)
    return PairInfo(PairStatus.CONNECTED, route=(movable, *chain))


class EdgeHistory:
    """A linear undo history of changes to a graph's edges.

    Each change made inside :meth:`recording` is one undoable step, whether it
    deletes an edge, adds one or replaces its transform.  :meth:`undo`
    reverses the most recent step.

    A couple of rules have been adopted to keep the implementation simple:

    - each change must be recorded using :meth:`recording`
    - a Transform must not be modified once it is in the Graph (but can be replaced
      with a new Transform)

    Undo relies on both these rules. It restores both nodes' neighbours from
    before the change, which hold the same Transform objects as the Graph
    (by reference; if the Transform leaves the Graph, it is kept here so that
    undo can put it back).

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph whose edges are recorded.
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        # _changes holds an oldest-to-newest list of edge states before each change:
        # the changed edge's two nodes, with both nodes' neighbours (as in Graph.edges)
        self._changes: list[dict[str, dict[str, Transform]]] = []

    @contextlib.contextmanager
    def recording(self, a: str, b: str) -> Generator[None]:
        """Record whatever happens to the edge between nodes ``a`` and ``b`` inside the block.

        Changes are recorded as a single undoable step.

        For example::

            with history.recording(a, b):
                graph.remove_edge(a, b)

        Nothing is recorded if the edge didn't change.

        Parameters
        ----------
        a, b : str
            Edge endpoints.

        Raises
        ------
        KeyError
            If either node is not in the graph.
        ValueError
            If ``a`` and ``b`` are the same node.
        """
        for node in (a, b):
            if node not in self.graph.nodes:
                raise KeyError(f"Node '{node}' does not exist.")
        if a == b:
            raise ValueError(f"An edge can't join '{a}' to itself.")
        edges = self.graph.edges

        # Store the state of the edge before any changes take place.
        # Use `dict` to ensure a copy of the dict is made rather than
        # storing a reference (which would be modified in-place).
        # Transforms within the dicts are still stored by reference!
        before = {node: dict(edges[node]) for node in (a, b)}

        try:
            yield
        finally:
            if {node: edges[node] for node in (a, b)} != before:
                self._changes.append(before)

    @property
    def can_undo(self) -> bool:
        """``True`` if there is a change to undo."""
        return len(self._changes) > 0

    def undo(self) -> tuple[str, str]:
        """Undo the most recent change: a deletion, an addition or a replaced transform.

        The edge goes back exactly as it was, including the order of each node's
        neighbours.  The order is written to the .db in :meth:`Graph.save` and compared
        by :attr:`Graph.has_unsaved_changes`, but should not have a 'logical' effect
        elsewhere on the graph.

        Returns
        -------
        tuple[str, str]
            The endpoints of the edge that changed.
        """
        before = self._changes.pop()
        self.graph.edges.update(before)
        a, b = before
        return (a, b)

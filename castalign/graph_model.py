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


class GraphSession:
    """Graph window state, containing the graph, the chosen pair and the undo history.

    Every change to the graph's edges should go through
    :meth:`apply_alignment` and :meth:`delete_edge`, which ensures that the undo
    history is properly recorded on :attr:`history` (see :class:`EdgeHistory`).

    Saving is handled by the graph itself via :meth:`Graph.save`, and unsaved changes
    are tracked by :attr:`Graph.has_unsaved_changes`.

    Parameters
    ----------
    graph : castalign.graph.Graph
        Graph to act on.
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        #: Undo history of the session's edge changes.
        self.history = EdgeHistory(graph)
        #: The chosen movable node, or ``None``.
        self.movable: str | None = None
        #: The chosen fixed node, or ``None``.
        self.fixed: str | None = None

    def swap(self) -> None:
        """Swap the movable and fixed nodes."""
        self.movable, self.fixed = self.fixed, self.movable

    def apply_alignment(self, frm: str, to: str, transform: Transform) -> None:
        """Add or replace the edge from ``frm`` to ``to``, as one undoable step.

        The change is made in memory only, until the graph is saved.

        Parameters
        ----------
        frm, to : str
            The aligned pair: usually the movable and the fixed node.
        transform : castalign.base.Transform
            Transform from ``frm`` to ``to``.

        Raises
        ------
        KeyError
            If either node is not in the graph.
        ValueError
            If ``frm`` and ``to`` are the same node, or are already connected
            through other nodes (see :meth:`Graph.add_edge`).
        """
        with self.history.recording(frm, to):
            update = to in self.graph.edges[frm]
            self.graph.add_edge(frm, to, transform, update=update)

    def delete_edge(self, a: str, b: str) -> None:
        """Delete the edge between ``a`` and ``b``, as one undoable step.

        The change is made in memory only, until the graph is saved.

        Parameters
        ----------
        a, b : str
            Edge endpoints.

        Raises
        ------
        KeyError
            If either node is not in the graph.
        ValueError
            If there is no edge between ``a`` and ``b``.
        """
        with self.history.recording(a, b):
            if b not in self.graph.edges[a]:
                raise ValueError(f"There is no edge between '{a}' and '{b}'.")
            self.graph.remove_edge(a, b)

    def discard(self) -> None:
        """Discard unsaved changes by reloading the graph from its file.

        That is the file it was last loaded from or saved to.  The undo history
        is cleared, as is node selection for any nodes that no longer exist.

        Raises
        ------
        ValueError
            If the graph has never been loaded or saved.
        """
        if self.graph.filename is None:
            raise ValueError("The graph has never been saved, so there is nothing to go back to.")
        self.graph = Graph.load(self.graph.filename)
        self.history = EdgeHistory(self.graph)
        if self.movable not in self.graph.nodes:
            self.movable = None
        if self.fixed not in self.graph.nodes:
            self.fixed = None

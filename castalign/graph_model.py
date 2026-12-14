"""Graph logic for the interactive graph window.

Everything the graph window needs to know about a :class:`~castalign.graph.Graph`
that doesn't involve drawing (i.e., no Qt imports!). ``Graph`` remains the only
copy of the data.
"""

import enum
from dataclasses import dataclass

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

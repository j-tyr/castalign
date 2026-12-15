"""What the graph window shows of a graph: focus on part of it, collapse ``Identity`` groups.

Experimental.  Each feature's logic is its own module here (:mod:`.focus`,
:mod:`.collapse`), with no Qt imports, so it can be tested without a display;
:func:`build_display` combines them.  None of this changes the graph.
"""

from dataclasses import dataclass

from .. import graph_layout
from ..graph import Graph
from . import collapse, focus


@dataclass(frozen=True)
class ViewOptions:
    """What to show of a graph."""

    #: Node to focus on, or ``None`` to show the whole graph.
    focus: str | None = None
    #: With a focus, show nodes at most this many edges from it (``Identity`` edges don't count);
    #: ``None`` for any distance.
    depth: int | None = 1
    #: Draw nodes outside the focus faded instead of hiding them.
    fade: bool = False
    #: Draw each ``Identity`` group as one node.
    collapse: bool = False
    #: Label a collapsed group with all its members' names, one per line, instead of one name and
    #: how many more.
    list_members: bool = False


@dataclass(frozen=True)
class Display:
    """The nodes and edges to draw."""

    #: ``{drawn node: the graph nodes it stands for}``, in graph order.  A drawn node is
    #: named after its first member.
    members: dict[str, tuple[str, ...]]
    #: Centre of each drawn node, in layout units.
    positions: dict[str, tuple[float, float]]
    #: ``(drawn a, drawn b, a, b)`` for each edge to draw, where ``a`` and ``b`` are its ends
    #: in the graph.
    edges: list[tuple[str, str, str, str]]
    #: Drawn nodes outside the focus, to draw faded.
    faded: frozenset[str]
    #: Graph nodes in the focus (all nodes when there is no focus).
    shown: frozenset[str]


def build_display(
    graph: Graph, layout: graph_layout.Layout, options: ViewOptions, keep: set[str] | frozenset[str] = frozenset()
) -> Display:
    """Work out what to draw.

    Parameters
    ----------
    graph : castalign.graph.Graph
        The graph.
    layout : castalign.graph_layout.Layout
        Positions of its nodes.  Drawn nodes stay
        where the layout puts them (a collapsed group at its members' centre),
        so changing the options doesn't move anything.
    options : ViewOptions
        What to show.  A focus node that isn't in the graph is ignored.
    keep : set of str
        Nodes to show even outside the focus, e.g. the chosen pair and the
        route between them.

    Returns
    -------
    Display
        The nodes and edges to draw.
    """
    if options.focus is not None and options.focus in graph.nodes:
        shown = focus.nodes_within(graph, options.focus, options.depth) | (keep & set(graph.nodes))
    else:
        shown = set(graph.nodes)
    groups = graph_layout.identity_groups(graph) if options.collapse else []
    owner = collapse.owners(graph.nodes, groups)
    members: dict[str, list[str]] = {}
    for node in graph.nodes:
        members.setdefault(owner[node], []).append(node)
    faded = {d for d, ms in members.items() if not shown.intersection(ms)}
    edges = collapse.collapse_edges(graph_layout.edges_once(graph), owner)
    if not options.fade:
        members = {d: ms for d, ms in members.items() if d not in faded}
        edges = [e for e in edges if e[0] in members and e[1] in members]
        faded = set()
    return Display(
        members={d: tuple(ms) for d, ms in members.items()},
        positions={d: collapse.centre(layout.positions, ms) for d, ms in members.items()},
        edges=edges,
        faded=frozenset(faded),
        shown=frozenset(shown),
    )

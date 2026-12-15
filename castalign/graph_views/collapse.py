"""Collapse: draw each group of nodes joined by ``Identity`` edges as one node."""

from collections.abc import Iterable, Sequence


def owners(nodes: Iterable[str], groups: Iterable[Sequence[str]]) -> dict[str, str]:
    """Map each node to the drawn node that stands for it.

    A group with two or more members is drawn as one node, named after its
    first member; any other node stands for itself.

    Parameters
    ----------
    nodes : iterable of str
        All nodes.
    groups : iterable of sequence of str
        Groups of nodes to collapse, e.g. ``Identity`` groups.

    Returns
    -------
    dict[str, str]
        ``{node: drawn node}``.
    """
    owner = {node: node for node in nodes}
    for members in groups:
        if len(members) > 1:
            for node in members:
                owner[node] = members[0]
    return owner


def centre(positions: dict[str, tuple[float, float]], members: Sequence[str]) -> tuple[float, float]:
    """The mean position of ``members``."""
    xs, ys = zip(*(positions[m] for m in members))
    return sum(xs) / len(xs), sum(ys) / len(ys)


def collapse_edges(edges: Iterable[tuple[str, str]], owner: dict[str, str]) -> list[tuple[str, str, str, str]]:
    """Attach edges to the drawn nodes that stand for their ends.

    Edges inside a collapsed group (both ends drawn as the same node) are
    left out.

    Parameters
    ----------
    edges : iterable of tuple[str, str]
        Edges as ``(a, b)``.
    owner : dict[str, str]
        ``{node: drawn node}``, as from :func:`owners`.

    Returns
    -------
    list[tuple[str, str, str, str]]
        ``(drawn a, drawn b, a, b)`` for each edge kept, in the order given.
    """
    return [(owner[a], owner[b], a, b) for a, b in edges if owner[a] != owner[b]]

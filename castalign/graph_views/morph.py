"""Morph: move drawn nodes smoothly from where they were to where they are now, so a change can be followed."""

from collections.abc import Iterable, Mapping
from typing import Any

from qtpy import QtCore, QtGui


def old_positions(nodes: Mapping[str, Any]) -> dict[str, QtCore.QPointF]:
    """Where each graph node is drawn now: ``{node: position}``, from ``{drawn node: node item}``.

    Each item has ``members``, the graph nodes it stands for.
    """
    return {m: item.pos() for item in nodes.values() for m in item.members}


def start(
    nodes: Mapping[str, Any], edges: Iterable[Any], old: Mapping[str, QtCore.QPointF], duration: int
) -> QtCore.QVariantAnimation | None:
    """Animate node items from their positions in ``old`` to where they are now.

    Parameters
    ----------
    nodes : mapping of str to node item
        ``{drawn node: item}``; each item has ``members``.  An item starts at
        the mean old position of its members, or where it is if none had one.
    edges : iterable of edge item
        Each with ``ends`` (its drawn nodes) and ``label_box`` (its label's
        background item, or ``None``); their lines follow the nodes.
    old : mapping of str to QPointF
        Old positions of graph nodes, as from :func:`old_positions`.
    duration : int
        Milliseconds.

    Returns
    -------
    QVariantAnimation or None
        The running animation (stop it before deleting the items), or ``None``
        if nothing moves.
    """
    moves = {}
    for name, item in nodes.items():
        found = [old[m] for m in item.members if m in old]
        if found:
            first = sum(found, QtCore.QPointF()) / len(found)
            if first != item.pos():
                moves[name] = (first, item.pos())
    if not moves or duration <= 0:
        return None
    edges = [e for e in edges if set(e.ends) & set(moves)]
    label_offsets = {}
    for edge in edges:
        if edge.label_box is not None:
            a, b = (nodes[n].pos() for n in edge.ends)
            label_offsets[edge] = edge.label_box.pos() - (a + b) / 2

    def step(t: Any) -> None:
        for name, (a, b) in moves.items():
            nodes[name].setPos(a + (b - a) * float(t))
        for edge in edges:
            a, b = (nodes[n].pos() for n in edge.ends)
            path = QtGui.QPainterPath(a)
            path.lineTo(b)
            edge.setPath(path)
            if edge in label_offsets:
                edge.label_box.setPos((a + b) / 2 + label_offsets[edge])

    animation = QtCore.QVariantAnimation()
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setDuration(duration)
    animation.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
    animation.valueChanged.connect(step)
    step(0.0)
    animation.start()
    return animation

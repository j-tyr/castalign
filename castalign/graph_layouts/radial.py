"""Radial tree: the main layout (:func:`castalign.graph_layout.layout`)."""

from .. import graph_layout
from ..graph import Graph
from . import LayoutHints

NAME = "Radial tree"


def layout(graph: Graph, hints: LayoutHints) -> graph_layout.Layout:
    """Radial tree per connected group, recomputed from scratch on every change."""
    return graph_layout.layout(graph)

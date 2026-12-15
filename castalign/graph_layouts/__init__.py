"""Layouts the graph window can switch between (View > Layout).

Experimental.  Each layout is its own module here, so its complexity is easy to
see.  A layout module defines:

- ``NAME``: the name shown in the menu.
- ``layout(graph, hints) -> castalign.graph_layout.Layout``: node positions,
  given :class:`LayoutHints`.
- ``SETTINGS`` (optional): :class:`Setting` s the user can change in the side
  panel's Layout box; their values reach the layout in ``hints.settings``.

Modules listed in :data:`MODULES` that don't exist (yet) are skipped.  :mod:`.stable` isn't a
layout: it updates any layout's drawing after an edit (View > Keep nodes in place while editing).
"""

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ..graph import Graph
from ..graph_layout import Layout

#: Layout modules in menu order; the first is the default.
MODULES = ["radial", "radial_staggered", "balloon", "force", "radial_horizontal", "layered"]


@dataclass(frozen=True)
class LayoutHints:
    """What a layout may take into account besides the graph."""

    #: Positions from the previous layout of this graph (empty for the first), for layouts that
    #: keep nodes where they were.
    previous: dict[str, tuple[float, float]] = field(default_factory=dict)
    #: The chosen movable node, or ``None``.
    movable: str | None = None
    #: The chosen fixed node, or ``None``.
    fixed: str | None = None
    #: Values of the layout's settings (:class:`Setting` names), where not the defaults.
    settings: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Setting:
    """A whole-number setting of a layout, shown as a spin box in the side panel's Layout box."""

    #: Key in :attr:`LayoutHints.settings`.
    name: str
    #: Label next to the spin box.
    label: str
    minimum: int
    maximum: int
    default: int
    #: Explanation shown on hover.
    tooltip: str = ""


LayoutFunction = Callable[[Graph, LayoutHints], Layout]


def available() -> dict[str, LayoutFunction]:
    """Return ``{menu name: layout function}`` for the layout modules that exist, in menu order."""
    return {name: function for name, (function, _) in _modules().items()}


def settings() -> dict[str, tuple[Setting, ...]]:
    """Return ``{menu name: settings}`` for the layout modules that exist (empty for most)."""
    return {name: found for name, (_, found) in _modules().items()}


def _modules() -> dict[str, tuple[LayoutFunction, tuple[Setting, ...]]]:
    layouts = {}
    for name in MODULES:
        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError as e:
            if e.name != f"{__name__}.{name}":
                raise  # A missing dependency inside the module, not a missing module
            continue
        layouts[module.NAME] = (module.layout, tuple(getattr(module, "SETTINGS", ())))
    return layouts

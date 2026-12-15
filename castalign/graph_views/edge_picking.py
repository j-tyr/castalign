"""Edge picking: make every drawn edge reachable, however the graph is drawn.

- Details lists the selected node's edges (or a collapsed group's); click one
  to select it.
- Clicking again where you just clicked selects the next item under the
  cursor, so an edge under a node or another edge can still be picked.
- The edge under the cursor is highlighted, so it's clear which one a click
  will pick.
"""

import html
from typing import TYPE_CHECKING

from qtpy import QtCore, QtGui, QtWidgets

if TYPE_CHECKING:
    from ..graph_view import GraphWidget

#: Highlight under the edge the cursor is over.
HOVER_COLOUR = QtGui.QColor(30, 136, 229, 90)


class EdgePicker(QtCore.QObject):
    """Adds edge picking to a :class:`~castalign.graph_view.GraphWidget`: its Details box and its view.

    Parameters
    ----------
    widget : castalign.graph_view.GraphWidget
        The widget; its Details box must exist already.
    """

    def __init__(self, widget: "GraphWidget"):
        super().__init__(widget)
        self.widget = widget
        #: Links to the selected node's edges, shown in Details below its text.
        self.edges_label = QtWidgets.QLabel()
        self.edges_label.setWordWrap(True)
        self.edges_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.edges_label.linkActivated.connect(lambda link: self.select_edge(*self._links[int(link)]))
        self._links: list[tuple[str, str]] = []  # The edges listed, by link number
        self.edges_label.hide()
        details = widget.info_text.parentWidget().layout()
        assert isinstance(details, QtWidgets.QBoxLayout)
        details.insertWidget(details.indexOf(widget.info_text) + 1, self.edges_label)
        self._hover: QtWidgets.QGraphicsPathItem | None = None
        self._hovered: QtWidgets.QGraphicsItem | None = None
        self._last_click: QtCore.QPoint | None = None  # Where the last plain click was, in the viewport
        self._swallow_release = False
        widget.scene.selectionChanged.connect(self._list_edges)
        widget.viewChanged.connect(self._forget_items)  # Redrawn: the scene's items are gone
        viewport = widget.view.viewport()
        viewport.setMouseTracking(True)
        viewport.installEventFilter(self)

    def select_edge(self, a: str, b: str) -> None:
        """Select the drawn edge between ``a`` and ``b`` on its own, and bring it into view."""
        item = self.widget._edges.get(frozenset((a, b)))
        if item is None:
            return
        self.widget.scene.clearSelection()
        item.setSelected(True)
        self.widget.view.ensureVisible(item.boundingRect(), 40, 40)

    def items_at(self, pos: QtCore.QPoint) -> list[QtWidgets.QGraphicsItem]:
        """The nodes and edges under ``pos`` (viewport coordinates), topmost first."""
        from ..graph_view import _EdgeItem, _NodeItem

        found: list[QtWidgets.QGraphicsItem] = []
        for item in self.widget.view.items(pos):
            while item is not None and not isinstance(item, (_NodeItem, _EdgeItem)):
                item = item.parentItem()  # e.g. a node's label
            if item is not None and item not in found and item.opacity() == 1:
                found.append(item)
        return found

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Pick the next item on a repeated click; highlight the edge under the cursor."""
        kind = event.type()
        if kind in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonDblClick):  # Quick: a double
            assert isinstance(event, QtGui.QMouseEvent)
            pos = event.position().toPoint()
            plain = event.button() == QtCore.Qt.MouseButton.LeftButton and not event.modifiers()
            again = plain and self._last_click is not None and (pos - self._last_click).manhattanLength() <= 4
            self._last_click = pos if plain else None
            items = self.items_at(pos) if again else []
            selected = [i for i in items if i.isSelected()]
            if len(items) > 1 and len(selected) == 1:  # Next one down, round to the top
                following = items[(items.index(selected[0]) + 1) % len(items)]
                self.widget.scene.clearSelection()
                following.setSelected(True)
                self._swallow_release = True
                self._show_hover(following)
                return True
        elif kind == QtCore.QEvent.Type.MouseButtonRelease and self._swallow_release:
            self._swallow_release = False
            return True
        elif kind == QtCore.QEvent.Type.MouseMove:
            assert isinstance(event, QtGui.QMouseEvent)
            if not event.buttons():
                items = self.items_at(event.position().toPoint())
                self._show_hover(items[0] if items else None)
        elif kind == QtCore.QEvent.Type.Leave:
            self._show_hover(None)
        return False

    def _show_hover(self, item: QtWidgets.QGraphicsItem | None) -> None:
        """Highlight ``item`` if it's an edge (and nothing else)."""
        from ..graph_view import _EdgeItem

        if not isinstance(item, _EdgeItem):
            item = None
        if item is self._hovered:
            return
        if self._hover is not None:
            self.widget.scene.removeItem(self._hover)
            self._hover = None
        self._hovered = item
        if item is not None:
            self._hover = QtWidgets.QGraphicsPathItem(item.path())
            pen = QtGui.QPen(HOVER_COLOUR, 10)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            self._hover.setPen(pen)
            self._hover.setZValue(-1)
            self._hover.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
            self.widget.scene.addItem(self._hover)

    def _forget_items(self) -> None:
        self._hover, self._hovered, self._last_click = None, None, None

    def _list_edges(self) -> None:
        """List the selected node's edges in Details, each a link to select it (greyed if not drawn)."""
        from ..graph_view import _NodeItem

        widget = self.widget
        try:
            selected = widget.scene.selectedItems()
        except RuntimeError:  # The widget is being deleted
            return
        if len(selected) != 1 or not isinstance(selected[0], _NodeItem):
            self.edges_label.hide()
            return
        members = selected[0].members
        graph = widget.session.graph
        lines, self._links = [], []
        for a in members:
            for b in graph.edges.get(a, {}):
                if b in members:
                    continue  # Inside a collapsed group: not drawn
                text = html.escape(f"{a} - {b}" if len(members) > 1 else b)
                if frozenset((a, b)) in widget._edges:
                    lines.append(f'<a href="{len(self._links)}">{text}</a>')
                    self._links.append((a, b))
                else:
                    lines.append(f'<span style="color: grey">{text} (not shown)</span>')
        self.edges_label.setText("Edges: " + (", ".join(lines) if lines else "none"))
        self.edges_label.setToolTip("Click an edge to select it")
        self.edges_label.show()

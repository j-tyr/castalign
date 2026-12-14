"""View for the interactive graph window: draws a graph session, turns clicks into requests.

- :class:`GraphWidget` draws a :class:`~castalign.graph_model.GraphSession`
  (positions from :mod:`castalign.graph_layout`) and emits *requests* as Qt
  signals.  It never changes the graph: the controller
  (:class:`castalign.graph_window.GraphWindow`, or later a napari dock) carries
  out the requests and calls :meth:`GraphWidget.refresh`.
"""

from collections.abc import Callable

from qtpy import QtCore, QtGui, QtWidgets

from . import graph_layout
from .graph import Graph
from .graph_model import GraphSession, PairInfo, PairStatus, pair_info

SCALE = 140  # Pixels per unit of graph_layout.layout's node spacing
NODE_RADIUS = 16


class GraphColours:
    """Colours used to draw the graph."""

    MOVABLE = QtGui.QColor("#43a047")  # Green and red, as napari shows them in alignment_gui
    FIXED = QtGui.QColor("#e53935")
    ROUTE = QtGui.QColor("#8e24aa")
    SELECTED = QtGui.QColor("#1e88e5")
    MATCH = QtGui.QColor("#fdd835")
    EDGE = QtGui.QColor("#616161")
    IMAGE_FILL = QtGui.QColor("#d9d9d9")
    NO_IMAGE_FILL = QtGui.QColor("#ffffff")
    CANVAS = QtGui.QColor("#ffffff")  # Fixed, not the theme's: the colours above assume a light background
    LABEL = QtGui.QColor("#212121")
    LABEL_BOX = QtGui.QColor(255, 255, 255, 220)  # Behind edge labels
    NODE_OUTLINE = QtGui.QColor("#424242")


HELP_TEXT = (
    "Right-click a node to make it the movable or fixed node; right-click an edge to delete it. "
    "Click a node or edge for details. Scroll to zoom, drag to pan, Ctrl+click to select "
    "several nodes."
)


class _NodeItem(QtWidgets.QGraphicsEllipseItem):
    """A node: a circle centred on its position, with its name below."""

    def __init__(self, name: str):
        super().__init__(-NODE_RADIUS, -NODE_RADIUS, 2 * NODE_RADIUS, 2 * NODE_RADIUS)
        self.name = name
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(2)
        self.setToolTip(name)
        self.label = QtWidgets.QGraphicsSimpleTextItem(name, self)
        font = self.label.font()
        font.setPointSizeF(10)
        self.label.setFont(font)
        self.label.setBrush(QtGui.QBrush(GraphColours.LABEL))
        rect = self.label.boundingRect()
        self.label.setPos(-rect.width() / 2, NODE_RADIUS + 2)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        """Draw without Qt's dashed selection box: :class:`GraphWidget` shows selection by colour."""
        option.state &= ~QtWidgets.QStyle.StateFlag.State_Selected
        super().paint(painter, option, widget)


class _EdgeItem(QtWidgets.QGraphicsPathItem):
    """The edge between nodes ``a`` and ``b``, drawn along ``path``."""

    base_pen: QtGui.QPen  # Set when drawn; the pen to go back to when the edge is deselected

    def __init__(self, a: str, b: str, path: QtGui.QPainterPath):
        super().__init__(path)
        self.a, self.b = a, b
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)

    def shape(self) -> QtGui.QPainterPath:
        """The clickable area: a 10-pixel band around the line, easier to hit than the line itself."""
        stroker = QtGui.QPainterPathStroker()
        stroker.setWidth(10)
        return stroker.createStroke(self.path())

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionGraphicsItem,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        """Draw without Qt's dashed selection box: :class:`GraphWidget` shows selection by colour."""
        option.state &= ~QtWidgets.QStyle.StateFlag.State_Selected
        super().paint(painter, option, widget)


class _GraphView(QtWidgets.QGraphicsView):
    """The canvas: scroll to zoom, drag to pan; right-clicks are passed on as :attr:`contextMenuRequested`."""

    # Carries the node or edge item under the cursor (or None) and where to show the menu.
    contextMenuRequested = QtCore.Signal(object, QtCore.QPoint)

    def __init__(self, scene: QtWidgets.QGraphicsScene):
        super().__init__(scene)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QtGui.QBrush(GraphColours.CANVAS))
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom about the cursor (15% per wheel step) instead of scrolling."""
        steps = event.angleDelta().y() / 120
        self.scale(1.15**steps, 1.15**steps)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        """Qt calls this on right-click: pass the node or edge under the cursor to whoever builds the menu."""
        item = self.itemAt(event.pos())
        while item is not None and not isinstance(item, (_NodeItem, _EdgeItem)):
            item = item.parentItem()  # e.g. a node's label: use the node
        self.contextMenuRequested.emit(item, event.globalPos())


def _searchable_combo() -> QtWidgets.QComboBox:
    """An editable combo box that completes on any part of a name and never adds what's typed as an item."""
    combo = QtWidgets.QComboBox()
    combo.setEditable(True)
    combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
    combo.completer().setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
    combo.completer().setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
    return combo


def _describe_pair(graph: Graph, movable: str | None, fixed: str | None, info: PairInfo) -> str:
    """The pair's status in words."""
    match info.status:
        case PairStatus.INCOMPLETE:
            return "Choose a movable and a fixed node."
        case PairStatus.SAME_NODE:
            return "Movable and fixed are the same node."
        case PairStatus.NO_IMAGE:
            missing = [n for n in (movable, fixed) if n is not None and n not in graph.node_images]
            return f"{' and '.join(missing)} {'has' if len(missing) == 1 else 'have'} no image, so can't be aligned."
        case PairStatus.DIRECT_EDGE:
            label = graph_layout.edge_label(graph.edges[movable][fixed])
            return f"Joined by an edge ({label}). Aligning replaces its transform."
        case PairStatus.CONNECTED:
            return (
                f"Connected through {len(info.route) - 2} other node(s), so they can't be aligned directly. "
                "To replace the route with a direct edge, delete an edge on it first."
            )
        case PairStatus.NOT_CONNECTED:
            return "Not connected. Aligning joins their groups."
        case _:
            raise ValueError(f"Unknown pair status: {info.status}")


def _graph_shape(graph: Graph) -> tuple:
    """What the layout depends on: the nodes, in order, and the edges."""
    return (tuple(graph.nodes), frozenset(frozenset((a, b)) for a, nb in graph.edges.items() for b in nb))


class GraphWidget(QtWidgets.QWidget):
    """Draws a graph session and turns clicks into requests.

    It never changes the graph: each signal asks the controller to do
    something, and the controller calls :meth:`refresh` afterwards.

    Parameters
    ----------
    session
        The session to draw.  :meth:`refresh` can replace it, e.g. after
        opening another file.
    parent
        Parent widget.

    Signals
    -------
    pairRequested(movable, fixed)
        Choose this pair (either may be ``None``).
    alignRequested(movable, fixed)
        Align this pair (choosing it first if it isn't the current pair).
    deleteEdgeRequested(a, b)
        Delete the edge between ``a`` and ``b``.
    viewRequested(nodes)
        Open these nodes together in napari.
    """

    pairRequested = QtCore.Signal(object, object)
    alignRequested = QtCore.Signal(str, str)
    deleteEdgeRequested = QtCore.Signal(str, str)
    viewRequested = QtCore.Signal(list)

    def __init__(self, session: GraphSession, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.session = session
        self._graph_id: int | None = None  # id() of the graph drawn last, to fit the view to a new one
        self._nodes: dict[str, _NodeItem] = {}
        self._edges: dict[frozenset[str], _EdgeItem] = {}
        self._layout_key = _graph_shape(session.graph)  # What the layout was computed for
        self._layout = graph_layout.layout(session.graph)
        self._updating = False  # True while refresh() rebuilds, so handlers ignore the signals it causes
        self._matches: set[str] = set()  # Nodes matching the search text

        self.scene = QtWidgets.QGraphicsScene(self)
        self.scene.selectionChanged.connect(self._on_selection_changed)
        self.view = _GraphView(self.scene)
        self.view.contextMenuRequested.connect(self._on_context_menu)

        # Side panel
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Find nodes...")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)
        self.movable_combo = _searchable_combo()
        self.fixed_combo = _searchable_combo()
        for combo in (self.movable_combo, self.fixed_combo):
            combo.activated.connect(self._on_pair_combo_edited)
            combo.lineEdit().editingFinished.connect(self._on_pair_combo_edited)
        self.swap_button = QtWidgets.QPushButton("Swap")
        self.swap_button.clicked.connect(
            lambda checked=False: self.pairRequested.emit(self.session.fixed, self.session.movable)
        )
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.route_label = QtWidgets.QLabel()
        self.route_label.setWordWrap(True)
        self.align_button = QtWidgets.QPushButton("Align...")
        font = self.align_button.font()
        font.setBold(True)
        self.align_button.setFont(font)
        self.align_button.clicked.connect(
            lambda checked=False: self.alignRequested.emit(self.session.movable, self.session.fixed)
        )
        self.view_button = QtWidgets.QPushButton("View selected in napari...")
        self.view_button.clicked.connect(lambda checked=False: self.viewRequested.emit(self.selected_nodes()))

        pair_box = QtWidgets.QGroupBox("Pair")
        pair_layout = QtWidgets.QVBoxLayout(pair_box)  # Wrapped labels get their full height here, not in a form
        form = QtWidgets.QFormLayout()
        pair_layout.addLayout(form)
        movable_label = QtWidgets.QLabel("Movable")
        movable_label.setStyleSheet(f"color: {GraphColours.MOVABLE.name()}; font-weight: bold")
        fixed_label = QtWidgets.QLabel("Fixed")
        fixed_label.setStyleSheet(f"color: {GraphColours.FIXED.name()}; font-weight: bold")
        form.addRow(movable_label, self.movable_combo)
        form.addRow(fixed_label, self.fixed_combo)
        for widget in (self.swap_button, self.status_label, self.route_label, self.align_button):
            pair_layout.addWidget(widget)

        self.info_title = QtWidgets.QLabel("Click a node or edge for details.")
        self.info_title.setWordWrap(True)
        self.info_text = QtWidgets.QPlainTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        copy_button = QtWidgets.QPushButton("Copy")
        copy_button.clicked.connect(
            lambda checked=False: QtWidgets.QApplication.clipboard().setText(self.info_text.toPlainText())
        )
        info_box = QtWidgets.QGroupBox("Details")
        info_layout = QtWidgets.QVBoxLayout(info_box)
        info_layout.addWidget(self.info_title)
        info_layout.addWidget(self.info_text)
        info_layout.addWidget(copy_button)
        info_layout.addWidget(self.view_button)

        help_label = QtWidgets.QLabel(HELP_TEXT)
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: grey")

        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.addWidget(self.search)
        panel_layout.addWidget(pair_box)
        panel_layout.addWidget(info_box, stretch=1)
        panel_layout.addWidget(help_label)
        panel.setMinimumWidth(300)
        panel.setMaximumWidth(420)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.view)
        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 1)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.refresh(session)

    # -- Drawing -----------------------------------------------------------------

    def refresh(self, session: GraphSession) -> None:
        """Redraw everything from ``session``.

        The layout is recomputed only if the nodes or edges changed, and the
        view is fitted only when ``session`` holds a different graph object.
        Selected nodes stay selected.
        """
        self.session = session
        graph = session.graph
        selected = set(self.selected_nodes())
        new_graph = id(graph) != self._graph_id
        self._graph_id = id(graph)
        key = _graph_shape(graph)
        if key != self._layout_key:
            self._layout = graph_layout.layout(graph)
            self._layout_key = key
        self._updating = True
        try:
            self._draw(graph, selected)
            self._update_panel(graph)
        finally:
            self._updating = False
        self._on_search(self.search.text())
        self._on_selection_changed()
        if new_graph:
            self.fit()

    def fit(self) -> None:
        """Zoom to show the whole graph."""
        self.view.fitInView(self.scene.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        if self.view.transform().m11() > 1.5:  # Don't blow small graphs up
            self.view.resetTransform()
            self.view.scale(1.5, 1.5)

    def _draw(self, graph: Graph, selected: set[str]) -> None:
        """Rebuild the scene: edges with their labels, then nodes, selecting the nodes in ``selected``."""
        self.scene.clear()
        self._nodes, self._edges = {}, {}
        positions = {n: (x * SCALE, -y * SCALE) for n, (x, y) in self._layout.positions.items()}
        info = pair_info(graph, self.session.movable, self.session.fixed)
        route = set(zip(info.route, info.route[1:]))
        route = route | {(b, a) for a, b in route}
        label_font = QtGui.QFont()
        label_font.setPointSizeF(8.5)
        for a, b in graph_layout.edges_once(graph):
            transform = graph.edges[a][b]
            (x1, y1), (x2, y2) = positions[a], positions[b]
            path = QtGui.QPainterPath(QtCore.QPointF(x1, y1))
            path.lineTo(x2, y2)
            mid = QtCore.QPointF((x1 + x2) / 2, (y1 + y2) / 2)
            item = _EdgeItem(a, b, path)
            is_identity = type(transform).__name__ == "Identity"
            if (a, b) in route:
                pen = QtGui.QPen(GraphColours.ROUTE, 5)
            else:
                pen = QtGui.QPen(GraphColours.EDGE, 1.5)
            if is_identity:
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            item.setPen(pen)
            item.base_pen = QtGui.QPen(pen)  # Restored when the edge is deselected
            item.setToolTip(f"{a} - {b}: {graph_layout.edge_label(transform)}")
            self.scene.addItem(item)
            self._edges[frozenset((a, b))] = item
            if not is_identity:
                text = QtWidgets.QGraphicsSimpleTextItem(graph_layout.edge_label(transform))
                text.setFont(label_font)
                text.setBrush(QtGui.QBrush(GraphColours.EDGE))
                rect = text.boundingRect()
                background = self.scene.addRect(
                    rect.adjusted(-2, 0, 2, 0), QtGui.QPen(QtCore.Qt.PenStyle.NoPen), GraphColours.LABEL_BOX
                )
                text.setParentItem(background)
                background.setPos(mid.x() - rect.width() / 2, mid.y() - rect.height() / 2)
                background.setZValue(1)
        for name in graph.nodes:
            item = _NodeItem(name)
            item.setPos(*positions[name])
            self.scene.addItem(item)
            self._nodes[name] = item
            item.setSelected(name in selected)
        self._style_nodes()
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-40, -40, 40, 40))

    def _style_nodes(self) -> None:
        """Colour nodes and edges for the pair, images, selection and search matches."""
        graph = self.session.graph
        matches = self._matches
        for name, item in self._nodes.items():
            if name == self.session.movable:
                fill = GraphColours.MOVABLE
            elif name == self.session.fixed:
                fill = GraphColours.FIXED
            elif name in graph.node_images:
                fill = GraphColours.IMAGE_FILL
            else:
                fill = GraphColours.NO_IMAGE_FILL
            item.setBrush(QtGui.QBrush(fill))
            if item.isSelected():
                pen = QtGui.QPen(GraphColours.SELECTED, 4)
            elif name in matches:
                pen = QtGui.QPen(GraphColours.MATCH, 5)
            else:
                pen = QtGui.QPen(GraphColours.NODE_OUTLINE, 1.5)
            if name not in graph.node_images:
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            item.setPen(pen)
        for item in self._edges.values():
            pen = QtGui.QPen(item.base_pen)
            if item.isSelected():
                pen.setColor(GraphColours.SELECTED)
                pen.setWidthF(max(pen.widthF(), 3))
            item.setPen(pen)

    def _update_panel(self, graph: Graph) -> None:
        """Fill the side panel from the session: the pair's combo boxes, status, route and buttons."""
        names = [""] + list(graph.nodes)
        for combo, value in ((self.movable_combo, self.session.movable), (self.fixed_combo, self.session.fixed)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.setCurrentText(value or "")
            combo.blockSignals(False)
        info = pair_info(graph, self.session.movable, self.session.fixed)
        self.status_label.setText(_describe_pair(graph, self.session.movable, self.session.fixed, info))
        if info.status == PairStatus.CONNECTED:
            self.route_label.setText("Current route: " + " -> ".join(info.route))
            self.route_label.setStyleSheet(f"color: {GraphColours.ROUTE.name()}")
            self.route_label.show()
        else:
            self.route_label.hide()
        # A connected pair can't get a direct edge (it would make a cycle) until re-aligning is supported
        self.align_button.setEnabled(info.can_align and info.status != PairStatus.CONNECTED)
        self.swap_button.setEnabled(self.session.movable is not None or self.session.fixed is not None)

    # -- Interaction -------------------------------------------------------------

    def selected_nodes(self) -> list[str]:
        """Names of the selected nodes, in graph order."""
        return [name for name, item in self._nodes.items() if item.isSelected()]

    def _on_pair_combo_edited(self, *args: object) -> None:
        """A movable or fixed node was picked or typed (on ``activated`` / ``editingFinished``)."""
        if self._updating:
            return
        nodes = self.session.graph.nodes
        movable = self.movable_combo.currentText().strip() or None
        fixed = self.fixed_combo.currentText().strip() or None
        for node in (movable, fixed):
            if node is not None and node not in nodes:
                return  # Still typing
        if (movable, fixed) != (self.session.movable, self.session.fixed):
            self.pairRequested.emit(movable, fixed)

    def _on_search(self, text: str) -> None:
        """Highlight nodes whose name contains ``text`` (ignoring case); centre on the first when the matches change."""
        text = text.strip().lower()
        previous, self._matches = self._matches, {n for n in self._nodes if text and text in n.lower()}
        self._style_nodes()
        if self._matches and self._matches != previous:
            self.view.centerOn(self._nodes[min(self._matches, key=list(self._nodes).index)])

    def _on_selection_changed(self) -> None:
        """Restyle, enable viewing if a selected node has an image, and show details of a single selected item."""
        if self._updating:
            return
        graph = self.session.graph
        self._style_nodes()
        selected = [i for i in self.scene.selectedItems() if isinstance(i, (_NodeItem, _EdgeItem))]
        nodes = self.selected_nodes()
        self.view_button.setEnabled(any(n in graph.node_images for n in nodes))
        if len(selected) != 1:
            self.info_title.setText(
                f"{len(nodes)} nodes selected." if len(nodes) > 1 else "Click a node or edge for details."
            )
            self.info_text.setPlainText("")
            return
        item = selected[0]
        if isinstance(item, _NodeItem):
            name = item.name
            image = "stored" if name in graph.node_images else "none"
            neighbours = list(graph.edges.get(name, {}))
            lines = [
                f"Image: {image}",
                f"Edges: {len(neighbours)}" + (f" ({', '.join(neighbours)})" if neighbours else ""),
            ]
            metadata = graph.node_metadata.get(name)
            if metadata:
                lines.append(f"Metadata: {metadata!r}")
            self.info_title.setText(f"Node <b>{name}</b>")
            self.info_text.setPlainText("\n".join(lines))
        else:
            transform = graph.edges[item.a][item.b]
            steps = graph_layout.transform_steps(transform)
            self.info_title.setText(
                f"Edge <b>{item.a}</b> -> <b>{item.b}</b>: {graph_layout.edge_label(transform)}"
                + (f" ({len(steps)} steps)" if len(steps) > 1 else "")
            )
            self.info_text.setPlainText(repr(transform))

    def _on_context_menu(self, item: _NodeItem | _EdgeItem | None, global_pos: QtCore.QPoint) -> None:
        """Show the right-click menu for a node or an edge at ``global_pos``; nothing for empty canvas (``None``)."""
        if item is None:
            return
        menu = QtWidgets.QMenu(self)
        if isinstance(item, _NodeItem):
            name = item.name
            add_action(menu, f"Set '{name}' as movable", lambda: self.pairRequested.emit(name, self.session.fixed))
            add_action(menu, f"Set '{name}' as fixed", lambda: self.pairRequested.emit(self.session.movable, name))
            view_nodes = self.selected_nodes() if item.isSelected() else [name]
            action = add_action(
                menu,
                "View in napari..." if len(view_nodes) == 1 else f"View {len(view_nodes)} selected in napari...",
                lambda: self.viewRequested.emit(view_nodes),
            )
            action.setEnabled(any(n in self.session.graph.node_images for n in view_nodes))
        else:
            a, b = item.a, item.b
            add_action(menu, f"Align {a} -> {b}...", lambda: self.alignRequested.emit(a, b))
            add_action(menu, "Delete edge", lambda: self.deleteEdgeRequested.emit(a, b))
        menu.exec(global_pos)


def add_action(
    menu: QtWidgets.QMenu,
    text: str,
    slot: Callable[[], object],
    shortcut: QtGui.QKeySequence | QtGui.QKeySequence.StandardKey | str | None = None,
) -> QtGui.QAction:
    """Add an action calling ``slot()`` to a menu; returns the action.

    ``slot`` is called with no arguments: Qt's ``checked`` argument is dropped.
    """
    action = QtGui.QAction(text, menu)
    if shortcut is not None:
        action.setShortcut(QtGui.QKeySequence(shortcut))
    action.triggered.connect(lambda checked=False: slot())
    menu.addAction(action)
    return action

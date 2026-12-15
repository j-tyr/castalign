"""View for the interactive graph window: draws a graph session, turns clicks into requests.

- :class:`GraphWidget` draws a :class:`~castalign.graph_model.GraphSession`
  (positions from :mod:`castalign.graph_layout`) and emits *requests* as Qt
  signals.  It never changes the graph: the controller
  (:class:`castalign.graph_window.GraphWindow`, or later a napari dock) carries
  out the requests and calls :meth:`GraphWidget.refresh`.
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

from qtpy import QtCore, QtGui, QtWidgets

from . import graph_layout, graph_layouts, graph_views
from .graph import Graph
from .graph_layouts import stable
from .graph_model import GraphSession, PairInfo, PairStatus, pair_info
from .graph_views import ego, morph, rows
from .graph_views.display_panel import DisplayPanel
from .graph_views.edge_picking import EdgePicker
from .graph_views.minimap import GraphMinimap, attach_overlay
from .graph_views.walk_mode import WalkMode

SCALE = 140  # Pixels per unit of graph_layout.layout's node spacing
NODE_RADIUS = 16
FADED_OPACITY = 0.15  # Nodes and edges outside the focus, when faded rather than hidden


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


FOCUS_COLOUR = QtGui.QColor("#ffe082")  # Banner and canvas border while focused (experimental)

HELP_TEXT = (
    "Right-click a node to make it the movable or fixed node; right-click an edge to delete it. "
    "Click a node or edge for details. Scroll to zoom, drag to pan, Ctrl+click to select "
    "several nodes."
)


class _NodeItem(QtWidgets.QGraphicsEllipseItem):
    """A node: a circle centred on its position, with its name below.

    A collapsed ``Identity`` group (``members``: its nodes, named after the first) is drawn
    as a stack of circles, labelled with ``lead`` (default: the first member) and how many
    more there are, or with ``list_members``, all its members' names, ``lead`` first.
    """

    def __init__(self, name: str, members: tuple[str, ...] = (), lead: str | None = None, list_members: bool = False):
        super().__init__(-NODE_RADIUS, -NODE_RADIUS, 2 * NODE_RADIUS, 2 * NODE_RADIUS)
        self.name = name
        self.members = members or (name,)
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(2)
        group = len(self.members) > 1
        self.setToolTip("Same space:\n" + "\n".join(self.members) if group else name)
        text = f"{lead or name} (+{len(self.members) - 1})" if group else name
        if group and list_members:
            first = lead or name
            text = "\n".join([first, *(m for m in self.members if m != first)])
        self.label = QtWidgets.QGraphicsSimpleTextItem(text, self)
        font = self.label.font()
        font.setPointSizeF(10)
        self.label.setFont(font)
        self.label.setBrush(QtGui.QBrush(GraphColours.LABEL))
        rect = self.label.boundingRect()
        self.label.setPos(-rect.width() / 2, NODE_RADIUS + 2)

    def mark_focus(self) -> None:
        """Show this node as the focus: an amber halo behind it and a bold label (experimental)."""
        halo = QtWidgets.QGraphicsEllipseItem(
            -NODE_RADIUS - 9, -NODE_RADIUS - 9, 2 * NODE_RADIUS + 18, 2 * NODE_RADIUS + 18, self
        )
        halo.setBrush(QtGui.QBrush(FOCUS_COLOUR))
        halo.setPen(QtGui.QPen(QtGui.QColor("#ffb300"), 4))  # Darker amber, to stand out when zoomed out
        halo.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent)
        halo.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)  # Clicks go to the node
        font = self.label.font()
        font.setBold(True)
        self.label.setFont(font)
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
        if len(self.members) > 1:  # A stack: circles behind, up and to the right
            painter.setPen(self.pen())
            painter.setBrush(self.brush())
            for offset in (8, 4):
                painter.drawEllipse(self.rect().translated(offset, -offset))
        super().paint(painter, option, widget)

    def boundingRect(self) -> QtCore.QRectF:
        """Qt's area to repaint: includes a collapsed group's stack."""
        return super().boundingRect().adjusted(0, -10, 10, 0)


class _EdgeItem(QtWidgets.QGraphicsPathItem):
    """The edge between nodes ``a`` and ``b``, drawn along ``path``."""

    base_pen: QtGui.QPen  # Set when drawn; the pen to go back to when the edge is deselected
    ends: tuple[str, str]  # Set when drawn: the drawn nodes it joins
    label_box: QtWidgets.QGraphicsRectItem | None  # Set when drawn: its label's background, if any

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
    nodeClicked = QtCore.Signal(str)  # A plain left click (no drag, no modifier keys) on a drawn node

    def __init__(self, scene: QtWidgets.QGraphicsScene):
        super().__init__(scene)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QtGui.QBrush(GraphColours.CANVAS))
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # Repaint the whole view on any change: with Qt's default (only the areas items report),
        # antialiased text at some zooms leaves traces of old labels, e.g. after a walk step
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self._press: QtCore.QPoint | None = None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Note where a plain left click starts, for :attr:`nodeClicked`."""
        plain = event.button() == QtCore.Qt.MouseButton.LeftButton and not event.modifiers()
        self._press = event.position().toPoint() if plain else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Emit :attr:`nodeClicked` if a plain left click on a node ends where it started."""
        super().mouseReleaseEvent(event)
        pos, self._press = event.position().toPoint(), self._press
        if self._press is None or (pos - self._press).manhattanLength() > 4:
            return
        item = self.itemAt(pos)
        while item is not None and not isinstance(item, _NodeItem):
            item = item.parentItem()
        if item is not None:
            self.nodeClicked.emit(item.name)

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
    viewChanged = QtCore.Signal()  # Redrawn: e.g. the focus changed (experimental)

    def __init__(self, session: GraphSession, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.session = session
        self._graph_id: int | None = None  # id() of the graph drawn last, to fit the view to a new one
        self._nodes: dict[str, _NodeItem] = {}
        self._edges: dict[frozenset[str], _EdgeItem] = {}
        self.layouts = graph_layouts.available()  # {menu name: layout function}; experimental
        self.layout_name = next(iter(self.layouts))
        self.layout_settings = graph_layouts.settings()  # {menu name: settings}; experimental
        #: Values of layout settings the user changed, by layout name.  Experimental.
        self.layout_values: dict[str, dict[str, int]] = {}
        self._layout_key: tuple | None = None  # What the layout was computed for
        self._layout = graph_layout.Layout({}, ())
        #: Keep nodes where they are when the graph is edited (``graph_layouts.stable``), instead of
        #: laying the graph out again.  Experimental.
        self.keep_positions = False
        # With keep_positions: recent drawings by graph shape, so undo and discard go back to exactly
        # the drawing that shape had (oldest first; cleared when the layout is chosen again)
        self._drawings: dict[tuple, graph_layout.Layout] = {}
        self._updating = False  # True while refresh() rebuilds, so handlers ignore the signals it causes
        self._matches: set[str] = set()  # Nodes matching the search text
        self.view_options = graph_views.ViewOptions()  # Focus and collapsed groups; experimental
        self._fit_rect: QtCore.QRectF | None = None  # What fit() shows, if not the whole scene
        #: Lay out the nodes in focus on their own (``graph_views.ego``) while focused.  Experimental.
        self.lay_out_focus = False
        #: Milliseconds to move nodes to new places when the ego layout is drawn; 0 for no animation.
        self.morph_ms = 250
        self._morph: QtCore.QVariantAnimation | None = None
        self._ego_drawn = False  # The last drawing used the ego layout

        self.scene = QtWidgets.QGraphicsScene(self)
        self.scene.selectionChanged.connect(self._on_selection_changed)
        self.view = _GraphView(self.scene)
        self.minimap = GraphMinimap(self.view)  # Experimental: shows itself when zoomed in
        attach_overlay(self.minimap, self.view)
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
        self.focus_banner = QtWidgets.QFrame()  # Shown while focused, so it's clear not all is shown
        self.focus_banner.setStyleSheet(  # Buttons too: else macOS dark mode draws white text on the yellow
            f"QFrame {{ background: {FOCUS_COLOUR.name()}; }} QLabel {{ color: black; }}"
            " QPushButton { color: black; background: white; border: 1px solid #b8962e; border-radius: 4px;"
            " padding: 2px 10px; } QPushButton:hover { background: #fff8e1; }"
            " QPushButton:disabled { color: #9e9e9e; border-color: #d7c48a; }"
        )
        self.focus_banner_label = QtWidgets.QLabel()
        banner_button = QtWidgets.QPushButton("Show whole graph")
        banner_button.clicked.connect(lambda checked=False: self.set_view_options(focus=None))
        banner_layout = QtWidgets.QHBoxLayout(self.focus_banner)
        banner_layout.setContentsMargins(8, 4, 8, 4)
        banner_layout.addWidget(self.focus_banner_label, stretch=1)
        banner_layout.addWidget(banner_button)
        self.focus_banner.hide()
        self.walk = WalkMode(self)  # Experimental: adds its bar to the focus banner
        self.display = DisplayPanel(self)  # Experimental: layout, groups, focus and navigation options
        self.edge_picker = EdgePicker(self)  # Experimental: list a node's edges, click again for what's under
        panel_layout.insertWidget(2, self.display)  # After the search and the Pair box
        canvas = QtWidgets.QWidget()
        canvas_layout = QtWidgets.QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self.focus_banner)
        canvas_layout.addWidget(self.view)
        splitter.addWidget(canvas)
        panel_scroll = QtWidgets.QScrollArea()  # A short window scrolls the panel instead of squashing it
        panel_scroll.setWidget(panel)
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        panel_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel_scroll.setMinimumWidth(panel.minimumWidth() + panel_scroll.verticalScrollBar().sizeHint().width())
        panel_scroll.setMaximumWidth(panel.maximumWidth() + panel_scroll.verticalScrollBar().sizeHint().width())
        splitter.addWidget(panel_scroll)
        splitter.setStretchFactor(0, 1)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.refresh(session)

    # -- Drawing -----------------------------------------------------------------

    def refresh(self, session: GraphSession) -> None:
        """Redraw everything from ``session``.

        The layout is recomputed only if the nodes, edges, chosen pair or
        layout changed, and the view is fitted only when ``session`` holds a different graph object.
        Selected nodes stay selected.
        """
        self.session = session
        graph = session.graph
        selected = set(self.selected_nodes())
        new_graph = id(graph) != self._graph_id
        self._graph_id = id(graph)
        key = (self.layout_name, _graph_shape(graph), session.movable, session.fixed)
        if key != self._layout_key:
            # Previous positions even for a new graph object: after Discard it's the same graph
            old = self._layout_key
            if self.keep_positions and old is not None and old[0] == self.layout_name and self._layout.positions:
                if key[1] != old[1]:  # Edited: update; a new pair alone changes nothing
                    self._drawings[old[1]] = self._layout
                    if key[1] in self._drawings:  # e.g. undo: back to how this shape was drawn
                        self._layout = self._drawings[key[1]]
                    else:
                        self._layout = stable.update(graph, self._layout.positions, old[1][1])
                    while len(self._drawings) > 100:
                        del self._drawings[next(iter(self._drawings))]
            else:
                hints = graph_layouts.LayoutHints(
                    self._layout.positions,
                    session.movable,
                    session.fixed,
                    self.layout_values.get(self.layout_name, {}),
                )
                self._layout = rows.tidy_layout(graph, self.layouts[self.layout_name](graph, hints))  # Experimental
            self._layout_key = key
        if self.view_options.focus not in graph.nodes:  # e.g. another file was opened
            self.view_options = dataclasses.replace(self.view_options, focus=None)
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

    def set_layout(self, name: str) -> None:
        """Lay the graph out from scratch with the layout called ``name`` (a key of :attr:`layouts`)."""
        self.layout_name = name
        self._redo_layout()

    def set_layout_setting(self, name: str, value: int) -> None:
        """Change a setting of the current layout and lay the graph out again from scratch."""
        self.layout_values.setdefault(self.layout_name, {})[name] = value
        self._redo_layout()

    def _redo_layout(self) -> None:
        self._layout_key = None  # From scratch, even with keep_positions
        self._drawings.clear()
        self.refresh(self.session)
        self.fit()

    def set_view_options(self, **changes: Any) -> None:
        """Change what is shown (fields of :class:`castalign.graph_views.ViewOptions`), redraw and fit."""
        self.view_options = dataclasses.replace(self.view_options, **changes)
        self.refresh(self.session)
        self.fit()

    def focus_selected(self) -> None:
        """Focus on the first selected node, if any."""
        nodes = self.selected_nodes()
        if nodes:
            self.set_view_options(focus=nodes[0])

    def fit(self) -> None:
        """Zoom to show the whole graph, or the nodes in focus."""
        rect = self._fit_rect if self._fit_rect is not None else self.scene.sceneRect()
        self.view.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        if self.view.transform().m11() > 1.5:  # Don't blow small graphs up
            self.view.resetTransform()
            self.view.scale(1.5, 1.5)

    def _draw(self, graph: Graph, selected: set[str]) -> None:
        """Rebuild the scene: edges with their labels, then nodes, selecting the nodes in ``selected``."""
        old = morph.old_positions(self._nodes)
        if self._morph is not None:
            self._morph.stop()
            self._morph = None
        self.scene.clear()
        self._nodes, self._edges = {}, {}
        info = pair_info(graph, self.session.movable, self.session.fixed)
        keep = {n for n in (self.session.movable, self.session.fixed) if n is not None} | set(info.route)
        use_ego = self.lay_out_focus and self.view_options.focus is not None
        if use_ego:
            display = ego.build_ego_display(graph, self.view_options, keep)
        else:
            display = graph_views.build_display(graph, self._layout, self.view_options, keep)
        self.display.update_from(display, len(graph.nodes))
        focused = self.view_options.focus is not None
        self.focus_banner.setVisible(focused)
        self.view.setStyleSheet(f"border: 3px solid {FOCUS_COLOUR.name()}" if focused else "")
        if focused:
            self.focus_banner_label.setText(
                f"Focused on <b>{self.view_options.focus}</b>: showing {len(display.shown)} of {len(graph.nodes)} nodes"
            )
        self.viewChanged.emit()
        positions = {n: (x * SCALE, -y * SCALE) for n, (x, y) in display.positions.items()}
        route = set(zip(info.route, info.route[1:]))
        route = route | {(b, a) for a, b in route}
        label_font = QtGui.QFont()
        label_font.setPointSizeF(8.5)
        for drawn_a, drawn_b, a, b in display.edges:
            transform = graph.edges[a][b]
            (x1, y1), (x2, y2) = positions[drawn_a], positions[drawn_b]
            opacity = FADED_OPACITY if {drawn_a, drawn_b} & display.faded else 1.0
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
            item.setOpacity(opacity)
            item.ends, item.label_box = (drawn_a, drawn_b), None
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
                background.setOpacity(opacity)
                item.label_box = background
        for name, members in display.members.items():
            pair = [n for n in (self.session.movable, self.session.fixed) if n in members]
            item = _NodeItem(  # Label a group by its pair member
                name, members, lead=pair[0] if pair else None, list_members=self.view_options.list_members
            )
            item.setPos(*positions[name])
            self.scene.addItem(item)
            self._nodes[name] = item
            item.setSelected(any(m in selected for m in members))
            if self.view_options.focus in members:
                item.mark_focus()
            if name in display.faded:
                item.setOpacity(FADED_OPACITY)
        self._style_nodes()
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-40, -40, 40, 40))
        self._fit_rect = None
        if display.faded:  # Fit to the nodes in focus
            rect = QtCore.QRectF()
            for name, item in self._nodes.items():
                if name not in display.faded:
                    rect |= item.sceneBoundingRect() | item.label.sceneBoundingRect()
            self._fit_rect = rect.adjusted(-40, -40, 40, 40)
        if self.morph_ms and (use_ego or self._ego_drawn):
            self._morph = morph.start(self._nodes, self._edges.values(), old, self.morph_ms)
        self._ego_drawn = use_ego

    def _style_nodes(self) -> None:
        """Colour nodes and edges for the pair, images, selection and search matches."""
        graph = self.session.graph
        matches = self._matches
        for name, item in self._nodes.items():
            members = item.members  # Several for a collapsed group: coloured for any of them
            if self.session.movable in members:
                fill = GraphColours.MOVABLE
            elif self.session.fixed in members:
                fill = GraphColours.FIXED
            elif any(m in graph.node_images for m in members):
                fill = GraphColours.IMAGE_FILL
            else:
                fill = GraphColours.NO_IMAGE_FILL
            item.setBrush(QtGui.QBrush(fill))
            if item.isSelected():
                pen = QtGui.QPen(GraphColours.SELECTED, 4)
            elif matches.intersection(members):
                pen = QtGui.QPen(GraphColours.MATCH, 5)
            else:
                pen = QtGui.QPen(GraphColours.NODE_OUTLINE, 1.5)
            if not any(m in graph.node_images for m in members):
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
        """Names of the selected nodes (all members of a selected collapsed group), in graph order."""
        selected = {m for item in self._nodes.values() if item.isSelected() for m in item.members}
        return [name for name in self.session.graph.nodes if name in selected]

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
        drawn = [m for item in self._nodes.values() for m in item.members]
        previous, self._matches = self._matches, {n for n in drawn if text and text in n.lower()}
        self._style_nodes()
        if self._matches and self._matches != previous:
            self.view.centerOn(next(i for i in self._nodes.values() if self._matches.intersection(i.members)))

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
        if isinstance(item, _NodeItem) and len(item.members) > 1:
            lines = [f"{m} ({'image' if m in graph.node_images else 'no image'})" for m in item.members]
            self.info_title.setText(f"Group of {len(item.members)} nodes in the same space (Identity edges)")
            self.info_text.setPlainText("\n".join(lines))
        elif isinstance(item, _NodeItem):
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
            if len(item.members) > 1:  # A collapsed group: choose a member
                movable_menu, fixed_menu = menu.addMenu("Set as movable"), menu.addMenu("Set as fixed")
                for m in item.members:
                    add_action(movable_menu, m, functools.partial(self.pairRequested.emit, m, self.session.fixed))
                    add_action(fixed_menu, m, functools.partial(self.pairRequested.emit, self.session.movable, m))
            else:
                add_action(menu, f"Set '{name}' as movable", lambda: self.pairRequested.emit(name, self.session.fixed))
                add_action(menu, f"Set '{name}' as fixed", lambda: self.pairRequested.emit(self.session.movable, name))
            view_nodes = self.selected_nodes() if item.isSelected() else list(item.members)
            which = "selected" if item.isSelected() else "nodes"
            action = add_action(
                menu,
                "View in napari..." if len(view_nodes) == 1 else f"View {len(view_nodes)} {which} in napari...",
                lambda: self.viewRequested.emit(view_nodes),
            )
            action.setEnabled(any(n in self.session.graph.node_images for n in view_nodes))
            menu.addSeparator()
            add_action(
                menu,
                "Focus on this group" if len(item.members) > 1 else "Focus on this node",
                lambda: self.set_view_options(focus=name),
            )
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

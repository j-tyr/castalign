"""An overview of the whole graph that shows, and moves, the part the main view shows.

Experimental.  :class:`GraphMinimap` shows the main view's scene (the same items, not a
copy), scaled to fit, with the main view's visible area outlined; clicking or dragging
in it centres the main view there.  Scaled down that far, nodes and edges would be too
thin to see, so it also draws each edge as a 1-pixel line and each node as a dot.  :func:`attach_overlay` places it in a corner of the
main view.
"""

from qtpy import QtCore, QtGui, QtWidgets

OUTLINE = QtGui.QColor("#1e88e5")
BACKGROUND = QtGui.QColor("#f5f5f5")
DOT_RADIUS = 2.5  # Pixels
IDLE_OPACITY = 0.6  # While the mouse isn't over the minimap


class GraphMinimap(QtWidgets.QGraphicsView):
    """A small overview of ``main_view``'s scene with the area it shows outlined.

    Parameters
    ----------
    main_view : QtWidgets.QGraphicsView
        The view to follow and move.  Its scene is shown, not copied.
    parent : QtWidgets.QWidget, optional
        Parent widget.
    """

    def __init__(self, main_view: QtWidgets.QGraphicsView, parent: QtWidgets.QWidget | None = None):
        super().__init__(main_view.scene(), parent)
        self.main_view = main_view
        #: Hide while the main view shows the whole scene.
        self.auto_hide = True
        self._active = True  # False when switched off: stays hidden
        self._visible_rect = QtCore.QRectF()  # The main view's visible area, in scene coordinates
        self.setInteractive(False)  # No selection, hover or menus
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QtGui.QBrush(BACKGROUND))
        self.setCacheMode(QtWidgets.QGraphicsView.CacheModeFlag.CacheBackground)  # The sketch of the graph
        # Its own style sheet, so a border set on the main view doesn't apply to it
        self.setStyleSheet("QGraphicsView { border: 1px solid #9e9e9e; }")
        self.setFixedSize(200, 150)
        self.viewport().setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Overview: click or drag to move the view")
        self._opacity = QtWidgets.QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(IDLE_OPACITY)
        self.setGraphicsEffect(self._opacity)

        for bar in (main_view.horizontalScrollBar(), main_view.verticalScrollBar()):
            bar.valueChanged.connect(self.update_viewport)
            bar.rangeChanged.connect(self.update_viewport)
        main_view.viewport().installEventFilter(self)
        self.scene().sceneRectChanged.connect(self._refit)
        self.scene().changed.connect(self._on_scene_changed)

    @property
    def active(self) -> bool:
        """Whether the minimap is switched on (it may still be hidden, see :attr:`auto_hide`)."""
        return self._active

    def set_active(self, active: bool) -> None:
        """Switch the minimap on or off.  When on, it may still hide itself (see :attr:`auto_hide`)."""
        self._active = active
        self.update_viewport()

    def update_viewport(self) -> None:
        """Outline the main view's visible area again, and show or hide the minimap."""
        main = self.main_view
        rect = main.mapToScene(main.viewport().rect()).boundingRect()
        whole = rect.adjusted(-1, -1, 1, 1).contains(self.sceneRect())
        if self.parentWidget() is not None:  # Never pop up as a window of its own
            self.setVisible(self._active and not (self.auto_hide and whole))
        if rect != self._visible_rect:
            self._visible_rect = rect
            self.viewport().update()

    def _refit(self) -> None:
        """Scale the whole scene to fit the minimap."""
        self.fitInView(self.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        self.resetCachedContent()
        self.update_viewport()

    def _on_scene_changed(self) -> None:
        """Redraw the sketch of the graph."""
        self.resetCachedContent()
        self.update_viewport()

    def _centre_main_view(self, pos: QtCore.QPoint) -> None:
        """Centre the main view on the scene point under ``pos`` (in minimap viewport coordinates)."""
        self.main_view.centerOn(self.mapToScene(pos))

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Follow the main view's viewport: resizes, and repaints (which also follow zooming)."""
        if event.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Paint):
            rect = self.main_view.mapToScene(self.main_view.viewport().rect()).boundingRect()
            if rect != self._visible_rect:
                QtCore.QTimer.singleShot(0, self.update_viewport)  # Not while the main view paints
        return False

    def drawBackground(self, painter: QtGui.QPainter, rect: QtCore.QRectF) -> None:
        """Draw the background, with each path item (edge) as a thin line and each ellipse item (node) as a dot."""
        super().drawBackground(painter, rect)
        radius = DOT_RADIUS / max(self.transform().m11(), 1e-9)  # In scene units
        painter.save()
        for item in reversed(self.scene().items()):  # Bottom first
            if not item.isVisible() or item.parentItem() is not None:
                continue
            painter.setOpacity(item.effectiveOpacity())
            if isinstance(item, QtWidgets.QGraphicsPathItem):
                pen = QtGui.QPen(item.pen().color(), 1)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawPath(item.mapToScene(item.path()))
            elif isinstance(item, QtWidgets.QGraphicsEllipseItem):
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(item.pen().color())
                painter.drawEllipse(item.sceneBoundingRect().center(), radius, radius)
        painter.restore()

    def drawForeground(self, painter: QtGui.QPainter, rect: QtCore.QRectF) -> None:
        """Draw the outline of the main view's visible area."""
        pen = QtGui.QPen(OUTLINE, 2)
        pen.setCosmetic(True)  # 2 pixels whatever the scale
        painter.setPen(pen)
        fill = QtGui.QColor(OUTLINE)
        fill.setAlpha(40)
        painter.setBrush(fill)
        painter.drawRect(self._visible_rect.intersected(self.sceneRect()))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Refit when resized."""
        super().resizeEvent(event)
        self._refit()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Refit when shown: a hidden view may have been fitted to a stale size."""
        super().showEvent(event)
        self.fitInView(self.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Centre the main view where clicked."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._centre_main_view(event.position().toPoint())
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Follow a drag with the left button."""
        if event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self._centre_main_view(event.position().toPoint())
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Ignore: a click is handled when pressed."""
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Treat as a click."""
        self.mousePressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Ignore the wheel: the minimap always shows the whole scene."""
        event.accept()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        """No menu, and don't pass the right-click on to the main view."""
        event.accept()

    def enterEvent(self, event: QtCore.QEvent) -> None:
        """Opaque while the mouse is over it."""
        self._opacity.setOpacity(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Semi-transparent again."""
        self._opacity.setOpacity(IDLE_OPACITY)
        super().leaveEvent(event)


class _CornerKeeper(QtCore.QObject):
    """Keeps a widget in a corner of a view's viewport when the view is resized."""

    def __init__(self, widget: QtWidgets.QWidget, view: QtWidgets.QAbstractScrollArea, corner: str, margin: int):
        super().__init__(widget)
        self.widget, self.view, self.corner, self.margin = widget, view, corner, margin
        view.installEventFilter(self)
        view.viewport().installEventFilter(self)  # Resized after the view, and when scroll bars come and go
        self.place()

    def place(self) -> None:
        """Move the widget into its corner of the viewport."""
        area = self.view.viewport().geometry()  # In the view's coordinates: inside its frame and scroll bars
        size, m = self.widget.size(), self.margin
        x = area.right() - size.width() - m + 1 if self.corner.endswith("right") else area.left() + m
        y = area.bottom() - size.height() - m + 1 if self.corner.startswith("bottom") else area.top() + m
        self.widget.move(x, y)
        self.widget.raise_()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Place the widget again when the view or its viewport is resized, or the view is shown."""
        if event.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Show, QtCore.QEvent.Type.LayoutRequest):
            self.place()
        return False


def attach_overlay(
    minimap: QtWidgets.QWidget, main_view: QtWidgets.QAbstractScrollArea, corner: str = "bottom-right", margin: int = 8
) -> None:
    """Show ``minimap`` over a corner of ``main_view``, and keep it there when the view is resized.

    Parameters
    ----------
    minimap : QtWidgets.QWidget
        The widget to place, usually a :class:`GraphMinimap`.  It becomes a child of
        ``main_view`` (not of its viewport, whose children move when it scrolls).
    main_view : QtWidgets.QAbstractScrollArea
        The view to place it over.
    corner : str
        ``"top-left"``, ``"top-right"``, ``"bottom-left"`` or ``"bottom-right"``.
    margin : int
        Gap from the edges of the viewport, in pixels.
    """
    if corner not in ("top-left", "top-right", "bottom-left", "bottom-right"):
        raise ValueError(f"Unknown corner: '{corner}'")
    minimap.setParent(main_view)
    _CornerKeeper(minimap, main_view, corner, margin)
    if isinstance(minimap, GraphMinimap):
        minimap.update_viewport()

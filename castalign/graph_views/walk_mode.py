"""Walk mode for the graph window: click a node to move the focus there, with Back, Forward and a trail.

While walking, the view is always focused and the focus laid out on its own
(:mod:`.ego`).  ``Identity`` groups start collapsed and nodes outside the focus
faded, but both can be changed while walking.  Leaving restores the view as it
was before walking.
"""

import dataclasses
import html
from typing import TYPE_CHECKING

from qtpy import QtCore, QtWidgets

from . import ViewOptions
from .walk import WalkHistory, start_node

if TYPE_CHECKING:
    from ..graph_view import GraphWidget


class WalkMode(QtCore.QObject):
    """Walks a :class:`~castalign.graph_view.GraphWidget`: adds Back, Forward and a trail to its focus banner.

    Parameters
    ----------
    widget : castalign.graph_view.GraphWidget
        The view to walk.

    Signals
    -------
    changed()
        Walk mode was turned on or off, or the walk moved.
    """

    changed = QtCore.Signal()

    def __init__(self, widget: "GraphWidget"):
        super().__init__(widget)
        self.widget = widget
        #: The walk so far, or ``None`` when not walking.
        self.history: WalkHistory | None = None
        self._saved: tuple[ViewOptions, bool] | None = None  # View options and ego layout before walking
        self.back_button = QtWidgets.QPushButton("<")
        self.back_button.setToolTip("Back (Alt+Left)")
        self.back_button.clicked.connect(lambda checked=False: self.back())
        self.forward_button = QtWidgets.QPushButton(">")
        self.forward_button.setToolTip("Forward (Alt+Right)")
        self.forward_button.clicked.connect(lambda checked=False: self.forward())
        for button in (self.back_button, self.forward_button):
            button.setFixedWidth(28)
        self.trail = QtWidgets.QLabel()
        self.trail.setToolTip("Nodes visited: click one to go back to it")
        self.trail.linkActivated.connect(lambda link: self.go(int(link)))
        self.bar = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.bar)
        row.setContentsMargins(0, 0, 12, 0)
        row.addWidget(QtWidgets.QLabel("<b>Walk:</b>"))
        row.addWidget(self.back_button)
        row.addWidget(self.forward_button)
        row.addWidget(self.trail)
        self.bar.setSizePolicy(QtWidgets.QSizePolicy.Policy.Minimum, QtWidgets.QSizePolicy.Policy.Preferred)
        self.bar.hide()
        banner = widget.focus_banner.layout()
        assert isinstance(banner, QtWidgets.QBoxLayout)
        banner.insertWidget(0, self.bar)
        widget.view.nodeClicked.connect(self._on_node_clicked)
        widget.viewChanged.connect(self._on_view_changed)

    @property
    def active(self) -> bool:
        """``True`` while walking."""
        return self.history is not None

    def set_active(self, on: bool) -> None:
        """Start walking (from the selected node, else the fixed node, else the best connected) or stop."""
        if on == self.active:
            return
        widget = self.widget
        if not on:
            assert self._saved is not None
            options, ego = self._saved
            self.history, self._saved = None, None
            widget.lay_out_focus = ego
            widget.set_view_options(**dataclasses.asdict(options))
            self.changed.emit()
            return
        session = widget.session
        start = start_node(session.graph, widget.selected_nodes(), session.fixed)
        if start is None:
            return
        self._saved = (widget.view_options, widget.lay_out_focus)
        self.history = WalkHistory(start)
        widget.lay_out_focus = True
        widget.set_view_options(focus=start, fade=True, collapse=True)
        self.changed.emit()

    def step(self, node: str) -> None:
        """Move the focus to ``node``."""
        if self.history is not None:
            self.history.visit(node)
            self._show()

    def back(self) -> None:
        """Go back to the previous node."""
        if self.history is not None and self.history.can_go_back:
            self.history.back()
            self._show()

    def forward(self) -> None:
        """Go forward again, after going back."""
        if self.history is not None and self.history.can_go_forward:
            self.history.forward()
            self._show()

    def go(self, index: int) -> None:
        """Go to the visited node at ``index`` in the history."""
        if self.history is not None:
            self.history.go(index)
            self._show()

    def _show(self) -> None:
        assert self.history is not None
        self.widget.set_view_options(focus=self.history.current)
        self.changed.emit()

    def _on_node_clicked(self, name: str) -> None:
        """Step to a clicked node other than the focus (after the click is handled: stepping redraws)."""
        if self.history is None:
            return
        item = self.widget._nodes.get(name)
        if item is not None and self.widget.view_options.focus not in item.members:
            QtCore.QTimer.singleShot(0, lambda: self.step(name))

    def _on_view_changed(self) -> None:
        """Follow focus changes made elsewhere (e.g. a node's menu); stop walking if the focus is gone."""
        history = self.history
        self.bar.setVisible(history is not None)
        if history is None:
            return
        focus = self.widget.view_options.focus
        if focus is None:  # e.g. Show whole graph, or another file: stop, once the redraw is done
            QtCore.QTimer.singleShot(0, self._stop_without_focus)
            return
        if focus != history.current:
            history.visit(focus)
            self.changed.emit()
        self.back_button.setEnabled(history.can_go_back)
        self.forward_button.setEnabled(history.can_go_forward)
        shown = history.recent()
        crumbs = []
        for i in shown:
            name = html.escape(history.entries[i])
            if i == history.index:
                crumbs.append(f"<b>{name}</b>")
            else:
                colour = "#5d4037" if i < history.index else "#9e9e9e"  # Ahead: greyed
                crumbs.append(f'<a href="{i}" style="color: {colour}">{name}</a>')
        more_before = "... &gt; " if shown.start > 0 else ""
        more_after = " &gt; ..." if shown.stop < len(history.entries) else ""
        self.trail.setText(more_before + " &gt; ".join(crumbs) + more_after)
        for layout in (self.bar.layout(), self.widget.focus_banner.layout()):  # Make room for the trail now
            assert layout is not None
            layout.activate()

    def _stop_without_focus(self) -> None:
        if self.history is not None and self.widget.view_options.focus is None:
            assert self._saved is not None
            self._saved = (dataclasses.replace(self._saved[0], focus=None), self._saved[1])
            self.set_active(False)

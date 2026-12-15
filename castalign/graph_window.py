"""Interactive graph window: view a graph, choose pairs to align, delete edges, save.

Run it with ``castalign graph my_graph.db`` (see :mod:`castalign.cli`) or
:func:`run`.

:class:`GraphWindow` is the controller: it carries out the requests of its
:class:`~castalign.graph_view.GraphWidget` (the view) through a
:class:`~castalign.graph_model.GraphSession` (the model), runs
:func:`castalign.gui.align_interactive`, saves, and refreshes the view after
each action.  It is also the top-level window (menus, title, status bar).
"""

import os
import sys
from typing import TYPE_CHECKING

from qtpy import QtCore, QtGui, QtWidgets

from .graph import Graph
from .graph_model import GraphSession, PairStatus, pair_info
from .graph_view import GraphWidget, add_action

if TYPE_CHECKING:
    from .gui import GraphViewer  # Imports napari, so only for type checking


class GraphWindow(QtWidgets.QMainWindow):
    """Main window and controller: carries out a :class:`GraphWidget`'s requests on a :class:`GraphSession`.

    Parameters
    ----------
    session : castalign.graph_model.GraphSession
        The graph to work on.
    """

    def __init__(self, session: GraphSession):
        super().__init__()
        self.session = session
        self._viewers: list[GraphViewer] = []  # Keep open napari viewers alive
        self._aligning = False  # True while an alignment window is open
        self.widget = GraphWidget(session, self)
        self.setCentralWidget(self.widget)
        self.widget.pairRequested.connect(self.set_pair)
        self.widget.alignRequested.connect(self.align)
        self.widget.deleteEdgeRequested.connect(self.delete_edge)
        self.widget.viewRequested.connect(self.view_nodes)
        self.legacy_label = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.legacy_label)

        keys = QtGui.QKeySequence.StandardKey
        file_menu = self.menuBar().addMenu("&File")
        add_action(file_menu, "&Open...", lambda: self.open_file(), keys.Open)
        add_action(file_menu, "&Save", self.save, keys.Save)
        add_action(file_menu, "Save &As...", self.save_as, keys.SaveAs)
        self.discard_action = add_action(file_menu, "&Discard changes...", self.discard)
        file_menu.addSeparator()
        add_action(file_menu, "&Quit", self.close, keys.Quit)
        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = add_action(edit_menu, "&Undo", self.undo, keys.Undo)
        view_menu = self.menuBar().addMenu("&View")
        add_action(view_menu, "&Fit graph to window", self.widget.fit, QtGui.QKeySequence("F"))
        add_action(view_menu, "Find &node...", self.widget.search.setFocus, keys.Find)
        # Experimental: other display options are in the side panel's Display box (graph_views.display_panel)
        view_menu.addSeparator()
        add_action(view_menu, "F&ocus on selected node", self.widget.focus_selected)
        walk = self.widget.walk
        self.back_action = add_action(view_menu, "&Back", walk.back, QtGui.QKeySequence("Alt+Left"))
        self.forward_action = add_action(view_menu, "Forw&ard", walk.forward, QtGui.QKeySequence("Alt+Right"))
        walk.changed.connect(self._update_walk_actions)

        self.resize(1200, 800)
        self.refresh()
        self._update_walk_actions()

    # -- State -------------------------------------------------------------------

    def refresh(self) -> None:
        """Redraw the view and update the title and menus."""
        graph = self.session.graph
        name = os.path.basename(graph.filename) if graph.filename else "Untitled"
        self.setWindowTitle(f"{'*' if graph.has_unsaved_changes else ''}{name} - CASTalign graph")
        self.undo_action.setEnabled(self.session.history.can_undo)
        self.discard_action.setEnabled(graph.filename is not None and graph.has_unsaved_changes)
        self.legacy_label.setText("Older .npz file: saving writes a new .db file beside it." if _is_npz(graph) else "")
        self.widget.refresh(self.session)

    def _update_walk_actions(self) -> None:
        """Enable View > Back and Forward only when the walk can go that way."""
        history = self.widget.walk.history
        self.back_action.setEnabled(history is not None and history.can_go_back)
        self.forward_action.setEnabled(history is not None and history.can_go_forward)

    # -- Requests from the widget -------------------------------------------------

    def set_pair(self, movable: str | None, fixed: str | None) -> None:
        """Choose the movable and fixed nodes (``None`` for not chosen)."""
        self.session.movable = movable
        self.session.fixed = fixed
        self.refresh()

    def align(self, movable: str, fixed: str) -> None:
        """Align a pair with :func:`castalign.gui.align_interactive`.

        Parameters
        ----------
        movable, fixed : str
            The pair to align, which becomes the chosen pair.
        """
        session = self.session
        if (movable, fixed) != (session.movable, session.fixed):
            self.set_pair(movable, fixed)
        info = pair_info(session.graph, movable, fixed)
        if not info.can_align or info.status == PairStatus.CONNECTED:  # The view explains why
            return
        from .gui import align_interactive  # Imports napari, so only when needed

        self.setEnabled(False)  # Nested event loops still deliver events to this window
        self._aligning = True  # The window manager can still close it: see closeEvent
        self.statusBar().showMessage(f"Aligning {movable} -> {fixed}...")
        try:
            # Starts from the graph's current transform for the pair, if any
            result = align_interactive(movable, fixed, graph=session.graph, write_to_graph=False)
        except Exception as e:  # noqa: BLE001  Show any failure instead of losing the window
            self.statusBar().clearMessage()
            QtWidgets.QMessageBox.critical(self, "Alignment failed", f"{type(e).__name__}: {e}")
            return
        finally:
            self._aligning = False
            self.setEnabled(True)
            self.raise_()
            self.activateWindow()
        if result is None:
            self.statusBar().showMessage("Alignment closed without changes.", 5000)
        elif session.graph.edges[movable].get(fixed) == result:
            self.statusBar().showMessage(f"The alignment {movable} -> {fixed} is unchanged.", 5000)
        else:
            session.apply_alignment(movable, fixed, result)
            self.statusBar().showMessage(f"Applied the alignment {movable} -> {fixed}. Undo with Ctrl+Z.", 8000)
        self.refresh()

    def delete_edge(self, a: str, b: str) -> None:
        """Delete the edge between ``a`` and ``b`` (undoable, so without asking first)."""
        self.session.delete_edge(a, b)
        self.statusBar().showMessage(f"Deleted the edge {a} - {b}. Undo with Ctrl+Z.", 8000)
        self.refresh()

    def view_nodes(self, nodes: list[str]) -> None:
        """Open nodes together in napari, in the coordinate space of one of them.

        ``nodes`` are distinct node names, in display order; those without an image are
        skipped. A single node is shown in its own space. For several, the user picks the
        space, starting from the fixed node if it is among them, otherwise the first.
        """
        from . import utils
        from .gui import GraphViewer

        graph = self.session.graph
        # A selection can include nodes without an image; napari can only show the others.
        skipped = [n for n in nodes if n not in graph.node_images]
        nodes = [n for n in nodes if n in graph.node_images]
        if not nodes:  # The view disables viewing then; this guards other callers
            return
        if skipped:
            self.statusBar().showMessage(f"Not shown (no image): {', '.join(skipped)}", 8000)
        space = nodes[0]
        if len(nodes) > 1:
            current = nodes.index(self.session.fixed) if self.session.fixed in nodes else 0
            space, ok = QtWidgets.QInputDialog.getItem(
                self, "View in napari", "Show in the coordinate space of:", nodes, current, False
            )
            if not ok:
                return
        try:
            viewer = GraphViewer(graph, space=space)
            for node in nodes:
                if utils.image_is_label(graph.get_image(node)):
                    viewer.add_labels(node, name=node)
                else:
                    viewer.add_image(node, name=node, blending="additive")
        except Exception as e:  # noqa: BLE001  e.g. no route between the nodes, or a missing image
            QtWidgets.QMessageBox.critical(self, "Couldn't open napari", f"{type(e).__name__}: {e}")
            return
        self._viewers.append(viewer)

    def undo(self) -> None:
        """Undo the most recent edge change."""
        if not self.session.history.can_undo:
            return
        a, b = self.session.history.undo()
        self.statusBar().showMessage(f"Undid the change to {a} - {b}.", 5000)
        self.refresh()

    # -- Files -------------------------------------------------------------------

    def save(self) -> bool:
        """Save to the graph's file.  Returns ``True`` if saved."""
        graph = self.session.graph
        if not graph.filename:
            return self.save_as()
        if _is_npz(graph):
            target = os.path.splitext(graph.filename)[0] + ".db"  # Where Graph.save puts it
            answer = QtWidgets.QMessageBox.question(
                self,
                "Save in the current format",
                f"This graph was loaded from an older .npz file. It will be saved as\n{target}\n"
                "in the current format. The .npz file is not changed.",
                QtWidgets.QMessageBox.StandardButton.Save | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Save:
                return False
        return self._save_to(None, overwrite=False)

    def save_as(self) -> bool:
        """Save to a new file.  Returns ``True`` if saved."""
        graph = self.session.graph
        start = graph.filename or ""
        if _is_npz(graph):  # Can only be saved as .db
            start = os.path.splitext(start)[0] + ".db"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save graph as", start, "Graph files (*.db)")
        if not path:
            return False
        if not path.endswith(".db") and "." not in os.path.basename(path):
            path += ".db"  # The dialog didn't ask about this name
            return self._save_to(path, overwrite=False)
        return self._save_to(path, overwrite=True)  # The file dialog has already asked about replacing it

    def _save_to(self, path: str | None, overwrite: bool) -> bool:
        """Save to ``path`` (``None``: the graph's own file), asking before replacing another file unless ``overwrite``.

        Returns ``True`` if saved.
        """
        graph = self.session.graph
        try:
            graph.save(path, overwrite=overwrite)
        except FileExistsError as e:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Replace file?",
                f"{e.filename} already exists. Replace it?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
            return self._save_to(path, overwrite=True)
        except Exception as e:  # noqa: BLE001  Report, don't lose the window
            QtWidgets.QMessageBox.critical(self, "Couldn't save", f"{type(e).__name__}: {e}")
            return False
        self.statusBar().showMessage(f"Saved {graph.filename}.", 5000)
        self.refresh()
        return True

    def discard(self) -> None:
        """Throw away unsaved changes by reloading the file."""
        answer = QtWidgets.QMessageBox.question(
            self,
            "Discard changes",
            "Discard all unsaved changes and reload the file?",
            QtWidgets.QMessageBox.StandardButton.Discard | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Discard:
            return
        self.session.discard()
        self.statusBar().showMessage("Changes discarded.", 5000)
        self.refresh()

    def _ok_to_leave(self) -> bool:
        """Ask about unsaved changes; ``True`` if it's OK to close or open another file."""
        if not self.session.graph.has_unsaved_changes:
            return True
        answer = QtWidgets.QMessageBox.question(
            self,
            "Unsaved changes",
            "The graph has unsaved changes. Save them?",
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Save,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QtWidgets.QMessageBox.StandardButton.Discard

    def open_file(self, path: str | None = None) -> None:
        """Open another graph file, asking about unsaved changes first.  If ``path`` is ``None``, a file dialog asks."""
        if not self._ok_to_leave():
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open graph", "", "Graph files (*.db *.npz)")
            if not path:
                return
        try:
            session = GraphSession(Graph.load(path))
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Couldn't open", f"{type(e).__name__}: {e}")
            return
        self.session = session
        self.refresh()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Fit the graph to the view when the window is first shown, once the view has its real size."""
        super().showEvent(event)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            QtCore.QTimer.singleShot(0, self.widget.fit)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Close only if no alignment is open and there are no unsaved changes, or the user saves or discards them."""
        if self._aligning:
            self.statusBar().showMessage("Close the alignment window first.", 5000)
            event.ignore()
        elif self._ok_to_leave():
            event.accept()
        else:
            event.ignore()


def _is_npz(graph: Graph) -> bool:
    """``True`` if the graph was loaded from an older ``.npz`` file (and not saved since)."""
    return bool(graph.filename) and graph.filename.endswith(".npz")


_open_windows: list[GraphWindow] = []  # Windows run() opened inside an already-running Qt app, kept alive


def run(path: str | None = None) -> int:
    """Open the graph window on a graph file.

    Parameters
    ----------
    path : str or None, optional
        ``.db`` (or legacy ``.npz``) file.  If ``None``, a file dialog asks.

    Returns
    -------
    int
        Exit code: 0, or 1 if no file was opened.  If a Qt application is
        already running (e.g. IPython with ``%gui qt``), returns as soon as the
        window is shown.
    """
    app = QtWidgets.QApplication.instance()
    created = app is None
    if created:
        app = QtWidgets.QApplication(sys.argv)
        app.setApplicationName("CASTalign")
    if not path:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(None, "Open graph", "", "Graph files (*.db *.npz)")
        if not path:
            return 1
    try:
        session = GraphSession(Graph.load(path))
    except Exception as e:  # noqa: BLE001
        QtWidgets.QMessageBox.critical(None, "Couldn't open", f"{type(e).__name__}: {e}")
        return 1
    window = GraphWindow(session)
    window.show()
    if not created:
        _open_windows.append(window)
        return 0
    return app.exec()

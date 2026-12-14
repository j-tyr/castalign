"""Ask before a napari viewer's window closes with unapplied changes.

Used by :func:`castalign.gui.alignment_gui`, which opens a napari viewer for
each edit and returns when it closes.  napari has no public "about to close"
hook, so this watches the Close event of napari's Qt main window, which is
private to napari (``viewer.window._qt_window``, and its ``_quit_app`` flag).

This is a stop-gap: it goes away if the editor stops opening and closing a
napari viewer for each edit.
"""

from qtpy import QtCore, QtWidgets

APPLY = "apply"
DISCARD = "discard"
GO_BACK = "go back"


def ask_before_closing_with_changes(viewer, has_changes, apply):
    """Ask before ``viewer``'s window closes while ``has_changes()`` is true.

    The user can apply the changes and close (``apply()``), discard them and
    close, or go back to the window.  If ``apply()`` raises, the error is shown
    and the window stays open.  If napari's window isn't available, the
    window closes without asking.

    Parameters
    ----------
    viewer : napari.Viewer
        The viewer to watch.
    has_changes : callable
        Returns ``True`` if there are changes that haven't been applied.
    apply : callable
        Applies them.
    """
    qt_window = getattr(viewer.window, "_qt_window", None)
    if qt_window is not None:
        qt_window.installEventFilter(_CloseGuard(qt_window, has_changes, apply))


def _ask(parent):
    """Ask what to do with the changes; returns APPLY, DISCARD or GO_BACK."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setWindowTitle("Changes not applied")
    box.setText('Points or parameters have changed since you last clicked "Perform transform".')
    box.setInformativeText(
        "Apply transform: perform the transform and close.\n"
        "Discard: close, keeping the transform last performed.\n"
        "Go back: return to the editor."
    )
    buttons = {
        APPLY: box.addButton("Apply transform", QtWidgets.QMessageBox.ButtonRole.AcceptRole),
        DISCARD: box.addButton("Discard", QtWidgets.QMessageBox.ButtonRole.DestructiveRole),
        GO_BACK: box.addButton("Go back", QtWidgets.QMessageBox.ButtonRole.RejectRole),
    }
    box.setDefaultButton(buttons[APPLY])
    box.setEscapeButton(buttons[GO_BACK])
    box.exec()
    return next((choice for choice, b in buttons.items() if b is box.clickedButton()), GO_BACK)


class _CloseGuard(QtCore.QObject):
    """Event filter on napari's main window: sees each Close event before napari does."""

    def __init__(self, qt_window, has_changes, apply):
        super().__init__(qt_window)
        self.qt_window = qt_window
        self.has_changes = has_changes
        self.apply = apply
        self.confirmed = False

    def eventFilter(self, obj, event):
        if obj is not self.qt_window or event.type() != QtCore.QEvent.Type.Close:
            return False
        if self.confirmed or not self.has_changes():
            return False  # Close as usual
        choice = _ask(self.qt_window)
        if choice == APPLY:
            try:
                self.apply()
            except Exception as e:  # noqa: BLE001  Any failure to fit the transform (e.g. too few points)
                QtWidgets.QMessageBox.warning(self.qt_window, "Couldn't perform the transform", str(e))
                return self._stay_open(event)
        elif choice == GO_BACK:
            return self._stay_open(event)
        self.confirmed = True
        if event.spontaneous():
            # The window's close button.  napari asks "Close window?" itself for
            # those, so close from here instead to avoid a second question.
            event.ignore()
            QtCore.QTimer.singleShot(0, self.qt_window.close)
            return True
        return False

    def _stay_open(self, event):
        event.ignore()
        if getattr(self.qt_window, "_quit_app", False):  # Cancelled quitting napari: don't quit on the next close
            self.qt_window._quit_app = False
        return True

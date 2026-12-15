"""The side panel's Display box: every way of changing how the graph is shown, in one place.

Sections, from the drawing's shape to what's on it:

- Layout: which layout (View > Layout before), its own settings, and whether
  nodes stay in place while editing.
- Groups: collapse ``Identity`` groups, and list their members in labels.
- Focus: what's in focus, how far it reaches, fading and the focus's own layout.
- Navigate: walk mode and the minimap.

Everything below the Layout section applies to every layout.  The box reads
the :class:`~castalign.graph_view.GraphWidget`'s state whenever it redraws, and
changes it through the widget's own methods, so nothing is kept twice.
"""

from typing import TYPE_CHECKING

from qtpy import QtCore, QtWidgets

from . import Display

if TYPE_CHECKING:
    from ..graph_view import GraphWidget

#: Focus depths offered, as (text, depth); ``None`` is any distance.
DEPTHS: list[tuple[str, int | None]] = [("1 edge", 1), ("2 edges", 2), ("3 edges", 3), ("4 edges", 4), ("Any", None)]


def _heading(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(f"<b>{text}</b>")
    label.setContentsMargins(0, 6, 0, 0)
    return label


def _indented(widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
    holder = QtWidgets.QWidget()
    row = QtWidgets.QHBoxLayout(holder)
    row.setContentsMargins(18, 0, 0, 0)
    row.addWidget(widget)
    return holder


class DisplayPanel(QtWidgets.QGroupBox):
    """The Display box of a :class:`~castalign.graph_view.GraphWidget`'s side panel.

    Parameters
    ----------
    widget : castalign.graph_view.GraphWidget
        The view it controls.  Its walk mode and minimap must exist already.
    """

    def __init__(self, widget: "GraphWidget"):
        super().__init__("Display")
        self.widget = widget
        self._settings_for: str | None = None  # Layout whose settings the spin boxes show
        #: Spin boxes for the current layout's settings, by setting name.
        self.spin_boxes: dict[str, QtWidgets.QSpinBox] = {}

        # Layout
        self.layout_combo = QtWidgets.QComboBox()
        self.layout_combo.addItems(list(widget.layouts))
        self.layout_combo.activated.connect(lambda i: widget.set_layout(self.layout_combo.itemText(i)))
        self.settings = QtWidgets.QWidget()
        self.settings_form = QtWidgets.QFormLayout(self.settings)
        self.settings_form.setContentsMargins(18, 0, 0, 0)
        self.keep_box = QtWidgets.QCheckBox("Keep nodes in place while editing")
        self.keep_box.setToolTip("Edits and pair changes update the drawing instead of laying it out again")
        self.keep_box.clicked.connect(lambda on: setattr(widget, "keep_positions", on))

        # Groups
        self.collapse_box = QtWidgets.QCheckBox("Collapse Identity groups")
        self.collapse_box.clicked.connect(lambda on: widget.set_view_options(collapse=on))
        self.list_members_box = QtWidgets.QCheckBox("List members in labels")
        self.list_members_box.clicked.connect(lambda on: widget.set_view_options(list_members=on))

        # Focus
        self.focus_label = QtWidgets.QLabel()
        self.focus_label.setWordWrap(True)
        self.focus_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)  # Rich text gets clipped when wrapped
        self.depth_combo = QtWidgets.QComboBox()
        self.depth_combo.addItems([text for text, _ in DEPTHS])
        self.depth_combo.activated.connect(lambda i: widget.set_view_options(depth=DEPTHS[i][1]))
        self.show_all_button = QtWidgets.QPushButton("Show whole graph")
        self.show_all_button.clicked.connect(lambda checked=False: widget.set_view_options(focus=None))
        self.fade_box = QtWidgets.QCheckBox("Fade others")
        self.fade_box.setToolTip("Draw nodes outside the focus faded instead of hiding them")
        self.fade_box.clicked.connect(lambda on: widget.set_view_options(fade=on))
        self.ego_box = QtWidgets.QCheckBox("Lay out on its own")
        self.ego_box.setToolTip("Lay out just the nodes in focus, around the focus node")
        self.ego_box.clicked.connect(self._set_lay_out_focus)

        # Navigate
        self.walk_box = QtWidgets.QCheckBox("Walk mode")
        self.walk_box.setToolTip("Click a node to move the focus there; Back and Forward with Alt+Left/Right")
        self.walk_box.clicked.connect(self._set_walk)
        self.minimap_box = QtWidgets.QCheckBox("Minimap")
        self.minimap_box.setToolTip("Overview of the drawing when zoomed in; click or drag it to move around")
        self.minimap_box.clicked.connect(lambda on: widget.minimap.set_active(on))

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)
        layout_row = QtWidgets.QHBoxLayout()
        layout_row.addWidget(_heading("Layout"))
        layout_row.addWidget(self.layout_combo, stretch=1)
        layout.addLayout(layout_row)
        layout.addWidget(self.settings)
        layout.addWidget(_indented(self.keep_box))
        layout.addWidget(_heading("Groups"))
        layout.addWidget(self.collapse_box)
        layout.addWidget(_indented(self.list_members_box))
        layout.addWidget(_heading("Focus"))
        layout.addWidget(self.focus_label)
        depth_row = QtWidgets.QHBoxLayout()
        depth_row.addWidget(QtWidgets.QLabel("Within"))
        depth_row.addWidget(self.depth_combo)
        depth_row.addStretch(1)
        depth_row.addWidget(self.show_all_button)
        layout.addLayout(depth_row)
        focus_row = QtWidgets.QHBoxLayout()
        focus_row.setSpacing(16)  # Else macOS runs paired checkboxes together
        focus_row.addWidget(self.fade_box)
        focus_row.addWidget(self.ego_box)
        focus_row.addStretch(1)
        layout.addLayout(focus_row)
        layout.addWidget(_heading("Navigate"))
        navigate_row = QtWidgets.QHBoxLayout()
        navigate_row.setSpacing(16)
        navigate_row.addWidget(self.walk_box)
        navigate_row.addWidget(self.minimap_box)
        navigate_row.addStretch(1)
        layout.addLayout(navigate_row)

        # Keep its full height when the window is short: Details gives way, then the panel scrolls
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        widget.walk.changed.connect(self.sync)

    def update_from(self, display: Display, total: int) -> None:
        """Show the widget's state, and how many of the graph's ``total`` nodes ``display`` has in focus."""
        options = self.widget.view_options
        if options.focus is None:
            self.focus_label.setText("Whole graph shown. Right-click a node to focus on it.")
        else:
            hidden = "faded" if options.fade else "hidden"
            self.focus_label.setText(
                f"Around {options.focus}: {len(display.shown)} of {total} nodes "
                f"(others {hidden}, except the pair and its route)."
            )
        self.sync()

    def sync(self) -> None:
        """Show the widget's current state (without acting on it)."""
        widget, options = self.widget, self.widget.view_options
        walking = widget.walk.active
        self.layout_combo.setCurrentText(widget.layout_name)
        if self._settings_for != widget.layout_name:
            self._show_settings()
        self.keep_box.setChecked(widget.keep_positions)
        self.collapse_box.setChecked(options.collapse)
        self.list_members_box.setChecked(options.list_members)
        self.list_members_box.setEnabled(options.collapse)  # Also while walking: labels only
        self.depth_combo.setCurrentIndex([depth for _, depth in DEPTHS].index(options.depth))
        self.show_all_button.setEnabled(options.focus is not None)
        self.fade_box.setChecked(options.fade)
        self.ego_box.setChecked(widget.lay_out_focus)
        self.ego_box.setEnabled(not walking)  # Walking needs it; Collapse and Fade start on but can change
        self.walk_box.setChecked(walking)
        self.minimap_box.setChecked(widget.minimap.active)

    def _show_settings(self) -> None:
        """Spin boxes for the current layout's settings (none: the space closes up)."""
        widget = self.widget
        name = widget.layout_name
        values = widget.layout_values.get(name, {})
        while self.settings_form.rowCount():
            self.settings_form.removeRow(0)
        self.spin_boxes = {}
        for setting in widget.layout_settings[name]:
            spin_box = QtWidgets.QSpinBox()
            spin_box.setRange(setting.minimum, setting.maximum)
            spin_box.setValue(values.get(setting.name, setting.default))
            spin_box.setToolTip(setting.tooltip)
            spin_box.valueChanged.connect(lambda value, key=setting.name: widget.set_layout_setting(key, value))
            label = QtWidgets.QLabel(setting.label)
            label.setToolTip(setting.tooltip)
            self.settings_form.addRow(label, spin_box)
            self.spin_boxes[setting.name] = spin_box
        self.settings.setVisible(bool(self.spin_boxes))
        self._settings_for = name

    def _set_lay_out_focus(self, on: bool) -> None:
        self.widget.lay_out_focus = on
        self.widget.set_view_options()

    def _set_walk(self, on: bool) -> None:
        self.widget.walk.set_active(on)
        self.sync()  # e.g. nothing to start from: untick again

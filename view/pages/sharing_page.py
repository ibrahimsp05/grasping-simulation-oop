"""Share datasets and models with other users, and merge datasets you can read.

Pure View: it shows what the controller gives it and emits signals; every
permission rule is enforced in the Model layer. Buttons are only enabled or
disabled from the access level the controller reports, to reduce errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


@dataclass
class ResourceRow:
    """One row of a resource table, already formatted by the controller."""

    resource_id: str
    name: str
    cells: list[str]
    can_edit: bool
    is_owner: bool
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _table(headers: list[str], accessible_name: str) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setAccessibleName(accessible_name)
    return table


def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)
    heading = QLabel(title)
    heading.setObjectName("sectionTitle")
    layout.addWidget(heading)
    return card, layout


class _ResourceTab(QWidget):
    """Table of one resource type plus rename, notes, share and (optionally) merge panels."""

    selected = pyqtSignal(str)
    share_requested = pyqtSignal(str, str, str)
    revoke_requested = pyqtSignal(str, str)
    rename_requested = pyqtSignal(str, str)
    notes_requested = pyqtSignal(str, str)
    merge_requested = pyqtSignal(dict)

    def __init__(self, noun: str, headers: list[str], with_notes: bool, with_merge: bool) -> None:
        super().__init__()
        self._noun = noun
        self._rows: list[ResourceRow] = []
        self._with_merge = with_merge

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: resources (+ merge)
        left = QWidget()
        l_layout = QVBoxLayout(left)
        l_layout.setContentsMargins(0, 0, 0, 0)
        table_headers = (["Merge?"] if with_merge else []) + headers
        self._table = _table(table_headers, f"{noun.capitalize()}s you can access")
        self._table.itemSelectionChanged.connect(self._on_selection)
        if with_merge:
            self._table.itemChanged.connect(self._update_merge_state)
        l_layout.addWidget(self._table, stretch=1)
        if with_merge:
            l_layout.addWidget(self._build_merge_panel())
        splitter.addWidget(left)

        # Right: details + sharing
        right = QWidget()
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.addWidget(self._build_details_panel(with_notes))
        r_layout.addWidget(self._build_share_panel(), stretch=1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)
        self._on_selection()

    # panels
    def _build_details_panel(self, with_notes: bool) -> QFrame:
        card, layout = _card(f"Selected {self._noun}")
        self._selected_label = QLabel(f"Select a {self._noun} in the table.")
        self._selected_label.setWordWrap(True)
        layout.addWidget(self._selected_label)

        row = QHBoxLayout()
        self._name_edit = QLineEdit()
        self._name_edit.setAccessibleName(f"New {self._noun} name")
        self._name_edit.setToolTip("Needs 'Can edit' access")
        self._rename_btn = QPushButton("Rename")
        self._rename_btn.setAccessibleName(f"Rename selected {self._noun}")
        self._rename_btn.setToolTip(f"Change the {self._noun}'s name (needs 'Can edit' access)")
        self._rename_btn.clicked.connect(self._on_rename)
        row.addWidget(self._name_edit, stretch=1)
        row.addWidget(self._rename_btn)
        layout.addLayout(row)

        self._notes_edit: QTextEdit | None = None
        if with_notes:
            self._notes_edit = QTextEdit()
            self._notes_edit.setAccessibleName(f"{self._noun.capitalize()} notes")
            self._notes_edit.setPlaceholderText("Notes, e.g. what this model works well on")
            self._notes_edit.setMaximumHeight(80)
            self._notes_btn = QPushButton("Save Notes")
            self._notes_btn.setAccessibleName(f"Save notes for selected {self._noun}")
            self._notes_btn.setToolTip("Needs 'Can edit' access")
            self._notes_btn.clicked.connect(self._on_notes)
            layout.addWidget(self._notes_edit)
            layout.addWidget(self._notes_btn, alignment=Qt.AlignmentFlag.AlignRight)
        return card

    def _build_share_panel(self) -> QFrame:
        card, layout = _card("Share with another user")
        self._owner_hint = QLabel("")
        self._owner_hint.setWordWrap(True)
        layout.addWidget(self._owner_hint)

        form = QFormLayout()
        self._user_combo = QComboBox()
        self._user_combo.setAccessibleName("User to share with")
        self._user_combo.setToolTip("Choose an active user account")
        self._read_radio = QRadioButton("Read-only (view, train, test, merge from)")
        self._edit_radio = QRadioButton("Can edit (also add/delete rows, rename)")
        self._read_radio.setChecked(True)
        self._perm_group = QButtonGroup(self)
        for radio in (self._read_radio, self._edit_radio):
            radio.setAccessibleName(f"Permission: {radio.text()}")
            self._perm_group.addButton(radio)
        perm_box = QVBoxLayout()
        perm_box.addWidget(self._read_radio)
        perm_box.addWidget(self._edit_radio)
        form.addRow("User:", self._user_combo)
        form.addRow("Access:", perm_box)
        layout.addLayout(form)

        self._share_btn = QPushButton("Share / Update Access")
        self._share_btn.setObjectName("primaryButton")
        self._share_btn.setAccessibleName(f"Share selected {self._noun} with chosen user")
        self._share_btn.setToolTip("Give the chosen user this access, or change the access they already have")
        self._share_btn.clicked.connect(self._on_share)
        layout.addWidget(self._share_btn)

        layout.addWidget(QLabel("Currently shared with:"))
        self._shares_table = _table(["User", "Access", "Granted By", "Granted At"], "Current shares")
        layout.addWidget(self._shares_table, stretch=1)
        self._revoke_btn = QPushButton("Revoke Selected User")
        self._revoke_btn.setObjectName("dangerButton")
        self._revoke_btn.setAccessibleName("Revoke access of selected user")
        self._revoke_btn.setToolTip("Remove the selected user's access")
        self._revoke_btn.clicked.connect(self._on_revoke)
        self._shares_table.itemSelectionChanged.connect(self._update_revoke_state)
        layout.addWidget(self._revoke_btn)
        return card

    def _build_merge_panel(self) -> QFrame:
        card, layout = _card("Merge datasets")
        hint = QLabel("Tick the datasets to combine (Space toggles the ticked box). "
                      "You need read access to each one; merging into an existing dataset needs edit access.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self._merge_target = QComboBox()
        self._merge_target.setAccessibleName("Merge target")
        self._merge_target.setToolTip("Create a new dataset you own, or add to one you can edit")
        self._merge_target.currentIndexChanged.connect(self._update_merge_state)
        self._merge_name = QLineEdit()
        self._merge_name.setAccessibleName("Name of merged dataset")
        self._merge_name.setPlaceholderText("e.g. team cube data")
        self._merge_dedupe = QCheckBox("Drop duplicate grasps")
        self._merge_dedupe.setChecked(True)
        self._merge_dedupe.setToolTip("Rows with the same pose, gripper, object and label are kept once")
        self._merge_balance = QCheckBox("Rebalance successes and failures per gripper/object pair")
        self._merge_balance.setToolTip("Down-samples the larger class in each pair; pairs with one class are dropped")
        form.addRow("Merge into:", self._merge_target)
        form.addRow("New name:", self._merge_name)
        form.addRow("", self._merge_dedupe)
        form.addRow("", self._merge_balance)
        layout.addLayout(form)
        self._merge_btn = QPushButton("Merge Ticked Datasets")
        self._merge_btn.setObjectName("primaryButton")
        self._merge_btn.setAccessibleName("Merge the ticked datasets")
        self._merge_btn.clicked.connect(self._on_merge)
        self._merge_status = QLabel("")
        self._merge_status.setWordWrap(True)
        layout.addWidget(self._merge_btn)
        layout.addWidget(self._merge_status)
        self.set_merge_targets([])
        return card

    # data in
    def set_rows(self, rows: list[ResourceRow]) -> None:
        current = self.selected_id()
        ticked = set(self.ticked_ids())
        self._rows = rows
        offset = 1 if self._with_merge else 0
        self._table.blockSignals(True)
        self._table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            if self._with_merge:
                box = QTableWidgetItem()
                box.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                checked = row.resource_id in ticked
                box.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                box.setData(Qt.ItemDataRole.AccessibleTextRole, f"Merge {row.name}")
                self._table.setItem(r, 0, box)
            for c, value in enumerate(row.cells):
                self._table.setItem(r, c + offset, QTableWidgetItem(value))
        self._table.blockSignals(False)
        ids = [row.resource_id for row in rows]
        self._table.clearSelection()
        if current in ids:
            self._table.selectRow(ids.index(current))
        self._on_selection()
        if self._with_merge:
            self._update_merge_state()

    def set_users(self, usernames: list[str]) -> None:
        current = self._user_combo.currentText()
        self._user_combo.clear()
        self._user_combo.addItems(usernames)
        if current in usernames:
            self._user_combo.setCurrentText(current)

    def set_shares(self, rows: list[tuple[str, str, str, str]]) -> None:
        self._shares_table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                self._shares_table.setItem(r, c, QTableWidgetItem(value))
        self._shares_table.clearSelection()
        self._update_revoke_state()

    def set_merge_targets(self, items: list[tuple[str, str]]) -> None:
        if not self._with_merge:
            return
        current = self._merge_target.currentData()
        self._merge_target.blockSignals(True)
        self._merge_target.clear()
        self._merge_target.addItem("New dataset", "")
        for label, dataset_id in items:
            self._merge_target.addItem(label, dataset_id)
        idx = self._merge_target.findData(current) if current else 0
        self._merge_target.setCurrentIndex(max(idx, 0))
        self._merge_target.blockSignals(False)
        self._update_merge_state()

    def set_merge_status(self, text: str) -> None:
        if self._with_merge:
            self._merge_status.setText(text)

    # state
    def _current_row(self) -> ResourceRow | None:
        r = self._table.currentRow()
        if self._table.selectionModel().hasSelection() and 0 <= r < len(self._rows):
            return self._rows[r]
        return None

    def selected_id(self) -> str | None:
        row = self._current_row()
        return row.resource_id if row else None

    def ticked_ids(self) -> list[str]:
        if not self._with_merge:
            return []
        ids = []
        for r, row in enumerate(self._rows):
            item = self._table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                ids.append(row.resource_id)
        return ids

    def _on_selection(self) -> None:
        row = self._current_row()
        can_edit = bool(row and row.can_edit)
        is_owner = bool(row and row.is_owner)
        self._name_edit.setEnabled(can_edit)
        self._rename_btn.setEnabled(can_edit)
        if self._notes_edit is not None:
            self._notes_edit.setReadOnly(not can_edit)
            self._notes_btn.setEnabled(can_edit)
        for widget in (self._user_combo, self._read_radio, self._edit_radio, self._share_btn):
            widget.setEnabled(is_owner)
        if row is None:
            self._selected_label.setText(f"Select a {self._noun} in the table.")
            self._owner_hint.setText("")
            self._name_edit.clear()
            if self._notes_edit is not None:
                self._notes_edit.clear()
            self.set_shares([])
            return
        access = "you own it" if row.is_owner else ("you can edit it" if row.can_edit else "you can only read it")
        self._selected_label.setText(f"{row.name} ({access}).")
        self._owner_hint.setText(
            "" if is_owner else "Only the owner (or an administrator) can share this or see who it is shared with."
        )
        self._name_edit.setText(row.name)
        if self._notes_edit is not None:
            self._notes_edit.setPlainText(row.notes)
        if not is_owner:
            self.set_shares([])
        self.selected.emit(row.resource_id)

    def _update_revoke_state(self) -> None:
        row = self._current_row()
        has_share = self._shares_table.selectionModel().hasSelection()
        self._revoke_btn.setEnabled(bool(row and row.is_owner and has_share))

    def _update_merge_state(self, *_args) -> None:
        if not self._with_merge:
            return
        target = self._merge_target.currentData()
        sources = [i for i in self.ticked_ids() if i != target]
        needed = 1 if target else 2
        self._merge_name.setEnabled(not target)
        self._merge_btn.setEnabled(len(sources) >= needed)
        self._merge_btn.setText(f"Merge {len(sources)} Ticked Dataset{'s' if len(sources) != 1 else ''}")

    # signals out
    def _on_rename(self) -> None:
        rid = self.selected_id()
        if rid:
            self.rename_requested.emit(rid, self._name_edit.text())

    def _on_notes(self) -> None:
        rid = self.selected_id()
        if rid and self._notes_edit is not None:
            self.notes_requested.emit(rid, self._notes_edit.toPlainText())

    def _on_share(self) -> None:
        rid = self.selected_id()
        if rid and self._user_combo.currentText():
            level = "EDIT" if self._edit_radio.isChecked() else "READ"
            self.share_requested.emit(rid, self._user_combo.currentText(), level)

    def _on_revoke(self) -> None:
        rid = self.selected_id()
        r = self._shares_table.currentRow()
        item = self._shares_table.item(r, 0) if r >= 0 else None
        if rid and item is not None:
            self.revoke_requested.emit(rid, item.text())

    def _on_merge(self) -> None:
        target = self._merge_target.currentData() or None
        self.merge_requested.emit({
            "source_ids": [i for i in self.ticked_ids() if i != target],
            "target_id": target,
            "name": self._merge_name.text().strip(),
            "drop_duplicates": self._merge_dedupe.isChecked(),
            "rebalance": self._merge_balance.isChecked(),
        })


class SharingPage(QWidget):
    """Datasets and Models tabs; every signal carries the resource type ('dataset' / 'model')."""

    refresh_requested = pyqtSignal()
    resource_selected = pyqtSignal(str, str)
    share_requested = pyqtSignal(str, str, str, str)
    revoke_requested = pyqtSignal(str, str, str)
    rename_requested = pyqtSignal(str, str, str)
    notes_requested = pyqtSignal(str, str)
    merge_requested = pyqtSignal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Sharing & Merge")
        title.setObjectName("pageTitle")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setAccessibleName("Refresh shared datasets and models")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        intro = QLabel(
            "Share your datasets and models with other users as Read-only or Can edit. "
            "Only owners can share, revoke or delete. Every change is recorded in the Audit Log."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._tabs: dict[str, _ResourceTab] = {
            "dataset": _ResourceTab("dataset", ["Name", "Owner", "Your Access", "Rows", "Shared With"],
                                    with_notes=False, with_merge=True),
            "model": _ResourceTab("model", ["Name", "Model", "Owner", "Your Access", "Test Acc", "Shared With"],
                                  with_notes=True, with_merge=False),
        }
        tab_widget = QTabWidget()
        tab_widget.setAccessibleName("Resource type")
        tab_widget.addTab(self._tabs["dataset"], "Datasets")
        tab_widget.addTab(self._tabs["model"], "Models")
        layout.addWidget(tab_widget, stretch=1)

        for rtype, tab in self._tabs.items():
            tab.selected.connect(lambda rid, t=rtype: self.resource_selected.emit(t, rid))
            tab.share_requested.connect(
                lambda rid, user, level, t=rtype: self.share_requested.emit(t, rid, user, level)
            )
            tab.revoke_requested.connect(lambda rid, user, t=rtype: self.revoke_requested.emit(t, rid, user))
            tab.rename_requested.connect(lambda rid, name, t=rtype: self.rename_requested.emit(t, rid, name))
        self._tabs["model"].notes_requested.connect(self.notes_requested.emit)
        self._tabs["dataset"].merge_requested.connect(self.merge_requested.emit)

    def set_rows(self, rtype: str, rows: list[ResourceRow]) -> None:
        self._tabs[rtype].set_rows(rows)

    def set_users(self, usernames: list[str]) -> None:
        for tab in self._tabs.values():
            tab.set_users(usernames)

    def set_shares(self, rtype: str, rows: list[tuple[str, str, str, str]]) -> None:
        self._tabs[rtype].set_shares(rows)

    def selected_id(self, rtype: str) -> str | None:
        return self._tabs[rtype].selected_id()

    def set_merge_targets(self, items: list[tuple[str, str]]) -> None:
        self._tabs["dataset"].set_merge_targets(items)

    def set_merge_status(self, text: str) -> None:
        self._tabs["dataset"].set_merge_status(text)

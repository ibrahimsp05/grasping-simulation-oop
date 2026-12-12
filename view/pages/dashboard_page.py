"""Authenticated dashboard showing summary metrics and quick navigation."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from model.entities import GraspSummary


class _StatCard(QFrame):
    def __init__(self, title: str, value: str = "-", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("statCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(6)
        self._title = QLabel(title)
        self._title.setObjectName("statTitle")
        self._value = QLabel(value)
        self._value.setObjectName("statValue")
        layout.addWidget(self._title)
        layout.addWidget(self._value)

    def set_value(self, value: str) -> None:
        self._value.setText(value)


class DashboardPage(QWidget):
    """Overview screen with dataset/model statistics and quick-launch buttons."""

    navigate_requested = pyqtSignal(str)
    refresh_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(18)

        header_row = QHBoxLayout()
        self._greeting = QLabel("Dashboard")
        self._greeting.setObjectName("pageTitle")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_requested.emit)
        header_row.addWidget(self._greeting)
        header_row.addStretch(1)
        header_row.addWidget(refresh_btn)
        layout.addLayout(header_row)

        cards = QGridLayout()
        cards.setSpacing(14)
        self._card_total = _StatCard("Dataset Grasps")
        self._card_rate = _StatCard("Grasp Success Rate")
        self._card_models = _StatCard("Your Saved Models")
        self._card_pairs = _StatCard("Grippers / Objects")
        cards.addWidget(self._card_total, 0, 0)
        cards.addWidget(self._card_rate, 0, 1)
        cards.addWidget(self._card_models, 0, 2)
        cards.addWidget(self._card_pairs, 0, 3)
        layout.addLayout(cards)

        quick_card = QFrame()
        quick_card.setObjectName("card")
        quick_layout = QVBoxLayout(quick_card)
        quick_layout.setContentsMargins(20, 18, 20, 18)
        quick_layout.setSpacing(12)

        q_title = QLabel("Quick Actions")
        q_title.setObjectName("sectionTitle")
        quick_layout.addWidget(q_title)

        btn_row = QHBoxLayout()
        for key, label in (
            ("simulate", "Run PyBullet Simulation"),
            ("records", "Browse Grasp Records"),
            ("train", "Train / Evaluate Classifier"),
            ("results", "View Plots & Analytics"),
            ("reports", "Generate Report"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("primaryButton" if key == "simulate" else "")
            btn.clicked.connect(lambda _c=False, k=key: self.navigate_requested.emit(k))
            btn_row.addWidget(btn)
        quick_layout.addLayout(btn_row)
        layout.addWidget(quick_card)

        self._recent_label = QLabel("Ready.")
        self._recent_label.setWordWrap(True)
        layout.addWidget(self._recent_label)
        layout.addStretch(1)

    def set_dashboard_data(
        self,
        username: str,
        summary: GraspSummary,
        model_count: int,
        last_activity: str,
    ) -> None:
        self._greeting.setText(f"Welcome back, {username}")
        self._card_total.set_value(str(summary.total))
        self._card_rate.set_value(f"{summary.success_rate:.1%}" if summary.total else "-")
        self._card_models.set_value(str(model_count))
        self._card_pairs.set_value(f"{len(summary.grippers)} × {len(summary.objects)}")
        self._recent_label.setText(f"Latest activity: {last_activity}" if last_activity else "")

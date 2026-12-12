"""Reusable PyQt6 widget for rendering any matplotlib Figure."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget


class PlotCanvas(QWidget):
    """Displays a matplotlib Figure with an interactive navigation toolbar."""

    def __init__(self, placeholder: str = "No plot generated yet.", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._placeholder_text = placeholder
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)

        self._canvas: FigureCanvasQTAgg | None = None
        self._toolbar: NavigationToolbar2QT | None = None
        self._placeholder = QLabel(placeholder)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setObjectName("plotPlaceholder")
        self._layout.addWidget(self._placeholder)

    def set_figure(self, figure: Figure) -> None:
        self.clear(show_placeholder=False)
        self._canvas = FigureCanvasQTAgg(figure)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        self._layout.addWidget(self._toolbar)
        self._layout.addWidget(self._canvas, stretch=1)
        self._canvas.draw()

    def clear(self, show_placeholder: bool = True, message: str | None = None) -> None:
        if self._toolbar is not None:
            self._layout.removeWidget(self._toolbar)
            self._toolbar.deleteLater()
            self._toolbar = None
        if self._canvas is not None:
            self._layout.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None
        if message is not None:
            self._placeholder.setText(message)
        elif show_placeholder:
            self._placeholder.setText(self._placeholder_text)
        self._placeholder.setVisible(show_placeholder)

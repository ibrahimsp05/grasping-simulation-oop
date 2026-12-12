"""Theme loader for light / high-contrast QSS and accessible font scaling."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QApplication

STYLES_DIR = Path(__file__).resolve().parent / "styles"

FONT_SCALES: dict[str, dict[str, int]] = {
    "normal": {
        "BASE_FONT": 12,
        "SMALL_FONT": 11,
        "SECTION_FONT": 13,
        "BRAND_FONT": 14,
        "TITLE_FONT": 18,
        "HERO_FONT": 21,
        "STAT_FONT": 22,
    },
    "large": {
        "BASE_FONT": 15,
        "SMALL_FONT": 13,
        "SECTION_FONT": 16,
        "BRAND_FONT": 17,
        "TITLE_FONT": 22,
        "HERO_FONT": 25,
        "STAT_FONT": 26,
    },
}


def load_stylesheet(high_contrast: bool = False, large_text: bool = False) -> str:
    """Read the QSS template and substitute scaled font sizes."""
    filename = "high_contrast.qss" if high_contrast else "light.qss"
    qss = (STYLES_DIR / filename).read_text(encoding="utf-8")
    tokens = FONT_SCALES["large" if large_text else "normal"]
    for key, value in tokens.items():
        qss = qss.replace(f"{{{{{key}}}}}", str(value))
    return qss


def apply_theme(app: QApplication, *, high_contrast: bool = False, large_text: bool = False) -> None:
    """Apply the selected theme and text scale to the running QApplication."""
    app.setStyleSheet(load_stylesheet(high_contrast=high_contrast, large_text=large_text))

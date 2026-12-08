"""Thème : deux palettes fournies (Papier & Encre = clair, Menthe fumée = sombre) et la feuille de style Qt du prototype.

Les couleurs sont des variables de MODULE réaffectées par `apply(nom)` : chaque widget les lit à sa construction (ou à son dessin).
Pour changer de thème en direct, la fenêtre principale est reconstruite (voir `MainWindow.rebuild`).

Correspondance avec le prototype : --bg = BG, --panel = PANEL (= SURFACE), --line = BORDER, --tx = TEXT, --mut = MUTED, --hover = SOFT (= SURFACE_HI,
« surface douce » : survols et bulles), --acc = PRIMARY (boutons, avatar), --acct = PRIMARY_TEXT, --bad = BAD. L'accent de détail (terracotta / corail)
sert au deuxième mode et au dégradé du logo.
"""
from __future__ import annotations

import os

PALETTES = {
    # Panel 01 — Papier & Encre : chaleureux, éditorial
    "light": {"BG": "#FAF7F2", "PANEL": "#FFFFFF", "TEXT": "#1A1A18", "MUTED": "#6B6860", "LINE": "#E5E0D6", "PRIMARY": "#2C4A3B", "ACCENT": "#C4552D",
              "SOFT": "#EAEFEA", "GOOD": "#3E7C4F", "WARN": "#C99215", "BAD": "#B3402A", "SHADOW": 22},
    # Panel 11 — Menthe fumée : anthracite + menthe délavée + corail
    "dark": {"BG": "#131719", "PANEL": "#1B2224", "TEXT": "#E9F0EE", "MUTED": "#8CA0A0", "LINE": "#26302F", "PRIMARY": "#86C3B1", "ACCENT": "#E98F6E",
             "SOFT": "#1E2B29", "GOOD": "#86C3B1", "WARN": "#E5C06E", "BAD": "#E98F6E", "SHADOW": 90},
}
THEME_CHOICES = ("auto", "dark", "light")


def _rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def mix(a: str, b: str, t: float) -> str:
    """Mélange deux couleurs hexadécimales (t = 0 → a, t = 1 → b)."""
    ra, rb = _rgb(a), _rgb(b)
    return "#%02X%02X%02X" % tuple(round(ra[i] * (1 - t) + rb[i] * t) for i in range(3))


def rgba(h: str, alpha: float) -> str:
    r, g, b = _rgb(h)
    return f"rgba({r},{g},{b},{alpha})"


# -- variables courantes (réaffectées par apply) ----------------------------------------------------------------------
NAME = "dark"
IS_DARK = True
BG = SIDEBAR = SURFACE = PANEL = SURFACE_HI = SOFT = BORDER = BORDER_STRONG = TEXT = MUTED = DIM = ICON = ACCENT = ""
PRIMARY = PRIMARY_HOVER = PRIMARY_PRESS = PRIMARY_TEXT = BUTTON = BUTTON_TEXT = GOOD = WARN = BAD = ""
SHADOW_ALPHA = 60
MODE_COLORS: dict[str, str] = {}
LEVEL_COLORS: dict[str, str] = {}
DIRECTION: dict[str, tuple[str, str]] = {}
CHART_COLORS: list[str] = []
UI_FONT = '"Segoe UI"'
MONO_FONT = '"Consolas"'


def system_prefers_dark() -> bool:
    """Thème du système : Qt ≥ 6.5 le fournit ; sinon registre de Windows ; à défaut, sombre."""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        cs = QGuiApplication.styleHints().colorScheme()
        if cs == Qt.ColorScheme.Dark:
            return True
        if cs == Qt.ColorScheme.Light:
            return False
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
                return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
        except OSError:
            pass
    return True


def resolve(choice: str) -> str:
    """« auto » → thème du système ; sinon « dark » / « light »."""
    if choice in ("dark", "light"):
        return choice
    return "dark" if system_prefers_dark() else "light"


def apply(choice: str) -> str:
    """Installe la palette (« auto », « dark » ou « light ») et recalcule toutes les couleurs dérivées. Retourne le nom effectif."""
    global NAME, IS_DARK, BG, SIDEBAR, SURFACE, PANEL, SURFACE_HI, SOFT, BORDER, BORDER_STRONG, TEXT, MUTED, DIM, ICON, ACCENT
    global PRIMARY, PRIMARY_HOVER, PRIMARY_PRESS, PRIMARY_TEXT, BUTTON, BUTTON_TEXT, GOOD, WARN, BAD, SHADOW_ALPHA, MODE_COLORS, LEVEL_COLORS, DIRECTION, CHART_COLORS
    name = resolve(choice)
    p = PALETTES[name]
    NAME, IS_DARK = name, name == "dark"
    BG, PANEL, TEXT, MUTED, BORDER, PRIMARY, ACCENT, SOFT = p["BG"], p["PANEL"], p["TEXT"], p["MUTED"], p["LINE"], p["PRIMARY"], p["ACCENT"], p["SOFT"]
    GOOD, WARN, BAD, SHADOW_ALPHA = p["GOOD"], p["WARN"], p["BAD"], p["SHADOW"]
    SURFACE, SURFACE_HI = PANEL, SOFT
    SIDEBAR = mix(BG, "#000000", 0.28) if IS_DARK else mix(BG, BORDER, 0.5)  # le prototype place la barre latérale un cran à côté du fond
    BORDER_STRONG = mix(BORDER, TEXT, 0.16)
    DIM = mix(MUTED, BG, 0.45)
    ICON = MUTED
    PRIMARY_HOVER = mix(PRIMARY, "#FFFFFF", 0.16)  # « une menthe plus claire »
    PRIMARY_PRESS = mix(PRIMARY, "#000000", 0.18)  # « et une plus sombre »
    PRIMARY_TEXT = BG if not IS_DARK else "#131719"
    BUTTON, BUTTON_TEXT = PRIMARY, PRIMARY_TEXT
    # trois modes : trois teintes de la palette (jamais le seul indice : le nom du mode est toujours écrit)
    MODE_COLORS = {"offline": PRIMARY, "speed": ACCENT, "training": WARN}
    LEVEL_COLORS = {"good": GOOD, "warn": WARN, "bad": BAD, "neutral": DIM}
    DIRECTION = {"up": ("trend_up", GOOD), "down": ("trend_down", BAD), "flat": ("minus", MUTED), "none": ("minus", MUTED)}
    CHART_COLORS = [PRIMARY, ACCENT, WARN, MUTED]
    return name


apply("dark")


def qss() -> str:
    return f"""
* {{ font-family: {UI_FONT}; font-size: 14px; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
#Content, #Page {{ background: {BG}; }}
#Sidebar {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 8px; }}

QPushButton {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 14px; }}
QPushButton:hover {{ background: {SOFT}; }}
QPushButton:disabled {{ color: {DIM}; }}
QPushButton:focus, QToolButton:focus {{ border: 1px solid {MUTED}; }}
QPushButton[primary="true"] {{ background: {PRIMARY}; border: 1px solid {PRIMARY}; color: {PRIMARY_TEXT}; font-weight: 500; }}
QPushButton[primary="true"]:hover {{ background: {PRIMARY_HOVER}; border: 1px solid {PRIMARY_HOVER}; }}
QPushButton[primary="true"]:pressed {{ background: {PRIMARY_PRESS}; border: 1px solid {PRIMARY_PRESS}; }}
QPushButton[primary="true"]:disabled {{ background: {SOFT}; border: 1px solid {BORDER}; color: {DIM}; }}
QPushButton[danger="true"] {{ color: {BAD}; }}

#NavBtn {{ background: transparent; border: none; border-radius: 9px; padding: 8px 10px; text-align: left; color: {MUTED}; }}
#NavBtn:hover {{ background: {SOFT}; color: {TEXT}; }}
#NavBtn[active="true"] {{ background: {SOFT}; color: {TEXT}; }}
#NavNew {{ background: transparent; border: none; border-radius: 9px; padding: 8px 10px; text-align: left; color: {TEXT}; font-weight: 500; }}
#NavNew:hover {{ background: {SOFT}; }}
#IconBtn {{ background: transparent; border: none; border-radius: 8px; padding: 5px; }}
#IconBtn:hover {{ background: {SOFT}; }}
#SendBtn {{ background: {PRIMARY}; border: none; border-radius: 10px; }}
#SendBtn:hover {{ background: {PRIMARY_HOVER}; }}
#SendBtn:pressed {{ background: {PRIMARY_PRESS}; }}
#SendBtn:disabled {{ background: {SOFT}; }}
#ModelBtn {{ background: transparent; border: none; border-radius: 9px; padding: 6px 10px; color: {MUTED}; }}
#ModelBtn:hover {{ background: {SOFT}; color: {TEXT}; }}
#TopPill {{ background: transparent; border: 1px solid {BORDER}; border-radius: 13px; padding: 4px 12px 4px 8px; color: {MUTED}; font-size: 12px; }}
#TopPill:hover {{ background: {SOFT}; color: {TEXT}; }}

#Composer {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 18px; }}
#Composer QLineEdit {{ background: transparent; border: none; padding: 8px 4px; selection-background-color: {PRIMARY}; selection-color: {PRIMARY_TEXT}; }}
#FileChip {{ background: {SOFT}; border: 1px solid {BORDER}; border-radius: 8px; }}
#Card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
#GC {{ background: transparent; border: 1px solid {BORDER}; border-radius: 10px; }}
#Tile {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
#UserBubble {{ background: {SOFT}; border-top-left-radius: 16px; border-top-right-radius: 16px; border-bottom-left-radius: 16px; border-bottom-right-radius: 4px; }}
#Popup {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
#Tag {{ border: 1px solid {BORDER}; border-radius: 11px; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDateEdit, QComboBox {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 10px;
  selection-background-color: {PRIMARY}; selection-color: {PRIMARY_TEXT}; }}
QLineEdit:focus, QSpinBox:focus, QDateEdit:focus, QComboBox:focus {{ border: 1px solid {MUTED}; }}
QLineEdit:read-only {{ color: {MUTED}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: {SOFT}; selection-color: {TEXT}; outline: none; }}

QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; padding: 6px; }}
QMenu::item {{ padding: 8px 18px 8px 12px; border-radius: 8px; }}
QMenu::item:selected {{ background: {SOFT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; padding: 9px 14px; border: none; border-bottom: 2px solid transparent; color: {MUTED}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {TEXT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

QListWidget, QTableWidget {{ background: transparent; border: 1px solid {BORDER}; border-radius: 9px; outline: none; gridline-color: {BORDER}; }}
QListWidget#History {{ border: none; }}
QTableWidget::item {{ padding: 6px 8px; }}
QTableWidget::item:selected {{ background: {SOFT}; color: {TEXT}; }}
QHeaderView::section {{ background: transparent; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER}; padding: 8px 10px; font-size: 12px; font-weight: 500; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget {{ background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {DIM}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER_STRONG}; border-radius: 4px; min-width: 30px; }}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {BORDER_STRONG}; background: {PANEL}; }}
QCheckBox::indicator:checked {{ background: {PRIMARY}; border: 1px solid {PRIMARY}; }}
QProgressBar {{ background: {SOFT}; border: none; border-radius: 4px; height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {GOOD}; border-radius: 4px; }}
"""

"""Point d'entrée du logiciel."""
from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime


def _prepare_streams() -> None:
    """Sous pythonw.exe (aucune console), sys.stdout et sys.stderr valent None : on les redirige pour que rien ne plante en silence."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def _install_excepthook(log_path) -> None:
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n--- {datetime.now().isoformat(timespec='seconds')} ---\n{text}")
        except OSError:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance():
                QMessageBox.critical(None, "MMLab", f"Erreur inattendue :\n{exc}\n\nDétails enregistrés dans :\n{log_path}")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = hook


def main() -> None:
    _prepare_streams()
    from . import i18n, paths

    _install_excepthook(paths.app_dir() / "error.log")
    if os.name == "nt":  # identité propre : la barre des tâches affiche l'icône de MMLab et non celle de Python
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MMLab.Interface")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .ui import theme
    from .ui.context import AppContext
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("MMLab")
    icon = paths.asset("mmlab.png")
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    ctx = AppContext.create()
    i18n.set_language(ctx.settings.language)
    theme.apply(ctx.settings.theme)  # Papier & Encre, Menthe fumée, ou celui de Windows : avant la construction de la moindre fenêtre
    app.setStyleSheet(theme.qss())
    win = MainWindow(ctx)
    app.main_window = win  # type: ignore[attr-defined]  (référence gardée : le changement de thème remplace la fenêtre)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

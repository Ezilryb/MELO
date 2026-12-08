"""Saisie vocale : on déclenche la dictée intégrée de Windows 11 (touche Win + H) sur le champ de saisie.

Rien n'est enregistré ni envoyé par le logiciel : c'est Windows qui écoute et qui écrit le texte dans le champ actif
(il faut que « Reconnaissance vocale en ligne » soit activée dans les paramètres de confidentialité de Windows).
"""
from __future__ import annotations

import os


def available() -> bool:
    return os.name == "nt"


def start_system_dictation() -> bool:
    if not available():
        return False
    import ctypes

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    VK_LWIN, VK_H, KEYUP = 0x5B, 0x48, 0x0002
    user32.keybd_event(VK_LWIN, 0, 0, 0)
    user32.keybd_event(VK_H, 0, 0, 0)
    user32.keybd_event(VK_H, 0, KEYUP, 0)
    user32.keybd_event(VK_LWIN, 0, KEYUP, 0)
    return True
